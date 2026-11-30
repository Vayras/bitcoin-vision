//! Follow an isolated letter across the end of a reader crop. Its contour
//! must persist at two ink thresholds and stay clear of adjacent words.
use super::{
    Bounds, Quad, WritingFrame, ink_width::label_components, paper_margin::local_paper, stroke_box,
};
use image::{GrayImage, Pixel, RgbImage};
use imageproc::{contrast::otsu_level, point::Point};

/// Dark cores that belong to one contour at the lower contrast threshold.
/// They can be measured together when every core lies inside the word.
struct JoinedCores {
    first: usize,
    inside: usize,
    area: usize,
    bounds: [usize; 4],
}

/// Pen evidence for growing a word horizontally must extend beyond a thin,
/// straight band. Printed baselines can connect to a letter inside the old
/// crop and keep exactly the same endpoints at both contrast thresholds.
fn bare_line(points: &[(f32, f32)], height: f32) -> bool {
    if points.len() < 3 {
        return true;
    }
    let n = points.len() as f32;
    let (sx, sy) = points
        .iter()
        .fold((0., 0.), |(sx, sy), &(x, y)| (sx + x, sy + y));
    let (cx, cy) = (sx / n, sy / n);
    let (xx, xy) = points.iter().fold((0., 0.), |(xx, xy), &(x, y)| {
        (xx + (x - cx) * (x - cx), xy + (x - cx) * (y - cy))
    });
    let slope = xy / xx.max(1.);
    if slope.abs() > 0.30 {
        return false;
    }
    let (low, high) = points.iter().fold(
        (f32::INFINITY, f32::NEG_INFINITY),
        |(low, high), &(x, y)| {
            let distance = y - cy - slope * (x - cx);
            (low.min(distance), high.max(distance))
        },
    );
    high - low <= (0.09 * height).max(3.)
}

// Signed distance from a source pixel's outside corner to each fitted side.
// A pixel centre half a pixel inside an axis-aligned box has no paper between
// its outer edge and the box. Oblique sides need the projected half-diagonal.
fn lacks_paper_margin(q: &Quad, p: (f32, f32)) -> bool {
    (0..4).any(|i| {
        let (x, y) = q.0[i];
        let (xx, yy) = q.0[(i + 1) % 4];
        let (dx, dy) = (xx - x, yy - y);
        dx * (p.1 - y) - dy * (p.0 - x) < 0.5 * (dx.abs() + dy.abs()) + dx.hypot(dy)
    })
}

// Measure a clipped stroke against the four reader edges. A descender
// can be outside a sloping edge yet inside the axis-aligned bounds.
fn protrudes(q: &Quad, pixels: &[(f32, f32)], depth: f32) -> bool {
    (0..4).any(|i| {
        let (x, y) = q.0[i];
        let (xx, yy) = q.0[(i + 1) % 4];
        let (dx, dy) = (xx - x, yy - y);
        let limit = -depth * dx.hypot(dy);
        pixels.iter().any(|&(u, v)| dx * (v - y) - dy * (u - x) < limit)
    })
}

// The old crop's paper corners can make a complete letter impossible to
// enclose without also sweeping in the next line. Fit to the photographed
// ink when the recovered letter crosses a neighbour's margin.
fn fit_shared_letter(
    original: Quad,
    fringe: &super::ink_width::Components,
    inside: &[bool],
    width: usize,
    point: impl Fn(usize) -> (f32, f32),
    pen: &super::ink_width::Components,
    recovered_ids: &[bool],
    pitch: f32,
    neighbours: &[&Quad],
    context: Bounds,
    sampled: Bounds,
) -> Option<Quad> {
    let mut peer_ink = vec![0usize; fringe.sizes.len()];
    let mut has_recovered = vec![false; fringe.sizes.len()];
    let mut seed = vec![0usize; fringe.sizes.len()];
    let mut mixed = vec![false; fringe.sizes.len()];
    let recovered = |i: usize| recovered_ids[pen.ids[i]];
    for (i, &id) in fringe.ids.iter().enumerate() {
        if id == 0 {
            continue;
        }
        has_recovered[id] |= recovered(i);
        let p = pen.ids[i];
        // An isolated fleck at the edge of a pencil line can join its own
        // stroke as the threshold falls. Count pen-sized competing roots,
        // using the same minimum as the foreign-ink check below.
        if p != 0 && (recovered_ids[p] || pen.sizes[p] >= 8) {
            mixed[id] |= seed[id] != 0 && seed[id] != p;
            seed[id] = p;
        }
        let (x, y) = point(i);
        if !inside[i] && neighbours.iter().any(|q| crate::split::inside(&q.0, x, y)) {
            peer_ink[id] += 1;
        }
    }
    let mut ink = Vec::new();
    let mut foreign = Vec::new();
    // Follow the entire antialiased edge when relaxing the threshold
    // leaves an isolated contour stable. If it joins ruling or another
    // letter, keep only the local fringe of the known pen instead.
    let complete: Vec<_> = seed.iter().enumerate().map(|(id, &p)| {
        p != 0 && recovered_ids[p] && !mixed[id]
            && 2 * fringe.sizes[id] <= 3 * pen.sizes[p]
            && fringe.bounds[id].iter().zip(pen.bounds[p])
                .all(|(a,b)| a.abs_diff(b) as f32 <= (0.04 * pitch).max(2.))
    }).collect();
    for (i, &id) in fringe.ids.iter().enumerate() {
        if id == 0 {
            continue;
        }
        let (x, y) = point(i);
        let in_peer = !has_recovered[id] && 5 * peer_ink[id] >= 4 * fringe.sizes[id];
        // Include the antialiased perimeter touching the recovered stroke.
        // A faint bridge farther away does not assign a whole component.
        let row = i / width;
        let col = i % width;
        let on_stroke = has_recovered[id]
            && (row.saturating_sub(1)..=(row + 1).min(inside.len() / width - 1)).any(|y| {
                (col.saturating_sub(1)..=(col + 1).min(width - 1)).any(|x| recovered(y * width + x))
            });
        if complete[id] || on_stroke || (inside[i] && !in_peer) {
            ink.push(Point::new(x, y));
        } else {
            foreign.push(Point::new(x, y));
        }
    }
    let hull = crate::detect::convex_hull(&ink);
    // The fitting constraints enclose complete source pixels. A peer pixel
    // centre can lie beyond the hull of their centres and still be inside
    // the outline of the pen. Such a point cannot constrain a tangent.
    let corners: Vec<_> = hull.iter().flat_map(|p| {
        [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
            .map(|(dx, dy)| Point::new(p.x + dx, p.y + dy))
    }).collect();
    let polygon: Vec<_> = crate::detect::convex_hull(&corners)
        .into_iter().map(|p| (p.x, p.y)).collect();
    let avoidable: Vec<_> = foreign
        .iter()
        .copied()
        .filter(|p| !crate::split::inside(&polygon, p.x, p.y))
        .collect();
    let within = |p: &Point<f32>| {
        p.x >= context.l && p.x <= context.r && p.y >= context.t && p.y <= context.b
    };
    let mut nearby: Vec<_> = foreign.iter().copied().filter(within).collect();
    let excluded: Vec<_> = avoidable.iter().copied().filter(within).collect();
    // Among equally valid pen enclosures, keep the crop clear of the
    // neighbouring writing fields. A letter tip can enter such a field
    // without needing a whole empty corner of the crop to follow it.
    let peer_start = nearby.len();
    for peer in neighbours {
        for (a, b) in peer.0.iter().zip(peer.0.iter().cycle().skip(1)) {
            let steps = (a.0 - b.0).hypot(a.1 - b.1).ceil() as usize;
            for i in 0..steps {
                let t = i as f32 / steps as f32;
                let p = Point::new(a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1));
                if within(&p) {
                    nearby.push(p);
                }
            }
        }
    }
    let mut fit = stroke_box::enclosing_fit(&hull, &nearby, context, Some(&excluded))
        .or_else(|| stroke_box::fit_between_strokes(&hull, &avoidable, sampled))?;
    fit = stroke_box::fit_within_word_ends(fit, original, &hull, &avoidable, &nearby[peer_start..], sampled);
    stroke_box::align_corners(&mut fit, &original);
    Some(fit)
}

pub(in crate::phrase) fn recover(
    photo: &RgbImage,
    writing: WritingFrame,
    boxes: &[Quad],
    index: usize,
) -> Option<Quad> {
    recover_with_ruling(photo, writing, boxes, index, false)
}

fn recover_with_ruling(
    photo: &RgbImage, writing: WritingFrame, boxes: &[Quad], index: usize, remove_ruling: bool,
) -> Option<Quad> {
    let WritingFrame::Page(direction) = writing else {
        return None;
    };
    let original = boxes[index];
    let body = Bounds::of(&writing.project(&original));
    let centre = |q: &Quad| {
        q.0.iter()
            .fold((0., 0.), |(x, y), p| (x + 0.25 * p.0, y + 0.25 * p.1))
    };
    let (cx, cy) = centre(&original);
    let pitch = boxes
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != index)
        .map(|(_, q)| {
            let (x, y) = centre(q);
            (cx - x).hypot(cy - y)
        })
        .min_by(f32::total_cmp)?;
    if pitch < 12. || body.w() < body.h() || body.h() < 8. {
        return None;
    }

    // Sample original pixels including paper on both sides of the word end.
    let reach = 0.9 * pitch;
    let field = Bounds {
        l: body.l - reach,
        r: body.r + reach,
        t: body.t - reach,
        b: body.b + reach,
    };
    let region = Bounds::of(&writing.unproject(&field.quad()));
    let left = region.l.floor().max(0.) as u32;
    let top = region.t.floor().max(0.) as u32;
    let right = (region.r.ceil() as u32).min(photo.width());
    let bottom = (region.b.ceil() as u32).min(photo.height());
    let (w, h) = (
        right.checked_sub(left)? as usize,
        bottom.checked_sub(top)? as usize,
    );
    let size = w.checked_mul(h)?;
    if w < 4 || h < 4 || size > crate::read_budget::MAX_READ_PIXELS as usize {
        return None;
    }
    let point = |i: usize| {
        (
            left as f32 + (i % w) as f32 + 0.5,
            top as f32 + (i / w) as f32 + 0.5,
        )
    };
    let gray: Vec<u8> = (top..bottom)
        .flat_map(|y| (left..right).map(move |x| photo.get_pixel(x, y).to_luma()[0]))
        .collect();
    let paper = local_paper(&gray, w, h, (0.11 * pitch).round().max(4.) as usize);
    let contrast: Vec<u8> = paper
        .iter()
        .zip(gray)
        .map(|(p, v)| p.saturating_sub(v))
        .collect();
    let inside: Vec<bool> = (0..size)
        .map(|i| {
            let (x, y) = point(i);
            crate::split::inside(&original.0, x, y)
        })
        .collect();
    let samples: Vec<u8> = contrast
        .iter()
        .zip(&inside)
        .filter_map(|(&v, &within)| within.then_some(v))
        .collect();
    if samples.is_empty() {
        return None;
    }
    let threshold = otsu_level(&GrayImage::from_raw(samples.len() as u32, 1, samples)?).max(12);
    let mut contrast = contrast;
    if remove_ruling {
        let axis = crate::split::turn(1., 0., direction.angle_degrees());
        let mask = super::terminal_stroke_ruling::printed_pixels(&contrast, w, axis, threshold, pitch);
        if !mask.iter().zip(&contrast).any(|(&bare, &v)| bare && v > threshold / 2) {
            return None;
        }
        for (level, bare) in contrast.iter_mut().zip(mask) {
            if bare { *level = 0; }
        }
    }
    let components = |cutoff| {
        label_components(
            &contrast
                .chunks_exact(w)
                .map(|row| row.iter().map(|&v| v > cutoff).collect())
                .collect::<Vec<_>>(),
        )
    };
    let strong = components(threshold);
    let relaxed = components(threshold - threshold / 4);
    let mut roots = vec![(0usize, 0usize); strong.sizes.len()];
    for (i, &id) in strong.ids.iter().enumerate() {
        if id != 0 {
            roots[id].0 += usize::from(inside[i]);
            roots[id].1 = relaxed.ids[i];
        }
    }
    let mut joined: Vec<Option<JoinedCores>> =
        (0..relaxed.sizes.len()).map(|_| None).collect();
    for (id, &(inside_count, loose)) in roots.iter().enumerate().skip(1) {
        let bounds = strong.bounds[id];
        let group = joined[loose].get_or_insert(JoinedCores {
            first: id, inside: 0, area: 0, bounds,
        });
        group.area += strong.sizes[id];
        group.inside += inside_count;
        group.bounds[0] = group.bounds[0].min(bounds[0]);
        group.bounds[1] = group.bounds[1].min(bounds[1]);
        group.bounds[2] = group.bounds[2].max(bounds[2]);
        group.bounds[3] = group.bounds[3].max(bounds[3]);
    }
    let neighbours: Vec<_> = boxes
        .iter()
        .enumerate()
        .filter(|(i, q)| *i != index && region.overlap(Bounds::of(q)))
        .map(|(_, q)| q)
        .collect();
    let mut terminal = Vec::new();
    let mut touching = Vec::new();
    let mut touching_ids = vec![false; relaxed.sizes.len()];
    let mut recovered_ids = vec![false; relaxed.sizes.len()];
    let mut crosses_peer = false;
    for (id, &(core_root, loose)) in roots.iter().enumerate().skip(1) {
        // A visible root can be a small part of a letter with a long tail.
        let (root, area, strong_bounds) = match &joined[loose] {
            Some(group) if group.inside == group.area => {
                if id != group.first {
                    continue;
                }
                (group.inside, group.area, group.bounds)
            }
            _ => (core_root, strong.sizes[id], strong.bounds[id]),
        };
        if root < 12 || root * 16 < area || loose == 0 {
            continue;
        }
        let bounds = relaxed.bounds[loose];
        let [x0, y0, x1, y1] = bounds;
        if x0 == 0
            || x1 == w
            || y0 == 0
            || y1 == h
            || bounds
                .iter()
                .zip(strong_bounds)
                .any(|(a, b)| a.abs_diff(b) as f32 > (0.04 * pitch).max(2.))
            || relaxed.sizes[loose] > 3 * area / 2
        {
            continue;
        }
        let pixels: Vec<_> = (y0..y1)
            .flat_map(|y| (x0..x1).map(move |x| y * w + x))
            .filter(|&i| relaxed.ids[i] == loose)
            .map(point)
            .collect();
        let clipped = protrudes(&original, &pixels, 0.08 * pitch);
        // A neighbouring crop can contain blank paper in front of its
        // handwriting. A stable letter can extend into that space while
        // remaining wholly to one side of the other row's actual pen.
        let peer_has_separate_band = |peer: &Quad| {
            if !pixels
                .iter()
                .any(|&(x, y)| crate::split::inside(&peer.0, x, y))
            {
                return true;
            }
            // Apply this exception to a clipped letter. A few pixels at
            // the edge of a nearly enclosed letter cannot establish a
            // shared writing band or justify moving a whole crop corner.
            if 3 * root < 2 * area || (10 * root >= 9 * area && !clipped) {
                return false;
            }
            let peer_mid = direction.to_page(centre(peer)).1;
            let word_mid = direction.to_page((cx, cy)).1;
            let sign = (peer_mid - word_mid).signum();
            if (peer_mid - word_mid).abs() < body.h() * 0.5 {
                return false;
            }
            let tip = pixels
                .iter()
                .map(|&p| sign * direction.to_page(p).1)
                .fold(f32::NEG_INFINITY, f32::max);
            let mut separate = Vec::new();
            let mut near = 0usize;
            for (i, &other) in strong.ids.iter().enumerate() {
                if other == 0 || relaxed.ids[i] == loose {
                    continue;
                }
                let p = point(i);
                if crate::split::inside(&peer.0, p.0, p.1) {
                    let (x, y) = direction.to_page(p);
                    separate.push((x, sign * y));
                    near += usize::from(sign * y <= tip);
                }
            }
            if separate.len() < 25 {
                return false;
            }
            if 5 * near < separate.len() {
                return true;
            }
            // A tall letter elsewhere in the neighbouring row cannot
            // block a slanted tail. Compare the two ink contours in
            // narrow strips along the writing axis, including each
            // strip's neighbours so a bin boundary cannot hide a contact.
            let strip = (0.05 * pitch).max(2.);
            let first = (field.l / strip).floor();
            let mut tips = vec![f32::NEG_INFINITY; ((field.r / strip).ceil() - first) as usize + 2];
            let bin = |x: f32| ((x / strip).floor() - first).max(0.) as usize;
            for &p in &pixels {
                let (x, y) = direction.to_page(p);
                if let Some(limit) = tips.get_mut(bin(x)) {
                    *limit = limit.max(sign * y);
                }
            }
            let mut supported = 0;
            for (x, y) in separate {
                let i = bin(x);
                let Some(window) = tips.get(i.saturating_sub(1)..(i+2).min(tips.len())) else {continue};
                let limit = window.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                if limit.is_finite() {
                    if y <= limit + 1. { return false; }
                    supported += 1;
                }
            }
            supported >= 25
        };
        if !neighbours.iter().all(|q| peer_has_separate_band(q)) {
            continue;
        }
        // A letter rooted mainly inside the word can cross any edge. A
        // minority root needs the extra evidence of a letter spanning both
        // the word end and the writing band, such as a long final y.
        let projected: Vec<_> = pixels.iter().map(|&p| direction.to_page(p)).collect();
        let mut past_end = false;
        let mut ruling = false;
        for (edge, sign) in [(body.l, -1.), (body.r, 1.)] {
            let beyond: Vec<_> = projected
                .iter()
                .copied()
                .filter(|&(x, _)| sign * (x - edge) > 2.)
                .collect();
            if beyond
                .iter()
                .any(|&(x, _)| sign * (x - edge) > 0.08 * pitch)
            {
                past_end = true;
                ruling |= bare_line(&beyond, body.h());
            }
        }
        if ruling {
            continue;
        }
        let past_band = projected
            .iter()
            .any(|&(_, y)| y > body.b + 0.08 * pitch || y < body.t - 0.08 * pitch);
        // For a nearly enclosed letter, measure its original pixels against
        // the four crop edges. Page-aligned extents miss sloping corners.
        if 10 * root >= 9 * area && !touching_ids[loose] && {
            let (low, high) = projected
                .iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &(_, y)| {
                    (lo.min(y), hi.max(y))
                });
            high - low >= 0.18 * body.h()
        } {
            let mut tips = pixels
                .iter()
                .copied()
                .filter(|&p| lacks_paper_margin(&original, p))
                .peekable();
            if tips.peek().is_some() {
                touching_ids[loose] = true;
                touching.extend(tips.map(|(x, y)| Point::new(x, y)));
            }
        }
        if area - root >= 8
            && ((past_end && past_band) || (root * 2 >= area && clipped))
            && !recovered_ids[loose]
        {
            recovered_ids[loose] = true;
            crosses_peer |= pixels
                .iter()
                .any(|&(x, y)| neighbours.iter().any(|q| crate::split::inside(&q.0, x, y)));
            terminal.extend(pixels.into_iter().map(|(x, y)| Point::new(x, y)));
        }
    }
    if terminal.is_empty() {
        if let Some(fit) = super::touching_letters::recover(
            original,
            &neighbours,
            writing,
            &contrast,
            threshold,
            &relaxed,
            &inside,
            w,
            point,
        ) {
            return Some(fit);
        }
        if let Some(fit) = super::loop_attachment::recover(
            original, &neighbours, writing, &strong, &contrast, threshold, &inside, w, point,
        ) {
            return Some(fit);
        }
        // Follow the measured end of a nearly enclosed letter up to the
        // distance at which the larger clipped-stroke repair takes over.
        // A disconnected i dot and its stem can both touch the crop side.
        // Measure them together before testing the new strip for foreign ink.
        let mut ruling_evidence = None;
        let mut dot_on_ruled_stem = false;
        for (id, cores) in joined.iter().enumerate().skip(1) {
            let Some(cores) = cores else { continue };
            let [l, t, r, b] = relaxed.bounds[id];
            let span = (r - l).max(b - t);
            if cores.inside < 4
                || 2 * cores.inside < cores.area
                || span as f32 > 0.20 * body.h()
                || 3 * (r - l).min(b - t) < span
                || 3 * relaxed.sizes[id] < (r - l) * (b - t)
                || l < 2
                || t < 2
                || r + 1 >= w
                || b + 1 >= h
            {
                continue;
            }
            let midpoint = (
                left as f32 + (l + r) as f32 * 0.5,
                top as f32 + (t + b) as f32 * 0.5,
            );
            let (u, v) = direction.to_page(midpoint);
            if v > body.t + 0.4 * body.h()
                || ![(l - 1, t - 1), (r, t - 1), (l - 1, b), (r, b)]
                    .iter()
                    .any(|&(x, y)| lacks_paper_margin(&original, point(y * w + x)))
                || super::ink_width::on_dotted_line(&relaxed, id)
                || neighbours.iter().any(|q| {
                    (t..b).any(|y| {
                        (l..r).any(|x| {
                            let k = y * w + x;
                            let (px, py) = point(k);
                            relaxed.ids[k] == id && crate::split::inside(&q.0, px, py)
                        })
                    })
                })
            {
                continue;
            }
            let supports_dot = |component_at: &dyn Fn(usize) -> Option<usize>| {
                super::colour_edge::has_supporting_stem(body.h(), |dx, dy| {
                    let (x, y) = direction.to_photo((u + dx, v + dy));
                    if x < left as f32 || y < top as f32 || x >= right as f32 || y >= bottom as f32 {
                        return None;
                    }
                    let k = (y as usize - top as usize) * w + x as usize - left as usize;
                    let stem = relaxed.ids[k];
                    if !inside[k] || stem == id || relaxed.sizes[stem] <= 2 * relaxed.sizes[id] {
                        return None;
                    }
                    component_at(k)
                })
            };
            if !supports_dot(&|k| {
                let stem = relaxed.ids[k];
                let core = joined[stem].as_ref()?;
                (10 * core.inside >= 9 * core.area).then_some(stem)
            }) {
                // Printed ruling can join a stem to ink outside the word.
                // Recheck the stem only if its contour spans the word field.
                if remove_ruling
                    || !supports_dot(&|k| {
                        let stem = relaxed.ids[k];
                        let [l, t, r, b] = relaxed.bounds[stem];
                        ((r - l).max(b - t) as f32 >= body.w()).then_some(stem)
                    })
                {
                    continue;
                }
                let (_, separated, enclosed) = ruling_evidence.get_or_insert_with(|| {
                    let axis = crate::split::turn(1., 0., direction.angle_degrees());
                    let bare = super::terminal_stroke_ruling::printed_pixels(
                        &contrast, w, axis, threshold, pitch,
                    );
                    let pen: Vec<_> = (0..h)
                        .map(|y| {
                            (y * w..(y + 1) * w)
                                .map(|k| relaxed.ids[k] != 0 && !bare[k])
                                .collect()
                        })
                        .collect();
                    let separated = label_components(&pen);
                    let mut enclosed = vec![0; separated.sizes.len()];
                    for (k, &id) in separated.ids.iter().enumerate() {
                        enclosed[id] += usize::from(inside[k]);
                    }
                    (bare, separated, enclosed)
                });
                if !supports_dot(&|k| {
                    let stem = separated.ids[k];
                    let area = separated.sizes[stem];
                    let [l, t, r, b] = separated.bounds[stem];
                    (stem != 0
                        && ((r - l).max(b - t) as f32) < body.w()
                        && area > 2 * relaxed.sizes[id]
                        && 10 * enclosed[stem] >= 9 * area)
                        .then_some(stem)
                }) {
                    continue;
                }
                dot_on_ruled_stem = true;
            }
            touching_ids[id] = true;
            for y in t - 1..=b {
                for x in l - 1..=r {
                    let k = y * w + x;
                    let (px, py) = point(k);
                    if !lacks_paper_margin(&original, (px, py)) {
                        continue;
                    }
                    let component = relaxed.ids[k];
                    if component == id
                        || (component == 0
                            && contrast[k] > threshold / 2
                            && (y - 1..=y + 1)
                                .any(|yy| (x - 1..=x + 1).any(|xx| relaxed.ids[yy * w + xx] == id)))
                    {
                        touching.push(Point::new(px, py));
                    }
                }
            }
        }
        let fit = stroke_box::enclose_measured_tips(original, &touching, (0.08 * pitch).max(1.5))?;
        // A spare corner of the expanded crop can pick up the next row.
        // Exposed dots from a repeated printed line can occupy the same
        // strip without belonging to a neighbouring word.
        if fit
            .0
            .iter()
            .any(|&(x, y)| x < 0. || y < 0. || x > photo.width() as f32 || y > photo.height() as f32)
        {
            return None;
        }
        let mut printed = vec![false; relaxed.sizes.len()];
        for i in (0..size).filter(|&i| !inside[i]) {
            let id = relaxed.ids[i];
            if id == 0
                || touching_ids[id]
                || printed[id]
                || (dot_on_ruled_stem && ruling_evidence.as_ref().is_some_and(|(bare, _, _)| bare[i]))
            {
                continue;
            }
            let (x, y) = point(i);
            if !crate::split::inside(&fit.0, x, y) {
                continue;
            }
            let [l, t, r, b] = relaxed.bounds[id];
            if (r - l).max(b - t) as f32 > 0.14 * body.h()
                || !super::ink_width::on_dotted_line(&relaxed, id)
            {
                return None;
            }
            printed[id] = true;
        }
        return Some(fit);
    }
    // A clipped detector box underestimates the letter height. For a
    // contour verified against a neighbouring row, its measured spacing
    // also bounds how far we can follow the pen.
    let reach_height = if crosses_peer { body.h().max(pitch) } else { body.h() };
    let expanded = stroke_box::extend_to_strokes(original, &terminal, reach_height)?;
    // Preserve the existing crop, including any faint writing it contains.
    // Only the wedge required by the new letter needs to be added.
    terminal.extend(original.0.map(|(x, y)| Point::new(x, y)));
    let e = Bounds::of(&expanded);
    // A tilted edge can need a corner just beyond the axis-aligned
    // expansion to pass under the returning end of a stroke.
    let slack = 0.15 * body.h();
    let context = Bounds {
        l: (e.l - slack).max(0.),
        r: (e.r + slack).min(photo.width() as f32),
        t: (e.t - slack).max(0.),
        b: (e.b + slack).min(photo.height() as f32),
    };
    // Source ink outside the existing box and disconnected from its pen
    // can belong to a neighbour even when that neighbour's crop missed it.
    let foreign: Vec<_> = (0..size)
        .filter_map(|i| {
            let id = relaxed.ids[i];
            if inside[i]
                || id == 0
                || recovered_ids[id]
                || relaxed.sizes[id] < 8
                || contrast[i] <= threshold
            {
                return None;
            }
            let (x, y) = point(i);
            (x >= context.l && x <= context.r && y >= context.t && y <= context.b)
                .then_some(Point::new(x, y))
        })
        .collect();
    let enclosing = stroke_box::enclosing(&terminal, &foreign, context);
    // Keeping the old paper corners can tilt the new edge into another
    // row even when the recovered ascender itself stays in the gap.
    let crosses_gap = enclosing.is_some_and(|q| !crosses_peer && neighbours.iter().any(|p| {
        !crate::detect::intersects(&original, p) && crate::detect::intersects(&q, p)
    }));
    if crosses_peer || crosses_gap {
        // Protect faint ink inside the old box. Bare notebook lines can
        // also appear at this lower threshold: a few isolated pixels on
        // such a line would anchor a corner far above the actual letters.
        let bare_rule = super::ruling::exposed_pixels(photo, writing.frame_of(&expanded));
        let axis = crate::split::turn(1., 0., direction.angle_degrees());
        let ruled =
            super::terminal_stroke_ruling::repeated_lines(&contrast, w, axis, threshold, pitch);
        let fringe_mask: Vec<Vec<bool>> = contrast
            .chunks_exact(w)
            .enumerate()
            .map(|(row, values)| {
                values
                    .iter()
                    .enumerate()
                    .map(|(col, &v)| {
                        let i = row * w + col;
                        let (x, y) = point(i);
                        v > threshold / 2
                            && (relaxed.ids[i] != 0
                                || (!bare_rule.as_ref().is_some_and(|bare| bare(x, y))
                                    && (!ruled[i] || {
                                        // Keep the faint perimeter of a pen crossing.
                                        // A crossing elsewhere on the line does not
                                        // give the whole printed line to the word.
                                        (row.saturating_sub(1)..=(row + 1).min(h - 1)).any(|y| {
                                            (col.saturating_sub(1)..=(col + 1).min(w - 1))
                                                .any(|x| relaxed.ids[y * w + x] != 0)
                                        })
                                    })))
                    })
                    .collect()
            })
            .collect();
        // When a stroke reaches another box, fit the photographed pen
        // first. Even a valid enclosure of the old corners can leave a
        // long triangle of empty paper pointed into the next row.
        if let Some(fitted) = fit_shared_letter(
            original,
            &label_components(&fringe_mask),
            &inside,
            w,
            point,
            &relaxed,
            &recovered_ids,
            pitch,
            &neighbours,
            context,
            Bounds {
                l: left as f32,
                r: right as f32,
                t: top as f32,
                b: bottom as f32,
            },
        ) {
            return Some(fitted);
        }
    }
    if enclosing.is_none() && crosses_peer && !remove_ruling {
        return recover_with_ruling(photo, writing, boxes, index, true);
    }
    let mut fitted = enclosing?;
    stroke_box::align_corners(&mut fitted, &original);
    if !terminal.iter().all(|p| {
        (0..4).all(|i| {
            let (x, y) = fitted.0[i];
            let (u, v) = fitted.0[(i + 1) % 4];
            (u - x) * (p.y - y) - (v - y) * (p.x - x) >= -0.01 * (u - x).hypot(v - y)
        })
    }) {
        return None;
    }
    if (0..size)
        .filter(|&i| !inside[i] && relaxed.ids[i] != 0 && !recovered_ids[relaxed.ids[i]])
        .any(|i| {
            let (x, y) = point(i);
            crate::split::inside(&fitted.0, x, y)
                && neighbours.iter().any(|q| crate::split::inside(&q.0, x, y))
        })
    {
        return None;
    }
    Some(fitted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn gives_a_touching_source_pixel_one_pixel_of_clearance() {
        let mut photo = RgbImage::from_pixel(200, 180, Rgb([240; 3]));
        let word = Bounds {
            l: 40.,
            r: 140.,
            t: 30.,
            b: 80.,
        }
        .quad();
        let next = Bounds {
            l: 40.,
            r: 140.,
            t: 105.,
            b: 150.,
        }
        .quad();
        for y in 44..68 {
            for x in 40..44 {
                photo.put_pixel(x, y, Rgb([30; 3]));
            }
        }
        let writing = WritingFrame::Page(crate::page_frame::test_direction(0.));
        let fit =
            recover(&photo, writing, &[word, next], 0).expect("outer pixel touches left side");
        assert!((Bounds::of(&fit).l - 39.).abs() < 0.01);
        assert_eq!(fit.0[1], word.0[1]);
        assert_eq!(fit.0[2], word.0[2]);

        // A half-pixel strip of paper is visible but is too narrow. Fit to
        // the same photographed ink edge as when the original side touches.
        let mut partial = word;
        partial.0[0].0 -= 0.5;
        partial.0[3].0 -= 0.5;
        let fit = recover(&photo, writing, &[partial, next], 0).expect("partial paper margin");
        assert!((Bounds::of(&fit).l - 39.).abs() < 0.01);
    }

    #[test]
    fn includes_a_partly_clipped_dot_supported_by_its_own_stem() {
        let mut photo = RgbImage::from_pixel(200, 180, Rgb([240; 3]));
        let word = Bounds {
            l: 40.,
            r: 140.,
            t: 30.,
            b: 80.,
        }
        .quad();
        let next = Bounds {
            l: 40.,
            r: 140.,
            t: 105.,
            b: 150.,
        }
        .quad();
        let writing = WritingFrame::Page(crate::page_frame::test_direction(0.));
        for y in 39..43 {
            for x in 39..44 {
                photo.put_pixel(x, y, Rgb([30; 3]));
            }
        }
        assert!(recover(&photo, writing, &[word, next], 0).is_none());
        for y in 51..75 {
            for x in 40..45 {
                photo.put_pixel(x, y, Rgb([30; 3]));
            }
        }
        let fit = recover(&photo, writing, &[word, next], 0).expect("dot and supporting stem");
        assert!((Bounds::of(&fit).l - 38.).abs() < 0.01);
    }

    #[test]
    fn encloses_a_short_exit_connected_to_an_otherwise_enclosed_letter() {
        let mut photo = RgbImage::from_pixel(200, 180, Rgb([240; 3]));
        let word = Bounds { l: 40., r: 140., t: 30., b: 80. }.quad();
        let next = Bounds { l: 40., r: 140., t: 105., b: 150. }.quad();
        for y in 44..68 {
            for x in 133..140 {
                photo.put_pixel(x, y, Rgb([30; 3]));
            }
        }
        for x in 140..144 {
            photo.put_pixel(x, 65, Rgb([30; 3]));
        }
        let writing = WritingFrame::Page(crate::page_frame::test_direction(0.));
        let fit = recover(&photo, writing, &[word, next], 0).expect("connected pen tip");
        assert!((Bounds::of(&fit).r - 145.).abs() < 0.01);

        // The same side would also admit a disconnected mark.
        photo.put_pixel(142, 52, Rgb([30; 3]));
        assert!(recover(&photo, writing, &[word, next], 0).is_none());

        // Confirming that the same mark repeats along a printed baseline
        // allows the measured pen tip to determine the right edge again.
        for x in [146, 150, 154, 158] {
            photo.put_pixel(x, 52, Rgb([30; 3]));
        }
        let fit = recover(&photo, writing, &[word, next], 0).expect("repeated printed dots");
        assert!((Bounds::of(&fit).r - 145.).abs() < 0.01);
    }

    #[test]
    fn allows_a_free_descender_in_the_blank_margin_above_another_word() {
        let mut photo = RgbImage::from_pixel(200, 150, Rgb([240; 3]));
        let dark = Rgb([45; 3]);
        let word = Bounds {
            l: 30.,
            t: 30.,
            r: 140.,
            b: 71.,
        }
        .quad();
        let next = Bounds {
            l: 30.,
            t: 82.,
            r: 140.,
            b: 125.,
        }
        .quad();
        for y in 32..88 {
            for x in 53..57 {
                photo.put_pixel(x, y, dark);
            }
        }
        for y in 98..120 {
            for x in 53..57 {
                photo.put_pixel(x, y, dark);
            }
        }
        let frame = WritingFrame::Page(crate::page_frame::test_direction(0.));
        let q = recover(&photo, frame, &[word, next], 0).expect("tail above separate peer ink");
        assert!(crate::split::inside(&q.0, 55., 87.5));
        assert!(!crate::split::inside(&q.0, 55., 98.5));
        // A high crossbar on the far side of the next row shares the
        // descender's vertical range, with clear paper between them.
        for y in 83..87 {
            for x in 82..121 {
                photo.put_pixel(x, y, dark);
            }
        }
        let q = recover(&photo, frame, &[word, next], 0).expect("locally separate contours");
        assert!(crate::split::inside(&q.0, 55., 87.5));
        assert!(!crate::split::inside(&q.0, 84., 85.));
        // Joining the tail to more letters inside the word leaves its
        // ownership and the clearance above the next word unchanged.
        for top in [38, 49] {
            for y in top..top + 4 {
                for x in 48..132 {
                    photo.put_pixel(x, y, dark);
                }
            }
        }
        let q = recover(&photo, frame, &[word, next], 0).expect("tail joined to a wide word");
        assert!(crate::split::inside(&q.0, 55., 87.5));
        assert!(!crate::split::inside(&q.0, 55., 98.5));
        for y in 88..98 {
            for x in 53..57 {
                photo.put_pixel(x, y, dark);
            }
        }
        assert!(recover(&photo, frame, &[word, next], 0).is_none());
    }

    #[test]
    fn a_printed_field_does_not_extend_the_word_even_when_it_touches_a_letter() {
        let mut photo = RgbImage::from_pixel(200, 180, Rgb([240; 3]));
        let word = Bounds {
            l: 40.,
            r: 140.,
            t: 30.,
            b: 80.,
        }
        .quad();
        let next = Bounds {
            l: 40.,
            r: 140.,
            t: 105.,
            b: 150.,
        }
        .quad();
        for x in 23..160 {
            for y in 69..71 {
                photo.put_pixel(x, y, Rgb([45; 3]));
            }
        }
        for x in 60..64 {
            for y in 49..75 {
                photo.put_pixel(x, y, Rgb([45; 3]));
            }
        }
        let writing = WritingFrame::Page(crate::page_frame::test_direction(0.));
        assert!(recover(&photo, writing, &[word, next], 0).is_none());
    }

    #[test]
    fn follows_an_isolated_end_letter_only_while_it_is_clear_of_the_neighbour() {
        let mut photo = RgbImage::from_pixel(180, 160, Rgb([240; 3]));
        let word = Bounds {
            l: 20.,
            t: 30.,
            r: 110.,
            b: 80.,
        }
        .quad();
        let below = Bounds {
            l: 20.,
            t: 105.,
            r: 110.,
            b: 135.,
        }
        .quad();
        for y in 52..99 {
            let x = 103 + (y - 52).min(25) / 2;
            for xx in x..x + 3 {
                photo.put_pixel(xx, y, Rgb([50; 3]));
            }
        }
        // The detector also missed the very top of the following word.
        // Its independent stroke sits in the otherwise empty lower-left
        // corner of a rectangular expansion.
        for y in 94..110 {
            for x in 27..30 {
                photo.put_pixel(x, y, Rgb([50; 3]));
            }
        }
        let frame = WritingFrame::Page(crate::page_frame::test_direction(0.));
        let repaired = recover(&photo, frame, &[word, below], 0).expect("separate tail");
        assert!(crate::split::inside(&repaired.0, 116.5, 98.5));
        assert!(!crate::split::inside(&repaired.0, 28.5, 94.5));

        let neighbour = Bounds {
            l: 109.,
            t: 90.,
            r: 148.,
            b: 125.,
        }
        .quad();
        assert!(recover(&photo, frame, &[word, neighbour], 0).is_none());
    }
}
