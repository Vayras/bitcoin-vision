//! Recover a stroke ending on the original photo when the word has a
//! distinguishable pen colour.
use super::{Bounds, Quad, WritingFrame, ink_width::label_components, stroke_box};
use image::RgbImage;
use imageproc::point::Point;

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Ink absorption relative to the brightest nearby paper sample. Remove
/// the common brightness change so a shadow alone cannot match the pen.
pub(super) fn contrast(photo: &RgbImage, x: u32, y: u32, radius: u32) -> ([f32; 3], f32) {
    let rgb = photo.get_pixel(x, y).0;
    let paper = [
        (x.saturating_sub(radius), y),
        ((x + radius).min(photo.width() - 1), y),
        (x, y.saturating_sub(radius)),
        (x, (y + radius).min(photo.height() - 1)),
    ]
    .map(|(u, v)| photo.get_pixel(u, v).0)
    .into_iter()
    .max_by_key(|p| p.iter().map(|&c| u16::from(c)).sum::<u16>())
    .unwrap();
    let delta: [f32; 3] = std::array::from_fn(|i| f32::from(paper[i]) - f32::from(rgb[i]));
    let level = delta.iter().sum::<f32>() / 3.;
    (delta.map(|v| v - level), level)
}

/// Pen crossing a printed rule is darker than paper on either side of the
/// stem. Along the rule itself both samples remain dark. Try nearby slopes
/// to account for perspective relative to the page writing direction.
fn across_stem(photo: &RgbImage, x: u32, y: u32, offsets: &[(i32, i32)]) -> f32 {
    let brightness = |dx: i32, dy: i32| {
        let xx = x.saturating_add_signed(dx).min(photo.width() - 1);
        let yy = y.saturating_add_signed(dy).min(photo.height() - 1);
        photo
            .get_pixel(xx, yy)
            .0
            .iter()
            .map(|&c| u16::from(c))
            .sum::<u16>() as f32
            / 3.
    };
    let background = offsets
        .iter()
        .map(|&(dx, dy)| brightness(dx, dy).max(brightness(-dx, -dy)))
        .fold(f32::INFINITY, f32::min);
    background - brightness(0, 0)
}

// A cursive stem can run diagonally away from its dot even on a level
// page. Look along a straight path through the centre of the mark. Require
// sustained support from one component inside the word along that path.
fn follows_inclined_stem(height: f32, stem_at: impl Fn(f32, f32) -> Option<usize>) -> bool {
    [-1., -0.75, -0.5, -0.25, 0.25, 0.5, 0.75, 1.].into_iter().any(|slope| {
        let mut previous = None;
        let mut run = 0;
        (2..=12).any(|step| {
            let depth = height * step as f32 / 20.;
            let stem = stem_at(slope * depth, depth);
            run = if stem.is_some() && stem == previous { run + 1 } else { 1 };
            previous = stem;
            stem.is_some() && run >= 3
        })
    })
}

pub(super) fn has_supporting_stem(
    height: f32,
    stem_at: impl Fn(f32, f32) -> Option<usize>,
) -> bool {
    let mut previous = None;
    let upright = [0.17, 0.24, 0.31, 0.38, 0.45].into_iter().any(|depth| {
        let stem = [-0.05, 0., 0.05]
            .into_iter()
            .find_map(|offset| stem_at(offset * height, depth * height));
        let matched = stem.is_some() && stem == previous;
        previous = stem;
        matched
    });
    upright || follows_inclined_stem(height, stem_at)
}

pub(in crate::phrase) enum Recovery {
    Stroke(Quad),
    PixelTip(Quad),
    FadingEnd { settled: Quad, fitted: Quad },
}

pub(in crate::phrase) fn recover(
    photo: &RgbImage,
    quad: Quad,
    writing: WritingFrame,
    others: &[Quad],
    index: usize,
) -> Option<Recovery> {
    let page = writing.project(&quad);
    let sides = page.0;
    let horizontal: [bool; 4] = std::array::from_fn(|i| {
        let (x, y) = sides[i];
        let (u, v) = sides[(i + 1) % 4];
        (u - x).abs() > 2. * (v - y).abs()
    });
    if !writing.shared()
        || horizontal.iter().filter(|&&s| s).count() != 2
        || horizontal[0] != horizontal[2]
    {
        return None;
    }
    let height = Bounds::of(&page).h();
    let radius = (height * 0.16).round() as u32;
    if radius < 2 {
        return None;
    }
    let center = (
        quad.0.iter().map(|p| p.0).sum::<f32>() / 4.,
        quad.0.iter().map(|p| p.1).sum::<f32>() / 4.,
    );
    let core = Quad(quad.0.map(|(x, y)| {
        (
            center.0 + 0.74 * (x - center.0),
            center.1 + 0.74 * (y - center.1),
        )
    }));
    let body = Bounds::of(&quad);
    let margin = height * 0.7;
    let left = (body.l - margin).floor().max(0.) as u32;
    let top = (body.t - margin).floor().max(0.) as u32;
    let right = (body.r + margin).ceil().min(photo.width() as f32) as u32;
    let bottom = (body.b + margin).ceil().min(photo.height() as f32) as u32;
    if left >= right
        || top >= bottom
        || u64::from(right - left) * u64::from(bottom - top) > crate::read_budget::MAX_READ_PIXELS
    {
        return None;
    }
    let mut palette = Vec::new();
    let mut ink_levels = Vec::new();
    let stride = (height / 24.).round().max(1.) as usize;
    for y in (top..bottom).step_by(stride) {
        for x in (left..right).step_by(stride) {
            if crate::split::inside(&core.0, x as f32 + 0.5, y as f32 + 0.5) {
                let (v, level) = contrast(photo, x, y, radius);
                if level > 25. {
                    palette.push(v);
                    ink_levels.push(level);
                }
            }
        }
    }
    if palette.len() < 12 {
        return None;
    }
    let mid = palette.len() / 2;
    // Graph ruling and the word can have the same hue but very different
    // contrast. Require the connected path to be as dark as handwriting.
    let typical_level = *ink_levels.select_nth_unstable_by(mid, f32::total_cmp).1;
    let pen: [f32; 3] = std::array::from_fn(|c| {
        palette.sort_unstable_by(|a, b| a[c].total_cmp(&b[c]));
        palette[mid][c]
    });
    let norm = dot(pen, pen).sqrt();
    let neutral = norm < 20.;
    if neutral
        && palette.iter().filter(|&&v| dot(v, v).sqrt() < 25.).count() * 5 < palette.len() * 4
    {
        return None;
    }
    let axis = pen.map(|v| v / norm.max(1.));
    let aligned = |v| dot(v, axis) > 0.78 * dot(v, v).sqrt();
    if !neutral && palette.iter().filter(|&&v| aligned(v)).count() * 5 < palette.len() * 4 {
        return None;
    }
    let w = (right - left) as usize;
    let mut pen_mask = Vec::new();
    let mut fringe = Vec::new();
    let mut crossing = Vec::new();
    let mut dark_pen = Vec::new();
    let offsets = [-0.14, 0., 0.14].map(|slope| {
        let (dx, dy) =
            crate::split::turn(radius as f32, slope * radius as f32, writing.angle_or(0.));
        (dx.round() as i32, dy.round() as i32)
    });
    let mut ruling = Vec::new();
    for y in top..bottom {
        let mut row = Vec::with_capacity(w);
        for x in left..right {
            let (v, level) = contrast(photo, x, y, radius);
            if neutral {
                let transverse = across_stem(photo, x, y, &offsets);
                let dark = level.min(transverse);
                row.push(dark > (typical_level * 0.60).max(20.));
                dark_pen.push(dark > (typical_level * 0.85).max(24.));
                crossing.push(level > (typical_level * 0.32).max(18.));
                fringe.push(dark > (typical_level * 0.20).max(8.));
                ruling.push(level > (typical_level * 0.50).max(20.) && transverse < 0.25 * level);
                continue;
            }
            let projection = dot(v, axis);
            let matching = aligned(v);
            row.push(
                matching
                    && level > (typical_level * 0.60).max(20.)
                    && projection > (norm * 0.40).max(14.),
            );
            dark_pen.push(matching && level >= typical_level * 0.85 && projection >= norm * 0.75);
            crossing.push(level > (typical_level * 0.32).max(18.));
            fringe.push(
                matching
                    && level > (typical_level * 0.20).max(8.)
                    && projection > (norm * 0.15).max(7.),
            );
        }
        pen_mask.push(row);
    }
    // A printed rule can briefly obscure the pen colour where a stem crosses it.
    // Join the two visible ends only across a short, visibly inked interval.
    let mut connected = pen_mask.clone();
    let max_gap = (height * 0.10).round().clamp(1., 6.) as usize;
    for (y, row) in pen_mask.iter().enumerate() {
        for (x, &ink) in row.iter().enumerate() {
            if !ink {
                continue;
            }
            for (dx, dy) in [(0isize, 1usize), (1, 1), (-1, 1), (1, 0)] {
                for step in 1..=max_gap + 1 {
                    let Some(xx) = x.checked_add_signed(dx * step as isize) else {
                        break;
                    };
                    let yy = y + dy * step;
                    if xx >= w || yy >= pen_mask.len() {
                        break;
                    }
                    if pen_mask[yy][xx] {
                        for k in 1..step {
                            connected[y + dy * k][x.checked_add_signed(dx * k as isize).unwrap()] =
                                true;
                        }
                        break;
                    }
                    if !crossing[yy * w + xx] {
                        break;
                    }
                }
            }
        }
    }
    let components = label_components(&connected);
    let mut near_pen_core = vec![false; w * pen_mask.len()];
    let mut crosses_ruling = vec![false; components.sizes.len()];
    if neutral {
        for (k, &id) in components.ids.iter().enumerate() {
            if ruling[k] && !pen_mask[k / w][k % w] && id != 0 {
                crosses_ruling[id] = true;
            }
        }
    }
    let mut seeded = vec![false; components.sizes.len()];
    let mut interior = vec![0usize; components.sizes.len()];
    let mut anchored_in_core = vec![false; components.sizes.len()];
    let mut local_tip = vec![true; components.sizes.len()];
    let sides = std::array::from_fn::<_, 4, _>(|i| {
        let (x, y) = quad.0[i];
        let (u, v) = quad.0[(i + 1) % 4];
        let len = (u - x).hypot(v - y).max(f32::EPSILON);
        (x, y, (v - y) / len, (x - u) / len)
    });
    let point = |k: usize| {
        Point::new(
            left as f32 + (k % w) as f32 + 0.5,
            top as f32 + (k / w) as f32 + 0.5,
        )
    };
    for (k, &id) in components
        .ids
        .iter()
        .enumerate()
        .filter(|(_, id)| **id != 0)
    {
        let p = point(k);
        let inside = crate::split::inside(&quad.0, p.x, p.y);
        interior[id] += usize::from(inside);
        if neutral && !inside && local_tip[id] {
            local_tip[id] = sides
                .iter()
                .all(|&(x, y, nx, ny)| (p.x - x) * nx + (p.y - y) * ny <= radius as f32);
        }
        let (x, y) = (k % w, k / w);
        if x == 0
            || y == 0
            || ![k, k - 1, k - w, k - w - 1]
                .iter()
                .all(|&j| dark_pen[j] && components.ids[j] == id)
        {
            continue;
        }
        seeded[id] |= inside;
        if neutral && inside && !anchored_in_core[id] {
            anchored_in_core[id] = crate::split::inside(&core.0, p.x, p.y);
        }
        // Require local support at the recovered end, too. A long, pale
        // grid line touching one dark letter otherwise inherits the letter's
        // ownership along its entire length.
        for yy in y.saturating_sub(3)..=(y + 2).min(pen_mask.len() - 1) {
            for xx in x.saturating_sub(3)..=(x + 2).min(w - 1) {
                near_pen_core[yy * w + xx] = true;
            }
        }
    }
    let body_components: Vec<_> = components
        .bounds
        .iter()
        .enumerate()
        .map(|(id, &[l, t, r, b])| {
            l > 0
                && t > 0
                && r < w
                && b < pen_mask.len()
                && seeded[id]
                && interior[id] >= 5
                && 2 * interior[id] >= components.sizes[id]
        })
        .collect();
    let mut owned: Vec<_> = body_components
        .iter()
        .enumerate()
        .map(|(id, &body)| {
            // A mostly enclosed pencil stroke can end just outside the
            // detector. Follow it through the edge when its dark core is
            // inside this word and the whole component ends within the
            // same neighbourhood used to measure pen against paper.
            let clipped_tip = anchored_in_core[id]
                && local_tip[id]
                && interior[id] < components.sizes[id]
                && 5 * interior[id] >= 4 * components.sizes[id];
            body && (!neutral || crosses_ruling[id] || clipped_tip)
        })
        .collect();
    // A dot may sit entirely above the clipped box. Attribute a compact mark
    // to this word when a stem directly below it already belongs to the word.
    // Work in the page writing direction even for a rotated photograph.
    if let WritingFrame::Page(direction) = writing {
        let bounds = Bounds::of(&page);
        let mut dots = Vec::new();
        for (id, &[l, t, r, b]) in components.bounds.iter().enumerate().skip(1) {
            let span = (r - l).max(b - t) as f32;
            if owned[id]
                || components.sizes[id] < 4
                || span > 0.22 * height
                || (r - l).min(b - t) * 4 < (r - l).max(b - t)
                || components.sizes[id] * 3 < (r - l) * (b - t)
                || !(t..b)
                    .any(|y| (l..r).any(|x| components.ids[y * w + x] == id && dark_pen[y * w + x]))
            {
                continue;
            }
            let c = direction.to_page((
                left as f32 + (l + r) as f32 * 0.5,
                top as f32 + (t + b) as f32 * 0.5,
            ));
            if c.0 < bounds.l
                || c.0 > bounds.r
                || c.1 < bounds.t - height * 0.25
                || c.1 > bounds.t + height * 0.18
            {
                continue;
            }
            let stem_at = |dx: f32, dy: f32| {
                let (x, y) = direction.to_photo((c.0 + dx, c.1 + dy));
                if x < left as f32
                    || x >= right as f32
                    || y < top as f32
                    || y >= bottom as f32
                    || !crate::split::inside(&quad.0, x, y)
                {
                    return None;
                }
                let stem = components.ids[(y as usize - top as usize) * w + x as usize - left as usize];
                (body_components[stem] && components.sizes[stem] > 2 * components.sizes[id])
                    .then_some(stem)
            };
            if has_supporting_stem(height, stem_at) {
                dots.push(id);
            }
        }
        for id in dots {
            owned[id] = true;
        }
    }
    // A pencil exit can fade gradually. Its outer pixels have no dark seed
    // nearby, yet still connect continuously to a dark letter in the core.
    // Check the whole faint component before attributing that exit to a word.
    let pale_tips = if neutral {
        let light = fringe.chunks_exact(w).map(|row| row.to_vec()).collect::<Vec<_>>();
        let light = label_components(&light);
        let mut anchors = vec![false; light.sizes.len()];
        let (across_x, across_y) = crate::split::turn(0., 1., writing.angle_or(0.));
        let mut letter_span = vec![(f32::INFINITY, f32::NEG_INFINITY); light.sizes.len()];
        let mut inside = vec![0usize; light.sizes.len()];
        let mut side_only = vec![true; light.sizes.len()];
        let mut reach = vec![[0f32; 4]; light.sizes.len()];
        let mut dark_reach = vec![[0f32; 4]; light.sizes.len()];
        for (k, &id) in light.ids.iter().enumerate().filter(|(_, id)| **id != 0) {
            let p = point(k);
            if crate::split::inside(&quad.0, p.x, p.y) {
                inside[id] += 1;
                // The dark interior must include a letter body. A detached
                // crossbar or a strip of ruling can also fade at one end.
                if dark_pen[k] {
                    let across = p.x * across_x + p.y * across_y;
                    let (lo, hi) = &mut letter_span[id];
                    *lo = lo.min(across);
                    *hi = hi.max(across);
                }
                if dark_pen[k] && !anchors[id] {
                    let strong = components.ids[k];
                    anchors[id] = anchored_in_core[strong] && seeded[strong]
                        && crate::split::inside(&core.0, p.x, p.y);
                }
                continue;
            }
            for (i, &(x, y, nx, ny)) in sides.iter().enumerate() {
                let over = (p.x - x) * nx + (p.y - y) * ny;
                if over <= 0. {
                    continue;
                }
                side_only[id] &= !horizontal[i] && over <= radius as f32;
                reach[id][i] = reach[id][i].max(over);
                if dark_pen[k] {
                    dark_reach[id][i] = dark_reach[id][i].max(over);
                }
            }
        }
        let eligible = light.bounds.iter().enumerate().map(|(id, &[l, t, r, b])| {
            // A dark crossbar can also cross a side. Only follow the faint
            // mask when the dark part stops measurably short of the tip.
            let fades = reach[id].iter().zip(dark_reach[id]).all(|(&end, dark_end)| {
                end == 0. || end - dark_end >= (end / 3.).max(2.5)
            });
            let (lo, hi) = letter_span[id];
            hi - lo >= 0.25 * height
                && l > 0 && t > 0 && r < w && b < pen_mask.len() && anchors[id] && side_only[id]
                && inside[id] < light.sizes[id] && 5 * inside[id] >= 4 * light.sizes[id] && fades
        }).collect::<Vec<_>>();
        Some((light.ids, eligible))
    } else { None };
    let mut fading_ends = Vec::new();
    let mut stroke = Vec::new();
    let mut outside = Vec::new();
    let mut inside_edge = Vec::new();
    // Lower-contrast pixels can finish the outline of an owned stroke,
    // but cannot bridge a blank space or lead it along a faint printed rule.
    for (k, &id) in components.ids.iter().enumerate() {
        if !pen_mask[k / w][k % w] && !fringe[k] {
            continue;
        }
        let p = point(k);
        if crate::split::inside(&quad.0, p.x, p.y) {
            // A centre inside the quad can still leave the edge of its
            // source pixel flush with the reader crop.
            if id != 0 && near_pen_core[k]
                && (owned[id] || (neutral && body_components[id] && anchored_in_core[id]
                    && interior[id] == components.sizes[id]))
                && sides.iter().any(|&(x, y, nx, ny)| {
                    (p.x - x) * nx + (p.y - y) * ny + 0.5 * (nx.abs() + ny.abs()) > -1.
                })
            {
                inside_edge.push(p);
            }
            continue;
        }
        if pale_tips.as_ref().is_some_and(|(ids, eligible)| eligible[ids[k]]) {
            fading_ends.push(p);
        }
        if id != 0 {
            if owned[id] {
                if near_pen_core[k] {
                    stroke.push(p);
                }
            } else {
                outside.push(p);
            }
        } else {
            let (x, y) = (k % w, k / w);
            let mut touches_pen = false;
            let mut touches_other = false;
            for yy in y.saturating_sub(1)..=(y + 1).min(pen_mask.len() - 1) {
                for xx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let near = components.ids[yy * w + xx];
                    if near != 0 {
                        touches_pen |= owned[near];
                        touches_other |= !owned[near];
                    }
                }
            }
            if touches_pen && !touches_other && near_pen_core[k] {
                stroke.push(p);
            }
        }
    }
    let allowed = |q: &Quad| {
        q.0.iter().all(|&(x, y)| {
            x >= 0. && x <= photo.width() as f32 && y >= 0. && y <= photo.height() as f32
        }) && !others.iter().enumerate().any(|(j, other)| {
            j != index
                && crate::detect::intersects(other, q)
                && stroke.iter().any(|p| {
                    crate::split::inside(&q.0, p.x, p.y) && crate::split::inside(&other.0, p.x, p.y)
                })
        })
    };
    let Some(expanded) = stroke_box::extend_to_strokes(quad, &stroke, height) else {
        inside_edge.extend_from_slice(&stroke);
        // A faint exit adjusts the edge of an otherwise settled word. Keep
        // the stronger pen measurement and subsequent row fits independent.
        let settled = stroke_box::enclose_pixel_tips(quad, &inside_edge).unwrap_or(quad);
        // Re-open only the affected end of the crop that would go to the reader.
        // Otherwise adding a stroke can change an unrelated paper-margin cut.
        if !fading_ends.is_empty() {
            let mut frame = writing.frame_of(&settled);
            frame.w += 2. * radius as f32;
            if let Some(bare_ruling) = super::ruling::exposed_pixels(photo, frame) {
                fading_ends.retain(|p| !bare_ruling(p.x, p.y));
            }
        }
        let candidate = (!fading_ends.is_empty()).then(|| {
            let trimmed = super::paper_margin::trim(photo, settled);
            let mut fitted = trimmed;
            for (end, &(x, y, nx, ny)) in sides.iter().enumerate() {
                if horizontal[end] { continue; }
                let tips: Vec<_> = fading_ends.iter().copied()
                    .filter(|p| (p.x - x) * nx + (p.y - y) * ny > 0.).collect();
                if let Some(q) = stroke_box::extend_one_end(fitted, &tips, end, radius as f32) {
                    fitted = q;
                }
            }
            (fitted != trimmed).then_some(fitted)
        }).flatten();
        if let Some(candidate) = candidate
            && allowed(&candidate)
            && !others.iter().enumerate().any(|(j, other)| j != index
                && crate::detect::intersects(other, &candidate)
                && fading_ends.iter().any(|p| crate::split::inside(&other.0, p.x, p.y)))
            && outside.iter().all(|p| {
                if !crate::split::inside(&candidate.0, p.x, p.y) {
                    return true;
                }
                let k = (p.y as u32 - top) as usize * w + (p.x as u32 - left) as usize;
                pale_tips.as_ref().is_some_and(|(ids, eligible)| eligible[ids[k]])
            })
        {
            return Some(Recovery::FadingEnd { settled, fitted: candidate });
        }
        let candidate = (settled != quad).then_some(settled)?;
        return (allowed(&candidate)
            && outside.iter().all(|p| !crate::split::inside(&candidate.0, p.x, p.y)))
            .then_some(Recovery::PixelTip(candidate));
    };
    let result = if !outside
        .iter()
        .any(|p| crate::split::inside(&expanded.0, p.x, p.y))
    {
        Some(expanded)
    } else if neutral {
        // Translating the entire edge to the descender can pick up ascenders
        // elsewhere along the row. Refit the enclosure around the old word ink
        // and the recovered stroke together, preserving ambiguous old marks.
        let mut preserve = stroke.clone();
        for (k, &visible) in fringe.iter().enumerate() {
            if visible {
                let p = point(k);
                if crate::split::inside(&quad.0, p.x, p.y) {
                    preserve.push(p);
                }
            }
        }
        let (intrusion, clear): (Vec<_>, Vec<_>) = outside
            .iter()
            .copied()
            .partition(|p| crate::split::inside(&expanded.0, p.x, p.y));
        let context = Bounds {
            l: left as f32,
            t: top as f32,
            r: right as f32,
            b: bottom as f32,
        };
        stroke_box::separate_neighbor(expanded, &preserve, &intrusion, &clear, context, height, 0)
    } else {
        None
    };
    let clear = result.filter(&allowed).or_else(|| {
        stroke_box::recover_clear_sides(quad, &stroke, 0.65 * height, &outside, allowed)
    });
    // Two distinct cursive words can interleave. A tip inside the other
    // word's detector quad can still be connected only to this word.
    let interleaved = || {
        let WritingFrame::Page(direction) = writing else { return None; };
        let mut neighbours = others.iter().enumerate().filter(|(j, q)| {
            *j != index && stroke.iter().any(|p| crate::split::inside(&q.0, p.x, p.y))
        });
        let (_, other) = neighbours.next()?;
        if neighbours.next().is_some() {
            return None;
        }
        // A local strip through the neighbouring word can make one connected
        // letter look like several fragments. Count ink in both complete words.
        let bounds = Bounds::of(other);
        let radius = (0.16 * height.min(Bounds::of(&writing.project(other)).h())).round().max(1.) as usize;
        let pad = (2 * radius) as f32;
        let x0 = (body.l.min(bounds.l) - pad).floor().max(0.) as u32;
        let y0 = (body.t.min(bounds.t) - pad).floor().max(0.) as u32;
        let x1 = (body.r.max(bounds.r) + pad).ceil().min(photo.width() as f32) as u32;
        let y1 = (body.b.max(bounds.b) + pad).ceil().min(photo.height() as f32) as u32;
        let (width, rows) = ((x1-x0) as usize, (y1-y0) as usize);
        if width == 0 || rows == 0 || (width as u64 * rows as u64) > crate::read_budget::MAX_READ_PIXELS {
            return None;
        }
        let gray = image::GrayImage::from_fn(width as u32, rows as u32, |x,y| {
            let [r,g,b] = photo.get_pixel(x0+x,y0+y).0.map(u32::from);
            image::Luma([((299*r + 587*g + 114*b + 500)/1000) as u8])
        });
        let mut contrast = super::paper_margin::local_paper(gray.as_raw(), width, rows, radius);
        for (paper, &v) in contrast.iter_mut().zip(gray.as_raw()) {
            *paper = paper.saturating_sub(v);
        }
        let contrast = image::GrayImage::from_raw(width as u32, rows as u32, contrast)?;
        let cutoff = imageproc::contrast::otsu_level(&contrast);
        let mask: Vec<Vec<_>> = contrast.as_raw().chunks_exact(width)
            .map(|row| row.iter().map(|&v| v > cutoff).collect()).collect();
        let pair = label_components(&mask);
        let pair_point = |k: usize| Point::new(
            x0 as f32 + (k%width) as f32 + 0.5, y0 as f32 + (k/width) as f32 + 0.5);
        let mut ours = vec![0usize; pair.sizes.len()];
        let mut theirs = ours.clone();
        for (k,&id) in pair.ids.iter().enumerate().filter(|(_,id)| **id != 0) {
            let p = pair_point(k);
            ours[id] += usize::from(crate::split::inside(&quad.0,p.x,p.y));
            theirs[id] += usize::from(crate::split::inside(&other.0,p.x,p.y));
        }
        let dominant = |counts: &[usize]| {
            let (id, &size) = counts.iter().enumerate().skip(1).max_by_key(|(_, n)| *n)?;
            (size > 0 && 5 * size >= 4 * counts.iter().sum::<usize>()).then_some(id)
        };
        let target = dominant(&ours)?;
        let peer = dominant(&theirs)?;
        if peer == target || theirs[target] == 0 || ours[target] <= theirs[target] || theirs[peer] <= ours[peer] {
            return None;
        }
        let [l,t,r,b] = pair.bounds[target];
        if l == 0 || t == 0 || r == width || b == rows {
            return None;
        }
        let to_page = |p: Point<f32>| {
            let (x, y) = direction.to_page((p.x, p.y));
            Point::new(x, y)
        };
        let mut target_pixels = Vec::new();
        let mut preserve = Vec::new();
        let mut foreign = Vec::new();
        for (k, &id) in pair.ids.iter().enumerate().filter(|(_,id)| **id != 0) {
            let p = pair_point(k);
            if id == target {
                target_pixels.push(to_page(p));
            }
            if id == target || (id != peer && crate::split::inside(&quad.0,p.x,p.y)) {
                preserve.push(to_page(p));
            } else {
                foreign.push((to_page(p),id));
            }
        }
        // Preserve the locally measured pale edges of letters in the old crop.
        for (k,_) in fringe.iter().enumerate().filter(|(_,v)| **v) {
            let p = point(k);
            if crate::split::inside(&quad.0,p.x,p.y) {
                let k = (p.y as u32 - y0) as usize * width + (p.x as u32 - x0) as usize;
                if pair.ids[k] != peer { preserve.push(to_page(p)); }
            }
        }
        // Include faded ends only where the first measurement follows this same component.
        for &p in &stroke {
            let x = p.x as i32 - x0 as i32;
            let y = p.y as i32 - y0 as i32;
            if (y-1..=y+1).filter(|&v| v >= 0 && v < rows as i32).any(|v|
                (x-1..=x+1).filter(|&u| u >= 0 && u < width as i32)
                    .any(|u| pair.ids[v as usize * width + u as usize] == target))
            {
                preserve.push(to_page(p));
            }
        }
        let hull = crate::detect::convex_hull(&preserve);
        let target_hull = crate::detect::convex_hull(&target_pixels);
        let outline: Vec<_> = target_hull.iter().map(|p| (p.x, p.y)).collect();
        if !foreign.iter().any(|(p, id)| *id == peer && crate::split::inside(&outline, p.x, p.y)) {
            return None;
        }
        let (mut l, mut r, mut t, mut b) = (f32::INFINITY,f32::NEG_INFINITY,f32::INFINITY,f32::NEG_INFINITY);
        for p in &hull {
            l = l.min(p.x); r = r.max(p.x); t = t.min(p.y); b = b.max(p.y);
        }
        let pad = radius as f32;
        let field = Bounds { l: l-pad, r: r+pad, t: t-pad, b: b+pad };
        foreign.retain(|(p, _)| p.x >= field.l && p.x <= field.r && p.y >= field.t && p.y <= field.b);
        // Every pixel inside the target hull occurs in every complete convex
        // crop. Count all other ink in the fit; an isolated dark paper pixel
        // cannot veto enclosing a whole letter. Third word boxes remain excluded.
        let neighbours: Vec<_> = foreign.iter().map(|(p,_)| *p).collect();
        let fit = writing.unproject(&stroke_box::enclosing_fit(&hull,&neighbours,field,Some(&[]))?);
        (fit.0.iter().all(|&(x,y)| x>=0. && y>=0. && x<=photo.width() as f32 && y<=photo.height() as f32)
            && !others.iter().enumerate().any(|(j,q)| j!=index && q!=other && crate::detect::intersects(&fit,q)))
            .then_some(fit)
    };
    if !allowed(&expanded) {
        if let Some(fit) = interleaved() {
            return Some(Recovery::Stroke(fit));
        }
    }
    clear.map(Recovery::Stroke)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inclined_dot_follows_one_continuous_stem_inside_its_word() {
        let stem = |x: f32, y: f32| y > 12. && (x + 0.75 * y).abs() < 1.5;
        assert!(follows_inclined_stem(40., |x, y| stem(x, y).then_some(1)));
        // Individual intersections with several unrelated strokes do not
        // establish a stem belonging to the word.
        assert!(!follows_inclined_stem(40., |x, y| {
            stem(x, y).then_some(y as usize)
        }));
    }
}
