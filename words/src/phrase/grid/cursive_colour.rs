//! Follow a connected, coloured handwritten word even where an abrupt shadow
//! changes its apparent brightness. Compare each pixel to the local paper.
use super::{Bounds, Quad, ink_width, paper_surface::PaperGrid, stroke_box};
use image::RgbImage;
use imageproc::point::Point;

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}
fn norm(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}
fn percentile(xs: &mut [f32], p: usize) -> f32 {
    let i = (xs.len() - 1) * p / 100;
    *xs.select_nth_unstable_by(i, f32::total_cmp).1
}
fn centre(values: &[[f32; 3]]) -> [f32; 3] {
    std::array::from_fn(|c| percentile(&mut values.iter().map(|v| v[c]).collect::<Vec<_>>(), 50))
}
struct Pixel {
    shade: f32,
    hue: [f32; 3],
    loss: [f32; 3],
    rgb: [u8; 3],
    paper: [f32; 3],
}

#[derive(Clone, Copy, PartialEq)]
enum ContactPixel {
    Paper,
    Word,
    OtherInk,
}

/// Trace the body of the pen in its two most distinct channels. The
/// outer colour fringe can break into islands at a crossing or run along
/// a printed line. Use the strong component for connectivity and admit
/// its attached photographed perimeter after the two loops are identified.
fn separate_contact(
    pixels: &[Pixel],
    dark: &[usize],
    bright_channel: usize,
    width: usize,
    across: impl Fn(usize) -> f32,
    surface: impl Fn(usize) -> [f32; 3],
    gaps: &[([f32; 2], usize)],
) -> Option<Vec<ContactPixel>> {
    let loss = |i: usize| {
        let bg = surface(i);
        std::array::from_fn(|k| bg[k] - f32::from(pixels[i].rgb[k]))
    };
    let measured = centre(&dark.iter().map(|&i| loss(i)).collect::<Vec<_>>());
    let absorbed = (0..3).max_by(|&i, &j| measured[i].total_cmp(&measured[j]))?;
    let saturation = measured[absorbed] - measured[bright_channel];
    if measured[absorbed] < 35. || saturation < 15. {
        return None;
    }
    let density: Vec<_> = (0..pixels.len())
        .map(|i| {
            let v: [f32; 3] = loss(i);
            (v[absorbed] / measured[absorbed]).min((v[absorbed] - v[bright_channel]) / saturation)
        })
        .collect();
    for threshold in [0.48, 0.56, 0.40] {
        let parts = ink_width::label_components(
            &density
                .chunks_exact(width)
                .map(|row| row.iter().map(|&v| v > threshold).collect())
                .collect::<Vec<_>>(),
        );
        let mut counts = vec![0; parts.sizes.len()];
        for &i in dark {
            counts[parts.ids[i]] += 1;
        }
        let Some((id, count)) = counts.iter().enumerate().skip(1).max_by_key(|(_, n)| *n) else {
            continue;
        };
        if count * 100 < 62 * dark.len() {
            continue;
        }
        let core: Vec<_> = parts.ids.iter().map(|&k| k == id).collect();
        let height = pixels.len() / width;
        let mut owned: Vec<_> = (0..pixels.len())
            .map(|i| {
                let (x, y) = (i % width, i / width);
                core[i]
                    || density[i] > 0.20
                        && (y.saturating_sub(2)..=(y + 2).min(height - 1)).any(|yy| {
                            (x.saturating_sub(2)..=(x + 2).min(width - 1))
                                .any(|xx| core[yy * width + xx])
                        })
            })
            .collect();
        let Some(skeleton) = super::cursive_paths::centreline(core, width) else {
            continue;
        };
        let complete = gaps.iter().all(|&(centres, side)| {
            let Some(side_pixels) =
                super::cursive_paths::between_rows(&skeleton, width, &across, centres, side)
            else {
                return false;
            };
            for (belongs, yes) in owned.iter_mut().zip(side_pixels) {
                *belongs &= yes;
            }
            true
        });
        if complete {
            return Some(
                owned
                    .into_iter()
                    .enumerate()
                    .map(|(i, yes)| {
                        if yes {
                            ContactPixel::Word
                        } else if parts.ids[i] != 0 {
                            ContactPixel::OtherInk
                        } else {
                            ContactPixel::Paper
                        }
                    })
                    .collect(),
            );
        }
    }
    None
}

pub(in crate::phrase) fn recover(
    photo: &RgbImage,
    boxes: &[Quad],
    index: usize,
    permits: impl Fn(Quad) -> bool,
) -> Option<Quad> {
    measure(photo, boxes, index, &permits, None).or_else(|| {
        let pitch = bracketed_row_spacing(boxes, index)?;
        measure(photo, boxes, index, &permits, Some(pitch))
    })
}

/// When the detector sees just the middle of a word, its height no longer
/// measures the scale of the writing. Take that scale from the rows around
/// it, requiring both to overlap the fragment along the writing direction.
fn bracketed_row_spacing(boxes: &[Quad], index: usize) -> Option<(f32, [usize; 2])> {
    let q = boxes[index];
    let [a, b, c, d] = q.0;
    let dx = b.0 + c.0 - a.0 - d.0;
    let dy = b.1 + c.1 - a.1 - d.1;
    let length = dx.hypot(dy);
    if length < 1. {
        return None;
    }
    let (ux, uy) = (dx / length, dy / length);
    let bounds = |quad: Quad| {
        Bounds::of(&Quad(
            quad.0.map(|(x, y)| (ux * x + uy * y, ux * y - uy * x)),
        ))
    };
    let row = bounds(q);
    let mut gaps = [f32::INFINITY; 2];
    let mut neighbours = [index; 2];
    for (j, &other) in boxes.iter().enumerate() {
        let adjacent = bounds(other);
        let shared = adjacent.r.min(row.r) - adjacent.l.max(row.l);
        if j != index && shared >= 0.5 * row.w().min(adjacent.w()) {
            let dy = adjacent.y() - row.y();
            let side = usize::from(dy > 0.);
            if dy.abs() < gaps[side] {
                gaps[side] = dy.abs();
                neighbours[side] = j;
            }
        }
    }
    let near = gaps[0].min(gaps[1]);
    let far = gaps[0].max(gaps[1]);
    (far.is_finite() && near >= 1.2 * row.h() && far <= 1.8 * near)
        .then_some(((near + far) * 0.5, neighbours))
}

fn measure(
    photo: &RgbImage,
    boxes: &[Quad],
    index: usize,
    permits: &impl Fn(Quad) -> bool,
    rows: Option<(f32, [usize; 2])>,
) -> Option<Quad> {
    let row_spacing = rows.map(|(pitch, _)| pitch);
    let q = boxes[index];
    let [a, b, c, d] = q.0;
    let dx = b.0 + c.0 - a.0 - d.0;
    let dy = b.1 + c.1 - a.1 - d.1;
    let len = dx.hypot(dy);
    if len < 1. {
        return None;
    }
    let u = (dx / len, dy / len);
    let along = |(x, y): (f32, f32)| x * u.0 + y * u.1;
    let proj = q.0.map(along);
    let width = proj.into_iter().fold(f32::NEG_INFINITY, f32::max)
        - proj.into_iter().fold(f32::INFINITY, f32::min);
    let area = |(q, r, s, t): ((f32, f32), (f32, f32), (f32, f32), (f32, f32))| {
        ((s.0 - q.0) * (t.1 - r.1) - (s.1 - q.1) * (t.0 - r.0)).abs() * 0.5
    };
    let height = area((a, b, c, d)) / width;
    if height < 16. || height >= width {
        return None;
    }
    let b = Bounds::of(&q);
    // Check for a chromatic pen before measuring three planes at native resolution.
    let stride = (height / 22.).round().max(1.) as usize;
    let rgb_at = |x: u32, y: u32| {
        photo
            .get_pixel(x.min(photo.width() - 1), y.min(photo.height() - 1))
            .0
    };
    // A nearly neutral sheet can have a slight cast in the same direction
    // as the ink. Compare how much more strongly the stroke favours that
    // channel than the paper does.
    let distinct_pen = |bg: [f32; 3], rgb: [u8; 3], c: usize, difference: f32| {
        let paper_range = bg.into_iter().fold(f32::NEG_INFINITY, f32::max)
            - bg.into_iter().fold(f32::INFINITY, f32::min);
        (0..3).any(|j| {
            j != c
                && (bg[j] >= bg[c] || (row_spacing.is_some() && paper_range < 12.))
                && f32::from(rgb[c]) - f32::from(rgb[j]) > difference + (bg[c] - bg[j]).max(0.)
        })
    };
    let mut found = false;
    'sample: for y in (b.t.max(0.) as u32..(b.b.ceil() as u32).min(photo.height())).step_by(stride)
    {
        for x in (b.l.max(0.) as u32..(b.r.ceil() as u32).min(photo.width())).step_by(stride) {
            if !crate::split::inside(&q.0, x as f32 + 0.5, y as f32 + 0.5) {
                continue;
            }
            let rgb = rgb_at(x, y);
            let c = (0..3).max_by_key(|&c| rgb[c])?;
            if rgb[c] - rgb.iter().min()? < 9 {
                continue;
            }
            let r = (0.16 * height) as u32;
            for (xx, yy) in [
                (x.saturating_sub(r), y),
                (x + r, y),
                (x, y.saturating_sub(r)),
                (x, y + r),
            ] {
                let bg = rgb_at(xx, yy);
                if bg[c] > rgb[c].saturating_add(35) && distinct_pen(bg.map(f32::from), rgb, c, 7.)
                {
                    found = true;
                    break 'sample;
                }
            }
        }
    }
    if !found {
        return None;
    }
    let pad = row_spacing.map_or(0.72 * height, |pitch| 1.5 * pitch);
    let l = (b.l - pad).floor().max(0.) as u32;
    let t = (b.t - pad).floor().max(0.) as u32;
    let r = ((b.r + pad).ceil() as u32).min(photo.width());
    let bottom = ((b.b + pad).ceil() as u32).min(photo.height());
    let w = r.checked_sub(l)? as usize;
    let h = bottom.checked_sub(t)? as usize;
    let size = w.checked_mul(h)?;
    if w == 0 || h == 0 || size > crate::read_budget::MAX_READ_PIXELS as usize {
        return None;
    }
    let step = (0.14 * height).round().clamp(4., 24.) as usize;
    let grid = PaperGrid::sample(photo, (l, t), w, h, step, (step * 2) as i32);
    let point = |i: usize| {
        Point::new(
            l as f32 + (i % w) as f32 + 0.5,
            t as f32 + (i / w) as f32 + 0.5,
        )
    };
    let mut inside = Vec::with_capacity(size);
    let mut shades = Vec::new();
    let pixels: Vec<_> = (0..size)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let bg = grid.at(x, y);
            let rgb = rgb_at(l + x as u32, t + y as u32);
            let ratios: [f32; 3] = std::array::from_fn(|c| (rgb[c] as f32 + 3.) / (bg[c] + 3.));
            let density = ratios.map(|v| -v.ln());
            let shade = density.iter().sum::<f32>() / 3.;
            let loss = ratios.map(|v| 1. - v);
            let mean = (loss.iter().sum::<f32>() / 3.).max(0.03);
            let p = point(i);
            let within = crate::split::inside(&q.0, p.x, p.y);
            inside.push(within);
            if within {
                shades.push(shade);
            }
            Pixel {
                shade,
                hue: density.map(|v| shade - v),
                loss: loss.map(|v| v / mean - 1.),
                rgb,
                paper: bg,
            }
        })
        .collect();
    if shades.len() < 32 {
        return None;
    }
    let cutoff = percentile(&mut shades, 94).max(0.25);
    let dark: Vec<_> = (0..size)
        .filter(|&i| inside[i] && pixels[i].shade >= cutoff)
        .collect();
    if dark.len() < 32 {
        return None;
    }
    let hue = centre(&dark.iter().map(|&i| pixels[i].hue).collect::<Vec<_>>());
    let mag = norm(hue);
    if mag < 0.16 {
        return None;
    }
    let c = (0..3).max_by(|&a, &b| hue[a].total_cmp(&hue[b]))?;
    // A reddish ruling and a pencil can both be darker than yellow paper.
    // Require the measured core itself to favour a different channel from
    // its substrate before using colour alone to join the word.
    if dark
        .iter()
        .filter(|&&i| {
            let p = &pixels[i];
            distinct_pen(p.paper, p.rgb, c, 6.)
        })
        .count()
        * 2
        < dark.len()
    {
        return None;
    }
    let axis = hue.map(|h| h / mag);
    let matches = |p: &Pixel, weak: bool| {
        let proj = dot(p.hue, axis);
        let err = norm(std::array::from_fn(|j| p.hue[j] - proj * axis[j]));
        if weak {
            p.shade > 0.13 && proj > 0.08 * mag && err < 0.15 + 0.6 * proj
        } else {
            p.shade > 0.28 && proj > 0.3 * mag && err < 0.13 + 0.4 * proj
        }
    };
    let refs: Vec<_> = dark
        .iter()
        .filter(|&&i| matches(&pixels[i], false))
        .map(|&i| pixels[i].loss)
        .collect();
    if refs.len() < 25 {
        return None;
    }
    let signature = centre(&refs);
    let error = |loss: [f32; 3]| norm(std::array::from_fn(|j| loss[j] - signature[j]));
    let tolerance =
        (2. * percentile(&mut refs.iter().copied().map(error).collect::<Vec<_>>(), 80)).max(0.024);
    let seed: Vec<_> = pixels
        .iter()
        .map(|p| matches(p, false) && error(p.loss) <= tolerance)
        .collect();
    let comp = ink_width::label_components(
        &pixels
            .chunks_exact(w)
            .map(|row| {
                row.iter()
                    .map(|p| {
                        matches(p, true)
                            && error(p.loss) <= 1.6 * tolerance + 0.018
                            && (row_spacing.is_none() || p.shade > 0.2 * cutoff)
                    })
                    .collect()
            })
            .collect::<Vec<_>>(),
    );
    let mut votes = vec![0; comp.sizes.len()];
    for &i in &dark {
        if seed[i] {
            votes[comp.ids[i]] += 1;
        }
    }
    let (id, &count) = votes.iter().enumerate().skip(1).max_by_key(|&(_, v)| v)?;
    if count * 100 < 62 * dark.len() {
        return None;
    }
    let mut partition: Option<Vec<ContactPixel>> = None;
    if let Some((pitch, neighbours)) = rows {
        let across = |i| {
            let p = point(i);
            u.0 * p.y - u.1 * p.x
        };
        let strong: Vec<_> = (0..size)
            .filter(|&i| comp.ids[i] == id && seed[i])
            .collect();
        let mut samples: Vec<_> = strong
            .iter()
            .copied()
            .filter(|&i| inside[i])
            .map(across)
            .collect();
        if samples.is_empty() {
            return None;
        }
        let centre = percentile(&mut samples, 50);
        let mut gaps = Vec::new();
        for (side, j) in neighbours.into_iter().enumerate() {
            let peer = boxes[j];
            let mut samples = Vec::new();
            let mut left = f32::INFINITY;
            let mut right = f32::NEG_INFINITY;
            for &i in &strong {
                let p = point(i);
                if crate::split::inside(&peer.0, p.x, p.y) {
                    let x = along((p.x, p.y));
                    left = left.min(x);
                    right = right.max(x);
                    samples.push(across(i));
                }
            }
            if samples.len() < 25 || right - left < 0.35 * width.min(Bounds::of(&peer).w()) {
                continue;
            }
            let other = percentile(&mut samples, 50);
            let gap = if side == 0 {
                centre - other
            } else {
                other - centre
            };
            if !(0.55 * pitch..1.55 * pitch).contains(&gap) {
                continue;
            }
            let centres = if side == 0 {
                [other, centre]
            } else {
                [centre, other]
            };
            gaps.push((centres, 1 - side));
        }
        if !gaps.is_empty() {
            // At a junction two strokes can fill the small colour sampler. Measure
            // their substrate on the surrounding paper at the scale of the row.
            let step = (pitch * 0.12).round().clamp(4., 24.) as usize;
            let surface =
                PaperGrid::sample(photo, (l, t), w, h, step, (0.3 * pitch).round() as i32);
            partition = Some(separate_contact(
                &pixels,
                &dark,
                c,
                w,
                across,
                |i| surface.at(i % w, i / w),
                &gaps,
            )?);
        }
    }
    let owned = |i: usize| {
        partition
            .as_ref()
            .map_or(comp.ids[i] == id, |mask| mask[i] == ContactPixel::Word)
    };
    let [x0, y0, x1, y1] = comp.bounds[id];
    if (x0 == 0 || y0 == 0 || x1 == w || y1 == h)
        && (partition.is_none()
            || (0..size).any(|i| {
                owned(i) && (i % w == 0 || i % w + 1 == w || i / w == 0 || i / w + 1 == h)
            }))
    {
        return None;
    }
    let mut left = f32::INFINITY;
    let mut right = f32::NEG_INFINITY;
    let mut exterior = 0;
    let mut outside_ends = [0usize; 2];
    let start = proj.into_iter().fold(f32::INFINITY, f32::min);
    let end = proj.into_iter().fold(f32::NEG_INFINITY, f32::max);
    let transverse = q.0.map(|(x, y)| u.0 * y - u.1 * x);
    let top = transverse.into_iter().fold(f32::INFINITY, f32::min);
    let base = transverse.into_iter().fold(f32::NEG_INFINITY, f32::max);
    let gap = |p: Point<f32>| {
        q.0.iter()
            .zip(q.0.iter().cycle().skip(1))
            .map(|(&(x, y), &(xx, yy))| {
                ((xx - x) * (p.y - y) - (yy - y) * (p.x - x)) / (xx - x).hypot(yy - y)
            })
            .fold(f32::INFINITY, f32::min)
    };
    for i in (0..size).filter(|&i| owned(i)) {
        let p = point(i);
        if inside[i] && seed[i] {
            let x = along((p.x, p.y));
            left = left.min(x);
            right = right.max(x);
        }
        if !inside[i] {
            let g = gap(p);
            // Row spacing limits travel across rows. A long flourish can run
            // along its own row until the connected pen runs out.
            let crosses_row = row_spacing.map_or(g < -0.45 * height, |pitch| {
                let y = u.0 * p.y - u.1 * p.x;
                y < top - pitch || y > base + pitch
            });
            if crosses_row {
                return None;
            }
            if seed[i] && g < -2. {
                exterior += 1;
                let x = along((p.x, p.y));
                outside_ends[0] += usize::from(x < start - 0.15 * height);
                outside_ends[1] += usize::from(x > end + 0.15 * height);
            }
        }
    }
    let ends = if partition.is_some() {
        outside_ends.into_iter().max()?
    } else {
        outside_ends.into_iter().min()?
    };
    if right - left < 0.69 * width || (row_spacing.is_some() && ends < 8) {
        return None;
    }
    let mut overlap = vec![(0usize, 0usize); comp.sizes.len()];
    for i in (0..size).filter(|&i| seed[i]) {
        let e = &mut overlap[comp.ids[i]];
        if inside[i] {
            e.0 += 1;
        } else {
            e.1 += 1;
        }
    }
    let mut ink = Vec::new();
    let mut other = Vec::new();
    let mut other_pen = Vec::new();
    // For an otherwise complete word, only remove a corner when the pixels
    // it would lose are visibly paper or belong to a separate pen stroke.
    let tightening = exterior < 3;
    let mut uncertain = Vec::new();
    for i in 0..size {
        let k = comp.ids[i];
        let measured_other = partition
            .as_ref()
            .is_some_and(|mask| mask[i] == ContactPixel::OtherInk);
        let p = point(i);
        if tightening && inside[i] && k == 0 && pixels[i].shade > 0.13 {
            uncertain.push(p);
        }
        if owned(i) {
            if !inside[i]
                && boxes.iter().enumerate().any(|(j, b)| {
                    j != index && {
                        let centre =
                            b.0.map(|(x, y)| (x * 0.25, y * 0.25))
                                .into_iter()
                                .fold((0., 0.), |(x, y), (a, b)| (x + a, y + b));
                        let yy = |x, y| u.0 * (y - centre.1) - u.1 * (x - centre.0);
                        let span =
                            b.0.map(|(x, y)| yy(x, y).abs())
                                .into_iter()
                                .fold(0., f32::max);
                        crate::split::inside(&b.0, p.x, p.y) && yy(p.x, p.y).abs() < 0.32 * span
                    }
                })
            {
                return None;
            }
            ink.push(p);
        } else if k != id && k != 0 && inside[i] && overlap[k].0 >= overlap[k].1 {
            ink.push(p);
        } else if seed[i]
            || measured_other
            || pixels[i].shade > 0.52
            || (row_spacing.is_some() && k != 0 && pixels[i].shade >= 0.4 * cutoff)
        {
            other.push(p);
            if seed[i] || measured_other || (row_spacing.is_some() && k != 0) {
                other_pen.push(p);
            }
        }
    }
    if tightening {
        // An already enclosed word can lose a clear strip of paper without
        // introducing a new pointed corner outside the measured reader crop.
        ink.extend(uncertain);
        let fit = stroke_box::trim_clear_strips(q, &ink)?;
        let [a, b, c, d] = fit.0;
        return (area((a, b, c, d)) < 0.95 * width * height && permits(fit)).then_some(fit);
    }
    // A tangent to the last stroke can intersect the top edge far beyond
    // the word. Limit each corner to the measured span of the handwriting
    // along and across the row, while searching for four separating sides.
    let project = |p: Point<f32>| Point::new(along((p.x, p.y)), u.0 * p.y - u.1 * p.x);
    let hull = crate::detect::convex_hull(&ink.iter().copied().map(project).collect::<Vec<_>>());
    let mut frame = Bounds {
        l: f32::INFINITY,
        r: f32::NEG_INFINITY,
        t: f32::INFINITY,
        b: f32::NEG_INFINITY,
    };
    for p in &hull {
        frame.l = frame.l.min(p.x);
        frame.r = frame.r.max(p.x);
        frame.t = frame.t.min(p.y);
        frame.b = frame.b.max(p.y);
    }
    let context = Bounds {
        l: l as f32,
        r: r as f32,
        t: t as f32,
        b: bottom as f32,
    };
    let free = stroke_box::enclosing_fit(&ink, &other, context, Some(&[]));
    let margin = 2.0 + 0.025 * height;
    let hull_in_photo: Vec<_> = hull
        .iter()
        .map(|p| (u.0 * p.x - u.1 * p.y, u.1 * p.x + u.0 * p.y))
        .collect();
    let corner_span = row_spacing.map_or(margin + 0.15 * height, |pitch| 0.25 * pitch);
    // A descender inside a word's convex outline is unavoidable. A corner
    // reaching past that outline can collect an entirely separate letter.
    // Prefer a complete fit that leaves those remote strokes on their own row.
    let mut distant = Vec::new();
    if row_spacing.is_some() {
        for p in other_pen.iter().copied().map(project) {
            if p.x < frame.l - corner_span
                || p.x > frame.r + corner_span
                || p.y < frame.t - corner_span
                || p.y > frame.b + corner_span
            {
                continue;
            }
            if hull.iter().zip(hull.iter().cycle().skip(1)).any(|(a, b)| {
                let (dx, dy) = (b.x - a.x, b.y - a.y);
                dy * (p.x - a.x) - dx * (p.y - a.y) > height / 3. * dx.hypot(dy)
            }) {
                distant.push(p);
            }
        }
    }
    let field_fit = |end_margin: f32, row_margin: f32| {
        let field = Bounds {
            l: frame.l - end_margin,
            r: frame.r + end_margin,
            t: frame.t - row_margin,
            b: frame.b + row_margin,
        };
        let obstacles = if partition.is_some() {
            &other_pen
        } else {
            &other
        };
        let obstacles: Vec<_> = obstacles
            .iter()
            .copied()
            .map(project)
            .filter(|p| p.x >= field.l && p.x <= field.r && p.y >= field.t && p.y <= field.b)
            .collect();
        let fitted = if row_spacing.is_some() {
            match stroke_box::enclosing_word(&hull, &obstacles, field, &distant) {
                None if !distant.is_empty() => {
                    stroke_box::enclosing_word(&hull, &obstacles, field, &[])
                }
                fit => fit,
            }
        } else {
            stroke_box::enclosing_fit(&hull, &obstacles, field, Some(&[]))
        }?;
        Some(Quad(
            fitted
                .0
                .map(|(x, y)| (u.0 * x - u.1 * y, u.1 * x + u.0 * y)),
        ))
    };
    // Every fit encloses the same measured word. First exclude ink from
    // other pen strokes, then keep the corners close to the ends of the word.
    let contacts = partition.is_some();
    let around_ends = if contacts {
        field_fit(margin, corner_span)
    } else {
        None
    };
    let between_rows = if contacts {
        field_fit(corner_span, margin)
    } else {
        None
    };
    [
        free,
        field_fit(margin, margin),
        field_fit(corner_span, corner_span),
        around_ends,
        between_rows,
    ]
    .into_iter()
    .flatten()
    .filter_map(|mut fit| {
        if fit
            .0
            .iter()
            .any(|&(x, y)| x < context.l || x > context.r || y < context.t || y > context.b)
        {
            return None;
        }
        stroke_box::align_corners(&mut fit, &q);
        if partition.is_some() {
            fit = super::paper_margin::trim_empty_corners(
                None,
                fit,
                &hull_in_photo,
                std::f32::consts::FRAC_1_SQRT_2,
                false,
            );
        }
        let [a, b, c, d] = fit.0;
        let h0 = (d.0 - a.0).hypot(d.1 - a.1);
        let h1 = (c.0 - b.0).hypot(c.1 - b.1);
        let size = area((a, b, c, d));
        let max_area = row_spacing.map_or(1.2 * width * height, |pitch| {
            (frame.w() + 2. * margin) * (frame.h() + 2. * margin).min(1.6 * pitch)
        });
        if (partition.is_none() && h0.min(h1) < 0.4 * h0.max(h1))
            || size > max_area
            || !permits(fit)
        {
            return None;
        }
        let foreign = other_pen
            .iter()
            .filter(|p| crate::split::inside(&fit.0, p.x, p.y))
            .count();
        let excess: f32 = fit
            .0
            .into_iter()
            .map(|(x, y)| {
                let p = project(Point::new(x, y));
                (frame.l - p.x).max(p.x - frame.r).max(0.)
                    + (frame.t - p.y).max(p.y - frame.b).max(0.)
            })
            .sum();
        if row_spacing.is_some()
            && fit.0.iter().any(|&(x, y)| {
                let p = project(Point::new(x, y));
                p.x < frame.l - corner_span
                    || p.x > frame.r + corner_span
                    || p.y < frame.t - corner_span
                    || p.y > frame.b + corner_span
            })
        {
            return None;
        }
        let local = fit.0.map(|(x, y)| (along((x, y)), u.0 * y - u.1 * x));
        let remote = distant
            .iter()
            .filter(|p| crate::split::inside(&local, p.x, p.y))
            .count();
        let (first, second) = if partition.is_some() {
            (size, excess)
        } else {
            (excess, size)
        };
        Some((remote, foreign, first, second, fit))
    })
    .min_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.total_cmp(&b.2))
            .then_with(|| a.3.total_cmp(&b.3))
    })
    .map(|(_, _, _, _, fit)| fit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;
    use imageproc::drawing::draw_line_segment_mut;

    #[test]
    fn recover_a_connected_word_across_both_ends_until_it_enters_another_row() {
        let row = |l, t, r, b| Quad([(l, t), (r, t), (r, b), (l, b)]);
        let rows = [
            row(50., 35., 162., 56.),
            row(80., 80., 139., 99.),
            row(50., 123., 164., 145.),
        ];
        let mut photo = RgbImage::from_pixel(220, 180, Rgb([207, 209, 212]));
        let pen = Rgb([28, 45, 125]);
        let letters = [
            (55., 94.),
            (76., 80.),
            (84., 70.),
            (90., 91.),
            (99., 85.),
            (109., 92.),
            (119., 83.),
            (125., 107.),
            (133., 91.),
            (146., 77.),
            (156., 90.),
            (164., 84.),
        ];
        let draw = |photo: &mut RgbImage, a: (f32, f32), b: (f32, f32)| {
            for dy in [-1., 0., 1.] {
                draw_line_segment_mut(photo, (a.0, a.1 + dy), (b.0, b.1 + dy), pen);
            }
        };
        for pair in letters.windows(2) {
            draw(&mut photo, pair[0], pair[1]);
        }
        let fit = recover(&photo, &rows, 1, |_| true).expect("the pen ends in the same row");
        for (x, y) in letters {
            assert!(crate::split::inside(&fit.0, x + 0.5, y + 0.5));
        }
        draw(&mut photo, (119., 83.), (119., 46.));
        assert!(recover(&photo, &rows, 1, |_| true).is_none());
    }
}
