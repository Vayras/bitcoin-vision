//! Identify printed ruling from exposed line segments beside the handwriting.
use super::*;

/// Printed ruling can be darker than faint handwriting and can begin
/// inside a crop. Where their colours separate, remove only long thin
/// components of the *other* ink. A different-coloured letter or a small
/// mark alone cannot establish a rule. The reader still sees the photo.
pub(super) fn strip_different_ink(
    photo: &RgbImage,
    frame: Frame,
    body: Bounds,
    ink: &mut [Vec<bool>],
) -> usize {
    let h = ink.len();
    let Some(w) = ink.first().map(Vec::len) else {
        return 0;
    };
    let (ox, oy) = (w as f32 / 2., h as f32 / 2.);
    let (s, c) = frame.angle.to_radians().sin_cos();
    let colour = |x: usize, y: usize| {
        let (x, y) = (x as f32 + 0.5 - ox, y as f32 + 0.5 - oy);
        let (px, py) = (frame.cx + x * c + y * s, frame.cy - x * s + y * c);
        if px < 0. || py < 0. || px >= photo.width() as f32 || py >= photo.height() as f32 {
            return None;
        }
        let [r, g, b] = photo.get_pixel(px as u32, py as u32).0.map(i16::from);
        Some([r - g, g - b, b - r])
    };
    let mut samples: [Vec<i16>; 3] = Default::default();
    for (y, row) in ink.iter().enumerate() {
        let cy = y as f32 + 0.5 - oy;
        if cy < body.t + 0.25 * body.h() || cy > body.b - 0.25 * body.h() {
            continue;
        }
        for (x, &dark) in row.iter().enumerate() {
            let cx = x as f32 + 0.5 - ox;
            if dark && cx >= body.l && cx < body.r {
                if let Some(value) = colour(x, y) {
                    for (channel, v) in samples.iter_mut().zip(value) {
                        channel.push(v);
                    }
                }
            }
        }
    }
    if samples[0].len() < 20 {
        return 0;
    }
    let pen = samples.map(|mut channel| {
        let n = channel.len();
        channel.sort_unstable();
        let centre = channel[n / 2];
        let spread = channel[3 * n / 4] - channel[n / 4];
        (centre, (3 * spread).max(24))
    });
    let mut different = Vec::with_capacity(h);
    let mut n_different = 0;
    for (y, row) in ink.iter().enumerate() {
        let mask = row
            .iter()
            .enumerate()
            .map(|(x, &dark)| {
                dark && colour(x, y).is_some_and(|pixel| {
                    pen.iter()
                        .zip(pixel)
                        .any(|(&(centre, limit), v)| (centre - v).abs() > limit)
                })
            })
            .collect::<Vec<_>>();
        n_different += mask.iter().filter(|&&v| v).count();
        different.push(mask);
    }
    if (n_different as f32) < body.h() {
        return 0;
    }
    let components = ink_width::label_components(&different);
    let ruled: Vec<_> = components
        .bounds
        .iter()
        .enumerate()
        .map(|(id, &[l, t, r, b])| {
            let (width, height) = ((r - l) as f32, (b - t) as f32);
            if id == 0 {
                return false;
            }
            let thin = (0.09 * body.h()).max(2.);
            if width >= body.h()
                && height <= 0.18 * width
                && components.sizes[id] as f32 <= width * thin
            {
                return true;
            }
            // An adaptive threshold can break a pale notebook margin into
            // letter-height pieces. Examine the original colour on both
            // extensions before treating an isolated upright as printed ink.
            if height < 0.45 * body.h()
                || width > 0.18 * height
                || components.sizes[id] as f32 > height * thin
                || !(r as f32 <= ox + body.l || l as f32 >= ox + body.r)
            {
                return false;
            }
            let centre = |y: usize| {
                let mut xs = (l..r).filter(|&x| components.ids[y * w + x] == id);
                let first = xs.next()?;
                Some((first + xs.last().unwrap_or(first)) as f32 / 2.)
            };
            let (Some(first), Some(last)) = (centre(t), centre(b - 1)) else {
                return false;
            };
            let slope = (last - first) / (height - 1.).max(1.);
            let flank = thin.ceil() as usize + 2;
            let strength = |y: usize| {
                let x = (first + slope * (y as f32 - t as f32)).round() as isize;
                if x < flank as isize || x + flank as isize >= w as isize {
                    return false;
                }
                let x = x as usize;
                let (Some(left), Some(right)) = (colour(x - flank, y), colour(x + flank, y)) else {
                    return false;
                };
                (x.saturating_sub(2)..=(x + 2).min(w - 1)).any(|u| {
                    colour(u, y).is_some_and(|v| {
                        (0..3).any(|c| {
                            let lo = left[c].min(right[c]);
                            let hi = left[c].max(right[c]);
                            v[c] < lo - 16 || v[c] > hi + 16
                        })
                    })
                })
            };
            let reach = (body.h() * 0.5).ceil() as usize;
            t >= reach
                && b + reach <= h
                && (0..reach).filter(|&i| strength(t - 1 - i)).count() * 5 >= 4 * reach
                && (0..reach).filter(|&i| strength(b + i)).count() * 5 >= 4 * reach
        })
        .collect();
    // A pen stem divides a printed line into two colour components. The
    // second piece can be shorter than a letter at the end of the field.
    // Recognize the continuation only across an inked crossing of the same
    // band. Preserve the intervening pen pixels.
    let mut segments = ruled.clone();
    let crossing_width = (0.09 * body.h()).ceil().max(2.) as usize;
    for (id, &[l, t, r, b]) in components.bounds.iter().enumerate().skip(1) {
        if ruled[id] || r - l <= b - t || b - t > crossing_width {
            continue;
        }
        segments[id] =
            components
                .bounds
                .iter()
                .enumerate()
                .skip(1)
                .any(|(source, &[sl, st, sr, sb])| {
                    if !ruled[source] || sr - sl <= sb - st {
                        return false;
                    }
                    let (a, z) = if sr <= l {
                        (sr, l)
                    } else if r <= sl {
                        (r, sl)
                    } else {
                        return false;
                    };
                    let top = t.max(st);
                    let bottom = b.min(sb);
                    top > 0
                        && bottom < h
                        && top < bottom
                        && a < z
                        && z - a <= crossing_width
                        && (a..z).all(|x| (top..bottom).any(|y| ink[y][x]))
                        && (a..z).any(|x| ink[top - 1][x] && ink[bottom][x])
                });
    }
    // At the intersection of two inks, their mixed colour can resemble the
    // form. Preserve a short crossing where the same column has continuous
    // pen ink immediately above and below a measured horizontal rule.
    let mut removed = 0;
    let thin = (0.09 * body.h()).ceil().max(2.) as usize;
    for x in 0..w {
        let mut y = 0;
        while y < h {
            let id = components.ids[y * w + x];
            if !segments[id] {
                y += 1;
                continue;
            }
            let start = y;
            while y < h && components.ids[y * w + x] == id {
                y += 1;
            }
            let [l, t, r, b] = components.bounds[id];
            let pen_at = |row: usize| ink[row][x] && !different[row][x];
            if r - l > b - t
                && y - start <= thin
                && start >= 2
                && y + 1 < h
                && pen_at(start - 1)
                && pen_at(start - 2)
                && pen_at(y)
                && pen_at(y + 1)
            {
                continue;
            }
            for row in &mut ink[start..y] {
                row[x] = false;
            }
            removed += y - start;
        }
    }
    removed
}

/// A printed field can end inside the context window. Two parallel, thin
/// traces in successive rows corroborate ruling even without a second paper
/// margin. Ignore its exposed continuation beyond the detector box while
/// following strokes. Keep crossings and the entire original word body.
pub(super) fn strip_field_extension(crop: &GrayImage, body: Bounds, ink: &mut [Vec<bool>]) -> bool {
    let (w, h) = (crop.width() as usize, crop.height() as usize);
    let x_offset = (w - ink[0].len()) / 2;
    let mut removed = false;
    let unit = body.h();
    let edge = (w as f32 * 0.5 + body.r).ceil() as usize;
    let x1 = edge + (unit * 0.12) as usize;
    let x2 = edge + (unit * 0.65) as usize;
    if unit < 12. || x2 >= w || x2 <= x1 {
        return false;
    }
    let radius = (unit * 0.035).ceil() as i32;
    let gray = |x: usize, y: i32| crop.get_pixel(x as u32, y as u32)[0];
    let thin = |x: usize, y: i32| {
        if y <= radius || y + radius >= h as i32 {
            return false;
        }
        let middle = gray(x, y);
        let paper = gray(x, y - radius).min(gray(x, y + radius));
        paper.saturating_sub(middle) >= 18
    };
    let centres = |x| {
        let mut ys = Vec::new();
        let mut y = radius + 1;
        while y < h as i32 - radius {
            if !thin(x, y) {
                y += 1;
                continue;
            }
            let start = y;
            while thin(x, y) {
                y += 1;
            }
            ys.push((start + y - 1) / 2);
        }
        ys
    };
    let right = centres(x2);
    let mut traces = Vec::new();
    for y in centres(x1) {
        for &end in &right {
            let slope = (end - y) as f32 / (x2 - x1) as f32;
            if slope.abs() > 0.32 {
                continue;
            }
            let at = |x: usize| (y as f32 + slope * (x as f32 - x1 as f32)).round() as i32;
            if (0..=12)
                .filter(|i| {
                    let x = x1 + (x2 - x1) * i / 12;
                    (-1..=1).any(|dy| thin(x, at(x) + dy))
                })
                .count()
                >= 12
            {
                // A field has a visible endpoint followed by bare paper.
                // A line running off the crop supplies no measured margin.
                let paper_run = (0.2 * unit).ceil() as usize;
                let mut last = x2;
                for x in x2 + 1..w {
                    let cy = at(x);
                    if (-radius..=radius).any(|dy| thin(x, cy + dy)) {
                        last = x;
                    } else if x - last >= paper_run {
                        traces.push((y, slope, last));
                        break;
                    }
                }
            }
        }
    }
    for &(y, slope, end) in &traces {
        let dy = y as f32 - h as f32 * 0.5;
        if dy < body.t
            || dy > body.b
            || !traces.iter().any(|&(other, s, other_end)| {
                (0.55 * unit..2. * unit).contains(&((other - y).abs() as f32))
                    && (s - slope).abs() <= 0.06
                    && end.abs_diff(other_end) as f32 <= unit * 0.15
            })
        {
            continue;
        }
        for x in edge..=end.min(w - x_offset - 1) {
            let col = x - x_offset;
            let cy = (y as f32 + slope * (x as f32 - x1 as f32)).round() as i32;
            let top = cy - radius;
            let bottom = cy + radius;
            if top < 1 || bottom + 1 >= h as i32 {
                continue;
            }
            if ink[(top - 1) as usize][col] || ink[(bottom + 1) as usize][col] {
                continue;
            }
            if (-1..=1).any(|d| thin(x, cy + d)) {
                for row in &mut ink[top as usize..=bottom as usize] {
                    removed |= row[col];
                    row[col] = false;
                }
            }
        }
    }
    removed
}

pub(super) fn strip_context_rules(
    photo: &RgbImage,
    frame: Frame,
    ink: &mut [Vec<bool>],
) -> Vec<serde_json::Value> {
    strip_measured_rules(photo, frame, ink, false)
}

/// A line measured entirely inside a word could be a long pen stroke.
/// Look for the same thin band over the same columns on another row.
fn has_parallel_field(
    photo: &RgbImage,
    frame: Frame,
    xs: std::ops::RangeInclusive<usize>,
    intercept: f32,
    slope: f32,
    radius: f32,
    threshold: u8,
    word_height: usize,
) -> bool {
    let (sin, cos) = frame.angle.to_radians().sin_cos();
    let mut sections = Vec::new();
    for i in 0..17 {
        let x = (*xs.start() + (xs.end() - xs.start()) * i / 16) as f32;
        let y = intercept + x * slope + 0.5 - frame.h / 2.;
        let x = x + 0.5 - frame.w / 2.;
        sections.push((frame.cx + x * cos + y * sin, frame.cy - x * sin + y * cos));
    }
    let dark = |x: f32, y: f32, offset: i32| -> Option<bool> {
        let x = x + offset as f32 * sin;
        let y = y + offset as f32 * cos;
        if x < 0. || y < 0. || x >= photo.width() as f32 || y >= photo.height() as f32 {
            return None;
        }
        let [r, g, b] = photo.get_pixel(x as u32, y as u32).0.map(f32::from);
        Some((0.299 * r + 0.587 * g + 0.114 * b).round() <= threshold as f32)
    };
    let radius = radius.ceil() as i32;
    let h = word_height as i32;
    (h..=3 * h).any(|distance| {
        [-distance, distance].into_iter().any(|offset| {
            let mut missed = 0;
            for &(x, y) in &sections {
                if dark(x, y, offset - radius - 1) != Some(false)
                    || dark(x, y, offset + radius + 1) != Some(false)
                    || !(-radius..=radius).any(|dy| dark(x, y, offset + dy) == Some(true))
                {
                    missed += 1;
                    if missed > 3 {
                        return false;
                    }
                }
            }
            true
        })
    })
}

pub(super) fn strip_measured_rules(
    photo: &RgbImage,
    frame: Frame,
    ink: &mut [Vec<bool>],
    finite: bool,
) -> Vec<serde_json::Value> {
    measure_rules(photo, frame, ink, finite, |_| {})
}

/// Map source coordinates to bare ruling verified in the word's sampling frame.
pub(super) fn exposed_pixels(
    photo: &RgbImage,
    frame: Frame,
) -> Option<impl Fn(f32, f32) -> bool> {
    let pixels = crate::read_budget::pixels_ceil(frame).ok()?;
    if pixels > crate::read_budget::MAX_READ_PIXELS {
        return None;
    }
    let (w, h) = (frame.w.round() as usize, frame.h.round() as usize);
    let mut keep = vec![vec![true; w]; h];
    let mut measured = Vec::new();
    measure_rules(photo, frame, &mut keep, true, |line| measured.push(line));
    if measured.is_empty() {
        return None;
    }
    let level_crop = level_crop_in(photo, frame);
    Some(move |x, y| {
        let (dx, dy) = turn(x - frame.cx, y - frame.cy, -frame.angle);
        let (u, v) = ((dx + 0.5 * w as f32).floor(), (dy + 0.5 * h as f32).floor());
        if u < 0. || v < 0. || u >= w as f32 || v >= h as f32 {
            return false;
        }
        let (u, v) = (u as usize, v as usize);
        if !keep[v][u] {
            return true;
        }
        // A paper-border probe can miss one column on a pale ruled line.
        // Bridge it only on the measured slope, with a bare sample on each
        // side at least as dark as the questioned original photo pixel.
        let [r,g,b] = photo.get_pixel(x as u32, y as u32).0.map(f32::from);
        let brightness = (0.299*r + 0.587*g + 0.114*b).round() as u8;
        measured.iter().any(|line| {
            let centre = |column: usize| line.y_at_left + line.slope * column as f32;
            let radius = line.radius.ceil() + 1.;
            if (v as f32 - centre(u)).abs() > radius {
                return false;
            }
            let bare = |column: usize| {
                let row = centre(column);
                let top = (row-radius).ceil().max(0.) as usize;
                let bottom = (row+radius).floor().min(h as f32-1.) as usize;
                (top..=bottom).any(|i| !keep[i][column]
                    && level_crop.get_pixel(column as u32, i as u32)[0] <= brightness)
            };
            let reach = (2. * radius).ceil() as usize;
            (u.saturating_sub(reach)..u).any(bare)
                && (u+1..(u+reach+1).min(w)).any(bare)
        })
    })
}

#[derive(Clone, Copy)]
struct Baseline {
    // Centreline and sampled half-width in the word frame's raster.
    y_at_left: f32,
    slope: f32,
    radius: f32,
}

fn measure_rules(
    photo: &RgbImage,
    frame: Frame,
    ink: &mut [Vec<bool>],
    finite: bool,
    mut record: impl FnMut(Baseline),
) -> Vec<serde_json::Value> {
    let mut evidence = Vec::new();
    let (w, h) = (frame.w.round() as usize, frame.h.round() as usize);
    if w < h || (!finite && w < 2 * h) || h < 8 || ink.len() != h {
        return evidence;
    }
    let pad = (w as f32 * 0.12).ceil() as usize;
    let vertical = (h as f32 * 0.25).ceil() as usize;
    let expanded = Frame {
        w: (w + 2 * pad) as f32,
        h: (h + 2 * vertical) as f32,
        ..frame
    };
    let q = Quad(
        [
            (-expanded.w / 2., -expanded.h / 2.),
            (expanded.w / 2., -expanded.h / 2.),
            (expanded.w / 2., expanded.h / 2.),
            (-expanded.w / 2., expanded.h / 2.),
        ]
        .map(|(x, y)| {
            let (x, y) = turn(x, y, frame.angle);
            (frame.cx + x, frame.cy + y)
        }),
    );
    // The two paper borders are evidence too: artificial out-of-photo fill
    // must never make a candidate appear thin or locally high-contrast.
    if q.0
        .iter()
        .any(|&(x, y)| x < 0. || y < 0. || x >= photo.width() as f32 || y >= photo.height() as f32)
    {
        return evidence;
    }
    let crop = level_crop_in(photo, expanded);
    let mask = source_ink(photo, &q, expanded, &crop);
    let thickness = (h as f32 * 0.12).ceil() as usize;
    let runs = |x: usize, outside_word: bool| {
        // The writing can be much darker than the rule. At the two outer
        // probes measure the line against its own paper background.
        let level = outside_word.then(|| {
            let column = image::imageops::crop_imm(&crop, x as u32, 0, 1, crop.height()).to_image();
            imageproc::contrast::otsu_level(&column)
        });
        let marked =
            |y: usize| level.map_or(mask[y][x], |t| crop.get_pixel(x as u32, y as u32)[0] <= t);
        let mut out = Vec::new();
        let mut y = 0;
        while y < mask.len() {
            if !marked(y) {
                y += 1;
                continue;
            }
            let start = y;
            while y < mask.len() && marked(y) {
                y += 1;
            }
            if start > 0 && y < mask.len() && y - start <= thickness {
                out.push((start as f32, (y - 1) as f32));
            }
        }
        out
    };
    let span = crop.width() as usize - 1;
    // For a finite field, one end of the rule can lie inside the word box.
    // Measure it between an exterior margin and an interior cross section.
    let probes = if finite {
        vec![
            (0, span),
            (0, span - 2 * pad),
            (2 * pad, span),
            (2 * pad, span - 2 * pad),
        ]
    } else {
        vec![(0, span)]
    };
    // A printed field may start beside the first letter and extend well
    // past the word on the other side. Probe just inside each word edge.
    // Confirm these one-ended measurements on a second row of the form.
    let mut probes: Vec<_> = probes.into_iter().map(|(a, b)| (a, b, false)).collect();
    if finite && pad >= 4 {
        probes.extend([(pad + 3, span, true), (0, span - pad - 3, true)]);
    }
    for (x0, x1, one_ended) in probes {
        let exterior = finite && x0 == 0 && x1 == span;
        let calibrated = exterior || one_ended;
        if w < 2 * h && !calibrated {
            continue;
        }
        let right_runs = runs(x1, calibrated);
        for (lt, lb) in runs(x0, calibrated) {
            for &(rt, rb) in &right_runs {
                let left = (lt + lb) / 2.;
                let right = (rt + rb) / 2.;
                let slope = (right - left) / (x1 - x0) as f32;
                let left = left - slope * x0 as f32;
                if slope.abs() > 0.15 {
                    continue;
                }
                let radius = ((lb - lt).max(rb - rt) / 2. + 1.).max(1.);
                // Word strokes and notebook ruling need not have the same ink
                // darkness. Fit the candidate's contrast using exactly its band
                // and paper borders, not unrelated text elsewhere in the crop.
                let bands: Vec<_> = (0..=span)
                    .map(|x| {
                        let cy = left + slope * x as f32;
                        let top = (cy - radius).floor() as isize;
                        let bottom = (cy + radius).ceil() as isize;
                        (top >= 1 && bottom + 1 < mask.len() as isize).then_some((top, bottom))
                    })
                    .collect();
                // When both probes lie beyond the word, the two exposed
                // ends give us the intensity of the printed line itself.
                let mut samples = Vec::new();
                let mut darkest_ruling = u8::MAX;
                let mut exposed_levels = Vec::new();
                for (x, band) in bands.iter().enumerate() {
                    if calibrated && (x < x0 || x > x1 || (x >= pad && x < pad + w)) {
                        continue;
                    }
                    if let Some((top, bottom)) = band {
                        for y in top - 1..=bottom + 1 {
                            samples.push(crop.get_pixel(x as u32, y as u32).0[0]);
                        }
                    }
                }
                if samples
                    .first()
                    .is_none_or(|first| samples.iter().all(|p| p == first))
                {
                    continue;
                }
                let histogram = GrayImage::from_raw(samples.len() as u32, 1, samples).unwrap();
                let threshold = imageproc::contrast::otsu_level(&histogram);
                // A thin band, bounded by paper above and below, must continue
                // across almost the full extended width. Crossed letter stems
                // may interrupt that evidence, but cannot supply most of it.
                let mut supported = 0;
                let mut visible = 0;
                let mut gap = 0;
                let mut longest_gap = 0;
                let mut exposed_ends = [0usize; 2];
                for x in x0..=x1 {
                    let Some((top, bottom)) = bands[x] else {
                        continue;
                    };
                    let dark_at = |y| crop.get_pixel(x as u32, y as u32).0[0] <= threshold;
                    let dark = (top..=bottom).any(dark_at);
                    visible += usize::from(dark);
                    gap = if dark { 0 } else { gap + 1 };
                    longest_gap = longest_gap.max(gap);
                    if dark && !dark_at(top - 1) && !dark_at(bottom + 1) {
                        if calibrated && (x < pad || x >= pad + w) {
                            let level = (top..=bottom)
                                .map(|y| crop.get_pixel(x as u32, y as u32)[0])
                                .min()
                                .unwrap();
                            darkest_ruling = darkest_ruling.min(level);
                            if one_ended {
                                exposed_levels.push(level);
                            }
                        }
                        if x < pad {
                            exposed_ends[0] += 1;
                        }
                        if x >= pad + w {
                            exposed_ends[1] += 1;
                        }
                        supported += 1;
                    }
                }
                if calibrated {
                    // At a crossing the paper border disappears, but the
                    // line still has ink. Require continuous evidence across
                    // the word and thin, exposed ruling at both ends.
                    if longest_gap > radius.ceil() as usize
                        || visible * 5 < 4 * (x1 - x0 + 1)
                        || 2 * supported <= x1 - x0 + 1
                        || (x0 == 0 && 5 * exposed_ends[0] < 4 * pad)
                        || (x1 == span && 5 * exposed_ends[1] < 4 * pad)
                    {
                        continue;
                    }
                } else if supported * 5 < (if finite { x1 - x0 + 1 } else { span + 1 }) * 4 {
                    continue;
                }
                if (one_ended || (x0 > 0 && x1 < span))
                    && !has_parallel_field(
                        photo,
                        expanded,
                        x0..=x1,
                        left,
                        slope,
                        radius,
                        threshold,
                        h,
                    )
                {
                    continue;
                }
                // A single sample darker than the darkest margin pixel can
                // hold an entire box open. Estimate the variation of the line
                // itself from its exposed column minima. This allowance only
                // applies to the thin band with clear paper on both flanks
                // after the parallel field on a second row has been verified.
                if one_ended && exposed_levels.len() >= 5 {
                    exposed_levels.sort_unstable();
                    let mid = exposed_levels.len() / 2;
                    let centre = exposed_levels[mid];
                    for v in &mut exposed_levels {
                        *v = v.abs_diff(centre);
                    }
                    exposed_levels.select_nth_unstable(mid);
                    darkest_ruling =
                        darkest_ruling.saturating_sub(exposed_levels[mid].saturating_mul(2));
                }
                // Follow the verified line back to its visible endpoint.
                // An interior probe leaves a few untested columns at the edge.
                let mut measured = x0..=x1;
                if one_ended {
                    let thin_rule_at = |x: usize| {
                        bands[x].is_some_and(|(t, b)| {
                            let level = |y: isize| crop.get_pixel(x as u32, y as u32)[0];
                            level(t - 1) > threshold
                                && level(b + 1) > threshold
                                && (t..=b)
                                    .map(level)
                                    .min()
                                    .is_some_and(|v| (darkest_ruling..=threshold).contains(&v))
                        })
                    };
                    let first = (pad..x0)
                        .rev()
                        .take_while(|&x| thin_rule_at(x))
                        .last()
                        .unwrap_or(x0);
                    let last = (x1 + 1..pad + w)
                        .take_while(|&x| thin_rule_at(x))
                        .last()
                        .unwrap_or(x1);
                    measured = first..=last;
                }
                record(Baseline {
                    y_at_left: left + slope * pad as f32 - vertical as f32,
                    slope,
                    radius,
                });
                evidence.push(json!({"context_quad":q.0,"sample_size":[crop.width(),crop.height()],
                "left_y":left,"right_y":right,"radius":radius,"slope":slope,
                "contrast_region":"candidate_band_and_paper_borders","threshold":threshold,
                "supported_columns":supported,"total_columns":x1-x0+1,"minimum_support_fraction":if exterior {0.5} else {0.8},
                "exterior_columns":exposed_ends,"verified_exterior":exterior,"verified_one_end_and_parallel":one_ended,"longest_gap_px":longest_gap}));
                for (y, row) in ink.iter_mut().enumerate() {
                    for (x, dark) in row.iter_mut().enumerate() {
                        if one_ended && !measured.contains(&(x + pad)) {
                            continue;
                        }
                        let cy = left + slope * (x + pad) as f32;
                        // Use exactly the raster band that supplied the support
                        // above; centre-only removal leaves fractional edge tails.
                        let sample_y = (y + vertical) as f32;
                        if sample_y >= (cy - radius).floor() && sample_y <= (cy + radius).ceil() {
                            if finite {
                                let Some((t, b)) = bands[x + pad] else {
                                    continue;
                                };
                                // Preserve handwriting that crosses the rule. A
                                // margin is bare only where paper borders both sides.
                                if calibrated
                                    && crop.get_pixel((x + pad) as u32, (y + vertical) as u32)[0]
                                        < darkest_ruling
                                {
                                    continue;
                                }
                                if crop.get_pixel((x + pad) as u32, (t - 1) as u32).0[0]
                                    <= threshold
                                    || crop.get_pixel((x + pad) as u32, (b + 1) as u32).0[0]
                                        <= threshold
                                {
                                    continue;
                                }
                            }
                            *dark = false;
                        }
                    }
                }
            }
        }
    }
    evidence
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pale_line_can_be_measured_beyond_dark_letters_and_preserves_their_strokes() {
        let frame = Frame {
            cx: 150.,
            cy: 80.,
            w: 160.,
            h: 60.,
            angle: 0.,
        };
        let photo = RgbImage::from_fn(300, 160, |x, y| {
            let stem = (100..200).contains(&x) && x % 12 < 7 && (66..102).contains(&y);
            let foot = (86..104).contains(&x) && (94..96).contains(&y);
            let rule = (94..96).contains(&y) && x != 80;
            image::Rgb(
                [if stem || foot {
                    35
                } else if rule {
                    165
                } else {
                    220
                }; 3],
            )
        });
        let mut ink: Vec<Vec<bool>> = level_crop_in(&photo, frame)
            .rows()
            .map(|row| row.map(|pixel| pixel[0] < 200).collect())
            .collect();
        let result = strip_measured_rules(&photo, frame, &mut ink, true);
        assert!(result.iter().any(|r| r["verified_exterior"] == true));
        assert!(!ink[44][5], "exposed printed line remained");
        assert!(ink[44][21], "lost the pen stroke running along the line");
        assert!(ink[50][50], "lost the pen below the line");
    }

    #[test]
    fn pale_field_with_one_exposed_end_preserves_darker_pen_on_the_line() {
        let frame = Frame {
            cx: 150.,
            cy: 96.,
            w: 160.,
            h: 48.,
            angle: 0.,
        };
        let photo = RgbImage::from_fn(320, 240, |x, y| {
            let field = x >= 70 && ((106..108).contains(&y) || (170..172).contains(&y));
            let stem = (100..160).contains(&x) && x % 10 < 4 && (85..111).contains(&y);
            let foot = (152..168).contains(&x) && (106..108).contains(&y);
            let rule_level = if x == 217 { 147 } else { 150 + (x % 10) as u8 };
            image::Rgb(
                [if stem || foot {
                    25
                } else if field {
                    rule_level
                } else {
                    220
                }; 3],
            )
        });
        let mut ink: Vec<Vec<bool>> = level_crop_in(&photo, frame)
            .rows()
            .map(|row| row.map(|pixel| pixel[0] < 200).collect())
            .collect();
        let evidence = strip_measured_rules(&photo, frame, &mut ink, true);
        assert!(
            evidence
                .iter()
                .any(|r| r["verified_one_end_and_parallel"] == true)
        );
        assert!(!ink[34][145]);
        assert!(
            !ink[34][147],
            "ordinary variation in the printed line held the edge open"
        );
        assert!(ink[34][96]);
    }

    #[test]
    fn pen_stem_interrupting_a_printed_line_keeps_its_full_height() {
        let frame = Frame {
            cx: 48.,
            cy: 24.,
            w: 96.,
            h: 48.,
            angle: 0.,
        };
        let body = Bounds {
            l: -35.,
            r: 8.,
            t: -12.,
            b: 12.,
        };
        let mut ink = vec![vec![false; 96]; 48];
        let photo = RgbImage::from_fn(96, 48, |x, y| {
            let pen = (22..26).contains(&x) && (16..32).contains(&y)
                || (80..82).contains(&x) && (16..39).contains(&y);
            let line = (34..36).contains(&y) && (4..94).contains(&x);
            ink[y as usize][x as usize] = pen || line;
            image::Rgb(if pen {
                [40, 40, 40]
            } else if line {
                [160, 30, 20]
            } else {
                [240; 3]
            })
        });
        strip_different_ink(&photo, frame, body, &mut ink);
        assert!((16..39).all(|y| ink[y][80] && ink[y][81]));
        assert!((82..96).all(|x| !ink[34][x] && !ink[35][x]));
    }

    #[test]
    fn finite_rule_inside_both_edges_needs_a_separate_parallel_field() {
        let frame = Frame {
            cx: 200.,
            cy: 125.,
            w: 200.,
            h: 50.,
            angle: 0.,
        };
        for repeated in [false, true] {
            let photo = RgbImage::from_fn(400, 300, |x, y| {
                let field = (102..298).contains(&x)
                    && ((138..140).contains(&y) || repeated && (204..206).contains(&y));
                let pen = (180..186).contains(&x) && (111..146).contains(&y);
                image::Rgb([if field || pen { 40 } else { 220 }; 3])
            });
            let crop = level_crop_in(&photo, frame);
            let mut ink = crate::split::binarise(&crop);
            let evidence = strip_measured_rules(&photo, frame, &mut ink, true);
            assert_eq!(!evidence.is_empty(), repeated);
            assert_eq!(ink[38][175], !repeated);
            assert!(ink[38][82]);
        }
    }

    #[test]
    fn a_second_field_confirms_an_exposed_rule_but_preserves_crossing_strokes() {
        let body = Bounds {
            l: -40.,
            r: 0.,
            t: -18.,
            b: 18.,
        };
        for (upper_end, lower_end, confirmed) in
            [(145, 145, true), (145, 125, false), (180, 180, false)]
        {
            let photo = GrayImage::from_fn(180, 144, |x, y| {
                let baseline = (40..upper_end).contains(&x) && y == 74
                    || (40..lower_end).contains(&x) && y == 110;
                let stroke = x == 96 && (64..84).contains(&y);
                image::Luma([if baseline || stroke { 65 } else { 225 }])
            });
            let mut ink: Vec<Vec<bool>> = photo
                .rows()
                .map(|row| row.map(|p| p[0] < 128).collect())
                .collect();
            strip_field_extension(&photo, body, &mut ink);
            assert_eq!(ink[74][115], !confirmed);
            assert!(ink[74][96] && ink[74][80]);
        }
    }

    #[test]
    fn a_printed_line_starting_at_a_pen_stroke_does_not_own_the_stroke() {
        let frame = Frame {
            cx: 80.,
            cy: 40.,
            w: 160.,
            h: 80.,
            angle: 0.,
        };
        let body = Bounds {
            l: -55.,
            r: 28.,
            t: -16.,
            b: 16.,
        };
        let mut photo = RgbImage::from_pixel(160, 80, image::Rgb([245; 3]));
        let mut ink = vec![vec![false; 160]; 80];
        for (x, y, p) in photo.enumerate_pixels_mut() {
            let blue = ((45..50).contains(&x) && (26..65).contains(&y))
                || ((28..36).contains(&x) && (26..50).contains(&y));
            let red_glyph = (66..69).contains(&x) && (30..49).contains(&y);
            let red_rule = x >= 47 && y == 51;
            if blue || red_rule || red_glyph {
                // The print colour wins at the crossing. The two pieces of
                // blue immediately above and below still belong to one stem.
                *p = image::Rgb(if blue && !red_rule {
                    [20, 30, 100]
                } else {
                    [100, 30, 20]
                });
                ink[y as usize][x as usize] = true;
            }
        }
        assert!(strip_different_ink(&photo, frame, body, &mut ink) > 100);
        assert!(ink[51][47] && ink[60][47] && ink[40][67]);
        assert!(!ink[51][50] && !ink[51][159]);
    }

    #[test]
    fn a_broken_vertical_margin_needs_continuation_in_the_source_photo() {
        let frame = Frame {
            cx: 70.,
            cy: 60.,
            w: 140.,
            h: 120.,
            angle: 0.,
        };
        let body = Bounds {
            l: -20.,
            r: 35.,
            t: -18.,
            b: 18.,
        };
        let mut photo = RgbImage::from_pixel(140, 120, image::Rgb([240; 3]));
        let mut ink = vec![vec![false; 140]; 120];
        for (x, y, pixel) in photo.enumerate_pixels_mut() {
            let in_word = (55..100).contains(&x) && (46..76).contains(&y) && x % 12 < 5;
            let upright = (42..73).contains(&y);
            if in_word {
                *pixel = image::Rgb([20, 35, 110]);
            } else if x == 30 || (x == 40 && upright) {
                *pixel = image::Rgb([150, 75, 80]);
            }
            ink[y as usize][x as usize] = in_word || (upright && (x == 30 || x == 40));
        }
        strip_different_ink(&photo, frame, body, &mut ink);
        assert!((42..73).all(|y| !ink[y][30] && ink[y][40]));
        assert!(ink[60][60]);
    }

    #[test]
    fn requires_thin_continuation_beyond_both_word_edges() {
        for angle in [0., 18.] {
            for (full, faint, broken) in [
                (false, false, false),
                (true, false, false),
                (true, true, false),
                (true, true, true),
            ] {
                let mut photo = RgbImage::from_pixel(440, 300, image::Rgb([240; 3]));
                let frame = Frame {
                    cx: 220.,
                    cy: 150.,
                    w: 200.,
                    h: 60.,
                    angle,
                };
                for (x, y, p) in photo.enumerate_pixels_mut() {
                    let (x, y) = turn(x as f32 + 0.5 - frame.cx, y as f32 + 0.5 - frame.cy, -angle);
                    let stroke = (!broken || x.abs() > 35.)
                        && x.abs() < (if full { 150. } else { 80. })
                        && (y - 15. - 0.04 * x).abs() < 1.5;
                    let word = x.abs() < 65. && y > -20. && y < 2. && (x + 65.) % 30. < 8.;
                    if word {
                        *p = image::Rgb([20; 3]);
                    } else if stroke {
                        *p = image::Rgb(
                            [if faint {
                                if x.abs() < 90. { 180 } else { 120 }
                            } else {
                                20
                            }; 3],
                        );
                    }
                }
                let crop = level_crop_in(&photo, frame);
                let mut ink = crate::split::binarise(&crop);
                let before = ink.clone();
                let evidence = strip_context_rules(&photo, frame, &mut ink);
                if full && !broken {
                    assert!(!evidence.is_empty(), "angle={angle}, faint={faint}");
                    if faint {
                        assert!(
                            evidence
                                .iter()
                                .any(|e| e["threshold"].as_u64().unwrap() >= 180)
                        );
                    }
                    assert!(before.iter().any(|row| row[0]));
                    assert!(
                        ink.iter().all(|row| !row[0]),
                        "angle={angle}, evidence={evidence:?}, left={:?}",
                        ink.iter()
                            .enumerate()
                            .filter_map(|(y, r)| r[0].then_some(y))
                            .collect::<Vec<_>>()
                    );
                    assert!(ink.iter().flatten().any(|p| *p));
                    assert_eq!(&ink[5..30], &before[5..30]);
                } else {
                    assert!(evidence.is_empty());
                    assert_eq!(ink, before, "a word stroke is not external ruling");
                }
                let mut edge_ink = before.clone();
                assert!(
                    strip_context_rules(&photo, Frame { cx: 20., ..frame }, &mut edge_ink)
                        .is_empty()
                );
                assert_eq!(edge_ink, before, "out-of-photo fill is not paper evidence");
            }
        }
    }
}
