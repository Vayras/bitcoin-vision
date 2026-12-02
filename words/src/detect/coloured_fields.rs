//! Locate missing handwriting beside repeated printed numbers when the pen and
//! printing have distinguishable colours. All measurements are in page space.
use super::Quad;
use super::writing_lines::{Rect, center, empty, include, median, quad};
use crate::ink_partition::{InkPartition, partition_ink};
use crate::layout::bounds;
use crate::page_frame::{Direction, PageAxis};
use image::{GrayImage, Luma, RgbImage};
use std::collections::HashMap;

fn height(b: Rect) -> f32 {
    b[3] - b[1]
}
fn width(b: Rect) -> f32 {
    b[2] - b[0]
}

/// Opponent colour of a dark mark relative to nearby paper. White balance
/// and page tint affect the reference and mark together.
fn contrast(
    photo: &RgbImage,
    dir: Direction,
    x: f32,
    y: f32,
    radius: f32,
) -> Option<([f32; 2], f32)> {
    let sample = |x, y| {
        let (x, y) = dir.to_photo((x, y));
        (x >= 0. && y >= 0. && x < photo.width() as f32 && y < photo.height() as f32)
            .then(|| photo.get_pixel(x as u32, y as u32).0.map(i32::from))
    };
    let p = sample(x, y)?;
    let paper = [(radius, 0.), (-radius, 0.), (0., radius), (0., -radius)]
        .into_iter()
        .filter_map(|(dx, dy)| sample(x + dx, y + dy))
        .max_by_key(|c| c.iter().sum::<i32>())?;
    let [r, g, b] = std::array::from_fn(|i| (paper[i] - p[i]) as f32);
    if r + g + b < 42. {
        return None;
    }
    let v = [r - (g + b) * 0.5, (g - b) * 0.866];
    Some((v, (r + g + b) / 3.))
}

fn colour(photo: &RgbImage, dir: Direction, x: f32, y: f32, radius: f32) -> Option<[f32; 2]> {
    let (v, _) = contrast(photo, dir, x, y, radius)?;
    let mag = v[0].hypot(v[1]);
    (mag > 13.).then(|| [v[0] / mag, v[1] / mag])
}

fn signature(
    photo: &RgbImage,
    dir: Direction,
    regions: &[Rect],
    pitch: f32,
    print: Option<[f32; 2]>,
) -> Option<[f32; 2]> {
    let mut sum = [0., 0.];
    let mut count = 0;
    let mut printed = 0;
    for &b in regions {
        for iy in 1..9 {
            for ix in 1..21 {
                let x = b[0] + width(b) * ix as f32 / 21.;
                let y = b[1] + height(b) * iy as f32 / 10.;
                if let Some(v) = colour(photo, dir, x, y, pitch * 0.2) {
                    // The detector can include a printed rule or even the
                    // ordinal in a strong word box. The measured numeral
                    // colour lets us remove that ink from the pen sample.
                    if print.is_some_and(|p| v[0] * p[0] + v[1] * p[1] > 0.82) {
                        printed += 1;
                        continue;
                    }
                    sum[0] += v[0];
                    sum[1] += v[1];
                    count += 1;
                }
            }
        }
    }
    let mag = f32::hypot(sum[0], sum[1]);
    (count >= 20 && count > printed && mag > 0.8 * count as f32)
        .then(|| [sum[0] / mag, sum[1] / mag])
}

/// Graphite and black pen have strong luminance contrast but almost no
/// opponent colour. Check this separately after establishing a coloured
/// print signature, since a normalized hue is meaningless for neutral ink.
fn neutral_mark(photo: &RgbImage, dir: Direction, x: f32, y: f32, radius: f32) -> bool {
    contrast(photo, dir, x, y, radius)
        .is_some_and(|(v, dark)| dark > 38. && v[0].hypot(v[1]) < 0.12 * dark)
}

fn neutral_writing(photo: &RgbImage, dir: Direction, words: &[Rect], pitch: f32) -> bool {
    let supported = words
        .iter()
        .filter(|&&b| {
            let mut marked = 0;
            for iy in 1..9 {
                for ix in 1..21 {
                    let x = b[0] + width(b) * ix as f32 / 21.;
                    let y = b[1] + height(b) * iy as f32 / 10.;
                    marked += usize::from(neutral_mark(photo, dir, x, y, pitch * 0.2));
                }
            }
            marked >= 5
        })
        .count();
    supported * 3 >= words.len() * 2
}

/// Retain the group of nearby components with the most pen pixels. A few specks near the edge of the paper can have the same
/// colour as graphite but are separated from the word by an empty margin.
fn neutral_word_runs(
    owner: &[u8],
    labels: &[u32],
    width: usize,
    rows: usize,
    gap: usize,
) -> Vec<Option<(usize, usize)>> {
    let mut components = vec![HashMap::<u32, (usize, usize, usize)>::new(); rows];
    for (i, &r) in owner.iter().enumerate().filter(|(_, r)| **r > 0) {
        let x = i % width;
        let entry = components[r as usize - 1]
            .entry(labels[i])
            .or_insert((x, x, 0));
        entry.0 = entry.0.min(x);
        entry.1 = entry.1.max(x);
        entry.2 += 1;
    }
    components
        .into_iter()
        .map(|parts| {
            let mut spans: Vec<_> = parts.into_values().collect();
            spans.sort_unstable();
            let mut groups = Vec::<(usize, usize, usize)>::new();
            for (left, right, count) in spans {
                if let Some(last) = groups.last_mut() {
                    if left <= last.1 + gap {
                        last.1 = last.1.max(right);
                        last.2 += count;
                        continue;
                    }
                }
                groups.push((left, right, count));
            }
            groups
                .into_iter()
                .max_by_key(|g| g.2)
                .map(|(l, r, _)| (l, r))
        })
        .collect()
}

/// A small detection beside a clipped word can be only the inside of its
/// initial loop. Measure like-coloured ink across both detections against
/// the row centres, leaving the differently coloured printed form behind.
pub(crate) fn fragmented_pen_word(
    photo: &RgbImage, dir: Direction, part: Rect, body: Rect,
    neighbours: &[Rect], labels: &[Rect],
) -> Option<Quad> {
    let cy = center(body).1;
    let pitch = neighbours.iter().map(|&r| (center(r).1 - cy).abs()).min_by(f32::total_cmp)?;
    if pitch < height(body) || labels.len() < 3
        || signature(photo, dir, labels, pitch, None).is_none() { return None; }
    let left = part[0] - pitch;
    let top = cy - pitch;
    let w = (body[2] + pitch * 0.5 - left).ceil() as usize;
    let h = (pitch * 2.).ceil() as usize;
    if w == 0 || h == 0 || w.saturating_mul(h) > 2_000_000 { return None; }
    let mask = GrayImage::from_fn(w as u32, h as u32, |x,y| {
        Luma([u8::from(neutral_mark(photo, dir, left+x as f32, top+y as f32, pitch * 0.2))])
    });
    let bands: Vec<_> = (0..h).map(|y| ((top+y as f32-cy).abs() < pitch*0.25).then_some(0)).collect();
    let ink = partition_ink(&mask, &bands, false);
    let (lo,hi) = neutral_word_runs(&ink.owner, &ink.labels, w, 1, (pitch*0.22) as usize)[0]?;
    let mut extent = empty();
    let mut points = Vec::new();
    let mut in_part = 0;
    let mut in_body = 0;
    for (i, &owner) in ink.owner.iter().enumerate() {
        let col = i % w;
        if owner == 0 || col < lo || col > hi { continue; }
        let x = left + col as f32;
        let y = top + (i / w) as f32;
        include(&mut extent, (x,y));
        let (px, py) = dir.to_photo((x, y));
        points.push(imageproc::point::Point::new(px.floor() + 0.5, py.floor() + 0.5));
        for (r,n) in [(part,&mut in_part),(body,&mut in_body)] {
            if (r[0]..=r[2]).contains(&x) && (r[1]..=r[3]).contains(&y) { *n+=1; }
        }
    }
    // Verify that the same run reaches both photographed pieces and that
    // additional handwriting actually extends beyond the small one.
    if in_part < 4 || in_body < in_part || extent[0] > part[0]-width(part)
        || extent[2] < center(body).0 || lo == 0 || hi+1 == w { return None; }
    let rect = super::min_area_rect_of(&points);
    let word = Quad(super::clockwise(rect.map(|p| (p.x, p.y))));
    let height = crate::split::frame_of(&word).h;
    (height > 0.).then(|| crate::split::with_margin(&word, 1. / height))
}

fn same_row_contains(existing: Rect, candidate: Rect, sample_step: f32) -> bool {
    let h = height(candidate);
    h > 0.
        && existing[0] <= candidate[0] + sample_step
        && existing[2] >= candidate[2] - sample_step
        && (0.65 * h..=1.6 * h).contains(&height(existing))
        && (center(existing).1 - center(candidate).1).abs() < 0.25 * h
}

/// On graph paper, a printed line touching a word can stretch a field
/// across the sheet. If the numbered marks and the words share one pen,
/// remeasure the same rows using components of that pen colour.
pub(super) fn remove_ruled_extensions(
    photo: &RgbImage,
    dir: Direction,
    fields: &mut [super::writing_lines::WritingField],
    raw: &[Rect],
    unit: f32,
) -> bool {
    let Some(track) = fields.iter().map(|f| f.label).collect::<Option<Vec<_>>>() else {
        return false;
    };
    if !matches!(track.len(), 12 | 24) {
        return false;
    }
    let gaps: Vec<_> = track
        .windows(2)
        .map(|p| center(p[1]).1 - center(p[0]).1)
        .collect();
    let pitch = median(gaps.clone());
    if pitch <= 0.
        || gaps
            .iter()
            .any(|&g| !(0.5 * pitch..1.65 * pitch).contains(&g))
    {
        return false;
    }
    let words: Vec<_> = fields.iter().map(|f| bounds(&f.word)).collect();
    let typical = median(words.iter().copied().map(width).collect());
    let overruns_word = track.iter().zip(&words).any(|(&m, &field)| {
        raw.iter().any(|&r| {
            (center(r).1 - center(m).1).abs() < 0.35 * pitch
                && r[0] > m[2]
                && r[0] < m[2] + pitch
                && width(r) > height(r) * 1.5
                && width(r) > 0.6 * pitch
                && width(field) > 2. * width(r)
                && field[2] - r[2] > pitch
        })
    });
    if !overruns_word && words.iter().all(|&r| width(r) < 2. * typical) {
        return false;
    }
    let Some(pen) = signature(photo, dir, &track, pitch, None) else {
        return false;
    };
    if !signature(photo, dir, &words, pitch, None)
        .is_some_and(|w| w[0] * pen[0] + w[1] * pen[1] > 0.9)
    {
        return false;
    }
    let mut region = empty();
    for &r in &words {
        include(&mut region, (r[0], r[1]));
        include(&mut region, (r[2], r[3]));
    }
    // Label pen components on the photo grid. A rotated sampling grid can
    // skip a tip pixel and rounding its coordinates moves the inferred edge.
    let margin = 0.35 * pitch;
    let area = quad([
        region[0] - margin,
        region[1] - margin,
        region[2] + margin,
        region[3] + margin,
    ]);
    let [l, t, r, b] = bounds(&dir.quad_to_photo(&area));
    let left = l.floor().max(0.) as u32;
    let top = t.floor().max(0.) as u32;
    let right = (r.ceil() as u32).min(photo.width());
    let bottom = (b.ceil() as u32).min(photo.height());
    let stride = unit.ceil().max(1.) as u32;
    let step = stride as f32;
    let w = right.saturating_sub(left).div_ceil(stride);
    let h = bottom.saturating_sub(top).div_ceil(stride);
    if w == 0 || h == 0 || w.saturating_mul(h) > 2_000_000 {
        return false;
    }
    // The ruling can have the same hue as the handwriting. Threshold the
    // strength of that colour on this sheet before grouping connected ink.
    let sample = |x: u32, y: u32| {
        (
            (left + x * stride) as f32 + 0.5,
            (top + y * stride) as f32 + 0.5,
        )
    };
    let include_pixel = |r: &mut Rect, x: u32, y: u32| {
        let (px, py) = sample(x, y);
        for dx in [-0.5, 0.5] {
            for dy in [-0.5, 0.5] {
                include(r, dir.to_page((px + dx, py + dy)));
            }
        }
    };
    let strength = GrayImage::from_fn(w, h, |ix, iy| {
        let (x, y) = dir.to_page(sample(ix, iy));
        let value = contrast(photo, dir, x, y, pitch * 0.2).map_or(0., |(v, _)| {
            let along = v[0] * pen[0] + v[1] * pen[1];
            if along > 0.82 * v[0].hypot(v[1]) {
                along
            } else {
                0.
            }
        });
        Luma([value.round() as u8])
    });
    let cutoff = imageproc::contrast::otsu_level(&strength).max(13);
    let mask = imageproc::contrast::threshold(
        &strength,
        cutoff,
        imageproc::contrast::ThresholdType::Binary,
    );
    let labels = imageproc::region_labelling::connected_components(
        &mask,
        imageproc::region_labelling::Connectivity::Eight,
        Luma([0]),
    );
    let mut parts: Vec<(Rect, u32)> = vec![];
    for (x, y, id) in labels.enumerate_pixels() {
        let id = id[0] as usize;
        if id == 0 {
            continue;
        }
        if parts.len() <= id {
            parts.resize(id + 1, (empty(), 0));
        }
        let (r, n) = &mut parts[id];
        include_pixel(r, x, y);
        *n += 1;
    }
    // A strong-colour component identifies the stroke, but its tapered
    // end can be lighter. Follow connected, similarly coloured pixels
    // immediately around that core. Keep each core's identity even when
    // a faint horizontal rule connects two words.
    let reach = (0.035 * pitch / step).ceil().clamp(1., 4.) as usize;
    let mut owner = labels.into_raw();
    let mut frontier: Vec<usize> = owner
        .iter()
        .enumerate()
        .filter_map(|(i, &id)| (id != 0).then_some(i))
        .collect();
    let faint = (cutoff / 2).max(13);
    for _ in 0..reach {
        let mut next = Vec::new();
        for i in frontier {
            let x = i % w as usize;
            let y = i / w as usize;
            for yy in y.saturating_sub(1)..=(y + 1).min(h as usize - 1) {
                for xx in x.saturating_sub(1)..=(x + 1).min(w as usize - 1) {
                    let j = yy * w as usize + xx;
                    if owner[j] == 0 && strength.as_raw()[j] > faint {
                        let id = owner[i];
                        owner[j] = id;
                        next.push(j);
                        let (r, _) = &mut parts[id as usize];
                        include_pixel(r, xx as u32, yy as u32);
                    }
                }
            }
        }
        frontier = next;
    }
    let mut candidates: Vec<_> = parts.iter().copied().filter(|(_, n)| *n > 1).collect();
    for (_, n) in &mut candidates {
        *n = (*n as f32 * step * step).round() as u32;
    }
    let measured = super::dotted_numbers::measure_fields(&track, &candidates, &[], unit, true);
    if measured.len() != fields.len()
        || !measured
            .iter()
            .zip(&words)
            .any(|(f, &old)| width(bounds(&f.word)) < 0.5 * width(old))
    {
        return false;
    }
    // Keep the connected component intact when its ascender or descender
    // crosses the next row boundary. A field contains all four corners of
    // the component it was measured from.
    let owners: Vec<_> = parts
        .iter()
        .map(|&(r, n)| {
            if n <= 1 {
                return None;
            }
            let (x, y) = center(r);
            measured
                .iter()
                .enumerate()
                .filter(|(_, f)| {
                    quad(r)
                        .0
                        .iter()
                        .all(|&(x, y)| crate::split::inside(&f.word.0, x, y))
                })
                .min_by(|(a, _), (b, _)| {
                    let distance = |i: usize| (center(track[i]).1 - y).abs();
                    distance(*a).total_cmp(&distance(*b))
                })
                .map(|(k, _)| k)
                .filter(|&k| x > track[k][2])
        })
        .collect();
    let mut strokes = vec![Vec::new(); fields.len()];
    for (i, &id) in owner.iter().enumerate() {
        if let Some(&Some(k)) = owners.get(id as usize) {
            let pt = dir.to_page(sample(i as u32 % w, i as u32 / w));
            strokes[k].push(imageproc::point::Point::new(pt.0, pt.1));
        }
    }
    for (k, (field, ink)) in fields.iter_mut().zip(measured).enumerate() {
        let neighbours: Vec<_> = strokes
            .iter()
            .enumerate()
            .filter(|(i, _)| k.abs_diff(*i) == 1)
            .flat_map(|(_, pts)| pts.iter().copied())
            .collect();
        field.word = crate::phrase::separate_pen_outline(ink.word, &strokes[k], &neighbours, pitch);
    }
    true
}

fn recover_track(
    photo: &RgbImage,
    dir: Direction,
    track: &[Rect],
    raw: &[Rect],
    side: f32,
) -> Vec<(Option<usize>, Quad)> {
    let gaps: Vec<_> = track
        .windows(2)
        .map(|p| center(p[1]).1 - center(p[0]).1)
        .collect();
    let pitch = median(gaps.clone());
    if gaps
        .iter()
        .any(|g| !(0.70 * pitch..1.4 * pitch).contains(g))
    {
        return vec![];
    }
    let mut rows = Vec::new();
    for &m in track {
        let (x, y) = center(m);
        rows.push(
            raw.iter()
                .copied()
                .filter(|&b| {
                    let dx = side * (center(b).0 - x);
                    (0.6 * pitch..7. * pitch).contains(&dx)
                        && (center(b).1 - y).abs() < 0.44 * pitch
                        && width(b) > 1.7 * height(b)
                        && width(b) > 0.9 * pitch
                        && height(b) > 0.16 * pitch
                })
                .min_by(|a, b| {
                    (center(*a).0 - x)
                        .abs()
                        .total_cmp(&(center(*b).0 - x).abs())
                }),
        );
    }
    let words: Vec<_> = rows.iter().copied().flatten().collect();
    if words.len() < track.len() / 2 || words.len() == track.len() {
        return vec![];
    }
    let Some(print) = signature(photo, dir, track, pitch, None) else {
        return vec![];
    };
    let pen = signature(photo, dir, &words, pitch, Some(print))
        .filter(|p| p[0] * print[0] + p[1] * print[1] <= 0.35);
    if pen.is_none() && !neutral_writing(photo, dir, &words, pitch) {
        return vec![];
    }
    let median_left = median(words.iter().map(|b| b[0]).collect());
    if words
        .iter()
        .filter(|b| (b[0] - median_left).abs() < pitch)
        .count()
        * 4
        < words.len() * 3
    {
        return vec![];
    }
    let left = median_left - pitch;
    let right = words.iter().map(|b| b[2]).fold(f32::NEG_INFINITY, f32::max) + pitch;
    let ys: Vec<_> = track.iter().map(|m| center(*m).1).collect();
    let top = ys[0] - pitch;
    let step = (pitch / 75.).max(1.);
    let w = ((right - left) / step).ceil() as usize;
    let h = ((ys[ys.len() - 1] + pitch - top) / step).ceil() as usize;
    if w == 0 || h == 0 || w.saturating_mul(h) > 2_000_000 {
        return vec![];
    }
    let mut ink = GrayImage::new(w as u32, h as u32);
    let mut bands = Vec::with_capacity(h);
    for (iy, line) in ink.rows_mut().enumerate() {
        let y = top + iy as f32 * step;
        bands.push(ys.iter().position(|z| (y - z).abs() < 0.19 * pitch));
        for (ix, on) in line.enumerate() {
            let x = left + ix as f32 * step;
            *on = Luma([u8::from(match pen {
                Some(p) => colour(photo, dir, x, y, 0.2 * pitch)
                    .is_some_and(|v| v[0] * p[0] + v[1] * p[1] > 0.82),
                None => neutral_mark(photo, dir, x, y, 0.2 * pitch),
            })]);
        }
    }
    let InkPartition {
        owner,
        labels,
        band_counts,
        largest,
    } = partition_ink(&ink, &bands, false);
    let runs = pen.is_none().then(|| {
        neutral_word_runs(
            &owner,
            &labels,
            w,
            track.len(),
            (0.4 * pitch / step).ceil() as usize,
        )
    });
    let mut extents = vec![empty(); track.len()];
    let mut support = vec![0; track.len()];
    for (i, r) in owner.iter().copied().enumerate().filter(|(_, r)| *r > 0) {
        let k = usize::from(r) - 1;
        if let Some((l, r)) = runs.as_ref().and_then(|v| v[k]) {
            if i % w < l || i % w > r {
                continue;
            }
        }
        let p = (left + (i % w) as f32 * step, top + (i / w) as f32 * step);
        include(&mut extents[k], p);
        support[k] += 1;
    }
    if pen.is_none() {
        // The page-aligned sample grid may land just inside a curved stroke.
        // Inspect the source pixels touching its measured perimeter before
        // converting the component bounds back to a photo quadrilateral.
        let measured = extents.clone();
        for (i, r) in owner.iter().copied().enumerate().filter(|(_, r)| *r > 0) {
            let row = usize::from(r) - 1;
            let x = left + (i % w) as f32 * step;
            let y = top + (i / w) as f32 * step;
            let [l, t, right, bottom] = measured[row];
            if !(l..=right).contains(&x)
                || !(t..=bottom).contains(&y)
                || (x - l).min(right - x).min(y - t).min(bottom - y) > step
            {
                continue;
            }
            let (px, py) = dir.to_photo((x, y));
            let radius = step.ceil().min(3.) as i32;
            for yy in py as i32 - radius..=py as i32 + radius {
                for xx in px as i32 - radius..=px as i32 + radius {
                    if xx < 0 || yy < 0 || xx >= photo.width() as i32 || yy >= photo.height() as i32
                    {
                        continue;
                    }
                    let pt = dir.to_page((xx as f32 + 0.5, yy as f32 + 0.5));
                    if neutral_mark(photo, dir, pt.0, pt.1, 0.2 * pitch) {
                        include(&mut extents[row], pt);
                    }
                }
            }
        }
    }
    let mut result = Vec::new();
    for (i, &b) in extents.iter().enumerate() {
        // A detector may have boxed just a crossbar. A fragment inside
        // measured pen strokes supports the row even on a sloping left margin.
        let fragment = if pen.is_none() && rows[i].is_none() {
            raw.iter().position(|&r| {
                let (x, y) = center(r);
                height(r) < height(b) * 0.45
                    && width(r) < width(b)
                    && (b[0]..b[2]).contains(&x)
                    && (b[1]..b[3]).contains(&y)
            })
        } else {
            None
        };
        if support[i] as f32 * step * step < 0.025 * pitch * pitch
            || width(b) < 0.7 * pitch
            || height(b) < 0.22 * pitch
            || height(b) > 1.65 * pitch
            || ((b[0] - median_left).abs() > 0.9 * pitch && fragment.is_none())
            || b[2] >= right - step
        {
            continue;
        }
        let prior = rows[i].and_then(|old| raw.iter().position(|&r| r == old));
        // A number and word sometimes share a detector contour. Recovering a
        // partial word against the small number fragment would then double-count
        // the handwriting already inside the wider contour on this baseline.
        let replaced = prior.or(fragment);
        if raw
            .iter()
            .enumerate()
            .any(|(j, &other)| Some(j) != replaced && same_row_contains(other, b, step))
        {
            continue;
        }
        if let Some(idx) = prior {
            let old = raw[idx];
            let overlap = (b[2].min(old[2]) - b[0].max(old[0])).max(0.)
                * (b[3].min(old[3]) - b[1].max(old[1])).max(0.);
            if overlap < 0.8 * width(old) * height(old)
                || [old[0] - b[0], old[1] - b[1], b[2] - old[2], b[3] - old[3]]
                    .into_iter()
                    .all(|d| d < 0.15 * pitch)
            {
                continue;
            }
        } else if fragment.is_none()
            && raw.iter().any(|&r| {
                width(r) > 0.55 * width(b)
                    && (center(r).1 - ys[i]).abs() < 0.43 * pitch
                    && center(r).0 >= b[0]
                    && center(r).0 <= b[2]
            })
        {
            continue;
        }
        result.push((
            i,
            prior.or(fragment),
            dir.quad_to_photo(&quad([b[0] - step, b[1] - step, b[2] + step, b[3] + step])),
        ));
    }
    let new_rows: Vec<_> = result
        .iter()
        .filter_map(|(r, _, _)| rows[*r].is_none().then_some(*r))
        .collect();
    result
        .into_iter()
        .filter(|(r, _, _)| {
            rows[*r].is_none()
                || new_rows.iter().any(|&other| {
                    // Revisit an existing detection only when its ink was connected to a
                    // newly recovered neighbour. Both boxes then use the same partition.
                    r.abs_diff(other) == 1
                        && band_counts.iter().any(|(&(id, band), &n)| {
                            band == *r
                                && n * 4 >= largest[id as usize]
                                && band_counts
                                    .get(&(id, other))
                                    .is_some_and(|m| m * 4 >= largest[id as usize])
                        })
                })
        })
        .map(|(_, old, q)| (old, q))
        .collect()
}

pub(super) fn recover(photo: &RgbImage, primary: &mut Vec<Quad>) {
    let dir = PageAxis::from_detections(primary).direction(false);
    let raw: Vec<_> = primary
        .iter()
        .map(|q| bounds(&dir.quad_to_page(q)))
        .collect();
    let mut marks: Vec<_> = raw
        .iter()
        .copied()
        .filter(|&b| height(b) > 5. && (0.35..1.95).contains(&(width(b) / height(b))))
        .collect();
    marks.sort_by(|a, b| center(*a).1.total_cmp(&center(*b).1));
    if !(12..=128).contains(&marks.len()) {
        return;
    }
    let mut tried = Vec::new();
    for (i, &a) in marks.iter().enumerate() {
        for &b in &marks[i + 1..] {
            let (x, y) = center(a);
            let (ex, ey) = center(b);
            if ey - y < 10. * height(a) {
                continue;
            }
            let slope = (ex - x) / (ey - y);
            if slope.abs() > 0.25 {
                continue;
            }
            let mut rail: Vec<_> = marks
                .iter()
                .copied()
                .filter(|&m| {
                    let (mx, my) = center(m);
                    (mx - x - (my - y) * slope).abs() < 0.7 * height(a)
                        && (0.5..2.).contains(&(height(m) / height(a)))
                })
                .collect();
            rail.dedup_by(|a, b| (center(*a).1 - center(*b).1).abs() < 0.7 * height(*a));
            for track in rail.windows(12) {
                let key = (track[0], track[5], track[11]);
                if tried.contains(&key) {
                    continue;
                }
                tried.push(key);
                for side in [-1., 1.] {
                    let recovered = recover_track(photo, dir, track, &raw, side);
                    if !recovered.is_empty() {
                        for (old, q) in recovered {
                            if let Some(index) = old {
                                primary[index] = q
                            } else {
                                primary.push(q)
                            }
                        }
                        return;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;
    #[test]
    fn measures_a_missing_word_from_distinct_pen_ink_and_leaves_blank_fields_empty() {
        check_missing_field(Rgb([45, 65, 165]));
        check_missing_field(Rgb([50, 50, 50]));
    }

    fn check_missing_field(pen: Rgb<u8>) {
        let mut im = RgbImage::from_pixel(280, 510, Rgb([240, 240, 240]));
        let mut raw = Vec::new();
        for k in 0..12 {
            let y = 20 + 40 * k;
            for yy in y - 7..y + 7 {
                for xx in 214..225 {
                    if xx < 217 || yy > y + 3 {
                        im.put_pixel(xx, yy, Rgb([195, 70, 65]));
                    }
                }
            }
            raw.push(quad([214., (y - 7) as f32, 225., (y + 7) as f32]));
            for yy in y + 3..y + 6 {
                for xx in 40..160 {
                    im.put_pixel(xx, yy, Rgb([195, 70, 65]));
                }
            }
            if k == 2 {
                continue;
            }
            for yy in y - 9..y + 8 {
                for xx in 45..136 {
                    if xx % 9 < 3 || yy == y {
                        im.put_pixel(xx, yy, pen);
                    }
                }
            }
            if k >= 3 {
                raw.push(quad([45., (y - 9) as f32, 136., (y + 8) as f32]));
            }
        }
        // Specks in the paper margin have graphite-like contrast, but no
        // connection to the letters occupying the first field.
        for x in 6..10 {
            for y in 19..22 {
                im.put_pixel(x, y, Rgb([52, 52, 52]));
            }
        }
        let n = raw.len();
        recover(&im, &mut raw);
        assert_eq!(raw.len(), n + 2);
        for (q, y) in raw[n..].iter().zip([20., 60.]) {
            let b = bounds(q);
            assert!(b[0] >= 42. && b[2] < 139. && b[1] < y - 8. && b[3] > y + 6.);
        }
    }
}
