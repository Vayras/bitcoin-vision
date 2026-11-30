//! Resolve successive occupied rows inside a single contour from detached pen
//! components. Keep an entire component with the row containing its body.
use super::Quad;
use super::writing_lines::{Rect, center, empty, include, median, quad};
use crate::layout::bounds;
use crate::page_frame::{Direction, PageAxis};
use crate::split::level_crop_in;
use image::{GrayImage, Luma, RgbImage};
use imageproc::{
    contrast::otsu_level,
    filter::box_filter,
    region_labelling::{Connectivity, connected_components},
};

#[derive(Clone)]
struct Part {
    rect: Rect,
    area: u32,
    sy: f64,
}
impl Part {
    fn y(&self) -> f32 {
        (self.sy / f64::from(self.area)) as f32
    }
}

/// Use the detector rows on both sides of a tall contour to look for
/// occupied writing bands. Cross-row pen contacts can leave fewer connected
/// components than words even when their bodies remain clearly separated.
fn bracketed_ink(
    mask: &GrayImage,
    width: f32,
    above: f32,
    below: f32,
    pitch: f32,
) -> Option<Vec<Rect>> {
    // The surrounding boxes supply a scale. Local pitch varies even on
    // ruled paper. Count actual bands between the anchors before estimating
    // their spacing; rounding the distance can skip a whole handwritten row.
    if !(2.5 * pitch..5.5 * pitch).contains(&(below - above)) {
        return None;
    }
    let (w, h) = mask.dimensions();
    let origin = (w as f32 / 2., h as f32 / 2.);
    let half = width / 2. + 0.18 * pitch;
    let mut ink = mask.clone();
    let mut profile = vec![0u32; h as usize];
    for (x, y, p) in ink.enumerate_pixels_mut() {
        if (x as f32 - origin.0).abs() > half {
            p[0] = 0;
        }
        profile[y as usize] += u32::from(p[0] != 0);
    }
    let mut prefix = Vec::with_capacity(profile.len() + 1);
    prefix.push(0u32);
    for count in profile {
        prefix.push(prefix.last()? + count);
    }
    let sum = |y: f32, radius: f32| {
        let lo = ((y - radius).max(0.) as usize).min(h as usize);
        let hi = (((y + radius).max(0.) as usize) + 1).min(h as usize);
        prefix[hi] - prefix[lo]
    };
    let guard_top = origin.1 + above;
    let guard_bottom = origin.1 + below;
    let mut peaks: Vec<_> = (0..h)
        .map(|y| y as f32)
        .filter(|y| *y > guard_top + 0.55 * pitch && *y < guard_bottom - 0.55 * pitch)
        .map(|y| (y, sum(y, 0.10 * pitch)))
        .collect();
    peaks.sort_by_key(|(_, mass)| std::cmp::Reverse(*mass));
    let strongest = peaks.first()?.1;
    let mut centers = vec![guard_top, guard_bottom];
    for (y, mass) in peaks {
        if mass < strongest / 4 || (mass as f32) < 0.018 * pitch * width {
            break;
        }
        if centers.iter().all(|c| (c - y).abs() > 0.60 * pitch) {
            centers.push(y);
        }
    }
    centers.sort_unstable_by(f32::total_cmp);
    let n = centers.len();
    if !(4..=6).contains(&n) || centers.windows(2).any(|cs| cs[1] - cs[0] > 1.5 * pitch) {
        return None;
    }
    let gap = (below - above) / (n - 1) as f32;
    for pair in centers[1..n - 1].windows(2) {
        // Each word needs a band of its own, with less ink between them.
        let mid = (pair[0] + pair[1]) * 0.5;
        if sum(mid, 0.1 * gap) * 2 >= sum(pair[0], 0.1 * gap).min(sum(pair[1], 0.1 * gap)) {
            return None;
        }
    }
    let bands: Vec<_> = (0..h)
        .map(|y| {
            centers
                .iter()
                .position(|cy| (*cy - y as f32).abs() < 0.18 * gap)
        })
        .collect();
    let partition = crate::ink_partition::partition_ink(&ink, &bands, false);
    // The paper ruling breaks up into isolated specks at this contrast.
    // Establish the word's span from letter-sized components first. Keep
    // detached dots and small strokes adjoining that span; a chain of
    // ruling specks must not grow the word sideways into a numeral.
    let mut parts = vec![std::collections::HashMap::new(); n - 2];
    for (i, (&row, &id)) in partition.owner.iter().zip(&partition.labels).enumerate() {
        if row < 2 || row as usize >= n {
            continue;
        }
        let (rect, mass) = parts[row as usize - 2]
            .entry(id)
            .or_insert_with(|| (empty(), 0usize));
        include(
            rect,
            (
                (i % w as usize) as f32 + 0.5 - origin.0,
                (i / w as usize) as f32 + 0.5 - origin.1,
            ),
        );
        *mass += 1;
    }
    let mut rows = Vec::new();
    let mut pixels = Vec::new();
    for group in parts {
        let mut body = empty();
        for &(rect, mass) in group.values() {
            if (mass as f32) >= 0.004 * gap * gap && rect[3] - rect[1] >= 0.16 * gap {
                include(&mut body, (rect[0], rect[1]));
                include(&mut body, (rect[2], rect[3]));
            }
        }
        let mut region = body;
        let mut total = 0;
        for (rect, mass) in group.into_values() {
            if rect[0] <= body[2] + 0.12 * gap
                && rect[2] >= body[0] - 0.12 * gap
                && mass >= 3
                && rect[3] - rect[1] >= 2.
            {
                include(&mut region, (rect[0], rect[1]));
                include(&mut region, (rect[2], rect[3]));
                total += mass;
            }
        }
        rows.push(region);
        pixels.push(total);
    }
    if rows.iter().zip(pixels).any(|(b, count)| {
        let (bw, bh) = (b[2] - b[0], b[3] - b[1]);
        (count as f32) < 0.025 * gap * width
            || bw < 0.4 * width
            || bh < 0.22 * gap
            || bh > 1.65 * gap
            || b[0] <= -half + 2.
            || b[2] >= half - 2.
    }) {
        return None;
    }
    Some(rows)
}

fn writing_mask(photo: &RgbImage, context: crate::split::Frame, pitch: f32) -> GrayImage {
    let crop = level_crop_in(photo, context);
    let (w, h) = crop.dimensions();
    let radius = (pitch * 0.15).ceil() as u32;
    let paper = box_filter(&crop, radius, radius);
    let contrast = GrayImage::from_fn(w, h, |x, y| {
        Luma([paper.get_pixel(x, y)[0].saturating_sub(crop.get_pixel(x, y)[0])])
    });
    let level = otsu_level(&contrast).max(15);
    GrayImage::from_fn(w, h, |x, y| {
        Luma([u8::from(contrast.get_pixel(x, y)[0] > level)])
    })
}

/// Search the photograph between established rows even when no single
/// detector contour covers the intervening writing.
pub(super) fn occupied_gap(
    photo: &RgbImage,
    dir: Direction,
    above: Rect,
    below: Rect,
    slots: &[Rect],
) -> Option<Vec<Quad>> {
    if slots.len() < 2 {
        return None;
    }
    let upper = center(above).1;
    let lower = center(below).1;
    let pitch = (lower - upper) / (slots.len() + 1) as f32;
    let left = above[0].min(below[0]) - 0.45 * pitch;
    let right = above[2].max(below[2]) + 0.6 * pitch;
    let area = [left, upper - 0.7 * pitch, right, lower + 0.7 * pitch];
    let (cx, cy) = center(area);
    let region = dir.quad_to_photo(&quad(area));
    let context = dir.frame(&region, 0.)?;
    if crate::read_budget::pixels_ceil(context).ok()? > crate::read_budget::MAX_READ_PIXELS {
        return None;
    }
    let mask = writing_mask(photo, context, pitch);
    let rows = bracketed_ink(
        &mask,
        right - left - 0.36 * pitch,
        upper - cy,
        lower - cy,
        pitch,
    )?;
    if rows.len() != slots.len() {
        return None;
    }
    rows.into_iter()
        .zip(slots)
        .map(|(r, slot)| {
            let y = cy + center(r).1;
            (slot[1]..slot[3]).contains(&y).then(|| {
                dir.quad_to_photo(&quad([
                    cx + r[0] - 1.,
                    cy + r[1] - 1.,
                    cx + r[2] + 1.,
                    cy + r[3] + 1.,
                ]))
            })
        })
        .collect()
}

fn split(photo: &RgbImage, dir: Direction, parent: &Quad, all: &[Rect]) -> Option<Vec<Quad>> {
    let frame = dir.frame(parent, 0.)?;
    let parent_bounds = bounds(&dir.quad_to_page(parent));
    let (cx, cy) = center(parent_bounds);
    let mut lines: Vec<f32> = all
        .iter()
        .filter_map(|r| {
            let (x, y) = center(*r);
            let w = r[2] - r[0];
            let h = r[3] - r[1];
            (w > 1.3 * h
                && (x - cx).abs() < frame.w * 0.7
                && (y - cy).abs() > frame.h * 0.46
                && (y - cy).abs() < 5. * frame.h)
                .then_some(y)
        })
        .collect();
    lines.sort_unstable_by(f32::total_cmp);
    let gaps: Vec<_> = lines
        .windows(2)
        .map(|p| p[1] - p[0])
        .filter(|g| *g > frame.h * 0.22 && *g < frame.h * 1.1)
        .collect();
    if gaps.len() < 2 {
        return None;
    }
    let pitch = median(gaps);
    if !(1.2 * pitch..4.5 * pitch).contains(&frame.h) || frame.w < pitch {
        return None;
    }
    let context = dir.frame(parent, 0.32)?;
    if crate::read_budget::pixels_ceil(context).ok()? > crate::read_budget::MAX_READ_PIXELS {
        return None;
    }
    let mask = writing_mask(photo, context, pitch);
    let (w, h) = mask.dimensions();
    if frame.h >= 2.1 * pitch {
        let above = lines.iter().copied().filter(|y| *y < cy).next_back();
        let below = lines.iter().copied().find(|y| *y > cy);
        if let Some(rows) = above
            .zip(below)
            .and_then(|(a, b)| bracketed_ink(&mask, frame.w, a - cy, b - cy, pitch))
        {
            return Some(
                rows.into_iter()
                    .map(|[l, t, r, b]| {
                        dir.quad_to_photo(&quad([
                            cx + l - 1.,
                            cy + t - 1.,
                            cx + r + 1.,
                            cy + b + 1.,
                        ]))
                    })
                    .collect(),
            );
        }
    }
    let labels = connected_components(&mask, Connectivity::Eight, Luma([0]));
    let mut parts = Vec::new();
    for (x, y, id) in labels.enumerate_pixels() {
        let id = id[0] as usize;
        if id == 0 {
            continue;
        }
        if parts.len() <= id {
            parts.resize_with(id + 1, || Part {
                rect: empty(),
                area: 0,
                sy: 0.,
            });
        }
        let p = &mut parts[id];
        let x = x as f32 + 0.5 - w as f32 / 2.;
        let y = y as f32 + 0.5 - h as f32 / 2.;
        include(&mut p.rect, (x, y));
        p.area += 1;
        p.sy += f64::from(y);
    }
    let parts: Vec<_> = parts
        .into_iter()
        .filter(|p| p.area >= 3 && p.y().abs() < frame.h * 0.54)
        .collect();
    let in_parent = |p: &Part| center(p.rect).0.abs() < frame.w * 0.53;
    let mut bodies: Vec<_> = parts
        .iter()
        .filter(|p| {
            in_parent(p)
                && p.area as f32 > pitch * pitch * 0.004
                && p.rect[3] - p.rect[1] > pitch * 0.16
        })
        .collect();
    bodies.sort_by(|a, b| a.y().total_cmp(&b.y()));
    // Find independent bands of pen inside the contour. A detector can
    // wrap three successive words in exactly the same way as it wraps two.
    let mut cuts: Vec<_> = bodies
        .windows(2)
        .filter(|pair| pair[1].y() - pair[0].y() >= pitch * 0.42)
        .map(|pair| (pair[1].y() + pair[0].y()) / 2.)
        .collect();
    if cuts.is_empty() {
        return None;
    }
    if bodies.last()?.y() - bodies.first()?.y() < 1.65 * pitch {
        // For a two-row contour use the strongest separation; a detached
        // ascender can introduce a smaller gap inside a word.
        let pair = bodies
            .windows(2)
            .max_by(|a, b| (a[1].y() - a[0].y()).total_cmp(&(b[1].y() - b[0].y())))?;
        cuts = vec![(pair[1].y() + pair[0].y()) / 2.];
    }
    let row_of = |y| cuts.partition_point(|cut| *cut < y);
    let nrows = cuts.len() + 1;
    let mut centres = vec![0.; nrows];
    let mut mass = vec![0.; nrows];
    for p in bodies {
        let k = row_of(p.y());
        mass[k] += p.area as f32;
        centres[k] += p.sy as f32;
    }
    for (centre, area) in centres.iter_mut().zip(mass) {
        *centre /= area;
    }
    let intervals: Vec<_> = centres.windows(2).map(|ys| ys[1] - ys[0]).collect();
    let first = centres[0];
    let last = *centres.last()?;
    if intervals
        .iter()
        .any(|gap| !(0.72 * pitch..1.32 * pitch).contains(gap))
        || first > -0.12 * frame.h
        || last < 0.12 * frame.h
    {
        return None;
    }
    let local_gap = median(intervals);
    if !lines.iter().any(|&y| {
        (y - (cy + first - local_gap)).abs() < 0.3 * pitch
            || (y - (cy + last + local_gap)).abs() < 0.3 * pitch
    }) {
        return None;
    }
    let mut rows = vec![empty(); nrows];
    for p in parts.iter().filter(|p| in_parent(p)) {
        let k = row_of(p.y());
        let [l, t, r, b] = p.rect;
        include(&mut rows[k], (l, t));
        include(&mut rows[k], (r, b));
    }
    // A cropped detector contour still provides a row centre. A final
    // disconnected letter may lie beyond its side. Require an entire
    // component in the context, on this baseline and close to owned ink.
    let body_extents = rows.clone();
    for p in parts.iter().filter(|p| !in_parent(p)) {
        let k = row_of(p.y());
        let [l, t, r, b] = p.rect;
        let row = body_extents[k];
        let letter_height = b - t;
        let gap = (l - row[2]).max(row[0] - r);
        if (p.y() - centres[k]).abs() <= 0.3 * local_gap
            && letter_height >= 0.16 * local_gap
            && letter_height <= local_gap
            && gap <= 0.5 * letter_height
            && l > 1. - w as f32 / 2.
            && r < w as f32 / 2. - 1.
            && !all.iter().any(|other| {
                let (x, y) = (cx + center(p.rect).0, cy + p.y());
                *other != parent_bounds
                    && (other[0]..other[2]).contains(&x)
                    && (other[1]..other[3]).contains(&y)
            })
        {
            include(&mut rows[k], (l, t));
            include(&mut rows[k], (r, b));
        }
    }
    if rows.windows(2).any(|pair| {
        let [a, b] = [pair[0], pair[1]];
        let narrow = (a[2] - a[0]).min(b[2] - b[0]);
        narrow < 0.37 * frame.w || a[2].min(b[2]) - a[0].max(b[0]) < 0.65 * narrow
    }) || rows.iter().any(|r| {
        r[3] - r[1] < 0.22 * pitch
            || r[3] - r[1] > 1.55 * pitch
            || r[2] - r[0] < 1.25 * (r[3] - r[1])
    }) {
        return None;
    }
    Some(
        rows.into_iter()
            .map(|[l, t, r, b]| {
                dir.quad_to_photo(&quad([cx + l - 1., cy + t - 1., cx + r + 1., cy + b + 1.]))
            })
            .collect(),
    )
}

pub(super) fn separate(photo: &RgbImage, quads: &mut Vec<Quad>) {
    let dir = PageAxis::from_detections(quads).direction(false);
    let all: Vec<_> = quads.iter().map(|q| bounds(&dir.quad_to_page(q))).collect();
    for i in (0..quads.len()).rev() {
        if let Some(pair) = split(photo, dir, &quads[i], &all) {
            // An overlapping contour may already represent one of the rows.
            if pair.iter().any(|q| {
                let (x, y) = center(bounds(&dir.quad_to_page(q)));
                all.iter()
                    .enumerate()
                    .any(|(k, r)| k != i && (r[0]..r[2]).contains(&x) && (r[1]..r[3]).contains(&y))
            }) {
                continue;
            }
            quads.splice(i..=i, pair);
        }
    }
    separate_overlapping_rows(photo, dir, quads);
}

// One scale can find the top word while another returns a contour around
// both words. The count is already correct. Re-measure the two existing
// rows together when the words above and below independently agree on pitch.
fn separate_overlapping_rows(photo: &RgbImage, dir: Direction, quads: &mut [Quad]) {
    let mut all: Vec<_> = quads.iter().map(|q| bounds(&dir.quad_to_page(q))).collect();
    for i in 0..all.len() {
        let parent = all[i];
        let (cx, cy) = center(parent);
        let width = parent[2] - parent[0];
        let height = parent[3] - parent[1];
        if height < 12. || width < height * 0.65 {
            continue;
        }
        let aligned = |r: Rect| {
            let w = r[2] - r[0];
            w >= width * 0.5
                && w <= width * 2.
                && r[2].min(parent[2]) - r[0].max(parent[0]) >= w.min(width) * 0.7
        };
        let smaller = |r: Rect| {
            let y = center(r).1;
            let h = r[3] - r[1];
            aligned(r)
                && (0.20 * height..0.62 * height).contains(&h)
                && parent[3].min(r[3]) - parent[1].max(r[1]) >= 0.75 * h
                && (0.17 * height..0.49 * height).contains(&(y - cy).abs())
        };
        let mut embedded = all.iter().enumerate().filter(|(_, r)| smaller(**r));
        let Some((j, short)) = embedded.next() else {
            continue;
        };
        if embedded.next().is_some() {
            continue;
        }
        let short_y = center(*short).1;
        let mut above = f32::NEG_INFINITY;
        let mut below = f32::INFINITY;
        for &r in &all {
            if aligned(r) && r[3] - r[1] < height * 0.9 {
                let y = center(r).1;
                if y < parent[1] {
                    above = above.max(y);
                }
                if y > parent[3] {
                    below = below.min(y);
                }
            }
        }
        let pitch = (below - above) / 3.;
        if !pitch.is_finite() || !(1.25 * pitch..2.65 * pitch).contains(&height) {
            continue;
        }
        let upper = short_y < cy;
        let adjacent = if upper {
            short_y - above
        } else {
            below - short_y
        };
        if !(0.7 * pitch..1.3 * pitch).contains(&adjacent) {
            continue;
        }
        let area = [
            cx - width / 2. - pitch * 0.4,
            above - pitch / 2.,
            cx + width / 2. + pitch * 0.4,
            below + pitch / 2.,
        ];
        let Some(frame) = dir.frame(&dir.quad_to_photo(&quad(area)), 0.) else {
            continue;
        };
        if !crate::read_budget::pixels_ceil(frame)
            .is_ok_and(|n| n <= crate::read_budget::MAX_READ_PIXELS)
        {
            continue;
        }
        let mid = (above + below) / 2.;
        let mask = writing_mask(photo, frame, pitch);
        let Some(rows) = bracketed_ink(&mask, width, above - mid, below - mid, pitch) else {
            continue;
        };
        let [first, second] = rows.as_slice() else {
            continue;
        };
        let (known, other) = if upper {
            (*first, *second)
        } else {
            (*second, *first)
        };
        if (center(known).1 + mid - short_y).abs() > 0.30 * pitch {
            continue;
        }
        for (idx, [l, t, r, b]) in [(i, other), (j, known)] {
            all[idx] = [cx + l - 1., mid + t - 1., cx + r + 1., mid + b + 1.];
            quads[idx] = dir.quad_to_photo(&quad(all[idx]));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn a_pen_contact_does_not_erase_two_supported_rows() {
        let mut ink = GrayImage::new(220, 250);
        for y in [85, 125, 165] {
            for yy in y - 6..=y + 6 {
                for x in 80..140 {
                    ink.put_pixel(x, yy, Luma([1]));
                }
            }
        }
        for y in 86..125 {
            ink.put_pixel(95, y, Luma([1]));
        }
        let rows = bracketed_ink(&ink, 82., -80., 80., 40.).unwrap();
        assert_eq!(rows.len(), 3);
        for (r, y) in rows.iter().zip([-40., 0., 40.]) {
            assert!(r[0] < -29. && r[2] > 29. && r[1] < y - 5. && r[3] > y + 5.);
            assert!(r[1] > y - 39. && r[3] < y + 39.);
        }
        for y in 78..173 {
            for x in 80..140 {
                ink.put_pixel(x, y, Luma([1]));
            }
        }
        assert!(bracketed_ink(&ink, 82., -80., 80., 40.).is_none());
    }
    #[test]
    fn one_contour_can_span_three_real_rows() {
        let mut image = RgbImage::from_pixel(200, 300, Rgb([240; 3]));
        let mut boxes = Vec::new();
        for y in (30..=240).step_by(30) {
            for offset in [0, 16, 32, 48] {
                for yy in y - 5..=y + 5 {
                    for xx in 45 + offset..=50 + offset {
                        image.put_pixel(xx, yy, Rgb([24; 3]));
                    }
                }
            }
            boxes.push(quad([42., (y - 7) as f32, 102., (y + 7) as f32]));
        }
        boxes.splice(2..5, [quad([42., 82., 102., 158.])]);
        separate(&image, &mut boxes);
        assert_eq!(boxes.len(), 8);
        for (q, y) in boxes[2..5].iter().zip([90., 120., 150.]) {
            let [left, top, right, bottom] = bounds(q);
            assert!(left <= 45. && right >= 98. && top <= y - 5. && bottom >= y + 5.);
            assert!(top > y - 15. && bottom < y + 15.);
        }
    }

    #[test]
    fn two_ink_bodies_follow_the_neighbouring_pitch_but_one_does_not_split() {
        let mut photo = RgbImage::from_pixel(200, 220, Rgb([230; 3]));
        let mut words = Vec::new();
        for y in [30, 60, 90, 120, 150, 180] {
            for x in [44, 56, 68, 80, 92, 104] {
                for yy in y - 5..=y + 5 {
                    for xx in x..=x + 2 {
                        photo.put_pixel(xx, yy, Rgb([30; 3]));
                    }
                }
            }
            words.push(quad([42., (y - 7) as f32, 109., (y + 7) as f32]));
        }
        // Give the first single word a tall detector box too. Only the
        // contour over rows three and four contains two aligned bodies.
        words[0] = quad([42., 9., 109., 48.]);
        words.splice(2..4, [quad([42., 82., 109., 128.])]);
        // The last letter of the lower word is outside the original
        // contour. The upper word ends before that letter.
        for y in 114..=126 {
            for x in 111..=116 {
                photo.put_pixel(x, y, Rgb([30; 3]));
            }
        }
        separate(&photo, &mut words);
        assert_eq!(words.len(), 6);
        assert_eq!(words[0], quad([42., 9., 109., 48.]));
        assert!(bounds(&words[2])[2] < 111.);
        assert!(bounds(&words[3])[2] >= 116.);
        for (q, expected_y) in words[2..4].iter().zip([90., 120.]) {
            let b = bounds(q);
            assert!(
                b[0] <= 44. && b[2] >= 106. && b[1] <= expected_y - 5. && b[3] >= expected_y + 5.
            );
            assert!(b[3] - b[1] < 20.);
        }
    }
}
