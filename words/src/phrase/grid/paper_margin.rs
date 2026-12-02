//! Remove a blank band above or below a finished word in its own quadrilateral.
use super::Quad;
use image::RgbImage;
use std::collections::VecDeque;

fn interpolate(a: (f32, f32), b: (f32, f32), t: f32) -> (f32, f32) {
    (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1))
}

// A horizontal maximum or minimum filter. Transpose the output so the next
// pass applies the same filter vertically. Each index enters the deque once.
fn extremum_transposed(input: &[u8], w: usize, h: usize, radius: usize, maximum: bool) -> Vec<u8> {
    let mut result = vec![0; input.len()];
    let mut queue = VecDeque::<usize>::new();
    for (y, row) in input.chunks_exact(w).enumerate() {
        queue.clear();
        let mut next = 0;
        for x in 0..w {
            while queue.front().is_some_and(|&i| i < x.saturating_sub(radius)) {
                queue.pop_front();
            }
            while next < (x + radius + 1).min(w) {
                while queue.back().is_some_and(|&i| {
                    if maximum {
                        row[i] <= row[next]
                    } else {
                        row[i] >= row[next]
                    }
                }) {
                    queue.pop_back();
                }
                queue.push_back(next);
                next += 1;
            }
            result[x * h + y] = row[queue[0]];
        }
    }
    result
}

pub(super) fn local_paper(channel: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    let mut paper = channel.to_vec();
    for maximum in [true, false] {
        let rotated = extremum_transposed(&paper, w, h, radius, maximum);
        paper = extremum_transposed(&rotated, h, w, radius, maximum);
    }
    paper
}

pub(super) fn percentile(hist: &[usize; 256], rank: usize) -> usize {
    let mut count = 0;
    hist.iter()
        .position(|&n| {
            count += n;
            count > rank
        })
        .unwrap_or(255)
}

fn distance(a: (f32, f32), b: (f32, f32), p: (f32, f32)) -> f32 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    (dx * (p.1 - a.1) - dy * (p.0 - a.0)) / dx.hypot(dy).max(0.001)
}

// Check the native pixels exposed when a crop pivots about a letter tip.
fn no_new_ink(
    photo: &RgbImage,
    triangle: [(f32, f32); 3],
    radius: u32,
) -> bool {
    let mut lo = (f32::INFINITY, f32::INFINITY);
    let mut hi = (0f32, 0f32);
    for (x, y) in triangle {
        if x < 0. || y < 0. || x > photo.width() as f32 || y > photo.height() as f32 {
            return false;
        }
        lo = (lo.0.min(x), lo.1.min(y));
        hi = (hi.0.max(x), hi.1.max(y));
    }
    let r = radius as i32;
    let d = (radius as f32 * std::f32::consts::FRAC_1_SQRT_2).round() as i32;
    let offsets = [
        (r, 0),
        (-r, 0),
        (0, r),
        (0, -r),
        (d, d),
        (-d, d),
        (d, -d),
        (-d, -d),
    ];
    let darker = |x: u32, y: u32| {
        let pixel = photo.get_pixel(x, y);
        offsets
            .iter()
            .filter(|&&(dx, dy)| {
                let xx = x.saturating_add_signed(dx).min(photo.width() - 1);
                let yy = y.saturating_add_signed(dy).min(photo.height() - 1);
                let nearby = photo.get_pixel(xx, yy);
                (0..3).any(|i| nearby[i].saturating_sub(pixel[i]) >= 12)
            })
            .take(4)
            .count()
            == 4
    };
    for y in lo.1 as u32..hi.1.ceil() as u32 {
        for x in lo.0 as u32..hi.0.ceil() as u32 {
            if crate::split::inside(&triangle, x as f32 + 0.5, y as f32 + 0.5)
                && darker(x, y)
            {
                return false;
            }
        }
    }
    true
}

pub(super) fn twice_area(q: Quad) -> f32 {
    let [a, b, c, d] = q.0;
    ((c.0 - a.0) * (d.1 - b.1) - (c.1 - a.1) * (d.0 - b.0)).abs()
}

struct WordPaper<'a> {
    photo: Option<&'a RgbImage>,
    ink: &'a [(f32, f32)],
    margin: f32,
    dotted_baseline: bool,
}

impl WordPaper<'_> {
    fn fit_paper_edge(
        &self,
        q: Quad,
        edge: usize,
        slacks: &[f32],
    ) -> Quad {
        let Self {
            photo,
            ink,
            margin,
            dotted_baseline,
        } = *self;
        let next = (edge + 1) % 4;
        let (a, b) = (q.0[edge], q.0[next]);
        let clearance: Vec<_> = ink.iter().map(|&p| distance(a, b, p).min(2.)).collect();
        let mut best = q;
        let mut best_area = twice_area(q);
        for &slack in slacks {
            // Measured dots identify bare paper even in a narrow wedge below
            // the final letter of a dotted field.
            let minimum_gain = if dotted_baseline && edge == 2 && slack == 0. {
                1.
            } else {
                margin
            };
            for (moving, anchor, toward, back) in [
                (edge, next, q.0[(edge + 3) % 4], q.0[(next + 1) % 4]),
                (next, edge, q.0[(next + 1) % 4], q.0[(edge + 3) % 4]),
            ] {
                let source = q.0[moving];
                let fixed = q.0[anchor];
                let length = (back.0 - fixed.0).hypot(back.1 - fixed.1);
                let pivot = interpolate(fixed, back, -slack / length.max(1.));
                let mut lo = 0.;
                let mut hi = 0.5;
                for _ in 0..9 {
                    let mid = (lo + hi) / 2.;
                    let point = interpolate(source, toward, mid);
                    let (l, r) = if moving == edge {
                        (point, pivot)
                    } else {
                        (pivot, point)
                    };
                    if ink
                        .iter()
                        .zip(&clearance)
                        .all(|(&p, &keep)| distance(l, r, p) + 0.001 >= keep)
                    {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let point = interpolate(source, toward, lo);
                if distance(a, b, point) + distance(a, b, pivot) <= minimum_gain {
                    continue;
                }
                let mut candidate = q;
                candidate.0[moving] = point;
                candidate.0[anchor] = pivot;
                let area = twice_area(candidate);
                if area >= best_area {
                    continue;
                }
                if let Some(photo) = photo.filter(|_| slack > 0.) {
                    let start = distance(pivot, point, fixed);
                    let end = distance(pivot, point, source);
                    let crossing = interpolate(fixed, source, start / (start - end));
                    let wedge = [fixed, pivot, crossing];
                    if !no_new_ink(photo, wedge, margin.ceil() as u32) {
                        continue;
                    }
                }
                best = candidate;
                best_area = area;
            }
        }
        best
    }
}

/// Without a photograph only inward pivots are permitted. Ink coordinates
/// and the quad may then share any rigid frame.
pub(super) fn trim_empty_corners(
    photo: Option<&RgbImage>,
    mut q: Quad,
    ink: &[(f32, f32)],
    margin: f32,
    dotted_baseline: bool,
) -> Quad {
    let paper = WordPaper {
        photo,
        ink,
        margin,
        dotted_baseline,
    };
    for edge in 0..4 {
        q = paper.fit_paper_edge(q, edge, &[0.]);
    }
    if photo.is_none() {
        return q;
    }
    // Before the other word outlines have settled, limit the adjustment
    // to a single side pivoting through two source pixels of bare paper.
    let mut best = q;
    for edge in 0..4 {
        let fit = paper.fit_paper_edge(q, edge, &[2.]);
        if twice_area(fit) < twice_area(best) {
            best = fit;
        }
    }
    best
}

// At a crossing, the letter and the printed dot are one connected
// component. Use the measured dot pitch to predict the small area in
// which the two can touch, then distinguish the inks by their colour.
fn clear_joined_dots(
    contrast: &mut [u8],
    pixels: &[[u8; 3]],
    w: usize,
    h: usize,
    threshold: usize,
    parts: &super::ink_width::Components,
    dotted: &[bool],
) {
    let mut sites = parts
        .bounds
        .iter()
        .zip(dotted)
        .filter_map(|(&[l, t, r, b], &dot)| {
            dot.then_some((
                (l + r) as f32 * 0.5,
                (t + b) as f32 * 0.5,
                (r - l) as f32,
                (b - t) as f32,
            ))
        })
        .collect::<Vec<_>>();
    sites.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut gaps = sites
        .windows(2)
        .map(|p| p[1].0 - p[0].0)
        .collect::<Vec<_>>();
    gaps.sort_unstable_by(f32::total_cmp);
    let pitch = gaps[gaps.len() / 3];
    if pitch < 3. {
        return;
    }
    let mut print = [[0; 511]; 3];
    let mut pen = [[0; 511]; 3];
    let mut nprint = 0;
    let mut npen = 0;
    for (k, (&level, rgb)) in contrast.iter().zip(pixels).enumerate() {
        let y = k / w;
        let hist = if dotted[parts.ids[k]] {
            nprint += 1;
            &mut print
        } else if (h / 4..3 * h / 4).contains(&y) && level as usize >= 2 * threshold {
            npen += 1;
            &mut pen
        } else {
            continue;
        };
        for (c, count) in hist.iter_mut().enumerate() {
            count[(255 + i32::from(rgb[c]) - i32::from(rgb[(c + 1) % 3])) as usize] += 1;
        }
    }
    if npen < w || nprint == 0 {
        return;
    }
    let quantile = |hist: &[usize; 511], rank: usize| {
        let mut sum = 0;
        hist.iter()
            .position(|&n| {
                sum += n;
                sum > rank
            })
            .unwrap_or(510) as i32
            - 255
    };
    let mut best = (0, 0, 1, 0);
    for c in 0..3 {
        for direction in [-1, 1] {
            let (pen_decile, print_decile) = if direction == 1 { (1, 9) } else { (9, 1) };
            let a = direction * quantile(&pen[c], npen * pen_decile / 10);
            let b = direction * quantile(&print[c], nprint * print_decile / 10);
            if a - b > best.0 {
                best = (a - b, c, direction, b);
            }
        }
    }
    let (gap, c, direction, print_edge) = best;
    if gap < 24 {
        return;
    }
    let print_range = print
        .map(|hist| (quantile(&hist, nprint / 20) - 8)..=(quantile(&hist, nprint * 19 / 20) + 8));
    let is_print = |k: usize| {
        (0..3).all(|c| {
            print_range[c].contains(&(i32::from(pixels[k][c]) - i32::from(pixels[k][(c + 1) % 3])))
        })
    };
    let is_pen = |k: usize| {
        direction * (i32::from(pixels[k][c]) - i32::from(pixels[k][(c + 1) % 3]))
            > print_edge + gap / 4
    };
    for pair in sites.windows(2) {
        let (x, y, sx, sy) = pair[0];
        let (dx, dy) = (pair[1].0 - x, pair[1].1 - y);
        if (dx - pitch).abs() > 0.15 * pitch || dy.abs() > 0.2 * dx + 1. {
            continue;
        }
        let rx = 0.5 * sx + 1.;
        let ry = 0.5 * sy + 1.;
        for step in [-3., -2., -1., 2., 3., 4.] {
            let (u, v) = (x + step * dx, y + step * dy);
            for yy in (v - ry).max(0.) as usize..((v + ry).ceil() as usize).min(h) {
                for xx in (u - rx).max(0.) as usize..((u + rx).ceil() as usize).min(w) {
                    let k = yy * w + xx;
                    if contrast[k] == 0 || !is_print(k) {
                        continue;
                    }
                    // Preserve the mixed boundary around a coloured stroke.
                    let near_pen = (yy.saturating_sub(1)..=(yy + 1).min(h - 1)).any(|row| {
                        (xx.saturating_sub(1)..=(xx + 1).min(w - 1))
                            .any(|col| is_pen(row * w + col))
                    });
                    if !near_pen {
                        contrast[k] = 0;
                    }
                }
            }
        }
    }
}

// A dotted writing line can set the apparent bottom of the word. Work
// with whole components at the same faint threshold used to protect pen:
// dots joined to letters must remain in the crop.
fn discard_printed_dots(
    contrast: &mut [u8],
    pixels: &[[u8; 3]],
    w: usize,
    h: usize,
    threshold: usize,
) -> bool {
    use super::ink_width::{label_components, on_dotted_line};

    // Repeated exposed dots make multiple separate runs across the lower
    // rows. Avoid labelling the image when it lacks that evidence.
    let runs = |row: &[u8]| {
        row.windows(2)
            .filter(|p| (p[0] as usize) < threshold && p[1] as usize >= threshold)
            .count()
    };
    if !contrast
        .chunks_exact(w)
        .skip(3 * h / 4)
        .any(|row| runs(row) >= 6)
    {
        return false;
    }
    let mask = contrast
        .chunks_exact(w)
        .map(|row| row.iter().map(|&p| p as usize >= threshold).collect())
        .collect::<Vec<_>>();
    let parts = label_components(&mask);
    if parts.sizes.len() > 512 {
        return false;
    }
    let mut dotted = vec![false; parts.sizes.len()];
    let (mut left, mut right, mut count) = (w, 0, 0);
    for (id, &[l, t, r, b]) in parts.bounds.iter().enumerate().skip(1) {
        let (width, height) = (r - l, b - t);
        if t < 3 * h / 4
            || width.max(height) > (h / 8).max(3)
            || width.max(height) > 2 * width.min(height)
            || parts.sizes[id] < 2
            || !on_dotted_line(&parts, id)
        {
            continue;
        }
        dotted[id] = true;
        left = left.min(l);
        right = right.max(r);
        count += 1;
    }
    if count < 6 || right.saturating_sub(left) < w / 2 {
        return false;
    }
    clear_joined_dots(contrast, pixels, w, h, threshold, &parts, &dotted);
    for (value, id) in contrast.iter_mut().zip(parts.ids) {
        if dotted[id] {
            *value = 0;
        }
    }
    true
}

pub(in crate::phrase) fn trim(photo: &RgbImage, quad: Quad) -> Quad {
    let [tl, tr, br, bl] = quad.0;
    let length = |a: (f32, f32), b: (f32, f32)| (a.0 - b.0).hypot(a.1 - b.1);
    let w = length(tl, tr).max(length(bl, br)).ceil() as usize;
    let h = length(tl, bl).max(length(tr, br)).ceil() as usize;
    if h < 8 || w < h || w.saturating_mul(h) > crate::read_budget::MAX_READ_PIXELS as usize {
        return quad;
    }
    // Sample each channel so pale coloured strokes can still distinguish
    // themselves from the paper. Keep a small guard when mapping back.
    let mut pixels = Vec::with_capacity(w * h);
    for y in 0..h {
        let t = (y as f32 + 0.5) / h as f32;
        let (l, r) = (interpolate(tl, bl, t), interpolate(tr, br, t));
        for x in 0..w {
            let (u, v) = interpolate(l, r, (x as f32 + 0.5) / w as f32);
            let Some(sample) = image::imageops::sample_bilinear(
                photo,
                u / photo.width() as f32,
                v / photo.height() as f32,
            ) else {
                return quad;
            };
            pixels.push(sample.0);
        }
    }
    let radius = (h / 5).max(3);
    let mut contrast = vec![0u8; pixels.len()];
    for c in 0..3 {
        let channel: Vec<_> = pixels.iter().map(|p| p[c]).collect();
        let paper = local_paper(&channel, w, h, radius);
        for ((d, v), p) in contrast.iter_mut().zip(channel).zip(paper) {
            *d = (*d).max(p.saturating_sub(v));
        }
    }
    let mut histogram = [0; 256];
    for &d in &contrast {
        histogram[d as usize] += 1;
    }
    let median = percentile(&histogram, contrast.len() / 2);
    let mut deviations = [0; 256];
    for (value, n) in histogram.iter().enumerate() {
        deviations[value.abs_diff(median)] += n;
    }
    let deviation = percentile(&deviations, contrast.len() / 2).max(1);
    let threshold = (median + 5 * deviation).max(12);
    // A long, fine stroke can traverse a word while covering very little
    // of its rectangle. When the area test misses it, measure the span of
    // strong pen in the word and require support on adjacent samples. Use
    // a more sensitive cutoff for protecting pale ink in that sparse crop.
    let mut has_baseline = false;
    let threshold = if percentile(&histogram, contrast.len() * 9 / 10) >= 3 * threshold {
        threshold
    } else {
        let mut supported = vec![false; w];
        for (upper, lower) in contrast
            .chunks_exact(w)
            .zip(contrast.chunks_exact(w).skip(1))
        {
            for (x, (&a, &b)) in upper.iter().zip(lower).enumerate() {
                supported[x] |= usize::from(a.min(b)) >= 3 * threshold;
            }
        }
        if 2 * supported.iter().filter(|&&pen| pen).count() >= w {
            (threshold * 2 / 3).max(8)
        } else {
            // Broad marker letters can occupy enough of the crop to inflate
            // its estimated paper noise. Use the paper side of the contrast
            // histogram only when repeated, separate printed dots confirm
            // the field and the darker class spans a genuine word body.
            let sample = image::GrayImage::from_raw(w as u32, h as u32, contrast).unwrap();
            let split = imageproc::contrast::otsu_level(&sample) as usize;
            contrast = sample.into_raw();
            let paper_count = histogram[..=split].iter().sum::<usize>();
            let paper_median = percentile(&histogram, paper_count / 2);
            let mut paper_deviations = [0; 256];
            for (value, count) in histogram[..=split].iter().enumerate() {
                paper_deviations[value.abs_diff(paper_median)] += count;
            }
            let paper_noise =
                (paper_median + 5 * percentile(&paper_deviations, paper_count / 2).max(1)).max(12);
            let body = &contrast[w * (h / 4)..w * (3 * h / 4)];
            let dark_columns = (0..w)
                .filter(|&x| body[x..].iter().step_by(w).any(|&d| usize::from(d) > split))
                .count();
            if paper_noise >= split
                || 2 * dark_columns < w
                || !discard_printed_dots(&mut contrast, &pixels, w, h, paper_noise)
            {
                return quad;
            }
            has_baseline = true;
            paper_noise
        }
    };

    // A strong pixel or three adjoining faint pixels protect the entire
    // row. This includes detached dots and hairlines outside the word body.
    has_baseline = has_baseline || discard_printed_dots(&mut contrast, &pixels, w, h, threshold);
    let occupied = |x: usize, y: usize| {
        let delta = contrast[y * w + x] as usize;
        if delta < threshold {
            return false;
        }
        if delta >= 2 * threshold {
            return true;
        }
        let mut support = 0;
        for row in y.saturating_sub(1)..=(y + 1).min(h - 1) {
            for col in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                support += usize::from(contrast[row * w + col] as usize >= threshold);
            }
        }
        support >= 3
    };
    let mut endpoints = Vec::with_capacity(2 * w);
    let (mut first, mut last) = (h, 0);
    for x in 0..w {
        let Some(t) = (0..h).find(|&y| occupied(x, y)) else {
            continue;
        };
        let b = (t..h).rfind(|&y| occupied(x, y)).unwrap();
        first = first.min(t);
        last = last.max(b);
        for y in [t, b] {
            let v = (y as f32 + 0.5) / h as f32;
            endpoints.push(interpolate(
                interpolate(tl, bl, v),
                interpolate(tr, br, v),
                (x as f32 + 0.5) / w as f32,
            ));
        }
    }
    if endpoints.is_empty() {
        return quad;
    }
    let margin = (0.12 * h as f32).ceil().max(5.) as usize;
    let mut top = first.saturating_sub(2);
    let mut end = (last + 3).min(h);
    let band_margin = if has_baseline { 2 } else { margin };
    if top < band_margin {
        top = 0;
    }
    if h - end < band_margin {
        end = h;
    }
    let crop = if (top == 0 && end == h) || ((end - top) as f32) < 0.4 * h as f32 {
        quad
    } else {
        let (top, end) = (top as f32 / h as f32, end as f32 / h as f32);
        Quad([
            interpolate(tl, bl, top),
            interpolate(tr, br, top),
            interpolate(tr, br, end),
            interpolate(tl, bl, end),
        ])
    };

    trim_empty_corners(Some(photo), crop, &endpoints, margin as f32, has_baseline)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn a_dotted_form_line_preserves_the_descender_that_crosses_it() {
        let (w, h) = (140, 60);
        let mut levels = vec![0; w * h];
        for y in 0..h {
            for x in 0..w {
                if ((48..51).contains(&y) && x % 8 < 3)
                    || ((126..130).contains(&x) && (25..55).contains(&y))
                    || ((23..26).contains(&x) && (8..11).contains(&y))
                {
                    levels[y * w + x] = 140;
                }
            }
        }
        assert!(discard_printed_dots(
            &mut levels,
            &vec![[140; 3]; w * h],
            w,
            h,
            20
        ));
        assert_eq!(levels[49 * w + 9], 0);
        assert_eq!(levels[54 * w + 128], 140);
        assert_eq!(levels[9 * w + 24], 140);
    }

    #[test]
    fn two_inks_meeting_at_a_printed_dot_retain_the_complete_marker_stroke() {
        let (w, h) = (140, 60);
        let mut levels = vec![0; w * h];
        let mut pixels = vec![[230; 3]; w * h];
        for y in 0..h {
            for x in 0..w {
                let k = y * w + x;
                if (48..52).contains(&y) && x % 8 < 3 {
                    levels[k] = 170;
                    pixels[k] = [60; 3];
                }
                if (24..33).contains(&x) && (15..49).contains(&y) {
                    levels[k] = 195;
                    pixels[k] = [22, 35, 145];
                }
            }
        }
        assert!(discard_printed_dots(&mut levels, &pixels, w, h, 20));
        assert_eq!(levels[51 * w + 25], 0);
        for k in 0..pixels.len() {
            if pixels[k][2] == 145 {
                assert_eq!(levels[k], 195);
            }
        }
    }

    #[test]
    fn a_dot_at_one_end_leaves_room_to_tighten_the_other_corner() {
        let q = Quad([(0., 0.), (120., 0.), (120., 64.), (0., 64.)]);
        let photo = RgbImage::from_fn(120, 64, |x, y| {
            let body = (33..58).contains(&y) && x % 11 < 5;
            let dot = (5..9).contains(&x) && (3..7).contains(&y);
            Rgb([if body || dot { 45 } else { 235 }; 3])
        });
        let result = trim(&photo, q);
        assert!(result.0[1].1 > 20., "{result:?}");
        for (x, y, pixel) in photo.enumerate_pixels() {
            if pixel[0] == 45 {
                assert!(crate::split::inside(
                    &result.0,
                    x as f32 + 0.5,
                    y as f32 + 0.5
                ));
            }
        }
    }

    #[test]
    fn shifting_the_pivot_onto_paper_keeps_an_inset_descender() {
        let photo = RgbImage::from_pixel(150, 100, Rgb([240; 3]));
        let q = Quad([(10., 10.), (130., 10.), (130., 80.), (10., 80.)]);
        let ink = [
            (10.5, 10.5),
            (129.5, 10.5),
            (129.5, 30.),
            (20., 79.5),
            (10.5, 40.),
        ];
        let fit = trim_empty_corners(Some(&photo), q, &ink, 5., false);
        assert!(fit.0[2].1 < 70., "{fit:?}");
        assert!(ink.iter().all(|&(x, y)| crate::split::inside(&fit.0, x, y)));
    }

    #[test]
    fn an_outside_pen_stroke_vetoes_a_pivot_into_its_triangle() {
        let mut photo = RgbImage::from_pixel(25, 25, Rgb([240; 3]));
        let triangle = [(2., 10.), (2., 12.), (18., 10.)];
        assert!(no_new_ink(&photo, triangle, 3));
        photo.put_pixel(4, 11, Rgb([65; 3]));
        assert!(!no_new_ink(&photo, triangle, 3));
    }

    #[test]
    fn a_highlight_beside_the_word_does_not_hold_the_corner_open() {
        let mut photo = RgbImage::from_pixel(25, 25, Rgb([210; 3]));
        let triangle = [(2., 10.), (2., 12.), (18., 10.)];
        photo.put_pixel(4, 8, Rgb([240; 3]));
        assert!(no_new_ink(&photo, triangle, 3));
        photo.put_pixel(4, 11, Rgb([195; 3]));
        assert!(!no_new_ink(&photo, triangle, 3));
    }

    #[test]
    fn thin_handwriting_can_span_a_word_without_filling_a_tenth_of_the_crop() {
        let q = Quad([(0., 0.), (180., 0.), (180., 80.), (0., 80.)]);
        let photo = RgbImage::from_fn(180, 80, |x, y| {
            let diagonal = (8..174).contains(&x) && (35..39).contains(&(y + x / 10));
            let pale_dot = (86..89).contains(&x) && (7..10).contains(&y);
            Rgb([if diagonal {
                40
            } else if pale_dot {
                195
            } else {
                225
            }; 3])
        });
        let result = trim(&photo, q);
        assert!(result.0[2].1 < 60., "{result:?}");
        for (x, y, p) in photo.enumerate_pixels() {
            if p[0] < 225 {
                assert!(crate::split::inside(
                    &result.0,
                    x as f32 + 0.5,
                    y as f32 + 0.5
                ));
            }
        }
    }

    #[test]
    fn blank_paper_is_trimmed_but_a_detached_pencil_dot_is_kept() {
        let q = Quad([(0., 0.), (100., 0.), (100., 60.), (0., 60.)]);
        let photo = RgbImage::from_fn(100, 60, |x, y| {
            let level = if (24..40).contains(&y) && x % 10 < 6 {
                40
            } else if (30..33).contains(&x) && (11..13).contains(&y) {
                175
            } else {
                220
            };
            Rgb([level; 3])
        });
        let cut = trim(&photo, q);
        assert!(cut.0[0].1 > 0. && cut.0[0].1 < 11.);
        assert!(cut.0[2].1 >= 40. && cut.0[2].1 < 45.);
    }
}
