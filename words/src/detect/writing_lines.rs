//! A printed dotted baseline locates a writing field even if the detector
//! resolves only individual letters. Measure the ink independently of OCR.
use super::Quad;
use crate::layout::bounds;
use crate::page_frame::{Direction, PageAxis};
use image::{Luma, RgbImage, imageops};
use imageproc::{
    contrast::adaptive_threshold,
    region_labelling::{Connectivity, connected_components},
};
use std::collections::{HashMap, HashSet};

pub(super) type Rect = [f32; 4];
type Point = (f32, f32);

pub(super) fn quad([l, t, r, b]: Rect) -> Quad {
    Quad([(l, t), (r, t), (r, b), (l, b)])
}
pub(super) fn empty() -> Rect {
    [
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ]
}
pub(super) fn include(b: &mut Rect, p: Point) {
    b[0] = b[0].min(p.0);
    b[2] = b[2].max(p.0);
    b[1] = b[1].min(p.1);
    b[3] = b[3].max(p.1);
}
pub(super) fn center(b: Rect) -> Point {
    ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)
}
pub(super) fn median(mut xs: Vec<f32>) -> f32 {
    xs.sort_unstable_by(f32::total_cmp);
    xs[xs.len() / 2]
}

#[derive(Clone)]
struct Line {
    slope: f32,
    intercept: f32,
    left: f32,
    right: f32,
    dots: usize,
}
impl Line {
    fn y(&self, x: f32) -> f32 {
        self.slope * x + self.intercept
    }
}
fn fit(points: &[Point]) -> Line {
    let n = points.len() as f32;
    let mean = points
        .iter()
        .fold((0., 0.), |(x, y), p| (x + p.0 / n, y + p.1 / n));
    let slope = points
        .iter()
        .map(|p| (p.0 - mean.0) * (p.1 - mean.1))
        .sum::<f32>()
        / points
            .iter()
            .map(|p| (p.0 - mean.0).powi(2))
            .sum::<f32>()
            .max(1.);
    Line {
        slope,
        intercept: mean.1 - slope * mean.0,
        left: points.iter().map(|p| p.0).fold(f32::INFINITY, f32::min),
        right: points.iter().map(|p| p.0).fold(f32::NEG_INFINITY, f32::max),
        dots: points.len(),
    }
}

/// Printed periods recur in uninterrupted sequences on the unused end of a
/// field. Isolated pairs with similar separation also occur on textured desks.
fn regular_segments(points: &[Point], period: f32) -> Vec<Point> {
    let mut kept = Vec::new();
    let mut begin = 0;
    for end in 1..=points.len() {
        if end < points.len()
            && ((points[end].0 - points[end - 1].0) - period).abs() < 0.26 * period
        {
            continue;
        }
        if end - begin >= 5 {
            kept.extend_from_slice(&points[begin..end]);
        }
        begin = end;
    }
    kept
}

fn baselines(dots: &[Point], unit: f32, width: f32) -> Vec<Line> {
    let step = 23. * unit;
    let cell = |(x, y): Point| ((x / step).floor() as i32, (y / step).floor() as i32);
    let mut grid = HashMap::<_, Vec<usize>>::new();
    for (i, &p) in dots.iter().enumerate() {
        grid.entry(cell(p)).or_default().push(i);
    }
    let near = |p: Point| {
        let (x, y) = cell(p);
        (x - 1..=x + 1)
            .flat_map(move |i| (y - 1..=y + 1).map(move |j| (i, j)))
            .filter_map(|key| grid.get(&key))
            .flatten()
            .copied()
    };
    let mut used = vec![false; dots.len()];
    let mut lines = Vec::new();
    for (i, &p) in dots.iter().enumerate() {
        if used[i] {
            continue;
        }
        for j in near(p) {
            let (dx, dy) = (dots[j].0 - p.0, dots[j].1 - p.1);
            if !(3. * unit..step).contains(&dx) || dy.abs() > 0.25 * dx {
                continue;
            }
            let tolerance = (0.22 * dx).max(1.5 * unit);
            let hits = (2..=5)
                .filter(|&k| {
                    let q = (p.0 + k as f32 * dx, p.1 + k as f32 * dy);
                    near(q).any(|k| (dots[k].0 - q.0).hypot(dots[k].1 - q.1) < tolerance)
                })
                .count();
            if hits < 3 {
                continue;
            }
            let mut line = fit(&[p, dots[j]]);
            let mut members = vec![];
            for (reach, tol) in [(8. * dx, 2.), (25. * dx, 2.5), (width, 3.5)] {
                members = dots
                    .iter()
                    .enumerate()
                    .filter(|(_, q)| {
                        (q.0 - p.0).abs() <= reach && (q.1 - line.y(q.0)).abs() < tol * unit
                    })
                    .map(|(id, _)| id)
                    .collect();
                if members.len() < 4 {
                    break;
                }
                line = fit(&members.iter().map(|&id| dots[id]).collect::<Vec<_>>());
            }
            members.sort_unstable_by(|&a, &b| dots[a].0.total_cmp(&dots[b].0));
            let candidates: Vec<_> = members.iter().map(|&k| dots[k]).collect();
            let regular = regular_segments(&candidates, dx);
            if regular.len() < 12 {
                continue;
            }
            line = fit(&regular);
            if line.right - line.left < 0.20 * width {
                continue;
            }
            for k in members {
                if (dots[k].1 - line.y(dots[k].0)).abs() < 2. * unit {
                    used[k] = true;
                }
            }
            lines.push(line);
            break;
        }
    }
    lines
}

/// Handwriting can interrupt long dot runs. Between established rows, the
/// neighboring lines predict angle and spacing. Require periodic source
/// marks across the writing field to confirm each additional baseline.
fn intervening_lines(lines: &[Line], dots: &[Point], mid: f32, pitch: f32, unit: f32) -> Vec<Line> {
    let mut recovered = Vec::new();
    for pair in lines.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        let delta = b.y(mid) - a.y(mid);
        let count = (delta / pitch).round() as usize;
        if !(2..=6).contains(&count) || (delta / count as f32 - pitch).abs() > 0.23 * pitch {
            continue;
        }
        for k in 1..count {
            let f = k as f32 / count as f32;
            let y = a.y(mid) + f * delta;
            let slope = a.slope + f * (b.slope - a.slope);
            let expected = |x| y + slope * (x - mid);
            let mut band: Vec<_> = dots
                .iter()
                .copied()
                .filter(|p| {
                    p.0 > a.left.min(b.left) - pitch * 0.3
                        && p.0 < a.right.max(b.right) + pitch * 0.3
                        && (p.1 - expected(p.0)).abs() < 0.18 * pitch
                })
                .collect();
            if band.len() < 12 {
                continue;
            }
            // A mode in normal distance accommodates a nonuniform row gap.
            band.sort_by(|p, q| (p.1 - expected(p.0)).total_cmp(&(q.1 - expected(q.0))));
            let mut left = 0;
            let mut best = 0..0;
            for right in 0..band.len() {
                let (x, r) = band[right];
                while r - expected(x) - (band[left].1 - expected(band[left].0)) > 5. * unit {
                    left += 1;
                }
                if right + 1 - left > best.len() {
                    best = left..right + 1;
                }
            }
            let mut inliers = band[best].to_vec();
            if inliers.len() < 12 {
                continue;
            }
            inliers.sort_by(|p, q| p.0.total_cmp(&q.0));
            let gaps: Vec<_> = inliers
                .windows(2)
                .map(|p| p[1].0 - p[0].0)
                .filter(|d| (3. * unit..23. * unit).contains(d))
                .collect();
            if gaps.len() < 8 {
                continue;
            }
            let period = median(gaps.clone());
            let regular = regular_segments(&inliers, period);
            if regular.len() < 12 {
                continue;
            }
            let line = fit(&regular);
            if line.right - line.left > 0.25 * (a.right - a.left).min(b.right - b.left) {
                recovered.push(line);
            }
        }
    }
    recovered
}

/// At the start of a filled-in row only a few printed dots may remain visible.
/// Identify their spacing from the long exposed runs. Fit the left margin
/// through the short starts that agree across rows, allowing perspective.
fn writing_margin(
    lines: &[Line],
    dots: &[Point],
    components: &[(Rect, u32)],
    mid: f32,
    pitch: f32,
    unit: f32,
) -> Option<Line> {
    let mut starts = Vec::new();
    let mut periods = Vec::new();
    for line in lines {
        let mut xs: Vec<_> = dots
            .iter()
            .filter(|p| (p.1 - line.y(p.0)).abs() <= 2.5 * unit && p.0 <= line.right + unit)
            .map(|p| p.0)
            .collect();
        xs.sort_unstable_by(f32::total_cmp);
        let tail_gaps: Vec<_> = xs
            .windows(2)
            .filter(|pair| pair[0] >= line.left - unit)
            .map(|pair| pair[1] - pair[0])
            .filter(|dx| (3. * unit..23. * unit).contains(dx))
            .collect();
        if tail_gaps.len() < 8 {
            continue;
        }
        let period = median(tail_gaps);
        periods.push((line, period));
        if let Some(run) = xs.windows(3).find(|p| {
            p.windows(2)
                .all(|q| ((q[1] - q[0]) / period - 1.).abs() < 0.28)
        }) {
            starts.push((line.y(mid), run[0]));
        }
    }
    if let Some(margin) = fit_starts(&starts, pitch, 3.max(lines.len().div_ceil(4))) {
        return Some(margin);
    }
    // Writing may obscure the third printed dot. A pair at the observed
    // print pitch can still locate the start when a numeral sits across
    // the gutter. Require this alignment on most rows of the page.
    starts.clear();
    for (line, period) in periods {
        let mut row: Vec<_> = dots
            .iter()
            .copied()
            .filter(|&(x, y)| x < line.right && (y - line.y(x)).abs() < 0.08 * pitch)
            .collect();
        row.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let start = row.windows(2).find(|pair| {
            let (x, y) = pair[0];
            ((pair[1].0 - x) / period - 1.).abs() < 0.28
                && (pair[1].1 - y - line.slope * (pair[1].0 - x)).abs() < 2.5 * unit
                && components.iter().any(|&(b, _)| {
                    (0.12 * pitch..0.65 * pitch).contains(&(x - b[2]))
                        && (0.16 * pitch..0.60 * pitch).contains(&(b[3] - b[1]))
                        && b[2] - b[0] < 0.55 * pitch
                        && (b[3] - y).abs() < 0.12 * pitch
                })
        });
        if let Some(pair) = start {
            starts.push((line.y(mid), pair[0].0));
        }
    }
    fit_starts(&starts, pitch, 4.max((2 * lines.len()).div_ceil(3)))
}

fn fit_starts(starts: &[Point], pitch: f32, minimum: usize) -> Option<Line> {
    // The central part of the page must support the same physical margin;
    // a visible run at the end of a word alone cannot establish it.
    let mut best = None;
    for (i, &p) in starts.iter().enumerate() {
        for &q in &starts[i + 1..] {
            if (p.0 - q.0).abs() < 2. * pitch {
                continue;
            }
            let proposal = fit(&[p, q]);
            let inliers: Vec<_> = starts
                .iter()
                .copied()
                .filter(|(y, x)| (proposal.y(*y) - x).abs() < 0.11 * pitch)
                .collect();
            if inliers.len() < minimum {
                continue;
            }
            let margin = fit(&inliers);
            let early = starts
                .iter()
                .filter(|(y, x)| *x < margin.y(*y) - 0.15 * pitch)
                .count();
            if early > 1 {
                continue;
            }
            let score = inliers.len();
            if best.as_ref().is_none_or(|(n, _)| score > *n) {
                best = Some((score, margin));
            }
        }
    }
    best.map(|(_, margin)| margin)
}

pub(super) struct WritingField {
    pub(super) word: Quad,
    pub(super) start: f32,
    pub(super) end: f32,
    pub(super) label: Option<Rect>,
}

/// Follow ink from the body of each word when a connected cursive stroke
/// crosses a printed row. Measuring the height of the entire component
/// discards long descenders and two words whose strokes meet.
fn measure_dotted_rows(
    rows: &[(Line, f32, f32, Rect)],
    gray: &image::GrayImage,
    dir: Direction,
    shrink: f32,
    pitch: f32,
    unit: f32,
) -> Option<Vec<WritingField>> {
    use crate::ink_partition::partition_ink;
    let step = (1. / shrink).max(unit);
    let left = rows.iter().map(|r| r.1).fold(f32::INFINITY, f32::min);
    let right = rows.iter().map(|r| r.2).fold(f32::NEG_INFINITY, f32::max);
    let top = rows[0].0.y(left) - pitch;
    let bottom = rows.last()?.0.y(left) + pitch;
    let w = ((right - left) / step).ceil() as u32;
    let h = ((bottom - top) / step).ceil() as u32;
    if w == 0 || h == 0 || w.saturating_mul(h) > 2_000_000 {
        return None;
    }
    let mask = adaptive_threshold(gray, (20. * unit * shrink).round().max(1.) as u32, 25);
    // Straighten each band by its measured baseline slope when sampling.
    let mut bands = Vec::new();
    let mut outline = image::GrayImage::new(w, h);
    let mut slopes = Vec::new();
    for (iy, line) in outline.rows_mut().enumerate() {
        let y = top + iy as f32 * step;
        let row = rows.iter().min_by(|a, b| {
            (a.0.y(left) - 0.2 * pitch - y)
                .abs()
                .total_cmp(&(b.0.y(left) - 0.2 * pitch - y).abs())
        })?;
        let offset = y - row.0.y(left);
        bands.push(
            rows.iter()
                .position(|r| (-0.30 * pitch..=-0.06 * pitch).contains(&(y - r.0.y(left)))),
        );
        slopes.push(row.0.slope);
        for (ix, on) in line.enumerate() {
            let x = left + ix as f32 * step;
            if x < row.1 || x > row.2 || offset.abs() > pitch {
                continue;
            }
            let (px, py) = dir.to_photo((x, y + row.0.slope * (x - left)));
            let (px, py) = ((px * shrink).round() as i32, (py * shrink).round() as i32);
            if px >= 0
                && py >= 0
                && px < mask.width() as i32
                && py < mask.height() as i32
                && mask.get_pixel(px as u32, py as u32)[0] == 0
            {
                *on = Luma([1]);
            }
        }
    }
    let parts = partition_ink(&outline, &bands, true);
    let mut extents = vec![empty(); rows.len()];
    let mut points = vec![Vec::new(); rows.len()];
    let mut strokes = vec![empty(); parts.largest.len()];
    for (i, &id) in parts.labels.iter().enumerate().filter(|(_, id)| **id != 0) {
        include(
            &mut strokes[id as usize],
            (
                (i % w as usize) as f32 * step,
                (i / w as usize) as f32 * step,
            ),
        );
    }
    for (i, &owner) in parts.owner.iter().enumerate().filter(|(_, r)| **r > 0) {
        let stroke = strokes[parts.labels[i] as usize];
        if stroke[3] - stroke[1] < 0.11 * pitch && stroke[2] - stroke[0] < 0.16 * pitch {
            continue;
        }
        let iy = i / w as usize;
        let x = left + (i % w as usize) as f32 * step;
        let y = top + iy as f32 * step + slopes[iy] * (x - left);
        let row_index = usize::from(owner) - 1;
        points[row_index].push(imageproc::point::Point::new(x, y));
        let r = &mut extents[row_index];
        include(r, (x - step, y - step));
        include(r, (x + step, y + step));
    }
    // Detached i-dots may sit above the band used to seed a word. A small
    // island above a nearby owned stroke belongs with that stroke. The
    // measured baseline excludes the periodic dots printed on the paper.
    let mut accents = vec![None; strokes.len()];
    for (id, &[l, t, r, b]) in strokes.iter().enumerate().skip(1) {
        let (width, height) = (r - l, b - t);
        if !(2. * step..0.16 * pitch).contains(&width)
            || !(2. * step..0.11 * pitch).contains(&height)
            || width > 2. * height
            || height > 3. * width
        {
            continue;
        }
        let y = top + 0.5 * (t + b);
        let Some(k) = rows
            .iter()
            .position(|r| (-0.75 * pitch..-0.18 * pitch).contains(&(y - r.0.y(left))))
        else {
            continue;
        };
        let x = left + 0.5 * (l + r);
        if x < extents[k][0] || x > extents[k][2] {
            continue;
        }
        let y = y + rows[k].0.slope * (x - left);
        if points[k].iter().any(|p| {
            let dy = p.y - y;
            (height * 0.5..0.4 * pitch).contains(&dy) && (p.x - x).abs() < 0.15 * pitch
        }) {
            accents[id] = Some(k);
        }
    }
    for (i, &id) in parts.labels.iter().enumerate() {
        let Some(k) = accents[id as usize] else {
            continue;
        };
        let iy = i / w as usize;
        let x = left + (i % w as usize) as f32 * step;
        let y = top + iy as f32 * step + slopes[iy] * (x - left);
        include(&mut extents[k], (x - step, y - step));
        include(&mut extents[k], (x + step, y + step));
        points[k].push(imageproc::point::Point::new(x, y));
    }
    rows.iter()
        .zip(extents)
        .enumerate()
        .map(|(i, (row, b))| {
            (b[2] - b[0] >= 0.5 * pitch && b[3] - b[1] >= 0.16 * pitch).then(|| WritingField {
                word: {
                    let neighbours = points
                        .iter()
                        .enumerate()
                        .filter(|(j, _)| i.abs_diff(*j) == 1)
                        .flat_map(|(_, p)| p.iter().copied())
                        .collect::<Vec<_>>();
                    crate::phrase::separate_pen_outline(quad(b), &points[i], &neighbours, pitch)
                },
                start: row.1 - 0.12 * pitch,
                end: row.2 + 0.1 * pitch,
                label: Some(row.3),
            })
        })
        .collect()
}

fn fields(
    rects: &[(Rect, u32)],
    raw: &[Rect],
    photo: Rect,
    unit: f32,
    pixels: Option<(&image::GrayImage, Direction, f32)>,
) -> (Vec<WritingField>, bool) {
    let width = photo[2] - photo[0];
    let dots: Vec<_> = rects
        .iter()
        .filter(|(b, area)| {
            let (w, h) = (b[2] - b[0], b[3] - b[1]);
            w.max(h) <= 9. * unit
                && w < 2.7 * h
                && h < 2.7 * w
                && *area as f32 >= 2_f32.max(3. * unit * unit)
        })
        .map(|(b, _)| center(*b))
        .collect();
    if dots.len() < 48 || dots.len() > 12000 {
        return (vec![], false);
    }
    let mid = (photo[0] + photo[2]) / 2.;
    let mut lines = baselines(&dots, unit, width);
    lines.sort_by(|a, b| a.y(mid).total_cmp(&b.y(mid)).then(b.dots.cmp(&a.dots)));
    lines.dedup_by(|a, b| (a.y(mid) - b.y(mid)).abs() < 8. * unit);
    if lines.len() < 4 {
        return (vec![], false);
    }
    let pitch = median(
        lines
            .windows(2)
            .map(|p| p[1].y(mid) - p[0].y(mid))
            .collect(),
    );
    let left = median(lines.iter().map(|l| l.left).collect());
    let right = median(lines.iter().map(|l| l.right).collect());
    let inferred = intervening_lines(&lines, &dots, mid, pitch, unit);
    lines.extend(inferred);
    lines.sort_by(|a, b| a.y(mid).total_cmp(&b.y(mid)));
    let margin = writing_margin(&lines, &dots, rects, mid, pitch, unit);
    let mut recovered = vec![];
    let mut labeled = 0;
    let mut numbered_rows = Vec::new();
    for line in &lines {
        if line.right < left + pitch || line.left > right + pitch {
            continue;
        }
        // Detect ink starting at the writing line. An uninterrupted run of
        // dots at one end lets the word obscure the dots at the other.
        let start = margin.as_ref().map_or_else(
            || line.left.clamp(left - 0.28 * pitch, left + 0.15 * pitch),
            |edge| edge.y(line.y(mid)),
        );
        let end = line.right.clamp(right - 0.25 * pitch, right + 0.25 * pitch);
        let offset = |p: Point| p.1 - line.y(p.0);
        let owns = |b: Rect, limit: f32| {
            let p = center(b);
            p.0 >= start - 4. * unit
                && p.0 <= limit + 4. * unit
                && (-0.72 * pitch..0.23 * pitch).contains(&offset(p))
                && b[3] - b[1] < 1.15 * pitch
                && b[2] - b[0] < limit - start
        };
        let mut numeral = empty();
        for &(b, _) in rects {
            let p = center(b);
            if (start - 0.95 * pitch..start - 0.08 * pitch).contains(&p.0)
                && (-0.5 * pitch..0.04 * pitch).contains(&offset(p))
                && (0.13 * pitch..0.72 * pitch).contains(&(b[3] - b[1]))
                && b[2] - b[0] < 0.6 * pitch
            {
                include(&mut numeral, (b[0], b[1]));
                include(&mut numeral, (b[2], b[3]));
            }
        }
        let label = if numeral[0].is_finite() {
            labeled += 1;
            // Include a printed period beside the numeral if separated from
            // the first dots of the writing line.
            let digit_end = numeral[2];
            for &(b, _) in rects {
                if b[0] >= digit_end
                    && b[2] < start - 0.07 * pitch
                    && b[0] - digit_end < 0.18 * pitch
                    && (b[3] - numeral[3]).abs() < 0.1 * pitch
                    && b[3] - b[1] < 0.13 * pitch
                {
                    include(&mut numeral, (b[2], b[3]));
                }
            }
            Some(numeral)
        } else {
            None
        };
        if let Some(mark) = label {
            numbered_rows.push((line.clone(), start, end, mark));
        }
        let mut ink = empty();
        let add = |ink: &mut Rect, b: Rect| {
            for p in quad(b).0 {
                include(ink, (p.0, offset(p)));
            }
        };
        for &(b, area) in rects {
            if owns(b, end) && area as f32 > 5. * unit * unit && b[3] - b[1] > 0.115 * pitch {
                add(&mut ink, b);
            }
        }
        if ink[2] - ink[0] < 0.5 * pitch {
            continue;
        }
        // Writing can cover the printed dots all the way to the last
        // letter. A detector contour covering this word body can witness
        // handwriting beyond the visible ruling. Use it as a search limit;
        // only components with letter ink contribute to the returned box.
        let body = ink;
        let body_height = body[3] - body[1];
        let extended_end = raw
            .iter()
            .filter(|&&b| {
                let p = center(b);
                let overlap = b[2].min(body[2]) - b[0].max(body[0]);
                b[2] > body[2]
                    && b[0] <= body[0] + body_height
                    && overlap >= (body[2] - body[0]) * 0.6
                    && (body[1]..=body[3]).contains(&offset(p))
                    && b[3] - b[1] <= 1.2 * pitch
            })
            .map(|b| b[2])
            .fold(end, f32::max);
        // A periodic ruling may continue in a second printed column. A
        // numeral in that column is a real ink component, but the blank
        // interval before it does not belong to this word. Only count
        // letter-height components when measuring the interval.
        let mut letters: Vec<_> = rects
            .iter()
            .filter_map(|&(b, area)| {
                (owns(b, extended_end)
                    && area as f32 > 5. * unit * unit
                    && b[3] - b[1] > 0.115 * pitch)
                    .then_some(b)
            })
            .collect();
        letters.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let mut limit = extended_end;
        let mut last = None::<f32>;
        ink = empty();
        for b in letters {
            if let Some(right) = last {
                if b[0] - right > pitch && right - ink[0] >= 0.5 * pitch {
                    limit = (right + b[0]) * 0.5;
                    break;
                }
            }
            add(&mut ink, b);
            last = Some(last.map_or(b[2], |right| right.max(b[2])));
        }
        for &(b, area) in rects {
            let (x, y) = center(b);
            if x >= ink[0]
                && x <= ink[2]
                && owns(b, limit)
                && offset((x, y)) < -0.08 * pitch
                && area as f32 > 5. * unit * unit
            {
                for p in quad(b).0 {
                    include(&mut ink, (p.0, offset(p)));
                }
            }
        }
        let q = Quad(quad(ink).0.map(|(x, dy)| (x, line.y(x) + dy)));
        recovered.push(WritingField {
            word: q,
            start: start - pitch * 0.12,
            end: limit + pitch * 0.1,
            label,
        });
    }
    if matches!(numbered_rows.len(), 12 | 24)
        && numbered_rows.len() == lines.len()
        && recovered.len() < numbered_rows.len()
    {
        if let Some((gray, dir, shrink)) = pixels {
            if let Some(complete) =
                measure_dotted_rows(&numbered_rows, gray, dir, shrink, pitch, unit)
            {
                return (complete, true);
            }
        }
    }
    if labeled * 4 < lines.len() * 3 || recovered.len() < 4 {
        return (vec![], false);
    }
    (recovered, false)
}

/// A long straight ruling can acquire a letter-sized bounding-box height
/// under perspective. Measure its actual transverse spread in source pixels.
fn straight_rule(
    labels: &image::ImageBuffer<Luma<u32>, Vec<u32>>,
    id: u32,
    b: Rect,
    unit: f32,
) -> bool {
    let vertical = b[3] - b[1] > b[2] - b[0];
    let [l, t, r, bottom] = b.map(|x| x as u32);
    let (start, end, low, high) = if vertical {
        (t, bottom, l, r)
    } else {
        (l, r, t, bottom)
    };
    if (end - start) as f32 <= 45. * unit || (end - start) < 4 * (high - low) {
        return false;
    }
    let belongs = |u, v| {
        let (x, y) = if vertical { (v, u) } else { (u, v) };
        labels.get_pixel(x, y)[0] == id
    };
    let middle = |u| {
        let first = (low..high).find(|&v| belongs(u, v))?;
        let last = (first..high).rfind(|&v| belongs(u, v))?;
        Some((first + last) as f32 * 0.5)
    };
    let (Some(a), Some(b)) = (middle(start), middle(end - 1)) else {
        return false;
    };
    let slope = (b - a) / (end - start - 1) as f32;
    let tolerance = (2.5 * unit).max(1.);
    (start..end).all(|u| {
        let center = a + slope * (u - start) as f32;
        (low..high).all(|v| (v as f32 - center).abs() <= tolerance || !belongs(u, v))
    })
}

fn components(
    gray: &image::GrayImage,
    unit: f32,
    delta: i32,
    identify_rules: bool,
) -> (Vec<(Rect, u32)>, Vec<bool>) {
    let mask = adaptive_threshold(gray, (20. * unit).round().max(1.) as u32, delta);
    let labels = connected_components(&mask, Connectivity::Eight, Luma([255]));
    let mut stats = vec![(empty(), 0u32)];
    for (x, y, l) in labels.enumerate_pixels() {
        let id = l[0] as usize;
        if id == 0 {
            continue;
        }
        if stats.len() <= id {
            stats.resize(id + 1, (empty(), 0));
        }
        let (b, n) = &mut stats[id];
        include(b, (x as f32, y as f32));
        include(b, (x as f32 + 1., y as f32 + 1.));
        *n += 1;
    }
    let rules = if identify_rules {
        stats
            .iter()
            .enumerate()
            .map(|(id, &(b, n))| n > 1 && straight_rule(&labels, id as u32, b, unit))
            .collect()
    } else {
        Vec::new()
    };
    (stats, rules)
}

/// A contour fully inside a measured numeral is an observation of that
/// numeral. Keeping just its loop can turn an 8 into a free-standing X.
fn label_owns_contour(label: Rect, contour: Rect, tolerance: f32) -> bool {
    contour[0] >= label[0] - tolerance
        && contour[1] >= label[1] - tolerance
        && contour[2] <= label[2] + tolerance
        && contour[3] <= label[3] + tolerance
}

/// A detector and a printed field sometimes agree at the start but disagree
/// widely at the end. Trust the detector's end only if the remainder of
/// the field contains no ink as dark as the core strokes of the word.
/// Measure on the photograph so a grid crossing cannot connect the two.
fn observed_word_end(
    gray: &image::GrayImage,
    detector_end: f32,
    width: usize,
    height: usize,
    letter: f32,
    point: impl Fn(usize, usize) -> Point,
) -> Option<usize> {
    let end = detector_end.ceil() as usize;
    if end < letter as usize || width < end.saturating_mul(2) || end >= width {
        return None;
    }
    let mut body = [0usize; 256];
    let mut tail = [0usize; 256];
    let mut darkest = vec![255u8; width];
    for (x, minimum) in darkest.iter_mut().enumerate() {
        for y in 0..height {
            let (px, py) = point(x, y);
            if px < 0. || py < 0. {
                continue;
            }
            let Some(value) = gray.get_pixel_checked(px as u32, py as u32) else {
                continue;
            };
            let v = value[0];
            *minimum = (*minimum).min(v);
            if x < end {
                body[v as usize] += 1;
            } else if x as f32 > detector_end + letter {
                tail[v as usize] += 1;
            }
        }
    }
    let quantile = |hist: &[usize; 256], denominator: usize| {
        let count = hist.iter().sum::<usize>();
        let mut sum = 0;
        hist.iter().position(|&n| {
            sum += n;
            sum * denominator > count
        })
    };
    let pen = quantile(&body, 20)?;
    let paper = quantile(&tail, 250)?;
    if paper < pen + 24 {
        return None;
    }
    let cutoff = (pen + paper) / 2;
    let last = darkest.iter().rposition(|&v| (v as usize) < cutoff)?;
    // The pen must independently locate this endpoint to within a letter.
    ((last as f32 - detector_end).abs() <= letter).then_some((end.max(last + 1) + 2).min(width))
}

/// A form line can connect the word to an otherwise empty field or to the
/// numeral in the next column. Measure how much ink lies across the line
/// in each column. Only separate a trailing field when a sustained thin
/// trace follows a substantial body of writing.
fn separate_trailing_field(
    field: &mut WritingField,
    gray: &image::GrayImage,
    components: &image::ImageBuffer<Luma<u32>, Vec<u32>>,
    rail: &[Rect],
    raw: &[Rect],
    dir: Direction,
    scale: f32,
) {
    let Some(label) = field.label else { return };
    let numeral_height = (label[3] - label[1]) * scale;
    let [a, b, _, d] = field.word.0;
    let nx = ((b.0 - a.0) * scale).ceil() as usize;
    let ny = ((d.1 - a.1) * scale).ceil() as usize;
    if nx < ny.saturating_mul(2) || ny < 4 || nx.saturating_mul(ny) > components.len() {
        return;
    }
    let page_point = |i: usize, j: usize| {
        let u = (i as f32 + 0.5) / nx as f32;
        let v = (j as f32 + 0.5) / ny as f32;
        (
            a.0 + (b.0 - a.0) * u + (d.0 - a.0) * v,
            a.1 + (b.1 - a.1) * u + (d.1 - a.1) * v,
        )
    };
    // A detector can include the numeral in front of a word. Its right
    // edge still independently locates the end of the writing in this row.
    let (mx, my) = center(label);
    let slope = (b.1 - a.1) / (b.0 - a.0);
    let observed_ends: Vec<_> = raw
        .iter()
        .filter_map(|r| {
            let (x, y) = center(*r);
            let word_width = r[2] - r[0].max(label[2]);
            let letter_height = label[3] - label[1];
            (word_width > 1.5 * letter_height
                && r[0] < label[2] + 3.5 * letter_height
                && (y - my - slope * (x - mx)).abs() < letter_height
                && r[3] - r[1] < d.1 - a.1 + letter_height)
                .then_some((r[2] - a.0) * scale)
        })
        .collect();
    if let Some(&right) = observed_ends.iter().max_by(|a, b| a.total_cmp(b)) {
        if let Some(end) = observed_word_end(gray, right, nx, ny, numeral_height, |i, j| {
            let (x, y) = dir.to_photo(page_point(i, j));
            (x * scale, y * scale)
        }) {
            let t = end as f32 / nx as f32;
            let [tl, tr, br, bl] = field.word.0;
            let along = |p: Point, q: Point| (p.0 + t * (q.0 - p.0), p.1 + t * (q.1 - p.1));
            field.word = Quad([tl, along(tl, tr), along(bl, br), bl]);
            return;
        }
    }
    if nx < ny.saturating_mul(4) {
        return;
    }
    let component_at = |pt: Point| {
        let (x, y) = dir.to_photo(pt);
        let (x, y) = ((x * scale).floor() as i32, (y * scale).floor() as i32);
        if x < 0 || y < 0 {
            return 0;
        }
        components
            .get_pixel_checked(x as u32, y as u32)
            .map_or(0, |v| v[0])
    };
    let dark = |i, j| component_at(page_point(i, j)) != 0;
    let mut first = None;
    let mut last = 0;
    let mut columns = 0;
    let mut checked_gap = false;
    let thin = (0.12 * numeral_height).ceil().max(2.) as usize;
    for i in 0..nx {
        if (0..ny).filter(|&j| dark(i, j)).take(thin + 1).count() > thin {
            first.get_or_insert(i);
            last = i;
            checked_gap = false;
            columns += 1;
            continue;
        }
        let Some(left) = first else { continue };
        let gap = i - last;
        let agrees_with_detector = observed_ends
            .iter()
            .any(|right| (*right - last as f32).abs() <= numeral_height);
        if checked_gap
            || gap < (2. * numeral_height) as usize
            || (!agrees_with_detector && gap < last - left)
        {
            continue;
        }
        // Isolated specks and vertical grid rules do not establish a word.
        if columns < numeral_height as usize || last - left < numeral_height as usize {
            first = None;
            columns = 0;
            continue;
        }
        // Measure the ruling in the quiet part of the gap. A long, thin
        // exit stroke can have the same thickness but a different path.
        // Preserve those pixels, including detached dots, on both ends.
        checked_gap = true;
        let quiet_start = last + gap / 2;
        let trace: Vec<_> = (quiet_start..=i)
            .flat_map(|x| (0..ny).filter_map(move |y| dark(x, y).then_some((x as f32, y as f32))))
            .collect();
        let line = if trace.is_empty() {
            None
        } else {
            let line = fit(&trace);
            if line.right - line.left < (i - quiet_start) as f32 * 0.7
                || trace
                    .iter()
                    .any(|&(x, y)| (y - line.y(x)).abs() > thin as f32)
            {
                continue;
            }
            Some(line)
        };
        let mut l = left;
        let mut r = last;
        for x in 0..quiet_start {
            if (0..ny).any(|y| {
                dark(x, y)
                    && line
                        .as_ref()
                        .is_none_or(|line| (line.y(x as f32) - y as f32).abs() > thin as f32)
            }) {
                l = l.min(x);
                r = r.max(x);
            }
        }
        let l = l.saturating_sub(1);
        let r = (r + 2).min(nx);
        // A tip in the bottom of this field can be the ascender of the
        // next word. Its connected ink reaches that word's central band.
        // Never give away a component that also reaches this word's body.
        let central_ink = |row: Rect| {
            let (mx, my) = center(row);
            let radius = (row[3] - row[1]) * 0.5;
            let samples = (radius * 2. * scale).ceil() as usize;
            let mut ids = HashSet::new();
            for x in l..r {
                let px = page_point(x, 0).0;
                let y0 = my + slope * (px - mx) - radius;
                for j in 0..samples {
                    let id = component_at((px, y0 + j as f32 / scale));
                    if id != 0 {
                        ids.insert(id);
                    }
                }
            }
            ids
        };
        let own = central_ink(label);
        let mut adjacent = HashSet::new();
        for &row in rail {
            let dy = (center(row).1 - center(label).1).abs();
            if dy > 0. && dy <= 2. * (d.1 - a.1) {
                adjacent.extend(central_ink(row));
            }
        }
        let mut top = ny;
        let mut bottom = 0;
        for x in l..r {
            for y in 0..ny {
                let id = component_at(page_point(x, y));
                if id != 0 && (own.contains(&id) || !adjacent.contains(&id)) {
                    top = top.min(y);
                    bottom = bottom.max(y);
                }
            }
        }
        if top > bottom {
            return;
        }
        let top = top.saturating_sub(1);
        let bottom = (bottom + 1).min(ny - 1);
        field.word = Quad([
            page_point(l, top),
            page_point(r - 1, top),
            page_point(r - 1, bottom),
            page_point(l, bottom),
        ]);
        return;
    }
}

pub(super) fn recover(photo: &RgbImage, primary: &mut Vec<Quad>) -> Vec<Quad> {
    let mut measured = Vec::new();
    let shrink = (1536. / photo.width().max(photo.height()) as f32).min(1.);
    let small = if shrink < 1. {
        imageops::resize(
            photo,
            (photo.width() as f32 * shrink).round().max(1.) as u32,
            (photo.height() as f32 * shrink).round().max(1.) as u32,
            imageops::FilterType::Triangle,
        )
    } else {
        photo.clone()
    };
    let unit = small.width().min(small.height()) as f32 / 1024.;
    let gray = imageops::grayscale(&small);
    let (stats, _) = components(&gray, unit, 17, false);
    let mut dark = None;
    let axis = PageAxis::from_detections(primary);
    let mut leading = Vec::new();
    for flip in [false, true] {
        let dir: Direction = axis.direction(flip);
        let project = |b: Rect| {
            bounds(&dir.quad_to_page(&Quad(quad(b).0.map(|(x, y)| (x / shrink, y / shrink)))))
        };
        let rects: Vec<_> = stats
            .iter()
            .filter(|(_, n)| *n > 1)
            .map(|&(b, n)| (project(b), (n as f32 / (shrink * shrink)).round() as u32))
            .collect();
        let sheet = project([0., 0., small.width() as f32, small.height() as f32]);
        let raw: Vec<_> = primary
            .iter()
            .map(|q| bounds(&dir.quad_to_page(q)))
            .collect();
        let (mut regions, mut pen_fields) = fields(
            &rects,
            &raw,
            sheet,
            unit / shrink,
            Some((&gray, dir, shrink)),
        );
        let mut empty_fields = Vec::new();
        if regions.is_empty() {
            let fragmented = super::dotted_numbers::fragmented(&raw);
            let sparse = raw
                .iter()
                .filter(|b| b[2] - b[0] > 1.8 * (b[3] - b[1]))
                .count()
                < 12;
            if fragmented || sparse {
                let (all, rule_flags) =
                    dark.get_or_insert_with(|| components(&gray, unit, 45, true));
                let rules: Vec<_> = all
                    .iter()
                    .zip(rule_flags.iter())
                    .filter(|(_, is_rule)| **is_rule)
                    .map(|(&(b, _), _)| project(b))
                    .collect();
                let strong = all;
                let strong: Vec<_> = strong
                    .iter()
                    .filter(|(_, n)| *n > 1)
                    .map(|&(b, n)| (project(b), (n as f32 / (shrink * shrink)).round() as u32))
                    .collect();
                if fragmented {
                    regions = super::dotted_numbers::fields(&strong, &raw, unit / shrink);
                }
                if regions.is_empty() && sparse {
                    regions =
                        super::dotted_numbers::connected(&strong, &raw, unit / shrink, || {
                            components(&gray, unit, 65, false)
                                .0
                                .into_iter()
                                .filter(|(_, n)| *n > 1)
                                .map(|(b, n)| {
                                    (project(b), (n as f32 / (shrink * shrink)).round() as u32)
                                })
                                .collect()
                        });
                }
                // The printed marks and lines locate even an empty field.
                // Preserve its numeral for grid fitting. Only emit a word
                // if the field contains strokes beyond the ruling itself.
                for field in &regions {
                    let body = bounds(&field.word);
                    let inside = |b: Rect| {
                        let (x, y) = center(b);
                        x >= body[0] && x <= body[2] && y >= body[1] && y <= body[3]
                    };
                    let long_rule = rules
                        .iter()
                        .any(|&r| inside(r) && r[2] - r[0] >= 0.5 * (body[2] - body[0]));
                    let numeral_height = field.label.map_or(body[3] - body[1], |r| r[3] - r[1]);
                    let has_letter = long_rule
                        && strong.iter().any(|&(b, _)| {
                            inside(b) && b[3] - b[1] > 0.22 * numeral_height && !rules.contains(&b)
                        });
                    if long_rule && !has_letter {
                        empty_fields.push(field.word);
                    }
                }
                pen_fields = super::coloured_fields::remove_ruled_extensions(
                    photo,
                    dir,
                    &mut regions,
                    &raw,
                    unit / shrink,
                );
                if !pen_fields
                    && regions.iter().any(|r| {
                        let b = bounds(&r.word);
                        b[2] - b[0] >= 3. * (b[3] - b[1])
                    })
                {
                    let mask = adaptive_threshold(&gray, (20. * unit).round().max(1.) as u32, 32);
                    let labels = connected_components(&mask, Connectivity::Eight, Luma([255]));
                    let rail: Vec<_> = regions.iter().filter_map(|f| f.label).collect();
                    for field in regions
                        .iter_mut()
                        .filter(|f| !empty_fields.contains(&f.word))
                    {
                        separate_trailing_field(field, &gray, &labels, &rail, &raw, dir, shrink);
                    }
                }
            }
        }
        if regions.is_empty() {
            // A period can be much fainter than the body of a letter.
            // Locate the dot track in the sensitive mask, then measure the
            // word in stronger ink so the ruling cannot join its letters.
            let word_ink = || {
                let (parts, rules) = dark.get_or_insert_with(|| components(&gray, unit, 45, true));
                parts
                    .iter()
                    .zip(rules.iter())
                    .filter(|((_, n), ruled)| *n > 1 && !**ruled)
                    .map(|(&(b, n), _)| (project(b), (n as f32 / (shrink * shrink)).round() as u32))
                    .collect()
            };
            if let Some(field) =
                super::dotted_numbers::leading_word(&rects, word_ink, &raw, unit / shrink)
            {
                leading.push(dir.quad_to_photo(&field.word));
            }
            continue;
        }
        // Compare all fields with the original observations before appending
        // measured words: touching ascenders and descenders can overlap.
        primary.retain(|old| {
            let b = bounds(&dir.quad_to_page(old));
            let p = center(b);
            !regions.iter().any(|f| {
                let body = bounds(&f.word);
                if f.label
                    .is_some_and(|label| label_owns_contour(label, b, unit / shrink))
                {
                    return true;
                }
                p.0 > f.start
                    && p.0 < f.end
                    && p.1 >= body[1]
                    && p.1 <= body[3]
                    && b[0] < body[2]
                    // Once the pen components establish a whole word, the
                    // space between its numeral and its first stroke belongs
                    // to the same row. A raw contour centered in that gap
                    // can otherwise become a second word from the ruling.
                    && (b[2] > body[0] || pen_fields && f.label.is_some_and(|label| {
                        p.1 >= label[1] && p.1 <= label[3]
                    }))
            })
        });
        for field in regions {
            if let Some(label) = field.label {
                let observed = primary.iter().any(|q| {
                    let p = center(bounds(&dir.quad_to_page(q)));
                    p.0 >= label[0] && p.0 <= label[2] && p.1 >= label[1] && p.1 <= label[3]
                });
                if !observed {
                    primary.push(dir.quad_to_photo(&quad(label)));
                }
            }
            if !empty_fields.contains(&field.word) {
                let q = dir.quad_to_photo(&field.word);
                primary.push(q);
                if pen_fields {
                    measured.push(q);
                }
            }
        }
        return measured;
    }
    if let [word] = leading.as_slice() {
        primary.push(*word);
        measured.push(*word);
    }
    measured
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thin_form_line_does_not_join_a_word_to_the_next_label() {
        let mut mask = image::GrayImage::from_pixel(320, 90, Luma([255]));
        for x in 0..300 {
            mask.put_pixel(x, 50, Luma([0]));
        }
        for x in [26, 36, 46, 56, 66, 245] {
            for dx in 0..5 {
                for y in 33..56 {
                    mask.put_pixel(x + dx, y, Luma([0]));
                }
            }
        }
        // Long, thin letter stroke and a detached dot within the word.
        for x in 67..91 {
            mask.put_pixel(x, 34, Luma([0]));
        }
        mask.put_pixel(28, 24, Luma([0]));
        // The next row has an ascender extending into the current field.
        for y in 57..84 {
            mask.put_pixel(53, y, Luma([0]));
        }
        let src = quad([12., 18., 268., 64.]);
        let dir = PageAxis::from_detections(&[src]).direction(false);
        let mut field = WritingField {
            word: dir.quad_to_page(&src),
            label: Some(bounds(&dir.quad_to_page(&quad([0., 32., 10., 49.])))),
            start: 12.,
            end: 268.,
        };
        let components = connected_components(&mask, Connectivity::Eight, Luma([255]));
        let adjacent = bounds(&dir.quad_to_page(&quad([0., 70., 10., 87.])));
        separate_trailing_field(&mut field, &mask, &components, &[adjacent], &[], dir, 1.);
        let [l, t, r, b] = bounds(&dir.quad_to_photo(&field.word));
        assert!(l <= 26. && t <= 24. && r > 90. && b > 55.);
        assert!(l > 20. && r < 98. && t > 18. && b < 60.);
    }

    #[test]
    fn slanted_empty_rule_and_connected_handwriting_have_different_ink() {
        let mut labels = image::ImageBuffer::from_pixel(180, 60, Luma([0u32]));
        for x in 10..170 {
            let y = 20 + (x - 10) / 10;
            labels.put_pixel(x, y, Luma([1]));
            labels.put_pixel(x, y + 1, Luma([1]));
        }
        let b = [10., 20., 170., 37.];
        assert!(straight_rule(&labels, 1, b, 1.));
        for y in 20..=28 {
            labels.put_pixel(90, y, Luma([1]));
        }
        assert!(!straight_rule(&labels, 1, b, 1.));
    }

    #[test]
    fn a_label_owns_its_inner_loop_and_leaves_neighboring_word_ink_alone() {
        let eight = [18., 101., 48., 138.];
        assert!(label_owns_contour(eight, [21., 105., 32., 121.], 1.));
        assert!(!label_owns_contour(eight, [24., 104., 84., 121.], 1.));
    }

    #[test]
    fn scattered_pairs_do_not_make_a_printed_line() {
        let dots: Vec<_> = (0..18)
            .flat_map(|k| [(k as f32 * 38., 0.), (k as f32 * 38. + 8., 0.)])
            .collect();
        assert!(regular_segments(&dots, 8.).is_empty());
    }

    #[test]
    fn a_gap_in_regular_ruling_requires_actual_marks_before_it_becomes_a_row() {
        let lines = [100., 400.].map(|y| fit(&[(140., y), (612., y + 14.)]));
        let dots: Vec<_> = (0..22)
            .map(|i| {
                let x = 184. + 8. * i as f32;
                (x, 206. + (x - 140.) * 14. / 472.)
            })
            .collect();
        let found = intervening_lines(&lines, &dots, 376., 100., 1.);
        assert_eq!(found.len(), 1);
        assert!((found[0].y(184.) - dots[0].1).abs() < 0.01);
    }

    #[test]
    fn handwriting_hiding_the_middle_of_the_ruling_does_not_move_the_margin() {
        let mut lines = Vec::new();
        let mut dots = Vec::new();
        for i in 0..8 {
            let y = 100. + 75. * i as f32;
            let left = 220. - 4. * i as f32;
            let tail = 15 + (i * 3) % 11;
            for j in 0..65 {
                if j < 3 && i % 3 != 0 || j >= tail {
                    dots.push((left + 8. * j as f32, y));
                }
            }
            lines.push(fit(&[(left + 8. * tail as f32, y), (left + 512., y)]));
        }
        let margin = writing_margin(&lines, &dots, &[], 512., 75., 1.).unwrap();
        assert!((margin.y(100.) - 220.).abs() < 1.);
        assert!((margin.y(625.) - 192.).abs() < 1.);
    }

    #[test]
    fn source_contour_confirms_letters_beyond_the_last_visible_dots() {
        let mut components = Vec::new();
        let mut raw = Vec::new();
        for row in 0..6 {
            let y = 100. + row as f32 * 90.;
            for k in 0..40 {
                let x = 140. + k as f32 * 8.;
                components.push(([x, y, x + 3., y + 3.], 9));
            }
            components.push(([90., y - 32., 110., y - 2.], 140));
            for x in [168., 205., 242., 279., 316., 353., 390., 427.] {
                components.push(([x, y - 26., x + 20., y - 1.], 200));
            }
            if row == 3 {
                components.push(([470., y - 24., 494., y - 1.], 180));
                components.push(([511., y - 26., 532., y - 2.], 180));
                raw.push([166., y - 29., 560., y + 1.]);
            }
        }
        // Another field has a numeral beyond a full row-pitch of white
        // space. A wide raw contour reaches it but cannot assign its ink.
        components.push(([656., 342., 680., 365.], 200));
        raw.push([166., 341., 685., 373.]);
        let (measured, _) = fields(&components, &raw, [0., 0., 1024., 1024.], 1., None);
        assert_eq!(measured.len(), 6);
        assert_eq!(bounds(&measured[3].word)[2], 532.);
        assert_eq!(bounds(&measured[4].word)[2], 447.);
    }

    #[test]
    fn printed_fields_measure_separated_letters_and_leave_empty_rows_empty() {
        let mut components = Vec::new();
        for row in 0..6 {
            let base = 100. + row as f32 * 100.;
            for dot in 0..60 {
                let x = 140. + 8. * dot as f32;
                components.push(([x, base, x + 3., base + 3.], 9));
            }
            components.push(([92., base - 34., 108., base - 4.], 180));
            if row == 3 {
                continue;
            }
            for col in 0..5 {
                let x = 168. + col as f32 * 29.;
                components.push(([x, base - 23., x + 15., base - 1.], 140));
            }
            components.push(([203., base - 35., 208., base - 30.], 20));
        }
        let page = [0., 0., 1024., 1024.];
        let (result, _) = fields(&components, &[], page, 1., None);
        assert_eq!(result.len(), 5);
        let first = bounds(&result[0].word);
        assert!((first[0] - 168.).abs() < 0.01);
        assert!((first[1] - 65.).abs() < 0.01);
        assert!((first[2] - 299.).abs() < 0.01);
        components.retain(|(b, _)| b[0] > 110.);
        assert!(fields(&components, &[], page, 1., None).0.is_empty());
    }
}
