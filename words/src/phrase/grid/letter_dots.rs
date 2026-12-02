//! Look for a detached dot over a word by comparing it with dot-and-stem
//! pairs already enclosed elsewhere on the same photographed page.
use super::{Bounds, Quad, ink_width, paper_margin, stroke_box};
use image::RgbImage;
use imageproc::point::Point;

const COLUMNS: usize = 33;
const ROWS: usize = 31;

struct Mark {
    centre: Point<f32>,
    diameter: f32,
    stem: [u64; ROWS],
    enclosed: bool,
    beyond_word_end: bool,
    fit: Option<Quad>,
}

// The stem can lean past the word end even when the dot is placed upright.
// Align the lower third of the actual stems before comparing their shapes.
fn stem_centre(stem: &[u64; ROWS]) -> Option<i32> {
    let mut centres: Vec<_> = stem[2 * ROWS / 3..]
        .iter()
        .filter(|&&row| row != 0)
        .map(|row| ((row.trailing_zeros() + 63 - row.leading_zeros()) / 2) as i32)
        .collect();
    if centres.len() < 6 {
        return None;
    }
    let mid = centres.len() / 2;
    Some(*centres.select_nth_unstable(mid).1)
}

impl Mark {
    fn agrees_with(&self, other: &Self) -> bool {
        if !other.enclosed
            || !(0.65..1.55).contains(&(self.diameter / other.diameter))
            || (self.centre.x - other.centre.x).hypot(self.centre.y - other.centre.y)
                <= self.diameter
        {
            return false;
        }
        let mut common = 0;
        let mut total = 0;
        for (&a, &b) in self.stem.iter().zip(&other.stem) {
            common += (a & b).count_ones();
            total += a.count_ones() + b.count_ones();
        }
        if 4 * common > total {
            return true;
        }
        if !self.beyond_word_end {
            return false;
        }
        let (Some(ours), Some(theirs)) = (stem_centre(&self.stem), stem_centre(&other.stem)) else {
            return false;
        };
        let shift = theirs - ours;
        // The sampled grid uses eight columns per measured dot diameter.
        if shift.abs() > 12 {
            return false;
        }
        let aligned: u32 = self
            .stem
            .iter()
            .zip(other.stem)
            .map(|(&a, b)| {
                let shifted = if shift < 0 { a >> -shift } else { a << shift };
                (shifted & b).count_ones()
            })
            .sum();
        4 * aligned > total
    }
}

// A printed dot belongs to the line of like-sized components that repeats
// through it. Test both directions so a dot at the end of the line is covered.
fn repeated(id: usize, parts: &ink_width::Components, diameter: f32) -> bool {
    let [l, t, r, b] = parts.bounds[id];
    let (cx, cy) = ((l + r) as f32 / 2., (t + b) as f32 / 2.);
    let offsets: Vec<_> = parts
        .bounds
        .iter()
        .enumerate()
        .skip(1)
        .filter_map(|(k, &[l, t, r, b])| {
            let dx = (l + r) as f32 / 2. - cx;
            let dy = (t + b) as f32 / 2. - cy;
            let scale = ((r - l) * (b - t)) as f32;
            (k != id
                && dx.abs() >= diameter
                && dx.abs() < 16. * diameter
                && dy.abs() < diameter * 0.5 + 0.13 * dx.abs()
                && (0.4..2.4).contains(&(scale / diameter.powi(2))))
            .then_some((dx, dy))
        })
        .collect();
    offsets.iter().any(|&(x, y)| {
        [-1., 2.].into_iter().any(|multiple| {
            offsets.iter().any(|&(xx, yy)| {
                (xx - multiple * x).abs() < 0.50 * diameter
                    && (yy - multiple * y).abs() < 0.50 * diameter
            })
        })
    })
}

// Print density varies along a line. At a short break in the measured ruling
// mask, compare its cross section to independently identified print on both
// sides. A stem touching the line broadens the profile into the paper.
fn continuous_ruling(
    contrast: &[u8],
    printed: &[bool],
    width: usize,
    x: usize,
    y: usize,
    diameter: f32,
    pen: u8,
) -> bool {
    let height = contrast.len() / width;
    let reach = diameter.ceil() as usize + 1;
    let radius = (diameter * 0.5).ceil().max(2.) as usize;
    if y < radius + 1 || y + radius + 1 >= height {
        return false;
    }
    let profile = |col: usize| {
        let centre = (y - 1..=y + 1)
            .max_by_key(|&row| contrast[row * width + col])
            .unwrap();
        let peak = contrast[centre * width + col];
        let values = (centre - radius..=centre + radius).map(|row| contrast[row * width + col]);
        let first = contrast[(centre - radius) * width + col];
        let last = contrast[(centre + radius) * width + col];
        if peak == 0 || first.max(last) > peak / 3 {
            return None;
        }
        let breadth = values.map(f32::from).sum::<f32>() / f32::from(peak);
        Some((centre, peak, breadth))
    };
    let Some((centre, peak, breadth)) = profile(x) else {
        return false;
    };
    if u16::from(peak) * 5 >= u16::from(pen) * 3 {
        return false;
    }
    let agrees = |col: usize| {
        profile(col).is_some_and(|(row, reference, spread)| {
            printed[row * width + col]
                && centre.abs_diff(row) <= 1
                && u16::from(peak) * 2 <= u16::from(reference) * 3
                && (breadth - spread).abs() <= 0.75
        })
    };
    (x.saturating_sub(reach)..x).any(agrees) && (x + 1..(x + reach + 1).min(width)).any(agrees)
}

fn word_marks(photo: &RgbImage, q: Quad) -> Vec<Mark> {
    let [a, b, c, d] = q.0;
    let (dx, dy) = ((b.0 + c.0 - a.0 - d.0) * 0.5, (b.1 + c.1 - a.1 - d.1) * 0.5);
    let width = dx.hypot(dy);
    let height = ((c.0 - a.0) * (d.1 - b.1) - (c.1 - a.1) * (d.0 - b.0)).abs() / (2. * width);
    if !height.is_finite() || height < 16. || width < 1.5 * height {
        return vec![];
    }
    let (ux, uy) = (dx / width, dy / width);
    let project = |(x, y): (f32, f32)| (ux * x + uy * y, ux * y - uy * x);
    let local = Quad(q.0.map(project));
    let frame = Bounds::of(&local);
    // An initial or final i can lean past the end of the word body. Include
    // paper on the far side of its dot when measuring the whole component.
    let side_margin = (0.15 * height).ceil();
    let (x0, y0) = (
        frame.l - 0.15 * height - side_margin,
        frame.t - 1.05 * height,
    );
    let (w, h) = (
        (frame.w() + 0.3 * height + 2. * side_margin).ceil() as usize,
        (frame.h() + 1.35 * height).ceil() as usize,
    );
    if w.saturating_mul(h) > crate::read_budget::MAX_READ_PIXELS as usize {
        return vec![];
    }
    let original =
        |x: f32, y: f32| Point::new(ux * (x + x0) - uy * (y + y0), uy * (x + x0) + ux * (y + y0));
    let gray: Vec<_> = (0..w * h)
        .map(|i| {
            let p = original((i % w) as f32 + 0.5, (i / w) as f32 + 0.5);
            let [r, g, b] = photo
                .get_pixel(
                    (p.x as u32).min(photo.width() - 1),
                    (p.y as u32).min(photo.height() - 1),
                )
                .0
                .map(u32::from);
            ((299 * r + 587 * g + 114 * b + 500) / 1000) as u8
        })
        .collect();
    let paper = paper_margin::local_paper(&gray, w, h, (0.325 * height).round() as usize);
    let contrast: Vec<_> = paper
        .iter()
        .zip(gray.iter().copied())
        .map(|(bg, v)| bg.saturating_sub(v))
        .collect();
    let inside: Vec<_> = (0..w * h)
        .map(|i| {
            crate::split::inside(
                &local.0,
                x0 + (i % w) as f32 + 0.5,
                y0 + (i / w) as f32 + 0.5,
            )
        })
        .collect();
    let mut inner: Vec<_> = contrast
        .iter()
        .zip(&inside)
        .filter_map(|(&v, &yes)| yes.then_some(v))
        .collect();
    if inner.is_empty() {
        return vec![];
    }
    let rank = inner.len() * 96 / 100;
    let threshold = (0.40 * f32::from(*inner.select_nth_unstable(rank).1)).max(14.);
    let parts = ink_width::label_components(
        &contrast
            .chunks_exact(w)
            .map(|row| row.iter().map(|v| f32::from(*v) >= threshold).collect())
            .collect::<Vec<_>>(),
    );
    let mut enclosed = vec![0; parts.sizes.len()];
    for (&k, &yes) in parts.ids.iter().zip(&inside) {
        if yes {
            enclosed[k] += 1;
        }
    }
    let printed = std::cell::OnceCell::new();
    let mut marks = Vec::new();
    for (id, &[l, t, r, b]) in parts.bounds.iter().enumerate().skip(1) {
        let (ww, hh) = ((r - l) as f32, (b - t) as f32);
        let diameter = (ww * hh).sqrt();
        if diameter < 3.
            || diameter > 0.28 * height
            || !(0.4..=2.).contains(&(ww / hh))
            || (parts.sizes[id] as f32) < 0.40 * ww * hh
            || l == 0
            || t == 0
            || r == w
            || b == h
        {
            continue;
        }
        let pixels: Vec<_> = (t..b)
            .flat_map(|y| (l..r).map(move |x| y * w + x))
            .filter(|&i| parts.ids[i] == id)
            .collect();
        let cx = pixels.iter().map(|i| (i % w) as f32 + 0.5).sum::<f32>() / pixels.len() as f32;
        let cy = pixels.iter().map(|i| (i / w) as f32 + 0.5).sum::<f32>() / pixels.len() as f32;
        if cx + x0 < frame.l - 2. * diameter
            || cx + x0 > frame.r + 2. * diameter
            || cy + y0 < frame.t - 0.75 * height
            || cy + y0 > (frame.t + frame.b) * 0.5 + 0.1 * height
            || repeated(id, &parts, diameter)
        {
            continue;
        }
        let at = |x: usize, y: usize| {
            let col = (cx + (x as f32 - 16.) * diameter / 8.).floor() as isize;
            let row = (cy + (y as f32 + 10.) * diameter / 8.).floor() as isize;
            if col < 0 || row < 0 || col >= w as isize || row >= h as isize {
                return 0;
            }
            parts.ids[row as usize * w + col as usize]
        };
        let mut votes = std::collections::BTreeMap::new();
        let mut total = 0;
        for y in 0..ROWS {
            for x in 0..COLUMNS {
                let k = at(x, y);
                if k != 0
                    && k != id
                    && 2 * enclosed[k] > parts.sizes[k]
                    && parts.sizes[k] > 4 * parts.sizes[id]
                {
                    *votes.entry(k).or_insert(0usize) += 1;
                    total += 1;
                }
            }
        }
        let Some((root, count)) = votes.into_iter().max_by_key(|&(_, n)| n) else {
            continue;
        };
        if total < 22 || count * 4 < 3 * total {
            continue;
        }
        let stem: [u64; ROWS] = std::array::from_fn(|y| {
            (0..COLUMNS).fold(0, |row, x| row | (u64::from(at(x, y) == root) << x))
        });
        if stem.iter().filter(|&&row| row != 0).count() < 10 {
            continue;
        }
        // A mark outside the sheet can resemble a dot when a letter sits
        // near the page edge. Compare the surface beside the mark and stem.
        let surface = |depth: f32| {
            let mut samples = [-2., -1.5, -1., 1., 1.5, 2.].map(|across| {
                let x = ((cx + across * diameter) as usize).min(w - 1);
                let y = ((cy + depth * diameter) as usize).min(h - 1);
                gray[y * w + x]
            });
            *samples.select_nth_unstable(3).1
        };
        let beside_dot = surface(0.);
        let beside_stem = surface(3.);
        if beside_dot.abs_diff(beside_stem) as f32 > 0.22 * f32::from(beside_stem) {
            continue;
        }
        // A crossing of pale grid lines can have the same size and shape
        // as a handwritten dot. Compare its contrast to the actual stem.
        let mut dot_levels: Vec<_> = pixels.iter().map(|&i| contrast[i]).collect();
        let mut stem_levels = Vec::new();
        for y in 0..ROWS {
            for x in 0..COLUMNS {
                if stem[y] & (1 << x) != 0 {
                    let col = (cx + (x as f32 - 16.) * diameter / 8.).floor() as usize;
                    let row = (cy + (y as f32 + 10.) * diameter / 8.).floor() as usize;
                    stem_levels.push(contrast[row * w + col]);
                }
            }
        }
        let dot_rank = dot_levels.len() * 4 / 5;
        let stem_rank = stem_levels.len() * 4 / 5;
        let dot_contrast = *dot_levels.select_nth_unstable(dot_rank).1;
        let stem_contrast = *stem_levels.select_nth_unstable(stem_rank).1;
        if f32::from(dot_contrast) < 0.60 * f32::from(stem_contrast) {
            continue;
        }
        let contains = enclosed[id] == parts.sizes[id];
        let centre = original(cx, cy);
        let edge = if cx + x0 < frame.l {
            3
        } else if cx + x0 > frame.r {
            1
        } else {
            0
        };
        let fit = if contains {
            None
        } else {
            let mut points: Vec<_> = pixels
                .iter()
                .map(|i| original((i % w) as f32 + 0.5, (i / w) as f32 + 0.5))
                .collect();
            if edge != 0 {
                // The dark core identifies the dot. Include its photographed
                // fringe where the same stroke fades into the paper.
                for yy in t - 1..=b {
                    for xx in l - 1..=r {
                        let i = yy * w + xx;
                        if parts.ids[i] == 0
                            && f32::from(contrast[i]) > threshold * 0.2
                            && (yy.saturating_sub(1)..=(yy + 1).min(h - 1)).any(|y| {
                                (xx.saturating_sub(1)..=(xx + 1).min(w - 1))
                                    .any(|x| parts.ids[y * w + x] == id)
                            })
                        {
                            points.push(original(xx as f32 + 0.5, yy as f32 + 0.5));
                        }
                    }
                }
            }
            let foreign: Vec<_> = parts
                .ids
                .iter()
                .enumerate()
                .filter(|(i, k)| !inside[*i] && **k != 0 && **k != id)
                .map(|(i, _)| (i, original((i % w) as f32 + 0.5, (i / w) as f32 + 0.5)))
                .collect();
            let fit = |ruling: Option<&[bool]>| {
                let permitted = |fit: &Quad| {
                    fit.0.iter().all(|&(x, y)| {
                        x >= 0.
                            && x <= photo.width() as f32
                            && y >= 0.
                            && y <= photo.height() as f32
                    }) && foreign.iter().all(|&(i, p)| {
                        ruling.is_some_and(|bare| bare[i])
                            || !crate::split::inside(&fit.0, p.x, p.y)
                    })
                };
                stroke_box::extend_one_end(q, &points, edge, height * 0.75)
                    .filter(permitted)
                    .or_else(|| {
                        let mut keep = points.clone();
                        keep.extend(
                            contrast
                                .iter()
                                .enumerate()
                                .filter(|(i, v)| inside[*i] && f32::from(**v) >= 0.65 * threshold)
                                .map(|(i, _)| original((i % w) as f32 + 0.5, (i / w) as f32 + 0.5)),
                        );
                        stroke_box::fit_word_edge(q, edge, &keep, &points, height, None, permitted)
                    })
            };
            fit(None).or_else(|| {
                // A grid line can break up into many small islands at the ink
                // threshold. Locate parallel lines in the native contrast patch.
                let bare = printed.get_or_init(|| {
                    super::terminal_stroke_ruling::printed_pixels(
                        &contrast,
                        w,
                        (1., 0.),
                        threshold.round() as u8,
                        height,
                    )
                });
                let mut allowed = bare.clone();
                for (k, &size) in parts.sizes.iter().enumerate().skip(1) {
                    if size * 2 >= parts.sizes[id] || enclosed[k] == size {
                        continue;
                    }
                    let [l, t, r, b] = parts.bounds[k];
                    if (r - l).max(b - t) as f32 > diameter || b - t > r - l {
                        continue;
                    }
                    for y in t..b {
                        for x in l..r {
                            let i = y * w + x;
                            if parts.ids[i] == k && !bare[i] {
                                allowed[i] = continuous_ruling(
                                    &contrast,
                                    bare,
                                    w,
                                    x,
                                    y,
                                    diameter,
                                    dot_contrast.min(stem_contrast),
                                );
                            }
                        }
                    }
                }
                fit(Some(&allowed))
            })
        };
        if contains || fit.is_some() {
            marks.push(Mark {
                centre,
                diameter,
                stem,
                enclosed: contains,
                beyond_word_end: edge != 0,
                fit,
            });
        }
    }
    marks
}

pub(in crate::phrase) fn recover(photo: &RgbImage, boxes: &[Quad]) -> Vec<Quad> {
    let marks: Vec<_> = boxes.iter().map(|&q| word_marks(photo, q)).collect();
    boxes
        .iter()
        .enumerate()
        .map(|(i, &original)| {
            let mut fits = marks[i].iter().filter_map(|m| {
                m.fit.filter(|_| {
                    marks
                        .iter()
                        .enumerate()
                        .any(|(j, others)| j != i && others.iter().any(|r| m.agrees_with(r)))
                })
            });
            match (fits.next(), fits.next()) {
                (Some(fit), None) => fit,
                _ => original,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dot_beyond_the_word_end_can_match_a_displaced_stem_on_the_same_page() {
        let shape = |col: u32| {
            std::array::from_fn(|y| {
                if y < 7 {
                    0
                } else {
                    0b111 << (col + (y / 7) as u32)
                }
            })
        };
        let mut dot = Mark {
            centre: Point::new(14., 8.),
            diameter: 5.,
            stem: shape(17),
            enclosed: false,
            beyond_word_end: true,
            fit: None,
        };
        let mut reference = Mark {
            centre: Point::new(10., 78.),
            diameter: 5.,
            stem: shape(6),
            enclosed: true,
            beyond_word_end: false,
            fit: None,
        };
        assert!(dot.agrees_with(&reference));
        dot.beyond_word_end = false;
        assert!(!dot.agrees_with(&reference));
        dot.beyond_word_end = true;
        reference.stem = shape(3);
        assert!(!dot.agrees_with(&reference));
    }

    #[test]
    fn a_denser_piece_of_print_keeps_its_line_profile_but_a_stem_crosses_it() {
        let w = 41;
        let mut image = vec![0; w * 17];
        let mut mask = vec![false; image.len()];
        for x in 0..w {
            for (y, intensity) in [(7, 32), (8, 64), (9, 32)] {
                image[y * w + x] = if (19..=21).contains(&x) {
                    intensity + intensity / 4
                } else {
                    intensity
                };
                mask[y * w + x] = !(18..=22).contains(&x);
            }
        }
        assert!(continuous_ruling(&image, &mask, w, 20, 8, 5., 160));
        for y in 2..15 {
            image[y * w + 20] = 80;
        }
        assert!(!continuous_ruling(&image, &mask, w, 20, 8, 5., 160));
    }

    #[test]
    fn printed_dot_at_the_end_of_a_sloping_field_has_two_repeated_neighbors() {
        let mut mask = vec![vec![false; 65]; 40];
        for (x, y) in [(10, 10), (24, 11), (38, 12), (20, 30)] {
            for row in &mut mask[y..y + 4] {
                row[x..x + 4].fill(true);
            }
        }
        let parts = ink_width::label_components(&mask);
        for (x, y) in [(10, 10), (24, 11), (38, 12)] {
            assert!(repeated(parts.ids[y * 65 + x], &parts, 4.));
        }
        assert!(!repeated(parts.ids[30 * 65 + 20], &parts, 4.));
    }
}
