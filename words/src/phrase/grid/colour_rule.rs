//! A letter can cross a printed line at one end of a word while the line
//! is exposed at the other end. Measure the two inks on the photograph and
//! let the crossing constrain the part of the box that contains the letter.
use super::super::paper_margin::twice_area;
use super::{Bounds, Colour, Patch, Quad, Rule, dot, quantile, residual, unit};

#[derive(Clone, Copy)]
struct Ink {
    density: f32,
    colour_distance: f32,
}

impl Ink {
    fn measure(pixel: Colour, pigment: Colour) -> Self {
        let density = dot(pixel, pigment);
        Self {
            density,
            colour_distance: residual(pixel, pigment, density),
        }
    }

    fn envelope(samples: &[Self]) -> Self {
        let upper = |values: Vec<f32>| {
            let shoulder = quantile(values.clone(), 75);
            let high = quantile(values, 98);
            high + (high - shoulder) + 2.
        };
        Self {
            density: upper(samples.iter().map(|v| v.density).collect()),
            colour_distance: upper(samples.iter().map(|v| v.colour_distance).collect()),
        }
    }

    fn contains(self, sample: Self) -> bool {
        sample.density <= self.density && sample.colour_distance <= self.colour_distance
    }
}

struct Stripe {
    slope: f32,
    intercept: f32,
    half_width: f32,
    paper: Ink,
    profile: Vec<Ink>,
    print_level: f32,
}

impl Stripe {
    fn measure(p: &Patch, rule: &Rule, bare: &[bool]) -> Option<Self> {
        if rule.profile_only || dot(p.pen, rule.colour) > 0.9798 {
            return None;
        }
        let bounds = Bounds::of(&p.q);
        let radius = (0.14 * p.height).round().clamp(5., 16.) as usize;
        let (slope, intercept) = p.field_axis(rule, radius, (2. * rule.noise).max(16.))?;
        let mut sides = [0, 0];
        let mut paper_samples = Vec::new();
        let mut sections = vec![Vec::new(); 2 * radius + 1];
        // A finite field can start beneath the first letter. Its exposed
        // portions can lie between letters or beyond the ends of the word.
        // Keep the two reference regions at least half a word apart.
        let middle = bounds.l + 0.5 * bounds.w();
        let quarter = 0.25 * bounds.w();
        for x in 0..p.w {
            let column = x as f32 + 0.5;
            if (column - middle).abs() < quarter {
                continue;
            }
            let axis = slope * x as f32 + intercept;
            let row = axis.round() as isize;
            if row < radius as isize || row + radius as isize >= p.h as isize {
                continue;
            }
            let at = |dy: isize| (row + dy) as usize * p.w + x;
            let crest = (-1..=1)
                .map(at)
                .max_by(|&a, &b| p.strength[a].total_cmp(&p.strength[b]))?;
            if !bare[crest]
                || p.strength[crest] < 27.
                || dot(unit(p.ink[crest]), rule.colour) < 0.985
            {
                continue;
            }
            let flank = radius as isize;
            let grain = [-flank, -flank + 1, flank - 1, flank].map(|dy| p.strength[at(dy)]);
            if grain.iter().any(|&v| v > (2. * rule.noise).max(18.)) {
                continue;
            }
            sides[usize::from(column > middle)] += 1;
            for (k, section) in sections.iter_mut().enumerate() {
                let dy = k as isize - flank;
                let ink = Ink::measure(p.ink[at(dy)], rule.colour);
                section.push(ink);
                if dy.abs() >= flank - 1 {
                    paper_samples.push(ink);
                }
            }
        }
        if sides.into_iter().min()? < 8 {
            return None;
        }
        let paper = Ink::envelope(&paper_samples);
        let peak = quantile(sections[radius].iter().map(|v| v.density).collect(), 50);
        let colour_error = quantile(
            sections
                .iter()
                .flatten()
                .map(|s| s.colour_distance)
                .collect(),
            98,
        );
        if peak <= 1.6 * paper.density
            || rule.separation < 3. * colour_error.max(paper.colour_distance)
        {
            return None;
        }
        let half_width = sections
            .iter()
            .enumerate()
            .filter(|(_, section)| {
                quantile(section.iter().map(|s| s.density).collect(), 75)
                    > paper.density.max(0.16 * peak)
            })
            .map(|(k, _)| k.abs_diff(radius))
            .max()? as f32
            + 1.5;
        if half_width > radius as f32 {
            return None;
        }
        Some(Self {
            slope,
            intercept,
            half_width,
            paper,
            profile: sections.iter().map(|s| Ink::envelope(s)).collect(),
            print_level: paper.density + 0.25 * (peak - paper.density),
        })
    }

    fn offset(&self, x: f32, y: f32) -> f32 {
        y - 0.5 - self.slope * (x - 0.5) - self.intercept
    }

    fn explains(&self, sample: Ink, column: usize, row: usize) -> bool {
        if self.paper.contains(sample) {
            return true;
        }
        let radius = (self.profile.len() / 2) as isize;
        let centre = (self.slope * column as f32 + self.intercept).round() as isize;
        let offset = row as isize - centre;
        if offset.abs() >= radius {
            return false;
        }
        // The sampled centre can fall on either side of a photo pixel.
        // Compare the neighbouring observed sections at this offset.
        let k = (offset + radius) as usize;
        self.profile[k - 1..=k + 1].iter().any(|v| {
            sample.density <= v.density
                && sample.colour_distance <= v.colour_distance.max(self.paper.colour_distance)
        })
    }
}

pub(super) fn trim(p: &Patch, rule: &Rule, bare: &[bool]) -> Option<Quad> {
    let stripe = Stripe::measure(p, rule, bare)?;
    let bounds = Bounds::of(&p.q);
    let below = stripe.offset(p.w as f32 * 0.5, (bounds.t + bounds.b) * 0.5) < 0.;
    let side = if below { 1. } else { -1. };
    let [left, right] = if below { [3, 2] } else { [0, 1] };
    let [(lx, ly), (rx, ry)] = [p.q.0[left], p.q.0[right]];
    let width = rx - lx;
    if width < 0.9 * p.height {
        return None;
    }
    let along = |x| (x - lx) / width;
    let inward = |x: f32, y: f32| side * (ly + (ry - ly) * along(x) - y);
    // An inward cut stops at the near edge of the measured print.
    let max_shift = |x, y| (side * stripe.offset(x, y) + stripe.half_width + 0.5).max(0.);
    let limits = [max_shift(lx, ly), max_shift(rx, ry)];
    if limits[0].max(limits[1]) < 1. {
        return None;
    }
    // A descender can sit on the old edge a short distance from its corner.
    // Pivoting there moves one corner into paper while the far corner cuts
    // the exposed line. Save any non-paper pixel the pivot could pick up.
    let outward = (0.2 * p.height).min(limits[0].max(limits[1]));
    let mut outside_ink = Vec::new();
    let mut clearance = vec![f32::INFINITY; p.w];
    let mut pen_rows = vec![None; p.w];
    let mut printed = Vec::new();
    let mut pen_extent = f32::NEG_INFINITY;
    for (i, &inside) in p.inside.iter().enumerate() {
        let col = i % p.w;
        let row = i / p.w;
        let x = col as f32 + 0.5;
        let y = row as f32 + 0.5;
        let depth = inward(x, y);
        let sample = Ink::measure(p.ink[i], rule.colour);
        if !inside && depth <= 0. && !stripe.paper.contains(sample) {
            outside_ink.push((x, y));
        }
        // A photographed tip can sit just outside an already clipped side.
        // Moving that side farther into the word would compound the loss.
        if !inside && !((0. ..=1.).contains(&along(x)) && (-2. ..=0.).contains(&depth)) {
            continue;
        }
        if stripe.explains(sample, col, row) {
            if inside
                && bare[i]
                && p.strength[i] > stripe.print_level
                && stripe.offset(x, y).abs() <= stripe.half_width
            {
                printed.push((x, y));
            }
        } else {
            // Keep the full pixel, with clearance for the sampling of an
            // oblique edge. In particular, retain pen below the printed stripe.
            clearance[col] = clearance[col].min((depth - 1.5).max(0.));
            pen_extent = pen_extent.max(side * stripe.offset(x, y));
            if inside {
                let (first, last) = pen_rows[col].get_or_insert((y, y));
                *first = first.min(y);
                *last = last.max(y);
            }
        }
    }
    let min_print = (0.10 * width).max(6.) as usize;
    if printed.len() < min_print {
        return None;
    }
    let supports: Vec<_> = clearance
        .into_iter()
        .enumerate()
        .filter(|(_, d)| d.is_finite())
        .map(|(x, d)| (along(x as f32 + 0.5), d))
        .collect();
    if supports.len() < 10 {
        return None;
    }
    // For a fixed left inset every pen column bounds the right inset of a
    // straight edge. Include both limits even for a subpixel inset.
    let mut best = None;
    let mut gain = 1.;
    // The far end of a tilted side can overshoot an interior descender even
    // while the area decreases. Bound a new corner by the farthest observed
    // pen relative to the rule, with clearance for the two sampled edges.
    let pen_limit = pen_extent + 3. * (1. + stripe.slope.abs());
    let range = limits[0] + outward;
    let steps = (range * 2.).ceil().clamp(1., 96.) as usize;
    let left_shifts = (0..=steps).map(|i| range * i as f32 / steps as f32 - outward);
    'candidate: for a in left_shifts.chain(std::iter::once(0.)) {
        let mut b = limits[1];
        for &(t, room) in &supports {
            if t > 0. {
                b = b.min((room - (1. - t) * a) / t);
            }
        }
        let inset = |t| a * (1. - t) + b * t;
        if b < -outward || a + b <= gain || supports.iter().any(|&(t, d)| inset(t) > d + 0.001) {
            continue;
        }
        let mut fit = p.q;
        for (i, shift) in [(left, a), (right, b)] {
            let from = p.q.0[i];
            let to = p.q.0[3 - i];
            let span = inward(to.0, to.1) - inset(along(to.0)) + shift;
            if span <= shift.max(0.) {
                continue 'candidate;
            }
            let t = shift / span;
            fit.0[i] = (from.0 + t * (to.0 - from.0), from.1 + t * (to.1 - from.1));
        }
        // If a side pivots about an interior letter, its intersection with
        // the old end can be well past the ink. End the side over the word
        // when its sharpened corner would otherwise point into empty paper.
        for (i, j, shift) in [(left, right, a), (right, left, b)] {
            let (x, y) = fit.0[i];
            let extent = side * stripe.offset(x, y);
            if shift >= 0. || extent <= pen_limit {
                continue;
            }
            let (u, v) = fit.0[j];
            let span = extent - side * stripe.offset(u, v);
            if span <= extent - pen_limit {
                continue 'candidate;
            }
            let t = (extent - pen_limit) / span;
            let original_fit = fit;
            fit.0[i] = (x + t * (u - x), y + t * (v - y));
            // The new end cuts a triangle from the old box. At a fixed x,
            // a convex box contains every pixel between the first and last.
            let clips_pen = pen_rows.iter().enumerate().any(|(col, rows)| {
                let Some((first, last)) = rows else {
                    return false;
                };
                [first - 0.5, first + 0.5, last - 0.5, last + 0.5]
                    .into_iter()
                    .any(|yy| {
                        [col as f32, col as f32 + 1.].into_iter().any(|xx| {
                            crate::split::inside(&p.q.0, xx, yy)
                                && !crate::split::inside(&fit.0, xx, yy)
                        })
                    })
            });
            if clips_pen {
                // An end letter can require a small triangle beyond its tip
                // to clear the much longer strip of ruling at the far end.
                // An interior letter gives the pivot a longer lever. Reject
                // the pivot if it would add more paper than it saves overall.
                let pivot = a / (a - b);
                let (px, py) = (lx + pivot * width, ly + pivot * (ry - ly));
                let (ox, oy) = p.q.0[i];
                let added = ((x - ox) * (py - oy) - (px - ox) * (y - oy)).abs();
                if added >= twice_area(p.q) - twice_area(original_fit) {
                    continue 'candidate;
                }
                fit = original_fit;
            }
        }
        if (a < 0. || b < 0.)
            && (twice_area(fit) >= twice_area(p.q)
                || fit
                    .0
                    .iter()
                    .any(|&(x, y)| x < 0. || y < 0. || x > p.w as f32 || y > p.h as f32)
                || outside_ink
                    .iter()
                    .any(|&(x, y)| crate::split::inside(&fit.0, x, y)))
        {
            continue;
        }
        if printed
            .iter()
            .filter(|&&(x, y)| inward(x, y) < inset(along(x)))
            .count()
            >= min_print
        {
            best = Some(fit);
            gain = a + b;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{page_frame::test_direction, phrase::grid::WritingFrame, split::inside};
    use image::{Rgb, RgbImage};

    #[test]
    fn a_tip_inside_the_word_can_anchor_a_pivot_into_clear_paper() {
        let frame = WritingFrame::Page(test_direction(0.));
        let previous = Bounds {
            l: 55.,
            r: 190.,
            t: 36.,
            b: 91.,
        }
        .quad();
        let tip = (72.5, 90.5);
        let printed = (177.5, 75.5);
        let neighbor = (56.5, 92.5);
        for add_neighbor in [false, true] {
            let mut photo = RgbImage::from_pixel(240, 120, Rgb([238, 234, 226]));
            // The field starts under the writing. Calibration has to use
            // exposed line between letters as well as the bare right margin.
            for x in 58..235 {
                for y in 74..77 {
                    photo.put_pixel(x, y, Rgb([101, 99, 95]));
                }
            }
            for (x, end) in [(72, 90), (93, 63), (113, 67), (142, 66), (174, 64)] {
                for dx in 0..4 {
                    for y in 40..=end {
                        photo.put_pixel(x + dx, y, Rgb([28, 44, 139]));
                    }
                }
            }
            if add_neighbor {
                for y in 92..98 {
                    photo.put_pixel(56, y, Rgb([41, 42, 85]));
                }
            }
            let p = Patch::sample(&photo, frame, previous).unwrap();
            let (line, bare) = p
                .lines()
                .into_iter()
                .filter(|l| !l.profile_only)
                .find_map(|l| p.bare_sections(&l).map(|b| (l, b)))
                .unwrap();
            let fit = trim(&p, &line, &bare)
                .map(|q| frame.unproject(&Quad(q.0.map(|(x, y)| (x + p.origin.0, y + p.origin.1)))))
                .unwrap_or(previous);
            assert!(inside(&fit.0, tip.0, tip.1));
            if add_neighbor {
                assert!(!inside(&fit.0, neighbor.0, neighbor.1));
            } else {
                assert!(fit.0[3].1 > previous.0[3].1, "{fit:?}");
                assert!(fit.0[3].1 <= tip.1 + 3.01, "{fit:?}");
                assert!(!inside(&fit.0, printed.0, printed.1), "{fit:?}");
            }
        }
    }

    #[test]
    fn a_crossing_at_one_end_can_leave_the_other_end_above_the_line() {
        let frame = WritingFrame::Page(test_direction(0.));
        for mirrored in [false, true] {
            let row = |y| if mirrored { 119 - y } else { y };
            let mut photo = RgbImage::from_pixel(240, 120, Rgb([238, 234, 226]));
            for x in 5..232 {
                for y in 74..77 {
                    photo.put_pixel(x, row(y), Rgb([101, 99, 95]));
                }
            }
            let mut pen = Vec::new();
            for (start, bottom) in [(66, 90), (83, 67), (109, 64), (141, 67), (172, 66)] {
                for x in start..start + 4 {
                    for y in 43..=bottom {
                        photo.put_pixel(x, row(y), Rgb([28, 44, 139]));
                        pen.push((x as f32 + 0.5, row(y) as f32 + 0.5));
                    }
                }
            }
            // A pale crossing in a second ink also has to survive.
            for y in 67..=80 {
                let x = 78;
                if !(74..77).contains(&y) {
                    photo.put_pixel(x, row(y), Rgb([211, 207, 199]));
                }
                pen.push((x as f32 + 0.5, row(y) as f32 + 0.5));
            }
            let old = Bounds {
                l: 55.,
                r: 190.,
                t: row(37).min(row(94)) as f32,
                b: row(37).max(row(94)) as f32 + 1.,
            }
            .quad();
            let p = Patch::sample(&photo, frame, old).unwrap();
            let (line, bare) = p
                .lines()
                .into_iter()
                .filter(|l| !l.profile_only)
                .find_map(|l| p.bare_sections(&l).map(|mask| (l, mask)))
                .unwrap();
            let fitted =
                trim(&p, &line, &bare).expect("the far end has only paper below the print");
            let q = frame.unproject(&Quad(
                fitted.0.map(|(x, y)| (x + p.origin.0, y + p.origin.1)),
            ));
            assert!(pen.into_iter().all(|(x, y)| inside(&q.0, x, y)), "{q:?}");
            assert!(!inside(&q.0, 181.5, row(75) as f32 + 0.5), "{q:?}");
            assert!(
                trim(
                    &p,
                    &Rule {
                        profile_only: true,
                        ..line
                    },
                    &bare
                )
                .is_none()
            );
        }
    }
}
