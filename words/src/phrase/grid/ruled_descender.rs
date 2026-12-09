//! Follow a coloured stroke across a separately measured printed baseline.
//! The same connected ink must form part of the word above the rule and
//! continue below it without entering the body of another word.
use super::super::stroke_box::{align_corners, enclosing_fit};
use super::{
    Bounds, Colour, Patch, Quad, Rule, WritingFrame, dot, label_components, norm, outside_distance,
    quantile, unit,
};
use image::RgbImage;
use imageproc::point::Point;

fn chroma(rgb: Colour) -> Colour {
    let gray = rgb.iter().sum::<f32>() / 3.;
    rgb.map(|v| v - gray)
}

fn density(rgb: Colour) -> f32 {
    rgb.into_iter().fold(0., f32::max)
}

fn clearance(q: Quad, x: f32, y: f32) -> f32 {
    q.0.iter()
        .zip(q.0.iter().cycle().skip(1))
        .map(|(&(ax, ay), &(bx, by))| {
            let (dx, dy) = (bx - ax, by - ay);
            (dx * (y - ay) - dy * (x - ax)).abs() / dx.hypot(dy).max(0.01)
        })
        .fold(f32::INFINITY, f32::min)
}

struct Pigment {
    axis: Colour,
    level: f32,
    dark: f32,
}

impl Pigment {
    fn measure(p: &Patch) -> Option<Self> {
        let mut core = Vec::new();
        for (i, &inside) in p.inside.iter().enumerate() {
            if !inside {
                continue;
            }
            let border = clearance(p.q, (i % p.w) as f32 + 0.5, (i / p.w) as f32 + 0.5);
            if border > 2. {
                core.push((p.ink[i], border));
            }
        }
        let dark = quantile(core.iter().map(|&(rgb, _)| density(rgb)).collect(), 80).max(24.);
        let coloured: Vec<_> = core
            .iter()
            .filter(|&&(rgb, _)| density(rgb) >= dark)
            .map(|&(rgb, _)| chroma(rgb))
            .filter(|c| norm(*c) > 12.)
            .collect();
        if coloured.len() < 25 {
            return None;
        }
        let axes: Vec<_> = coloured.iter().copied().map(unit).collect();
        let middle = std::array::from_fn(|k| quantile(axes.iter().map(|a| a[k]).collect(), 50));
        if norm(middle) < 0.90 {
            return None;
        }
        let axis = unit(middle);
        let level = quantile(coloured.iter().map(|&c| dot(c, axis)).collect(), 70);
        if level < 20. {
            return None;
        }
        let pigment = Self { axis, level, dark };
        let mut count = 0;
        let mut agreed = 0;
        for (rgb, margin) in core {
            if margin > (0.15 * p.height).max(2.) && density(rgb) >= dark {
                count += 1;
                agreed += usize::from(pigment.matches(rgb, 0.35));
            }
        }
        (count >= 10 && agreed * 4 >= 3 * count).then_some(pigment)
    }

    fn matches(&self, rgb: Colour, fraction: f32) -> bool {
        let c = chroma(rgb);
        dot(c, self.axis) > (self.level * fraction).max(8.).max(0.88 * norm(c))
    }
}

fn baseline(p: &Patch, pen: &Pigment, lines: &[Rule]) -> Option<(f32, f32)> {
    let bounds = Bounds::of(&p.q);
    let middle = (bounds.l + bounds.r) * 0.5;
    let flank = (p.height * 0.07).round().clamp(3., 10.) as usize;
    let start = (middle - 0.62 * bounds.w()).max(0.) as usize;
    let end = ((middle + 0.62 * bounds.w()) as usize).min(p.w);
    let support = |slope: f32, intercept: f32| {
        let mut hits = [0; 2];
        for x in start..end {
            let y = (slope * x as f32 + intercept).round() as isize;
            if y < flank as isize || y + flank as isize >= p.h as isize {
                continue;
            }
            let i = y as usize * p.w + x;
            let power = density(p.ink[i]);
            let beside = density(p.ink[i - flank * p.w]).max(density(p.ink[i + flank * p.w]));
            if power >= 22.
                && dot(chroma(p.ink[i]), pen.axis) < 0.22 * power
                && power > 2.4 * beside
            {
                hits[usize::from(x as f32 > middle)] += 1;
            }
        }
        let total = hits[0] + hits[1];
        (total as f32 >= 0.48 * bounds.w() && hits[0].min(hits[1]) as f32 >= 0.12 * bounds.w())
            .then_some(total)
    };
    // A short segment can occupy one raster row even when the full rule
    // drifts several pixels across the word. Retain an already verified
    // direction. Otherwise resolve its slope using both halves of the word.
    let probe_span = (0.63 * p.height).round().max(1.);
    let half_width = (bounds.w() * 0.5).max(1.);
    let max_drift = (half_width / probe_span).ceil() as i32;
    for refine in [false, true] {
        let drift = if refine { max_drift } else { 0 };
        let mut best = None;
        let mut strongest = 0;
        for line in lines {
            for dx in -drift..=drift {
                if refine && dx == 0 {
                    continue;
                }
                let slope = line.m + dx as f32 / half_width;
                for offset in -2..=2 {
                    let centre_y = line.m * middle + line.b + offset as f32;
                    if centre_y < bounds.t + p.height * 0.40
                        || centre_y > bounds.b + p.height * 0.25
                    {
                        continue;
                    }
                    let intercept = centre_y - slope * middle;
                    if let Some(hits) = support(slope, intercept) {
                        if hits > strongest {
                            strongest = hits;
                            best = Some((slope, intercept));
                        }
                    }
                }
            }
        }
        if best.is_some() {
            return best;
        }
    }
    None
}

// A dark pixel removed from the old box can be part of the printed rule.
// Require a continuous strip of matching print with clear paper above and
// below. At a field endpoint that strip can lie entirely to one side.
fn exposed_rule_pixel(p: &Patch, pen: &Pigment, i: usize, slope: f32, intercept: f32) -> bool {
    let (x, y) = (i % p.w, i / p.w);
    let line_y = |x: usize| slope * (x as f32 + 0.5) + intercept;
    let flank = (p.height * 0.07).round().clamp(3., 10.) as usize;
    if (y as f32 + 0.5 - line_y(x)).abs() > 2. {
        return false;
    }
    let hue = chroma(p.ink[i]);
    if dot(hue, pen.axis) >= -0.12 * density(p.ink[i]) {
        return false;
    }
    let bare = |xx: usize| {
        let yy = (y as f32 + line_y(xx) - line_y(x)).round() as isize;
        if yy < flank as isize || yy + flank as isize >= p.h as isize {
            return false;
        }
        let j = yy as usize * p.w + xx;
        let beside = density(p.ink[j - flank * p.w]).max(density(p.ink[j + flank * p.w]));
        let other = chroma(p.ink[j]);
        density(p.ink[j]) > 22.
            && density(p.ink[j]) > 2.4 * beside
            && norm(other) > 8.
            && dot(unit(hue), unit(other)) > 0.94
    };
    if !bare(x) {
        return false;
    }
    let required = 2 * flank;
    let left = (x.saturating_sub(required)..x)
        .rev()
        .take_while(|&xx| bare(xx))
        .count();
    let right = (x + 1..(x + 1 + required - left).min(p.w))
        .take_while(|&xx| bare(xx))
        .count();
    left + right >= required
}

#[derive(Default)]
struct Stroke {
    inside: usize,
    dark_inside: usize,
    central: usize,
    peer: usize,
    roots: usize,
    left: usize,
    right: usize,
    tail: usize,
    depth: f32,
}

pub(super) fn recover(
    photo: &RgbImage,
    writing: WritingFrame,
    boxes: &[Quad],
    index: usize,
    small: &Patch,
    lines: &[Rule],
) -> Option<Quad> {
    if lines.is_empty() {
        return None;
    }
    let pen = Pigment::measure(small)?;
    let (m, b) = baseline(small, &pen, lines)?;
    // Interpolation onto a tilted writing grid can bridge two distinct pen
    // marks separated by a single source pixel. Measure connectivity in the
    // photograph, carrying the independently observed line into that frame.
    let WritingFrame::Page(dir) = writing else {
        return None;
    };
    let pixels = dir.pixel_aligned();
    let native = WritingFrame::Page(pixels);
    let p = Patch::with_margins(photo, native, boxes[index], 1.5, 0.)?;
    let on_rule = |x: f32| {
        let source = dir.to_photo((small.origin.0 + x + 0.5, small.origin.1 + m * x + b + 0.5));
        let (u, v) = pixels.to_page(source);
        (u - p.origin.0, v - p.origin.1)
    };
    let (a, c) = on_rule(0.);
    let (z, e) = on_rule(small.w as f32);
    if z - a < 1. {
        return None;
    }
    let m = (e - c) / (z - a);
    let intercept = c - m * a;
    let peers: Vec<_> = boxes
        .iter()
        .enumerate()
        .filter(|&(j, _)| j != index)
        .filter_map(|(_, q)| {
            let q = native.project(q);
            let cx = q.0.iter().map(|v| v.0).sum::<f32>() / 4.;
            let cy = q.0.iter().map(|v| v.1).sum::<f32>() / 4.;
            let core = Quad(q.0.map(|(x, y)| {
                (
                    cx + 0.58 * (x - cx) - p.origin.0,
                    cy + 0.58 * (y - cy) - p.origin.1,
                )
            }));
            let r = Bounds::of(&core);
            (r.r >= 0. && r.b >= 0. && r.l < p.w as f32 && r.t < p.h as f32).then_some(core)
        })
        .collect();
    let weak: Vec<Vec<bool>> = p
        .ink
        .chunks_exact(p.w)
        .map(|row| row.iter().map(|&v| pen.matches(v, 0.20)).collect())
        .collect();
    let components = label_components(&weak);
    let mut strokes: Vec<_> = (0..components.sizes.len())
        .map(|_| Stroke {
            left: p.w,
            ..Stroke::default()
        })
        .collect();
    let mut central_count = 0;
    for (i, &id) in components.ids.iter().enumerate() {
        let x = i % p.w;
        let (u, v) = (x as f32 + 0.5, (i / p.w) as f32 + 0.5);
        let inside = p.inside[i];
        let rgb = p.ink[i];
        let central = inside
            && density(rgb) >= pen.dark
            && norm(chroma(rgb)) > 12.
            && clearance(p.q, u, v) > 2.;
        central_count += usize::from(central);
        if id == 0 {
            continue;
        }
        let s = &mut strokes[id];
        s.central += usize::from(central);
        s.inside += usize::from(inside);
        if !pen.matches(rgb, 0.5) {
            continue;
        }
        let across = v - m * u - intercept;
        if inside {
            s.dark_inside += 1;
            if across < -2. {
                s.roots += 1;
                s.left = s.left.min(x);
                s.right = s.right.max(x);
            }
        } else {
            s.peer += usize::from(peers.iter().any(|q| crate::split::inside(&q.0, u, v)));
            if across > 3. && outside_distance(p.q, (u, v)) > 3. {
                s.tail += 1;
                s.depth = s.depth.max(across);
            }
        }
    }
    let owned: Vec<_> = strokes
        .iter()
        .enumerate()
        .map(|(id, s)| {
            let [l, t, r, b] = components.bounds[id];
            let size = components.sizes[id];
            id > 0
                && l > 0
                && t > 0
                && r < p.w
                && b < p.h
                && s.central > 0
                && s.inside >= 6
                && s.dark_inside >= 5
                && 100 * s.inside >= 48 * size
                && s.peer <= 3.max(3 * size / 100)
        })
        .collect();
    let trusted: usize = strokes
        .iter()
        .zip(&owned)
        .filter(|(_, o)| **o)
        .map(|(s, _)| s.central)
        .sum();
    if trusted * 100 < 82 * central_count
        || !strokes.iter().zip(&owned).any(|(s, o)| {
            *o && s.roots >= 10
                && s.right.saturating_sub(s.left) as f32 >= (0.12 * Bounds::of(&p.q).w()).max(6.)
                && s.tail >= 5
                && s.depth > (0.22 * p.height).max(4.)
        })
    {
        return None;
    }

    let mut ink = Vec::new();
    let mut obstacles = Vec::new();
    for (i, &id) in components.ids.iter().enumerate() {
        let (x, y) = ((i % p.w) as f32 + 0.5, (i / p.w) as f32 + 0.5);
        if owned[id] || (id != 0 && p.inside[i]) {
            ink.push(Point::new(x, y));
        } else if !p.inside[i]
            && (pen.matches(p.ink[i], 0.38)
                || (density(p.ink[i]) > 55. && (y - m * x - intercept).abs() > 3.))
        {
            obstacles.push(Point::new(x, y));
        }
    }
    let hull = crate::detect::convex_hull(&ink);
    let corners: Vec<_> = hull
        .iter()
        .flat_map(|v| {
            [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
                .map(|(x, y)| Point::new(v.x + x, v.y + y))
        })
        .collect();
    let polygon: Vec<_> = crate::detect::convex_hull(&corners)
        .into_iter()
        .map(|v| (v.x, v.y))
        .collect();
    let (mut left, mut top, mut right, mut bottom) = (p.w as f32, p.h as f32, 0.0_f32, 0.0_f32);
    for v in &hull {
        left = left.min(v.x);
        top = top.min(v.y);
        right = right.max(v.x);
        bottom = bottom.max(v.y);
    }
    let mut fit = [
        2.,
        0.08 * (bottom - top),
        0.16 * (bottom - top),
        0.25 * (bottom - top),
    ]
    .into_iter()
    .find_map(|slack| {
        let span = Bounds {
            l: left - slack,
            r: right + slack,
            t: top - slack,
            b: bottom + slack,
        };
        let avoid: Vec<_> = obstacles
            .iter()
            .copied()
            .filter(|pt| {
                pt.x >= span.l
                    && pt.x <= span.r
                    && pt.y >= span.t
                    && pt.y <= span.b
                    && !crate::split::inside(&polygon, pt.x, pt.y)
            })
            .collect();
        enclosing_fit(&hull, &avoid, span, Some(&avoid))
    })?;
    let lost = p
        .ink
        .iter()
        .enumerate()
        .filter(|&(i, &rgb)| {
            p.inside[i]
                && density(rgb) >= pen.dark.max(32.)
                && dot(chroma(rgb), pen.axis).abs() < 0.4 * density(rgb)
                && !crate::split::inside(&fit.0, (i % p.w) as f32 + 0.5, (i / p.w) as f32 + 0.5)
                && !exposed_rule_pixel(&p, &pen, i, m, intercept)
        })
        .count();
    if lost > 2.max(central_count / 250) {
        return None;
    }
    align_corners(&mut fit, &p.q);
    Some(native.unproject(&Quad(fit.0.map(|(x, y)| (x + p.origin.0, y + p.origin.1)))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn a_bare_printed_pixel_can_leave_the_box_but_an_ink_crossing_is_protected() {
        let mut photo = RgbImage::from_pixel(170, 100, Rgb([240; 3]));
        for x in 28..160 {
            photo.put_pixel(x, 65, Rgb([183, 115, 113]));
        }
        for x in (42..122).step_by(16) {
            for dx in 0..4 {
                for y in 45..71 {
                    photo.put_pixel(x + dx, y, Rgb([38, 51, 155]));
                }
            }
        }
        let dir = crate::page_frame::test_direction(0.).pixel_aligned();
        let p = Patch::sample(
            &photo,
            WritingFrame::Page(dir),
            Bounds {
                l: 25.,
                t: 39.,
                r: 143.,
                b: 76.,
            }
            .quad(),
        )
        .unwrap();
        let pen = Pigment::measure(&p).unwrap();
        let line = 65.5 - p.origin.1;
        let index = |x: usize| (line.floor() as usize) * p.w + (x as f32 - p.origin.0) as usize;
        assert!(exposed_rule_pixel(&p, &pen, index(28), 0., line));
        assert!(exposed_rule_pixel(&p, &pen, index(41), 0., line));
        assert!(!exposed_rule_pixel(&p, &pen, index(27), 0., line));
        assert!(!exposed_rule_pixel(&p, &pen, index(43), 0., line));
    }

    #[test]
    fn verify_a_short_horizontal_probe_against_the_whole_sloping_rule() {
        let mut photo = RgbImage::from_pixel(260, 120, Rgb([240; 3]));
        let bounds = Bounds {
            l: 40.,
            t: 40.,
            r: 220.,
            b: 74.,
        };
        let rule_y = |x: f32| (69. + (x - 130.) / 30.).round() as u32;
        for x in 10..250 {
            photo.put_pixel(x, rule_y(x as f32), Rgb([183, 115, 113]));
        }
        for x in (57..211).step_by(19) {
            for dx in 0..4 {
                for y in 48..67 {
                    photo.put_pixel(x + dx, y, Rgb([38, 51, 155]));
                }
            }
        }
        let dir = crate::page_frame::test_direction(0.);
        let writing = WritingFrame::Page(dir);
        let check = |photo: &RgbImage| {
            let p = Patch::sample(photo, writing, bounds.quad()).unwrap();
            let line = Rule {
                m: 0.,
                b: dir.to_page((130., 69.)).1 - p.origin.1,
                colour: [0.; 3],
                tolerance: 0.,
                max_density: 0.,
                noise: 0.,
                separation: 0.,
                profile_only: false,
            };
            baseline(&p, &Pigment::measure(&p).unwrap(), &[line])
        };
        let (slope, _) = check(&photo).expect("a rule visible on both sides of the handwriting");
        assert!((slope - 1. / 30.).abs() < 0.015);
        for x in 10..131 {
            photo.put_pixel(x, rule_y(x as f32), Rgb([240; 3]));
        }
        assert!(check(&photo).is_none());
    }
}
