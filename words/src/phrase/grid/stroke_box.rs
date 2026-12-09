//! Fit supporting lines to the word's ink when its detector-aligned sides
//! cannot separate an ascender from the preceding word's descender.
use super::{Bounds, Quad};
use imageproc::point::Point;

mod supporting_lines;
pub(super) use supporting_lines::{fit_in_writing_field, fit_near_ink};

#[derive(Clone, Copy)]
struct Line {
    x: f32,
    y: f32,
    offset: f32,
}

impl Line {
    fn intersect(self, other: Self) -> Option<(f32, f32)> {
        let det = self.x * other.y - self.y * other.x;
        (det.abs() > 0.01).then(|| {
            (
                (self.offset * other.y - self.y * other.offset) / det,
                (self.x * other.offset - self.offset * other.x) / det,
            )
        })
    }
}

/// Move the four existing sides inward through bare paper. Each retained
/// source pixel is a square. Keep a further pixel of clearance for its fringe.
/// An edge already touching the ink stays in place.
pub(super) fn trim_clear_strips(quad: Quad, keep: &[Point<f32>]) -> Option<Quad> {
    if keep.is_empty() {
        return None;
    }
    let mut sides = [Line { x: 0., y: 0., offset: 0. }; 4];
    for (i, side) in sides.iter_mut().enumerate() {
        let (a, b) = (quad.0[i], quad.0[(i + 1) % 4]);
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let length = dx.hypot(dy);
        if length < 1. {
            return None;
        }
        let (x, y) = (dy / length, -dx / length);
        let original = x * a.0 + y * a.1;
        let outermost = keep.iter().map(|p| x * p.x + y * p.y).fold(f32::NEG_INFINITY, f32::max);
        let clearance = 0.5 * (x.abs() + y.abs()) + 1.;
        *side = Line { x, y, offset: original.min(outermost + clearance) };
    }
    let mut fit = quad;
    for (i, corner) in fit.0.iter_mut().enumerate() {
        *corner = sides[(i + 3) % 4].intersect(sides[i])?;
        if sides.iter().any(|s| s.x * corner.0 + s.y * corner.1 > s.offset + 0.01) {
            return None;
        }
    }
    Some(fit)
}

/// Shift an existing side only to include connected pen that crosses it.
/// Keep its angle and leave both word ends in place.
pub(super) fn extend_to_strokes(quad: Quad, stroke: &[Point<f32>], height: f32) -> Option<Quad> {
    extend_sides(quad, stroke, 0.65 * height, 0b1111)
}

/// A short protrusion near one corner may need only that corner to move.
/// Preserve the entire original crop while limiting the paper added at its corners.
pub(super) fn extend_one_end(quad: Quad, tips: &[Point<f32>], end: usize, radius: f32) -> Option<Quad> {
    let next = (end + 1) % 4;
    let parallel = extend_sides(quad, tips, radius + 2., 1 << end)?;
    let area = |q: Quad| {
        let [a, b, c, d] = q.0;
        double_area(a, b, c) + double_area(a, c, d)
    };
    let mut best = parallel;
    for (moving, neighbour) in [(end, (end + 3) % 4), (next, (next + 1) % 4)] {
        let (x, y) = quad.0[moving];
        let (u, v) = quad.0[neighbour];
        let length = (x-u).hypot(y-v);
        if length < 1. { continue; }
        let at = |travel: f32| {
            let mut q = quad;
            q.0[moving] = (x + travel*(x-u)/length, y + travel*(y-v)/length);
            q
        };
        let encloses = |q: Quad| {
            let (a, b) = (q.0[end], q.0[next]);
            let (dx, dy) = (b.0-a.0, b.1-a.1);
            let clearance = dx.hypot(dy);
            tips.iter().all(|p| dx*(p.y-a.1) - dy*(p.x-a.0) >= clearance)
        };
        let (mut lo, mut hi) = (0., 2.*(radius+2.));
        if !encloses(at(hi)) { continue; }
        while hi - lo > 0.1 {
            let mid = (hi + lo)*0.5;
            if encloses(at(mid)) { hi = mid; } else { lo = mid; }
        }
        let q = at(hi);
        if area(q) < area(best) && (0..4).all(|i|
            double_area(q.0[i], q.0[(i+1)%4], q.0[(i+2)%4]) > 0.)
        {
            best = q;
        }
    }
    // Prefer balanced corner motion when the difference is within a
    // one-pixel strip along this edge. Beyond that, pivot only as much
    // as necessary to stay within that strip of the minimum-area fit.
    let (a, b) = (quad.0[end], quad.0[next]);
    let edge_length = (a.0 - b.0).hypot(a.1 - b.1);
    let area_saved = (area(parallel) - area(best)) * 0.5;
    if area_saved <= edge_length {
        best = parallel;
    } else {
        let blend = edge_length / area_saved;
        let mut balanced = best;
        for i in [end, next] {
            let (x, y) = best.0[i];
            let (u, v) = parallel.0[i];
            balanced.0[i] = (x + blend * (u - x), y + blend * (v - y));
        }
        let (a, b) = (balanced.0[end], balanced.0[next]);
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let length = dx.hypot(dy);
        if tips.iter().all(|p| dx * (p.y - a.1) - dy * (p.x - a.0) >= length) {
            best = balanced;
        }
    }
    tips.iter().all(|p| crate::split::inside(&best.0, p.x, p.y)).then_some(best)
}

/// A measured printed stripe in photo coordinates. Its half-width bounds
/// how far two fits may differ in mean height before their areas distinguish them.
#[derive(Clone, Copy)]
pub(super) struct EdgeGuide {
    pub normal: (f32, f32),
    pub half_width: f32,
}

/// Fit one edge against the measured handwriting. The other three stay on
/// their original lines. Every newly acquired stroke must fit between them.
pub(super) fn fit_word_edge(
    mut quad: Quad,
    edge: usize,
    ink: &[Point<f32>],
    added: &[Point<f32>],
    max_travel: f32,
    guide: Option<EdgeGuide>,
    allowed: impl Fn(&Quad) -> bool,
) -> Option<Quad> {
    quad.0.rotate_left(edge);
    let hull = crate::detect::convex_hull(ink);
    let [a, b, c, d] = quad.0;
    let through = |from: (f32, f32), to: (f32, f32)| {
        let (dx, dy) = (to.0 - from.0, to.1 - from.1);
        let length = dx.hypot(dy);
        Line { x: dy / length, y: -dx / length, offset: (dy * from.0 - dx * from.1) / length }
    };
    let (original, left, right) = (through(a, b), through(d, a), through(b, c));
    let mut candidates = Vec::new();
    let mut try_angle = |nx: f32, ny: f32| {
        if nx * original.x + ny * original.y < 0.80 {
            return;
        }
        let clearance = 1. + 0.5 * (nx.abs() + ny.abs());
        let support = hull.iter().map(|p| nx * p.x + ny * p.y).fold(f32::NEG_INFINITY, f32::max);
        let tangent = Line { x: nx, y: ny, offset: support + clearance };
        let (Some(start), Some(end)) = (tangent.intersect(left), tangent.intersect(right)) else {
            return;
        };
        if (start.0 - a.0).hypot(start.1 - a.1).max((end.0 - b.0).hypot(end.1 - b.1)) > max_travel {
            return;
        }
        let mut fit = Quad([start, end, c, d]);
        if (0..4).any(|i| double_area(fit.0[i], fit.0[(i + 1) % 4], fit.0[(i + 2) % 4]) <= 0.)
            || added.iter().any(|p| !crate::split::inside(&fit.0, p.x, p.y))
        {
            return;
        }
        fit.0.rotate_right(edge);
        let area = double_area(start, end, c) + double_area(start, c, d);
        let tilt = guide.map_or(0., |g| (nx * g.normal.1 - ny * g.normal.0).abs());
        candidates.push((area, tilt, fit));
    };
    for (a, b) in hull.iter().zip(hull.iter().cycle().skip(1)) {
        let (dx, dy) = (b.x - a.x, b.y - a.y);
        let length = dx.hypot(dy);
        if length > 0. {
            try_angle(dy / length, -dx / length);
        }
    }
    // At a single pen tip, an intermediate angle can clear neighboring ink.
    for degrees in (-35..=35).step_by(2) {
        let (sin, cos) = (degrees as f32).to_radians().sin_cos();
        try_angle(cos * original.x - sin * original.y, sin * original.x + cos * original.y);
    }
    if let Some(g) = guide {
        let (nx, ny) = g.normal;
        let sign = (nx * original.x + ny * original.y).signum();
        try_angle(sign * nx, sign * ny);
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut by_area = candidates.into_iter();
    let smallest = by_area.find(|(_, _, q)| allowed(q))?;
    let Some(guide) = guide else { return Some(smallest.2) };
    let width = (a.0 - b.0).hypot(a.1 - b.1);
    let area_limit = smallest.0 + 2. * width * guide.half_width;
    let nearby = by_area
        .take_while(|(area, _, _)| *area <= area_limit)
        .filter(|(_, _, q)| allowed(q));
    std::iter::once(smallest)
        .chain(nearby)
        .min_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.total_cmp(&b.0)))
        .map(|(_, _, q)| q)
}

/// A measured pen tip can fall just outside the settled crop. Move only
/// faces crossed by its pixels, using the same one-pixel clearance as larger
/// repairs. The caller applies this after choosing the final word outline.
pub(super) fn enclose_pixel_tips(quad: Quad, stroke: &[Point<f32>]) -> Option<Quad> {
    enclose_measured_tips(quad, stroke, 1.5)
}

pub(super) fn enclose_measured_tips(
    quad: Quad,
    stroke: &[Point<f32>],
    max_distance: f32,
) -> Option<Quad> {
    enclose_measured_sides(quad, stroke, max_distance, 0b1111)
}

pub(super) fn enclose_measured_sides(
    quad: Quad,
    stroke: &[Point<f32>],
    max_distance: f32,
    sides: u8,
) -> Option<Quad> {
    fit_sides(quad, stroke, sides, |distance, nx, ny| {
        // A photo pixel occupies a unit square. Its support along an
        // oblique normal extends further than along either image axis.
        let perimeter_distance = distance + 0.5 * (nx.abs() + ny.abs());
        (distance <= max_distance && perimeter_distance + 1. > 0.01)
            .then_some(perimeter_distance + 1.)
    })
}

fn extend_sides(quad: Quad, stroke: &[Point<f32>], max_extension: f32, sides: u8) -> Option<Quad> {
    fit_sides(quad, stroke, sides, |distance, _, _| {
        (distance > 1.5 && distance < max_extension).then_some(distance + 1.)
    })
}

fn fit_sides(
    quad: Quad,
    stroke: &[Point<f32>],
    sides: u8,
    shift: impl Fn(f32, f32, f32) -> Option<f32>,
) -> Option<Quad> {
    if stroke.is_empty() {
        return None;
    }
    let mut lines = [Line {
        x: 0.,
        y: 0.,
        offset: 0.,
    }; 4];
    let mut moved = false;
    for (i, line) in lines.iter_mut().enumerate() {
        let (a, b) = (quad.0[i], quad.0[(i + 1) % 4]);
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let length = dx.hypot(dy);
        if length < 1. {
            return None;
        }
        let (x, y) = (dy / length, -dx / length);
        let old = x * a.0 + y * a.1;
        let furthest = stroke.iter().map(|p| x * p.x + y * p.y).fold(f32::NEG_INFINITY, f32::max);
        let extra = furthest - old;
        let offset = if sides & (1 << i) != 0 && let Some(delta) = shift(extra, x, y) {
            moved = true;
            old + delta
        } else {
            old
        };
        *line = Line { x, y, offset };
    }
    if !moved {
        return None;
    }
    let mut result = quad;
    for (i, p) in result.0.iter_mut().enumerate() {
        *p = lines[(i + 3) % 4].intersect(lines[i])?;
    }
    Some(result)
}

/// If one face meets the neighbouring word, the other faces can still
/// recover their own measured strokes. Check corner regions on the combined
/// polygon too: two individually clear sides can enclose foreign ink together.
pub(super) fn recover_clear_sides(
    quad: Quad,
    stroke: &[Point<f32>],
    max_extension: f32,
    foreign: &[Point<f32>],
    allowed: impl Fn(&Quad) -> bool,
) -> Option<Quad> {
    let mut best = None;
    let mut most_ink = 0;
    let mut smallest_area = f32::INFINITY;
    for sides in 1..0b1111 {
        let Some(q) = extend_sides(quad, stroke, max_extension, sides) else {
            continue;
        };
        if foreign.iter().any(|p| crate::split::inside(&q.0, p.x, p.y)) || !allowed(&q) {
            continue;
        }
        let captured = stroke
            .iter()
            .filter(|p| crate::split::inside(&q.0, p.x, p.y))
            .count();
        let [a, b, c, d] = q.0;
        let area = double_area(a, b, c) + double_area(a, c, d);
        if captured > most_ink || (captured > 0 && captured == most_ink && area < smallest_area) {
            most_ink = captured;
            smallest_area = area;
            best = Some(q);
        }
    }
    best
}

/// A crop face may recover part of a crossing stroke before reaching ink
/// in the next row. Find that limit to subpixel precision, then advance the
/// face only as far as the outermost word pixel it can actually capture.
pub(super) fn recover_until_neighbour(
    original: Quad,
    stroke: &[Point<f32>],
    max_extension: f32,
    foreign: &[Point<f32>],
    allowed: impl Fn(&Quad) -> bool,
) -> Option<Quad> {
    let mut current =
        recover_clear_sides(original, stroke, max_extension, foreign, &allowed).unwrap_or(original);
    for i in 0..4 {
        let Some(target) = extend_sides(current, stroke, max_extension, 1 << i) else {
            continue;
        };
        let at = |t: f32| {
            Quad(std::array::from_fn(|j| {
                let (x, y) = current.0[j];
                (x + t * (target.0[j].0 - x), y + t * (target.0[j].1 - y))
            }))
        };
        let clear =
            |q: &Quad| allowed(q) && !foreign.iter().any(|p| crate::split::inside(&q.0, p.x, p.y));
        let mut limit = 1.;
        if !clear(&target) {
            let (mut lo, mut hi) = (0., 1.);
            let distance = (target.0[i].0 - current.0[i].0).hypot(target.0[i].1 - current.0[i].1);
            while (hi - lo) * distance > 0.25 {
                let mid = (lo + hi) * 0.5;
                if clear(&at(mid)) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            limit = lo;
        }
        let bounded = at(limit);
        let gained: Vec<_> = stroke
            .iter()
            .copied()
            .filter(|p| {
                crate::split::inside(&bounded.0, p.x, p.y)
                    && !crate::split::inside(&current.0, p.x, p.y)
            })
            .collect();
        if let Some(tight) = extend_sides(current, &gained, max_extension, 1 << i) {
            current = if clear(&tight) { tight } else { bounded };
        }
    }
    (current != original).then_some(current)
}

fn double_area(a: (f32, f32), b: (f32, f32), c: (f32, f32)) -> f32 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

/// A sloping separator can extend far into blank paper at one end. Start
/// at the word's convex hull and discard one supporting side at a time,
/// choosing the smallest triangle of additional paper at each step.
pub(super) fn compact(
    current: Quad,
    ink: &[Point<f32>],
    foreign: &[Point<f32>],
    context: Bounds,
) -> Quad {
    let [a, b, c, d] = current.0;
    let area = double_area(a, b, c) + double_area(a, c, d);
    let min = |v: f32, w: f32| v.min(w);
    let max = |v: f32, w: f32| v.max(w);
    let span = |coord: fn(&Point<f32>) -> f32| {
        ink.iter().map(coord).fold(f32::NEG_INFINITY, max)
            - ink.iter().map(coord).fold(f32::INFINITY, min)
            + 2.
    };
    if area <= 2. * span(|p| p.x) * span(|p| p.y) || ink.len() < 4 {
        return current;
    }
    compact_outline(current, ink, foreign, context)
}

pub(super) fn compact_outline(
    current: Quad,
    ink: &[Point<f32>],
    foreign: &[Point<f32>],
    context: Bounds,
) -> Quad {
    let [a, b, c, d] = current.0;
    let area = double_area(a, b, c) + double_area(a, c, d);
    let hull = crate::detect::convex_hull(ink);
    let mut edges: Vec<_> = hull
        .iter()
        .zip(hull.iter().cycle().skip(1))
        .map(|(p, q)| {
            let (dx, dy) = (q.x - p.x, q.y - p.y);
            let len = dx.hypot(dy);
            let (x, y) = (dy / len, -dx / len);
            Line {
                x,
                y,
                offset: x * p.x + y * p.y + std::f32::consts::FRAC_1_SQRT_2,
            }
        })
        .collect();
    while edges.len() > 4 {
        let n = edges.len();
        let best = (0..n)
            .filter_map(|i| {
                let (p, s, q) = (edges[(i + n - 1) % n], edges[i], edges[(i + 1) % n]);
                // Removing this edge must leave a bounded convex polygon.
                if p.x * q.y - p.y * q.x <= 0.01 {
                    return None;
                }
                let corner = p.intersect(q)?;
                if corner.0 < context.l
                    || corner.0 > context.r
                    || corner.1 < context.t
                    || corner.1 > context.b
                {
                    return None;
                }
                Some((
                    i,
                    double_area(p.intersect(s)?, corner, s.intersect(q)?).abs(),
                ))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1));
        let Some((i, _)) = best else {
            return current;
        };
        edges.remove(i);
    }
    if edges.len() != 4 {
        return current;
    }
    let mut candidate = current;
    for (i, point) in candidate.0.iter_mut().enumerate() {
        let Some(p) = edges[(i + 3) % 4].intersect(edges[i]) else {
            return current;
        };
        if p.0 < context.l || p.0 > context.r || p.1 < context.t || p.1 > context.b {
            return current;
        }
        *point = p;
    }
    let [p, q, r, s] = candidate.0;
    let covered = |quad: &Quad| {
        foreign
            .iter()
            .filter(|p| crate::split::inside(&quad.0, p.x, p.y))
            .count()
    };
    if double_area(p, q, r) + double_area(p, r, s) >= area
        || covered(&candidate) > covered(&current)
    {
        return current;
    }
    // Start with the side most nearly facing the top of the writing frame.
    let top = (0..4)
        .min_by(|&i, &j| edges[i].y.total_cmp(&edges[j].y))
        .unwrap();
    candidate.0.rotate_left(top);
    candidate
}

/// Two tangents can meet well beyond a word end while enclosing less area
/// than a rectangle. Refit within the measured writing span if four sides
/// there can enclose every owned stroke and clear all the neighbouring ink.
pub(super) fn bound_word_ends(
    quad: Quad,
    ink: &[Point<f32>],
    foreign: &[Point<f32>],
    context: Bounds,
) -> Quad {
    let mut left = f32::INFINITY;
    let mut right = f32::NEG_INFINITY;
    let mut top = f32::INFINITY;
    let mut bottom = f32::NEG_INFINITY;
    for p in ink {
        left = left.min(p.x);
        right = right.max(p.x);
        top = top.min(p.y);
        bottom = bottom.max(p.y);
    }
    let slack = 2. + 0.2 * (bottom - top);
    if ink.len() < 3 || quad.0.iter().all(|&(x, _)| x >= left - slack && x <= right + slack) {
        return quad;
    }
    let bounded = Bounds {
        l: context.l.max(left - 2.),
        r: context.r.min(right + 2.),
        t: context.t.max(top - slack),
        b: context.b.min(bottom + slack),
    };
    enclosing(ink, foreign, bounded).unwrap_or(quad)
}

pub(super) fn enclosing(
    ink: &[Point<f32>],
    foreign: &[Point<f32>],
    context: Bounds,
) -> Option<Quad> {
    enclosing_fit(ink, foreign, context, None)
}

/// For neighbouring ink inside the target hull every complete convex crop
/// overlaps. Minimise captured outside pixels first, then the crop area.
pub(super) fn enclosing_fit(
    ink: &[Point<f32>],
    foreign: &[Point<f32>],
    context: Bounds,
    protected: Option<&[Point<f32>]>,
) -> Option<Quad> {
    enclosing_at_angles(ink, foreign, context, protected, 10)
}

/// A detector fragment can sit between both an upper descender and a lower
/// ascender. A small pivot can clear the more distant stroke. Consider the
/// intermediate tangents after measuring the entire connected word.
pub(super) fn enclosing_word(
    ink: &[Point<f32>],
    foreign: &[Point<f32>],
    context: Bounds,
    protected: &[Point<f32>],
) -> Option<Quad> {
    enclosing_at_angles(ink, foreign, context, Some(protected), 5)
}

fn enclosing_at_angles(
    ink: &[Point<f32>],
    foreign: &[Point<f32>],
    context: Bounds,
    protected: Option<&[Point<f32>]>,
    degrees_per_step: usize,
) -> Option<Quad> {
    let hull = crate::detect::convex_hull(ink);
    if hull.len() < 3 {
        return None;
    }

    // Every candidate line is tangent to the same convex hull. Moving it
    // outward by one sampling radius encloses the whole source pixel.
    let mut sides: [Vec<Line>; 4] = Default::default();
    // Suppress supports within half a sampling step of one another.
    let min_cos = if degrees_per_step == 10 { 0.996_195 } else { 0.999_048 };
    let mut support = |x: f32, y: f32| {
        let length = x.hypot(y);
        let (x, y) = (x / length, y / length);
        let side = if x.abs() > y.abs() {
            if x > 0. { 1 } else { 3 }
        } else if y > 0. {
            2
        } else {
            0
        };
        if sides[side].iter().any(|line| {
            if protected.is_some() {
                // Bound the four-support search on long, rounded contours.
                line.x * x + line.y * y > min_cos
            } else {
                (line.x - x).abs() + (line.y - y).abs() < 0.002
            }
        }) {
            return;
        }
        let offset = hull
            .iter()
            .map(|p| x * p.x + y * p.y)
            .fold(f32::NEG_INFINITY, f32::max)
            + std::f32::consts::FRAC_1_SQRT_2;
        sides[side].push(Line { x, y, offset });
    };
    for (x, y) in [(0., -1.), (1., 0.), (0., 1.), (-1., 0.)] {
        support(x, y);
    }
    for (a, b) in hull.iter().zip(hull.iter().cycle().skip(1)) {
        support(b.y - a.y, a.x - b.x);
    }

    if let Some(protected) = protected {
        // A tangent may pivot about a single hull vertex before contacting
        // another row. Sample intermediate directions as well as hull edges.
        for degrees in (0..360).step_by(degrees_per_step) {
            let (y, x) = (degrees as f32).to_radians().sin_cos();
            support(x, y);
        }
        // Sloping corners may use free paper, provided the whole quad stays
        // as compact as the rectangle enclosing the same pixel squares.
        let width = sides[1][0].offset + sides[3][0].offset;
        let height = sides[0][0].offset + sides[2][0].offset;
        return oblique_enclosure(
            sides.into_iter().flatten().collect(),
            foreign,
            context,
            protected,
            2. * width * height,
        );
    }
    let mut best = None;
    let mut best_area = f32::INFINITY;
    for &top in &sides[0] {
        for &right in &sides[1] {
            let Some(tr) = top.intersect(right) else {
                continue;
            };
            for &bottom in &sides[2] {
                let Some(br) = right.intersect(bottom) else {
                    continue;
                };
                for &left in &sides[3] {
                    let (Some(bl), Some(tl)) = (bottom.intersect(left), left.intersect(top)) else {
                        continue;
                    };
                    let corners = [tl, tr, br, bl];
                    if corners.iter().any(|&(x, y)| {
                        x < context.l || x > context.r || y < context.t || y > context.b
                    }) {
                        continue;
                    }
                    let area =
                        ((br.0 - tl.0) * (bl.1 - tr.1) - (br.1 - tl.1) * (bl.0 - tr.0)) * 0.5;
                    if area <= 0. || area >= best_area {
                        continue;
                    }
                    let edges = [top, right, bottom, left];
                    if foreign.iter().any(|p| {
                        edges.iter().all(|s| {
                            s.x * p.x + s.y * p.y <= s.offset + std::f32::consts::FRAC_1_SQRT_2
                        })
                    }) {
                        continue;
                    }
                    best_area = area;
                    best = Some(Quad(corners));
                }
            }
        }
    }
    best
}

/// Fix the two word ends to the ink extent along the original writing axis.
/// The segment joining the leftmost and rightmost ink pixels lies inside the
/// hull, so foreign pixels on either side constrain independent tangents.
pub(super) fn fit_within_word_ends(
    current: Quad,
    original: Quad,
    hull: &[Point<f32>],
    outside: &[Point<f32>],
    neighbours: &[Point<f32>],
    sample: Bounds,
) -> Quad {
    let [a, b, c, d] = original.0;
    let (dx, dy) = (b.0 - a.0 + c.0 - d.0, b.1 - a.1 + c.1 - d.1);
    let length = dx.hypot(dy);
    if length < 1. || hull.len() < 3 {
        return current;
    }
    let (u, v) = (dx / length, dy / length);
    let project = |x, y| (u * x + v * y, u * y - v * x);
    let unproject = |x, y| (u * x - v * y, v * x + u * y);
    let ink: Vec<_> = hull.iter().map(|p| project(p.x, p.y)).collect();
    let left = *ink.iter().min_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
    let right = *ink.iter().max_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
    if right.0 - left.0 < 1. {
        return current;
    }
    let radius = std::f32::consts::FRAC_1_SQRT_2;
    let (l, r) = (left.0 - radius, right.0 + radius);
    if current.0.iter().all(|&(x, y)| {
        let s = project(x, y).0;
        s >= l - 1. && s <= r + 1.
    }) {
        return current;
    }
    let half = |points: &[Point<f32>], sign: f32| -> Vec<(f32, f32)> {
        points
            .iter()
            .map(|p| project(p.x, p.y))
            .filter(|&(x, y)| {
                let mid = left.1 + (right.1 - left.1) * (x - left.0) / (right.0 - left.0);
                x >= l && x <= r && sign * (y - mid) >= 0.
            })
            .collect()
    };
    let tangent = |sign: f32| {
        let forbidden = half(outside, sign);
        let peer = half(neighbours, sign);
        let mut best = None;
        for deg in -45..=45 {
            let m = (deg as f32).to_radians().tan();
            let offset = ink
                .iter()
                .map(|&(x, y)| sign * (y - m * x))
                .fold(f32::NEG_INFINITY, f32::max)
                + radius * m.hypot(1.);
            let contains = |&(x, y): &(f32, f32)| sign * (y - m * x) <= offset;
            if forbidden.iter().any(contains) {
                continue;
            }
            let endpoints = [
                unproject(l, m * l + sign * offset),
                unproject(r, m * r + sign * offset),
            ];
            if endpoints
                .iter()
                .any(|&(x, y)| x < sample.l || x > sample.r || y < sample.t || y > sample.b)
            {
                continue;
            }
            let count = peer.iter().filter(|p| contains(p)).count();
            let height = sign * m * (l + r) * 0.5 + offset;
            if best.is_none_or(|(n, h, _)| (count, height) < (n, h)) {
                best = Some((count, height, endpoints));
            }
        }
        best.map(|(_, _, p)| p)
    };
    let (Some([tl, tr]), Some([bl, br])) = (tangent(-1.), tangent(1.)) else {
        return current;
    };
    let fit = Quad([tl, tr, br, bl]);
    let height = |p: (f32, f32)| project(p.0, p.1).1;
    let span = ink.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max)
        - ink.iter().map(|p| p.1).fold(f32::INFINITY, f32::min)
        + 2. * radius;
    let h_left = height(bl) - height(tl);
    let h_right = height(br) - height(tr);
    if h_left <= 0. || h_right <= 0. || (h_left + h_right) * 0.5 > 2. * span {
        return current;
    }

    let prior = neighbours
        .iter()
        .filter(|p| crate::split::inside(&current.0, p.x, p.y))
        .count();
    let covered = neighbours
        .iter()
        .filter(|p| crate::split::inside(&fit.0, p.x, p.y))
        .count();
    if covered >= prior
        || outside
            .iter()
            .any(|p| crate::split::inside(&fit.0, p.x, p.y))
    {
        return current;
    }
    fit
}

/// A neighbour just off the word can constrain a side to a narrow interval
/// of angles. Find four supporting lines that jointly exclude these pixels.
/// Work within the photographed sample so every proposed corner was checked.
pub(super) fn fit_between_strokes(
    hull: &[Point<f32>],
    outside: &[Point<f32>],
    sampled: Bounds,
) -> Option<Quad> {
    if hull.len() < 3 || outside.len() < 4 {
        return None;
    }
    use supporting_lines::{N, Tangents};
    let Tangents { lines, intervals } =
        Tangents::measure(hull, outside, |_, _| std::f32::consts::FRAC_1_SQRT_2)?;
    let enclosure = |selected: [usize; 4]| {
        let sides: [Line; 4] = std::array::from_fn(|i| lines[selected[i]]);
        let mut corners = [(0., 0.); 4];
        let valid = corners.iter_mut().enumerate().all(|(i, p)| {
            let a = sides[(i + 3) % 4];
            let b = sides[i];
            if a.x * b.y - a.y * b.x <= 0.01 {
                return false;
            }
            let Some((x, y)) = a.intersect(b) else {
                return false;
            };
            *p = (x, y);
            x >= sampled.l
                && x <= sampled.r
                && y >= sampled.t
                && y <= sampled.b
                && sides.iter().all(|l| l.x * x + l.y * y <= l.offset + 0.01)
        });
        if !valid {
            return None;
        }
        let [a, b, c, d] = corners;
        let area = double_area(a, b, c) + double_area(a, c, d);
        (area > 0.).then_some((Quad(corners), area))
    };
    let mut best = None;
    let mut area_limit =
        2. * (lines[0].offset + lines[180].offset) * (lines[90].offset + lines[270].offset);
    for first in 0..N {
        let mut selected = vec![first];
        // With one normal fixed, the remaining intervals lie on a line.
        // The earliest uncovered end hits the most subsequent intervals.
        let pivot = intervals.partition_point(|&(end, _)| end < first);
        for &(end, len) in intervals[pivot..].iter().chain(&intervals[..pivot]) {
            if selected.iter().all(|&i| (end + N - i) % N >= len) {
                selected.push(end);
                if selected.len() > 4 {
                    break;
                }
            }
        }
        let Ok(selected) = <[usize; 4]>::try_from(selected) else {
            continue;
        };
        if let Some((_, area)) = enclosure(selected)
            && area < area_limit
        {
            area_limit = area;
            best = Some(selected);
        }
    }

    // Stabbing an interval at its endpoint proves separation, but can
    // project a corner far out over blank paper. Rotate each tangent over
    // the interval left open by the other three, keeping the smallest crop.
    let mut selected = best?;
    loop {
        let previous = selected;
        for side in 0..4 {
            let remaining: Vec<_> = intervals
                .iter()
                .copied()
                .filter(|&(end, len)| {
                    selected
                        .iter()
                        .enumerate()
                        .all(|(j, &i)| j == side || (end + N - i) % N >= len)
                })
                .collect();
            let prev = selected[(side + 3) % 4];
            let next = selected[(side + 1) % 4];
            for step in 1..(next + N - prev) % N {
                let angle = (prev + step) % N;
                if remaining
                    .iter()
                    .any(|&(end, len)| (end + N - angle) % N >= len)
                {
                    continue;
                }
                let mut proposal = selected;
                proposal[side] = angle;
                if let Some((_, area)) = enclosure(proposal)
                    && area < area_limit
                {
                    selected = proposal;
                    area_limit = area;
                }
            }
        }
        if selected == previous {
            break;
        }
    }
    let (quad, _) = enclosure(selected)?;
    outside
        .iter()
        .all(|p| !crate::split::inside(&quad.0, p.x, p.y))
        .then_some(quad)
}

/// Adjacent cursive rows can require two upper tangents and two lower ones.
/// Enumerate four supports in angular order, keeping corners within the
/// measured word field. Cache neighbouring pixel membership per half-plane.
fn oblique_enclosure(
    mut lines: Vec<Line>,
    foreign: &[Point<f32>],
    context: Bounds,
    protected: &[Point<f32>],
    max_double_area: f32,
) -> Option<Quad> {
    lines.sort_by(|a, b| a.y.atan2(a.x).total_cmp(&b.y.atan2(b.x)));
    let n = lines.len();
    let mut vertices = vec![vec![None; n]; n];
    for (i, a) in lines.iter().enumerate() {
        for (j, b) in lines.iter().enumerate() {
            if a.x * b.y - a.y * b.x <= 0.01 {
                continue;
            }
            vertices[i][j] = a.intersect(*b).filter(|&(x, y)| {
                x >= context.l && x <= context.r && y >= context.t && y <= context.b
            });
        }
    }
    let masks: Vec<Vec<u64>> = lines
        .iter()
        .map(|line| {
            foreign
                .chunks(64)
                .map(|chunk| {
                    chunk.iter().enumerate().fold(0, |bits, (i, p)| {
                        bits | (u64::from(line.x * p.x + line.y * p.y <= line.offset) << i)
                    })
                })
                .collect()
        })
        .collect();
    let mut best = None;
    let mut least = usize::MAX;
    let mut smallest = f32::INFINITY;
    for a in 0..n {
        for b in a + 1..n {
            let Some(ab) = vertices[a][b] else {
                continue;
            };
            for c in b + 1..n {
                let Some(bc) = vertices[b][c] else {
                    continue;
                };
                for d in c + 1..n {
                    let (Some(cd), Some(da)) = (vertices[c][d], vertices[d][a]) else {
                        continue;
                    };
                    let points = [da, ab, bc, cd];
                    let area = double_area(da, ab, bc) + double_area(da, bc, cd);
                    if area <= 0.
                        || area > max_double_area + 0.01
                        || (least == 0 && area >= smallest)
                    {
                        continue;
                    }
                    // Each adjacent pair meets inside the other two supports.
                    if [a, b, c, d].iter().any(|&i| {
                        points
                            .iter()
                            .any(|&(x, y)| lines[i].x * x + lines[i].y * y > lines[i].offset + 0.01)
                    }) {
                        continue;
                    }
                    let mut count = 0;
                    for k in 0..masks[a].len() {
                        count += (masks[a][k] & masks[b][k] & masks[c][k] & masks[d][k])
                            .count_ones() as usize;
                        if count > least {
                            break;
                        }
                    }
                    if count < least || (count == least && area < smallest) {
                        if protected
                            .iter()
                            .any(|p| crate::split::inside(&points, p.x, p.y))
                        {
                            continue;
                        }
                        least = count;
                        smallest = area;
                        best = Some(Quad(points));
                    }
                }
            }
        }
    }
    let mut quad = best?;
    // Start at the top-left corner of the reading frame. Use all four
    // corners so a long slanting top edge cannot reverse the crop.
    let upright = Bounds::of(&quad).quad();
    align_corners(&mut quad, &upright);
    Some(quad)
}

pub(super) fn align_corners(quad: &mut Quad, reference: &Quad) {
    let cost = |offset: usize| {
        reference
            .0
            .iter()
            .enumerate()
            .map(|(i, &(x, y))| {
                let p = quad.0[(i + offset) % 4];
                (x - p.0).powi(2) + (y - p.1).powi(2)
            })
            .sum::<f32>()
    };
    let first = (0..4).min_by(|&i, &j| cost(i).total_cmp(&cost(j))).unwrap();
    quad.0.rotate_left(first);
}

/// Keep the four sides selected from the strong word ink. Extend a side
/// parallel to itself only for adjoining, lower-contrast stroke pixels. An
/// extension cannot take new ink from a neighbour or reach a different stroke.
pub(super) fn include_fringe(
    quad: Quad,
    fringe: &[Point<f32>],
    foreign: &[Point<f32>],
    context: Bounds,
) -> Quad {
    let mut sides = [Line {
        x: 0.,
        y: 0.,
        offset: 0.,
    }; 4];
    let mut moved = false;
    for (i, side) in sides.iter_mut().enumerate() {
        let (a, b) = (quad.0[i], quad.0[(i + 1) % 4]);
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let len = dx.hypot(dy);
        if len <= f32::EPSILON {
            return quad;
        }
        let (x, y) = (dy / len, -dx / len);
        let old = x * a.0 + y * a.1;
        // A one-pixel neighbourhood has at most this projected width.
        let reach = x.abs() + y.abs();
        let mut offset = old;
        for p in fringe {
            let edge = x * p.x + y * p.y + reach / 2.;
            if edge > old && edge <= old + reach {
                offset = offset.max(edge);
            }
        }
        moved |= offset > old;
        *side = Line { x, y, offset };
    }
    if !moved {
        return quad;
    }
    // A neighbour at the lower edge should not veto recovery at the
    // top or sides. Keep each separating face in place when the proposed
    // expansion would newly include a foreign point.
    let original_offsets =
        std::array::from_fn::<_, 4, _>(|i| sides[i].x * quad.0[i].0 + sides[i].y * quad.0[i].1);
    for p in foreign {
        if sides.iter().all(|s| s.x * p.x + s.y * p.y <= s.offset) {
            for (s, &original) in sides.iter_mut().zip(&original_offsets) {
                if s.x * p.x + s.y * p.y > original {
                    s.offset = original;
                }
            }
        }
    }
    if sides
        .iter()
        .zip(original_offsets)
        .all(|(s, old)| s.offset == old)
    {
        return quad;
    }
    let mut result = quad;
    for i in 0..4 {
        let Some((x, y)) = sides[(i + 3) % 4].intersect(sides[i]) else {
            return quad;
        };
        if x < context.l || x > context.r || y < context.t || y > context.b {
            return quad;
        }
        result.0[i] = (x, y);
    }
    if foreign.iter().any(|p| {
        crate::split::inside(&result.0, p.x, p.y) && !crate::split::inside(&quad.0, p.x, p.y)
    }) {
        return quad;
    }
    result
}

/// Interleaved cursive strokes can have overlapping convex hulls. Support
/// the top and bottom on the word's own ink, accepting a change only if the
/// complete quadrilateral retains the word and covers fewer foreign pixels.
pub(super) fn reduce_intrusion(
    ink: &[Point<f32>],
    foreign: &[Point<f32>],
    previous: &Quad,
    context: Bounds,
    clipped_pixels: usize,
    clipped_continuous_ink: usize,
) -> Option<Quad> {
    let hull = crate::detect::convex_hull(ink);
    if hull.len() < 3 {
        return None;
    }
    let guard = std::f32::consts::FRAC_1_SQRT_2;
    let left = hull.iter().map(|p| p.x).fold(f32::INFINITY, f32::min) - guard;
    let right = hull.iter().map(|p| p.x).fold(f32::NEG_INFINITY, f32::max) + guard;
    let mid = (left + right) * 0.5;
    let covered = |q: &Quad| {
        foreign
            .iter()
            .filter(|p| crate::split::inside(&q.0, p.x, p.y))
            .count()
    };
    let previous_count = covered(previous);
    let missing_owned = hull
        .iter()
        .any(|p| !crate::split::inside(&previous.0, p.x, p.y));
    if previous_count == 0 && !missing_owned {
        return None;
    }
    if missing_owned {
        // Every convex outline retaining this word contains the word's convex
        // hull. A neighbour's pixel inside that hull cannot discriminate
        // between such outlines. Keep every avoidable pixel outside the box.
        let boundary: Vec<_> = hull.iter().map(|p| (p.x, p.y)).collect();
        let avoidable: Vec<_> = foreign
            .iter()
            .copied()
            .filter(|p| !crate::split::inside(&boundary, p.x, p.y))
            .collect();
        if avoidable.len() < foreign.len() {
            if let Some(fit) = enclosing(&hull, &avoidable, context) {
                return Some(fit);
            }
        }
    }
    let slopes = std::iter::once(0.)
        .chain(
            hull.iter()
                .zip(hull.iter().cycle().skip(1))
                .filter_map(|(a, b)| {
                    let slope = (b.y - a.y) / (b.x - a.x);
                    (slope.abs() <= 1.).then_some(slope)
                }),
        )
        .collect::<Vec<f32>>();
    let side = |sign: f32| {
        let mut best = None;
        let mut score = (usize::MAX, f32::INFINITY);
        for &slope in &slopes {
            let level = hull
                .iter()
                .map(|p| sign * (p.y - slope * (p.x - mid)))
                .fold(f32::NEG_INFINITY, f32::max)
                + guard * (1. + slope.abs());
            let ends = [left, right].map(|x| sign * level + slope * (x - mid));
            if ends.iter().any(|&y| y < context.t || y > context.b) {
                continue;
            }
            let inside = foreign
                .iter()
                .filter(|p| {
                    p.x >= left && p.x <= right && sign * (p.y - slope * (p.x - mid)) <= level
                })
                .count();
            if (inside, level) < score {
                best = Some(ends);
                score = (inside, level);
            }
        }
        best
    };
    let [tl, tr] = side(-1.)?;
    let [bl, br] = side(1.)?;
    if left < context.l || right > context.r || tl >= bl || tr >= br {
        return None;
    }
    let q = Quad([(left, tl), (right, tr), (right, br), (left, bl)]);
    let next_count = covered(&q);
    // Ascenders and descenders can interleave across rows. Trade pixels at
    // that boundary only when the measured ink stays inside the word's known
    // horizontal extent. A vertical repair cannot establish new word ends.
    let previous_bounds = Bounds::of(previous);
    let same_word_extent =
        left >= previous_bounds.l - 2. * guard && right <= previous_bounds.r + 2. * guard;
    let saved = if same_word_extent {
        clipped_pixels
    } else {
        clipped_continuous_ink
    };
    let improves = next_count < previous_count.saturating_add(saved);
    (improves || (missing_owned && next_count == previous_count)).then_some(q)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_word_and_its_dot_can_share_an_upper_tangent_below_a_neighboring_stroke() {
        let old = Quad([(0., 10.), (100., 10.), (100., 35.), (0., 35.)]);
        let dot = Point::new(86., 3.);
        let neighbor = Point::new(14., 7.);
        let ink = [Point::new(5., 20.), Point::new(25., 15.), dot, Point::new(96., 28.)];
        let fit = fit_word_edge(old, 0, &ink, &[dot], 25., None, |q| {
            !crate::split::inside(&q.0, neighbor.x, neighbor.y)
        }).unwrap();
        assert!(ink.iter().all(|p| crate::split::inside(&fit.0, p.x, p.y)));
        assert_eq!(fit.0[2..], old.0[2..]);
        assert!(!crate::split::inside(&fit.0, neighbor.x, neighbor.y));
    }

    #[test]
    fn a_measured_rule_resolves_nearly_equal_fits_around_a_shared_row_boundary() {
        let old = Quad([(0., 0.), (100., 0.), (100., 25.), (0., 25.)]);
        let tip = Point::new(63., 31.);
        let ink = [Point::new(3., 23.), tip, Point::new(96., 22.), Point::new(7., 10.)];
        let clear = |q: &Quad| !crate::split::inside(&q.0, 5., 31.);
        let fit = |guide| fit_word_edge(old, 2, &ink, &[tip], 20., guide, clear).unwrap();
        let smallest = fit(None);
        let guided = fit(Some(EdgeGuide { normal: (0., 1.), half_width: 2. }));
        assert!(smallest.0[2].1 > 37.);
        assert!(guided.0[2].1 < 35., "the opposite corner projects into the next row");
        assert!(ink.iter().all(|p| crate::split::inside(&guided.0, p.x, p.y)));
        assert!(clear(&guided));
    }

    #[test]
    fn removing_paper_keeps_the_word_and_does_not_extend_any_corner() {
        let old = Quad([(5., 4.), (94., 10.), (90., 48.), (8., 40.)]);
        let ink = [Point::new(19.5, 28.5), Point::new(65.5, 14.5),
                   Point::new(78.5, 28.5), Point::new(51.5, 34.5)];
        let fit = trim_clear_strips(old, &ink).unwrap();
        assert_ne!(fit, old);
        assert!(fit.0.iter().all(|&(x, y)| crate::split::inside(&old.0, x, y)));
        for p in ink {
            for dx in [-0.5, 0.5] {
                for dy in [-0.5, 0.5] {
                    assert!(crate::split::inside(&fit.0, p.x + dx, p.y + dy));
                }
            }
        }
    }

    #[test]
    fn tangents_past_the_last_letter_are_refitted_around_the_same_strokes() {
        let ink = [
            Point::new(0., 0.), Point::new(70., 0.), Point::new(70., 6.),
            Point::new(30., 18.), Point::new(0., 9.),
        ];
        let neighbor = [Point::new(59., 22.)];
        let context = Bounds { l: -10., t: -10., r: 100., b: 40. };
        let old = Quad([(-1., -1.), (95., -1.), (30., 19.), (-1., 10.)]);
        let new = bound_word_ends(old, &ink, &neighbor, context);
        assert!(new.0.iter().all(|&(x, _)| x <= 72.));
        assert!(ink.iter().all(|p| crate::split::inside(&new.0, p.x, p.y)));
        assert!(!crate::split::inside(&new.0, neighbor[0].x, neighbor[0].y));
    }

    #[test]
    fn four_narrow_angle_intervals_leave_the_whole_word_inside() {
        let rotate = |x: f32, y: f32| {
            let (s, c) = 17_f32.to_radians().sin_cos();
            Point::new(c * x - s * y, s * x + c * y)
        };
        let hull = [
            rotate(-45., -10.),
            rotate(45., -10.),
            rotate(45., 10.),
            rotate(-45., 10.),
        ];
        let outside = [
            rotate(-46., 0.),
            rotate(46., 0.),
            rotate(0., -11.),
            rotate(0., 11.),
        ];
        let sampled = Bounds {
            l: -65.,
            t: -45.,
            r: 65.,
            b: 45.,
        };
        let q = fit_between_strokes(&hull, &outside, sampled).unwrap();
        assert!(hull.iter().all(|p| crate::split::inside(&q.0, p.x, p.y)));
        assert!(
            outside
                .iter()
                .all(|p| !crate::split::inside(&q.0, p.x, p.y))
        );
        assert!(fit_between_strokes(&hull, &outside, Bounds { l: 0., ..sampled }).is_none());
    }

    #[test]
    fn recovering_an_off_centre_tip_moves_the_near_corner_further() {
        let q = Quad([(0., 0.), (50., 0.), (50., 30.), (0., 30.)]);
        let tip = Point::new(53., 5.);
        let fitted = extend_one_end(q, &[tip], 1, 8.).unwrap();
        assert_eq!(fitted.0[0], q.0[0]);
        assert!(fitted.0[2].0 < fitted.0[1].0);
        assert_eq!(fitted.0[3], q.0[3]);
        assert!(fitted.0[1].0 > tip.x);
        assert!(crate::split::inside(&fitted.0, tip.x, tip.y));
    }

    #[test]
    fn a_neighbour_below_the_word_does_not_veto_the_right_hand_stroke() {
        let q = Bounds {
            l: 0.,
            t: 0.,
            r: 50.,
            b: 20.,
        }
        .quad();
        let tip = Point::new(54., 9.);
        let lower = Point::new(32., 24.);
        let next_word = Point::new(10., 23.);
        let result = recover_clear_sides(q, &[tip, lower], 20., &[next_word], |_| true).unwrap();
        assert!(crate::split::inside(&result.0, tip.x, tip.y));
        assert!(!crate::split::inside(&result.0, next_word.x, next_word.y));
        assert_eq!(result.0[2].1, q.0[2].1);
    }

    #[test]
    fn a_pixel_tip_can_refine_a_settled_crop_without_triggering_row_recovery() {
        let word = Bounds { l: 10., t: 10., r: 50., b: 30. }.quad();
        let tip = Point::new(21.5, 30.5);
        assert!(extend_to_strokes(word, &[tip], 20.).is_none());
        let grown = enclose_pixel_tips(word, &[tip]).unwrap();
        assert_eq!(Bounds::of(&grown).b, 32.);
        assert_eq!(grown.0[..2], word.0[..2]);
        let touching = Point::new(21.5, 29.5);
        let outlined = enclose_pixel_tips(word, &[touching]).unwrap();
        assert_eq!(Bounds::of(&outlined).b, 31.);
        assert!(enclose_pixel_tips(outlined, &[touching]).is_none());
        assert!(enclose_pixel_tips(word, &[Point::new(21.5, 27.5)]).is_none());
        assert!(enclose_pixel_tips(word, &[Point::new(21.5, 36.5)]).is_none());
    }

    #[test]
    fn a_blocked_face_can_recover_the_stroke_before_the_neighbour() {
        let q = Bounds {
            l: 0.,
            t: 0.,
            r: 50.,
            b: 20.,
        }
        .quad();
        let ink = [Point::new(32., 23.), Point::new(32., 29.)];
        let next = Point::new(15., 25.);
        let result = recover_until_neighbour(q, &ink, 20., &[next], |_| true).unwrap();
        assert!(crate::split::inside(&result.0, 32., 23.));
        assert!(!crate::split::inside(&result.0, next.x, next.y));
        assert!(!crate::split::inside(&result.0, 32., 29.));
    }

    #[test]
    fn fringe_on_a_free_side_survives_contact_on_the_opposite_side() {
        let word = Bounds {
            l: 10.,
            t: 10.,
            r: 40.,
            b: 30.,
        }
        .quad();
        let context = Bounds {
            l: 0.,
            t: 0.,
            r: 50.,
            b: 40.,
        };
        let fringe = [Point::new(15., 9.75), Point::new(19., 30.25)];
        let fit = include_fringe(word, &fringe, &[Point::new(18., 30.5)], context);
        assert!(crate::split::inside(&fit.0, 15., 9.75));
        assert!(!crate::split::inside(&fit.0, 18., 30.5));
        assert_eq!(Bounds::of(&fit).b, 30.);
    }

    #[test]
    fn an_interleaved_tip_does_not_prevent_removing_a_second_intrusion() {
        let word: Vec<_> = (10..=40)
            .flat_map(|x| (20..=30).map(move |y| Point::new(x as f32, y as f32)))
            .collect();
        let foreign = [
            Point::new(13., 24.),
            Point::new(23., 11.),
            Point::new(31., 13.),
        ];
        let context = Bounds {
            l: 0.,
            t: 0.,
            r: 50.,
            b: 45.,
        };
        let fit = separate_neighbor(context.quad(), &word, &foreign, &[], context, 45., 2).unwrap();
        assert!(word.iter().all(|p| crate::split::inside(&fit.0, p.x, p.y)));
        assert_eq!(
            foreign
                .iter()
                .filter(|p| crate::split::inside(&fit.0, p.x, p.y))
                .count(),
            1
        );
        assert!(separate_neighbor(context.quad(), &word, &foreign, &[], context, 45., 0).is_none());
    }

    #[test]
    fn four_sloping_edges_separate_ink_above_and_below_a_word() {
        let h = [(5., 45.), (35., 20.), (100., 40.), (60., 65.)].map(|(x, y)| Point::new(x, y));
        let neighbours =
            [(18., 30.), (68., 26.), (83., 56.), (32., 59.)].map(|(x, y)| Point::new(x, y));
        let context = Bounds {
            l: 0.,
            t: 10.,
            r: 105.,
            b: 75.,
        };
        let fit = enclosing_fit(&h, &neighbours, context, Some(&[])).unwrap();
        assert!(h.iter().all(|p| crate::split::inside(&fit.0, p.x, p.y)));
        assert!(
            neighbours
                .iter()
                .all(|p| !crate::split::inside(&fit.0, p.x, p.y))
        );
    }

    #[test]
    fn a_tip_inside_the_word_hull_does_not_cost_a_descender() {
        let ink = [(5., 6.), (42., 9.), (41., 20.), (8., 37.)].map(|(x, y)| Point::new(x, y));
        let neighbour = [Point::new(16., 28.), Point::new(32., 33.)];
        let context = Bounds {
            l: 0.,
            t: 0.,
            r: 50.,
            b: 45.,
        };
        let fit = enclosing_fit(&ink, &neighbour, context, Some(&[])).unwrap();
        assert!(ink.iter().all(|p| crate::split::inside(&fit.0, p.x, p.y)));
        assert!(crate::split::inside(&fit.0, 16., 28.));
        assert!(!crate::split::inside(&fit.0, 32., 33.));
    }

    #[test]
    fn an_empty_corner_can_shrink_while_all_four_tips_stay_inside() {
        let context = Bounds {
            l: -10.,
            r: 140.,
            t: -30.,
            b: 90.,
        };
        let ink = [(1., 50.), (19., 30.), (111., 40.), (42., 72.), (37., 70.)]
            .map(|(x, y)| Point::new(x, y));
        let empty_corner = Point::new(100., 0.);
        let result = compact(context.quad(), &ink, &[empty_corner], context);
        assert!(
            ink.iter()
                .all(|p| crate::split::inside(&result.0, p.x, p.y))
        );
        assert!(!crate::split::inside(
            &result.0,
            empty_corner.x,
            empty_corner.y
        ));
    }

    #[test]
    fn interleaved_tips_can_be_reduced_without_losing_word_ink() {
        let points =
            |a: &[(f32, f32)]| a.iter().map(|&(x, y)| Point::new(x, y)).collect::<Vec<_>>();
        let word = points(&[(10., 20.), (40., 22.), (35., 40.), (15., 42.)]);
        let foreign = points(&[(20., 25.), (11., 47.), (20., 46.), (30., 48.)]);
        let context = Bounds {
            l: 0.,
            t: 0.,
            r: 60.,
            b: 60.,
        };
        let fit = reduce_intrusion(&word, &foreign, &context.quad(), context, 0, 0).unwrap();
        assert!(word.iter().all(|p| crate::split::inside(&fit.0, p.x, p.y)));
        assert!(crate::split::inside(&fit.0, 20., 25.));
        assert_eq!(
            foreign
                .iter()
                .filter(|p| crate::split::inside(&fit.0, p.x, p.y))
                .count(),
            1
        );
        assert!(reduce_intrusion(&word, &foreign, &fit, context, 0, 0).is_none());
    }

    #[test]
    fn a_neighbour_inside_the_words_hull_cannot_veto_its_descender() {
        let points =
            [(10., 20.), (39., 20.), (39., 30.), (11., 47.)].map(|(x, y)| Point::new(x, y));
        let foreign = [Point::new(15., 36.), Point::new(37., 44.)];
        let context = Bounds {
            l: 0.,
            t: 0.,
            r: 50.,
            b: 60.,
        };
        let clipped = Bounds {
            l: 9.,
            t: 19.,
            r: 40.,
            b: 31.,
        }
        .quad();
        let fit = reduce_intrusion(&points, &foreign, &clipped, context, 1, 0).unwrap();
        assert!(
            points
                .iter()
                .all(|p| crate::split::inside(&fit.0, p.x, p.y))
        );
        assert!(crate::split::inside(&fit.0, 15., 36.));
        assert!(!crate::split::inside(&fit.0, 37., 44.));
    }

    #[test]
    fn inclined_ends_keep_an_ascender_and_exclude_a_nearby_descender() {
        let ink = [(30., 20.), (60., 20.), (18., 45.), (70., 45.), (46., 32.)]
            .map(|(x, y)| Point::new(x, y));
        let foreign = [Point::new(21., 24.), Point::new(27., 16.)];
        let context = Bounds {
            l: 0.,
            t: 0.,
            r: 100.,
            b: 80.,
        };
        let q = enclosing(&ink, &foreign, context).unwrap();
        assert!(ink.iter().all(|p| crate::split::inside(&q.0, p.x, p.y)));
        assert!(
            foreign
                .iter()
                .all(|p| !crate::split::inside(&q.0, p.x, p.y))
        );
        assert!(enclosing(&ink, &[Point::new(45., 31.)], context).is_none());
    }
}

/// Find a small tilt that encloses the word hull and clears the neighboring
/// stroke. Keep the corner ordering of the scan quad for the reading model.
pub(super) fn separate_neighbor(
    q: Quad,
    word: &[Point<f32>],
    foreign: &[Point<f32>],
    outside: &[Point<f32>],
    context: Bounds,
    height: f32,
    max_remaining: usize,
) -> Option<Quad> {
    if foreign.len() < 3 || word.len() < 25 {
        return None;
    }
    let hull = crate::detect::convex_hull(word);
    let lines: [Line; 4] = std::array::from_fn(|i| {
        let (x, y) = q.0[i];
        let (u, v) = q.0[(i + 1) % 4];
        let len = (v - y).hypot(u - x);
        let (a, b) = ((v - y) / len, (x - u) / len);
        Line {
            x: a,
            y: b,
            offset: a * x + b * y,
        }
    });
    let signed = |l: Line, p: Point<f32>| l.x * p.x + l.y * p.y - l.offset;
    if !foreign
        .iter()
        .any(|&p| lines.iter().all(|&l| signed(l, p) < -1.5))
    {
        return None;
    }
    let support = |a, b| {
        hull.iter()
            .map(|p| a * p.x + b * p.y)
            .fold(f32::NEG_INFINITY, f32::max)
            + 1.35
    };
    let base = lines.map(|mut line| {
        line.offset = line.offset.min(support(line.x, line.y));
        line
    });
    let mut least_remaining = max_remaining;
    let mut best = f32::INFINITY;
    let mut fitted = None;
    for (i, line) in lines.iter().enumerate() {
        for angle in -45..=45 {
            let (s, c) = (angle as f32).to_radians().sin_cos();
            let (x, y) = (c * line.x - s * line.y, s * line.x + c * line.y);
            let mut sides = base;
            sides[i] = Line {
                x,
                y,
                offset: support(x, y),
            };
            let remaining = foreign
                .iter()
                .filter(|&&p| sides.iter().all(|&l| signed(l, p) < 0.8))
                .take(least_remaining.saturating_add(1))
                .count();
            if remaining > least_remaining {
                continue;
            }
            let mut candidate = q;
            let mut displacement = 0.;
            for (j, corner) in candidate.0.iter_mut().enumerate() {
                let Some((x, y)) = sides[(j + 3) % 4].intersect(sides[j]) else {
                    displacement = f32::INFINITY;
                    break;
                };
                let p = Point::new(x, y);
                if !x.is_finite()
                    || !y.is_finite()
                    || x < context.l
                    || x > context.r
                    || y < context.t
                    || y > context.b
                    || sides.iter().any(|&l| signed(l, p) > 0.01)
                    || lines.iter().any(|&l| signed(l, p) > height * 0.28)
                {
                    displacement = f32::INFINITY;
                    break;
                }
                displacement += (x - corner.0).hypot(y - corner.1);
                *corner = (x, y);
            }
            if !displacement.is_finite()
                || (remaining == least_remaining && displacement >= best)
                || outside
                    .iter()
                    .any(|p| crate::split::inside(&candidate.0, p.x, p.y))
            {
                continue;
            }
            if hull
                .iter()
                .any(|p| !crate::split::inside(&candidate.0, p.x, p.y))
            {
                continue;
            }
            least_remaining = remaining;
            best = displacement;
            fitted = Some(candidate);
        }
    }
    fitted
}
