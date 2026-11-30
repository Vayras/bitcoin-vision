//! Fit supporting lines to the word's ink when its detector-aligned sides
//! cannot separate an ascender from the preceding word's descender.
use super::{Bounds, Quad};
use imageproc::point::Point;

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

fn double_area(a: (f32, f32), b: (f32, f32), c: (f32, f32)) -> f32 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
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
