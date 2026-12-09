//! A convex word outline has one supporting line in each sampled direction.
//! Each bit of neighboring pen rules out gaps between successive directions.
use super::{Line, Quad};
use imageproc::point::Point;

pub(super) const N: usize = 360;

pub(super) struct Tangents {
    pub(super) lines: [Line; N],
    // (last separating direction, number of consecutive separating directions)
    pub(super) intervals: Vec<(usize, usize)>,
}

/// A sample is excluded if any chosen line separates it from the word.
/// Each entry describes a consecutive interval of directions that does so.
fn maximum_step(i: usize, n: usize, intervals: &[(usize, usize)]) -> usize {
    intervals
        .iter()
        .filter_map(|&(end, length)| {
            let step = (end + n - i) % n;
            (step >= length).then_some(step)
        })
        .min()
        .unwrap_or(n)
}

impl Tangents {
    pub(super) fn measure(
        hull: &[Point<f32>],
        outside: &[Point<f32>],
        pixel_support: impl Fn(f32, f32) -> f32,
    ) -> Option<Self> {
        let lines = std::array::from_fn(|degree| {
            let (y, x) = (degree as f32).to_radians().sin_cos();
            let offset = hull
                .iter()
                .map(|p| x * p.x + y * p.y)
                .fold(f32::NEG_INFINITY, f32::max)
                + pixel_support(x, y);
            Line { x, y, offset }
        });
        let mut shortest = [N; N];
        for p in outside {
            let separates = |l: &Line| l.x * p.x + l.y * p.y > l.offset + 0.001;
            let mut previous = separates(&lines[N - 1]);
            let mut end = None;
            let mut length = 0;
            for (i, l) in lines.iter().enumerate() {
                let separated = separates(l);
                if previous && !separated {
                    end = Some((i + N - 1) % N);
                }
                length += usize::from(separated);
                previous = separated;
            }
            let end = end?;
            shortest[end] = shortest[end].min(length);
        }
        // For intervals ending together, hitting the shortest hits all of them.
        let intervals = shortest
            .into_iter()
            .enumerate()
            .filter(|&(_, len)| len < N)
            .collect();
        Some(Self { lines, intervals })
    }
}

struct Corner {
    next: usize,
    paper: f32,
    twice_area: f32,
}

/// Choose four supports that enclose every target pixel and exclude every
/// outside pixel. Minimize the greatest corner overhang first, then the area.
/// The caller measures the overhang in the word's own writing direction and
/// can exclude corners in the body of the neighboring word.
pub(in crate::phrase::grid) fn fit_in_writing_field(
    hull: &[Point<f32>],
    outside: &[Point<f32>],
    paper_at: impl Fn(f32, f32) -> Option<f32>,
) -> Option<Quad> {
    let origin = *hull.first()?;
    let local = |p: &Point<f32>| Point::new(p.x - origin.x, p.y - origin.y);
    let target: Vec<_> = hull.iter().map(local).collect();
    let others: Vec<_> = outside.iter().map(local).collect();
    let Tangents { lines, intervals } =
        Tangents::measure(&target, &others, |x, y| 0.5 * (x.abs() + y.abs()))?;
    let corners: [Vec<Corner>; N] = std::array::from_fn(|i| {
        // If a whole separating interval is strictly between two chosen
        // directions, none of the four sides can exclude that pixel.
        let max_step = maximum_step(i, N, &intervals).min(N / 2 - 1);
        let a = lines[i];
        (1..=max_step)
            .filter_map(|step| {
                let next = (i + step) % N;
                let b = lines[next];
                let (x, y) = a.intersect(b)?;
                let paper = paper_at(x + origin.x, y + origin.y)?;
                // On each side, twice the triangle area is its support distance
                // times its oriented length. Each endpoint contributes once on
                // each of its two sides, so corner costs add around the word.
                let twice_area = a.offset * (a.x * y - a.y * x) - b.offset * (b.x * y - b.y * x);
                Some(Corner {
                    next,
                    paper,
                    twice_area,
                })
            })
            .collect()
    });
    best_four(&lines, &corners, origin)
}

fn best_four(lines: &[Line], corners: &[Vec<Corner>], origin: Point<f32>) -> Option<Quad> {
    let n = lines.len();
    // Opposite sides split a quadrilateral into two chains of two corners.
    // Each turn is less than 180 degrees. A chain in one direction and a
    // chain back therefore encircle the ink exactly once.
    let mut least = vec![f32::INFINITY; n * n];
    for (i, links) in corners.iter().enumerate() {
        for a in links {
            for b in &corners[a.next] {
                let entry = &mut least[i * n + b.next];
                *entry = entry.min(a.paper.max(b.paper));
            }
        }
    }
    let mut limit = f32::INFINITY;
    for i in 0..n {
        for k in i + 1..n {
            limit = limit.min(least[i * n + k].max(least[k * n + i]));
        }
    }
    if !limit.is_finite() {
        return None;
    }

    least.fill(f32::INFINITY);
    let mut middle = vec![0usize; n * n];
    for (i, links) in corners.iter().enumerate() {
        for a in links.iter().filter(|c| c.paper <= limit + 0.001) {
            for b in corners[a.next].iter().filter(|c| c.paper <= limit + 0.001) {
                let index = i * n + b.next;
                let cost = a.twice_area + b.twice_area;
                if cost < least[index] {
                    least[index] = cost;
                    middle[index] = a.next;
                }
            }
        }
    }
    let mut area = f32::INFINITY;
    let mut selected = None;
    for i in 0..n {
        for k in i + 1..n {
            let total = least[i * n + k] + least[k * n + i];
            if total < area {
                area = total;
                selected = Some([i, middle[i * n + k], k, middle[k * n + i]]);
            }
        }
    }
    let chosen = selected?;
    let mut result = [(0., 0.); 4];
    for (i, p) in result.iter_mut().enumerate() {
        let (x, y) = lines[chosen[(i + 3) % 4]].intersect(lines[chosen[i]])?;
        *p = (x + origin.x, y + origin.y);
    }
    Some(Quad(result))
}

/// Minimize the farthest distance from a box corner to the actual outline of
/// the ink. A corner opposite a descender can sit far from any letter even
/// when it is inside the writing width and height.
pub(in crate::phrase::grid) fn fit_near_ink(
    ink: &[Point<f32>],
    previous: Quad,
    height: f32,
    target: &[(Point<f32>, f32)],
    outside: &[(Point<f32>, f32)],
    paper_at: impl Fn(f32, f32) -> bool,
) -> Option<Quad> {
    let origin = *ink.first()?;
    let local = |x, y| (x - origin.x, y - origin.y);
    let outline: Vec<_> = ink.iter().map(|p| local(p.x, p.y)).collect();
    let old = previous.0.map(|(x, y)| local(x, y));
    let edges: Vec<_> = outline
        .iter()
        .zip(outline.iter().cycle().skip(1))
        .filter_map(|(&(x, y), &(u, v))| {
            let (dx, dy) = (u - x, v - y);
            let length = dx * dx + dy * dy;
            (length > 0.0001).then(|| (x, y, dx, dy, 1. / length))
        })
        .collect();
    if edges.len() < 3 {
        return None;
    }
    let distance_squared = |x, y| {
        edges
            .iter()
            .map(|&(a, b, dx, dy, inverse)| {
                let t: f32 = ((x - a) * dx + (y - b) * dy) * inverse;
                let (u, v) = (x - a - t.clamp(0., 1.) * dx, y - b - t.clamp(0., 1.) * dy);
                u * u + v * v
            })
            .fold(f32::INFINITY, f32::min)
    };
    let furthest = old
        .iter()
        .map(|&(x, y)| distance_squared(x, y))
        .fold(0., f32::max);
    if furthest < (height * 0.16).max(5.).powi(2) {
        return None;
    }
    let mut angles: Vec<_> = (0..360)
        .step_by(5)
        .map(|i| (i as f32).to_radians())
        .collect();
    // Preserve exact directions of the old edges and the photographed hull
    // between sampled angles, especially on shallow perspective slopes.
    for poly in [&old[..], &outline] {
        for (&(x, y), &(u, v)) in poly.iter().zip(poly.iter().cycle().skip(1)) {
            let (dx, dy) = (u - x, v - y);
            if dx.abs() + dy.abs() > 0.01 {
                angles.push((-dx).atan2(dy).rem_euclid(std::f32::consts::TAU));
            }
        }
    }
    angles.sort_unstable_by(f32::total_cmp);
    angles.dedup_by(|a, b| (*a - *b).abs() < 0.0001);
    let lines: Vec<_> = angles
        .into_iter()
        .map(|angle| {
            let (y, x) = angle.sin_cos();
            let offset = target
                .iter()
                .map(|&(point, clearance)| {
                    let (a, b) = local(point.x, point.y);
                    x * a + y * b + clearance
                })
                .fold(f32::NEG_INFINITY, f32::max);
            Line { x, y, offset }
        })
        .collect();
    let n = lines.len();
    let mut shortest = vec![n; n];
    for &(point, limit) in outside {
        let (x, y) = local(point.x, point.y);
        let separates = |line: &Line| line.x * x + line.y * y >= line.offset - limit - 0.002;
        let mut previous = separates(&lines[n - 1]);
        let mut end = 0;
        let mut runs = 0;
        let mut length = 0;
        for (i, line) in lines.iter().enumerate() {
            let apart = separates(line);
            if previous && !apart {
                end = (i + n - 1) % n;
                runs += 1;
            }
            length += usize::from(apart);
            previous = apart;
        }
        if length == 0 {
            return None;
        }
        // A sample with several separating intervals may use any of them.
        // The final pixel check enforces its clearance on the selected box.
        if runs == 1 {
            shortest[end] = shortest[end].min(length);
        }
    }
    let intervals: Vec<_> = shortest
        .into_iter()
        .enumerate()
        .filter(|&(_, len)| len < n)
        .collect();
    let corners: Vec<_> = lines
        .iter()
        .enumerate()
        .map(|(i, &a)| {
            let max_step = maximum_step(i, n, &intervals);
            lines
                .iter()
                .enumerate()
                .filter_map(|(next, &b)| {
                    if (next + n - i) % n > max_step || a.x * b.y - a.y * b.x <= 0.01 {
                        return None;
                    }
                    let (x, y) = a.intersect(b)?;
                    if !paper_at(x + origin.x, y + origin.y) {
                        return None;
                    }
                    let paper = distance_squared(x, y);
                    // Require a visible reduction in the worst empty corner. An already
                    // close-fitting word should keep the samples its reader knows.
                    (paper <= furthest * 0.75f32.powi(2)).then_some(Corner {
                        next,
                        paper,
                        twice_area: a.offset * (a.x * y - a.y * x) - b.offset * (b.x * y - b.y * x),
                    })
                })
                .collect()
        })
        .collect();
    let mut fit = best_four(&lines, &corners, origin)?;
    super::align_corners(&mut fit, &previous);
    Some(fit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clear_corner_does_not_need_an_obstacle_to_supply_its_side() {
        let ink = [(10., 10.), (40., 10.), (40., 20.), (10., 20.)].map(|(x, y)| Point::new(x, y));
        let adjacent = [Point::new(42., 15.)];
        let mut fit = fit_in_writing_field(&ink, &adjacent, |x, y| {
            Some((10. - x).max(x - 40.).max(10. - y).max(y - 20.).max(0.))
        })
        .unwrap();
        let expected = Quad([(9.5, 9.5), (40.5, 9.5), (40.5, 20.5), (9.5, 20.5)]);
        super::super::align_corners(&mut fit, &expected);
        for ((x, y), (ex, ey)) in fit.0.into_iter().zip(expected.0) {
            assert!((x - ex).abs() < 0.002 && (y - ey).abs() < 0.002, "{fit:?}");
        }
        assert!(fit_in_writing_field(&ink, &[Point::new(26., 15.)], |_, _| Some(0.)).is_none());
    }
}
