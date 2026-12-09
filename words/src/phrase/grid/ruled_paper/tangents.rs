//! Supporting lines touch measured ink at any point along the word. The old
//! corners can both be on bare paper, particularly beside a single tall letter.
use super::{Quad, Sides, handwriting::Sites, paper_margin::twice_area};
use imageproc::point::Point;

type XY = (f32, f32);

struct Axes {
    origin: XY,
    along: XY,
}

impl Axes {
    fn of(q: Quad) -> Option<Self> {
        let [a, b, c, d] = q.0;
        let (x, y) = (b.0 - a.0 + c.0 - d.0, b.1 - a.1 + c.1 - d.1);
        let length = x.hypot(y);
        if length < 1. {
            return None;
        }
        Some(Self {
            origin: (
                (a.0 + b.0 + c.0 + d.0) * 0.25,
                (a.1 + b.1 + c.1 + d.1) * 0.25,
            ),
            along: (x / length, y / length),
        })
    }

    fn project(&self, (x, y): XY) -> XY {
        let (u, v) = self.along;
        let (x, y) = (x - self.origin.0, y - self.origin.1);
        (u * x + v * y, u * y - v * x)
    }

}

/// Fit the settled word using each pen pixel's clearance in its reader crop.
pub(super) fn fit_corners(q: Quad, ink: &Sites, height: f32, reach: f32) -> Option<Quad> {
    use super::super::stroke_box;

    let prior = Sides::new(q)?;
    let frame = Axes::of(q)?;
    let target: Vec<_> = ink
        .target
        .iter()
        .map(|p| (*p, prior.gap(p.x, p.y).min(2.)))
        .collect();
    let inside: Vec<_> = target
        .iter()
        .filter_map(|&(p, d)| (d >= 0.).then_some(p))
        .collect();
    let hull = crate::detect::convex_hull(&inside);
    if hull.len() < 3 {
        return None;
    }
    // Measure corner overhang against the visible outline and its antialiased
    // fringe. All target samples, including ones meeting an edge, constrain
    // the supporting lines individually.
    let fringe: Vec<_> = hull
        .iter()
        .flat_map(|p| {
            [(-1.5, -1.5), (1.5, -1.5), (1.5, 1.5), (-1.5, 1.5)]
                .map(|(x, y)| Point::new(p.x + x, p.y + y))
        })
        .collect();
    let padded = crate::detect::convex_hull(&fringe)
        .into_iter()
        .map(|p| (p.x, p.y))
        .collect();
    let visible: Vec<_> = prior
        .clip(padded)
        .into_iter()
        .map(|(x, y)| Point::new(x, y))
        .collect();
    let (left, right) =
        q.0.iter()
            .map(|&p| frame.project(p).0)
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(l, r), x| {
                (l.min(x), r.max(x))
            });
    let outside: Vec<_> = ink
        .outside
        .iter()
        .filter_map(|p| {
            let d = prior.gap(p.x, p.y);
            (d >= -reach - 1.).then_some((*p, d.max(-0.5)))
        })
        .collect();
    let fit = stroke_box::fit_near_ink(&visible, q, height, &target, &outside, |x, y| {
        let u = frame.project((x, y)).0;
        x >= ink.sampled.l
            && x <= ink.sampled.r
            && y >= ink.sampled.t
            && y <= ink.sampled.b
            && u >= left - 0.005
            && u <= right + 0.005
            && prior.gap(x, y) >= -reach - 0.001
    })?;
    let area = twice_area(q);
    let next = twice_area(fit);
    if !(next < area * 0.925 && area - next >= 44.) {
        return None;
    }
    let edges = Sides::new(fit)?;
    let preserves_pen = target
        .iter()
        .all(|(p, d)| edges.gap(p.x, p.y) >= *d - 0.015);
    let clear_of_other_ink = ink
        .outside
        .iter()
        .all(|p| edges.gap(p.x, p.y) <= prior.gap(p.x, p.y).max(-0.5) + 0.006);
    (preserves_pen && clear_of_other_ink).then_some(fit)
}

#[cfg(test)]
mod tests {
    use super::super::Bounds;
    use super::*;

    fn rect(l: f32, t: f32, r: f32, b: f32) -> Quad {
        Quad([(l, t), (r, t), (r, b), (l, b)])
    }

    #[test]
    fn a_long_first_descender_can_keep_its_tip_without_a_strip_under_the_last_letter() {
        let q = Quad([(20., 31.), (211., 7.), (211., 116.), (20., 116.)]);
        let mut ink = Sites {
            target: [
                (23., 50.),
                (27., 48.),
                (23.5, 83.5),
                (26.5, 110.5),
                (29., 111.),
                (86., 85.),
                (140.5, 81.5),
                (150.5, 27.5),
                (153.5, 27.5),
                (160., 80.),
                (187., 78.),
                (192., 63.),
                (207.5, 85.5),
            ]
            .map(|(x, y)| Point::new(x, y))
            .to_vec(),
            outside: Vec::new(),
            sampled: Bounds::of(&rect(0., 0., 240., 140.)),
        };
        let fitted = fit_corners(q, &ink, 80., 12.).unwrap();
        let inner = Sides::new(fitted).unwrap();
        let prior = Sides::new(q).unwrap();
        assert!(ink.target.iter().all(|p| inner.gap(p.x, p.y) >= 1.98));
        assert!(inner.gap(183.5, 103.5) < -5.);
        // The new right corner is allowed to land on clear paper. If pen
        // from the next word occupies that same spot, it must stay outside.
        let entered = (0..140)
            .flat_map(|y| (210..220).map(move |x| Point::new(x as f32 + 0.5, y as f32 + 0.5)))
            .find(|p| prior.gap(p.x, p.y) < -0.5 && inner.gap(p.x, p.y) > 0.1)
            .expect("the free pivot reaches the paper beside the last letter");
        ink.outside.push(entered);
        let other_fit =
            fit_corners(q, &ink, 80., 12.).expect("a different pivot clears the neighboring pen");
        let other_edges = Sides::new(other_fit).unwrap();
        assert!(other_edges.gap(entered.x, entered.y) <= -0.49);
        assert!(ink.target.iter().all(|p| other_edges.gap(p.x, p.y) >= 1.98));
        assert!(other_edges.gap(183.5, 103.5) < -5.);
    }

}
