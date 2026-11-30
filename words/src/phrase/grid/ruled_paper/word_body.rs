//! A pen stroke can enter the empty corner of the next word's quadrilateral.
//! Identify its owner by the band of letters it connects to on either side.
use super::super::{ink_width::label_components, stroke_box};
use super::{
    Bounds, Patch, Profile, Quad, Sides, WritingFrame, handwriting::PageInk, line_directions,
    measure_ruling, strongest,
};
use image::RgbImage;
use imageproc::point::Point;

// PageInk measures contrast against the paper observed around several words.
// Use the same faint perimeter and dark core as the inward handwriting fit.
const TRACE: u8 = 6;
const CORE: u8 = 44;
type Pixel = Point<f32>;

fn sample(v: &mut [f32], quantile: f32) -> f32 {
    let rank = ((v.len() - 1) as f32 * quantile).round() as usize;
    *v.select_nth_unstable_by(rank, f32::total_cmp).1
}

struct Plane {
    origin: (u32, u32),
    width: usize,
    height: usize,
    levels: Vec<u8>,
}

impl Plane {
    fn read(
        photo: &RgbImage,
        q: Quad,
        height: f32,
        model: &PageInk,
        profiles: &[Profile],
    ) -> Option<Self> {
        let patch = Patch::new(photo, q, height)?;
        let ruling = if profiles.is_empty() {
            None
        } else {
            measure_ruling(&patch, q, height, profiles)
        };
        let levels = patch
            .ink
            .iter()
            .enumerate()
            .map(|(i, &rgb)| {
                let printed = ruling
                    .as_ref()
                    .is_some_and(|r| r.exposed_at((i % patch.w) as i32, (i / patch.w) as i32));
                if printed {
                    return 0;
                }
                let level = (160. * model.strength(rgb)).round().clamp(0., 255.) as u8;
                if level >= TRACE {
                    level
                } else {
                    u8::from(strongest(rgb) >= 38)
                }
            })
            .collect();
        Some(Self {
            origin: patch.origin,
            width: patch.w,
            height: patch.h,
            levels,
        })
    }

    fn point(&self, i: usize) -> Pixel {
        Pixel::new(
            (self.origin.0 as usize + i % self.width) as f32 + 0.5,
            (self.origin.1 as usize + i / self.width) as f32 + 0.5,
        )
    }

    fn bounds(&self) -> Bounds {
        Bounds {
            l: self.origin.0 as f32,
            t: self.origin.1 as f32,
            r: self.origin.0 as f32 + self.width as f32,
            b: self.origin.1 as f32 + self.height as f32,
        }
    }

    fn beside_core(&self, i: usize, component: usize, labels: &[usize]) -> bool {
        let (x, y) = (i % self.width, i / self.width);
        (y.saturating_sub(2)..=(y + 2).min(self.height - 1)).any(|yy| {
            (x.saturating_sub(2)..=(x + 2).min(self.width - 1)).any(|xx| {
                let j = yy * self.width + xx;
                labels[j] == component
                    && self.levels[j] >= CORE
                    && xx.abs_diff(x).pow(2) + yy.abs_diff(y).pow(2) <= 4
            })
        })
    }
}

#[derive(Clone, Copy)]
struct Axis {
    x: f32,
    y: f32,
}

impl Axis {
    fn project(self, p: Pixel) -> (f32, f32) {
        (self.x * p.x + self.y * p.y, self.x * p.y - self.y * p.x)
    }
}

struct Band {
    axis: Axis,
    ends: (f32, f32),
    slope: f32,
    range: (f32, f32),
}

impl Band {
    fn measure(plane: &Plane, sides: &Sides, axis: Axis) -> Option<Self> {
        let dark: Vec<_> = plane
            .levels
            .iter()
            .enumerate()
            .filter(|&(_, &p)| p >= CORE)
            .map(|(i, _)| plane.point(i))
            .filter(|p| sides.gap(p.x, p.y) >= 1.)
            .map(|p| axis.project(p))
            .collect();
        if dark.len() < 24 {
            return None;
        }
        let mut us: Vec<_> = dark.iter().map(|p| p.0).collect();
        let (l, r) = (sample(&mut us, 0.01), sample(&mut us, 0.99));
        if r - l < 7. {
            return None;
        }
        let mut bins: [Vec<(f32, f32)>; 12] = Default::default();
        for (u, v) in dark {
            if u >= l && u < r {
                bins[(((u - l) * 12. / (r - l)) as usize).min(11)].push((u, v));
            }
        }
        // Measure letters across the word. One tall loop must not shift
        // the entire band toward a neighboring row of handwriting.
        let bands: Vec<_> = bins
            .iter()
            .filter(|b| b.len() >= 4)
            .map(|b| {
                let (mut u, mut v): (Vec<_>, Vec<_>) = b.iter().copied().unzip();
                (
                    sample(&mut u, 0.5),
                    sample(&mut v, 0.18),
                    sample(&mut v, 0.5),
                    sample(&mut v, 0.82),
                )
            })
            .collect();
        if bands.len() < 5 {
            return None;
        }
        let mut slopes = Vec::new();
        for (i, a) in bands.iter().enumerate() {
            for b in &bands[i + 1..] {
                if b.0 - a.0 > 0.24 * (r - l) {
                    slopes.push((b.2 - a.2) / (b.0 - a.0));
                }
            }
        }
        if slopes.is_empty() {
            return None;
        }
        let slope = sample(&mut slopes, 0.5).clamp(-0.45, 0.45);
        let mut lows: Vec<_> = bands.iter().map(|b| b.1 - slope * b.0).collect();
        let mut highs: Vec<_> = bands.iter().map(|b| b.3 - slope * b.0).collect();
        let range = (sample(&mut lows, 0.5), sample(&mut highs, 0.5));
        (range.1 - range.0 >= 1.5).then_some(Self {
            axis,
            ends: (l, r),
            slope,
            range,
        })
    }

    fn contains(&self, p: Pixel) -> bool {
        let (u, v) = self.axis.project(p);
        (self.ends.0..=self.ends.1).contains(&u)
            && (self.range.0..=self.range.1).contains(&(v - self.slope * u))
    }

    /// When the original crop and every required pen pixel are on one
    /// side of a neighboring writing band, the space between its letters
    /// cannot justify a crop corner crossing that band.
    fn clear_boundary(&self, q: Quad, ink: &[Pixel]) -> Option<(f32, f32, f32)> {
        let (l, r) = ink
            .iter()
            .map(|p| self.axis.project(*p).0)
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(l, r), u| {
                (l.min(u), r.max(u))
            });
        if r < self.ends.0 || l > self.ends.1 {
            return None;
        }
        let a = -self.axis.y - self.slope * self.axis.x;
        let b = self.axis.x - self.slope * self.axis.y;
        let radius = 0.5 * (a.abs() + b.abs());
        [(a, b, self.range.0), (-a, -b, -self.range.1)]
            .into_iter()
            .find_map(|(x, y, c)| {
                let original =
                    q.0.iter()
                        .map(|&(u, v)| x * u + y * v)
                        .fold(f32::NEG_INFINITY, f32::max);
                let end = ink
                    .iter()
                    .map(|p| x * p.x + y * p.y)
                    .fold(f32::NEG_INFINITY, f32::max)
                    + radius;
                let peer = c - radius;
                let gap = peer - end.max(original);
                // The band was measured at pixel centers. Leave a source
                // pixel between a new corner and those centers when there
                // is room. In a narrower gap, split the clear paper.
                (gap > 0.).then(|| (x, y, peer - radius.min(0.5 * gap)))
            })
    }

    fn writing_axis(&self) -> Axis {
        let length = self.slope.hypot(1.);
        Axis {
            x: (self.axis.x - self.slope * self.axis.y) / length,
            y: (self.axis.y + self.slope * self.axis.x) / length,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Support {
    word: usize,
    peer: usize,
    shared: usize,
    beyond: bool,
}

impl Support {
    fn word(self) -> bool {
        !self.beyond && self.word >= 12 && self.peer == 0 && self.shared < 12
    }
    fn peer(self) -> bool {
        self.peer >= 12 && self.word == 0 && self.shared < 12
    }
}

struct Exit {
    sides: u8,
    depth: f32,
    dark_depth: f32,
    dark_count: usize,
    along: (f32, f32),
    near_core: bool,
}

impl Default for Exit {
    fn default() -> Self {
        Self {
            sides: 0,
            depth: 0.,
            dark_depth: 0.,
            dark_count: 0,
            along: (f32::INFINITY, f32::NEG_INFINITY),
            near_core: true,
        }
    }
}

impl Exit {
    fn edge(&self, height: f32) -> Option<usize> {
        if self.sides.count_ones() != 1 || self.depth > height {
            return None;
        }
        let edge = self.sides.trailing_zeros() as usize;
        let width = self.along.1 - self.along.0;
        let observed = if self.depth <= 2. {
            self.near_core && width <= (0.16 * height).max(12.)
        } else {
            // A printed rule joined to a letter can extend a long way sideways.
            // An ascender or descender exits across the face and has dark ink
            // along that excursion. The smaller fit also handles word ends.
            edge % 2 == 0
                && width <= 2.5 * self.depth + 3.
                && self.dark_count >= 3
                && self.dark_depth >= 0.55 * self.depth
        };
        observed.then_some(edge)
    }
}

struct Field {
    sides: Sides,
    bounds: Bounds,
    band: Option<Band>,
    plane: Option<Plane>,
}

fn fit(
    plane: &Plane,
    q: Quad,
    index: usize,
    fields: &[Field],
    height: f32,
    permits: impl Fn(Quad) -> bool,
) -> Option<Quad> {
    let field = &fields[index];
    let band = field.band.as_ref()?;
    let edges = &field.sides;
    let region = plane.bounds();
    let peers: Vec<_> = fields
        .iter()
        .enumerate()
        .filter(|(j, peer)| index != *j && region.overlap(peer.bounds))
        .map(|(_, p)| p)
        .collect();
    let mut mask: Vec<Vec<_>> = plane
        .levels
        .chunks_exact(plane.width)
        .map(|row| row.iter().map(|&v| v >= TRACE).collect())
        .collect();
    let components = label_components(&mask);
    let mut support = vec![Support::default(); components.sizes.len()];
    for (v, b) in support.iter_mut().zip(&components.bounds) {
        v.beyond = b[0] == 0 || b[1] == 0 || b[2] == plane.width || b[3] == plane.height;
    }
    for (i, (&id, &level)) in components
        .ids
        .iter()
        .zip(&plane.levels)
        .enumerate()
        .filter(|(_, (id, _))| **id != 0)
    {
        let p = plane.point(i);
        let gap = edges.gap(p.x, p.y);
        let votes = &mut support[id];
        votes.beyond |= gap < -1.35 * height;
        if level < CORE {
            continue;
        }
        let word = gap >= 0. && band.contains(p);
        let other = peers.iter().any(|peer| {
            let d = peer.sides.gap(p.x, p.y);
            peer.band
                .as_ref()
                .map_or(d >= 2., |b| d >= 0. && b.contains(p))
        });
        match (word, other) {
            (true, true) => votes.shared += 1,
            (true, false) => votes.word += 1,
            (false, true) => votes.peer += 1,
            _ => {}
        }
    }
    let mut any_exit = false;
    for (i, flag) in mask.iter_mut().flatten().enumerate() {
        let p = plane.point(i);
        *flag = support[components.ids[i]].word() && edges.gap(p.x, p.y) < 0.;
        any_exit |= *flag;
    }
    if !any_exit {
        return None;
    }
    // Two disconnected exits of one cursive word can meet quite different
    // things outside the crop. Measure each connected protrusion on its own.
    let outside = label_components(&mask);
    let mut exits: Vec<_> = outside.sizes.iter().map(|_| Exit::default()).collect();
    for (i, &id) in outside.ids.iter().enumerate().filter(|(_, id)| **id != 0) {
        let p = plane.point(i);
        let exit = &mut exits[id];
        for (k, &(a, b, c)) in edges.0.iter().enumerate() {
            let depth = -(a * p.x + b * p.y + c);
            if depth <= 0. {
                continue;
            }
            exit.sides |= 1 << k;
            exit.depth = exit.depth.max(depth);
            let along = b * p.x - a * p.y;
            exit.along = (exit.along.0.min(along), exit.along.1.max(along));
            if plane.levels[i] >= CORE {
                exit.dark_depth = exit.dark_depth.max(depth);
                exit.dark_count += 1;
            }
        }
        if exit.near_core && plane.levels[i] < CORE {
            exit.near_core = plane.beside_core(i, components.ids[i], &components.ids);
        }
    }
    let accepted: Vec<_> = exits.iter().map(|v| v.edge(height)).collect();
    if !accepted.iter().any(Option::is_some) {
        return None;
    }
    let mut protect = Vec::new();
    let mut owned = Vec::new();
    let mut foreign = Vec::new();
    let mut tips: [Vec<Pixel>; 4] = Default::default();
    for (i, &level) in plane.levels.iter().enumerate().filter(|(_, v)| **v != 0) {
        let p = plane.point(i);
        let anchor = support[components.ids[i]];
        if let Some(side) = accepted[outside.ids[i]] {
            tips[side].push(p);
            owned.push(p);
        } else if edges.gap(p.x, p.y) >= 0. {
            if !anchor.peer() {
                protect.push(p);
            }
            if anchor.word() {
                owned.push(p);
            }
        } else if level >= TRACE {
            foreign.push(p);
        }
    }
    let hull = crate::detect::convex_hull(&owned);
    if hull.len() < 3 || protect.len() < 24 {
        return None;
    }
    let hull_xy: Vec<_> = hull.iter().map(|p| (p.x, p.y)).collect();
    // Only independently owned handwriting can demonstrate unavoidable
    // overlap. An old paper corner is not evidence that a neighbor belongs.
    foreign.retain(|p| !crate::split::inside(&hull_xy, p.x, p.y));
    let interior = crate::detect::convex_hull(&protect);
    let complete = crate::detect::convex_hull(
        &interior
            .iter()
            .copied()
            .chain(tips.iter().flatten().copied())
            .collect::<Vec<_>>(),
    );
    let boundaries: Vec<_> = peers
        .iter()
        .filter_map(|peer| peer.band.as_ref()?.clear_boundary(q, &complete))
        .collect();
    let in_field = |x: f32, y: f32| {
        x >= region.l
            && x <= region.r
            && y >= region.t
            && y <= region.b
            && boundaries.iter().all(|&(a, b, c)| a * x + b * y <= c)
    };
    let mut retained = interior.clone();
    let mut result = q;
    let mut blocked_large = false;
    for side in [0, 2, 1, 3] {
        let extra = &tips[side];
        if extra.is_empty() {
            continue;
        }
        let (a, b, c) = edges.0[side];
        let depth = extra
            .iter()
            .map(|p| -(a * p.x + b * p.y + c))
            .fold(0., f32::max);
        let clear = |shape: &Quad| {
            permits(*shape)
                && shape.0.iter().all(|&(x, y)| in_field(x, y))
                && Sides::new(*shape)
                    .is_some_and(|s| retained.iter().all(|p| s.gap(p.x, p.y) >= -0.001))
                && !foreign
                    .iter()
                    .any(|p| crate::split::inside(&shape.0, p.x, p.y))
        };
        let next = if depth <= 2. {
            stroke_box::enclose_measured_sides(result, extra, 2.01, 1 << side).filter(clear)
        } else {
            let mut keep = retained.clone();
            keep.extend_from_slice(extra);
            // The opposite corner may move inward across paper. Bound
            // outward reach by the outermost observed pen, on either end.
            stroke_box::fit_word_edge(result, side, &keep, extra, 2. * height, None, |shape| {
                shape
                    .0
                    .iter()
                    .all(|&(x, y)| edges.gap(x, y) >= -depth - (0.15 * height).max(3.))
                    && clear(shape)
            })
        };
        if let Some(next) = next {
            retained.extend_from_slice(extra);
            retained = crate::detect::convex_hull(&retained);
            result = next;
        } else {
            blocked_large |= depth > 2.;
        }
    }
    if blocked_large {
        // All four sides may need to turn when a descender falls between two
        // ascenders. Measure empty corners along the target word's own slope.
        let axis = band.writing_axis();
        let bounds = complete.iter().map(|p| axis.project(*p)).fold(
            [
                f32::INFINITY,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
            ],
            |b, (x, y)| [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)],
        );
        let overhang = |p: Pixel| {
            let (x, y) = axis.project(p);
            (
                (bounds[0] - x).max(x - bounds[2]).max(0.),
                (bounds[1] - y).max(y - bounds[3]).max(0.),
            )
        };
        let limit = (bounds[3] - bounds[1]) * 0.5;
        // A descender sometimes needs a different slope on all four sides.
        // Allow the opposite edge to pivot, but limit the added clear paper
        // there to the measured height of the word's main band of letters.
        let band_height = (band.range.1 - band.range.0) / band.slope.hypot(1.);
        let (top, bottom) =
            q.0.iter()
                .fold((bounds[1], bounds[3]), |(lo, hi), &(x, y)| {
                    let (_, v) = axis.project(Pixel::new(x, y));
                    (lo.min(v), hi.max(v))
                });
        foreign.retain(|p| {
            let (along, across) = overhang(*p);
            along.max(across) <= limit
        });
        if let Some(mut joint) = stroke_box::fit_in_writing_field(&complete, &foreign, |x, y| {
            let point = Pixel::new(x, y);
            let (along, across) = overhang(point);
            let paper = along.max(across);
            let (_, v) = axis.project(point);
            (in_field(x, y)
                && paper <= limit
                && v >= top - band_height
                && v <= bottom + band_height)
                .then_some(paper)
        }) {
            stroke_box::align_corners(&mut joint, &q);
            if permits(joint) {
                return Some(joint);
            }
        }
    }
    (result != q).then_some(result)
}

pub(in crate::phrase) fn recover(
    photo: &RgbImage,
    writing: WritingFrame,
    words: &[Quad],
    permits: impl Fn(usize, Quad) -> bool,
) -> Vec<Quad> {
    let Some(height) = super::word_height(writing, words) else {
        return words.to_vec();
    };
    let Some(model) = PageInk::measure(photo, words, height) else {
        return words.to_vec();
    };
    let angle = writing.angle_or(0.);
    let profiles: Vec<_> = line_directions(photo, words, height, angle)
        .into_iter()
        .map(|(v, _)| Profile::new(v, height))
        .collect();
    let (y, x) = (-angle.to_radians()).sin_cos();
    let read = |i: usize| Plane::read(photo, words[i], height, &model, &profiles);
    let mut remaining = 8 * crate::read_budget::MAX_READ_PIXELS as usize;
    let mut fields = Vec::with_capacity(words.len());
    for (i, &q) in words.iter().enumerate() {
        let Some(sides) = Sides::new(q) else {
            return words.to_vec();
        };
        let measured = model.reliable(i).then(|| read(i)).flatten();
        let band = measured
            .as_ref()
            .and_then(|p| Band::measure(p, &sides, Axis { x, y }));
        // On unusually large photos retain only the bands. Individual
        // pixel planes can be regenerated with exactly the same calibration.
        let plane = measured.filter(|p| band.is_some() && p.levels.len() <= remaining);
        remaining -= plane.as_ref().map_or(0, |p| p.levels.len());
        fields.push(Field {
            sides,
            bounds: Bounds::of(&q),
            band,
            plane,
        });
    }
    words
        .iter()
        .enumerate()
        .map(|(i, &q)| {
            if fields[i].band.is_none() {
                return q;
            }
            let measured;
            let plane = if let Some(p) = fields[i].plane.as_ref() {
                p
            } else {
                measured = read(i);
                let Some(p) = measured.as_ref() else {
                    return q;
                };
                p
            };
            fit(plane, q, i, &fields, height, |candidate| {
                permits(i, candidate)
            })
            .unwrap_or(q)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_separate_writing_band_preserves_the_gap_between_its_letters() {
        let neighbor = Band {
            axis: Axis { x: 1., y: 0. },
            ends: (20., 80.),
            slope: 0.,
            range: (50., 62.),
        };
        let original = Quad([(15., 10.), (75., 10.), (75., 40.), (15., 40.)]);
        let letter = [Pixel::new(25.5, 30.5), Pixel::new(45.5, 47.5)];
        let (nx, ny, limit) = neighbor.clear_boundary(original, &letter).unwrap();
        assert_eq!((nx, ny), (0., 1.));
        assert_eq!(limit, 49.);
        // As the two strokes approach, reserve only half the bare paper.
        let close = [Pixel::new(25.5, 30.5), Pixel::new(45.5, 48.5)];
        assert_eq!(neighbor.clear_boundary(original, &close).unwrap().2, 49.25);
        // A complete stroke actually crossing that band needs the per-pixel fit.
        let crossing = [Pixel::new(25.5, 30.5), Pixel::new(45.5, 51.5)];
        assert!(neighbor.clear_boundary(original, &crossing).is_none());
    }

    #[test]
    fn a_letter_can_cross_into_clear_paper_in_a_neighboring_word_box() {
        let rect = |l, t, r, b| Quad([(l, t), (r, t), (r, b), (l, b)]);
        let words = [rect(14., 10., 135., 45.), rect(34., 49., 145., 91.)];
        for connected in [false, true] {
            let mut plane = Plane {
                origin: (0, 0),
                width: 170,
                height: 106,
                levels: vec![0; 170 * 106],
            };
            for y in 0..plane.height {
                for x in 0..plane.width {
                    let letters = (22..130).contains(&x) && (22..30).contains(&y);
                    let descender = (44..48).contains(&x) && (22..62).contains(&y);
                    let next = (68..130).contains(&x) && (71..79).contains(&y);
                    let bridge = connected
                        && (((44..83).contains(&x) && (59..62).contains(&y))
                            || ((80..83).contains(&x) && (59..73).contains(&y)));
                    if letters || descender || next || bridge {
                        plane.levels[y * plane.width + x] = 150;
                    }
                }
            }
            let fields: Vec<_> = words
                .iter()
                .map(|&q| {
                    let sides = Sides::new(q).unwrap();
                    let band = Band::measure(&plane, &sides, Axis { x: 1., y: 0. });
                    assert!(band.is_some());
                    Field {
                        sides,
                        bounds: Bounds::of(&q),
                        band,
                        plane: None,
                    }
                })
                .collect();
            let result = fit(&plane, words[0], 0, &fields, 45., |_| true).unwrap_or(words[0]);
            let edges = Sides::new(result).unwrap();
            if connected {
                assert_eq!(result, words[0]);
            } else {
                assert!(edges.gap(46.5, 61.5) > 0.5);
                assert!(edges.gap(80.5, 71.5) < 0.);
                assert!(edges.gap(128.5, 28.5) > 0.);
            }
        }
    }
}
