//! One computational writing frame for a uniformly written page.
//!
//! Geometry establishes an axis, not upright polarity. The detected text
//! rectangles agree on the axis; resolve its polarity once and use that same
//! direction for words, labels, layout and later repair reads. The resolver
//! prefers known photo-up and only reads the anchor when that is inconclusive.
//! It never calls a detector or alters canonical pixels.

use crate::detect::Quad;
use crate::split::{Frame, frame_of, turn};

mod polarity;
#[cfg(feature = "research")]
pub use crate::scanner::PhotoUp;
#[cfg(not(feature = "research"))]
pub(crate) use crate::scanner::PhotoUp;
pub use polarity::{PageDirection, PolarityReason};

/// Explicit geometry context. Local frames remain only for the registered-field
/// and historical geometry APIs; generic scans supply one shared direction.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) enum WritingFrame {
    #[default]
    Local,
    Page(Direction),
}

impl WritingFrame {
    pub(crate) fn shared(self) -> bool {
        matches!(self, Self::Page(_))
    }

    pub(crate) fn frame_of(self, quad: &Quad) -> Frame {
        match self {
            Self::Local => frame_of(quad),
            Self::Page(d) => d.frame(quad, 0.).unwrap_or(Frame {
                // Invalid input stays invalid for split/scale/read preflights;
                // never fall back to choosing a different per-box direction.
                cx: f32::NAN,
                cy: f32::NAN,
                w: f32::NAN,
                h: f32::NAN,
                angle: d.angle_degrees(),
            }),
        }
    }

    pub(crate) fn crop_frame(self, quad: &Quad, margin: f32) -> Frame {
        if let Self::Local = self {
            return frame_of(&crate::split::with_margin(quad, margin));
        }
        let mut f = self.frame_of(quad);
        let pad = margin * f.h;
        f.w += 2. * pad;
        f.h += 2. * pad;
        f
    }

    pub(crate) fn with_margin(self, quad: &Quad, margin: f32) -> Quad {
        if let Self::Local = self {
            return crate::split::with_margin(quad, margin);
        }
        let f = self.crop_frame(quad, margin);
        let corners = [
            (-f.w / 2., -f.h / 2.),
            (f.w / 2., -f.h / 2.),
            (f.w / 2., f.h / 2.),
            (-f.w / 2., f.h / 2.),
        ]
        .map(|(x, y)| {
            let (x, y) = turn(x, y, f.angle);
            (x + f.cx, y + f.cy)
        });
        Quad(crate::detect::clockwise(corners))
    }

    pub(crate) fn project(self, quad: &Quad) -> Quad {
        match self {
            Self::Local => quad.clone(),
            Self::Page(d) => d.quad_to_page(quad),
        }
    }

    pub(crate) fn unproject(self, quad: &Quad) -> Quad {
        match self {
            Self::Local => quad.clone(),
            Self::Page(d) => d.quad_to_photo(quad),
        }
    }

    pub(crate) fn angle_or(self, local: f32) -> f32 {
        match self {
            Self::Local => local,
            Self::Page(d) => d.angle_degrees(),
        }
    }
}

/// The original raw detection which supplies the page axis.
#[derive(Clone, Debug, PartialEq)]
pub struct Anchor {
    /// Index in the original accepted detector output, before any filtering.
    pub source_id: usize,
    /// Original canonical-photo corners, not an annotation or split word.
    pub quad: Quad,
    /// The valid minimum-area rectangle, with its longer side first.
    pub rectangle: Frame,
}

/// Evidence establishing the axis, including explicit geometric fallbacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AxisEvidence {
    /// At least [`MIN_SUPPORT`] rectangles agree on the axis; the largest of
    /// them is the anchor.
    AgreedRectangles,
    /// Too few rectangles agree, so the largest valid one supplies its
    /// long-side axis.
    LargestRectangle,
    /// The anchor is numerically square, so canonical horizontal is the fallback.
    SquareAnchor,
    /// No valid raw detections; canonical horizontal at the origin is the fallback.
    NoValidDetections,
}

impl AxisEvidence {
    /// Stable diagnostic reason; neither fallback claims a measured direction.
    pub fn reason(self) -> &'static str {
        match self {
            Self::AgreedRectangles => "agreed_rectangles",
            Self::LargestRectangle => "largest_rectangle",
            Self::SquareAnchor => "square_anchor_canonical_horizontal",
            Self::NoValidDetections => "no_valid_detections_canonical_horizontal",
        }
    }
}

/// Rectangles whose long sides lie within this many degrees agree on an axis.
pub const AGREE_DEGREES: f32 = 15.;
/// The supporters' median places the axis; the largest supporter within this
/// many degrees of it measures the angle.
pub const MEASURE_DEGREES: f32 = 10.;
/// An axis is taken by agreement only when this many rectangles support it.
pub const MIN_SUPPORT: usize = 3;

/// An undirected page axis. No OCR result enters it.
#[derive(Clone, Debug, PartialEq)]
pub struct PageAxis {
    /// The largest valid raw rectangle along the axis, or none on
    /// empty/degenerate input.
    pub anchor: Option<Anchor>,
    /// Whether the axis was measured or fell back to canonical horizontal.
    pub evidence: AxisEvidence,
    angle: f32,
    origin: (f32, f32),
}

impl PageAxis {
    stage! {
        /// Each valid rectangle votes for its long-side axis with its area,
        /// capped at the median area so that no single box — a column of
        /// printed numbers detected as one, or two words merged — outweighs a
        /// typical word. A nearly square detection supplies little directional
        /// evidence. Scale its capped vote by the long-side excess measured
        /// in short sides, reaching full weight at a 2:1 aspect ratio.
        /// The axis with the most resulting weight within
        /// [`AGREE_DEGREES`] wins, ties to more supporters, then to the
        /// photo's own horizontal, then to the lowest detector index. With
        /// fewer than [`MIN_SUPPORT`] supporters the largest rectangle's axis
        /// stands. The anchor, whose angle is the axis, is the largest
        /// supporter within [`MEASURE_DEGREES`] of the supporters'
        /// capped-weight median,
        /// ties to the lowest index; invalid entries do not renumber sources.
        pub fn from_detections(quads: &[Quad]) -> Self {
            let area = |f: &Frame| f64::from(f.w) * f64::from(f.h);
            let valid: Vec<(usize, &Quad, Frame)> = quads
                .iter()
                .enumerate()
                .filter(|(_, quad)| valid_quad(quad))
                .map(|(source_id, quad)| (source_id, quad, frame_of(quad)))
                .filter(|(_, _, rectangle)| valid_frame(*rectangle))
                .collect();
            let largest = |among: &mut dyn Iterator<Item = &(usize, &Quad, Frame)>| {
                among
                    .fold(None::<&(usize, &Quad, Frame)>, |best, c| match best {
                        Some(b) if area(&c.2) <= area(&b.2) => Some(b),
                        _ => Some(c),
                    })
                    .map(|&(source_id, quad, rectangle)| Anchor {
                        source_id,
                        quad: quad.clone(),
                        rectangle,
                    })
            };
            let mut areas: Vec<f64> = valid.iter().map(|(_, _, r)| area(r)).collect();
            areas.sort_by(f64::total_cmp);
            let cap = areas.get(areas.len() / 2).copied().unwrap_or(0.);
            let axis_weight = |r: &Frame| {
                let elongation = (f64::from(r.w) - f64::from(r.h)) / f64::from(r.h);
                area(r).min(cap) * elongation.clamp(0., 1.)
            };
            let apart = |a: f32, b: f32| {
                let d = (a - b).rem_euclid(180.);
                d.min(180. - d)
            };
            // Each candidate is a non-square rectangle's own source and angle,
            // carried through the comparison so no index is looked up again.
            let agreed = valid
                .iter()
                .filter(|(_, _, r)| !square(r))
                .map(|&(source_id, _, r)| {
                    let supporters: Vec<_> = valid
                        .iter()
                        .filter(|(_, _, s)| !square(s) && apart(s.angle, r.angle) <= AGREE_DEGREES)
                        .collect();
                    let weight: f64 = supporters.iter().map(|(_, _, s)| axis_weight(s)).sum();
                    (source_id, r.angle, weight, supporters)
                })
                .max_by(|(ia, aa, wa, sa), (ib, ab, wb, sb)| {
                    wa.total_cmp(wb)
                        .then(sa.len().cmp(&sb.len()))
                        .then(apart(*ab, 0.).total_cmp(&apart(*aa, 0.)))
                        .then(ib.cmp(ia))
                })
                .filter(|(_, _, _, supporters)| supporters.len() >= MIN_SUPPORT);
            // The vote picks the axis; its capped-weight median places it
            // robustly, and the largest supporter near that median measures
            // it, since a large box's angle is the most precise and small
            // boxes often come back square to the photo.
            let (anchor, voted) = match agreed {
                Some((_, angle, _, supporters)) => {
                    let offset = |s: &Frame| (s.angle - angle + 90.).rem_euclid(180.) - 90.;
                    let mut offsets: Vec<(f32, f64)> = supporters
                        .iter()
                        .map(|(_, _, s)| (offset(s), axis_weight(s)))
                        .collect();
                    offsets.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let half = offsets.iter().map(|o| o.1).sum::<f64>() / 2.;
                    let mut seen = 0.;
                    let median = offsets
                        .iter()
                        .find(|o| {
                            seen += o.1;
                            seen >= half
                        })
                        .map_or(0., |o| o.0);
                    let anchor = largest(
                        &mut supporters
                            .into_iter()
                            .filter(|(_, _, s)| (offset(s) - median).abs() <= MEASURE_DEGREES),
                    );
                    let measured = anchor.as_ref().map(|a| a.rectangle.angle);
                    (anchor, measured)
                }
                None => (largest(&mut valid.iter()), None),
            };
            let Some(a) = &anchor else {
                return Self {
                    anchor,
                    evidence: AxisEvidence::NoValidDetections,
                    angle: 0.,
                    origin: (0., 0.),
                };
            };
            let square = square(&a.rectangle);
            let angle = match voted {
                Some(angle) => angle,
                None if square => 0.,
                None => a.rectangle.angle,
            };
            let origin = (a.rectangle.cx, a.rectangle.cy);
            Self {
                anchor,
                evidence: match voted {
                    Some(_) => AxisEvidence::AgreedRectangles,
                    None if square => AxisEvidence::SquareAnchor,
                    None => AxisEvidence::LargestRectangle,
                },
                angle,
                origin,
            }
        }
    }

    /// Undirected angle, anticlockwise in the canonical photo, in (-90, 90].
    pub fn angle_degrees(&self) -> f32 {
        self.angle
    }

    /// Apply the caller's one page-wide polarity choice. A rectangle cannot
    /// decide `reversed`; false is the explicitly unresolved/base orientation.
    pub fn direction(&self, reversed: bool) -> Direction {
        Direction {
            origin: self.origin,
            angle: self.angle + if reversed { 180. } else { 0. },
        }
    }
}

/// A resolved computational direction. It maps geometry, not the displayed photo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Direction {
    origin: (f32, f32),
    angle: f32,
}

impl Direction {
    /// Signed photo-frame angle; leveling applies its negative. May include 180°.
    pub fn angle_degrees(self) -> f32 {
        self.angle
    }

    /// Align the writing axes to the nearest image axes for measurements that
    /// depend on the connectivity of individual original pixels.
    pub(crate) fn pixel_aligned(self) -> Self {
        Self { origin: (0., 0.), angle: (self.angle / 90.).round() * 90. }
    }

    /// Canonical-photo point to computational page point (x along writing).
    pub fn to_page(self, (x, y): (f32, f32)) -> (f32, f32) {
        turn(x - self.origin.0, y - self.origin.1, -self.angle)
    }

    /// Computational page point back to the original canonical-photo frame.
    pub fn to_photo(self, (x, y): (f32, f32)) -> (f32, f32) {
        let (x, y) = turn(x, y, self.angle);
        (x + self.origin.0, y + self.origin.1)
    }

    /// Project corners without reordering their identities or choosing a local axis.
    pub fn quad_to_page(self, quad: &Quad) -> Quad {
        Quad(quad.0.map(|p| self.to_page(p)))
    }

    /// Inverse projection, retaining corner identity for canonical output geometry.
    pub fn quad_to_photo(self, quad: &Quad) -> Quad {
        Quad(quad.0.map(|p| self.to_photo(p)))
    }

    /// Bounding rectangle in this direction, even when it is taller than wide.
    /// Padding uses this frame's height. No region can swap axes or polarity here.
    pub fn frame(self, quad: &Quad, margin: f32) -> Option<Frame> {
        if !valid_quad(quad) || !margin.is_finite() || margin < 0. {
            return None;
        }
        let points = self.quad_to_page(quad).0;
        if !points.iter().all(|(x, y)| x.is_finite() && y.is_finite()) {
            return None;
        }
        let (mut l, mut t, mut r, mut b) = (
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        );
        for (x, y) in points {
            l = l.min(x);
            r = r.max(x);
            t = t.min(y);
            b = b.max(y);
        }
        let (cx, cy) = self.to_photo(((l + r) / 2., (t + b) / 2.));
        let pad = margin * (b - t);
        let frame = Frame {
            cx,
            cy,
            w: r - l + 2. * pad,
            h: b - t + 2. * pad,
            angle: self.angle,
        };
        valid_frame(frame).then_some(frame)
    }
}

/// Only floating-point indistinguishability, not an aspect-ratio heuristic: a
/// square rectangle has no long side to vote with.
fn square(f: &Frame) -> bool {
    (f.w - f.h).abs() <= 8. * f32::EPSILON * f.w
}

fn valid_frame(f: Frame) -> bool {
    [f.cx, f.cy, f.w, f.h, f.angle]
        .iter()
        .all(|v| v.is_finite())
        && f.w > 0.
        && f.h > 0.
}

fn valid_quad(q: &Quad) -> bool {
    if !q.0.iter().all(|(x, y)| x.is_finite() && y.is_finite()) {
        return false;
    }
    let area: f64 = (0..4)
        .map(|i| {
            let (x, y) = q.0[i];
            let (u, v) = q.0[(i + 1) % 4];
            f64::from(x) * f64::from(v) - f64::from(y) * f64::from(u)
        })
        .sum();
    area.is_finite() && area != 0.
}

#[cfg(test)]
pub(crate) fn test_direction(angle: f32) -> Direction {
    let raw = Quad(
        [(-120., -20.), (120., -20.), (120., 20.), (-120., 20.)].map(|(x, y)| {
            let (x, y) = turn(x, y, angle);
            (x + 256., y + 256.)
        }),
    );
    let axis = PageAxis::from_detections(&[raw]);
    axis.direction((angle - axis.angle_degrees()).to_radians().cos() < 0.)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::split::level_crop_in;
    use image::{Rgb, RgbImage};

    fn quad(x: f32, y: f32, w: f32, h: f32) -> Quad {
        Quad([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])
    }
    fn close(a: f32, b: f32) {
        assert!((a - b).abs() < 0.002, "{a} != {b}");
    }

    #[test]
    fn the_anchor_is_the_largest_area_not_longest_width_and_ties_keep_original_source_id() {
        let invalid = Quad([(f32::NAN, 0.); 4]);
        let quads = [
            invalid,
            quad(0., 0., 100., 10.),
            quad(200., 100., 60., 30.),
            quad(400., 100., 60., 30.),
        ];
        let axis = PageAxis::from_detections(&quads);
        let anchor = axis.anchor.as_ref().unwrap();
        assert_eq!(anchor.source_id, 2);
        assert_eq!(anchor.quad, quads[2]);
        assert_eq!(axis.evidence, AxisEvidence::AgreedRectangles);
    }

    /// Ten wide words in a column, and the printed numbers beside them
    /// detected as one tall box larger than all ten together.
    fn numbered_column() -> Vec<Quad> {
        let mut quads: Vec<Quad> = (0..10)
            .map(|k| quad(100., 50. + 60. * k as f32, 150., 40.))
            .collect();
        quads.push(quad(20., 40., 70., 1200.));
        quads
    }

    fn turned(quads: &[Quad], degrees: f32) -> Vec<Quad> {
        quads
            .iter()
            .map(|q| {
                Quad(q.0.map(|(x, y)| {
                    let (x, y) = turn(x, y, degrees);
                    (x + 2000., y + 2000.)
                }))
            })
            .collect()
    }

    #[test]
    fn a_tall_box_larger_than_every_word_together_does_not_turn_the_page() {
        let quads = numbered_column();
        let axis = PageAxis::from_detections(&quads);
        close(axis.angle_degrees(), 0.);
        assert_eq!(axis.evidence, AxisEvidence::AgreedRectangles);
        assert!(axis.anchor.unwrap().source_id < 10);
    }

    #[test]
    fn a_page_turned_a_quarter_reads_along_its_words() {
        let axis = PageAxis::from_detections(&turned(&numbered_column(), 90.));
        close(axis.angle_degrees().abs(), 90.);
    }

    #[test]
    fn compact_number_labels_do_not_turn_a_column_of_words() {
        let mut quads = Vec::new();
        for row in 0..12 {
            let y = 70. * row as f32;
            quads.push(quad(80., y, 165., 49.));
            quads.push(quad(10., y, 42., 53.));
            quads.push(quad(380., y, 47., 51.));
        }
        for angle in [0., 90.] {
            let axis = PageAxis::from_detections(&turned(&quads, angle));
            close(axis.angle_degrees().abs(), angle);
            assert_eq!(axis.evidence, AxisEvidence::AgreedRectangles);
        }
    }

    #[test]
    fn an_even_count_goes_to_the_photo_horizontal_not_the_largest_box() {
        let quads = [
            quad(0., 0., 150., 40.),
            quad(0., 60., 150., 40.),
            quad(0., 120., 150., 40.),
            quad(300., 0., 40., 150.),
            quad(400., 0., 40., 150.),
            quad(500., 0., 400., 4000.),
        ];
        let axis = PageAxis::from_detections(&quads);
        close(axis.angle_degrees(), 0.);
        assert_eq!(axis.anchor.unwrap().source_id, 0);
    }

    fn tilted(cx: f32, cy: f32, w: f32, h: f32, degrees: f32) -> Quad {
        Quad(
            [
                (-w / 2., -h / 2.),
                (w / 2., -h / 2.),
                (w / 2., h / 2.),
                (-w / 2., h / 2.),
            ]
            .map(|(x, y)| {
                let (x, y) = turn(x, y, -degrees);
                (cx + x, cy + y)
            }),
        )
    }

    #[test]
    fn a_large_supporter_tilted_from_the_rest_neither_sets_nor_anchors_the_axis() {
        let mut quads: Vec<Quad> = (0..10)
            .map(|k| quad(100., 50. + 60. * k as f32, 150., 40.))
            .collect();
        quads.push(tilted(600., 400., 900., 300., 14.));
        let axis = PageAxis::from_detections(&quads);
        close(axis.angle_degrees(), 0.);
        assert!(axis.anchor.unwrap().source_id < 10);
    }

    #[test]
    fn a_square_box_before_the_words_shifts_no_candidate() {
        let mut quads = vec![quad(0., 0., 50., 50.)];
        quads.extend((0..3).map(|k| quad(100., 50. + 60. * k as f32, 150., 40.)));
        quads.extend((0..3).map(|k| tilted(500. + 80. * k as f32, 300., 150., 40., 90.)));
        let axis = PageAxis::from_detections(&quads);
        close(axis.angle_degrees(), 0.);
        assert!((1..4).contains(&axis.anchor.unwrap().source_id));
    }

    #[test]
    fn too_few_boxes_to_agree_keep_the_largest() {
        let axis = PageAxis::from_detections(&[quad(0., 0., 150., 40.), quad(300., 0., 40., 400.)]);
        assert_eq!(axis.evidence, AxisEvidence::LargestRectangle);
        assert_eq!(axis.anchor.unwrap().source_id, 1);
    }

    #[test]
    fn tall_label_and_wide_word_share_direction_through_skew_and_quarter_half_turns() {
        let word = quad(40., 60., 180., 30.);
        let label = quad(15., 60., 10., 40.);
        for degrees in [0., 17., 90., 107., 180., 197., 270.] {
            let rotate = |q: &Quad| {
                Quad(q.0.map(|(x, y)| {
                    let (x, y) = turn(x, y, degrees);
                    (x + 500., y + 500.)
                }))
            };
            let quads = [rotate(&label), rotate(&word)];
            let axis = PageAxis::from_detections(&quads);
            assert!(axis.angle_degrees() > -90. && axis.angle_degrees() <= 90.);
            assert_eq!(axis.anchor.as_ref().unwrap().source_id, 1);
            for reversed in [false, true] {
                let d = axis.direction(reversed);
                let wf = d.frame(&quads[1], 0.).unwrap();
                let lf = d.frame(&quads[0], 0.).unwrap();
                close(wf.w, 180.);
                close(wf.h, 30.);
                close(lf.w, 10.);
                close(lf.h, 40.);
                assert_eq!(wf.angle, lf.angle);
                let grown = d.frame(&quads[0], 0.15).unwrap();
                close(grown.w, 22.);
                close(grown.h, 52.);
                for q in &quads {
                    let back = d.quad_to_photo(&d.quad_to_page(q));
                    for (a, b) in back.0.iter().zip(q.0) {
                        close(a.0, b.0);
                        close(a.1, b.1);
                    }
                }
            }
        }
    }

    #[test]
    fn canonical_pixels_keep_their_direction_and_polarity_is_only_page_wide() {
        let mut photo = RgbImage::from_pixel(100, 70, Rgb([255; 3]));
        // An asymmetric upright mark, not a learned/template-reader fixture.
        for y in 30..50 {
            for x in 10..18 {
                if y < 33 || x >= 15 {
                    photo.put_pixel(x, y, Rgb([0; 3]));
                }
            }
        }
        let label = quad(10., 30., 8., 20.);
        let axis = PageAxis::from_detections(&[quad(30., 10., 60., 12.), label.clone()]);
        let original = photo.clone();
        let upright = level_crop_in(&photo, axis.direction(false).frame(&label, 0.).unwrap());
        assert_eq!(upright.dimensions(), (8, 20));
        assert_eq!(upright.get_pixel(0, 0).0, [0]);
        assert_eq!(upright.get_pixel(0, 19).0, [255]);
        let flipped = level_crop_in(&photo, axis.direction(true).frame(&label, 0.).unwrap());
        assert_eq!(flipped, image::imageops::rotate180(&upright));
        assert_eq!(photo, original);
    }

    #[test]
    fn invalid_inputs_and_square_anchor_have_explicit_deterministic_fallbacks() {
        let line = Quad([(0., 0.), (1., 1.), (2., 2.), (3., 3.)]);
        for quads in [
            vec![],
            vec![line.clone()],
            vec![Quad([(f32::INFINITY, 0.); 4])],
        ] {
            let axis = PageAxis::from_detections(&quads);
            assert!(axis.anchor.is_none());
            assert_eq!(axis.evidence, AxisEvidence::NoValidDetections);
            assert_eq!(axis.angle_degrees(), 0.);
            assert_eq!(axis.direction(false).to_photo((4., 9.)), (4., 9.));
            assert!(axis.direction(false).frame(&line, 0.).is_none());
        }
        let square = quad(20., 20., 30., 30.);
        let axis = PageAxis::from_detections(&[square.clone(), quad(0., 0., 50., 10.)]);
        assert_eq!(axis.anchor.as_ref().unwrap().source_id, 0);
        assert_eq!(axis.evidence, AxisEvidence::SquareAnchor);
        for margin in [f32::NAN, f32::INFINITY, -0.1] {
            assert!(axis.direction(false).frame(&square, margin).is_none());
        }
    }
}
