//! Label-first geometry. No vocabulary, classifier score, expected phrase length,
//! reference coordinates or detector ROI enters this pass.
//!
//! Two locations describe a line. Readable labels establish measured tracks;
//! word-layout groups complete missing tracks with explicit estimates. Both
//! kinds constrain every assigned box regardless of its own label OCR/gap.

use super::{DecisionTrace, LineRead, Quad, RegionState, Stage, WritingFrame};
use crate::read_budget::Budget;
use crate::split::{Frame, binarise, level_crop_in, strip_rules, turn};
use bitcoin_hashes::{Hash, sha256};
use image::{GrayImage, RgbImage};
use serde_json::json;
use std::collections::HashMap;
use std::sync::Mutex;

mod cells;
mod compact;
pub(super) mod colour_edge;
mod dots;
pub(super) mod ink_width;
mod layout;
mod numbered_ink;
mod numbered_strokes;
pub(super) mod spaced_letters;

mod overlap_ink;
mod partition;
pub(super) mod paper_margin;
mod paper_surface;
pub(super) mod ruled_paper;
pub(super) mod form_ends;
pub(super) mod neutral_neighbor;
pub(super) mod cursive_colour;
mod cursive_paths;
pub(super) mod letter_dots;
mod recovery;
mod retention;
pub(super) use retention::paper_companions;
mod row_entries;
mod rows;
pub(super) mod ruling;
mod stroke_box;
pub(super) mod terminal_stroke;
mod terminal_stroke_ruling;
mod touching_letters;
mod loop_attachment;

#[derive(Clone, Copy, Debug)]
struct Bounds {
    l: f32,
    t: f32,
    r: f32,
    b: f32,
}

impl Bounds {
    fn of(q: &Quad) -> Self {
        Self::from_points(&q.0)
    }

    fn from_points(points: &[(f32, f32)]) -> Self {
        Self {
            l: points.iter().map(|p| p.0).fold(f32::INFINITY, f32::min),
            t: points.iter().map(|p| p.1).fold(f32::INFINITY, f32::min),
            r: points.iter().map(|p| p.0).fold(f32::NEG_INFINITY, f32::max),
            b: points.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max),
        }
    }
    fn w(self) -> f32 {
        self.r - self.l
    }
    fn h(self) -> f32 {
        self.b - self.t
    }
    fn y(self) -> f32 {
        (self.t + self.b) / 2.
    }
    fn quad(self) -> Quad {
        Quad([
            (self.l, self.t),
            (self.r, self.t),
            (self.r, self.b),
            (self.l, self.b),
        ])
    }
    fn overlap(self, b: Self) -> bool {
        self.l < b.r && self.r > b.l && self.t < b.b && self.b > b.t
    }
}

/// Tighten a measured word only where its current enclosure also takes ink
/// from a neighbouring word. Input points are original pixel centres in
/// the writing frame.
#[cfg(feature = "onnx")]
pub(crate) fn separate_pen_outline(
    word: Quad,
    ink: &[imageproc::point::Point<f32>],
    neighbours: &[imageproc::point::Point<f32>],
    pitch: f32,
) -> Quad {
    let b = Bounds::of(&word);
    let nearby: Vec<_> = neighbours
        .iter()
        .copied()
        .filter(|p| {
            p.x >= b.l - pitch && p.x <= b.r + pitch && p.y >= b.t - pitch && p.y <= b.b + pitch
        })
        .collect();
    if !nearby
        .iter()
        .any(|p| crate::split::inside(&word.0, p.x, p.y))
    {
        return word;
    }
    let context = Bounds {
        l: b.l - pitch,
        r: b.r + pitch,
        t: b.t - pitch,
        b: b.b + pitch,
    };
    let hull = crate::detect::convex_hull(ink);
    if hull.len() < 3 {
        return word;
    }
    let fit = stroke_box::reduce_intrusion(&hull, &nearby, &word, context, 0, 0).unwrap_or(word);
    stroke_box::compact_outline(fit, &hull, &nearby, context)
}

/// Intersect the detected outline with the legal word strip. A bounding
/// rectangle of this intersection would include ink outside the input quad.
fn clip_to_strip(q: &Quad, left: f32, right: f32) -> Quad {
    let mut polygon = q.0.to_vec();
    for (edge, sign) in [(left, 1.), (right, -1.)] {
        let mut clipped = Vec::with_capacity(polygon.len() + 1);
        for (&a, &b) in polygon.iter().zip(polygon.iter().cycle().skip(1)) {
            let da = sign * (a.0 - edge);
            let db = sign * (b.0 - edge);
            if da >= 0. {
                clipped.push(a);
            }
            if (da < 0. && db > 0.) || (da > 0. && db < 0.) {
                let t = (edge - a.0) / (b.0 - a.0);
                clipped.push((edge, a.1 + t * (b.1 - a.1)));
            }
        }
        polygon = clipped;
    }
    // The public crop has four corners. For a clipped triangle, bisect an
    // edge. For five or six corners, keep the inscribed four with most area.
    if let [a, b, c] = polygon.as_slice() {
        let mid = ((a.0 + b.0) / 2., (a.1 + b.1) / 2.);
        return Quad([*a, mid, *b, *c]);
    }
    if let [a, b, c, d] = polygon.as_slice() {
        return Quad([*a, *b, *c, *d]);
    }
    let mut best = None;
    let mut best_area = -1.;
    for (i, &a) in polygon.iter().enumerate() {
        for (j, &b) in polygon.iter().enumerate().skip(i + 1) {
            for (k, &c) in polygon.iter().enumerate().skip(j + 1) {
                for &d in &polygon[k + 1..] {
                    let area = ((c.0 - a.0) * (d.1 - b.1) - (c.1 - a.1) * (d.0 - b.0)).abs();
                    if area > best_area {
                        best_area = area;
                        best = Some(Quad([a, b, c, d]));
                    }
                }
            }
        }
    }
    best.unwrap_or(*q)
}

/// Recover legal word pixels that a four-corner approximation of the clipped
/// polygon omitted. A replacement must enclose those pixels and keep the
/// neighbouring ink outside. All measurements use the page writing frame.
fn fit_clipped_ink(
    photo: &RgbImage,
    writing: WritingFrame,
    original: &Quad,
    clipped: &Quad,
    bounds: Bounds,
) -> Option<Quad> {
    use imageproc::point::Point;
    if !writing.shared() {
        return None;
    }
    let region = writing.unproject(&bounds.quad());
    let frame = writing.frame_of(&region);
    if !matches!(
        crate::read_budget::pixels_ceil(frame),
        Ok(1..=crate::read_budget::MAX_READ_PIXELS)
    ) {
        return None;
    }
    let crop = level_crop_in(photo, frame);
    let mut ink = source_ink(photo, &region, frame, &crop);
    let (cx, cy) = ((bounds.l + bounds.r) / 2., bounds.y());
    let local = Bounds {
        l: bounds.l - cx,
        r: bounds.r - cx,
        t: bounds.t - cy,
        b: bounds.b - cy,
    };
    ruling::strip_different_ink(photo, frame, local, &mut ink);
    strip_rules(&mut ink);
    ruling::strip_context_rules(photo, frame, &mut ink);
    let ox = crop.width() as f32 / 2.;
    let oy = crop.height() as f32 / 2.;
    let mut outline = Vec::new();
    let mut foreign = Vec::new();
    let mut missing = false;
    for (row, pixels) in ink.iter().enumerate() {
        let y = row as f32 + 0.5 - oy;
        let mut ends: Option<(f32, f32)> = None;
        for (col, dark) in pixels.iter().enumerate() {
            if !dark {
                continue;
            }
            let x = col as f32 + 0.5 - ox;
            if crate::split::inside(&original.0, cx + x, cy + y) {
                missing |= !crate::split::inside(&clipped.0, cx + x, cy + y);
                ends = Some((ends.map_or(x, |p| p.0), x));
            } else {
                foreign.push(Point::new(x, y));
            }
        }
        if let Some((first, last)) = ends {
            outline.extend([Point::new(first, y), Point::new(last, y)]);
        }
    }
    if !missing {
        return None;
    }
    let fit = stroke_box::enclosing(&outline, &foreign, local)?;
    Some(Quad(fit.0.map(|(x, y)| (cx + x, cy + y))))
}

#[derive(Clone, Debug)]
struct Anchor {
    source: usize,
    bounds: Bounds,
    ordinal: Option<u32>,
    literal: String,
    confidence: f32,
    // Separator and associated word's footprint in page coordinates.
    split: Option<(f32, Bounds)>,
}

// On a complete grid, a sloping separator can cross a numeral even though
// several independent word detections start on the far side of the same gap.
fn measured_word_start(
    view: &serde_json::Value,
    source: usize,
    mark: Bounds,
    start: f32,
    anchors: &[Anchor],
    all: &[Quad],
    writing: WritingFrame,
) -> bool {
    let Some(rows) = view["rows"].as_array() else {
        return false;
    };
    let only_source = |row: &serde_json::Value| {
        let [id] = row["source_observations"].as_array()?.as_slice() else {
            return None;
        };
        usize::try_from(id.as_u64()?).ok()
    };
    let Some(row) = rows.iter().find(|r| only_source(r) == Some(source)) else {
        return false;
    };
    let Some(number) = row["ordinal"].as_u64() else {
        return false;
    };
    let h = mark.h();
    // Associate a separately detected numeral with the writing on its row.
    let read_label = anchors.iter().any(|a| {
        let Some(n) = a.ordinal else {
            return false;
        };
        a.split.is_none()
            && a.literal.ends_with('.')
            && (n >= 10) == (number >= 10)
            && (a.bounds.l - mark.l).abs() < 0.6 * h
            && (a.bounds.r - mark.r).abs() < 0.6 * h
            && (a.bounds.h() - h).abs() < 0.35 * h
            && rows.iter().any(|r| {
                r["ordinal"].as_u64() == Some(n.into())
                    && only_source(r).and_then(|id| all.get(id)).is_some_and(|q| {
                        let word = Bounds::of(&writing.project(q));
                        (word.y() - a.bounds.y()).abs() < 0.65 * word.h()
                    })
            })
    });
    if !read_label {
        return false;
    }
    rows.iter()
        .filter_map(only_source)
        .filter(|&id| id != source)
        .filter_map(|id| all.get(id))
        .map(|q| Bounds::of(&writing.project(q)))
        .filter(|b| b.w() > 2.0 * h && (b.l - start).abs() < 0.65 * h)
        .take(2)
        .count()
        == 2
}

fn adjacent_number_field(
    guide: &serde_json::Value,
    source: usize,
    prefix: Bounds,
    anchors: &[Anchor],
) -> bool {
    let Some(rows) = guide["rows"].as_array() else {
        return false;
    };
    let ordinal = |observation: usize| {
        rows.iter().find_map(|row| {
            let [id] = row["source_observations"].as_array()?.as_slice() else {
                return None;
            };
            if id.as_u64()? != observation as u64 {
                return None;
            }
            row["ordinal"].as_u64()
        })
    };
    let Some(number) = ordinal(source).filter(|&n| n >= 10) else {
        return false;
    };
    let tolerance = 0.20 * prefix.h();
    anchors.iter().any(|anchor| {
        let Some(n) = anchor.ordinal.map(u64::from) else {
            return false;
        };
        n >= 10
            && (1..=2).contains(&number.abs_diff(n))
            && anchor.literal.ends_with('.')
            && anchor.split.is_some()
            && ordinal(anchor.source) == Some(n)
            && (anchor.bounds.l - prefix.l).abs() < tolerance
            && (anchor.bounds.r - prefix.r).abs() < tolerance
            && (anchor.bounds.h() - prefix.h()).abs() < tolerance
    })
}

#[derive(Debug)]
struct Column {
    anchors: Vec<usize>,
    intercept: f32,
    slope: f32,
    height: f32,
    // Ordinal/y fit is independent of the label-right/y fit.
    rows: Option<(f32, f32)>,
}

#[derive(Debug)]
struct Limit {
    left: f32,
    word: Bounds,
    label: Option<super::LabelRead>,
}

#[derive(Debug)]
struct RightLimit {
    right: f32,
    word: Bounds,
}

impl Limit {
    fn applies(&self, b: Bounds) -> bool {
        let cx = (b.l + b.r) / 2.;
        b.overlap(self.word)
            && b.y() >= self.word.t
            && b.y() <= self.word.b
            && cx >= self.word.l
            && cx <= self.word.r
            && b.r.min(self.word.r) - b.l.max(self.word.l) >= 0.5 * b.w().min(self.word.w())
    }
}

#[derive(Debug)]
struct Envelope {
    bounds: Bounds,
    step: f32,
    top_supported: bool,
    bottom_supported: bool,
    terminal_label: bool,
    isolated_after_complete_list: bool,
}

#[derive(Clone, Copy, Debug)]
struct ColumnBounds {
    intercept: f32,
    slope: f32,
    right: f32,
    right_slope: f32,
    top: f32,
    bottom: f32,
}

impl ColumnBounds {
    fn left(self, y: f32) -> f32 {
        self.intercept + self.slope * y
    }
    /// The writing row beside a mark in this column's label gutter.
    fn label_row(self, mark: Bounds, width: f32, rows: &[f32], pitch: f32) -> Option<usize> {
        let y = mark.y();
        let edge = self.left(y);
        if !(edge - width..=edge).contains(&((mark.l + mark.r) * 0.5)) {
            return None;
        }
        let row = (0..rows.len()).min_by(|&a, &b| (rows[a] - y).abs().total_cmp(&(rows[b] - y).abs()))?;
        ((rows[row] - y).abs() <= 0.5 * pitch).then_some(row)
    }
    fn right_at(self, y: f32) -> f32 {
        self.right + self.right_slope * y
    }
    fn right_limit(self, b: Bounds) -> f32 {
        self.right_at(b.t).min(self.right_at(b.b))
    }
    fn owns(self, b: Bounds) -> bool {
        let cx = (b.l + b.r) / 2.;
        b.y() >= self.top
            && b.y() <= self.bottom
            && (cx >= self.left(b.y()) || b.r >= self.left(b.y()) + b.h())
            && cx < self.right_at(b.y())
    }
    fn left_limit(self, b: Bounds) -> f32 {
        self.left(b.t).max(self.left(b.b))
    }
    fn quad(self) -> Quad {
        Quad([
            (self.left(self.top), self.top),
            (self.right_at(self.top), self.top),
            (self.right_at(self.bottom), self.bottom),
            (self.left(self.bottom), self.bottom),
        ])
    }
}

#[derive(Default)]
pub(super) struct Grid {
    pub(super) traversal: Option<super::GridTraversal>,
    photo_size: Option<(u32, u32)>,
    cache: Mutex<HashMap<(u32, u32, [u8; 32]), LineRead>>,
    limits: Vec<Limit>,
    right_limits: Vec<RightLimit>,
    labels: Vec<Bounds>,
    envelopes: Vec<Envelope>,
    columns: Vec<ColumnBounds>,
    row_centres: Vec<Vec<f32>>,
    row_support: Vec<Vec<Option<retention::Cell>>>,
    // Exact assembled extents, not invented grid cells or ordinal positions.
    compact_words: Vec<Quad>,
    // A detector region that contains two locally numbered entries on one row.
    // Keep the original source and transport each child through normal partitioning.
    row_entries: Vec<(Quad, [Quad; 4])>,
    measured_rows: Vec<numbered_ink::MeasuredRow>,
    numbered_fields: Vec<(u32, Bounds)>,
    occupied_list_top: Option<(f32, f32)>,
    // A label track is excluded geometrically, even if this particular label
    // was misread. Width is measured from the supporting label observations.
    gutters: Vec<(ColumnBounds, f32)>,
    pub(super) decisions: Option<DecisionTrace>,
}

fn key(crop: &GrayImage) -> (u32, u32, [u8; 32]) {
    (
        crop.width(),
        crop.height(),
        sha256::Hash::hash(crop.as_raw()).to_byte_array(),
    )
}

fn word_crop(photo: &RgbImage, frame: Frame, quad: &Quad, margin: f32) -> GrayImage {
    if margin == 0. {
        crate::split::level_crop_within(photo, frame, quad)
    } else {
        // Historical geometry tests only; production rejects padded recognition.
        level_crop_in(photo, frame)
    }
}

impl Grid {
    // Intersect each horizontal edge with the actual rotated photo polygon.
    // Its projected AABB alone includes triangular areas outside the image.
    fn photo_limits(&self, b: Bounds, writing: WritingFrame) -> Option<(f32, f32)> {
        let (w, h) = self.photo_size?;
        let guard = 0.002; // f32 unprojection must not round outside the raster
        let q = writing.project(&Quad([
            (guard, guard),
            (w as f32 - guard, guard),
            (w as f32 - guard, h as f32 - guard),
            (guard, h as f32 - guard),
        ]));
        let at = |y: f32| -> Option<(f32, f32)> {
            let mut xs = Vec::new();
            for i in 0..4 {
                let (a, c) = (q.0[i], q.0[(i + 1) % 4]);
                if y < a.1.min(c.1) || y > a.1.max(c.1) {
                    continue;
                }
                if (c.1 - a.1).abs() < f32::EPSILON {
                    xs.extend([a.0, c.0]);
                } else {
                    xs.push(a.0 + (c.0 - a.0) * (y - a.1) / (c.1 - a.1));
                }
            }
            Some((
                xs.iter().copied().reduce(f32::min)?,
                xs.iter().copied().reduce(f32::max)?,
            ))
        };
        let (top, bottom) = (at(b.t)?, at(b.b)?);
        Some((top.0.max(bottom.0), top.1.min(bottom.1)))
    }
    /// A directly read numeric prefix and its measured source gap own a local
    /// boundary even when the label is an outlier of the page's column fit.
    /// This adds no reads and cannot create a column, gutter or list envelope.
    fn install_local_prefixes(
        &mut self,
        anchors: &[Anchor],
        columns: &[Column],
        writing: WritingFrame,
    ) {
        for (k, a) in anchors.iter().enumerate() {
            let in_track = columns.iter().any(|c| c.anchors.contains(&k));
            let Some((left, word)) = a.split else {
                // Standalone exclusions still need their existing track support.
                if in_track {
                    self.labels.push(a.bounds);
                }
                continue;
            };
            // Preserve existing supported ambiguous-dot handling. Without a
            // track, require an actual numeric prefix, not a shaped glyph/dot.
            // A detached first letter can read as a digit (e.g. b as 6).
            // If this word already has a separately observed numeral in its
            // column's gutter, the letter cannot be a second row label.
            let already_numbered = !in_track && self.gutters.iter().any(|(guide, width)| {
                guide.owns(word) && a.bounds.l >= guide.left(a.bounds.y())
                    && anchors.iter().any(|label| {
                        let edge = guide.left(label.bounds.y());
                        let centre = (label.bounds.l + label.bounds.r) * 0.5;
                        label.split.is_none() && label.ordinal.is_some()
                            && (edge - width..=edge).contains(&centre)
                            && (word.t..=word.b).contains(&label.bounds.y())
                    })
            });
            // A digit-shaped initial can give a confident OCR read inside the
            // writing field. A separate label track has already numbered this
            // row. Only let the local read contradict it from the label side.
            let conflicting_initial = a.ordinal.is_some_and(|number| {
                self.supported_cell_at((word.l + word.r) * 0.5, word.y())
                    .is_some_and(|(_, _, cell)| {
                        cell.ordinal.is_some_and(|row_number| row_number != number)
                            && a.bounds.l >= cell.bounds.l && a.bounds.r <= cell.bounds.r
                            && a.bounds.y() >= cell.bounds.t && a.bounds.y() < cell.bounds.b
                    })
            });
            let apply = in_track || (a.ordinal.is_some() && !already_numbered && !conflicting_initial);
            DecisionTrace::push(&mut self.decisions, || {
                json!({"rule":"grid_local_prefix", "status":"evaluated",
                    "source_observation":a.source,"literal":a.literal,"confidence":a.confidence,
                    "ordinal":a.ordinal,"label_quad":writing.unproject(&a.bounds.quad()).0,
                    "word_quad":writing.unproject(&word.quad()).0,"boundary_x":left,
                    "column_track_support":in_track,"applied":apply,"extra_ocr_calls":0,
                    "reason":if in_track {"supported_track_and_read_prefix"}
                        else if apply {"numeric_prefix_and_local_source_gap"}
                        else if conflicting_initial {"digit_inside_differently_numbered_word_cell"}
                        else if already_numbered {"standalone_numeral_beside_word"}
                        else {"ambiguous_prefix_without_track"}})
            });
            if apply {
                self.limits.push(Limit {
                    left,
                    word,
                    label: Some(super::LabelRead {
                        corners: writing.unproject(&a.bounds.quad()).0,
                        literal: a.literal.clone(),
                        origin: "grid_prefix".into(),
                        ordinal: a.ordinal,
                        dotted: a.literal.contains('.'),
                        ambiguous: false,
                    }),
                });
            }
        }
    }

    pub(super) fn assigned_column(&self, q: &Quad, writing: WritingFrame) -> Option<Quad> {
        let b = Bounds::of(&writing.project(q));
        self.columns
            .iter()
            .filter(|c| c.owns(b))
            .max_by(|a, c| a.left(b.y()).total_cmp(&c.left(b.y())))
            .map(|c| writing.unproject(&c.quad()))
    }
    pub(super) fn cached(&self, crop: &GrayImage) -> Option<LineRead> {
        self.cache
            .lock()
            .expect("per-page OCR cache")
            .get(&key(crop))
            .cloned()
    }

    /// All read owners, including union/extent repair, use this same constraint.
    /// Clip along the writing axis while preserving the input outline.
    pub(super) fn constrain(
        &self,
        q: &Quad,
        writing: WritingFrame,
        margin: f32,
    ) -> (Quad, Frame, bool) {
        self.constrain_in(q, writing, margin, None, None)
    }

    pub(super) fn constrain_recovered(
        &self,
        photo: &RgbImage,
        q: &Quad,
        writing: WritingFrame,
        verified_prefix: Option<(u32, Quad)>,
    ) -> Quad {
        self.constrain_in(q, writing, 0., Some(photo), verified_prefix).0
    }

    fn constrain_in(
        &self,
        q: &Quad,
        writing: WritingFrame,
        margin: f32,
        photo: Option<&RgbImage>,
        verified_prefix: Option<(u32, Quad)>,
    ) -> (Quad, Frame, bool) {
        let projected = writing.project(q);
        let mut b = Bounds::of(&projected);
        let original = b;
        let owner = self
            .columns
            .iter()
            .filter(|c| c.owns(b))
            .max_by(|a, b| a.left(original.y()).total_cmp(&b.left(original.y())))
            .copied();
        let photo_limits = self.photo_limits(b, writing);
        let accepted = verified_prefix.map(|(ordinal, q)| (ordinal, Bounds::of(&writing.project(&q)).l));
        let left = self
            .limits
            .iter()
            .filter(|limit| limit.applies(b))
            .map(|limit| {
                // The whole line and the suffix crop independently read the same word.
                // A second estimate for this very numeral cannot discard its first letter.
                if let Some((ordinal, start)) = accepted
                    && limit.label.as_ref().and_then(|l| l.ordinal) == Some(ordinal)
                {
                    limit.left.min(start)
                } else {
                    limit.left
                }
            })
            // The recovered outline is sampled as a quad. It may follow a
            // sloping gutter even when its axis-aligned bounds cross it.
            .chain(
                owner
                    .filter(|c| photo.is_none() || projected.0.iter().any(|&(x, y)| x < c.left(y)))
                    .map(|c| c.left_limit(b)),
            )
            .chain(photo_limits.map(|(l, _)| l))
            .reduce(f32::max);
        let right = self
            .right_limits
            .iter()
            .filter(|limit| {
                b.overlap(limit.word)
                    && b.y() >= limit.word.t
                    && b.y() <= limit.word.b
                    && b.l >= limit.word.l - 0.5 * limit.word.h()
                    && b.l < limit.right - b.h()
            })
            .map(|limit| limit.right)
            .chain(
                owner
                    .filter(|c| {
                        photo.is_none() || projected.0.iter().any(|&(x, y)| x > c.right_at(y))
                    })
                    .map(|c| c.right_limit(b)),
            )
            .chain(photo_limits.map(|(_, r)| r))
            .reduce(f32::min);
        if left.is_none() && right.is_none() {
            return (q.clone(), writing.crop_frame(q, margin), false);
        }
        b.l = b.l.max(left.unwrap_or(b.l));
        b.r = b.r.min(right.unwrap_or(b.r));
        if b.r - b.l <= 1. {
            return (q.clone(), writing.crop_frame(q, margin), false);
        }
        let effective = if b.l > original.l || b.r < original.r {
            let clipped = clip_to_strip(&projected, b.l, b.r);
            let fitted = photo.and_then(|p| fit_clipped_ink(p, writing, &projected, &clipped, b));
            writing.unproject(&fitted.unwrap_or(clipped))
        } else {
            q.clone()
        };
        let mut grown = Bounds::of(&writing.project(&writing.with_margin(&effective, margin)));
        grown.l = grown.l.max(left.unwrap_or(grown.l));
        grown.r = grown.r.min(right.unwrap_or(grown.r));
        if let Some(c) = owner {
            grown.l = grown.l.max(c.left_limit(grown));
            grown.r = grown.r.min(c.right_limit(grown));
        }
        let frame = writing.frame_of(&writing.unproject(&grown.quad()));
        let normal = Bounds::of(&writing.project(&writing.with_margin(q, margin)));
        let bounded = grown.l > normal.l || grown.r < normal.r;
        (effective, frame, bounded)
    }

    pub(super) fn label(&self, q: &Quad, writing: WritingFrame) -> Option<super::LabelRead> {
        let b = Bounds::of(&writing.project(q));
        self.limits
            .iter()
            .find(|l| l.applies(b))
            .and_then(|l| l.label.clone())
    }

    #[cfg(test)]
    pub(super) fn exclusion(&self, q: &Quad, writing: WritingFrame) -> Option<&'static str> {
        self.exclusion_read(q, writing, None)
    }

    pub(super) fn exclusion_read(
        &self,
        q: &Quad,
        writing: WritingFrame,
        read: Option<&str>,
    ) -> Option<&'static str> {
        let b = Bounds::of(&writing.project(q));
        if !self.columns.iter().any(|c| c.owns(b))
            && self.gutters.iter().any(|(c, width)| {
                let x = (b.l + b.r) / 2.;
                b.y() >= c.top
                    && b.y() <= c.bottom
                    && x >= c.left(b.y()) - width
                    && x < c.left(b.y())
            })
        {
            return Some("inside_label_gutter");
        }
        if self
            .labels
            .iter()
            .any(|l| b.overlap(*l) && b.w() <= 1.3 * l.w() && b.h() <= 1.3 * l.h())
        {
            return Some("confirmed_standalone_label");
        }
        // With every numbered row occupied, a separate text line above
        // the first cell can be a heading even when it is a single word.
        if self
            .occupied_list_top
            .is_some_and(|(top, first)| b.y() < top && b.b < first && b.w() > b.h())
        {
            return Some("above_occupied_numbered_rows");
        }
        // No horizontal exclusion: a partial/unsupported second column must
        // remain available. A half-row uncertainty band protects boundary ink.
        // Below the final observed ordinal, a distant single word may be a
        // missed continuation. A complete numbered list with a lone later
        // contour also establishes its end independently of OCR. This
        // uses literal structure, never membership in the closed vocabulary.
        let prose = read.is_some_and(|s| {
            s.split_whitespace()
                .filter(|s| s.chars().any(char::is_alphabetic))
                .count()
                >= 2
        });
        if self
            .envelopes
            .iter()
            .any(|e| b.l < e.bounds.r && b.r > e.bounds.l)
            && self.envelopes.iter().all(|e| {
                (e.top_supported && b.b < e.bounds.t - if prose { 0. } else { 0.5 * e.step })
                    || (e.terminal_label
                        && b.t > e.bounds.b + 0.5 * e.step
                        && (prose
                            || b.w() > 1.5 * e.bounds.w()
                            || (e.isolated_after_complete_list
                                && b.w() > b.h()
                                && b.r.min(e.bounds.r) - b.l.max(e.bounds.l) > 0.5 * b.w())))
            })
        {
            return Some("outside_supported_list_rows");
        }
        None
    }
}

fn median(mut ns: Vec<f32>) -> f32 {
    ns.sort_by(f32::total_cmp);
    (ns[(ns.len() - 1) / 2] + ns[ns.len() / 2]) / 2.
}

fn numeric(read: &LineRead) -> Option<Option<u32>> {
    if !read.confidence.is_finite() || read.confidence < 0.9 {
        return None;
    }
    let text = read.text.trim();
    let digits = text.strip_suffix('.').unwrap_or(text);
    if !digits.is_empty() && digits.len() <= 2 && digits.bytes().all(|b| b.is_ascii_digit()) {
        return digits.parse::<u32>().ok().filter(|n| *n > 0).map(Some);
    }
    // Literal ambiguous dot labels are evidence for a location, not an ordinal.
    if text == "."
        || (text.ends_with('.')
            && digits.chars().count() <= 2
            && digits.chars().all(|c| c.is_ascii_alphanumeric()))
    {
        return Some(None);
    }
    None
}

fn regress(points: &[(f32, f32)]) -> Option<(f32, f32)> {
    let x = points.iter().map(|p| p.0).sum::<f32>() / points.len() as f32;
    let y = points.iter().map(|p| p.1).sum::<f32>() / points.len() as f32;
    let den = points.iter().map(|p| (p.0 - x).powi(2)).sum::<f32>();
    if den <= f32::EPSILON {
        return None;
    }
    let slope = points.iter().map(|p| (p.0 - x) * (p.1 - y)).sum::<f32>() / den;
    Some((y - slope * x, slope))
}

fn fit(anchors: &[Anchor]) -> Vec<Column> {
    fit_minimum(anchors, 3)
}

fn fit_minimum(anchors: &[Anchor], minimum: usize) -> Vec<Column> {
    let mut remaining: Vec<usize> = (0..anchors.len()).collect();
    let mut result = Vec::new();
    while remaining.len() >= minimum {
        let scale = median(remaining.iter().map(|&i| anchors[i].bounds.h()).collect());
        let mut best = Vec::new();
        for (pos, &i) in remaining.iter().enumerate() {
            for &j in &remaining[pos + 1..] {
                let (a, b) = (anchors[i].bounds, anchors[j].bounds);
                if (a.y() - b.y()).abs() < scale {
                    continue;
                }
                let slope = (b.r - a.r) / (b.y() - a.y());
                if slope.abs() > 0.3 {
                    continue;
                }
                let intercept = a.r - slope * a.y();
                let mut hits = Vec::new();
                for &k in &remaining {
                    let c = anchors[k].bounds;
                    if (c.r - (intercept + slope * c.y())).abs() <= 0.75 * scale
                        && !hits.iter().any(|&h: &usize| {
                            anchors[h].source == anchors[k].source
                                || (anchors[h].bounds.y() - c.y()).abs() < 0.5 * scale
                        })
                    {
                        hits.push(k);
                    }
                }
                if hits.len() > best.len() {
                    best = hits;
                }
            }
        }
        if best.len() < minimum {
            break;
        }
        let (intercept, slope) = regress(
            &best
                .iter()
                .map(|&k| (anchors[k].bounds.y(), anchors[k].bounds.r))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        if slope.abs() > 0.3 {
            break;
        }
        best.retain(|&k| {
            (anchors[k].bounds.r - intercept - slope * anchors[k].bounds.y()).abs() <= 0.75 * scale
        });
        if best.len() < minimum {
            break;
        }
        let indexed: Vec<_> = best
            .iter()
            .filter_map(|&k| {
                anchors[k]
                    .ordinal
                    .map(|n| (n as f32, anchors[k].bounds.y()))
            })
            .collect();
        let rows = (indexed.len() >= minimum)
            .then(|| regress(&indexed))
            .flatten()
            .filter(|&(a, b)| {
                b >= scale
                    && indexed
                        .iter()
                        .all(|&(n, y)| (y - a - b * n).abs() <= 0.5 * scale)
            });
        remaining.retain(|k| !best.contains(k));
        result.push(Column {
            anchors: best,
            intercept,
            slope,
            height: scale,
            rows,
        });
    }
    result
}

/// A partial printed list can establish where a label ends on the immediately
/// adjacent row even when the page as a whole has no accepted grid. Predict
/// from three consecutive isolated prefix reads and require that prediction
/// to fall in the measured paper gap on this row.
fn adjacent_prefix_separator(
    column: &Column,
    anchors: &[Anchor],
    mark: Bounds,
    gap: std::ops::Range<f32>,
) -> Option<f32> {
    let (origin, pitch) = column.rows?;
    let n = ((mark.y() - origin) / pitch).round() as i32;
    if !(1..=24).contains(&n)
        || (mark.y() - (origin + n as f32 * pitch)).abs() > column.height / 2.
        || (mark.r - (column.intercept + column.slope * mark.y())).abs() > column.height
        || mark.w() > 2.2 * column.height
        || gap.end - gap.start < column.height
    {
        return None;
    }
    for direction in [-1, 1] {
        let mut points = Vec::new();
        for distance in 1..=3 {
            let expected = n + direction * distance;
            let found = column
                .anchors
                .iter()
                .map(|&index| &anchors[index])
                .find(|a| a.ordinal.map(i64::from) == Some(i64::from(expected)) && a.split.is_some());
            if let Some(a) = found {
                points.push((a.bounds.y(), a.split?.0));
            }
        }
        if points.len() == 3 {
            let (base, slope) = regress(&points)?;
            let cut = base + slope * mark.y();
            if gap.contains(&cut) {
                return Some(cut);
            }
        }
    }
    None
}

/// Spend scarce reads establishing an unsupported coherent track, rather than
/// repeatedly confirming a column which already has enough independent labels.
/// Proposal geometry only ranks reads: it never authorises a cut or exclusion.
fn schedule(
    proposals: &mut [(usize, Quad, Frame, Bounds, f32)],
    anchors: &[Anchor],
    writing: WritingFrame,
) {
    let supported = fit(anchors);
    let proposed: Vec<_> = proposals
        .iter()
        .map(|p| Anchor {
            source: p.0,
            bounds: from_crop(p.3, p.2, writing),
            ordinal: None,
            literal: String::new(),
            confidence: 0.,
            split: None,
        })
        .collect();
    let tracks = fit(&proposed);
    let rank = |p: &(usize, Quad, Frame, Bounds, f32)| {
        let b = from_crop(p.3, p.2, writing);
        let known = supported
            .iter()
            .any(|c| (b.r - c.intercept - c.slope * b.y()).abs() <= 0.75 * c.height);
        let track = tracks
            .iter()
            .position(|c| c.anchors.iter().any(|&i| proposed[i].source == p.0));
        (
            !(!known && track.is_some()),
            track.unwrap_or(usize::MAX),
            (p.3.w() * p.3.h()) as u64,
            p.0,
        )
    };
    proposals.sort_by_key(rank);
}

/// A compact leading ink group, separated from a taller word component. This
/// is only a proposal until its own Paddle read and cross-row support agree.
#[cfg(test)]
fn prefix(crop: &GrayImage) -> Option<(Bounds, f32)> {
    prefix_ink(binarise(crop))
}

fn prefix_ink(ink: Vec<Vec<bool>>) -> Option<(Bounds, f32)> {
    prefix_ink_ranked(ink, true)
}

fn ink_spans(ink: &[Vec<bool>]) -> Vec<Bounds> {
    let height = ink.len();
    let width = ink.first().map_or(0, Vec::len);
    let mut spans = Vec::new();
    let mut x = 0usize;
    while x < width {
        if !ink.iter().any(|r| r[x]) {
            x += 1;
            continue;
        }
        let l = x;
        let (mut top, mut bottom) = (height, 0);
        while x < width && ink.iter().any(|r| r[x]) {
            for (y, row) in ink.iter().enumerate() {
                if row[x] {
                    top = top.min(y);
                    bottom = bottom.max(y + 1);
                }
            }
            x += 1;
        }
        spans.push(Bounds {
            l: l as f32,
            t: top as f32,
            r: x as f32,
            b: bottom as f32,
        });
    }
    spans
}

/// Reframe a small numeral and its period at their own height. The first
/// word stroke must be across the same paper gap as the original cut.
pub(super) struct NumeralAndPeriod {
    pub token: GrayImage,
    pub digit_crop_width: u32,
    pub word_cut: u32,
}

pub(super) fn numeral_and_period(crop: &GrayImage, cut: u32) -> Option<NumeralAndPeriod> {
    let mut ink = binarise(crop);
    strip_rules(&mut ink);
    let spans = ink_spans(&ink);
    let [digit, dot, word, ..] = spans.as_slice() else {
        return None;
    };
    let gap = word.l - dot.r;
    if !(dot.r..=word.l).contains(&(cut as f32))
        || digit.w() > digit.h()
        || dot.h().max(dot.w()) > digit.h() / 2.
        || dot.y() < digit.y()
        || (digit.b - dot.b).abs() > digit.h() / 3.
        || gap <= (dot.l - digit.r).max(dot.w())
        || word.h() < digit.h() * 0.5
    {
        return None;
    }
    let mid = (dot.r + gap / 2.).round() as u32;
    let pad = (0.15 * digit.h()).ceil().max(1.) as u32;
    let left = (digit.l as u32).saturating_sub(pad);
    let top = (digit.t.min(dot.t) as u32).saturating_sub(pad);
    let right = (dot.r as u32 + pad).min(mid);
    let bottom = (digit.b.max(dot.b) as u32 + pad).min(crop.height());
    let token = image::imageops::crop_imm(crop, left, top, right - left, bottom - top);
    let digit_right = (digit.r as u32 + pad).min(dot.l as u32);
    Some(NumeralAndPeriod {
        token: token.to_image(),
        digit_crop_width: digit_right - left,
        word_cut: mid,
    })
}

/// Compare a candidate separator with the pen gaps inside its own suffix.
/// Two other gaps of comparable size are evidence of spaced handwriting.
fn ordinary_letter_gap(ink: &[Vec<bool>], prefix: Bounds, gap: f32) -> bool {
    ink_spans(ink)
        .windows(2)
        .filter(|p| p[0].l >= prefix.r + gap - 1. && p[1].l - p[0].r >= 0.75 * gap)
        .take(2)
        .count()
        == 2
}

fn prefix_ink_ranked(mut ink: Vec<Vec<bool>>, require_rise: bool) -> Option<(Bounds, f32)> {
    strip_rules(&mut ink);
    let height = ink.len();
    let spans = ink_spans(&ink);
    let mut p = *spans.first()?;
    let mut best = None;
    for next in spans.iter().skip(1) {
        let gap = next.l - p.r;
        let rise = next.h() / p.h();
        let score = if require_rise { rise } else { gap / p.h() };
        if p.w() <= 2.2 * p.h()
            && gap >= 0.06 * height as f32
            && rise >= if require_rise { 1.25 } else { 0.5 }
            && best.as_ref().is_none_or(|(_, _, old)| score > *old)
        {
            best = Some((p, gap, score));
        }
        p.r = next.r;
        p.t = p.t.min(next.t);
        p.b = p.b.max(next.b);
    }
    best.map(|(p, gap, _)| (p, gap))
}

/// A separated low full stop terminates the entire leading label, including
/// both digits. Unlike the height-rise proposal, this cannot choose the gap
/// between `1` and `3` in `13.`. It is a location proposal, not an OCR result.
fn dotted_prefix_ink(mut ink: Vec<Vec<bool>>) -> Option<(Bounds, f32)> {
    strip_rules(&mut ink);
    let height = ink.len();
    let spans = ink_spans(&ink);
    let mut head = *spans.first()?;
    let line_top = spans.iter().map(|b| b.t).fold(f32::INFINITY, f32::min);
    let line_bottom = spans.iter().map(|b| b.b).fold(f32::NEG_INFINITY, f32::max);
    let line_height = line_bottom - line_top;
    for (i, dot) in spans.iter().enumerate().skip(1) {
        if let Some(word) = spans.get(i + 1) {
            if dot.w() < 0.45 * line_height
                && dot.h() < 0.45 * line_height
                && dot.y() > (line_top + line_bottom) / 2.
                && head.h() >= 0.5 * line_height
                && dot.r - head.l <= 2.2 * head.h()
                && word.h() >= 0.5 * line_height
                && word.l - dot.r >= 0.06 * line_height
            {
                head.r = dot.r;
                head.t = head.t.min(dot.t);
                head.b = head.b.max(dot.b);
                return Some((head, word.l - dot.r));
            }
        }
        head.r = dot.r;
        head.t = head.t.min(dot.t);
        head.b = head.b.max(dot.b);
    }
    None
}

/// A numeral read can be correct even when its OCR crop includes the first
/// letter. Locate the observed period on the unfiltered mask: small-component
/// filtering can erase both the printed period and a handwritten i dot.
fn confirmed_period_gap(
    mut ink: Vec<Vec<bool>>,
    digits: usize,
    proposed: Bounds,
) -> Option<(Bounds, f32)> {
    strip_rules(&mut ink);
    let spans = ink_spans(&ink);
    let numeral = spans.get(..digits)?;
    let mut label = *numeral.first()?;
    for digit in &numeral[1..] {
        if digit.h() < 0.5 * label.h() || digit.l - label.r > 0.5 * label.h() {
            return None;
        }
        label.r = digit.r;
        label.t = label.t.min(digit.t);
        label.b = label.b.max(digit.b);
    }
    let dot = spans.get(digits)?;
    let after_period = spans.get(digits + 1..)?;
    let first = after_period.first()?;
    let diameter = dot.w().max(dot.h());
    let gap = first.l - dot.r;
    // A printed writing line can begin in the gap and break into short
    // horizontal runs. Only skip ink below the numeral that follows the
    // same thin line, and still require a tall stroke inside the proposal.
    let mut following = after_period.iter();
    if first.t >= dot.b && first.h() <= diameter && first.w() >= 4. * first.h() {
        following.next();
        while following.as_slice().first().is_some_and(|s| {
            s.t >= first.t - 1. && s.b <= first.b + 1. && s.h() <= first.h() + 1.
        }) {
            following.next();
        }
    }
    let next = following.next()?;
    if diameter < 2.
        || diameter > 0.4 * label.h()
        || dot.w().min(dot.h()) * 3. < diameter
        || dot.t < label.y()
        || (label.b - dot.b).abs() > 0.25 * label.h()
        || dot.l - label.r > 0.5 * label.h()
        || gap <= (dot.l - label.r).max(diameter)
        || next.h() < 0.5 * label.h()
        || next.l >= proposed.r
    {
        return None;
    }
    label.r = dot.r;
    label.b = label.b.max(dot.b);
    Some((label, gap))
}

fn from_crop(b: Bounds, f: Frame, writing: WritingFrame) -> Bounds {
    let q = Quad(b.quad().0.map(|(x, y)| {
        let (dx, dy) = turn(x - f.w.round() / 2., y - f.h.round() / 2., f.angle);
        (f.cx + dx, f.cy + dy)
    }));
    Bounds::of(&writing.project(&q))
}

fn source_ink(photo: &RgbImage, q: &Quad, f: Frame, crop: &GrayImage) -> Vec<Vec<bool>> {
    source_ink_with_level(photo, q, f, crop).0
}

pub(super) fn source_ink_with_level(
    photo: &RgbImage,
    q: &Quad,
    f: Frame,
    crop: &GrayImage,
) -> (Vec<Vec<bool>>, Option<u8>) {
    let valid = (0..crop.height())
        .map(|y| {
            (0..crop.width())
                .map(|x| {
                    let (dx, dy) = turn(
                        x as f32 + 0.5 - crop.width() as f32 / 2.,
                        y as f32 + 0.5 - crop.height() as f32 / 2.,
                        f.angle,
                    );
                    let p = (f.cx + dx, f.cy + dy);
                    let crosses = [0, 1, 2, 3].map(|i| {
                        let (a, b) = (q.0[i], q.0[(i + 1) % 4]);
                        (b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0)
                    });
                    p.0 >= 0.
                        && p.1 >= 0.
                        && p.0 < photo.width() as f32
                        && p.1 < photo.height() as f32
                        && (crosses.iter().all(|v| *v >= 0.) || crosses.iter().all(|v| *v <= 0.))
                })
                .collect()
        })
        .collect();
    crate::split::binarise_valid_with_level(crop, valid)
}

// Only the next independently supported column can impose a trailing limit.
// A real local whitespace separator is still required; a fitted x alone is
// never a licence to sever connected word ink.
fn trailing_limits(
    photo: &RgbImage,
    all: &[Quad],
    anchors: &[Anchor],
    columns: &[Column],
    writing: WritingFrame,
    margin: f32,
) -> Vec<RightLimit> {
    let mut result = Vec::new();
    for q in all {
        let word = Bounds::of(&writing.project(q));
        if word.w() < 1.5 * word.h() {
            continue;
        }
        let owner = columns
            .iter()
            // Trailing-only constrained reads skip local prefix processing.
            // Require an already word-side start, not a merged own label.
            .filter(|c| c.intercept + c.slope * word.y() + 0.5 * c.height < word.l)
            .max_by(|a, b| {
                (a.intercept + a.slope * word.y()).total_cmp(&(b.intercept + b.slope * word.y()))
            });
        let Some(owner) = owner else {
            continue;
        };
        let next = columns
            .iter()
            .filter(|c| c.intercept + c.slope * word.y() > word.l + word.h())
            .min_by(|a, b| {
                (a.intercept + a.slope * word.y()).total_cmp(&(b.intercept + b.slope * word.y()))
            });
        let Some(next) = next else {
            continue;
        };
        let in_span = |c: &Column| {
            let lo = c
                .anchors
                .iter()
                .map(|&i| anchors[i].bounds.t)
                .fold(f32::INFINITY, f32::min);
            let hi = c
                .anchors
                .iter()
                .map(|&i| anchors[i].bounds.b)
                .fold(f32::NEG_INFINITY, f32::max);
            word.y() >= lo && word.y() <= hi
        };
        if !in_span(owner) || !in_span(next) {
            continue;
        }
        for &i in &next.anchors {
            let label = anchors[i].bounds;
            if (label.y() - word.y()).abs() > 0.5 * word.h().max(label.h())
                || label.l > word.r + margin * word.h()
                || label.l < word.l + word.h()
            {
                continue;
            }
            let cut = if word.r < label.l {
                // No detection pixels change; keep the reader margin out of
                // the independently detected neighbouring label.
                Some((word.r + label.l) / 2.)
            } else {
                let f = writing.crop_frame(q, margin);
                let crop = level_crop_in(photo, f);
                let ink = source_ink(photo, q, f, &crop);
                let mut gap = 0usize;
                let mut found = None;
                for x in 0..crop.width() as usize {
                    if ink.iter().any(|r| r[x]) {
                        gap = 0;
                        continue;
                    }
                    gap += 1;
                    if gap as f32 >= 0.06 * word.h() {
                        let cut = from_crop(band(x as f32 - gap as f32 / 2.), f, writing).l;
                        if cut <= label.l
                            && cut >= label.l - 0.75 * label.h()
                            && cut > word.l + word.h()
                        {
                            found = Some(cut);
                        }
                    }
                }
                found
            };
            if let Some(right) = cut {
                result.push(RightLimit { right, word });
            }
        }
    }
    result
}

fn band(x: f32) -> Bounds {
    Bounds {
        l: x,
        r: x,
        t: 0.,
        b: 1.,
    }
}

fn column_guides(
    anchors: &[Anchor],
    all: &[Quad],
    writing: WritingFrame,
    minimum: usize,
) -> Vec<(ColumnBounds, serde_json::Value)> {
    let columns = fit_minimum(anchors, minimum);
    let mut guides: Vec<_> = columns.iter().map(|c| {
        let mut top=c.anchors.iter().map(|&i|anchors[i].bounds.t).fold(f32::INFINITY,f32::min);
        let mut bottom=c.anchors.iter().map(|&i|anchors[i].bounds.b).fold(f32::NEG_INFINITY,f32::max);
        let observed=[top,bottom];
        let mut right=c.intercept+c.slope*((top+bottom)/2.);
        let mut row_bounds=HashMap::<i32,Bounds>::new();
        for q in all {
            let b=Bounds::of(&writing.project(q));
            let x=c.intercept+c.slope*b.y();
            if b.w()<1.2*b.h() || b.l<x-2.2*c.height || b.r<x+c.height || b.h()>3.*c.height
                || columns.iter().any(|other|other.intercept+other.slope*b.y()>x+c.height && other.intercept+other.slope*b.y()<b.l) {continue;}
            if b.y()>=observed[0] && b.y()<=observed[1] {
                top=top.min(b.t);bottom=bottom.max(b.b);right=right.max(b.r);
            }
            if let Some((a,step))=c.rows {
                let n=((b.y()-a)/step).round() as i32;
                if n>=1 && (b.y()-a-step*n as f32).abs()<=0.45*step {row_bounds.entry(n).and_modify(|old|{
                    old.l=old.l.min(b.l);old.r=old.r.max(b.r);old.t=old.t.min(b.t);old.b=old.b.max(b.b);
                }).or_insert(b);}
            }
        }
        let mut drawn=Vec::new();
        if let Some((a,step))=c.rows {
            let ns:Vec<_>=c.anchors.iter().filter_map(|&i|anchors[i].ordinal.map(|n|n as i32)).collect();
            let (mut lo,mut hi)=(*ns.iter().min().unwrap(),*ns.iter().max().unwrap());
            while lo>1 && row_bounds.contains_key(&(lo-1)) {lo-=1;}
            while row_bounds.contains_key(&(hi+1)) {hi+=1;}
            for n in lo..=hi {
                if let Some(b)=row_bounds.get(&n) {top=top.min(b.t);bottom=bottom.max(b.b);right=right.max(b.r);}
            }
            for n in lo..=hi {
                let y=a+step*n as f32;
                let q=writing.unproject(&Bounds {l:c.intercept+c.slope*y,r:right,t:y,b:y}.quad());
                drawn.push(json!({"ordinal":n,"line":[q.0[0],q.0[1]],"observed_label":ns.contains(&n)}));
            }
        }
        // A neighbouring column's labels are outside this column's word area.
        if let Some(next)=columns.iter().filter(|other|other.intercept+other.slope*((top+bottom)/2.)>c.intercept+c.slope*((top+bottom)/2.)+c.height)
            .min_by(|a,b|a.intercept.total_cmp(&b.intercept)) {
            let width=next.anchors.iter().map(|&i|anchors[i].bounds.w()).fold(0.,f32::max);
            right=right.min((next.intercept+next.slope*top).min(next.intercept+next.slope*bottom)-width);
        }
        let bounds=ColumnBounds { right_slope: 0.,intercept:c.intercept,slope:c.slope,right,top,bottom};
        let q=writing.unproject(&bounds.quad());
        (bounds,json!({"quad":q.0,"rows":drawn,"display_only":minimum<3,"supports":c.anchors.len(),"measured_label_height":c.height,"observed_y_span":observed}))
    }).filter(|(b,_)| b.right>b.left(b.top).max(b.left(b.bottom))+1.).collect();
    // These are columns of ONE list, not independent little lists bounded by
    // whichever labels happened to read successfully. Share the observed list
    // extent, then refit widths against words throughout that entire extent.
    let top = guides
        .iter()
        .map(|(b, _)| b.top)
        .fold(f32::INFINITY, f32::min);
    let bottom = guides
        .iter()
        .map(|(b, _)| b.bottom)
        .fold(f32::NEG_INFINITY, f32::max);
    for (bounds, view) in &mut guides {
        bounds.top = top;
        bounds.bottom = bottom;
        let c = columns
            .iter()
            .find(|c| c.intercept == bounds.intercept && c.slope == bounds.slope)
            .unwrap();
        // Label rectangles can extend into a separately detected word. Fit
        // one separating line inside the observed label/word corridor before
        // enforcing it; do not give individual word crops an exemption.
        let projected: Vec<_> = all
            .iter()
            .map(|q| Bounds::of(&writing.project(q)))
            .collect();
        let mut shift = 0.0_f32;
        for word in &projected {
            let x = bounds.left(word.y());
            if word.y() < top
                || word.y() > bottom
                || word.w() < 2.2 * word.h()
                || word.l < x - 0.75 * c.height
                || word.l > x + c.height
            {
                continue;
            }
            let separate_label = projected.iter().any(|label| {
                let centre = (label.l + label.r) / 2.;
                label.w() <= 2.2 * label.h()
                    && label.h() <= 2. * c.height
                    && (label.y() - word.y()).abs() < 0.5 * word.h()
                    && centre < word.l
                    && centre < x
                    && centre >= x - 2.2 * c.height
            });
            if separate_label {
                shift = shift.max(bounds.left_limit(*word) - word.l);
            }
        }
        bounds.intercept -= shift;
        // The leftmost measured label pixel in this track, expressed at y=0.
        // Keep the entire box outside the preceding word domain at either end.
        view["label_left_intercept"] = json!(
            c.anchors
                .iter()
                .map(|&i| {
                    let label = anchors[i].bounds;
                    label.l - (bounds.slope * label.t).max(bounds.slope * label.b) - 1.
                })
                .reduce(f32::min)
        );
        view["separator_corridor_shift"] = json!(shift);
        view["label_gutter_width"] = json!(
            c.anchors
                .iter()
                .map(|&i| anchors[i].bounds.w())
                .fold(0., f32::max)
                + 0.75 * c.height
        );
        for q in all {
            let b = Bounds::of(&writing.project(q));
            let x = bounds.left(b.y());
            if b.y() >= top
                && b.y() <= bottom
                && b.w() >= 1.2 * b.h()
                && b.h() <= 3. * c.height
                && b.l >= x - 2.2 * c.height
                && b.r > x + c.height
                && !columns.iter().any(|other| {
                    other.intercept + other.slope * b.y() > x + c.height
                        && other.intercept + other.slope * b.y() < b.l
                })
            {
                bounds.right = bounds.right.max(b.r);
            }
        }
        if let Some(next) = columns
            .iter()
            .filter(|other| {
                other.intercept + other.slope * ((top + bottom) / 2.)
                    > bounds.left((top + bottom) / 2.) + c.height
            })
            .min_by(|a, b| a.intercept.total_cmp(&b.intercept))
        {
            let width = next
                .anchors
                .iter()
                .map(|&i| anchors[i].bounds.w())
                .fold(0., f32::max)
                + 0.75 * next.height;
            bounds.right = bounds.right.min(
                (next.intercept + next.slope * top).min(next.intercept + next.slope * bottom)
                    - width,
            );
        }
        view["quad"] = json!(writing.unproject(&bounds.quad()).0);
        view["shared_list_y_span"] = json!([top, bottom]);
        if let Some((a, step)) = c.rows {
            let lo = (((top - a) / step).ceil() as i32).max(1);
            let hi = ((bottom - a) / step).floor() as i32;
            view["rows"] = json!((lo..=hi).map(|n| {
                let y = a + step * n as f32;
                let q = writing.unproject(&Bounds {l:bounds.left(y),r:bounds.right,t:y,b:y}.quad());
                json!({"ordinal":n,"line":[q.0[0],q.0[1]],
                    "observed_label":c.anchors.iter().any(|&i| anchors[i].ordinal == Some(n as u32))})
            }).collect::<Vec<_>>());
        }
    }
    guides
}

pub(super) fn build(
    photo: &RgbImage,
    ordinary: &[(usize, Quad)],
    all: &[Quad],
    writing: WritingFrame,
    margin: f32,
    budget: &mut Budget,
    trace: bool,
    progress: &Stage<'_>,
    mut recognise: impl FnMut(&GrayImage) -> Result<LineRead, String>,
) -> Result<Grid, String> {
    let _time = crate::timing::span("phrase.label_grid");
    let initial_extra_calls = budget.ocrs;
    let initial_extra_pixels = budget.read_pixels;
    let mut early_whole_reads = 0usize;
    let mut grid = Grid {
        photo_size: Some(photo.dimensions()),
        decisions: trace.then(DecisionTrace::default),
        ..Grid::default()
    };
    let mut anchors = Vec::new();
    let mut display_anchors = Vec::new();
    let mut proposals = Vec::new();
    let mut spaced_prefixes = Vec::new();
    let mut dotted_prefixes = std::collections::HashSet::new();
    for (source, q) in ordinary {
        let bounds = Bounds::of(&writing.project(q));
        let f = writing.crop_frame(q, margin);
        crate::read_budget::pixels_ceil(f).map_err(str::to_owned)?;
        let crop = word_crop(photo, f, q, margin);
        if bounds.w() <= 2.2 * bounds.h() {
            progress.region(*source, q, RegionState::Reading);
            // This replaces this exact region's later ordinary whole OCR call.
            let _read_time = crate::timing::span("phrase.label_grid.whole_ocr");
            early_whole_reads += 1;
            let read = recognise(&crop)?;
            grid.cache.lock().unwrap().insert(key(&crop), read.clone());
            let accepted = numeric(&read);
            if read.confidence >= 0.5 && read.confidence.is_finite() {
                if let Some(ordinal) = numeric(&LineRead {
                    text: read.text.clone(),
                    confidence: 1.,
                }) {
                    display_anchors.push(Anchor {
                        source: *source,
                        bounds,
                        ordinal,
                        literal: read.text.clone(),
                        confidence: read.confidence,
                        split: None,
                    });
                }
            }
            DecisionTrace::push(&mut grid.decisions, || {
                json!({"rule":"grid_anchor_read", "status":"evaluated",
                "kind":"standalone", "source_observation":source, "quad":q.0,
                "literal":read.text,"confidence":read.confidence,"accepted":accepted.is_some(),
                "orientation_degrees":f.angle,"cost":"reused_whole_read",
                "reader_frame":{"cx":f.cx,"cy":f.cy,"width":f.w,"height":f.h,"angle_degrees":f.angle}})
            });
            if let Some(ordinal) = accepted {
                anchors.push(Anchor {
                    source: *source,
                    bounds,
                    ordinal,
                    literal: read.text,
                    confidence: read.confidence,
                    split: None,
                });
            }
        } else {
            let mut ink = source_ink(photo, q, f, &crop);
            strip_rules(&mut ink);
            let (removed_components, removed_pixels) = ink_width::filter_small(&mut ink);
            let dotted = dotted_prefix_ink(ink.clone());
            if dotted.is_some() {
                dotted_prefixes.insert(*source);
            }
            let proposal = dotted
                .or_else(|| prefix_ink(ink.clone()))
                .or_else(|| prefix_ink_ranked(ink.clone(), false));
            let ordinary_gap = proposal.is_some_and(|(p, g)| ordinary_letter_gap(&ink, p, g));
            if ordinary_gap {
                spaced_prefixes.push(*source);
            }
            DecisionTrace::push(&mut grid.decisions, || {
                json!({"rule":"grid_prefix_components","status":"evaluated",
                    "source_observation":source,"small_cutoff":ink_width::SMALL_PIXELS,
                    "connectivity":8,"removed_components":removed_components,
                    "removed_pixels":removed_pixels,"proposal_found":proposal.is_some(),"ordinary_letter_gap":ordinary_gap,
                    "mask_only":true,"recognition_pixels_changed":false})
            });
            if let Some((p, gap)) = proposal {
                proposals.push((*source, q.clone(), f, p, gap));
            }
        }
    }
    // Display anchors include dimmer standalone reads. Multiple aligned
    // numerals establish the rail before any isolated letter is tested.
    let standalone_columns = fit(&display_anchors);
    if standalone_columns.is_empty() {
        grid.find_row_entries(photo, ordinary, &anchors, writing, budget, progress, &mut recognise)?;
    }
    schedule(&mut proposals, &anchors, writing);
    DecisionTrace::push(&mut grid.decisions, || {
        json!({"rule":"grid_prefix_schedule","status":"evaluated",
        "policy":"unsupported_coherent_track_first","proposals":proposals.iter().map(|p|json!({
            "source_observation":p.0,"quad":writing.unproject(&from_crop(p.3,p.2,writing).quad()).0
        })).collect::<Vec<_>>()})
    });
    let all_proposals = proposals.clone();
    let mut read_sources = Vec::new();
    let mut uncertain_numerals = HashMap::new();
    let mut letter_prefixes = Vec::new();
    for (source, q, f, p, gap) in proposals {
        let pad = 0.15 * p.h();
        let l = (p.l - pad).floor().max(0.) as u32;
        let t = (p.t - pad).floor().max(0.) as u32;
        let r = (p.r + pad.min(gap / 2.)).ceil().min(f.w.round()) as u32;
        let b = (p.b + pad).ceil().min(f.h.round()) as u32;
        if r <= l || b <= t {
            continue;
        }
        if let Err(reason) = budget.crop(u64::from(r - l) * u64::from(b - t)) {
            DecisionTrace::push(&mut grid.decisions, || {
                json!({"rule":"grid_prefix_read",
                "source_observation":source,"status":"skipped","reason":reason})
            });
            break;
        }
        budget.ocr()?;
        let whole = word_crop(photo, f, &q, margin);
        let crop = image::imageops::crop_imm(&whole, l, t, r - l, b - t).to_image();
        let _read_time = crate::timing::span("phrase.label_grid.prefix_ocr");
        let read = recognise(&crop)?;
        let candidate = numeric(&read);
        let word_box = Bounds::of(&writing.project(&q));
        let already_labeled = candidate.is_some()
            && standalone_columns.iter().any(|column| {
                column.anchors.iter().any(|&k| {
                    let a = &display_anchors[k];
                    let mark = a.bounds;
                    a.ordinal.is_some()
                        && word_box.l >= mark.r
                        && word_box.l - mark.r <= 2.5 * mark.h()
                        && (mark.y() - word_box.y()).abs() < 0.65 * mark.h()
                })
            });
        // Preserve the read budget and ordering. This veto only decides
        // whether to apply the proposed cut to this very observation.
        let accepted = candidate.filter(|_| !already_labeled);
        if already_labeled {
            letter_prefixes.push(source);
        }

        let literal = read.text.trim();
        let digits = literal.strip_suffix('.').unwrap_or(literal);
        if accepted.is_none() && !already_labeled && !spaced_prefixes.contains(&source)
            && !digits.is_empty() && digits.len() <= 2 && digits.bytes().all(|c| c.is_ascii_digit())
            && let Ok(number) = digits.parse::<u32>()
        {
            uncertain_numerals.insert(source, (number, digits.len()));
        }
        if read.confidence.is_finite()
            && read.confidence >= 0.9
            && !literal.is_empty()
            && literal.bytes().all(|b| b.is_ascii_alphabetic())
        {
            letter_prefixes.push(source);
        }
        read_sources.push(source);
        let bounds = from_crop(p, f, writing);
        let (rx, ry) = turn(
            (l + r) as f32 / 2. - whole.width() as f32 / 2.,
            (t + b) as f32 / 2. - whole.height() as f32 / 2.,
            f.angle,
        );
        DecisionTrace::push(&mut grid.decisions, || {
            json!({"rule":"grid_prefix_read",
            "source_observation":source,"status":"evaluated","quad":writing.unproject(&bounds.quad()).0,
            "literal":read.text,"confidence":read.confidence,"accepted":accepted.is_some(),
            "orientation_degrees":f.angle,"pixels":(r-l)*(b-t),"already_labeled":already_labeled,
            "reader_frame":{"cx":f.cx+rx,"cy":f.cy+ry,"width":r-l,"height":b-t,"angle_degrees":f.angle}})
        });
        if let Some(ordinal) = accepted {
            let corrected = if ordinal.is_some() && literal.ends_with('.') {
                confirmed_period_gap(source_ink(photo, &q, f, &whole), digits.len(), p)
            } else {
                None
            };
            let (p, gap) = corrected.unwrap_or((p, gap));
            let bounds = from_crop(p, f, writing);
            let mut word = Bounds::of(&writing.project(&q));
            let cut = from_crop(
                Bounds {
                    l: p.r + gap / 2.,
                    r: p.r + gap / 2.,
                    t: 0.,
                    b: 1.,
                },
                f,
                writing,
            )
            .l;
            word.l = cut;
            anchors.push(Anchor {
                source,
                bounds,
                ordinal,
                literal: read.text,
                confidence: read.confidence,
                split: Some((cut, word)),
            });
        }
    }
    let _fit_time = crate::timing::span("phrase.label_grid.fit");
    let mut unverified_digit = None;
    // A single bare digit cut out of a page of otherwise unnumbered writing
    // can be the first letter of a word. Compare the whole observation while
    // the original pixels are available, before installing a permanent cut.
    if let [a] = anchors.as_slice()
        && a.split.is_some()
        && a.literal.trim().bytes().all(|b| b.is_ascii_digit())
        && display_anchors.is_empty()
        && !dotted_prefixes.contains(&a.source)
        && let Some((_, q, frame, _, _)) = all_proposals.iter().find(|p| p.0 == a.source)
    {
        let keep_whole = if budget.crop(crate::read_budget::pixels_ceil(*frame)?).is_ok() {
            budget.ocr()?;
            let crop = word_crop(photo, *frame, q, margin);
            let read = recognise(&crop)?;
            let literal = read.text.trim();
            let whole_word = read.confidence >= 0.9 && read.confidence > a.confidence
                && literal.len() >= 2 && literal.bytes().all(|b| b.is_ascii_alphabetic());
            DecisionTrace::push(&mut grid.decisions, || {
                json!({"rule":"isolated_numeric_prefix","source_observation":a.source,
                       "whole_literal":literal,"whole_confidence":read.confidence,
                       "prefix_confidence":a.confidence,"kept_whole_word":whole_word})
            });
            grid.cache.lock().unwrap().insert(key(&crop), read);
            whole_word
        } else {
            // Keep the observation available while fitting separators. The other
            // rows can still establish that this glyph occupies a label gutter.
            if a.literal.trim().len() == 1 {
                unverified_digit = Some((a.source, a.bounds));
            }
            false
        };
        if keep_whole {
            letter_prefixes.push(a.source);
            anchors.clear();
        }
    }
    display_anchors.extend(anchors.iter().filter(|a| a.split.is_some()).cloned());
    let mut columns = fit(&anchors);
    // The same two-anchor, spatially fitted grid that is drawn is enforced.
    // Confidence of an individual later label cannot exempt its gutter.
    let mut guides = column_guides(&display_anchors, all, writing, 2);
    let dot_gaps = dots::reconcile(
        photo,
        all,
        writing,
        &mut guides,
        &mut grid.decisions,
        &anchors,
    );
    if let Some((source, bounds)) = unverified_digit {
        let y = bounds.y();
        let cx = (bounds.l + bounds.r) * 0.5;
        let in_numbered_margin = guides.iter().any(|(guide, view)| {
            view["method"] == "dot_track_boundary"
                && (guide.top..=guide.bottom).contains(&y)
                && view["label_gutter_width"].as_f64().is_some_and(|width| {
                    let edge = guide.left(y);
                    (edge - width as f32..=edge).contains(&cx)
                })
        });
        DecisionTrace::push(&mut grid.decisions, || json!({
            "rule":"isolated_numeric_prefix", "source_observation":source,
            "reason":"whole_read_budget", "in_measured_label_gutter":in_numbered_margin,
            "kept_whole_word":!in_numbered_margin
        }));
        if !in_numbered_margin {
            letter_prefixes.push(source);
            anchors.clear();
            display_anchors.clear();
        }
    }
    layout::complete(
        &mut guides,
        all,
        writing,
        &all_proposals,
        !anchors.is_empty(),
        &letter_prefixes,
        &spaced_prefixes,
    );
    let (occupied_columns, traversal) = rows::reconcile(
        &mut guides,
        all,
        &display_anchors,
        writing,
        &mut grid.decisions,
    );
    let has_unused_column = occupied_columns < guides.len();
    // With a number measured in every row, reserve the actual label width
    // over the full column. The estimated allowance for unread labels can
    // otherwise take a final letter from the preceding word column.
    for (column, view) in guides.iter_mut().take(occupied_columns).skip(1) {
        if let Some(width) = layout::measured_gutter_width(*column, view, &anchors, writing) {
            view["label_gutter_width"] = json!(width);
        }
    }
    for (column, view) in &mut guides[occupied_columns..] {
        // Here the second track consists of measured printed labels. Its
        // actual left edge bounds the writing, including long word endings.
        if let Some(edge) = view["label_left_intercept"].as_f64() {
            view["label_gutter_width"] = json!(column.intercept - edge as f32);
        }
    }
    layout::extend_right_domains(&mut guides, photo, writing, all);
    // An unused printed column still supplies the preceding column's right limit.
    guides.truncate(occupied_columns);
    let unsupported = guides
        .iter()
        .any(|(_, v)| v["method"] == "estimated_word_starts");
    if unsupported || guides.iter().any(|(_, v)| v["row_fit"]["accepted"] != true) {
        DecisionTrace::push(&mut grid.decisions, || {
            json!({
                "rule":"grid_layout_fallback","status":"evaluated",
                "reason":if unsupported {"column_without_label_separation_evidence"}else{"unresolved_complete_cell_layout"},
                "candidate_guides":guides.iter().map(|(_,v)|v).collect::<Vec<_>>(),
                "enforced":false,"fallback":"ordinary_boxes_and_local_read_prefixes",
                "global_width_cuts":false,"global_exclusion":false
            })
        });
        for &(source, q, frame, prefix, gap) in &all_proposals {
            if read_sources.contains(&source) {
                continue;
            }
            let mark = from_crop(prefix, frame, writing);
            let start = from_crop(band(prefix.r), frame, writing).l;
            let end = from_crop(band(prefix.r + gap), frame, writing).l;
            let (left, rule, measured_gap) = if let Some(&(dot_end, word_start)) = dot_gaps.get(&source) {
                let (start, end) = (start.max(dot_end), end.min(word_start));
                if end <= start {
                    continue;
                }
                ((start + end) / 2., "grid_local_dot_gap", [start, end])
            } else {
                if letter_prefixes.contains(&source) {
                    continue;
                }
                let mut matches = columns.iter().filter_map(|column|
                    adjacent_prefix_separator(column, &anchors, mark, start..end));
                let Some(cut) = matches.next() else { continue; };
                if matches.next().is_some() {
                    continue;
                }
                // Other rows can propose a separator on an incomplete page.
                // The current photograph must independently separate two ink
                // colours there before we remove any part of this observation.
                let crop = word_crop(photo, frame, &q, margin);
                let ink = source_ink(photo, &q, frame, &crop);
                let colour_gap = super::cuts::measured_ink_colour_gap(photo, frame, &ink)
                    .map(|(l, r)| (from_crop(band(l as f32), frame, writing).l,
                                   from_crop(band(r as f32), frame, writing).l));
                let accepted = colour_gap.is_some_and(|(l, r)| l <= cut && cut <= r);
                DecisionTrace::push(&mut grid.decisions, || json!({
                    "rule":"grid_adjacent_label_colour", "source_observation":source,
                    "predicted_cut":cut,"source_gap":[start,end],"colour_gap":colour_gap,
                    "accepted":accepted
                }));
                if !accepted {
                    continue;
                }
                (cut, "grid_adjacent_prefix_gap", [start, end])
            };
            let mut word = Bounds::of(&writing.project(&q));
            word.l = left;
            grid.limits.push(Limit {
                left,
                word,
                label: None,
            });
            DecisionTrace::push(&mut grid.decisions, || {
                json!({
                    "rule":rule,"source_observation":source,
                    "measured_gap":measured_gap,"boundary_x":left
                })
            });
        }
        guides.clear();
        // A local numeric prefix and its actual source gap remain valid.
        // An unresolved global model cannot supply inferred cuts/envelopes.
        columns.clear();
    } else {
        grid.traversal = traversal;
    }
    grid.columns = guides.iter().map(|(b, _)| *b).collect();
    grid.row_centres = guides
        .iter()
        .map(|(column, v)| {
            let mut ys: Vec<f32> = v["rows"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|row| {
                    let p: (f32, f32) = serde_json::from_value(row["line"][0].clone()).unwrap();
                    writing.project(&Quad([p; 4])).0[0].1
                })
                .collect();
            ys.sort_by(f32::total_cmp);
            ys.dedup_by(|a, b| (*a - *b).abs() < 1.);
            if v["row_fit"]["accepted"] != true {
                cells::complete_rows(&mut ys, *column);
            }
            ys
        })
        .collect();
    for ((column, view), centres) in guides.iter_mut().zip(&grid.row_centres) {
        if let Some(rows) = view["rows"].as_array_mut() {
            for &y in centres {
                if rows.iter().any(|row| {
                    let p: (f32, f32) = serde_json::from_value(row["line"][0].clone()).unwrap();
                    (writing.project(&Quad([p; 4])).0[0].1 - y).abs() < 1.
                }) {
                    continue;
                }
                let q = writing.unproject(&Quad([
                    (column.left(y), y),
                    (column.right_at(y), y),
                    (column.right_at(y), y),
                    (column.left(y), y),
                ]));
                rows.push(json!({"line":[q.0[0],q.0[1]],"ordinal":null,"observed_label":false,"extrapolated":true}));
            }
        }
    }
    if has_unused_column && guides.len() == 1 {
        if let Some(&first) = grid.row_centres[0].first() {
            grid.occupied_list_top = Some((guides[0].0.top, first));
        }
    }
    grid.gutters = guides
        .iter()
        .map(|(b, v)| (*b, v["label_gutter_width"].as_f64().unwrap() as f32))
        .collect();
    grid.install_cells(&guides, &anchors, writing);
    grid.install_local_prefixes(&anchors, &columns, writing);
    // Cross-row geometry can corroborate an UNREAD prefix, but never override
    // a failed literal read. It still needs a local source-mask gap, matching
    // label dimensions, a unique column, and contiguous observed word rows.
    for (source, q, f, p, gap) in all_proposals {
        let b = from_crop(p, f, writing);
        if read_sources.contains(&source) {
            // A prefix too uncertain to establish a column can still identify
            // the ink split by its gutter once independent rows establish it.
            // A digit mismatch never changes the ordinal. It only locates
            // a numeral when its centre is already on the label side.
            if let Some(&(number, digits)) = uncertain_numerals.get(&source) {
                for (column, view) in &guides {
                    let edge = column.left(b.y());
                    if !(b.l < edge && edge < b.r) || view["row_fit"]["accepted"] != true {
                        continue;
                    }
                    let ordinal = view["rows"].as_array().into_iter().flatten().find(|r|
                        r["source_observations"].as_array().is_some_and(|ids|
                            ids.iter().any(|i| i.as_u64() == Some(source as u64))))
                        .and_then(|r| r["ordinal"].as_u64());
                    let Some(n) = ordinal else { continue };
                    if u64::from(number) != n
                        && !(digits == 2 && n >= 10 && (b.l + b.r) * 0.5 < edge) {
                        continue;
                    }
                    let left = from_crop(band(p.r + gap / 2.), f, writing).l;
                    let mut word = Bounds::of(&writing.project(&q));
                    word.l = left;
                    grid.limits.push(Limit { left, word, label: None });
                    DecisionTrace::push(&mut grid.decisions, || json!({
                        "rule":"numeral_crossing_gutter","source_observation":source,
                        "ordinal":n,"read_number":number,"boundary_x":left,"extra_ocr_calls":0}));
                    break;
                }
            }
            continue;
        }
        let candidates: Vec<_> = columns
            .iter()
            .filter(|c| {
                let Some((origin, step)) = c.rows else {
                    return false;
                };
                let width = median(c.anchors.iter().map(|&i| anchors[i].bounds.w()).collect());
                let n = ((b.y() - origin) / step).round() as i32;
                if n < 1
                    || (b.y() - origin - step * n as f32).abs() > 0.4 * step
                    || (b.r - c.intercept - c.slope * b.y()).abs() > 0.4 * c.height
                    || b.h() < 0.7 * c.height
                    || b.h() > 1.3 * c.height
                    || b.w() < 0.75 * width
                    || b.w() > 1.5 * width
                {
                    return false;
                }
                let nearest = c
                    .anchors
                    .iter()
                    .filter_map(|&i| anchors[i].ordinal.map(|n| n as i32))
                    .min_by_key(|a| (a - n).abs())
                    .unwrap();
                (nearest.min(n)..=nearest.max(n)).all(|row| {
                    all.iter()
                        .filter(|q| {
                            let w = Bounds::of(&writing.project(q));
                            let x = c.intercept + c.slope * w.y();
                            (w.y() - origin - step * row as f32).abs() <= 0.45 * step
                                && w.w() >= 1.2 * w.h()
                                && w.h() >= 0.6 * c.height
                                && w.h() <= 3. * c.height
                                && w.l >= x - 2.2 * c.height
                                && w.r > x + c.height
                                && !columns.iter().any(|other| {
                                    other.intercept + other.slope * w.y() > x + c.height
                                        && other.intercept + other.slope * w.y() < w.l
                                })
                        })
                        .count()
                        == 1
                })
            })
            .collect();
        // A column fitted to single-digit labels predicts their right edges.
        // A second digit moves that edge, but the numeral still starts at the
        // same margin. Use the row's own terminal period and following gap
        // when independently numbered rows corroborate that left margin.
        let measured_margin = candidates.is_empty()
            && dotted_prefixes.contains(&source)
            && !letter_prefixes.contains(&source)
            && guides.iter().enumerate().any(|(index, (column, view))| {
                b.l < column.left(b.y()) && column.left(b.y()) < b.r
                    && view["label_left_intercept"].is_number()
                    && view["dot_reconciliation"]["measured_dot_edges"].as_array().is_none_or(Vec::is_empty)
                    && view["row_fit"]["accepted"] == true
                    && view["word_layout_members"].as_array().is_some_and(|ids|
                        ids.iter().any(|id| id.as_u64() == Some(source as u64)))
                    && grid.matches_numbered_margin(index, b, &anchors)
            });
        // A two-digit numeral can project beyond a separator fitted to
        // periods on earlier rows. Keep the column fit, and use this row's
        // own period and clear following gap for its word crop.
        let protruding_period = dotted_prefixes.contains(&source)
            && !letter_prefixes.contains(&source)
            && gap >= 0.25 * b.h()
            && guides.iter().enumerate().any(|(i, (column, view))| {
                let edge = column.left(b.y());
                let row = grid.row_centres[i].iter().position(|&y| (y - b.y()).abs() < b.h() * 0.5);
                view["row_fit"]["accepted"] == true
                    && view["method"] == "dot_track_boundary"
                    && row.and_then(|r| view["rows"][r]["ordinal"].as_u64()).is_some_and(|n| n >= 10)
                    && b.l + 0.4 * b.h() < edge
                    && (0. ..0.75 * b.h()).contains(&(b.r - edge))
            });
        // Crossing from 9 to 10 widens the label. The column boundary
        // fitted to single digits can run through the next two labels.
        // Compare a fresh prefix with a read, dotted numeral of the same
        // length in this column, using the original detector coordinates.
        let same_number_field = !letter_prefixes.contains(&source)
            && !spaced_prefixes.contains(&source)
            && gap >= 0.25 * b.h()
            && guides.iter().any(|(column, view)| {
                let edge = column.left(b.y());
                if view["row_fit"]["accepted"] != true || !(b.l..b.r).contains(&edge) {
                    return false;
                }
                adjacent_number_field(view, source, b, &anchors)
            });
        let aligned_start = !spaced_prefixes.contains(&source)
            && !letter_prefixes.contains(&source)
            && gap > b.w()
            && guides.iter().any(|(guide, view)| {
                view["row_fit"]["accepted"] == true
                    && (b.l..b.r).contains(&guide.left(b.y()))
                    && measured_word_start(view, source, b, from_crop(band(p.r + gap), f, writing).l, &anchors, all, writing)
            });
        let supported = candidates.len() == 1 || measured_margin || protruding_period || same_number_field || aligned_start;
        DecisionTrace::push(&mut grid.decisions, || {
            json!({"rule":"grid_cross_row_prefix","status":"evaluated",
            "source_observation":source,"applied":supported,"matching_columns":candidates.len(),
            "literal_read":false,"reason":if aligned_start {"gap_before_aligned_word_starts"} else if same_number_field {"measured_adjacent_two_digit_field"} else if protruding_period {"two_digit_cell_and_local_period"} else if measured_margin {"numbered_left_margin_and_measured_period"} else if supported {"unique_indexed_column_and_local_gap"} else {"insufficient_or_competing_geometry"},
            "label_quad":writing.unproject(&b.quad()).0})
        });
        if supported {
            let left = from_crop(band(p.r + gap / 2.), f, writing).l;
            let mut word = Bounds::of(&writing.project(&q));
            word.l = left;
            grid.limits.push(Limit {
                left,
                word,
                label: None,
            });
        }
    }
    grid.right_limits = trailing_limits(photo, all, &anchors, &columns, writing, margin);
    let bounds: Vec<_> = all
        .iter()
        .map(|q| {
            let (q, _, _) = grid.constrain(q, writing, 0.);
            Bounds::of(&writing.project(&q))
        })
        .collect();
    for c in &columns {
        let Some((origin, step)) = c.rows else {
            continue;
        };
        let mut rows: HashMap<i32, Vec<Bounds>> = HashMap::new();
        for &b in &bounds {
            let n = ((b.y() - origin) / step).round() as i32;
            let x = c.intercept + c.slope * b.y();
            // A merged label (e.g. 8. choice) must not end the row sequence.
            if n >= 1
                && (b.y() - origin - step * n as f32).abs() <= 0.45 * step
                && b.w() >= 1.2 * b.h()
                && b.h() >= 0.6 * c.height
                && b.h() <= 3. * c.height
                && b.r > x + c.height
                && b.l >= x - 2.2 * c.height
                && !columns.iter().any(|other| {
                    let ox = other.intercept + other.slope * b.y();
                    ox > x + c.height && ox < b.l
                })
            {
                rows.entry(n).or_default().push(b);
            }
        }
        let ns: Vec<_> = c
            .anchors
            .iter()
            .filter_map(|&k| anchors[k].ordinal.map(|n| n as i32))
            .collect();
        let (mut lo, mut hi) = (*ns.iter().min().unwrap(), *ns.iter().max().unwrap());
        if (lo..=hi).any(|n| rows.get(&n).map_or(0, Vec::len) != 1) {
            continue;
        }
        while lo > 1 && rows.get(&(lo - 1)).is_some_and(|r| r.len() == 1) {
            lo -= 1;
        }
        while rows.get(&(hi + 1)).is_some_and(|r| r.len() == 1) {
            hi += 1;
        }
        let selected: Vec<_> = (lo..=hi).map(|n| rows[&n][0]).collect();
        let e = Bounds {
            l: selected.iter().map(|b| b.l).fold(f32::INFINITY, f32::min),
            r: selected
                .iter()
                .map(|b| b.r)
                .fold(f32::NEG_INFINITY, f32::max),
            t: selected.iter().map(|b| b.t).fold(f32::INFINITY, f32::min) - 0.25 * c.height,
            b: selected
                .iter()
                .map(|b| b.b)
                .fold(f32::NEG_INFINITY, f32::max)
                + 0.25 * c.height,
        };
        // A later row-compatible detection across a gap is evidence against a
        // terminal boundary, not an excuse to silently remove that detection.
        let bottom_supported = ns.contains(&hi) && !rows.keys().any(|n| *n > hi);
        // All rows from the observed 1 through the observed 12 or 24
        // contain distinct word bodies. One line after an empty row in
        // that same column is outside the list. A later group can instead
        // be another section of the phrase.
        let isolated_after_complete_list = lo == 1
            && matches!(hi, 12 | 24)
            && ns.contains(&1)
            && ns.contains(&hi)
            && bounds
                .iter()
                .filter(|b| {
                    b.t > e.b + 0.5 * step
                        && b.w() > b.h()
                        && b.r.min(e.r) - b.l.max(e.l) > 0.5 * b.w()
                })
                .count()
                == 1;
        grid.envelopes.push(Envelope {
            bounds: e,
            step,
            top_supported: lo == 1,
            bottom_supported,
            terminal_label: ns.contains(&hi),
            isolated_after_complete_list,
        });
    }
    grid.measure_numbered_ink(photo, ordinary, &display_anchors, writing);
    drop(_fit_time);
    DecisionTrace::push(&mut grid.decisions, || {
        json!({"rule":"label_grid","status":"evaluated",
        "writing_angle_degrees":writing.angle_or(0.),"authority_support":2,
        "shared_list_extent":true,"drawn_grid_is_enforced":true,
        "early_whole_reads":early_whole_reads,
        "extra_ocr_calls":budget.ocrs-initial_extra_calls,
        "extra_read_pixels":budget.read_pixels-initial_extra_pixels,"label_classifier_calls":0,
            "display_guides":guides.iter().map(|(_,v)|v).collect::<Vec<_>>(),
            "enforced_columns":guides.iter().map(|(c,v)|json!({"quad":writing.unproject(&c.quad()).0,
                "estimated":v.get("estimated").and_then(|v|v.as_bool()).unwrap_or(false),
                "method":v.get("method").cloned().unwrap_or(json!("label_track")),
                "word_layout_members":v.get("word_layout_members"),
                "assignment":"centre_or_word_height_overlap","width_limits_apply_to_all_assigned_boxes":true,
                "height_clipping":false})).collect::<Vec<_>>(),
            "label_gutters":grid.gutters.iter().map(|(c,width)| {
                let q = Quad([(c.left(c.top)-width,c.top),(c.left(c.top),c.top),
                    (c.left(c.bottom),c.bottom),(c.left(c.bottom)-width,c.bottom)]);
                json!({"quad":writing.unproject(&q).0,"rule":"inside_label_gutter"})
            }).collect::<Vec<_>>(),
            "display_anchor_min_confidence":0.5,"display_support":2,
            "anchors":anchors.iter().map(|a|json!({"source_observation":a.source,
                "quad":writing.unproject(&a.bounds.quad()).0,"ordinal":a.ordinal,
                "literal":a.literal,"confidence":a.confidence})).collect::<Vec<_>>(),
            "columns":columns.iter().map(|c|json!({"anchor_indices":c.anchors,
                "label_right_x_intercept":c.intercept,"label_right_x_per_y":c.slope,
                "ordinal_y_fit":c.rows})).collect::<Vec<_>>(),
            "cuts":grid.limits.iter().map(|l|json!({"left":l.left,"word_quad":writing.unproject(&l.word.quad()).0,
                "evidence":if l.label.is_some(){"read_prefix"}else{"cross_row_geometry"}})).collect::<Vec<_>>(),
            "trailing_cuts":grid.right_limits.iter().map(|l|json!({"right":l.right,"word_quad":writing.unproject(&l.word.quad()).0,
                "rule":"supported_next_column_local_gap"})).collect::<Vec<_>>(),
            "envelopes":grid.envelopes.iter().map(|e|json!({"quad":writing.unproject(&e.bounds.quad()).0,
            "row_step":e.step,"top_supported":e.top_supported,"bottom_supported":e.bottom_supported,
            "terminal_label":e.terminal_label,"isolated_after_complete_list":e.isolated_after_complete_list,
            "below_boundary_requires_prose_or_wide_line":!e.isolated_after_complete_list})).collect::<Vec<_>>()
        })
    });
    Ok(grid)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod strip_tests {
    use super::*;

    #[test]
    fn clipping_a_corner_cannot_enclose_the_row_below_a_sloping_word() {
        let word = Quad([(3., 0.), (9., 3.), (10., 4.), (0., 8.)]);
        let clipped = clip_to_strip(&word, 0.1, 10.);
        assert!(clipped.0.iter().all(|p| p.0 >= 0.1));
        assert!(crate::split::inside(&clipped.0, 4., 3.));
        assert!(!crate::split::inside(&clipped.0, 9., 7.));
    }
}
