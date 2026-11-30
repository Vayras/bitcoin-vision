//! Recover fragmented handwriting from the photo when numbered rails survive
//! but word contours do not establish a complete layout.
use super::*;

#[derive(Debug)]
pub(super) struct MeasuredRow {
    pub(super) word: Quad,
    pub(super) ordinal: u32,
    label: Option<Quad>,
    members: Vec<Quad>,
}

pub(super) fn measure(
    photo: &RgbImage,
    writing: WritingFrame,
    left: f32,
    right: f32,
    mid: f32,
    pitch: f32,
    height: f32,
    slope: f32,
    contrast: i32,
    seed: Option<Bounds>,
) -> Option<Bounds> {
    let reach = if seed.is_some() { 1.3 } else { 0.9 } * pitch;
    let region = Bounds {
        l: left,
        t: mid - reach + (slope * (right - left)).min(0.),
        r: right,
        b: mid + reach + (slope * (right - left)).max(0.),
    };
    if region.w() < height || region.w() * region.h() > crate::read_budget::MAX_READ_PIXELS as f32 {
        return None;
    }
    let q = writing.unproject(&region.quad());
    let f = writing.frame_of(&q);
    let crop = level_crop_in(photo, f);
    if crop.width() < 3 || crop.height() < 3 {
        return None;
    }
    let mask = imageproc::contrast::adaptive_threshold(
        &crop,
        (height * 0.6).round().max(1.) as u32,
        contrast,
    );
    let mut ink: Vec<Vec<bool>> = mask
        .rows()
        .map(|r| r.map(|v| v[0] == 0).collect())
        .collect();
    let x0 = (region.l + region.r - crop.width() as f32) * 0.5;
    let y0 = region.y() - crop.height() as f32 * 0.5;
    if let Some(b) = seed {
        let cx = (region.l + region.r) * 0.5;
        let cy = region.y();
        ruling::strip_different_ink(photo, f, Bounds {
            l: b.l - cx, r: b.r - cx, t: b.t - cy, b: b.b - cy,
        }, &mut ink);
    }
    ruling::strip_context_rules(photo, f, &mut ink);
    strip_rules(&mut ink);
    if let Some(b) = seed {
        // A descender touching the next word joins both words into one
        // component. Allocate its pixels along connected strokes from the
        // two word bodies before measuring the extent of this row.
        let bands: Vec<_> = (0..crop.height()).map(|y| {
            let phase = (y0 + y as f32 - b.y()) / pitch;
            let row = phase.round();
            ((phase - row).abs() <= 0.18 && row.abs() <= 1.).then(|| (row + 1.) as usize)
        }).collect();
        let mask = GrayImage::from_fn(crop.width(), crop.height(), |x, y|
            image::Luma([u8::from(ink[y as usize][x as usize])]));
        let ownership = crate::ink_partition::partition_ink(&mask, &bands, true);
        for (dark, owner) in ink.iter_mut().flatten().zip(ownership.owner) {
            if owner == 1 || owner == 3 { *dark = false; }
        }
    }
    let c = ink_width::label_components(&ink);
    let mut small = Vec::new();
    let mut bodies = Vec::new();
    let broad_seed = seed.filter(|s| !small_contour(*s, pitch));
    for (id, (&size, &[l, t, r, b])) in c.sizes.iter().zip(&c.bounds).enumerate().skip(1) {
        if t == 0 || b == crop.height() as usize || (size as f32) < 0.008 * height * height {
            continue;
        }
        let part = Bounds {
            l: x0 + l as f32,
            t: y0 + t as f32,
            r: x0 + r as f32,
            b: y0 + b as f32,
        };
        let row_y = mid + slope * ((part.l + part.r) / 2. - left);
        if (part.y() - row_y).abs() > 0.46 * pitch
            || part.h() > if broad_seed.is_some() { 1.5 * pitch } else { 1.3 * pitch }
            || part.w() > 45. * part.h()
        {
            continue;
        }
        if part.h() > 0.31 * height {
            if let Some(source) = broad_seed {
                // A short but broad detector box could already contain a whole
                // word. Widen it only if one stroke crosses the word body and
                // rises or falls on both sides beyond the detector. A printed
                // baseline running out of the box cannot establish that.
                let margin = 0.15 * source.h();
                if part.l >= source.l - margin || part.r <= source.r + margin
                    || part.t > source.b || part.b < source.t {
                    continue;
                }
                // A flourish can taper to a thin tip. Compare the ink at each
                // proposed end with the same stroke inside the detector.
                let left_end = (part.l + source.l - margin) * 0.5;
                let right_end = (part.r + source.r + margin) * 0.5;
                let mut range = [(usize::MAX, 0usize); 2];
                let mut core = Vec::new();
                let mut tips: [Vec<u8>; 2] = Default::default();
                let mut paper = Vec::new();
                for y in t..b {
                    for x in l..r {
                        let px = x0 + x as f32;
                        let py = y0 + y as f32;
                        let value = crop.get_pixel(x as u32, y as u32)[0];
                        let inside = (source.l..=source.r).contains(&px)
                            && (source.t..=source.b).contains(&py);
                        if inside { paper.push(value); }
                        if c.ids[y * crop.width() as usize + x] != id { continue; }
                        if inside { core.push(value); }
                        if px < left_end { tips[0].push(value); }
                        if px > right_end { tips[1].push(value); }
                        let side = if px < source.l - margin { 0 }
                            else if px > source.r + margin { 1 }
                            else { continue; };
                        range[side].0 = range[side].0.min(y);
                        range[side].1 = range[side].1.max(y);
                    }
                }
                if core.is_empty() || (core.len() as f32) < 0.5 * source.w()
                    || range.iter().any(|&(lo, hi)| (hi.saturating_sub(lo) as f32) < 0.30 * source.h()) {
                    continue;
                }
                let quartile = core.len() / 4;
                let pen = *core.select_nth_unstable(quartile).1;
                let upper = 3 * paper.len() / 4;
                let background = *paper.select_nth_unstable(upper).1;
                let threshold = pen + background.saturating_sub(pen) / 4;
                if tips.iter().any(|tip| tip.iter().filter(|&&v| v <= threshold).take(3).count() < 3) {
                    continue;
                }
            }
            bodies.push(part);
        } else if part.y() < row_y {
            small.push(part);
        }
    }
    bodies.sort_by(|a, b| a.l.total_cmp(&b.l));
    let (&first, rest) = bodies.split_first()?;
    if first.l - left > 2.3 * pitch {
        return None;
    }
    let mut word = first;
    for &b in rest {
        if b.l - word.r > 1.35 * height {
            break;
        }
        word.t = word.t.min(b.t);
        word.b = word.b.max(b.b);
        word.r = word.r.max(b.r);
    }
    if word.w() < 1.15 * height {
        return None;
    }
    for b in small {
        if b.l >= word.l - height * 0.1
            && b.r <= word.r + height * 0.1
            && b.b >= word.t - height * 0.6
        {
            word.t = word.t.min(b.t);
            word.l = word.l.min(b.l);
            word.r = word.r.max(b.r);
        }
    }
    // One source pixel of sampling uncertainty at the measured ink edges.
    word.l = (word.l - 1.).max(left);
    word.r = (word.r + 1.).min(right);
    word.t -= 1.;
    word.b += 1.;
    Some(word)
}

pub(super) fn small_contour(b: Bounds, pitch: f32) -> bool {
    b.h() < 0.25 * pitch || (b.h() < 0.45 * pitch && b.w() < pitch)
}

/// A valid read near the rail can belong to an unrelated footer. Use the
/// longest increasing sequence of physical labels and allow the next gap to
/// differ from the preceding gap. Handwriting can move to every other rule.
fn consistent_marks<'a>(mut marks: Vec<&'a Anchor>, height: f32) -> Vec<&'a Anchor> {
    marks.sort_by(|a, b| a.bounds.y().total_cmp(&b.bounds.y()));
    let mut paths: Vec<Vec<usize>> = Vec::new();
    for (j, b) in marks.iter().enumerate() {
        let mut path = (0..j)
            .filter(|&i| {
                let a = marks[i];
                let steps = b.ordinal.unwrap() as i32 - a.ordinal.unwrap() as i32;
                if steps <= 0 {
                    return false;
                }
                let gap = (b.bounds.y() - a.bounds.y()) / steps as f32;
                (0.85 * height..6. * height).contains(&gap)
            })
            .map(|i| &paths[i])
            .max_by_key(|p| p.len())
            .cloned()
            .unwrap_or_default();
        path.push(j);
        paths.push(path);
    }
    paths
        .into_iter()
        .max_by_key(Vec::len)
        .unwrap_or_default()
        .into_iter()
        .map(|i| marks[i])
        .collect()
}

fn label_contrast(photo: &RgbImage, writing: WritingFrame, mark: &Anchor) -> f32 {
    let q = writing.unproject(&mark.bounds.quad());
    let frame = writing.frame_of(&q);
    if frame.w * frame.h > crate::read_budget::MAX_READ_PIXELS as f32 {
        return 0.;
    }
    let crop = level_crop_in(photo, frame);
    let mut values = crop.into_raw();
    if values.is_empty() {
        return 0.;
    }
    values.sort_unstable();
    (values[values.len() * 8 / 10] - values[values.len() / 20]) as f32
}

impl Grid {
    pub(super) fn measure_numbered_ink(
        &mut self,
        photo: &RgbImage,
        ordinary: &[(usize, Quad)],
        anchors: &[Anchor],
        writing: WritingFrame,
    ) {
        if !self.columns.is_empty() {
            return;
        }
        let labels: Vec<_> = anchors
            .iter()
            .filter(|a| a.ordinal.is_some())
            .cloned()
            .collect();
        let rails = fit_minimum(&labels, 2);
        let by_region: Vec<_> = ordinary
            .iter()
            .map(|(id, q)| (*id, *q, Bounds::of(&writing.project(q))))
            .collect();
        for rail in &rails {
            let marks = consistent_marks(
                rail.anchors.iter().map(|&i| &labels[i]).collect(),
                rail.height,
            );
            if marks.len() < 2 {
                continue;
            }
            let gaps: Vec<_> = marks
                .windows(2)
                .map(|a| {
                    (a[1].bounds.y() - a[0].bounds.y())
                        / (a[1].ordinal.unwrap() - a[0].ordinal.unwrap()) as f32
                })
                .collect();
            let slope = -rail.slope.clamp(-0.20, 0.20);
            let contrast = (0.43
                * median(
                    marks
                        .iter()
                        .map(|m| label_contrast(photo, writing, m))
                        .collect(),
                ))
            .clamp(24., 82.) as i32;
            let first = marks[0].ordinal.unwrap().saturating_sub(2).max(1);
            let last = (marks.last().unwrap().ordinal.unwrap() + 2).min(24);
            let mut fragmentary_rows = 0;
            let mut rows = Vec::new();
            let mut fields = Vec::new();
            for ordinal in first..=last {
                let observed = marks.iter().find(|m| m.ordinal == Some(ordinal));
                let j = marks.partition_point(|m| m.ordinal.unwrap() < ordinal);
                let k = j.saturating_sub(1).min(marks.len() - 2);
                let pitch = gaps[k];
                let mid = if let Some(m) = observed {
                    m.bounds.y()
                } else {
                    let a = marks[k];
                    a.bounds.y() + (ordinal as f32 - a.ordinal.unwrap() as f32) * gaps[k]
                };
                let left = observed.map_or(rail.intercept + rail.slope * mid, |m| m.bounds.r)
                    + 0.08 * rail.height;
                let Some((_, edge)) = self.photo_limits(
                    Bounds {
                        l: left,
                        r: left + rail.height,
                        t: mid - 0.9 * pitch,
                        b: mid + 0.9 * pitch,
                    },
                    writing,
                ) else {
                    continue;
                };
                let right = rails
                    .iter()
                    .map(|r| r.intercept + r.slope * mid - 1.8 * r.height)
                    .filter(|&r| r > left + 2. * rail.height)
                    .fold(edge, f32::min);
                fields.push((
                    ordinal,
                    Bounds {
                        l: left,
                        r: right,
                        t: mid - 0.5 * pitch,
                        b: mid + 0.5 * pitch,
                    },
                ));
                let Some(word) = measure(
                    photo,
                    writing,
                    left,
                    right,
                    mid,
                    pitch,
                    rail.height,
                    slope,
                    contrast,
                    None,
                ) else {
                    continue;
                };
                let members: Vec<_> = by_region
                    .iter()
                    .filter(|(_, _, b)| {
                        let cx = (b.l + b.r) * 0.5;
                        cx >= left
                            && b.r > word.l
                            && b.l < word.r
                            && (b.y() - mid - slope * (cx - left)).abs() < 0.49 * pitch
                            && b.h() < 1.5 * pitch
                    })
                    .collect();
                let fused =
                    |b: &Bounds| b.l <= left && b.r > word.l && b.l > left - 2.8 * rail.height;
                if members.iter().any(|(_, _, b)| {
                    !fused(b)
                        && b.w() > 0.78 * word.w()
                        && b.l <= word.l + 0.25 * rail.height
                        && b.r >= word.r - 0.25 * rail.height
                }) {
                    continue;
                }
                // A measured replacement must still contain the ink already
                // claimed by the existing fragments in this row.
                if members.iter().any(|(_, _, b)| {
                    (!fused(b) && b.l < word.l - 0.3 * rail.height)
                        || b.r > word.r + 0.55 * rail.height
                }) {
                    continue;
                }
                let label = observed
                    .and_then(|a| ordinary.iter().find(|(id, _)| *id == a.source))
                    .map(|(_, q)| *q);
                if label.is_none() && members.is_empty() {
                    continue;
                }
                let q = writing.unproject(&word.quad());
                if q.0.iter().any(|&(x, y)| {
                    x < 0. || y < 0. || x >= photo.width() as f32 || y >= photo.height() as f32
                }) {
                    continue;
                }
                if members.iter().any(|(_, _, b)| {
                    b.w() < 2.2 * rail.height && b.w() < 0.65 * word.w() && b.l >= left
                }) {
                    fragmentary_rows += 1;
                }
                rows.push(MeasuredRow {
                    word: q,
                    ordinal,
                    label: if members.is_empty() { label } else { None },
                    members: members.iter().map(|(_, q, _)| *q).collect(),
                });
            }
            if fragmentary_rows >= 2 {
                for row in &rows {
                    DecisionTrace::push(
                        &mut self.decisions,
                        || json!({"rule":"numbered_ink_row","ordinal":row.ordinal,"word_quad":row.word.0,"fragment_quads":row.members.iter().map(|q|q.0).collect::<Vec<_>>(),"label_quad":row.label.map(|q|q.0)}),
                    );
                }
                self.measured_rows.extend(rows);
                self.numbered_fields.extend(fields);
            }
        }
    }

    pub(in crate::phrase) fn confirms_cell(
        &self,
        ordinal: u32,
        q: &Quad,
        writing: WritingFrame,
    ) -> bool {
        let b = Bounds::of(&writing.project(q));
        self.numbered_fields.iter().any(|(n, f)| {
            *n == ordinal
                && b.y() >= f.t
                && b.y() <= f.b
                && (b.l + b.r) * 0.5 >= f.l
                && (b.l + b.r) * 0.5 < f.r
        })
    }

    pub(in crate::phrase) fn measured_rows_present(&self) -> bool {
        !self.measured_rows.is_empty()
    }
    pub(in crate::phrase) fn measured_word(&self, quad: &Quad) -> bool {
        self.measured_rows.iter().any(|r| r.word == *quad)
    }
    pub(super) fn adjacent_recovery(&self, label: &Quad) -> Option<Quad> {
        self.measured_rows
            .iter()
            .find(|r| r.label.as_ref() == Some(label))
            .map(|r| r.word)
    }

    pub(in crate::phrase) fn measured_groups(
        &self,
        ordinary: &[(usize, Quad)],
    ) -> Vec<(Vec<usize>, Quad)> {
        let mut used = std::collections::HashSet::new();
        let mut groups = Vec::new();
        for row in &self.measured_rows {
            let ids: Vec<_> = ordinary
                .iter()
                .filter(|(_, q)| row.members.contains(q))
                .map(|(id, _)| *id)
                .collect();
            if !ids.is_empty() && ids.iter().all(|id| !used.contains(id)) {
                used.extend(ids.iter().copied());
                groups.push((ids, row.word));
            }
        }
        groups
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_pitch_may_change_and_a_footer_cannot_rewind_the_numbering() {
        let observations = [
            (3, 110.),
            (4, 200.),
            (5, 290.),
            (6, 340.),
            (7, 390.),
            (2, 500.),
        ];
        let labels: Vec<_> = observations
            .iter()
            .enumerate()
            .map(|(source, &(ordinal, y))| Anchor {
                source,
                ordinal: Some(ordinal),
                bounds: Bounds {
                    l: 0.,
                    r: 30.,
                    t: y - 18.,
                    b: y + 18.,
                },
                literal: ordinal.to_string(),
                confidence: 1.,
                split: None,
            })
            .collect();
        let kept = consistent_marks(labels.iter().collect(), 36.);
        assert_eq!(
            kept.iter().map(|a| a.ordinal.unwrap()).collect::<Vec<_>>(),
            [3, 4, 5, 6, 7]
        );
    }

    #[test]
    fn numbered_row_requires_ink_and_leaves_distant_marks_out() {
        let mut photo = RgbImage::from_pixel(220, 160, image::Rgb([245; 3]));
        let read = |p: &RgbImage| measure(p, WritingFrame::Local, 24., 190., 80., 40., 18., 0., 24, None);
        assert!(read(&photo).is_none());
        // Three disconnected, sloping letter strokes, then a distant mark.
        for left in [36, 48, 60, 146] {
            for y in 70..90 {
                for dx in 0..3 {
                    photo.put_pixel(left + dx + (y - 70) / 4, y, image::Rgb([25; 3]));
                }
            }
        }
        let field = read(&photo).unwrap();
        assert!((field.l - 35.).abs() <= 2. && (field.r - 68.).abs() <= 2.);
        assert!(field.t <= 70. && field.b >= 90.);
    }
}
