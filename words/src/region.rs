//! The region a phrase occupies: its words sit in rows and columns
//! within reach of one another, and a few boxes far from all of them
//! — a keyboard's key caps under the page, a label on the desk — are
//! not the phrase's, however well they read. The words are clustered
//! by reach, the largest cluster is the phrase, and a small cluster
//! apart from it is left out, to be put back by hand — except a word read
//! with confidence whose left edge lines up with one of the phrase's: a
//! list word beyond a gap the detector left, where a heading is centred
//! over the list and a key cap or label rarely reads as a sure word.

#[cfg(any(test, feature = "research"))]
use crate::detect::Quad;

use crate::layout::PageLayout;
pub use crate::layout::{COLUMN_REACH, ROW_REACH};

/// The largest component that may be excluded; it must also have fewer
/// than one third of the largest component's observations.
pub const APART_AT_MOST: usize = 3;

/// A sure word apart from the phrase is kept when its left edge is within
/// this many median word heights of the left edge of one of the phrase's.
pub const ALIGNED_WITHIN: f32 = 1.0;

/// Recognise a complete, evenly spaced single column geometrically. An
/// independent cluster mostly above or below it and to its side cannot
/// continue the measured rows. Another column sharing the rows still can.
struct Column {
    left: f32,
    right: f32,
    top: f32,
    bottom: f32,
    minimum_pitch: f32,
}

impl Column {
    fn from_group(layout: &PageLayout, group: &[usize]) -> Option<Self> {
        if !matches!(group.len(), 12 | 24) {
            return None;
        }
        let mut centers = Vec::with_capacity(group.len());
        let mut left = f32::INFINITY;
        let mut right = f32::NEG_INFINITY;
        let mut common_left = f32::NEG_INFINITY;
        let mut common_right = f32::INFINITY;
        for &i in group {
            let [l, t, r, b] = layout.observation_bounds(i);
            common_left = common_left.max(l);
            common_right = common_right.min(r);
            left = left.min(l);
            right = right.max(r);
            centers.push((t + b) * 0.5);
        }
        if common_left >= common_right {
            return None;
        }
        centers.sort_by(f32::total_cmp);
        let mut gaps: Vec<_> = centers.windows(2).map(|p| p[1] - p[0]).collect();
        gaps.sort_by(f32::total_cmp);
        let pitch = gaps[gaps.len() / 2];
        if pitch <= 0. || gaps[0] < 0.55 * pitch || *gaps.last()? > 1.65 * pitch {
            return None;
        }
        Some(Self {
            left,
            right,
            top: centers[0] - pitch * 0.5,
            bottom: centers.last()? + pitch * 0.5,
            minimum_pitch: gaps[0],
        })
    }

    fn outside(&self, layout: &PageLayout, group: &[usize]) -> bool {
        let mut above = 0;
        let mut below = 0;
        let mut left = 0;
        let mut right = 0;
        let mut centers = Vec::with_capacity(group.len());
        let mut common_left = f32::NEG_INFINITY;
        let mut common_right = f32::INFINITY;
        for &i in group {
            let [l, t, r, b] = layout.observation_bounds(i);
            centers.push((t + b) * 0.5);
            common_left = common_left.max(l);
            common_right = common_right.min(r);
            above += usize::from(b < self.top);
            below += usize::from(t > self.bottom);
            left += usize::from(r < self.left);
            right += usize::from(l > self.right);
        }
        if left.max(right) != group.len() {
            return false;
        }
        if above.max(below) * 2 > group.len() {
            return true;
        }
        // A partly detected peer column may have blank rows or drift
        // sideways. Discard a side cluster only when it fails both tests:
        // no vertical line crosses its boxes, and two centers sit closer
        // than half the tightest observed row spacing of the phrase.
        centers.sort_by(f32::total_cmp);
        common_left >= common_right
            && centers.windows(2).any(|y| y[1] - y[0] < 0.5 * self.minimum_pitch)
    }
}

/// Text on an object next to the page can be close enough to join the reach
/// cluster. A complete array of words on one surface provides an independent
/// reference for both the background and the extent of the writing.
pub(crate) fn outside_contrasting_surface(
    layout: &PageLayout,
    observations: &[(usize, &image::GrayImage)],
) -> Vec<usize> {
    if !matches!(observations.len(), 13..=23 | 25..) {
        return Vec::new();
    }
    let tones: Vec<_> = observations.iter().filter_map(|&(i, crop)| {
        let threshold = imageproc::contrast::otsu_level(crop);
        let pixels = crop.as_raw();
        let dark = pixels.iter().filter(|&&v| v <= threshold).count();
        // Require visible text against a dominant background. Ambiguous
        // exposure or a solid patch provides no polarity evidence.
        let light = pixels.len() - dark;
        if dark.min(light) == 0 || dark.max(light) < 3 * dark.min(light) {
            return None;
        }
        Some((i, light > dark, threshold))
    }).collect();
    outside_surface_extent(layout, &tones)
}

fn outside_surface_extent(layout: &PageLayout, tones: &[(usize, bool, u8)]) -> Vec<usize> {
    if [true, false].iter().all(|&polarity|
        matches!(tones.iter().filter(|t| t.1 == polarity).count(), 12 | 24)) {
        return Vec::new();
    }
    let mut outside = Vec::new();
    for light_background in [true, false] {
        let words: Vec<_> = tones.iter().filter(|t| t.1 == light_background).collect();
        if !matches!(words.len(), 12 | 24) { continue; }
        let indices: Vec<_> = words.iter().map(|t| t.0).collect();
        let page = layout.selected(&indices);
        if !page.complete_word_array() { continue; }
        let mut extent = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
        for &i in &indices {
            let [l,t,r,b] = layout.observation_bounds(i);
            extent = [extent[0].min(l), extent[1].min(t), extent[2].max(r), extent[3].max(b)];
        }
        for &(i, light, threshold) in tones {
            if light == light_background || !words.iter().all(|word| {
                if light_background { threshold < word.2 } else { threshold > word.2 }
            }) { continue; }
            let [l,t,r,b] = layout.observation_bounds(i);
            if r < extent[0] || b < extent[1] || l > extent[2] || t > extent[3] {
                outside.push(i);
            }
        }
    }
    outside
}

/// Small symbols can fill their entire detection. Sample the surface around
/// the final crop to establish its background independently of the glyph.
pub(crate) fn outside_photographed_page(
    photo: &image::RgbImage, words: &[crate::phrase::WordBox],
    writing: crate::page_frame::WritingFrame,
) -> Vec<usize> {
    use image::Pixel;
    let crate::page_frame::WritingFrame::Page(dir) = writing else { return Vec::new(); };
    let kept: Vec<_> = words.iter().enumerate().filter(|(_, w)| !w.stray).collect();
    if !matches!(kept.len(),13..=15 | 25..=27) { return Vec::new(); }
    let boxes: Vec<_> = kept.iter().map(|(_, w)| w.quad).collect();
    let layout = PageLayout::with_writing(&boxes, writing);
    let mut heights: Vec<_> = (0..boxes.len()).map(|i| {
        let [_,t,_,b] = layout.observation_bounds(i);
        b-t
    }).collect();
    heights.sort_by(f32::total_cmp);
    let margin = heights[heights.len()/2] * 0.5;
    let mut tones = Vec::new();
    for (i, (_, word)) in kept.iter().enumerate() {
        let [l,t,r,b] = layout.observation_bounds(i);
        let threshold = imageproc::contrast::otsu_level(&word.crop);
        let mut samples = Vec::new();
        for step in 0..16 {
            let f = (step as f32 + 0.5)/16.;
            let x = l-margin+(r-l+2.*margin)*f;
            let y = t-margin+(b-t+2.*margin)*f;
            for point in [(x,t-margin),(x,b+margin),(l-margin,y),(r+margin,y)] {
                let (px,py) = dir.to_photo(point);
                if px>=0. && py>=0. && px<photo.width() as f32 && py<photo.height() as f32 {
                    samples.push(photo.get_pixel(px as u32,py as u32).to_luma()[0]);
                }
            }
        }
        if samples.len() < 32 { continue; }
        samples.sort_unstable();
        let n = samples.len();
        let light = samples[n/4] > threshold;
        if !light && samples[3*n/4] >= threshold { continue; }
        tones.push((i,light,samples[n/2]));
    }
    outside_surface_extent(&layout, &tones).into_iter().filter_map(|i| {
        let (idx,w) = kept[i];
        (w.number.is_none() && !w.geometry_owned() && w.evidence.labels.is_empty()).then_some(idx)
    }).collect()
}

/// Compatibility entry point; the page pipeline shares an existing layout.
/// Geometry alone: no box is taken as a sure word.
#[cfg(any(test, feature = "research"))]
pub fn apart(quads: &[Quad], eligible: &[bool]) -> Vec<bool> {
    apart_in(&PageLayout::new(quads), eligible)
}

/// Region exclusion using the stage's shared geometric evidence.
#[cfg(any(test, feature = "research"))]
pub fn apart_in(layout: &PageLayout, eligible: &[bool]) -> Vec<bool> {
    apart_in_observed(layout, eligible, &vec![false; eligible.len()], |_, _| {})
}

/// `sure` marks the boxes read as a list word with confidence; one of them
/// in a small group apart is kept when it lines up with the phrase.
pub(crate) fn apart_in_observed(
    layout: &PageLayout,
    eligible: &[bool],
    sure: &[bool],
    mut record: impl FnMut(usize, &dyn Fn() -> serde_json::Value),
) -> Vec<bool> {
    let (groups, height) = layout.reach_groups_with_scale(eligible);
    let main = groups.iter().map(Vec::len).max().unwrap_or(0);
    let main_group = groups.iter().find(|g| g.len() == main);
    let complete_column = main_group.and_then(|g| Column::from_group(layout, g));
    let main_boxes: Vec<_> = main_group
        .into_iter()
        .flatten()
        .map(|&j| layout.observation_bounds(j))
        .collect();
    let shares_row = |a: &[f32; 4], b: &[f32; 4]| a[1].max(b[1]) < a[3].min(b[3]);
    // A gap can disconnect the last word from the shorter of two columns.
    // The longer column supplies the observed row; the shorter supplies
    // the observed left margin. Check that the columns share other rows.
    let peer_columns: Vec<Vec<_>> = groups
        .iter()
        .filter(|g| g.len() >= 3 && 3 * g.len() >= main && Some(*g) != main_group)
        .map(|g| {
            g.iter()
                .map(|&j| layout.observation_bounds(j))
                .collect::<Vec<_>>()
        })
        .filter(|col| {
            col.iter().map(|b| b[0]).fold(f32::NEG_INFINITY, f32::max)
                < col.iter().map(|b| b[2]).fold(f32::INFINITY, f32::min)
                && col
                    .iter()
                    .filter(|b| main_boxes.iter().any(|m| shares_row(b, m)))
                    .count()
                    >= 3.max(col.len().div_ceil(2))
        })
        .collect();
    let aligned = |i: usize| {
        let b = layout.observation_bounds(i);
        let same_left = |other: &[f32; 4]| {
            height.is_some_and(|h| (other[0] - b[0]).abs() <= ALIGNED_WITHIN * h)
        };
        main_boxes.iter().any(same_left)
            || (main_boxes.iter().any(|m| shares_row(&b, m))
                && peer_columns.iter().any(|col| {
                    col.iter().any(same_left) && !col.iter().any(|other| shares_row(&b, other))
                }))
    };
    let mut out = vec![false; eligible.len()];
    for (i, &enabled) in eligible.iter().enumerate() {
        if !enabled {
            record(
                i,
                &|| serde_json::json!({"rule":"region_exclusion", "status":"skipped", "reason":"ineligible_for_region", "apart":false}),
            );
        }
    }
    for group in groups {
        let outside_column = group.len() * 2 < main
            && complete_column
                .as_ref()
                .is_some_and(|col| col.outside(layout, &group));
        let small = (group.len() <= APART_AT_MOST && 3 * group.len() < main) || outside_column;
        for &i in &group {
            let lined_up = small && sure[i] && aligned(i);
            let apart = small && !lined_up;
            out[i] = apart;
            record(i, &|| {
                serde_json::json!({"rule":"region_exclusion", "status":"evaluated",
                "bounds_coordinate_frame":if layout.writing.shared() {"page_writing_frame"} else {"canonical_photo"},
                "writing_angle_degrees":layout.writing.angle_or(0.0),
                "height_scale":height, "horizontal_padding":height.map(|h| COLUMN_REACH*h),
                "vertical_padding":height.map(|h| ROW_REACH*h),
                "reach_rule":"strict overlap of height-padded axis-aligned bounds; transitive connectivity",
                "group_bounds":group.iter().map(|&j| layout.observation_bounds(j)).collect::<Vec<_>>(),
                "group_size":group.len(), "largest_group_size":main, "max_excluded_size":APART_AT_MOST,
                "size_multiplier":3, "outside_complete_column":outside_column,
                "comparison":"small remote group or minority cluster outside the complete occupied column",
                "sure_word":sure[i], "aligned_within_heights":ALIGNED_WITHIN, "kept_lined_up":lined_up,
                "apart":apart})
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(x: f32, y: f32) -> Quad {
        Quad([
            (x, y),
            (x + 400.0, y),
            (x + 400.0, y + 200.0),
            (x, y + 200.0),
        ])
    }

    /// Two columns of six words, rows 250 apart, columns 900 apart.
    fn phrase() -> Vec<Quad> {
        (0..12)
            .map(|i| {
                word(
                    if i < 6 { 900.0 } else { 1800.0 },
                    1000.0 + 250.0 * (i % 6) as f32,
                )
            })
            .collect()
    }

    #[test]
    fn a_complete_page_separates_light_text_on_a_dark_object_at_its_edge() {
        let mut boxes = phrase();
        boxes.push(word(2200., 500.));
        let layout = PageLayout::new(&boxes);
        let page = image::GrayImage::from_fn(50, 20, |x, _| image::Luma([if x % 8 == 0 { 90 } else { 220 }]));
        let key = image::GrayImage::from_fn(50, 20, |x, _| image::Luma([if x % 8 == 0 { 155 } else { 30 }]));
        let mut crops: Vec<_> = (0..12).map(|i| (i, &page)).collect();
        crops.push((12, &key));
        assert_eq!(outside_contrasting_surface(&layout, &crops), vec![12]);
        crops.remove(0);
        assert!(outside_contrasting_surface(&layout, &crops).is_empty());
    }

    #[test]
    fn four_distant_boxes_beside_a_complete_column_are_excluded_only_outside_its_rows() {
        for (first_y, far) in [(-600., true), (500., false)] {
            let mut quads: Vec<_> = (0..12).map(|i| word(100., i as f32 * 250.)).collect();
            quads.extend((0..4).map(|i| word(2000., first_y + i as f32 * 180.)));
            assert_eq!(&apart(&quads, &[true; 16])[12..], &[far; 4]);
        }
    }

    #[test]
    fn scattered_side_text_with_two_boxes_on_one_row_is_apart() {
        let mut boxes: Vec<_> = (0..12).map(|i| word(100., i as f32 * 250.)).collect();
        for (x, y) in [(2400., 50.), (2300., 310.), (2230., 360.), (2100., 665.), (1930., 935.)] {
            boxes.push(word(x, y));
        }
        assert_eq!(&apart(&boxes, &[true; 17])[12..], &[true; 5]);

        // The same staggered column has room for one word on each row.
        boxes[14] = word(2230., 500.);
        assert_eq!(&apart(&boxes, &[true; 17])[12..], &[false; 5]);
    }

    #[test]
    fn key_caps_far_above_the_words_stand_apart_and_the_words_do_not() {
        let mut quads = phrase();
        quads.push(word(1200.0, 20.0));
        quads.push(word(1650.0, 160.0));
        let eligible = vec![true; quads.len()];
        let out = apart(&quads, &eligible);
        assert_eq!(out.iter().filter(|&&a| a).count(), 2);
        assert!(out[12] && out[13]);
    }

    #[test]
    fn a_phrase_split_in_two_far_columns_or_nine_and_three_stays_whole() {
        let mut quads = phrase();
        for q in &mut quads[6..] {
            for p in &mut q.0 {
                p.0 += 1500.0;
            }
        }
        assert!(apart(&quads, &[true; 12]).iter().all(|&a| !a));
        let mut quads = phrase();
        for q in &mut quads[9..] {
            for p in &mut q.0 {
                p.1 += 800.0;
            }
        }
        assert!(apart(&quads, &[true; 12]).iter().all(|&a| !a));
    }

    fn sure_apart(quads: &[Quad], sure: &[bool]) -> Vec<bool> {
        apart_in_observed(
            &PageLayout::new(quads),
            &vec![true; quads.len()],
            sure,
            |_, _| {},
        )
    }

    /// The first column's top word, two missing rows above the rest, and
    /// a heading centred over the column at the same height.
    fn gap_above_first_column() -> Vec<Quad> {
        let mut quads: Vec<Quad> = phrase().into_iter().skip(1).collect();
        quads.push(word(900.0, 250.0));
        quads.push(word(1150.0, 250.0 - 260.0));
        quads
    }

    #[test]
    fn a_sure_word_beyond_a_gap_lined_up_with_its_column_is_kept() {
        let quads = gap_above_first_column();
        let n = quads.len();
        let mut sure = vec![true; n];
        assert!(!sure_apart(&quads, &sure)[n - 2]);
        sure[n - 2] = false;
        assert!(sure_apart(&quads, &sure)[n - 2]);
    }

    #[test]
    fn a_detached_sure_word_can_complete_the_shorter_column_at_an_observed_row() {
        let mut quads = phrase();
        // Separate the columns horizontally and increase row six's gap.
        // In the right column, the taller last box still connects it to five.
        for (i, q) in quads.iter_mut().enumerate() {
            for (k, point) in q.0.iter_mut().enumerate() {
                if i >= 6 {
                    point.0 += 1800.;
                }
                if i % 6 == 5 {
                    point.1 += 520.;
                }
                if i == 11 && k < 2 {
                    point.1 -= 400.;
                }
            }
        }
        let mut sure = vec![true; 12];
        assert!(!sure_apart(&quads, &sure)[5]);
        sure[5] = false;
        assert!(sure_apart(&quads, &sure)[5]);
        // A word on another line has no matching row in the intact column.
        for p in &mut quads[5].0 {
            p.1 += 800.;
        }
        assert!(sure_apart(&quads, &[true; 12])[5]);
    }

    #[test]
    fn a_heading_over_the_list_and_a_fingerprint_below_stay_out_however_sure() {
        let mut quads = phrase();
        quads.push(word(1350.0, 400.0));
        quads.push(word(1150.0, 3200.0));
        let n = quads.len();
        let out = sure_apart(&quads, &vec![true; n]);
        assert!(out[n - 2] && out[n - 1]);
        assert!(out[..12].iter().all(|&a| !a));
    }

    #[test]
    fn key_caps_lined_up_but_unsure_stay_out() {
        let mut quads = phrase();
        quads.push(word(900.0, 20.0));
        let mut sure = vec![true; quads.len()];
        sure[12] = false;
        assert!(sure_apart(&quads, &sure)[12]);
    }

    #[test]
    fn a_box_that_is_no_word_takes_no_part_and_a_lone_stray_leaves() {
        let mut quads = phrase();
        quads.push(word(900.0, 4000.0));
        quads.push(word(1800.0, 4000.0));
        let mut eligible = vec![true; quads.len()];
        eligible[13] = false;
        let out = apart(&quads, &eligible);
        assert!(out[12]);
        assert!(!out[13]);
        assert!(out[..12].iter().all(|&a| !a));
        assert!(apart(&quads[..1], &[true]).iter().all(|&a| !a));
    }
}
