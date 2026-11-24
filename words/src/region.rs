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
    let lefts: Vec<f32> = groups
        .iter()
        .find(|g| g.len() == main)
        .into_iter()
        .flatten()
        .map(|&j| layout.observation_bounds(j)[0])
        .collect();
    let aligned = |i: usize| {
        let left = layout.observation_bounds(i)[0];
        height.is_some_and(|h| lefts.iter().any(|&l| (l - left).abs() <= ALIGNED_WITHIN * h))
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
        let small = group.len() <= APART_AT_MOST && 3 * group.len() < main;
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
                "size_multiplier":3, "comparison":"group_size <= max_excluded_size and size_multiplier * group_size < largest_group_size",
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
        apart_in_observed(&PageLayout::new(quads), &vec![true; quads.len()], sure, |_, _| {})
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
