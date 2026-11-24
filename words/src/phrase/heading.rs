//! Writing above a numbered list is not one of its words.
//!
//! A seed card prints `SEED WORDS` over its numbered lines, and `SEED` is a
//! list word: spelling cannot leave it out, but where it sits can. The label
//! grid's own envelope already excludes such a line when the grid forms;
//! this is a bound taken from the page's held numbering, for the pages
//! whose labels never formed a grid.

use crate::detect::Quad;
use crate::numbering::Numbering;
use crate::page_frame::WritingFrame;

/// For each box, whether it lies wholly above the list: the page holds a
/// numbering that reaches 1, the box has no number and no cell of its own,
/// and its bottom is above the top of the word numbered 1. Once a 1 has been
/// read, no word of the list comes before it, so no margin is kept: a
/// card's heading sits under half a row above its first line. A box beside
/// or within the list is never excluded, so a real word whose label was
/// missed keeps its place.
///
/// The 1 may itself be a misread 2, with the real first word unlabelled
/// above it, and the run still holds. Then 2 is carried by no box. So
/// nothing is excluded while the run is missing a number: only a list
/// whose every number has its box has no place left for the box above.
pub(super) fn above_numbered_list(
    quads: &[&Quad],
    unanchored: &[bool],
    numbering: &Numbering,
    writing: WritingFrame,
) -> Vec<bool> {
    let none = vec![false; quads.len()];
    let (top, bottom) = (
        |q: &Quad| {
            writing
                .project(q)
                .0
                .iter()
                .map(|p| p.1)
                .fold(f32::INFINITY, f32::min)
        },
        |q: &Quad| {
            writing
                .project(q)
                .0
                .iter()
                .map(|p| p.1)
                .fold(f32::NEG_INFINITY, f32::max)
        },
    );
    let Numbering::Held {
        numbers, missing, ..
    } = numbering
    else {
        return none;
    };
    if !missing.is_empty() {
        return none;
    }
    let Some(first) = numbers.iter().position(|&n| n == Some(1)) else {
        return none;
    };
    let list_top = top(quads[first]);
    (0..quads.len())
        .map(|k| numbers[k].is_none() && unanchored[k] && bottom(quads[k]) < list_top)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(y: f32) -> Quad {
        Quad([(100., y), (300., y), (300., y + 30.), (100., y + 30.)])
    }

    fn held(numbers: Vec<Option<u32>>) -> Numbering {
        let count = numbers.iter().flatten().copied().max().unwrap_or(0);
        Numbering::Held {
            count,
            missing: (1..=count)
                .filter(|n| !numbers.contains(&Some(*n)))
                .collect(),
            numbers,
            out_of_place: Vec::new(),
            unresolved: Vec::new(),
        }
    }

    fn run(ys: &[f32], numbers: Vec<Option<u32>>) -> Vec<bool> {
        let quads: Vec<Quad> = ys.iter().map(|&y| line(y)).collect();
        let refs: Vec<&Quad> = quads.iter().collect();
        above_numbered_list(
            &refs,
            &vec![true; ys.len()],
            &held(numbers),
            WritingFrame::Local,
        )
    }

    #[test]
    fn a_heading_over_a_numbered_list_is_outside_it() {
        let above = run(
            &[60., 100., 150., 200.],
            vec![None, Some(1), Some(2), Some(3)],
        );
        assert_eq!(above, [true, false, false, false]);
    }

    #[test]
    fn an_unnumbered_word_inside_the_list_keeps_its_place() {
        let above = run(
            &[100., 150., 200., 250.],
            vec![Some(1), None, Some(3), Some(4)],
        );
        assert_eq!(above, [false; 4]);
    }

    /// The real first word lost its label and the second's reads as 1, so
    /// the run holds 1, 3 and 4 with 2 carried by no box. A footer below the
    /// list makes the page's count of boxes look full; the missing 2 still
    /// keeps the box over the misread 1.
    #[test]
    fn a_first_word_over_a_misread_one_stays_while_a_number_is_missing() {
        let above = run(
            &[60., 100., 150., 200., 250.],
            vec![None, Some(1), Some(3), Some(4), None],
        );
        assert_eq!(above, [false; 5]);
    }

    #[test]
    fn without_word_one_nothing_is_above_the_list() {
        let above = run(&[0., 100., 150., 200.], vec![None, None, Some(2), Some(3)]);
        assert_eq!(above, [false; 4]);
    }

    #[test]
    fn a_line_overlapping_word_one_is_not_above_it() {
        let above = run(
            &[80., 100., 150., 200.],
            vec![None, Some(1), Some(2), Some(3)],
        );
        assert_eq!(above, [false; 4]);
    }

    #[test]
    fn a_box_with_its_own_cell_is_left_to_the_grid() {
        let quads: Vec<Quad> = [0., 100., 150.].iter().map(|&y| line(y)).collect();
        let refs: Vec<&Quad> = quads.iter().collect();
        let above = above_numbered_list(
            &refs,
            &[false, true, true],
            &held(vec![None, Some(1), Some(2)]),
            WritingFrame::Local,
        );
        assert_eq!(above, [false; 3]);
    }
}
