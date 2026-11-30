//! Fit the reader's input to an already assigned word. Membership and reading
//! order are fixed here. Page-wide measurements use one snapshot per pass so
//! that an earlier word's new corners cannot change a neighbour's evidence.

use super::{DecisionTrace, LabelRead, Quad, Reader, WordBox, cuts, grid};
use image::RgbImage;
use std::collections::HashSet;

#[derive(Clone, Copy)]
struct PenTip {
    source: Quad,
    settled: Quad,
    fading_end: Option<Quad>,
}

fn record(word: &mut WordBox, rule: &'static str, input: Quad, output: Quad) {
    if input != output {
        DecisionTrace::push(
            &mut word.evidence.decisions,
            || serde_json::json!({"rule":rule, "input_quad":input.0, "output_quad":output.0}),
        );
    }
}

fn clear_of_labels(word: &WordBox, q: Quad, relevant: impl Fn(&LabelRead) -> bool) -> bool {
    !word.evidence.labels.iter().any(|label| {
        !label.ambiguous
            && label.origin == "beside"
            && relevant(label)
            && crate::detect::intersects(&q, &Quad(label.corners))
    })
}

fn follow_body(
    photo: &RgbImage,
    reader: &Reader,
    word: &mut WordBox,
    bodies: &[Quad],
    pos: usize,
    measured_join: bool,
    numbered: Option<Quad>,
) -> (Quad, Option<PenTip>) {
    let body = bodies[pos];
    let grown = if measured_join {
        body
    } else {
        let cell = word
            .evidence
            .cell
            .as_ref()
            .filter(|c| c.column.is_some() && c.row.is_some() && c.ordinal.is_some())
            .map(|c| Quad(c.quad));
        let strokes = grid::ink_width::follow_strokes(
            photo,
            cell,
            &body,
            reader.writing,
            bodies,
            &mut word.evidence.decisions,
        );
        if let Some(q) = numbered {
            DecisionTrace::push(
                &mut word.evidence.decisions,
                || serde_json::json!({"rule":"numbered_row_pen_strokes","body":body.0,"measured":q.0}),
            );
            q
        } else {
            strokes
        }
    };
    let tight = if grown == body {
        body
    } else {
        let constrained = reader.grid.as_ref().map_or(grown, |grid| {
            grid.constrain_recovered(
                photo,
                &grown,
                reader.writing,
                cuts::verified_word_start(word),
            )
        });
        DecisionTrace::push(&mut word.evidence.decisions, || {
            serde_json::json!({"rule":"follow_word_strokes","input_quad":body.0,
                "stroke_quad":grown.0,"constrained_quad":constrained.0})
        });
        let (q, decision) =
            grid::ink_width::shrink(photo, &constrained, reader.writing, reader.decision_trace);
        if let Some(event) = decision {
            DecisionTrace::push(&mut word.evidence.decisions, || event);
        }
        q
    };
    use grid::colour_edge::Recovery;
    let tip = match grid::colour_edge::recover(photo, tight, reader.writing, bodies, pos) {
        Some(Recovery::Stroke(q)) => {
            record(word, "continuous_coloured_stroke", tight, q);
            return (q, None);
        }
        Some(Recovery::PixelTip(q)) => Some(PenTip {
            source: tight,
            settled: q,
            fading_end: None,
        }),
        Some(Recovery::FadingEnd { settled, fitted }) => Some(PenTip {
            source: tight,
            settled,
            fading_end: Some(fitted),
        }),
        None => None,
    };
    (tight, tip)
}

pub(super) fn fit(
    photo: &RgbImage,
    reader: &Reader,
    words: &mut [WordBox],
    kept: &[usize],
    bodies: &[Quad],
    measured: &HashSet<usize>,
    measured_joins: &HashSet<usize>,
) -> Vec<Quad> {
    let writing = reader.writing;
    let empty = grid::Grid::default();
    let grid = reader.grid.as_deref().unwrap_or(&empty);
    let slots: Vec<_> = kept
        .iter()
        .map(|&i| {
            words[i]
                .evidence
                .cell
                .as_ref()
                .map_or((None, None), |c| (c.column, c.row))
        })
        .collect();
    let numbered_strokes = |words: &[WordBox], fitted: Option<&[Quad]>| {
        let evidence: Vec<_> = kept.iter().map(|&i| &words[i].evidence).collect();
        grid.numbered_strokes(photo, writing, bodies, fitted, &slots, &evidence)
    };
    let numbered = numbered_strokes(words, None);
    let mut boxes = Vec::with_capacity(kept.len());
    let mut tips = Vec::with_capacity(kept.len());
    for (pos, &index) in kept.iter().enumerate() {
        let word = &mut words[index];
        let (q, tip) = if measured.contains(&index) && bodies[pos] == word.quad {
            // The detector already traced the pen belonging to this row.
            (word.quad, None)
        } else {
            follow_body(
                photo,
                reader,
                word,
                bodies,
                pos,
                measured_joins.contains(&index),
                numbered[pos],
            )
        };
        boxes.push(q);
        tips.push(tip);
    }
    let numbered = numbered_strokes(words, Some(&boxes));
    let unnumbered = kept.iter().all(|&i| {
        words[i].number.is_none()
            && !words[i]
                .evidence
                .labels
                .iter()
                .any(|l| l.ordinal.is_some() && !l.ambiguous)
    });
    let fields = grid::spaced_letters::fields(writing, &boxes, unnumbered);
    for (pos, field) in fields.into_iter().enumerate() {
        let index = kept[pos];
        let word = &mut words[index];
        let mut q = boxes[pos];
        if let Some(candidate) = numbered[pos]
            && !measured.contains(&index)
            && !measured_joins.contains(&index)
            && clear_of_labels(word, candidate, |l| l.ordinal.is_some())
        {
            record(word, "row_pen_at_final_crop", q, candidate);
            q = candidate;
        }
        let field = word
            .evidence
            .cell
            .as_ref()
            .filter(|c| c.ordinal.is_some())
            .map(|c| grid::spaced_letters::Field::Numbered(Quad(c.quad)))
            .or(field);
        if let Some(field) = field
            && let Some(proposed) = grid::spaced_letters::recover(photo, field, q, writing)
            && clear_of_labels(word, proposed, |_| true)
        {
            let bounded = grid.constrain_recovered(
                photo,
                &proposed,
                writing,
                cuts::verified_word_start(word),
            );
            let (result, _) = grid::ink_width::shrink(photo, &bounded, writing, false);
            DecisionTrace::push(&mut word.evidence.decisions, || {
                serde_json::json!({"rule":"measured_detached_letter","input_quad":q.0,
                    "measured":proposed.0,"output_quad":result.0})
            });
            q = result;
        }
        // A tip was measured on its source crop. A different field fit can
        // put that same pixel inside the word or on the far side of a label.
        let tip = tips[pos].filter(|t| {
            t.source == q
                && clear_of_labels(word, t.settled, |_| true)
                && t.fading_end
                    .is_none_or(|end| clear_of_labels(word, end, |_| true))
        });
        if let Some(tip) = tip {
            record(word, "enclose_final_pen_pixel", q, tip.settled);
            q = tip.settled;
        }
        let trimmed = grid::paper_margin::trim(photo, q);
        record(word, "trim_blank_paper_band", q, trimmed);
        boxes[pos] = if let Some(fitted) = tip.and_then(|t| t.fading_end) {
            DecisionTrace::push(
                &mut word.evidence.decisions,
                || serde_json::json!({"rule":"enclose_fading_letter_end","input_quad":trimmed.0,"output_quad":fitted.0}),
            );
            fitted
        } else {
            trimmed
        };
    }
    let permits = |i: usize, q| clear_of_labels(&words[kept[i]], q, |_| true);
    let form = grid::form_ends::measure(photo, writing, &boxes, permits);
    let endings: Vec<_> = form
        .iter()
        .enumerate()
        .map(|(i, &q)| {
            grid::terminal_stroke::recover(photo, writing, &form, i)
                .filter(|&q| permits(i, q))
                .unwrap_or(q)
        })
        .collect();
    let separated: Vec<_> = endings
        .iter()
        .enumerate()
        .map(|(i, &q)| {
            grid::neutral_neighbor::trim(photo, &endings, i)
                .filter(|&q| permits(i, q))
                .unwrap_or(q)
        })
        .collect();
    let complete: Vec<_> = separated
        .iter()
        .enumerate()
        .map(|(i, &q)| {
            grid::cursive_colour::recover(photo, &separated, i, |q| permits(i, q)).unwrap_or(q)
        })
        .collect();
    let dotted: Vec<_> = grid::letter_dots::recover(photo, &complete)
        .into_iter()
        .enumerate()
        .map(|(i, q)| {
            if q == complete[i] || permits(i, q) {
                q
            } else {
                complete[i]
            }
        })
        .collect();
    let tips = grid::ruled_paper::recover_letter_tips(photo, writing, &dotted, permits);
    let crops = grid::ruled_paper::fit_final_words(photo, writing, &tips, permits);
    for (i, &index) in kept.iter().enumerate() {
        let word = &mut words[index];
        record(word, "trim_measured_form_ink", boxes[i], form[i]);
        record(
            word,
            "recover_isolated_terminal_stroke",
            form[i],
            endings[i],
        );
        record(
            word,
            "exclude_neighboring_handwriting",
            endings[i],
            separated[i],
        );
        record(
            word,
            "follow_connected_pen_across_word_edge",
            separated[i],
            complete[i],
        );
        record(
            word,
            "recover_dot_from_same_page_stem",
            complete[i],
            dotted[i],
        );
        record(word, "enclose_pen_from_word_body", dotted[i], tips[i]);
        record(word, "fit_final_box_to_word_ink", tips[i], crops[i]);
    }
    crops
}
