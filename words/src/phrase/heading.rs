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

/// On a partly filled two-column form, the unused column can still supply
/// one measured label for every occupied row. Verify the physical pairing
/// and several independent word ordinals before placing the heading boundary.
fn first_row_beside_label_track(
    boxes: &[(usize, [f32; 4])],
    observations: &[super::WordEvidence],
    writing: WritingFrame,
) -> Option<f32> {
    let mut labels = std::collections::BTreeMap::new();
    for l in observations.iter().flat_map(|o| &o.labels) {
        if l.origin != "standalone" || l.ambiguous { continue; }
        let Some(n @ 13..=24) = l.ordinal else { continue; };
        let b = crate::layout::bounds(&writing.project(&Quad(l.corners)));
        if labels.insert(n, b).is_some_and(|old| old != b) { return None; }
    }
    if labels.len() != 12 || boxes.len() <= labels.len() { return None; }
    let marks: Vec<_> = labels.into_values().collect();
    let middle = |b: &[f32; 4]| (b[1] + b[3]) * 0.5;
    let confirms = |i: usize, ordinal: u32| observations[i].labels.iter().any(|l|
        !l.ambiguous && matches!(l.origin.as_str(), "beside" | "grid_prefix" | "prefix" | "token")
        && l.ordinal == Some(ordinal));
    // The direction of the handwriting can differ from the direction of
    // the printed rows. Measure the displacement across the gutter using
    // corresponding ordinals. Perspective can change it down the card.
    let mut offsets = Vec::new();
    for (j, mark) in marks.iter().enumerate() {
        let mut matches = boxes.iter().filter(|(i, b)| b[2] < mark[0] && confirms(*i, j as u32 + 1));
        if let Some((_, b)) = matches.next() {
            if matches.next().is_none() {
                offsets.push((middle(mark), middle(b) - middle(mark)));
            }
        }
    }
    let mut slope = 0.;
    let mut offset = 0.;
    if offsets.len() >= 3 {
        let mut slopes = Vec::new();
        for (i, &(y, d)) in offsets.iter().enumerate() {
            for &(other, e) in &offsets[i + 1..] {
                if other > y { slopes.push((e - d) / (other - y)); }
            }
        }
        if !slopes.is_empty() {
            slopes.sort_by(f32::total_cmp);
            slope = slopes[slopes.len()/2];
            let mut intercepts: Vec<_> = offsets.iter().map(|(y,d)| d - slope * y).collect();
            intercepts.sort_by(f32::total_cmp);
            offset = intercepts[intercepts.len()/2];
        }
    }
    let word_y = |mark: &[f32; 4]| middle(mark) * (1. + slope) + offset;
    let mut left = f32::NEG_INFINITY;
    let mut right = f32::INFINITY;
    let mut confirmed = 0;
    let mut first_center = None;
    for (j, mark) in marks.iter().enumerate() {
        let center = word_y(mark);
        let step = if j == 0 { word_y(&marks[1]) - center } else { center - word_y(&marks[j - 1]) };
        let next = marks.get(j + 1).map_or(step, |m| word_y(m) - center);
        if step <= mark[3] - mark[1] || next <= mark[3] - mark[1] { return None; }
        let mut aligned = boxes.iter().filter(|(_, b)| {
            let y = middle(b);
            b[2] < mark[0] && center - step * 0.5 <= y && y < center + next * 0.5
        });
        let (i, b) = aligned.next()?;
        let mut span = *b;
        let mut anchored = confirms(*i, j as u32 + 1);
        if let Some((k, c)) = aligned.next() {
            let overlap = b[3].min(c[3]) - b[1].max(c[1]);
            let gap = b[0].max(c[0]) - b[2].min(c[2]);
            if aligned.next().is_some() || overlap <= 0. || gap > overlap { return None; }
            span = [b[0].min(c[0]), b[1].min(c[1]), b[2].max(c[2]), b[3].max(c[3])];
            anchored |= confirms(*k, j as u32 + 1);
        }
        left = left.max(span[0]);
        right = right.min(span[2]);
        first_center.get_or_insert(middle(&span).min(center));
        if anchored {
            confirmed += 1;
        }
    }
    if left < right && confirmed >= 3 { first_center } else { None }
}

/// Recover the upper edge of a complete single column when the numeral
/// on the first line was missed. Check the physical rows against labels
/// read beside words before using the first word as a heading boundary.
pub(super) fn occupied_column_top(
    candidates: impl Iterator<Item = (usize, Quad)>,
    observations: &[super::WordEvidence],
    numbering: &Numbering,
    writing: WritingFrame,
) -> Option<f32> {
    if !writing.shared() {
        return None;
    }
    let mut boxes: Vec<_> = candidates
        .map(|(i, q)| (i, crate::layout::bounds(&writing.project(&q))))
        .collect();
    if let Some(top) = first_row_beside_label_track(&boxes, observations, writing) {
        return Some(top);
    }
    let center = |b: &[f32; 4]| (b[1] + b[3]) / 2.;
    boxes.sort_by(|a, b| center(&a.1).total_cmp(&center(&b.1)));
    // Removing a duplicate word can also remove the observation that held
    // the numbering sequence together. A directly numbered last row still
    // supplies a candidate length; verify the other rows against it below.
    let localized = |label: &&super::LabelRead| {
        !label.ambiguous && matches!(label.origin.as_str(), "beside" | "prefix" | "grid_prefix")
    };
    let count = match numbering {
        Numbering::Held { count, .. } => *count,
        Numbering::None => observations[boxes.last()?.0]
            .labels
            .iter()
            .filter(localized)
            .find_map(|label| label.ordinal)?,
    };
    if !matches!(count, 12 | 24) || boxes.len() <= count as usize {
        return None;
    }
    let (above, rows) = boxes.split_at(boxes.len() - count as usize);
    let first = rows[0].1;
    if above.iter().any(|(_, b)| b[3] >= first[1]) {
        return None;
    }
    // Every row must cross a common column and be close to one row pitch
    // from its predecessor. A pair of words on one line fails this check.
    let left = rows
        .iter()
        .map(|(_, b)| b[0])
        .fold(f32::NEG_INFINITY, f32::max);
    let right = rows.iter().map(|(_, b)| b[2]).fold(f32::INFINITY, f32::min);
    let pitch = (center(&rows.last()?.1) - center(&first)) / (count - 1) as f32;
    if right <= left
        || pitch <= 0.
        || rows.windows(2).any(|w| {
            let gap = center(&w[1].1) - center(&w[0].1);
            (gap - pitch).abs() > pitch / 3.
        })
    {
        return None;
    }
    // A two-digit label may be read as only one of its digits. The
    // immediately adjacent photographed labels must independently bracket
    // this row before we may use the column to exclude writing above it.
    let neighbor_confirms = |pos: usize| {
        observations[rows[pos].0].labels.iter().filter(localized)
            .any(|label| label.ordinal == Some(pos as u32 + 1))
    };
    let mut upper = false;
    let mut lower = false;
    let mut anchored_rows = 0;
    for (pos, (i, _)) in rows.iter().enumerate() {
        let mut anchored = false;
        for n in observations[*i]
            .labels
            .iter()
            .filter(localized)
            .filter_map(|label| label.ordinal)
        {
            let expected = pos as u32 + 1;
            if n != expected {
                if expected >= 10 && (n == expected / 10 || n == expected % 10)
                    && pos + 1 < rows.len() && neighbor_confirms(pos - 1)
                    && neighbor_confirms(pos + 1)
                {
                    continue;
                }
                return None;
            }
            anchored = true;
            upper |= n <= 3;
            lower |= n > count / 2;
        }
        anchored_rows += usize::from(anchored);
    }
    (upper && lower && (numbering.has_held_sequence() || anchored_rows >= 3)).then_some(first[1])
}

/// Upper edge of row one from the photographed labels 1, 2 and 3. A gap in
/// the later OCR sequence does not move this edge. Only physically localized
/// label reads count; a number inferred from list order supplies no pixels.
pub(super) fn measured_top(
    observations: &[super::WordEvidence],
    writing: WritingFrame,
) -> Option<f32> {
    if !writing.shared() {
        return None;
    }
    let mut candidates: [Vec<(f32, f32, f32)>; 3] = Default::default();
    let mut centers = Vec::new();
    for label in observations.iter().flat_map(|o| &o.labels) {
        if label.ambiguous || !matches!(label.origin.as_str(), "standalone" | "grid_prefix") {
            continue;
        }
        let Some(n) = label.ordinal else {
            continue;
        };
        let points = writing.project(&Quad(label.corners)).0;
        let x = points.iter().map(|p| p.0).sum::<f32>() / 4.;
        let y = points.iter().map(|p| p.1).sum::<f32>() / 4.;
        let h = points.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max)
            - points.iter().map(|p| p.1).fold(f32::INFINITY, f32::min);
        centers.push(y);
        if (1..=3).contains(&n) {
            candidates[n as usize - 1].push((x, y, h));
        }
    }
    // A later 12 may be read as another 2. It cannot move the upper edge
    // when the topmost 1, 2, and 3 already form a measured run.
    let first = candidates.map(|mut hits| {
        hits.sort_by(|a, b| a.1.total_cmp(&b.1));
        let first = *hits.first()?;
        let ambiguous = hits.iter().any(|&p| p != first && p.1 - first.1 < first.2);
        (!ambiguous).then_some(first)
    });
    let [Some(a), Some(b), Some(c)] = first else {
        return None;
    };
    let gaps = [b.1 - a.1, c.1 - b.1];
    let pitch = (gaps[0] + gaps[1]) / 2.;
    let height = a.2.max(b.2).max(c.2);
    if pitch <= height
        || (gaps[0] - gaps[1]).abs() > 0.3 * pitch
        || (a.0 - b.0).abs().max((b.0 - c.0).abs()) > height
    {
        return None;
    }
    let top = a.1 - 0.5 * pitch;
    // Another numbered column may start higher on an irregular sheet.
    centers.iter().all(|&y| y >= top).then_some(top)
}

#[derive(Clone, Copy)]
pub(super) struct OccupiedGridExtent {
    pub top: f32,
    pub first_word_center: f32,
    pub count: u32,
    bounds: [f32; 4],
}

impl OccupiedGridExtent {
    pub fn outside(&self, [left, top, right, bottom]: [f32; 4]) -> bool {
        right < self.bounds[0]
            || bottom < self.bounds[1]
            || left > self.bounds[2]
            || top > self.bounds[3]
    }
}

/// Measure the extent only when distinct cells cover the full
/// numbered sequence. Individual unread numerals can be assigned by place.
pub(super) fn occupied_grid_extent<'a>(
    cells: impl Iterator<Item = (&'a super::evidence::CellSupport, &'a Quad)>,
    writing: WritingFrame,
) -> Option<OccupiedGridExtent> {
    if !writing.shared() {
        return None;
    }
    let mut ordinals = Vec::new();
    let mut positions = std::collections::HashSet::new();
    let mut top = f32::INFINITY;
    let mut first_body = f32::INFINITY;
    let mut bounds = [
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    for (cell, word) in cells {
        let (Some(col), Some(row), Some(n)) = (cell.column, cell.row, cell.ordinal) else {
            continue;
        };
        if !positions.insert((col, row)) {
            return None;
        }
        ordinals.push(n);
        let projected = writing.project(word);
        let word_center = projected.0.iter().map(|p| p.1).sum::<f32>() * 0.25;
        first_body = first_body.min(word_center);
        // A word can extend beyond its field, particularly at the top or
        // bottom of a sloping row. Keep the combined extent of both.
        let domain = writing.project(&Quad(cell.quad));
        top = top.min(crate::layout::bounds(&domain)[1]);
        for (x, y) in domain.0.into_iter().chain(projected.0) {
            bounds[0] = bounds[0].min(x);
            bounds[1] = bounds[1].min(y);
            bounds[2] = bounds[2].max(x);
            bounds[3] = bounds[3].max(y);
        }
    }
    ordinals.sort_unstable();
    (matches!(ordinals.len(), 12 | 24) && ordinals.iter().copied().eq(1..=ordinals.len() as u32))
        .then_some(OccupiedGridExtent {
            top,
            first_word_center: first_body,
            count: ordinals.len() as u32,
            bounds,
        })
}

/// Fingerprints occupy a separate line on some recovery sheets. The
/// recognition crop can start after a numeric prefix cut from the same
/// line, in which case reconstruct the printed token from those two reads.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Fingerprint {
    Exact,
    Possible,
}

fn fingerprint_read(raw: &str, labels: &[super::LabelRead]) -> Option<Fingerprint> {
    fn classify(s: &str) -> Option<Fingerprint> {
        let glyphs: Vec<_> = s.trim().bytes().filter(|b| !b.is_ascii_whitespace()).collect();
        if glyphs.len() != 8 || !s.is_ascii() { return None; }
        let digits = glyphs.iter().filter(|b| b.is_ascii_digit()).count();
        let non_hex = glyphs.iter().filter(|b| !b.is_ascii_hexdigit()).count();
        if s.trim().len() == 8 && non_hex == 0 && digits > 0 {
            Some(Fingerprint::Exact)
        } else if non_hex <= 1 && digits >= 3 {
            // OCR can insert a space or misread one glyph. This weaker
            // reading requires a complete array of words elsewhere.
            Some(Fingerprint::Possible)
        } else {
            None
        }
    }
    classify(raw).or_else(|| labels.iter().find_map(|label| {
        if label.origin != "grid_prefix" || label.ambiguous
            || !label.literal.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        classify(&format!("{}{raw}", label.literal)).filter(|kind| *kind == Fingerprint::Exact || !label.dotted)
    }))
}

pub(super) fn marginal_fingerprint(
    entries: &[usize],
    prepared: &[super::Prepared],
    evidence: &[super::WordEvidence],
    writing: WritingFrame,
) -> Option<usize> {
    if !writing.shared() || entries.len() < 13 {
        return None;
    }
    let bounds = |i: usize| crate::layout::bounds(&writing.project(&prepared[i].quad));
    for &i in entries {
        let p = &prepared[i];
        if p.cell.as_ref().is_some_and(|c| c.row.is_some()) { continue; }
        let Some(kind) = p.read.as_ref().and_then(|r| fingerprint_read(&r.text, &evidence[i].labels)) else {
            continue;
        };
        let b = bounds(i);
        let mut others = entries.iter().copied().filter(|&k| k != i).map(bounds);
        if !(others.clone().all(|r| b[3] < r[1]) || others.clone().all(|r| b[1] > r[3])) {
            // A descender or a tilted corner in the last handwritten row can
            // reach the code's height. If every ordinal already has its own
            // cell, use the measured end of the grid and the word centres.
            let grid = occupied_grid_extent(entries.iter().copied().filter(|&k| k != i)
                .filter_map(|k| Some((prepared[k].cell.as_ref()?, &prepared[k].quad))), writing);
            let Some(grid) = grid.filter(|g| g.count as usize + 1 == entries.len()) else {
                continue;
            };
            let center = (b[1] + b[3]) * 0.5;
            let above = center < grid.bounds[1] && b[3] < grid.first_word_center;
            let below = center > grid.bounds[3] && others.all(|r| b[1] > (r[1] + r[3]) * 0.5);
            if above || below {
                return Some(i);
            }
            continue;
        }
        if kind == Fingerprint::Exact && matches!(entries.len(), 13 | 25) {
            return Some(i);
        }
        let quads: Vec<_> = entries.iter().filter(|&&k| k != i).map(|&k| prepared[k].quad).collect();
        let layout = crate::layout::PageLayout::with_writing(&quads, writing);
        if layout.complete_word_array() || (kind == Fingerprint::Exact && layout.complete_column_with_fragments()) {
            return Some(i);
        }
    }
    None
}

/// A trim can make the suffix of an excluded fingerprint look like a word.
/// Check the retained original crop once the final word layout is known.
pub(super) fn trimmed_marginal_fingerprint(
    words: &[super::WordBox], writing: WritingFrame,
) -> Option<usize> {
    let kept: Vec<_> = words.iter().enumerate().filter(|(_, w)| !w.stray).collect();
    if !writing.shared() || !matches!(kept.len(), 13 | 25) { return None; }
    kept.iter().find_map(|&(i, word)| {
        if word.number.is_some() || word.geometry_owned() { return None; }
        let original = word.evidence.original.as_ref()?;
        if fingerprint_read(&original.raw.text, &[]) != Some(Fingerprint::Exact) { return None; }
        let quads: Vec<_> = kept.iter().filter(|(j, _)| *j != i).map(|(_, w)| w.quad).collect();
        let layout = crate::layout::PageLayout::with_writing(&quads, writing);
        if !layout.complete_word_array() { return None; }
        let footer = crate::layout::bounds(&writing.project(&original.quad));
        let separate = (0..quads.len()).all(|k| layout.observation_bounds(k)[3] < footer[1])
            || (0..quads.len()).all(|k| layout.observation_bounds(k)[1] > footer[3]);
        separate.then_some(i)
    })
}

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

    #[test]
    fn recognizes_a_fingerprint_split_by_a_local_number_cut() {
        use super::super::LabelRead;
        let mut prefix = LabelRead {
            corners: [(0., 0.); 4],
            literal: "27".into(),
            origin: "grid_prefix".into(),
            ordinal: Some(27),
            dotted: false,
            ambiguous: false,
        };
        assert!(fingerprint_read("C59C97", std::slice::from_ref(&prefix)) == Some(Fingerprint::Exact));
        prefix.origin = "beside".into();
        assert!(fingerprint_read("C59C97", &[prefix]).is_none());
        assert!(fingerprint_read("68ccc20b", &[]) == Some(Fingerprint::Exact));
        for raw in ["29h0a0b9", "89/874d5", "901e Odfd"] {
            assert!(fingerprint_read(raw, &[]) == Some(Fingerprint::Possible));
        }
        assert!(fingerprint_read("feedback", &[]).is_none());
        assert!(fingerprint_read("decafbad", &[]).is_none());
    }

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
    fn fragments_count_as_one_occupied_row_for_a_marginal_fingerprint() {
        let mut boxes: Vec<_> = (0..12).map(|i| line(60. * i as f32)).collect();
        boxes.extend_from_within(3..5);
        assert!(crate::layout::PageLayout::new(&boxes).complete_column_with_fragments());
        boxes.pop();
        boxes[12] = line(800.);
        assert!(!crate::layout::PageLayout::new(&boxes).complete_column_with_fragments());
    }

    #[test]
    fn a_missed_first_label_needs_a_full_column_of_occupied_rows() {
        let direction = crate::page_frame::test_direction(12.);
        let writing = WritingFrame::Page(direction);
        let boxes: Vec<_> = (0..=12)
            .map(|i| direction.quad_to_photo(&line(i as f32 * 60.)))
            .collect();
        let mut observations = vec![super::super::WordEvidence::default(); boxes.len()];
        for n in [2, 9, 12] {
            observations[n].labels.push(super::super::LabelRead {
                corners: boxes[n].0,
                literal: n.to_string(),
                origin: "beside".into(),
                ordinal: Some(n as u32),
                dotted: true,
                ambiguous: false,
            });
        }
        let numbering = held((0..=12).map(|i| (i > 1).then_some(i)).collect());
        let top = |items: &[Quad]| {
            occupied_column_top(
                items.iter().copied().enumerate(),
                &observations,
                &numbering,
                writing,
            )
        };
        assert!((top(&boxes).unwrap() - 60.).abs() < 0.01);
        assert!(
            occupied_column_top(
                boxes.iter().copied().enumerate(),
                &observations,
                &Numbering::None,
                writing,
            )
            .is_some()
        );
        let mut split = boxes;
        split[6] = split[5];
        assert!(top(&split).is_none());
    }

    #[test]
    fn measured_start_needs_three_collinear_ordinals_and_no_earlier_column() {
        let direction = crate::page_frame::test_direction(17.);
        let writing = WritingFrame::Page(direction);
        let at = |n: u32, x: f32, y: f32| {
            let q = Quad([(x, y), (x + 10., y), (x + 10., y + 20.), (x, y + 20.)]);
            super::super::WordEvidence {
                labels: vec![super::super::LabelRead {
                    corners: direction.quad_to_photo(&q).0,
                    literal: n.to_string(),
                    origin: "standalone".into(),
                    ordinal: Some(n),
                    dotted: false,
                    ambiguous: false,
                }],
                ..Default::default()
            }
        };
        let mut rows = vec![at(1, 10., 100.), at(2, 11., 150.), at(3, 10., 200.)];
        assert!((measured_top(&rows, writing).unwrap() - 85.).abs() < 0.01);
        assert!(measured_top(&rows[..2], writing).is_none());
        rows.push(at(2, 12., 650.));
        assert!((measured_top(&rows, writing).unwrap() - 85.).abs() < 0.01);
        rows.pop();
        rows.push(at(7, 200., 25.));
        assert!(measured_top(&rows, writing).is_none());
        rows.pop();
        rows[2] = at(3, 150., 200.);
        assert!(measured_top(&rows, writing).is_none());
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
