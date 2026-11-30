//! Label-cut geometry and crop-owned evidence, with actual decision diagnostics.
use super::*;
use serde_json::json;

/// A dotted label owns its detached punctuation as well as its digit strokes.
/// Propose just one cut, before any token OCR: discard reading-margin pixels
/// from the gap mask, then pass small detached marks following the first span.
/// A multi-character head additionally needs a separated low dot delimiting
/// the whole prefix; a gap between its digits is not a word boundary.
/// The actual readers still see the original pixels, including their margins.
#[cfg(test)]
fn dotted_offset(
    crop: &GrayImage,
    content: crate::split::Frame,
    whole: &str,
    trace: &mut Option<DecisionTrace>,
) -> Option<u32> {
    dotted_gap(crop, content, whole, binarise(crop), trace)
}

pub(super) fn measured_prefix_offset(
    photo: &RgbImage,
    crop: &GrayImage,
    quad: &Quad,
    frame: crate::split::Frame,
    content: crate::split::Frame,
    whole: &str,
    trace: &mut Option<DecisionTrace>,
) -> Option<u32> {
    let ink = binarise(crop);
    let gap = colour_gap(photo, frame, whole, &ink);
    let previous = dotted_gap(crop, content, whole, ink, trace)
        .or_else(|| printed_prefix_offset(photo, crop, frame, whole));
    DecisionTrace::push(
        trace,
        || json!({"rule":"prefix_ink_transition", "colour_gap":gap, "ordinary_cut":previous}),
    );
    let ordinary = match gap {
        Some((left, right)) if previous.is_none_or(|x| x < left || x > right) => {
            Some((left + right) / 2)
        }
        _ => previous,
    };
    ordinary.or_else(|| {
        let prefix = crate::numbering::dotted::prefix(whole)?;
        if !matches!(prefix.label(), Label::Exact(_)) || prefix.remainder.is_empty() {
            return None;
        }
        // A cast shadow can connect the numeral, its period, and bare paper
        // in the global mask. Use the same shadow correction as crop fitting.
        let (ink, level) = grid::source_ink_with_level(photo, quad, frame, crop);
        if level.is_some() {
            return None;
        }
        let cut = colour_gap(photo, frame, whole, &ink)
            .map(|(l, r)| (l + r) / 2)
            .or_else(|| dotted_gap(crop, content, whole, ink.clone(), trace))?;
        let adjusted = skip_exposed_rule(photo, frame, &ink, cut).unwrap_or(cut);
        DecisionTrace::push(
            trace,
            || json!({"rule":"shadowed_prefix_gap", "cut_x":adjusted, "preliminary":cut}),
        );
        Some(adjusted)
    })
}

/// After the numeral, the first dark column can be the beginning of a printed
/// field. Only pass it when a thin straight line continues through the word
/// and into the photograph beyond the crop. Stop before any other ink.
fn skip_exposed_rule(
    photo: &RgbImage,
    frame: crate::split::Frame,
    ink: &[Vec<bool>],
    cut: u32,
) -> Option<u32> {
    let h = ink.len();
    let w = ink.first()?.len();
    let start = (cut as usize..w).find(|&x| ink.iter().any(|row| row[x]))?;
    if w - start < h || h < 8 {
        return None;
    }
    let top = ink.iter().position(|r| r[start])?;
    let bottom = ink.iter().rposition(|r| r[start])?;
    if bottom - top + 1 > h.div_ceil(16) {
        return None;
    }
    let center = (top + bottom) as f32 / 2.;
    let radius = ((bottom - top) / 2 + 2) as isize;
    let sample = |x: usize, y: isize| {
        let (dx, dy) = turn(
            x as f32 + 0.5 - w as f32 / 2.,
            y as f32 + 0.5 - h as f32 / 2.,
            frame.angle,
        );
        let (x, y) = (frame.cx + dx, frame.cy + dy);
        if x < 0. || y < 0. {
            return None;
        }
        let p = photo.get_pixel_checked(x as u32, y as u32)?.0;
        Some((u16::from(p[0]) + u16::from(p[1]) + u16::from(p[2])) / 3)
    };
    // Find the distal end on the real page. A rule must stay darker than
    // both its local paper flanks for half a letter height outside the box.
    let distal = w + h / 2;
    let mut first_supported = None;
    for end in 0..h {
        let slope = (end as f32 - center) / (distal - start) as f32;
        if slope.abs() > 0.15 {
            continue;
        }
        let line = |x: usize| (center + slope * (x - start) as f32).round() as isize;
        let exposed = (w..=distal).all(|x| {
            let y = line(x);
            let Some(above) = sample(x, y - radius - 1) else {
                return false;
            };
            let Some(below) = sample(x, y + radius + 1) else {
                return false;
            };
            (y - radius..=y + radius)
                .filter_map(|v| sample(x, v))
                .min()
                .is_some_and(|dark| dark + 16 < above.min(below))
        });
        if !exposed {
            continue;
        }
        let mut first_letter = None;
        let mut clear = 0;
        let continuous = (start..w).all(|x| {
            let y = line(x);
            let lo = (y - radius).clamp(0, h as isize) as usize;
            let hi = (y + radius + 1).clamp(0, h as isize) as usize;
            if !ink[lo..hi].iter().any(|r| r[x]) {
                return false;
            }
            let outside = (0..lo).chain(hi..h).any(|v| ink[v][x]);
            if outside && first_letter.is_none() {
                // A handwritten entry stroke joined to the line has ambiguous
                // ownership. Keep it in the crop.
                if (lo > 0 && ink[lo - 1][x]) || (hi < h && ink[hi][x]) {
                    return false;
                }
                first_letter = Some(x);
            }
            if !outside {
                clear += 1;
            }
            true
        });
        if continuous && clear >= h / 2 {
            if let Some(x) = first_letter.filter(|&x| x >= start + h / 8) {
                first_supported = Some(first_supported.map_or(x, |prior: usize| prior.min(x)));
            }
        }
    }
    // Preserve the earliest pen column allowed by any supported slope.
    first_supported.map(|x| x.saturating_sub(1) as u32)
}

/// A differently printed label and a handwritten word can touch the same
/// baseline. Compare their ink in the middle of the characters, then require
/// a single transition and a clear gap. Token and suffix OCR verify the cut.
fn colour_gap(
    photo: &RgbImage,
    frame: crate::split::Frame,
    whole: &str,
    ink: &[Vec<bool>],
) -> Option<(u32, u32)> {
    let Label::Exact(_) = crate::numbering::dotted::prefix(whole)?.label() else {
        return None;
    };
    measured_ink_colour_gap(photo, frame, ink)
}

pub(super) fn measured_ink_colour_gap(
    photo: &RgbImage,
    frame: crate::split::Frame,
    ink: &[Vec<bool>],
) -> Option<(u32, u32)> {
    let h = ink.len();
    let w = ink.first()?.len();
    if h < 8 || w < h * 2 {
        return None;
    }
    let mut columns = Vec::new();
    for x in 0..w {
        let mut colours: [Vec<i16>; 2] = Default::default();
        for y in h / 4..h - h / 4 {
            if !ink[y][x] {
                continue;
            }
            let (dx, dy) = turn(
                x as f32 + 0.5 - w as f32 / 2.,
                y as f32 + 0.5 - h as f32 / 2.,
                frame.angle,
            );
            let (px, py) = (
                (frame.cx + dx).floor() as i32,
                (frame.cy + dy).floor() as i32,
            );
            if px < 0 || py < 0 {
                continue;
            }
            let [r, g, b] = photo
                .get_pixel_checked(px as u32, py as u32)?
                .0
                .map(i16::from);
            colours[0].push(r - g);
            colours[1].push(b - g);
        }
        if colours[0].len() < 3 {
            continue;
        }
        columns.push((
            x,
            colours.map(|mut c| {
                let m = c.len() / 2;
                *c.select_nth_unstable(m).1
            }),
        ));
    }
    let first = columns.first()?.0;
    let mut best = None;
    for axis in 0..2 {
        let levels = |start, end| {
            let mut v: Vec<_> = columns
                .iter()
                .filter(|(x, _)| (start..end).contains(x))
                .map(|(_, c)| c[axis])
                .collect();
            v.sort_unstable();
            (v.len() >= 3).then(|| (v[v.len() / 4], v[v.len() / 2], v[3 * v.len() / 4]))
        };
        let (lo, label, hi) = levels(first, first + h / 3)?;
        let (low, pen, high) = levels(w / 2, w)?;
        let separation = (label - pen).abs();
        if separation <= 3 * (hi - lo).max(high - low).max(8) {
            continue;
        }
        let is_label = |v: i16| (v - label).abs() < (v - pen).abs();
        // Rank the actual paper gaps by the number of columns attributed to
        // the wrong ink on either side. A single blended edge pixel is common
        // on a photographed numeral and cannot establish the start of a word.
        let mut remaining_labels = columns.iter().filter(|(_, c)| is_label(c[axis])).count();
        let mut leading_pen = 0;
        for (i, pair) in columns.windows(2).enumerate() {
            if is_label(pair[0].1[axis]) {
                remaining_labels -= 1;
            } else {
                leading_pen += 1;
            }
            let left = pair[0].0 + 1;
            let right = pair[1].0;
            if right as f32 >= crate::numbering::LABEL_ASPECT_LIMIT * frame.h {
                break;
            }
            let seen = i + 1;
            if right - left <= (TRIM.gap * h as f32) as usize
                || 4 * leading_pen > seen
                || 4 * remaining_labels > columns.len() - seen
            {
                continue;
            }
            let rank = (
                leading_pen + remaining_labels,
                std::cmp::Reverse(separation),
            );
            if best.is_none_or(|(previous, _)| rank < previous) {
                best = Some((rank, (left as u32, right as u32)));
            }
        }
    }
    best.map(|(_, g)| g)
}

fn dotted_gap(
    crop: &GrayImage,
    content: crate::split::Frame,
    whole: &str,
    mut ink: Vec<Vec<bool>>,
    trace: &mut Option<DecisionTrace>,
) -> Option<u32> {
    for (y, row) in ink.iter_mut().enumerate() {
        for (x, value) in row.iter_mut().enumerate() {
            if (x as f32 + 0.5 - crop.width() as f32 / 2.).abs() > content.w / 2.
                || (y as f32 + 0.5 - crop.height() as f32 / 2.).abs() > content.h / 2.
            {
                *value = false;
            }
        }
    }
    strip_rules(&mut ink);
    let spans = split_columns(&ink, TRIM);
    let small = |&(x0, x1): &(usize, usize)| {
        let rows: Vec<_> = ink
            .iter()
            .enumerate()
            .filter(|(_, row)| row[x0..x1].iter().any(|&v| v))
            .map(|(y, _)| y)
            .collect();
        let height = rows
            .last()
            .zip(rows.first())
            .map_or(0, |(last, first)| last - first + 1);
        ((x1 - x0) as f32) < crate::split::SMALL_INK_RATIO * content.h
            && (height as f32) < crate::split::SMALL_INK_RATIO * content.h
    };
    let word_span = spans
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, span)| !small(span));
    let initial_candidate = word_span.map(|(_, &(x, _))| x as u32);
    let mut candidate = initial_candidate;
    let head = crate::numbering::dotted::prefix(whole).map(|p| p.head);
    let multi_character_head = head.is_some_and(|s| s.chars().count() > 1);
    let content_left = (crop.width() as f32 - content.w) / 2.;
    // TRIM may join a digit to its dot, hiding the label terminator inside a
    // span. Inspect every non-overlapping component gap before applying its
    // median-gap grouping; zero here means no grouping, not a tuned threshold.
    let outside_extent = candidate.is_some_and(|x| {
        x as f32 - content_left >= crate::numbering::LABEL_ASPECT_LIMIT * content.h
    });
    let inspect_single =
        outside_extent && head.is_some_and(|s| s.len() == 1 && s.as_bytes()[0].is_ascii_digit());
    let components = if multi_character_head || inspect_single {
        split_columns(
            &ink,
            Split {
                factor: 0.,
                gap: 0.,
                ..TRIM
            },
        )
    } else {
        Vec::new()
    };
    let delimiter = components.iter().enumerate().skip(1).find(|(i, span)| {
        if !small(span) {
            return false;
        }
        let (x0, x1) = **span;
        if x1 as f32 - content_left >= crate::numbering::LABEL_ASPECT_LIMIT * content.h {
            return false;
        }
        // Typeset punctuation can sit closer to the last digit than the
        // grouping threshold. When both numeral strokes are accounted for,
        // measure the separation from the word on the other side of the dot.
        let isolated_before = (x0 - components[i - 1].1) as f32 > TRIM.gap * content.h;
        let digits_then_gap = head.is_some_and(|s| {
            s.len() == *i
                && s.bytes().all(|b| b.is_ascii_digit())
                && components[..*i].iter().all(|span| !small(span))
                && components.get(i + 1).is_some_and(|next| {
                    next.0 - x1 > x1 - x0 && (next.0 - x1) as f32 > TRIM.gap * content.h
                })
        });
        if !isolated_before && !digits_then_gap {
            return false;
        }
        let rows: Vec<_> = ink
            .iter()
            .enumerate()
            .filter(|(_, row)| row[x0..x1].iter().any(|&v| v))
            .map(|(y, _)| y)
            .collect();
        // A label's full stop is below the line centre. An i-dot above a
        // word is not evidence to consume that word's initial strokes.
        rows.first()
            .zip(rows.last())
            .is_some_and(|(first, last)| first + last + 1 > crop.height() as usize)
    });
    if multi_character_head && candidate.is_some() {
        // The whole read already says there is more than one label character.
        // Without a separated low dot we cannot certify a gap between digits
        // as label-free. Refuse rather than ask suffix OCR to hide the residue.
        candidate = delimiter.and_then(|(dot_index, &(_, dot_end))| {
            if candidate.unwrap() as usize >= dot_end {
                candidate
            } else {
                components[dot_index + 1..]
                    .iter()
                    .find(|s| !small(s))
                    .map(|s| s.0 as u32)
            }
        });
    }
    // Widely spaced lowercase letters can individually be the size of
    // punctuation. A low period immediately after a single numeral and
    // a wider blank interval beyond it identify the start of that word.
    if inspect_single {
        if let Some((1, &(_, dot_end))) = delimiter {
            if let Some(&(start, _)) = components.get(2) {
                if start - dot_end > components[1].0 - components[0].1
                    && candidate.is_some_and(|x| x as usize > start)
                {
                    candidate = Some(start as u32);
                }
            }
        }
    }
    // With exactly one gap the median equals that gap. The ordinary
    // grouping therefore joins even a clearly separated numeral and a
    // connected cursive word. For a known one-digit prefix, propose that
    // gap to the existing token and suffix readers for corroboration.
    let mut sole_gap = false;
    if candidate.is_none() && spans.len() == 1
        && crate::numbering::dotted::prefix(whole).is_some_and(|p| {
            p.head.len() == 1 && p.head.as_bytes()[0].is_ascii_digit()
                && Word::from_bip39(p.remainder.trim()).is_some()
        })
    {
        let raw = split_columns(&ink, Split { factor: 0., gap: 0., ..TRIM });
        if let [label, word] = raw.as_slice()
            && !small(label) && !small(word)
            && word.1 - word.0 > label.1 - label.0
            && (word.0 - label.1) as f32 > TRIM.gap * content.h
        {
            candidate = Some(word.0.saturating_sub(1) as u32);
            sole_gap = true;
        }
    }
    let cut = candidate.filter(|&x| {
        let width = x as f32 - content_left;
        width > 0.
            && width < crate::numbering::LABEL_ASPECT_LIMIT * content.h
            && x + 2 < crop.width()
    });
    DecisionTrace::push(trace, || {
        json!({
            "rule":"dotted_label_gap", "status":"evaluated",
            "content_width":content.w, "content_height":content.h,
            "crop_size":[crop.width(), crop.height()], "margin_ink_excluded":true,
            "spans":spans, "initial_word_span":word_span.map(|(i, _)| i),
            "initial_candidate_cut_x":initial_candidate,
            "component_spans":components, "label_delimiter_span":delimiter.map(|(i, _)| i),
            "multi_character_head":multi_character_head,
            "delimiter_min_gap":TRIM.gap * content.h,
            "delimiter_position":"below_line_centre",
            "small_mark_ratio":crate::split::SMALL_INK_RATIO,
            "label_aspect_limit":crate::numbering::LABEL_ASPECT_LIMIT,
            "candidate_cut_x":candidate, "cut_x":cut,
            "reason":if cut.is_some() && sole_gap {"sole_gap_before_connected_word"}
                else if cut.is_some() && multi_character_head {"after_multi_character_label_delimiter"}
                else if cut.is_some() {"after_label_and_detached_marks"}
                else if initial_candidate.is_some() && multi_character_head && delimiter.is_none() {"unresolved_multi_character_label"}
                else if candidate.is_some() {"outside_label_extent"} else {"no_word_span"},
        })
    });
    cut
}

/// A tightly set printed number can have too little whitespace for the
/// ordinary gap estimate. Compare the actual colour of both digits and the
/// period with the word, then let the usual token and suffix readers verify
/// the proposed cut. All coordinates refer to the original recognition crop.
pub(super) fn printed_prefix_offset(
    photo: &RgbImage,
    crop: &GrayImage,
    frame: crate::split::Frame,
    whole: &str,
) -> Option<u32> {
    let prefix = crate::numbering::dotted::prefix(whole)?;
    if prefix.head.len() != 2 || !prefix.head.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let mut ink = binarise(crop);
    strip_rules(&mut ink);
    let spans = split_columns(
        &ink,
        Split {
            factor: 0.,
            gap: 0.,
            ..TRIM
        },
    );
    let [a, b, dot, word, ..] = spans.as_slice() else {
        return None;
    };
    if word.0 <= dot.1
        || word.1 - word.0 < dot.1 - dot.0
        || word.0 as f32 >= crate::numbering::LABEL_ASPECT_LIMIT * frame.h
    {
        return None;
    }
    let stats = |&(start, end): &(usize, usize)| -> Option<(usize, usize, [i16; 2])> {
        let mut channels: [Vec<i16>; 2] = Default::default();
        let mut top = ink.len();
        let mut bottom = 0;
        for (y, row) in ink.iter().enumerate() {
            for x in start..end {
                if !row[x] {
                    continue;
                }
                let (dx, dy) = turn(
                    x as f32 + 0.5 - crop.width() as f32 / 2.,
                    y as f32 + 0.5 - crop.height() as f32 / 2.,
                    frame.angle,
                );
                let (px, py) = (
                    (frame.cx + dx).floor() as i32,
                    (frame.cy + dy).floor() as i32,
                );
                if px < 0 || py < 0 {
                    continue;
                }
                let [r, g, b] = photo
                    .get_pixel_checked(px as u32, py as u32)?
                    .0
                    .map(i16::from);
                top = top.min(y);
                bottom = bottom.max(y + 1);
                channels[0].push(r - g);
                channels[1].push(b - g);
            }
        }
        if channels[0].len() < 3 {
            return None;
        }
        Some((
            top,
            bottom,
            channels.map(|mut vs| {
                let n = vs.len() / 2;
                *vs.select_nth_unstable(n).1
            }),
        ))
    };
    let (ta, ba, ca) = stats(a)?;
    let (tb, bb, cb) = stats(b)?;
    let (td, bd, cd) = stats(dot)?;
    let (_, _, cw) = stats(word)?;
    let height = (ba - ta).min(bb - tb);
    if height < 4
        || ba.abs_diff(bb) > height / 3
        || ta.abs_diff(tb) > height / 3
        || td < ta.max(tb) + height / 2
        || (bd - td).max(dot.1 - dot.0) > height / 3
    {
        return None;
    }
    let distance = |a: [i16; 2], b: [i16; 2]| (a[0] - b[0]).abs().max((a[1] - b[1]).abs());
    let spread = distance(ca, cb).max(distance(ca, cd)).max(distance(cb, cd));
    let separation = [ca, cb, cd].into_iter().map(|v| distance(v, cw)).min()?;
    // When the pen and print have the same colour, use the baseline of the
    // two digits. A long handwritten descender can put their period in the
    // upper half of the overall crop. Compare paper gaps to other paper
    // gaps within this numeral. Use the period radius as the clearance
    // for deciding whether the gap after the period is distinctly wider.
    let word_gap = word.0 - dot.1;
    let label_gap = (b.0 - a.1).max(dot.0 - b.1);
    let period_radius = (dot.1 - dot.0).div_ceil(2);
    let isolated_label = word_gap >= label_gap + period_radius
        && word_gap > dot.1 - dot.0
        && bd.abs_diff(ba.min(bb)) <= height / 3
        && Word::from_bip39(prefix.remainder).is_some();
    (separation > 3 * spread.max(8) || isolated_label).then_some(word.0 as u32)
}

/// The full line and the adopted word crop agree on the literal suffix.
pub(super) fn verified_word_start(word: &WordBox) -> Option<(u32, Quad)> {
    let original = word.evidence.confirmed_prefix_cut()?;
    let prefix = crate::numbering::dotted::prefix(&original.raw.text)?;
    let Label::Exact(number) = prefix.label() else { return None };
    let suffix = prefix.remainder.trim();
    let read = word.raw.as_ref()?.text.trim();
    (suffix.bytes().all(|c| c.is_ascii_alphabetic()) && !suffix.is_empty()
        && suffix.eq_ignore_ascii_case(read)).then_some((number, word.quad))
}

fn skipped(p: &mut Prepared, reason: &str) {
    DecisionTrace::push(
        &mut p.decisions,
        || json!({"rule":"cut_read", "status":"skipped", "reason":reason}),
    );
}

fn confidence_accepts(p: &mut Prepared, after: &Past) -> bool {
    let before_top = p.ranked.first().map_or(0.0, |r| r.1);
    let after_top = after.ranked.first().map_or(0.0, |r| r.1);
    let accepted = after_top + CUT_TOLERANCE >= before_top;
    DecisionTrace::push(&mut p.decisions, || {
        json!({"rule":"cut_confidence", "status":"evaluated",
        "before_top":before_top, "after_top":after_top, "tolerance":CUT_TOLERANCE,
        "comparison":"after_top + tolerance >= before_top", "accepted":accepted})
    });
    accepted
}

// The whole reader may mistake a numeral for a letter while reading the
// following word consistently. Require an independently read, delimited
// numeral on the other side of the measured gap before trying the word alone.
fn suffix_after_isolated_label<'a>(whole: &'a str, token: &str) -> Option<&'a str> {
    let token = token.trim();
    if !token.ends_with([')', ']', ':']) || !matches!(label_of(token), Some(Label::Exact(1..=24))) {
        return None;
    }
    let (head, rest) = whole.trim().split_once(char::is_whitespace)?;
    let word = rest.trim();
    (label_of(head) == Some(Label::Shaped) && !word.is_empty() && word.chars().all(char::is_alphabetic))
        .then_some(word)
}

/// Both the labelled line and its word-only crop contained the same initial
/// letters. A later crop that reads only the tail has lost that evidence.
pub(super) fn loses_repeated_start(word: &WordBox, reread: Option<&LineRead>) -> bool {
    let (Some(original), Some(before), Some(after)) = (&word.evidence.original, &word.raw, reread)
    else {
        return false;
    };
    let (before, after) = (before.text.trim(), after.text.trim());
    if after.is_empty() || after.len() >= before.len()
        || !before.get(before.len() - after.len()..).is_some_and(|s| s.eq_ignore_ascii_case(after))
    {
        return false;
    }
    verified_word_start(word).is_some() || word.label.as_deref()
        .and_then(|token| suffix_after_isolated_label(&original.raw.text, token))
        .is_some_and(|suffix| suffix.eq_ignore_ascii_case(before))
}

/// A corroborated dotted label plus a literal whole word in the suffix is
/// stronger cut evidence than classifier confidence on a label-bearing crop.
/// Exact words already present in the whole or cleaned remainder must survive.
fn dotted_accepts(p: &mut Prepared, whole: &str, after: &Past) -> bool {
    let literal = after.read.text.trim();
    let suffix = literal.trim_matches(|c: char| c == '.' || c.is_whitespace());
    let usable = !suffix.is_empty()
        && after.read.confidence.is_finite()
        && (0. ..=1.).contains(&after.read.confidence);
    let word = usable.then(|| Word::from_bip39(suffix)).flatten();
    let normalized = normalise(whole);
    let original_word = Word::from_bip39(&normalized);
    let remainder_word = crate::numbering::dotted::prefix(whole).and_then(|p| {
        Word::from_bip39(
            p.remainder
                .trim_matches(|c: char| c == '.' || c.is_whitespace()),
        )
    });
    let preserved = [original_word, remainder_word]
        .into_iter()
        .flatten()
        .all(|w| Some(w) == word);
    let decision = if !usable {
        Some((false, "unusable_word_only_read"))
    } else if !preserved {
        Some((false, "cut_changes_existing_exact_word"))
    } else if word.is_some() {
        Some((true, "corroborated_label_and_exact_word"))
    } else {
        None
    };
    DecisionTrace::push(&mut p.decisions, || {
        json!({
            "rule":"dotted_cut_word", "status":"evaluated", "whole_literal":whole,
            "cut_literal":after.read.text, "word_witness":word.map(Word::as_str),
            "whole_word":original_word.map(Word::as_str), "remainder_word":remainder_word.map(Word::as_str),
            "accepted":decision.map(|d| d.0),
            "reason":decision.map_or("no_exact_word_use_existing_confidence_rule", |d| d.1),
        })
    });
    if let Some((accepted, _)) = decision {
        DecisionTrace::push(&mut p.decisions, || {
            json!({"rule":"cut_confidence",
            "status":"skipped", "reason":"literal_word_guard_decided"})
        });
        accepted
    } else {
        confidence_accepts(p, after)
    }
}

/// OCR at the very first ink column can lose the initial letter. A second
/// cut inside the measured paper gap keeps the label outside both crops.
fn inside_prefix_gap(crop: &GrayImage, cut: u32) -> Option<u32> {
    if cut >= crop.width() {
        return None;
    }
    let mut ink = binarise(crop);
    strip_rules(&mut ink);
    let label_end = 1
        + (0..cut as usize)
            .rev()
            .find(|&x| ink.iter().any(|row| row[x]))?;
    let gap = cut.checked_sub(label_end as u32)?;
    (gap as f32 > TRIM.gap * crop.height() as f32).then_some(label_end as u32 + gap / 2)
}

/// A held ordinal and a separate reading of the ink on the left can
/// establish its role even if a digit and period touch, or the word-only
/// OCR makes a different guess. Split only at a dominant empty interval.
fn held_label_gap(crop: &GrayImage, check_ruling: bool) -> Option<((u32, u32), Option<u32>)> {
    let mut ink = binarise(crop);
    strip_rules(&mut ink);
    let ordinary = dominant_label_gap(&ink);
    if !check_ruling {
        return ordinary.map(|gap| (gap, None));
    }
    // A pale printed baseline can interrupt a real paper gap. Estimate
    // pen intensity from the foreground alone. Use the larger gap only
    // when its middle is clear except for a thin band of the original ink.
    let samples: Vec<_> = crop
        .pixels()
        .zip(ink.iter().flatten())
        .filter_map(|(p, &set)| set.then_some(p.0[0]))
        .collect();
    if samples.is_empty() {
        return ordinary.map(|gap| (gap, None));
    }
    let histogram = GrayImage::from_raw(samples.len() as u32, 1, samples).unwrap();
    let pen = imageproc::contrast::otsu_level(&histogram);
    let mut dark = ink.clone();
    for (set, pixel) in dark.iter_mut().flatten().zip(crop.pixels()) {
        *set &= pixel.0[0] <= pen;
    }
    dominant_label_gap(&dark)
        .and_then(|(l, r)| {
            let width = r - l;
            if ordinary.is_some_and(|(a, b)| width <= b - a) {
                return None;
            }
            let middle = (l + width / 4) as usize..(r - width / 4) as usize;
            let mut rows = ink
                .iter()
                .enumerate()
                .filter(|(_, row)| row[middle.clone()].iter().any(|&v| v))
                .map(|(y, _)| y);
            let band = rows
                .next()
                .map(|first| first..=rows.last().unwrap_or(first));
            if band
                .as_ref()
                .is_some_and(|ys| ys.end() - ys.start() + 1 > (crop.height() as usize).div_ceil(16))
            {
                return None;
            }
            // The midpoint is a good place to read the isolated numeral.
            // On the word side a long piece of ruling can anchor the final
            // trim there. Follow only the measured paper/line band and stop
            // one source pixel before the first evidence of handwriting.
            let mid = l + width / 2;
            let start = (mid..r)
                .find(|&x| {
                    ink.iter().enumerate().any(|(y, row)| {
                        row[x as usize] && !band.as_ref().is_some_and(|ys| ys.contains(&y))
                    })
                })
                .unwrap_or(r);
            Some(((l, r), Some(start.saturating_sub(1).max(mid))))
        })
        .or_else(|| ordinary.map(|gap| (gap, None)))
}

fn dominant_label_gap(ink: &[Vec<bool>]) -> Option<(u32, u32)> {
    let spans = split_columns(
        ink,
        Split {
            factor: 0.,
            gap: 0.,
            ..TRIM
        },
    );
    let &(first, _) = spans.first()?;
    let &(_, end) = spans.last()?;
    let height = ink.len() as f32;
    let mut gaps = spans
        .windows(2)
        .map(|pair| (pair[0].1, pair[1].0))
        .collect::<Vec<_>>();
    gaps.sort_unstable_by_key(|(a, b)| b - a);
    let (left, right) = gaps.pop()?;
    let gap = right - left;
    let runner_up = gaps.last().map_or(0, |(a, b)| b - a);
    (gap > runner_up * 2
        && gap as f32 > TRIM.gap * height
        && (left - first) as f32 <= crate::numbering::LABEL_ASPECT_LIMIT * height
        && end - right > left - first)
        .then_some((left as u32, right as u32))
}

/// `read_past` owns the same crop/classifier/OCR work as before. The closure is
/// also the fake-reader seam: tracing must never invoke it to fill a history gap.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply(
    p: &mut Prepared,
    owned: &mut WordEvidence,
    number: Option<u32>,
    held: bool,
    label_box: bool,
    evidence: Option<Evidence>,
    can_read: bool,
    margin: f32,
    mut read_prefix: impl FnMut(&GrayImage) -> Result<LineRead, String>,
    mut read_past: impl FnMut(&mut Prepared, u32) -> Result<Past, String>,
) -> Result<(bool, bool), String> {
    let (mut narrowed_box, mut trim_stray) = (false, false);
    let (Some(read), true) = (p.read.clone(), can_read) else {
        skipped(
            p,
            if !can_read {
                "no_recogniser"
            } else {
                "no_whole_read"
            },
        );
        return Ok((false, false));
    };
    let dotted = owned
        .labels
        .iter()
        .any(|l| l.dotted && l.origin != "beside");
    DecisionTrace::push(&mut p.decisions, || {
        json!({"rule":"cut_branch", "status":"evaluated",
        "standalone_label":label_box, "own_dotted_evidence":dotted, "held_number":number,
        "held_sequence":held, "whole_literal":read.text, "token_literal":p.token.as_ref().map(|t| &t.text),
        "gap_cut_x":p.cut})
    });
    if label_box {
        skipped(p, "standalone_label");
    } else if dotted {
        let token = p.token.as_ref().map(|t| t.text.trim());
        // A known ordinal can be read with punctuation from the paper ruling.
        // Require the number in the whole crop and an exact vocabulary suffix.
        let exact_numbered_word = held
            && crate::numbering::dotted::prefix(&read.text).is_some_and(|prefix| {
                Some(prefix.label()) == number.filter(|n| (1..=24).contains(n)).map(Label::Exact)
                    && Word::from_bip39(
                        prefix
                            .remainder
                            .trim_matches(|c: char| c == '.' || c.is_whitespace()),
                    )
                    .is_some()
            });
        let sequence_agrees = exact_numbered_word
            && token.is_some_and(|t| {
                (!t.is_empty() && t.bytes().all(|c| c == b'.'))
                    || crate::numbering::dotted::prefix(t).is_some_and(|prefix| {
                        number.is_some()
                            && prefix.head.parse::<u32>().ok() == number
                            && prefix.remainder.bytes().all(|c| c.is_ascii_punctuation())
                    })
            });
        let corroborated = p
            .cut
            .map(|_| evidence::dotted_cut(&read.text, token) || sequence_agrees);
        DecisionTrace::push(&mut p.decisions, || {
            json!({"rule":"dotted_cut_corroboration",
            "status":if corroborated.is_some() {"evaluated"} else {"skipped"},
            "reason":if p.cut.is_none() {Some("no_gap")} else {None},
            "held_number_matches_period_token":sequence_agrees,"accepted":corroborated})
        });
        if let Some(cut) = p.cut.filter(|_| corroborated == Some(true)) {
            let after = read_past(p, cut)?;
            let mut accepted = dotted_accepts(p, &read.text, &after).then_some((cut, after));
            if accepted.is_none() && exact_numbered_word {
                if let Some(mid) = inside_prefix_gap(&p.crop, cut) {
                    let retry = read_past(p, mid)?;
                    accepted = dotted_accepts(p, &read.text, &retry).then_some((mid, retry));
                }
            }
            if let Some((offset, after)) = accepted {
                owned.original = Some(p.adopt(offset, after, margin));
                narrowed_box = true;
            }
        } else {
            skipped(
                p,
                if p.cut.is_none() {
                    "no_gap"
                } else {
                    "token_does_not_corroborate_dot"
                },
            );
        }
        let unknown_ordinal_word = |prefix: &crate::numbering::dotted::Prefix<'_>| {
            number.is_none()
                && Word::from_bip39(prefix.remainder.trim()).is_some()
                && Word::from_bip39(&normalise(&read.text)).is_none()
        };
        if !narrowed_box
            && held
            && let Some(prefix) = crate::numbering::dotted::prefix(&read.text)
            && !prefix.head.is_empty()
            && prefix.remainder.chars().any(char::is_alphabetic)
            && (unknown_ordinal_word(&prefix)
                || (number.is_some()
                    && (Some(prefix.label()) == number.map(Label::Exact)
                        || (prefix.label() == Label::Shaped
                            && prefix.head.chars().all(|c| {
                                c.is_ascii_digit() || crate::numbering::SHAPED.contains(c)
                            })
                            && Word::from_bip39(&normalise(&read.text)).is_none()))))
            && let Some(((left, right), word_edge)) = held_label_gap(
                &p.crop,
                exact_numbered_word || unknown_ordinal_word(&prefix),
            )
        {
            let mid = left + (right - left) / 2;
            let ruled = word_edge.is_some();
            let token = match (&p.token, p.cut) {
                (Some(t), Some(cut)) if (left..=right).contains(&cut) => t.clone(),
                _ => read_prefix(
                    &image::imageops::crop_imm(&p.crop, 0, 0, mid, p.crop.height()).to_image(),
                )?,
            };
            let literal = token.text.trim();
            let repeated_head = crate::numbering::dotted::prefix(literal).is_some_and(|isolated| {
                isolated.head.eq_ignore_ascii_case(prefix.head)
                    && isolated.remainder.bytes().all(|b| b.is_ascii_punctuation())
            });
            let agrees = number.is_some()
                && (label_of(literal) == number.map(Label::Exact) || repeated_head);
            // Determine crop ownership separately from ordinal assignment.
            // With no trusted row number, require independent readings of
            // both sides of the measured gap: a numeral and the same word.
            let isolated_number = matches!(label_of(literal), Some(Label::Exact(1..=24)));
            let check_word = (literal.is_empty() && exact_numbered_word)
                || (unknown_ordinal_word(&prefix) && isolated_number)
                || (ruled && agrees);
            let mut accepted = false;
            if agrees || check_word {
                let cut = word_edge.unwrap_or(mid);
                for offset in [Some(cut), (cut != mid).then_some(mid)]
                    .into_iter()
                    .flatten()
                {
                    let after = read_past(p, offset)?;
                    accepted = (agrees && !ruled)
                        || prefix
                            .remainder
                            .trim()
                            .eq_ignore_ascii_case(after.read.text.trim());
                    if accepted {
                        owned.original = Some(p.adopt(offset, after, margin));
                        narrowed_box = true;
                        break;
                    }
                }
            }
            DecisionTrace::push(&mut p.decisions, || {
                json!({"rule":"held_label_in_clear_gap",
                "ordinal":number,"gap":[left,right],"across_ruling":ruled,"measured_word_edge":word_edge,"left_literal":literal,"check_exact_suffix":check_word,"accepted":accepted})
            });
        }
        owned.matching = evidence::dotted_matching_traced(
            &read.text,
            narrowed_box.then(|| p.read.as_ref().unwrap().text.as_str()),
            &mut p.decisions,
        );
    } else if number.is_some() {
        // A held run allows an ink-supported cut, but still retains the
        // classifier-confidence veto. Otherwise strip only the matching text.
        let by_ink = evidence.is_some_and(Evidence::by_ink);
        DecisionTrace::push(&mut p.decisions, || {
            json!({"rule":"numbered_cut_evidence", "status":"evaluated",
            "evidence":evidence.map(|e| format!("{e:?}")), "by_ink":by_ink, "gap_cut_x":p.cut})
        });
        if let (true, Some(cut)) = (by_ink, p.cut) {
            let after = read_past(p, cut)?;
            if confidence_accepts(p, &after) {
                owned.original = Some(p.adopt(cut, after, margin));
                narrowed_box = true;
            }
        } else {
            skipped(
                p,
                if !by_ink {
                    "no_ink_label_evidence"
                } else {
                    "no_gap"
                },
            );
        }
        let rest = (!narrowed_box).then(|| past_label(&read.text));
        DecisionTrace::push(&mut p.decisions, || {
            json!({"rule":"numbered_matching", "status":if narrowed_box {"skipped"} else {"evaluated"},
            "reason":if narrowed_box {Some("cut_adopted")} else {None}, "whole_literal":read.text,
            "remainder":rest.flatten(), "removed_prefix_bytes":rest.flatten().map(|r| read.text.len()-r.len())})
        });
        if let Some(rest) = rest.flatten() {
            owned.matching = Some(MatchingRead {
                text: rest.to_owned(),
                original: false,
                removed_prefix_bytes: read.text.len() - rest.len(),
            });
        }
    } else if !held && leading_number(&read.text) {
        // No trusted run: the crop's own literal evidence decides.
        if let Some(cut) = p.cut {
            let after = read_past(p, cut)?;
            let decision =
                trim_decision_traced(&read.text, Some(&after.read.text), &mut p.decisions);
            if decision.narrowed {
                let original = decision.raw != after.read.text;
                owned.original = Some(p.adopt(cut, after, margin));
                narrowed_box = true;
                owned.matching = Some(MatchingRead {
                    text: decision.raw,
                    original,
                    removed_prefix_bytes: 0,
                });
            }
            trim_stray = decision.stray;
        } else {
            skipped(p, "no_gap");
        }
    } else if let Some(cut) = p.cut
        && let Some(suffix) = p.token.as_ref().and_then(|t| suffix_after_isolated_label(&read.text, &t.text))
    {
        // A page may have a reliable numbering sequence while this observation
        // has no assigned ordinal. Both sides of its own gap still identify the word.
        let after = read_past(p, cut)?;
        let accepted = suffix.eq_ignore_ascii_case(after.read.text.trim())
            && near(suffix, "isolated_label_suffix", &mut p.decisions);
        DecisionTrace::push(&mut p.decisions, || json!({
            "rule":"isolated_label_suffix","cut_x":cut,"whole_literal":read.text,
            "cut_literal":after.read.text,"accepted":accepted
        }));
        if accepted {
            owned.original = Some(p.adopt(cut, after, margin));
            narrowed_box = true;
        }
    } else {
        skipped(
            p,
            if held {
                "held_sequence_without_number"
            } else {
                "no_leading_number"
            },
        );
    }
    // A small label can disappear in the whole-line read, or leave only
    // its period. Read the compact mark at its own scale and require the
    // word beyond its measured gap to reproduce the entire literal word.
    let literal = read.text.trim();
    let suffix = if held && number.is_some() {
        literal.strip_prefix('.').unwrap_or(literal).trim()
    } else {
        literal
    };
    if !narrowed_box && !label_box && !trim_stray
        && (suffix != literal || p.token.as_ref().is_some_and(|t| t.text.trim().is_empty()))
        && Word::from_bip39(suffix).is_some()
        && let Some(mark) = p.cut.and_then(|cut| grid::numeral_and_period(&p.crop, cut))
    {
        let token = read_prefix(&mark.token)?;
        // If both reads saw only the period, check the separate tall glyph
        // against the known row number before discarding any ink.
        let digit = if suffix != literal && token.text.trim() == "." {
            let glyph = image::imageops::crop_imm(
                &mark.token, 0, 0, mark.digit_crop_width, mark.token.height(),
            );
            Some(read_prefix(&glyph.to_image())?)
        } else {
            None
        };
        let ordinal = match label_of(&digit.as_ref().unwrap_or(&token).text) {
            Some(Label::Exact(n @ 1..=24)) => Some(n),
            _ => None,
        };
        if ordinal.is_some() && number.is_none_or(|n| ordinal == Some(n)) {
            let after = read_past(p, mark.word_cut)?;
            if after.read.text.trim().eq_ignore_ascii_case(suffix) {
                owned.original = Some(p.adopt(mark.word_cut, after, margin));
                narrowed_box = true;
            }
        }
        DecisionTrace::push(&mut p.decisions, || json!({
            "rule":"compact_numeral_and_period","literal":token.text,
            "digit":digit.as_ref().map(|d| &d.text),
            "word":suffix,"cut_x":mark.word_cut,"accepted":narrowed_box
        }));
    }
    DecisionTrace::push(&mut p.decisions, || {
        json!({"rule":"cut_result", "status":"evaluated",
        "narrowed":narrowed_box, "trim_stray":trim_stray})
    });
    Ok((narrowed_box, trim_stray))
}

fn near(raw: &str, site: &str, trace: &mut Option<DecisionTrace>) -> bool {
    let result = crate::hybrid::near_list_evidence(raw, &CURRENT);
    DecisionTrace::push(trace, || {
        json!({"rule":"trim_near_list", "status":"evaluated", "site":site,
        "literal":raw, "normalized":result.normalized, "within_budget":result.within_budget,
        "witness":result.witness.map(|(w,d)| json!({"word":w.as_str(),"distance":d})),
        "budget":CURRENT.budget, "weights":{"substitute":CURRENT.substitute,"delete":CURRENT.delete,
            "insert":CURRENT.insert,"first":CURRENT.first}})
    });
    result.within_budget
}

pub(super) fn trim_decision_traced(
    raw: &str,
    raw2: Option<&str>,
    trace: &mut Option<DecisionTrace>,
) -> Trim {
    let whole = |stray| Trim {
        narrowed: false,
        raw: raw.to_owned(),
        stray,
    };
    let Some(raw2) = raw2 else {
        DecisionTrace::push(
            trace,
            || json!({"rule":"trim_literal", "status":"skipped", "reason":"no_cut_read"}),
        );
        return whole(false);
    };
    let read = normalise(raw);
    let exact = Word::from_bip39(&read).is_some();
    let same = exact.then(|| normalise(raw2) == read);
    DecisionTrace::push(trace, || {
        json!({"rule":"trim_whole_word", "status":"evaluated",
        "whole_literal":raw, "cut_literal":raw2, "normalized_whole":read,
        "exact_word":exact, "same_word_check":{"status":if exact {"evaluated"} else {"skipped"},
            "reason":if exact {None} else {Some("whole_not_exact")}, "equal":same}})
    });
    if let Some(same) = same {
        // A complete word in the original (e.g. 1 WALK) must survive the cut.
        DecisionTrace::push(trace, || {
            json!({"rule":"trim_literal", "status":"evaluated",
            "reason":"preserve_exact_whole_word", "narrowed":same, "stray":false,
            "near_list_check":{"status":"skipped","reason":"exact_whole_authoritative"}})
        });
        return if same {
            Trim {
                narrowed: true,
                raw: raw.to_owned(),
                stray: false,
            }
        } else {
            whole(false)
        };
    }
    let leading = leading_number(raw2);
    if leading {
        DecisionTrace::push(trace, || {
            json!({"rule":"trim_near_list", "site":"cut", "status":"skipped",
            "reason":"cut_still_has_leading_number", "literal":raw2})
        });
    }
    if !leading && near(raw2, "cut", trace) {
        DecisionTrace::push(trace, || {
            json!({"rule":"trim_literal", "status":"evaluated",
            "reason":"cut_is_near_word_without_leading_number", "narrowed":true,"stray":false,
            "whole_near_list_check":{"status":"skipped","reason":"cut_accepted"}})
        });
        return Trim {
            narrowed: true,
            raw: raw2.to_owned(),
            stray: false,
        };
    }
    let stray = !near(raw, "whole", trace);
    DecisionTrace::push(trace, || {
        json!({"rule":"trim_literal", "status":"evaluated",
        "reason":"cut_rejected_keep_depends_on_whole", "narrowed":false, "stray":stray})
    });
    whole(stray)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_field_after_the_numeral_must_continue_past_the_word() {
        let frame = crate::split::Frame {
            cx: 66.,
            cy: 24.,
            w: 100.,
            h: 40.,
            angle: 0.,
        };
        for (extends, joined, expected) in [
            (true, false, Some(35)),
            (false, false, None),
            (true, true, None),
        ] {
            let photo = RgbImage::from_fn(150, 50, |x, y| {
                let rule = y == 34 && x >= 32 && (extends || x < 116);
                let word = (52..60).contains(&x) && (14..if joined { 35 } else { 25 }).contains(&y);
                image::Rgb([if rule || word { 50 } else { 220 }; 3])
            });
            let ink = (4..44)
                .map(|y| (16..116).map(|x| photo.get_pixel(x, y)[0] == 50).collect())
                .collect::<Vec<_>>();
            assert_eq!(skip_exposed_rule(&photo, frame, &ink, 16), expected);
        }
    }

    #[test]
    fn gap_proposal_stops_on_a_real_stroke_and_rejects_only_marks_or_wide_prefixes() {
        let content = crate::split::Frame {
            cx: 0.,
            cy: 0.,
            w: 200.,
            h: 40.,
            angle: 0.,
        };
        let crop = |word_x: u32, word_h: u32| {
            GrayImage::from_fn(212, 52, |x, y| {
                let label = (12..22).contains(&x) && (10..42).contains(&y);
                let dot = (30..33).contains(&x) && (37..40).contains(&y);
                let stroke = (word_x..word_x + 5).contains(&x) && (10..10 + word_h).contains(&y);
                image::Luma([if label || dot || stroke { 20 } else { 235 }])
            })
        };
        // A thin, full-height first letter is not punctuation.
        assert_eq!(
            dotted_offset(&crop(60, 32), content, "1.word", &mut None),
            Some(60)
        );
        // A label and detached marks alone supply no word-body candidate.
        assert_eq!(
            dotted_offset(&crop(60, 5), content, "1.word", &mut None),
            None
        );
        // A candidate farther than the existing label aspect bound is refused,
        // not tried and followed by more OCR until a word appears.
        assert_eq!(
            dotted_offset(&crop(160, 32), content, "1.word", &mut None),
            None
        );
        assert_eq!(
            dotted_offset(&GrayImage::new(212, 52), content, "1.word", &mut None),
            None
        );
    }

    #[test]
    fn one_measured_gap_can_separate_a_numeral_from_a_connected_word() {
        let frame = crate::split::Frame { cx: 90., cy: 24., w: 180., h: 48., angle: 0. };
        let crop = GrayImage::from_fn(180, 48, |x, y| {
            let stem = (8..12).contains(&x) && (8..40).contains(&y);
            let serif = (8..22).contains(&x) && (8..11).contains(&y);
            let period = (18..21).contains(&x) && (36..40).contains(&y);
            // A pen stroke with joined rises and falls. A solid bar spanning
            // half the crop width is correctly suppressed as page ruling.
            let phase = x % 40;
            let baseline = 12 + phase.min(40 - phase);
            let word = (54..174).contains(&x) && (baseline..baseline + 3).contains(&y);
            image::Luma([if stem || serif || period || word { 20 } else { 235 }])
        });
        assert_eq!(dotted_offset(&crop, frame, "1.abstract", &mut None), Some(53));
        assert_eq!(dotted_offset(&crop, frame, "13.abstract", &mut None), None);
    }

    #[test]
    fn two_glyph_label_needs_a_low_separated_delimiter_before_the_word() {
        let content = crate::split::Frame {
            cx: 0.,
            cy: 0.,
            w: 280.,
            h: 50.,
            angle: 0.,
        };
        let crop = |dot_y: Option<u32>, word_x: Option<u32>, merged: bool| {
            GrayImage::from_fn(295, 65, |x, y| {
                let first =
                    (10..if merged { 60 } else { 20 }).contains(&x) && (10..55).contains(&y);
                let second = (35..60).contains(&x) && (10..55).contains(&y);
                let dot =
                    dot_y.is_some_and(|dy| (75..80).contains(&x) && (dy..dy + 5).contains(&y));
                let word =
                    word_x.is_some_and(|wx| (wx..wx + 40).contains(&x) && (10..55).contains(&y));
                image::Luma([if first || second || dot || word {
                    20
                } else {
                    235
                }])
            })
        };
        for head in ["12.word", "Hl.word"] {
            assert_eq!(
                dotted_offset(&crop(Some(47), Some(100), false), content, head, &mut None),
                Some(100)
            );
            assert_eq!(
                dotted_offset(&crop(Some(47), Some(100), true), content, head, &mut None),
                Some(100)
            );
            // A high dot, an absent delimiter, a label alone or a word beyond
            // the existing label extent cannot license an internal digit cut.
            for c in [
                crop(Some(12), Some(100), false),
                crop(None, Some(100), false),
                crop(Some(47), None, false),
                crop(Some(47), Some(230), false),
            ] {
                assert_eq!(dotted_offset(&c, content, head, &mut None), None);
            }
        }
    }

    #[test]
    fn close_set_period_after_two_digit_strokes_can_end_a_measured_label() {
        let frame = crate::split::Frame {
            cx: 0.,
            cy: 0.,
            w: 160.,
            h: 48.,
            angle: 0.,
        };
        let crop = |dy, word_start| {
            GrayImage::from_fn(160, 48, |x, y| {
                let digits =
                    ((2..12).contains(&x) || (16..30).contains(&x)) && (8..40).contains(&y);
                let dot = (32..36).contains(&x) && (dy..dy + 4).contains(&y);
                let word = (word_start..word_start + 32).contains(&x) && (9..42).contains(&y);
                image::Luma([if digits || dot || word { 20 } else { 240 }])
            })
        };
        assert_eq!(
            dotted_offset(&crop(36, 49), frame, "10.word", &mut None),
            Some(49)
        );
        assert_eq!(
            dotted_offset(&crop(7, 49), frame, "10.word", &mut None),
            None
        );
        assert_eq!(
            dotted_offset(&crop(36, 37), frame, "10.word", &mut None),
            None
        );
    }

    #[test]
    fn printed_period_is_relative_to_the_digit_baseline() {
        let frame = crate::split::Frame {
            cx: 80.,
            cy: 40.,
            w: 160.,
            h: 80.,
            angle: 0.,
        };
        let proposal = |dot_top, word_start| {
            let crop = GrayImage::from_fn(160, 80, |x, y| {
                let digit = ((2..12).contains(&x) || (17..32).contains(&x)) && (8..32).contains(&y);
                let dot = (37..42).contains(&x) && (dot_top..dot_top + 4).contains(&y);
                let word = (word_start..word_start + 64).contains(&x) && (4..75).contains(&y);
                image::Luma([if digit || dot || word { 20 } else { 240 }])
            });
            let photo =
                RgbImage::from_fn(160, 80, |x, y| image::Rgb([crop.get_pixel(x, y).0[0]; 3]));
            printed_prefix_offset(&photo, &crop, frame, "12.spy")
        };
        assert_eq!(proposal(28, 72), Some(72));
        assert_eq!(proposal(28, 51), Some(51));
        assert_eq!(proposal(8, 72), None);
        assert_eq!(proposal(28, 48), None);
    }

    fn prepared(whole: &str, token: Option<&str>) -> Prepared {
        let quad = Quad([(0., 0.), (160., 0.), (160., 40.), (0., 40.)]);
        Prepared {
            cell: None,
            writing: WritingFrame::Page(
                PageAxis::from_detections(&[quad.clone()]).direction(false),
            ),
            quad,
            crop: GrayImage::new(172, 52),
            ranked: vec![(Word::from_bip39("history").unwrap().index() as usize, 0.99)],
            turned: false,
            read: Some(LineRead {
                text: whole.into(),
                confidence: 0.9,
            }),
            cut: Some(40),
            token: token.map(|t| LineRead {
                text: t.into(),
                confidence: 0.9,
            }),
            decisions: Some(DecisionTrace::default()),
        }
    }

    #[test]
    fn a_misread_numeral_can_release_only_the_independently_repeated_word() {
        for (whole, token, suffix, held, expected) in [
            ("g brich", "9)", "brich", false, true),
            ("g brich", "9)", "brich", true, true),
            ("g brich", "9)", "brick", true, false),
            ("g brich", "g)", "brich", true, false),
            ("5 brich", "9)", "brich", true, false),
            ("green brick", "9)", "brick", false, false),
        ] {
            let mut p = prepared(whole, Some(token));
            let mut owned = WordEvidence::default();
            let (adopted, stray) = apply(
                &mut p,
                &mut owned,
                None,
                held,
                false,
                None,
                true,
                0.,
                |_| unreachable!(),
                |p, cut| {
                    let crop = image::imageops::crop_imm(
                        &p.crop, cut, 0, p.crop.width() - cut, p.crop.height(),
                    );
                    Ok(Past {
                        crop: crop.to_image(),
                        ranked: p.ranked.clone(),
                        read: LineRead { text: suffix.into(), confidence: 0.9 },
                    })
                },
            )
            .unwrap();
            assert_eq!(adopted, expected, "{whole}/{token}/{suffix}");
            assert_eq!(p.read.unwrap().text, if expected { suffix } else { whole });
            assert!(!stray);
        }
    }

    #[test]
    fn a_shorter_reread_must_have_lost_the_same_letters_seen_in_both_crops() {
        let read = |s: &str| LineRead { text: s.into(), confidence: 0.9 };
        let mut word = WordBox::read_at(Quad([(0., 0.); 4]));
        word.label = Some("6)".into());
        word.raw = Some(read("brrick"));
        word.evidence.original = Some(OriginalRead {
            quad: word.quad,
            crop: word.crop.clone(),
            raw: read("g brrick"),
        });
        assert!(loses_repeated_start(&word, Some(&read("rrick"))));
        for literal in ["brrick", "brick", "brric", ""] {
            assert!(!loses_repeated_start(&word, Some(&read(literal))));
        }
        word.evidence.original.as_mut().unwrap().raw = read("g brick");
        assert!(!loses_repeated_start(&word, Some(&read("rrick"))));
    }

    #[test]
    fn held_number_requires_isolated_label_ink_before_cutting_the_gap() {
        for (whole, isolated, suffix, ordinal, held, expected) in [
            ("11. birth", "11.", "birch", Some(11), true, true),
            ("11. birth", "11.b", "birth", Some(11), true, false),
            ("11. birth", "11.", "birth", Some(11), false, false),
            ("s.lice", "s.", "lice", Some(11), true, false),
            ("11. birth", "", "birth", Some(11), true, true),
            ("11. birth", "", "birch", Some(11), true, false),
            ("q.magic", "9.", "magic", None, true, true),
            ("q.magic", "9.", "tragic", None, true, false),
            ("q.magic", "q.", "magic", None, true, false),
            ("q.magic", "r.", "magic", None, true, false),
            ("s.lice", "5.", "lice", None, true, false),
        ] {
            let mut p = prepared(whole, None);
            p.cut = None;
            p.crop = GrayImage::from_fn(160, 40, |x, y| {
                let ink = (5..34).contains(&y)
                    && ((3..22).contains(&x) || (65..95).contains(&x) || (98..145).contains(&x));
                image::Luma([if ink { 10 } else { 250 }])
            });
            let mut evidence = label_evidence(&[Candidate {
                quad: &p.quad,
                read: Some(whole),
                token: None,
                word_like: true,
            }])
            .observations
            .remove(0);
            let (cut, _) = apply(
                &mut p,
                &mut evidence,
                ordinal,
                held,
                false,
                None,
                true,
                0.,
                |_| {
                    Ok(LineRead {
                        text: isolated.into(),
                        confidence: 0.95,
                    })
                },
                |p, x| {
                    Ok(Past {
                        crop: image::imageops::crop_imm(
                            &p.crop,
                            x,
                            0,
                            p.crop.width() - x,
                            p.crop.height(),
                        )
                        .to_image(),
                        ranked: p.ranked.clone(),
                        read: LineRead {
                            text: suffix.into(),
                            confidence: 0.8,
                        },
                    })
                },
            )
            .unwrap();
            assert_eq!(cut, expected, "{whole} / {isolated} / held={held}");
        }
    }

    #[test]
    fn cell_ordinal_does_not_authorise_cutting_a_word_internal_gap() {
        for (whole, token) in [("Spoon", "sp"), ("churn", "Ch"), ("artwork", "art")] {
            let mut p = prepared(whole, Some(token));
            let before = p.quad.clone();
            let mut owned = WordEvidence::default();
            let result = apply(
                &mut p,
                &mut owned,
                Some(8),
                true,
                false,
                Some(Evidence::Cell(Label::Exact(8))),
                true,
                0.15,
                |_| panic!("cell numbering alone cannot trigger prefix OCR"),
                |_, _| panic!("cell numbering is not prefix ink evidence"),
            )
            .unwrap();
            assert_eq!(result, (false, false));
            assert_eq!(p.quad, before);
            assert_eq!(p.read.as_ref().unwrap().text, whole);
            assert!(owned.matching.is_none());
        }
    }

    #[test]
    fn corroborated_literal_cuts_preserve_exact_words_and_read_at_most_once() {
        for (whole, token, suffix, confidence, accepted, calls) in [
            ("12.5Tory", Some("12"), "STORy", 0.918, true, 1),
            ("B.BANANA", Some("8"), "BANANA", 0.9, true, 1),
            ("B.BANANA", Some("8"), "band", 0.9, false, 1),
            ("9.Hobby", Some("9."), ".Hobby", 0.9, true, 1),
            ("9.Hobby", Some("9."), "hobby", f32::NAN, false, 1),
            ("12.5Tory", Some("12"), "", 0.9, false, 1),
            ("co.rn", Some("c"), "corn", 0.9, false, 0),
            ("co.rn", Some("co"), "run", 0.9, false, 1),
            ("ab.use", Some("ab"), "use", 0.9, false, 1),
            ("a.gain", Some("a"), "gain", 0.9, false, 1),
            ("B.BANANA", Some(""), "banana", 0.9, false, 0),
            ("4.word", None, "word", 0.9, false, 0),
        ] {
            let mut p = prepared(whole, token);
            let initial = p.crop.clone();
            let mut labelled = label_evidence(&[Candidate {
                quad: &p.quad,
                read: Some(whole),
                token,
                word_like: true,
            }]);
            let mut owned = labelled.observations.remove(0);
            let labels = owned.to_json()["labels"].clone();
            let mut reads = 0;
            let (narrowed, stray) = apply(
                &mut p,
                &mut owned,
                None,
                false,
                labelled.label_box[0],
                labelled.evidence[0],
                true,
                CROP_MARGIN,
                |_| panic!("this example has no held sequence"),
                |p, cut| {
                    reads += 1;
                    Ok(Past {
                        crop: image::imageops::crop_imm(
                            &p.crop,
                            cut,
                            0,
                            p.crop.width() - cut,
                            p.crop.height(),
                        )
                        .to_image(),
                        ranked: vec![(Word::from_bip39("story").unwrap().index() as usize, 0.01)],
                        read: LineRead {
                            text: suffix.into(),
                            confidence,
                        },
                    })
                },
            )
            .unwrap();
            assert_eq!(
                (narrowed, stray, reads),
                (accepted, false, calls),
                "{whole} / {token:?} / {suffix}"
            );
            assert_eq!(
                owned.to_json()["labels"],
                labels,
                "cut role must not rewrite ordinal observations"
            );
            if accepted {
                assert_eq!(owned.original.as_ref().unwrap().raw.text, whole);
                assert_eq!(owned.original.as_ref().unwrap().crop, initial);
                assert_eq!(p.read.as_ref().unwrap().text, suffix);
                let word = finish_evidenced(
                    p,
                    &Calibration {
                        min_prob: 0.85,
                        min_margin: 0.75,
                        decision_temperature: 1.25,
                        check_below: 0.98,
                        digest: String::new(),
                        rule: CANON_RULE.into(),
                    },
                    narrowed,
                    false,
                    None,
                    owned,
                )
                .unwrap();
                assert_eq!(
                    Word::from_index(word.pick().unwrap() as u16)
                        .unwrap()
                        .as_str(),
                    normalise(suffix)
                );
            } else {
                assert!(owned.original.is_none());
                assert_eq!(p.crop, initial);
                assert_eq!(p.read.as_ref().unwrap().text, whole);
            }
        }
    }
}
