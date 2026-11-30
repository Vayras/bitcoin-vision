//! A detector can miss complete letters at either end of widely spaced print.
//! Measure their spacing inside the returned box, then look for its continuation
//! in the photographed cell. The recognition box grows only to observed pen.
use super::{Bounds, Quad, WritingFrame, colour_edge, ink_width, median};
use image::{GrayImage, RgbImage};

#[derive(Clone, Copy)]
pub(in crate::phrase) enum Field {
    Numbered(Quad),
    SharedStart(Quad, f32),
    WordColumn(Quad),
}

pub(in crate::phrase) fn fields(
    writing: WritingFrame,
    words: &[Quad],
    unnumbered: bool,
) -> Vec<Option<Field>> {
    let mut fields = shared_margin(writing, words);
    if unnumbered && writing.shared() {
        for (field, column) in fields
            .iter_mut()
            .zip(super::numbered_strokes::letter_fields(writing, words))
        {
            if field.is_none() {
                *field = column.map(Field::WordColumn);
            }
        }
    }
    fields
}

/// A missing prefix leaves a row starting well inside an otherwise aligned
/// list. Require a majority of independently detected starts on one margin.
fn shared_margin(writing: WritingFrame, words: &[Quad]) -> Vec<Option<Field>> {
    let mut fields = vec![None; words.len()];
    if !writing.shared() || !matches!(words.len(), 12 | 24) {
        return fields;
    }
    let boxes: Vec<_> = words
        .iter()
        .map(|q| Bounds::of(&writing.project(q)))
        .collect();
    let mut rows: Vec<_> = boxes.iter().enumerate().collect();
    rows.sort_by(|(_, a), (_, b)| a.y().total_cmp(&b.y()));
    let steps: Vec<_> = rows.windows(2).map(|p| p[1].1.y() - p[0].1.y()).collect();
    let pitch = median(steps.clone());
    if pitch < 10.
        || !steps
            .iter()
            .all(|dy| (0.55 * pitch..1.45 * pitch).contains(dy))
    {
        return fields;
    }
    let margin = median(boxes.iter().map(|b| b.l).collect());
    if boxes
        .iter()
        .filter(|b| (b.l - margin).abs() <= 0.22 * pitch)
        .count()
        * 3
        < 2 * boxes.len()
    {
        return fields;
    }
    for (i, b) in rows {
        if b.l - margin <= 0.45 * pitch {
            continue;
        }
        let field = Bounds {
            l: margin - 0.32 * pitch,
            r: b.r + 0.75 * pitch,
            t: b.y() - 0.5 * pitch,
            b: b.y() + 0.5 * pitch,
        };
        fields[i] = Some(Field::SharedStart(writing.unproject(&field.quad()), margin));
    }
    fields
}

pub(in crate::phrase) fn recover(
    photo: &RgbImage,
    evidence: Field,
    body: Quad,
    writing: WritingFrame,
) -> Option<Quad> {
    let WritingFrame::Page(dir) = writing else {
        return None;
    };
    let local = writing.project(&body);
    let old = Bounds::of(&local);
    let rectangular = local.0.iter().all(|&(x, y)| {
        (x - old.l).abs().min((x - old.r).abs()) < 0.05
            && (y - old.t).abs().min((y - old.b).abs()) < 0.05
    });
    let area = match evidence {
        Field::Numbered(q) | Field::WordColumn(q) | Field::SharedStart(q, _) => q,
    };
    let cell = writing.project(&area);
    let field = Bounds::of(&cell);
    let pitch = field.h();
    if pitch < 10. || field.w() < old.w() || old.w() < old.h() {
        return None;
    }
    // Handwriting can descend beyond the midpoint between rows.
    // Keep that context for contours, while requiring each letter body to
    // intersect this row. A component cut by the window is never adopted.
    let x0 = field.l.floor();
    let y0 = (field.t - pitch * 0.45).floor();
    let w = (field.r.ceil() - x0) as usize;
    let h = ((field.b + pitch * 0.45).ceil() - y0) as usize;
    if w == 0 || h == 0 || w.checked_mul(h)? > crate::read_budget::MAX_READ_PIXELS as usize {
        return None;
    }
    let mut signal = vec![0u8; w * h];
    let mut samples = Vec::new();
    let radius = (0.12 * pitch).round() as u32;
    for y in 0..h {
        for x in 0..w {
            let p = (x0 + x as f32 + 0.5, y0 + y as f32 + 0.5);
            let (u, v) = dir.to_photo(p);
            if u < 0. || v < 0. || u >= photo.width() as f32 || v >= photo.height() as f32 {
                continue;
            }
            let (chroma, dark) = colour_edge::contrast(photo, u as u32, v as u32, radius);
            let score = (dark + chroma.into_iter().fold(f32::INFINITY, f32::min)).max(0.) as u8;
            signal[y * w + x] = score;
            if p.0 >= old.l && p.0 <= old.r && p.1 >= old.t && p.1 <= old.b {
                samples.push(score);
            }
        }
    }
    if samples.is_empty() {
        return None;
    }
    let sample = GrayImage::from_raw(samples.len() as u32, 1, samples)?;
    let level = imageproc::contrast::otsu_level(&sample).max(10);
    let ink: Vec<Vec<bool>> = signal
        .chunks_exact(w)
        .map(|line| line.iter().map(|v| *v > level).collect())
        .collect();
    let c = ink_width::label_components(&ink);
    let mut letters = Vec::new();
    struct Letter {
        x: f32,
        bounds: Bounds,
        id: usize,
    }
    for id in 1..c.sizes.len() {
        let [l, t, r, b] = c.bounds[id];
        let part = Bounds {
            l: x0 + l as f32,
            t: y0 + t as f32,
            r: x0 + r as f32,
            b: y0 + b as f32,
        };
        if l == 0
            || t == 0
            || r == w
            || b == h
            || c.sizes[id] < 6
            || part.h() < 0.19 * pitch
            || part.h() > pitch
            || part.w() > 1.35 * part.h()
            || part.b < old.t + 0.2 * old.h()
            || part.t > old.b - 0.2 * old.h()
        {
            continue;
        }
        let x = (part.l + part.r) * 0.5;
        if crate::split::inside(&cell.0, x, part.y()) {
            letters.push(Letter {
                x,
                bounds: part,
                id,
            });
        }
    }
    letters.sort_by(|a, b| a.x.total_cmp(&b.x));
    if matches!(evidence, Field::Numbered(_)) {
        // The old side may cut through a letter whose descender also crosses
        // the cell boundary. Recover it only if its body belongs to this row
        // and its spacing continues a run of separate letters within the word.
        let occupied: Vec<_> = letters
            .iter()
            .filter(|letter| letter.bounds.l < old.r && letter.bounds.r > old.l)
            .collect();
        if occupied.len() >= 4 {
            let gaps: Vec<_> = occupied.windows(2).map(|p| p[1].x - p[0].x).collect();
            let advance = median(gaps.clone());
            let first = occupied.first()?.bounds;
            let last = occupied.last()?.bounds;
            let crossing = |letter: &Letter| {
                let b = letter.bounds;
                if b.t >= field.t && b.b <= field.b {
                    return false;
                }
                // Recover a substantially missing letter. Refitting a letter
                // already inside the old quad can turn its blank corners
                // into wedges reaching the neighboring row.
                let [l, t, r, bottom] = c.bounds[letter.id];
                let inside = (t..bottom)
                    .flat_map(|y| (l..r).map(move |x| (x, y)))
                    .filter(|&(x, y)| {
                        c.ids[y * w + x] == letter.id
                            && crate::split::inside(
                                &local.0,
                                x0 + x as f32 + 0.5,
                                y0 + y as f32 + 0.5,
                            )
                    })
                    .count();
                inside * 2 < c.sizes[letter.id]
            };
            if ((first.l < old.l - 0.15 * advance && crossing(occupied[0]))
                || (last.r > old.r + 0.15 * advance && crossing(occupied[occupied.len() - 1])))
                && gaps.iter().all(|g| (*g - advance).abs() < 0.35 * advance)
                && occupied.windows(2).all(|p| p[0].bounds.r < p[1].bounds.l)
            {
                let mut accepted = vec![false; c.sizes.len()];
                for letter in occupied {
                    accepted[letter.id] = true;
                }
                let mut own = Vec::new();
                let mut other = Vec::new();
                for (i, &id) in c.ids.iter().enumerate().filter(|(_, id)| **id != 0) {
                    let x = x0 + (i % w) as f32 + 0.5;
                    let y = y0 + (i / w) as f32 + 0.5;
                    let p = imageproc::point::Point::new(x, y);
                    if accepted[id] || crate::split::inside(&local.0, x, y) {
                        own.push(p);
                    } else {
                        other.push(p);
                    }
                }
                let context = Bounds {
                    l: x0,
                    t: y0,
                    r: x0 + w as f32,
                    b: y0 + h as f32,
                };
                if let Some(fit) =
                    super::stroke_box::enclosing_fit(&own, &other, context, Some(&[]))
                {
                    return Some(writing.unproject(&fit));
                }
            }
        }
        if !rectangular {
            return None;
        }
    }

    let mut out = old;
    let mut additions = Vec::new();
    let mut recovered_run = Vec::new();
    let mut min_growth = 0.;
    if let Field::SharedStart(_, margin) = evidence {
        // With the left margin independently observed, test the entire run of
        // distinct letters between it and the already occupied end of the word.
        let first = letters
            .iter()
            .position(|letter| (letter.bounds.l - margin).abs() <= 0.25 * pitch)?;
        let last = letters
            .iter()
            .rposition(|letter| letter.bounds.l < old.r && letter.bounds.r > old.l)?;
        if last < first + 3 {
            return None;
        }
        let run = &letters[first..=last];
        let advance = median(run.windows(2).map(|p| p[1].x - p[0].x).collect());
        if run[0].bounds.r >= old.l
            || run.last()?.bounds.r < old.r - 0.5 * advance
            || run
                .iter()
                .filter(|letter| letter.bounds.r > old.l && letter.bounds.l < old.r)
                .count()
                < 2
            || !run.windows(2).all(|p| {
                p[0].bounds.r < p[1].bounds.l && (p[1].x - p[0].x - advance).abs() < 0.35 * advance
            })
        {
            return None;
        }
        additions.extend(run.iter().map(|letter| letter.bounds));
    } else {
        let start = letters.iter().position(|letter| letter.x >= old.l)?;
        let end = letters.iter().rposition(|letter| letter.x <= old.r)?;
        if end < start + 2 || (start == 0 && end + 1 == letters.len()) {
            return None;
        }
        let inner = &letters[start..=end];
        let intervals: Vec<_> = inner.windows(2).map(|p| p[1].x - p[0].x).collect();
        let advance = median(intervals.clone());
        min_growth = 0.15 * advance;
        let matches = |gap: f32| (gap - advance).abs() <= 0.24 * advance;
        if !intervals.into_iter().all(matches)
            || !inner.windows(2).all(|p| p[0].bounds.r < p[1].bounds.l)
            || inner[0].bounds.l > old.l + advance
            || inner.last()?.bounds.r < old.r - advance
        {
            return None;
        }
        if matches!(evidence, Field::WordColumn(_)) {
            // An unnumbered row has no label establishing a word field. Follow
            // the measured advance only when there are at least two more whole,
            // independently separated letters on the same writing line.
            let separated = |a: &Letter, b: &Letter| {
                matches(b.x - a.x) && b.bounds.l - a.bounds.r >= 0.15 * advance
            };
            if !inner.windows(2).all(|p| separated(&p[0], &p[1])) {
                return None;
            }
            for pair in letters[end..]
                .windows(2)
                .take_while(|p| separated(&p[0], &p[1]))
            {
                additions.push(pair[1].bounds);
            }
            if additions.len() < 2 {
                return None;
            }
            recovered_run.extend(inner.iter().map(|letter| letter.bounds));
            recovered_run.extend(additions.iter().copied());
        } else {
            for (edge, neighbour) in [(start, start.checked_sub(1)), (end, Some(end + 1))] {
                let Some(letter) = neighbour.and_then(|i| letters.get(i)) else {
                    continue;
                };
                if matches((letter.x - letters[edge].x).abs()) {
                    additions.push(letter.bounds);
                }
            }
        }
    }
    for part in additions {
        out.l = out.l.min(part.l - 1.);
        out.r = out.r.max(part.r + 1.);
        out.t = out.t.min(part.t - 1.);
        out.b = out.b.max(part.b + 1.);
        // An i or j dot is part of the same letter when it lies directly over
        // the new stem and is separated from it by less than a letter height.
        for (id, &[l, t, r, b]) in c.bounds.iter().enumerate().skip(1) {
            let cx = x0 + (l + r) as f32 * 0.5;
            let gap = part.t - (y0 + b as f32);
            if c.sizes[id] >= 3
                && (part.l..=part.r).contains(&cx)
                && gap >= 0.
                && gap < 0.5 * part.h()
                && (r - l).max(b - t) as f32 <= 0.18 * pitch
            {
                out.t = out.t.min(y0 + t as f32 - 1.);
                if !recovered_run.is_empty() {
                    recovered_run.push(Bounds {
                        l: x0 + l as f32,
                        t: y0 + t as f32,
                        r: x0 + r as f32,
                        b: y0 + b as f32,
                    });
                }
            }
        }
    }
    if old.l - out.l <= min_growth && out.r - old.r <= min_growth {
        return None;
    }
    let mut fit = out.quad();
    if !recovered_run.is_empty() {
        // A tall letter near one end can put the opposite corner of the
        // enlarged rectangle far above the first letter. Bound both edges
        // by the observed run, retaining the faint ink in the original crop.
        let mut pen = Vec::new();
        let mut other = Vec::new();
        for (i, &v) in signal.iter().enumerate() {
            if v <= level / 2 {
                continue;
            }
            let x = x0 + (i % w) as f32 + 0.5;
            let y = y0 + (i / w) as f32 + 0.5;
            if crate::split::inside(&local.0, x, y)
                || recovered_run
                    .iter()
                    .any(|b| x >= b.l - 1. && x <= b.r + 1. && y >= b.t - 1. && y <= b.b + 1.)
            {
                pen.push(imageproc::point::Point::new(x, y));
            } else if v > level && !crate::split::inside(&fit.0, x, y) {
                other.push((x, y));
            }
        }
        let hull = crate::detect::convex_hull(&pen);
        if hull.len() >= 3 {
            let within = |q: &Quad| {
                q.0.iter()
                    .all(|&(_, y)| y >= field.t.min(out.t) && y <= field.b.max(out.b))
                    && !other.iter().any(|&(x, y)| crate::split::inside(&q.0, x, y))
            };
            for side in [0, 2] {
                if let Some(tight) =
                    super::stroke_box::fit_word_edge(fit, side, &hull, &hull, pitch, None, within)
                    && super::paper_margin::twice_area(tight) < super::paper_margin::twice_area(fit)
                {
                    fit = tight;
                }
            }
        }
    }
    Some(writing.unproject(&fit))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page_frame::test_direction;
    use image::Rgb;

    #[test]
    fn three_measured_letters_can_recover_the_rest_of_an_unnumbered_row() {
        let writing = WritingFrame::Page(test_direction(0.));
        let mut words = Vec::new();
        for left in [32., 142.] {
            for row in 0..6 {
                let y = 35. + 40. * row as f32;
                let width = if words.is_empty() { 47. } else { 100. };
                words.push(
                    Bounds {
                        l: left,
                        r: left + width,
                        t: y - 12.,
                        b: y + 12.,
                    }
                    .quad(),
                );
            }
        }
        let field = fields(writing, &words, true)[0].unwrap();
        for count in [4, 6] {
            let mut photo = RgbImage::from_pixel(290, 270, Rgb([236, 232, 226]));
            for x in 10..280 {
                photo.put_pixel(x, 43, Rgb([196, 202, 207]));
            }
            // The next column happens to continue exactly the same advance.
            for x in (0..count).map(|i| 35 + i * 18).chain([143, 161]) {
                let top = if x == 107 { 18 } else { 24 };
                for y in top..47 {
                    for dx in 0..4 {
                        photo.put_pixel(x + dx, y, Rgb([47, 45, 43]));
                    }
                }
            }
            let fit = recover(&photo, field, words[0], writing);
            if count == 4 {
                assert!(
                    fit.is_none(),
                    "one isolated mark cannot establish a continuation"
                );
            } else {
                let q =
                    fit.expect("all three separately written letters continue the same advance");
                assert!(crate::split::inside(&q.0, 128.5, 46.5));
                assert!(crate::split::inside(&q.0, 108.5, 18.5));
                assert!(!crate::split::inside(&q.0, 35.5, 18.5));
                assert!(!crate::split::inside(&q.0, 143.5, 35.5));
            }
        }
    }
}
