//! Measure handwriting beside repeated numeral/period pairs when ordinary
//! detections resolve the lettering as many individual characters.
use super::Quad;
use super::writing_lines::{Rect, WritingField, center, empty, include, median, quad};
use crate::layout::bounds;

fn height(b: Rect) -> f32 {
    b[3] - b[1]
}
fn width(b: Rect) -> f32 {
    b[2] - b[0]
}

pub(super) fn fragmented(raw: &[Rect]) -> bool {
    let mut rows = Vec::new();
    for &r in raw {
        let h = height(r);
        if width(r) > 1.8 * h || h < 3. {
            continue;
        }
        let mid = center(r).1;
        let near = raw
            .iter()
            .filter(|&&b| {
                width(b) < 1.8 * h
                    && height(b) > 0.40 * h
                    && height(b) < 1.8 * h
                    && (center(b).1 - mid).abs() < 0.55 * h
                    && (center(b).0 - center(r).0).abs() < 8. * h
            })
            .take(3)
            .count();
        if near == 3 {
            if rows
                .iter()
                .any(|&(y, hh): &(f32, f32)| (y - mid).abs() > hh.max(h) * 1.6)
            {
                return true;
            }
            rows.push((mid, h));
        }
    }
    false
}

fn labels(rects: &[(Rect, u32)], unit: f32) -> Vec<Rect> {
    let mut bodies: Vec<_> = rects
        .iter()
        .filter_map(|&(b, n)| {
            let (h, w) = (height(b), width(b));
            (h >= 8. * unit
                && h < 100. * unit
                && w > 0.07 * h
                && w < 1.6 * h
                && n as f32 > 0.028 * w * h)
                .then_some(b)
        })
        .collect();
    bodies.sort_by(|a, b| a[2].total_cmp(&b[2]));
    let mut labels = Vec::new();
    for &(dot, area) in rects {
        let (w, h) = (width(dot), height(dot));
        let d = w.max(h);
        if w < 0.9 * unit
            || h < 1.1 * unit
            || d > 17. * unit
            || w < 0.45 * h
            || w > 2.2 * h
            || (area as f32) < 0.30 * w * h
        {
            continue;
        }
        let stop = bodies.partition_point(|b| b[2] <= dot[0]);
        let Some((i, &body)) = bodies[..stop]
            .iter()
            .enumerate()
            .rev()
            .take_while(|(_, b)| dot[0] - b[2] < 22. * d)
            .find(|(_, b)| {
                let ht = height(**b);
                ht > 2.6 * d
                    && ht < 20. * d
                    && dot[0] - b[2] < 1.1 * ht
                    && (b[3] - dot[3]).abs() < 0.38 * ht
            })
        else {
            continue;
        };
        let mut b = [body[0], body[1], dot[2], dot[3].max(body[3])];
        let h = height(body);
        for &lead in bodies[..i]
            .iter()
            .rev()
            .skip_while(|q| q[2] > body[0])
            .take_while(|q| body[0] - q[2] < 0.38 * h)
        {
            if (lead[3] - dot[3]).abs() < 0.35 * h
                && height(lead) > 0.62 * h
                && height(lead) < 1.4 * h
                && width(lead) < h
            {
                b[0] = b[0].min(lead[0]);
                b[1] = b[1].min(lead[1]);
                b[3] = b[3].max(lead[3]);
            }
        }
        labels.push(b);
    }
    labels
}

fn observed_track(marks: &[Rect], raw: &[Rect]) -> Vec<Rect> {
    let seeds: Vec<_> = marks
        .iter()
        .copied()
        .filter(|&m| {
            raw.iter().any(|&r| {
                let (x, y) = center(r);
                x >= m[0] && x <= m[2] && y >= m[1] && y <= m[3] && width(r) < 1.8 * height(m)
            })
        })
        .collect();
    let mut best = Vec::new();
    for (i, &a) in seeds.iter().enumerate() {
        for &b in &seeds[i + 1..] {
            let dy = center(b).1 - center(a).1;
            if dy.abs() < 3. * height(a) {
                continue;
            }
            let slope = (b[0] - a[0]) / dy;
            if slope.abs() > 0.25 {
                continue;
            }
            let mut tr: Vec<_> = marks
                .iter()
                .copied()
                .filter(|&m| {
                    (m[0] - a[0] - slope * (center(m).1 - center(a).1)).abs() < 0.70 * height(a)
                        && height(m) > 0.50 * height(a)
                        && height(m) < 2. * height(a)
                })
                .collect();
            if tr.len() <= best.len() {
                continue;
            }
            tr.sort_by(|a, b| center(*a).1.total_cmp(&center(*b).1));
            if tr.windows(2).all(|p| {
                let gap = center(p[1]).1 - center(p[0]).1;
                gap > 0.8 * height(a) && gap < 7. * height(a)
            }) {
                best = tr;
            }
        }
    }
    best
}

pub(super) fn fields(rects: &[(Rect, u32)], raw: &[Rect], unit: f32) -> Vec<WritingField> {
    let track = observed_track(&labels(rects, unit), raw);
    measure_fields(&track, rects, raw, unit, false)
}

// Cursive can form one contour per word or a single detector contour across
// several rows. Measure the printed/handwritten numbers in their own strip,
// where crossing ascenders cannot alter the observed distance between rows.
pub(super) fn connected(
    rects: &[(Rect, u32)],
    raw: &[Rect],
    unit: f32,
    darker_components: impl FnOnce() -> Vec<(Rect, u32)>,
) -> Vec<WritingField> {
    let marks = labels(rects, unit);
    if !(3..=160).contains(&marks.len()) {
        return Vec::new();
    }
    let mut rails = Vec::<(usize, f32, f32, f32)>::new();
    for (i, &a) in marks.iter().enumerate() {
        for &b in &marks[i + 1..] {
            let dy = center(b).1 - center(a).1;
            if dy.abs() < 3. * height(a) {
                continue;
            }
            let slope = (b[2] - a[2]) / dy;
            if slope.abs() > 0.3 {
                continue;
            }
            let origin = a[2] - slope * center(a).1;
            let support = marks
                .iter()
                .filter(|&&m| {
                    (m[2] - origin - slope * center(m).1).abs() < 0.4 * height(a)
                        && (0.57 * height(a)..1.75 * height(a)).contains(&height(m))
                })
                .count();
            if support >= 3 {
                rails.push((support, origin, slope, height(a)));
            }
        }
    }
    rails.sort_by_key(|r| std::cmp::Reverse(r.0));
    let mut tried = Vec::<(f32, f32)>::new();
    let mut best = Vec::new();
    let mut partial = None;
    let mut partial_rank = (0, 0);
    for (_, origin, slope, h) in rails {
        if tried
            .iter()
            .any(|&(x, s)| (origin - x).abs() < 0.16 * h && (slope - s).abs() < 0.012)
        {
            continue;
        }
        if tried.len() == 32 {
            break;
        }
        tried.push((origin, slope));
        let edge = |y| origin + slope * y;
        let mut digits: Vec<_> = rects
            .iter()
            .filter_map(|&(r, n)| {
                let dx = (r[2] - edge(center(r).1)) / h;
                ((-1.05..0.12).contains(&dx)
                    && (0.55 * h..1.65 * h).contains(&height(r))
                    && width(r) < 1.65 * height(r)
                    && n as f32 > 0.03 * width(r) * height(r))
                .then_some(r)
            })
            .collect();
        digits.sort_by(|a, b| center(*a).1.total_cmp(&center(*b).1));
        let mut rows = Vec::<Rect>::new();
        for digit in digits {
            if let Some(last) = rows
                .last_mut()
                .filter(|r| (center(**r).1 - center(digit).1).abs() < 0.58 * h)
            {
                for p in quad(digit).0 {
                    include(last, p);
                }
            } else {
                rows.push(digit);
            }
        }
        let label = |r: Rect| {
            marks
                .iter()
                .filter(|&&m| {
                    (center(m).1 - center(r).1).abs() < 0.45 * h
                        && (m[2] - edge(center(r).1)).abs() < 0.4 * h
                })
                .min_by(|a, b| {
                    (a[2] - edge(center(r).1))
                        .abs()
                        .total_cmp(&(b[2] - edge(center(r).1)).abs())
                })
        };
        for len in [24, 12] {
            for window in rows.windows(len) {
                let gaps: Vec<_> = window
                    .windows(2)
                    .map(|rs| center(rs[1]).1 - center(rs[0]).1)
                    .collect();
                let pitch = median(gaps.clone());
                if !(1.1 * h..6. * h).contains(&pitch)
                    || gaps
                        .iter()
                        .any(|&g| !(0.55 * pitch..1.65 * pitch).contains(&g))
                {
                    continue;
                }
                let supported = window.iter().filter(|&&r| label(r).is_some()).count();
                if supported < 3 || label(window[0]).is_none() && label(window[len - 1]).is_none() {
                    continue;
                }
                let track: Vec<_> = window
                    .iter()
                    .map(|&r| {
                        let mut m = r;
                        if let Some(&pair) = label(r) {
                            for p in quad(pair).0 {
                                include(&mut m, p);
                            }
                        }
                        m[2] = m[2].max(edge(center(r).1));
                        m
                    })
                    .collect();
                let mut fields = measure_fields(&track, rects, raw, unit, true);
                // A long ascender and descender can make a single cursive
                // word taller than the typical row. With other rows measured,
                // use their word bodies to check whether this is a merged line.
                if fields.len() < len && fields.len() * 4 >= len * 3 {
                    let measured: Vec<_> = fields.iter().map(|f| bounds(&f.word)).collect();
                    for (i, &label) in track.iter().enumerate() {
                        if fields.iter().any(|f| f.label == Some(label)) {
                            continue;
                        }
                        let mid = center(label).1;
                        let row_gap = track.get(i + 1).map_or(pitch, |r| center(*r).1 - mid);
                        let mut bodies = rects.iter().filter(|&&(b, _)| {
                            let (x, y) = center(b);
                            let offset = y - mid + slope * (x - label[2]);
                            b[0] > label[2]
                                && b[0] - label[2] < 3.5 * h
                                && offset.abs() < 0.5 * row_gap
                                && height(b) >= 1.4 * row_gap
                                && height(b) < 2. * row_gap
                                && width(b) > 1.5 * height(b)
                                && measured.iter().all(|&r| {
                                    let common = b[3].min(r[3]) - b[1].max(r[1]);
                                    b[0] >= r[2] || b[2] <= r[0] || common < 0.65 * height(r)
                                })
                        });
                        if let (Some(&(b, _)), None) = (bodies.next(), bodies.next()) {
                            fields.push(WritingField {
                                word: quad([b[0] - unit, b[1] - unit, b[2] + unit, b[3] + unit]),
                                label: Some(label),
                                start: label[2],
                                end: b[2] + unit,
                            });
                        }
                    }
                }
                if fields.len() == len && len > best.len() {
                    fields.sort_by(|a, b| {
                        center(a.label.unwrap())
                            .1
                            .total_cmp(&center(b.label.unwrap()).1)
                    });
                    best = fields;
                } else if fields.len() < len
                    && fields.len() * 2 >= len
                    && supported * 2 >= len
                    && (supported, fields.len()) > partial_rank
                {
                    partial_rank = (supported, fields.len());
                    partial = Some((track, fields));
                }
            }
        }
    }
    // Light bridges between two cursive rows can make both disappear
    // as one oversized component. Keep the measured numeral positions.
    // Independently require a body on every row at higher contrast.
    if best.is_empty()
        && let Some((track, measured)) = partial
    {
        let cores = darker_components();
        let mut separated = measure_fields(&track, &cores, raw, unit, true);
        if separated.len() == track.len() {
            for field in measured {
                let Some(core) = separated.iter_mut().find(|f| f.label == field.label) else {
                    continue;
                };
                let a = bounds(&field.word);
                let b = bounds(&core.word);
                if a[0] <= b[0] + unit && a[2] >= b[2] - unit {
                    *core = field;
                }
            }
            return separated;
        }
    }
    best
}

pub(super) fn measure_fields(
    track: &[Rect],
    rects: &[(Rect, u32)],
    raw: &[Rect],
    unit: f32,
    joined: bool,
) -> Vec<WritingField> {
    let (fields, missing, fragmented) = measure_track(track, rects, raw, unit, joined);
    if (joined && missing < 2)
        || (!joined && (fragmented < 2 || fields.len() * 4 < track.len() * 3))
    {
        return vec![];
    }
    fields
}

/// An initial word can lose its detector contour while the numeral and
/// the next three numbered words all survive. Only recover measured ink
/// beside the observed numeral, corroborated by independent word boxes.
pub(super) fn leading_word(
    label_ink: &[(Rect, u32)],
    word_ink: impl FnOnce() -> Vec<(Rect, u32)>,
    raw: &[Rect],
    unit: f32,
) -> Option<WritingField> {
    let marks = labels(label_ink, unit);
    let word_ink = std::cell::LazyCell::new(word_ink);
    if !(3..=160).contains(&marks.len()) {
        return None;
    }
    // Search a local sequence. A detector can fuse a whole column of
    // numerals, and several period-sized marks beside one numeral must
    // not invalidate the other rows of the rail.
    for &head in &marks {
        let h = height(head);
        for &next in &marks {
            let pitch = center(next).1 - center(head).1;
            if !(1.2 * h..5.0 * h).contains(&pitch)
                || (next[2] - head[2]).abs() > 0.55 * h
                || !(0.65 * h..1.5 * h).contains(&height(next))
            {
                continue;
            }
            let dx = next[2] - head[2];
            let at = |i: f32| {
                let y = center(head).1 + i * pitch;
                let x = head[2] + i * dx;
                marks
                    .iter()
                    .copied()
                    .filter(|&m| {
                        (center(m).1 - y).abs() < 0.28 * pitch
                            && (m[2] - x).abs() < 0.65 * h
                            && (0.65 * h..1.5 * h).contains(&height(m))
                    })
                    .min_by(|a, b| {
                        let error = |m: Rect| (center(m).1 - y).abs() + (m[2] - x).abs();
                        error(*a).total_cmp(&error(*b))
                    })
            };
            if at(-1.).is_some() {
                continue;
            }
            let Some(fourth) = at(3.) else {
                continue;
            };
            // The pen may join one period to its numeral. Between two
            // observed labels, use the actual numeral's height and centre
            // and interpolate only the right edge of its label space.
            let third = at(2.).or_else(|| {
                let expected: Rect = std::array::from_fn(|i| (next[i] + fourth[i]) / 2.);
                word_ink
                    .iter()
                    .filter_map(|&(r, mass)| {
                        (height(r) > 0.55 * h
                            && height(r) < 1.5 * h
                            && width(r) < 1.6 * height(r)
                            && width(r) > 0.08 * h
                            && (mass as f32) > 0.028 * width(r) * height(r)
                            && (center(r).1 - center(expected).1).abs() < 0.25 * pitch
                            && (r[0] - expected[0]).abs() < 0.45 * h
                            && r[2] <= expected[2] + 0.2 * h)
                            .then_some(r)
                    })
                    .min_by(|a, b| {
                        (a[0] - expected[0])
                            .abs()
                            .total_cmp(&(b[0] - expected[0]).abs())
                    })
                    .map(|r| [r[0], r[1], r[2].max(expected[2]), r[3]])
            });
            let Some(third) = third else {
                continue;
            };
            let start = [head, next, third, fourth];
            if !start[1..].iter().all(|&m| {
                raw.iter().any(|&r| {
                    (center(r).1 - center(m).1).abs() < 0.48 * pitch
                        && width(r) > h
                        && r[0] < m[2] + 3.5 * h
                        && r[2] > m[2] + h
                })
            }) {
                continue;
            }
            let (fields, _, _) = measure_track(&start, &word_ink, raw, unit, true);
            let [first, rest @ ..] = fields.as_slice() else {
                continue;
            };
            if rest.len() != 3 {
                continue;
            }
            let body = bounds(&first.word);
            // Detect any already-occupied word in the row, including a box
            // fused with its label. A vertical contour on the numeral rail
            // can span several rows without owning any of their handwriting.
            let overlaps_word = |r: Rect, b: Rect| {
                (center(r).1 - center(b).1).abs() < 0.45 * pitch
                    && r[2].min(b[2]) - r[0].max(b[0]) > 0.25 * width(b)
            };
            if raw.iter().any(|&r| overlaps_word(r, body)) {
                continue;
            }
            if rest.iter().all(|f| {
                let b = bounds(&f.word);
                raw.iter().any(|&r| {
                    overlaps_word(r, b)
                        && (r[2] - b[2]).abs() < pitch
                        && r[2].min(b[2]) - r[0].max(b[0]) > 0.6 * width(b)
                })
            }) {
                return fields.into_iter().next();
            }
        }
    }
    None
}

fn measure_track(
    track: &[Rect],
    rects: &[(Rect, u32)],
    raw: &[Rect],
    unit: f32,
    joined: bool,
) -> (Vec<WritingField>, usize, usize) {
    if track.len() < 4 {
        return (vec![], 0, 0);
    }
    let h = median(track.iter().map(|b| height(*b)).collect());
    let rail = |b: &Rect| if joined { b[2] } else { b[0] };
    let mx = track.iter().map(rail).sum::<f32>() / track.len() as f32;
    let my = track.iter().map(|b| center(*b).1).sum::<f32>() / track.len() as f32;
    let slope = -track
        .iter()
        .map(|b| (center(*b).1 - my) * (rail(b) - mx))
        .sum::<f32>()
        / track
            .iter()
            .map(|b| (center(*b).1 - my).powi(2))
            .sum::<f32>();
    let mut out = Vec::new();
    let mut fragmented_rows = 0;
    let mut missing = 0;
    for (k, &m) in track.iter().enumerate() {
        let mid = center(m).1;
        let upper = if k > 0 {
            mid - center(track[k - 1]).1
        } else {
            center(track[1]).1 - mid
        };
        let lower = track.get(k + 1).map_or(upper, |p| center(*p).1 - mid);
        let belongs = |b: Rect| {
            let (x, y) = center(b);
            let dy = y - mid - slope * (x - m[2]);
            b[0] > m[2] && dy > -0.5 * upper && dy < 0.5 * lower
        };
        let mut letters: Vec<_> = rects
            .iter()
            .filter_map(|&(b, n)| {
                (belongs(b)
                    && height(b) > 0.22 * h
                    && height(b) < 1.4 * upper.max(lower)
                    && width(b) < 40. * height(b)
                    && n as f32 > 0.006 * h * h)
                    .then_some(b)
            })
            .collect();
        letters.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let mut ink = empty();
        let mut end = m[2];
        let mut count = 0;
        let add = |ink: &mut Rect, b: Rect| {
            for (x, y) in quad(b).0 {
                include(ink, (x, y - slope * (x - m[2])))
            }
        };
        for b in letters {
            if b[0] - end > if count == 0 { 3.5 * h } else { 1.9 * h } {
                break;
            }
            count += 1;
            add(&mut ink, b);
            end = end.max(b[2]);
        }
        if count < if joined { 1 } else { 2 } || width(ink) < 1.1 * h {
            continue;
        }
        for &(b, n) in rects {
            let (x, y) = center(b);
            if belongs(b)
                && x >= ink[0]
                && x <= ink[2]
                && height(b) <= 0.22 * h
                && y < mid + slope * (x - m[2])
                && n as f32 > 0.003 * h * h
            {
                add(&mut ink, b);
            }
        }
        if raw
            .iter()
            .filter(|&&b| belongs(b) && center(b).0 <= end && width(b) < 2.2 * h)
            .take(2)
            .count()
            == 2
        {
            fragmented_rows += 1;
        }
        let world = Quad(
            quad([ink[0] - unit, ink[1] - unit, ink[2] + unit, ink[3] + unit])
                .0
                .map(|(x, y)| (x, y + slope * (x - m[2]))),
        );
        let b = bounds(&world);
        if !raw.iter().any(|&r| {
            let p = center(r);
            p.0 > b[0] && p.0 < b[2] && p.1 > b[1] && p.1 < b[3] && width(r) > 0.55 * width(b)
        }) {
            missing += 1;
        }
        out.push(WritingField {
            word: world,
            label: Some(m),
            start: m[2],
            end: b[2] + unit,
        });
    }
    (out, missing, fragmented_rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_field_needs_its_own_ink_and_three_occupied_successors() {
        let mut ink = Vec::new();
        let mut raw = Vec::new();
        for (i, y) in [40., 85., 130., 175.].into_iter().enumerate() {
            let digit = [10., y - 10., 18., y + 10.];
            ink.push((digit, 90));
            ink.push(([23., y + 6., 27., y + 10.], 14));
            for x in [50., 62., 74.] {
                ink.push(([x, y - 8., x + 8., y + 8.], 70));
            }
            if i > 0 {
                raw.push(digit);
                raw.push([49., y - 9., 83., y + 9.]);
            }
        }
        let word = leading_word(&ink, || ink.clone(), &raw, 1.).unwrap().word;
        assert_eq!(bounds(&word), [49., 31., 83., 49.]);
        let mut without_dot = ink.clone();
        without_dot.retain(|(r, _)| *r != [23., 136., 27., 140.]);
        assert_eq!(
            leading_word(&without_dot, || without_dot.clone(), &raw, 1.)
                .unwrap()
                .word,
            word
        );
        without_dot.retain(|(r, _)| *r != [10., 120., 18., 140.]);
        assert!(leading_word(&without_dot, || without_dot.clone(), &raw, 1.).is_none());
        assert!(leading_word(&ink, || ink.clone(), &raw[..raw.len() - 1], 1.).is_none());
        raw.push(bounds(&word));
        assert!(leading_word(&ink, || ink.clone(), &raw, 1.).is_none());
        raw.pop();
        ink.retain(|(b, _)| b[0] < 40. || center(*b).1 > 60.);
        assert!(leading_word(&ink, || ink.clone(), &raw, 1.).is_none());
    }

    #[test]
    fn visible_row_starts_recover_missing_contours_across_a_change_in_spacing() {
        let mut ink = Vec::new();
        let mut raw = Vec::new();
        for (i, y) in [40., 100., 160., 194., 228., 262.].into_iter().enumerate() {
            let digit = [10., y - 10., 18., y + 10.];
            ink.push((digit, 80));
            ink.push(([23., y + 6., 27., y + 10.], 14));
            if i >= 2 {
                raw.push(digit);
            }
            for x in [48., 64., 80.] {
                let letter = [x, y - 8., x + 7., y + 9.];
                ink.push((letter, 60));
                if i >= 2 {
                    raw.push(letter);
                }
            }
        }
        let rows = fields(&ink, &raw, 1.);
        assert_eq!(rows.len(), 6);
        for row in rows {
            let b = bounds(&row.word);
            assert!(b[0] < 48. && b[0] > 27. && b[2] > 87.);
        }
        let blank: Vec<_> = ink.into_iter().filter(|(b, _)| b[2] <= 27.).collect();
        assert!(fields(&blank, &raw, 1.).is_empty());
    }
}
