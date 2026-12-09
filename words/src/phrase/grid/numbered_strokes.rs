//! Measure complete pen strokes after the numbered cells have acquired their words.
use super::*;
use image::Luma;
use imageproc::contrast::adaptive_threshold;
use imageproc::point::Point;

fn include(b: &mut [f32; 4], p: (f32, f32)) {
    b[0] = b[0].min(p.0);
    b[1] = b[1].min(p.1);
    b[2] = b[2].max(p.0);
    b[3] = b[3].max(p.1);
}

struct StrokeRows {
    column: ColumnBounds,
    indices: Vec<usize>,
    centres: Vec<f32>,
    pitch: f32,
}

/// Identify one occupied column even when too few individual numerals
/// survived detection to build the full grid. The two outer label reads
/// must agree with the observed row order and bracket at least half of it.
fn bracketed_rows(
    writing: WritingFrame,
    words: &[Quad],
    evidence: &[&crate::phrase::WordEvidence],
) -> Option<StrokeRows> {
    if !matches!(words.len(), 12 | 24) || evidence.len() != words.len() {
        return None;
    }
    let boxes: Vec<_> = words
        .iter()
        .map(|q| Bounds::of(&writing.project(q)))
        .collect();
    let mut indices: Vec<_> = (0..words.len()).collect();
    indices.sort_by(|&i, &j| boxes[i].y().total_cmp(&boxes[j].y()));
    let mut marks = Vec::new();
    for (row, &i) in indices.iter().enumerate() {
        let label = evidence[i]
            .labels
            .iter()
            .find(|l| !l.ambiguous && l.origin == "beside" && l.ordinal == Some(row as u32 + 1));
        if let Some(l) = label {
            let b = Bounds::of(&writing.project(&Quad(l.corners)));
            if b.r < boxes[i].l {
                marks.push((row, b));
            }
        }
    }
    let &(first, a) = marks.first()?;
    let &(last, b) = marks.last()?;
    if (last - first) * 2 < words.len() - 1 {
        return None;
    }
    let pitch = (b.y() - a.y()) / (last - first) as f32;
    if pitch <= a.h().max(b.h()) {
        return None;
    }
    let row_y = |row: usize| a.y() + (row as f32 - first as f32) * pitch;
    let slope = (b.r - a.r) / (b.y() - a.y());
    let intercept = a.r - slope * a.y();
    if slope.abs() > 0.25
        || marks.iter().any(|&(row, mark)| {
            (mark.y() - row_y(row)).abs() > 0.3 * pitch
                || (mark.r - intercept - slope * mark.y()).abs() > 0.3 * pitch
        })
    {
        return None;
    }
    let mut centres = Vec::new();
    for (row, &i) in indices.iter().enumerate() {
        let word = boxes[i];
        let y = row_y(row);
        let gap = word.l - intercept - slope * y;
        if (word.y() - y).abs() > 0.45 * pitch
            || !(0.05 * pitch..1.8 * pitch).contains(&gap)
            || word.w() < 0.65 * pitch
        {
            return None;
        }
        centres.push(word.y());
    }
    let right = boxes.iter().map(|b| b.r).fold(f32::NEG_INFINITY, f32::max) + 0.5 * pitch;
    Some(StrokeRows {
        column: ColumnBounds {
            intercept: intercept + 0.05 * pitch,
            slope,
            right,
            right_slope: 0.,
            top: centres[0] - pitch,
            bottom: centres[centres.len() - 1] + pitch,
        },
        indices,
        centres,
        pitch,
    })
}

/// Recognise repeated word rows using the clear gutters between columns and
/// the spacing of the word bodies. Every returned word must fit the layout.
fn aligned_word_rows(
    writing: WritingFrame,
    words: &[Quad],
    allow_staggered_starts: bool,
) -> Vec<StrokeRows> {
    if !matches!(words.len(), 12 | 24) {
        return Vec::new();
    }
    let boxes: Vec<_> = words
        .iter()
        .map(|q| Bounds::of(&writing.project(q)))
        .collect();
    let mut by_x: Vec<_> = (0..words.len()).collect();
    by_x.sort_by(|&i, &j| boxes[i].l.total_cmp(&boxes[j].l));
    let mut columns: Vec<Vec<usize>> = Vec::new();
    let mut right = f32::NEG_INFINITY;
    for i in by_x {
        if boxes[i].l > right {
            columns.push(Vec::new());
        }
        columns.last_mut().unwrap().push(i);
        right = right.max(boxes[i].r);
    }
    let mut result = Vec::new();
    let rows = columns[0].len();
    for mut indices in columns {
        if rows < 3 || indices.len() != rows {
            return Vec::new();
        }
        indices.sort_by(|&i, &j| boxes[i].y().total_cmp(&boxes[j].y()));
        let centres: Vec<_> = indices.iter().map(|&i| boxes[i].y()).collect();
        let pitch = median(centres.windows(2).map(|p| p[1] - p[0]).collect());
        let l = indices
            .iter()
            .map(|&i| boxes[i].l)
            .fold(f32::INFINITY, f32::min);
        let r = indices
            .iter()
            .map(|&i| boxes[i].r)
            .fold(f32::NEG_INFINITY, f32::max);
        // A staggered column can still have one vertical strip running
        // through every word. Require that strip to span at least half
        // the shortest word, so a chain of barely touching rows fails.
        let last_start = indices.iter().map(|&i| boxes[i].l).fold(l, f32::max);
        let first_end = indices.iter().map(|&i| boxes[i].r).fold(r, f32::min);
        let shortest = indices
            .iter()
            .map(|&i| boxes[i].w())
            .fold(f32::INFINITY, f32::min);
        let aligned = last_start - l <= 0.75 * pitch
            || (allow_staggered_starts && first_end - last_start >= 0.5 * shortest);
        if pitch < 4.
            || centres
                .windows(2)
                .any(|p| !(0.55 * pitch..1.45 * pitch).contains(&(p[1] - p[0])))
            || shortest < 0.55 * pitch
            || !aligned
        {
            return Vec::new();
        }
        result.push(StrokeRows {
            column: ColumnBounds {
                intercept: l - 0.25 * pitch,
                slope: 0.,
                right: r + 0.25 * pitch,
                right_slope: 0.,
                top: centres[0] - pitch,
                bottom: centres[rows - 1] + pitch,
            },
            indices,
            centres,
            pitch,
        });
    }
    result
}

pub(super) fn letter_fields(writing: WritingFrame, words: &[Quad]) -> Vec<Option<Quad>> {
    let mut fields = vec![None; words.len()];
    let columns = aligned_word_rows(writing, words, false);
    for (col, rows) in columns.iter().enumerate() {
        // Stop at the gutter even when the letter advance would reach the next word.
        let right = columns.get(col + 1).map_or(rows.column.right, |next| {
            let last_ink = rows.column.right - 0.25 * rows.pitch;
            let next_ink = next.column.intercept + 0.25 * next.pitch;
            rows.column.right.min((last_ink + next_ink) * 0.5)
        });
        for (i, &index) in rows.indices.iter().enumerate() {
            let body = Bounds::of(&writing.project(&words[index]));
            if right - body.r < body.h() {
                continue;
            }
            let y = rows.centres[i];
            let above = i.checked_sub(1).map_or(y - rows.pitch, |j| rows.centres[j]);
            let below = rows.centres.get(i + 1).copied().unwrap_or(y + rows.pitch);
            let field = Bounds {
                l: body.l - 2.,
                r: right,
                t: (above + y) * 0.5,
                b: (y + below) * 0.5,
            };
            fields[index] = Some(writing.unproject(&field.quad()));
        }
    }
    fields
}

struct RowPen {
    colour: Option<[f32; 3]>,
    darkness: f32,
    background: f32,
    strength: f32,
}

impl RowPen {
    fn signal(colour: Option<[f32; 3]>, delta: [f32; 3], darkness: f32) -> f32 {
        if let Some(axis) = colour {
            let projection = (0..3).map(|c| axis[c] * delta[c]).sum::<f32>();
            if projection > 0.78 * delta.iter().map(|v| v * v).sum::<f32>().sqrt() {
                projection
            } else {
                0.
            }
        } else {
            darkness
        }
    }
}

/// Measure the pen on the word interiors. A grayscale foreground on graph
/// paper also contains printed lines that span whole rows. Admit new row
/// repairs only when the photograph supplies a consistent pen signature.
fn writing_colour(
    photo: &RgbImage,
    fields: &[Bounds],
    to_photo: impl Fn((f32, f32)) -> (f32, f32),
    pitch: f32,
) -> Option<RowPen> {
    let radius = (0.12 * pitch).round().max(2.) as u32;
    let stride = (pitch / 24.).max(1.);
    let mut samples = Vec::new();
    for b in fields {
        let cols = (0.8 * b.w() / stride) as usize;
        let rows = (0.6 * b.h() / stride) as usize;
        for j in 0..rows {
            for i in 0..cols {
                let (x, y) = to_photo((
                    b.l + 0.1 * b.w() + i as f32 * stride,
                    b.t + 0.2 * b.h() + j as f32 * stride,
                ));
                if x < 0. || y < 0. || x >= photo.width() as f32 || y >= photo.height() as f32 {
                    continue;
                }
                let sample = super::colour_edge::contrast(photo, x as u32, y as u32, radius);
                if sample.1 > 30. {
                    samples.push(sample);
                }
            }
        }
    }
    if samples.len() < 24 {
        return None;
    }
    let pen: [f32; 3] = std::array::from_fn(|c| median(samples.iter().map(|v| v.0[c]).collect()));
    let length = pen.iter().map(|v| v * v).sum::<f32>().sqrt();
    let darkness = median(samples.iter().map(|v| v.1).collect());
    let colour = if length >= 20. {
        Some(pen.map(|v| v / length))
    } else {
        // A neutral pen needs contrast against the printed ruling, measured
        // on the same rows. Reject mixed inks with a cancelling mean hue.
        None
    };
    let matching = samples
        .iter()
        .filter(|(v, level)| {
            if colour.is_some() {
                RowPen::signal(colour, *v, *level) > 0.
            } else {
                v.iter().map(|x| x * x).sum::<f32>().sqrt() < 0.20 * level
            }
        })
        .count();
    if matching * 5 < 4 * samples.len() {
        return None;
    }
    // A pale grid can have the same hue as a blue pen. Measure the returned
    // paper just beyond the handwriting on each row, including its ruling.
    let mut paper_strength = Vec::new();
    for b in fields {
        let cols = (0.55 * pitch / stride) as usize;
        let rows = (b.h() / stride) as usize;
        for j in 0..rows {
            for i in 0..cols {
                let (x, y) = to_photo((
                    b.r + 0.15 * pitch + i as f32 * stride,
                    b.t + j as f32 * stride,
                ));
                if x < 0. || y < 0. || x >= photo.width() as f32 || y >= photo.height() as f32 {
                    continue;
                }
                let (v, level) = super::colour_edge::contrast(photo, x as u32, y as u32, radius);
                paper_strength
                    .push(colour.map_or(level, |axis| (0..3).map(|c| axis[c] * v[c]).sum::<f32>()));
            }
        }
    }
    if paper_strength.len() < 100 {
        return None;
    }
    paper_strength.sort_unstable_by(f32::total_cmp);
    let background = paper_strength[paper_strength.len() * 995 / 1000];
    let strength = colour.map_or(darkness, |_| length);
    let floor = (0.33 * strength).max(10.).max(background + 0.15 * strength);
    if floor >= strength {
        return None;
    }
    Some(RowPen {
        colour,
        darkness,
        background,
        strength: floor,
    })
}

/// Disconnected pen components can support a printed word just as a joined
/// cursive stroke can. Check coverage across the observed word body and
/// limit internal gaps to the height of a letter in that row.
fn separated_body(spans: &mut [(f32, f32)], field: Bounds) -> bool {
    if spans.len() < 2 {
        return false;
    }
    spans.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let (mut covered, mut end) = (0., spans[0].0);
    for &(left, right) in spans.iter() {
        if left - end > field.h() {
            return false;
        }
        covered += (right - left.max(end)).max(0.);
        end = end.max(right);
    }
    covered >= 0.45 * field.w()
        && spans[0].0 <= field.l + 0.25 * field.w()
        && end >= field.r - 0.25 * field.w()
}

/// Remove the exposed portions of verified printed lines in the neutral-pen
/// mask. Work in photo pixels to measure the line and preserve its crossings
/// before projecting it back onto the column's sampling grid.
fn remove_field_ruling(
    mask: &mut GrayImage,
    photo: &RgbImage,
    writing: WritingFrame,
    fields: &[Bounds],
    pitch: f32,
    origin: (f32, f32),
    step: f32,
) {
    for field in fields {
        let region = Bounds {
            l: field.l - 0.25 * pitch,
            r: field.r + 0.25 * pitch,
            t: field.y() - 0.5 * pitch,
            b: field.y() + 0.5 * pitch,
        };
        let frame = writing.frame_of(&writing.unproject(&region.quad()));
        if frame.w < 2. * frame.h || crate::read_budget::pixels_ceil(frame).is_err() {
            continue;
        }
        let w = frame.w.round() as usize;
        let h = frame.h.round() as usize;
        let mut keep = vec![vec![true; w]; h];
        if super::ruling::strip_measured_rules(photo, frame, &mut keep, true).is_empty() {
            continue;
        }
        let left = (region.r + region.l - w as f32) * 0.5;
        let top = region.y() - h as f32 * 0.5;
        let x0 = ((left - origin.0) / step).ceil().max(0.) as u32;
        let y0 = ((top - origin.1) / step).ceil().max(0.) as u32;
        let x1 = (((left + w as f32 - origin.0) / step).ceil() as u32).min(mask.width());
        let y1 = (((top + h as f32 - origin.1) / step).ceil() as u32).min(mask.height());
        for y in y0..y1 {
            let iy = (origin.1 + y as f32 * step - top).floor() as usize;
            for x in x0..x1 {
                let ix = (origin.0 + x as f32 * step - left).floor() as usize;
                if keep.get(iy).and_then(|row| row.get(ix)) == Some(&false) {
                    mask.put_pixel(x, y, Luma([255]));
                }
            }
        }
    }
}

/// A detached, curved pen tip has a bend across its span. Round printed
/// dots and straight fragments of a ruled line can also fall in a word band.
fn curved_tip(points: &[Point<f32>], bounds: [f32; 4]) -> bool {
    let [left, top, right, bottom] = bounds;
    let width = right - left + 1.;
    let height = bottom - top + 1.;
    if width < 2. * height || width < 6. {
        return false;
    }
    // Column midpoints estimate the stroke centre to within half a raster
    // pixel at each end of a straight strip. A deviation of more than one
    // pixel from their chord survives rounding at both the end and the
    // interior sample. Measure the centre independently of the pen width.
    let mut spans = vec![(f32::INFINITY, f32::NEG_INFINITY); width as usize];
    for p in points {
        let span = &mut spans[(p.x - left) as usize];
        span.0 = span.0.min(p.y);
        span.1 = span.1.max(p.y);
    }
    let mid = |(lo, hi): (f32, f32)| 0.5 * (lo + hi);
    let first = mid(spans[0]);
    let last = mid(spans[spans.len() - 1]);
    spans.iter().enumerate().any(|(i, &span)| {
        let chord = first + (last - first) * i as f32 / (width - 1.);
        (mid(span) - chord).abs() > 1.
    })
}

impl Grid {
    pub(in crate::phrase) fn numbered_strokes(
        &self,
        photo: &RgbImage,
        writing: WritingFrame,
        words: &[Quad],
        final_crops: Option<&[Quad]>,
        slots: &[(Option<usize>, Option<usize>)],
        evidence: &[&crate::phrase::WordEvidence],
    ) -> Vec<Option<Quad>> {
        let mut output = vec![None; words.len()];
        let WritingFrame::Page(dir) = writing else {
            return output;
        };
        let mut occupied = Vec::new();
        for (ci, column) in self.columns.iter().enumerate() {
            let rows = &self.row_centres[ci];
            // Phrase length counts cells on the page. A shorter numbered
            // column can supply its own row bands once every word has an
            // assigned slot and all of the page's cells are accounted for.
            let complete_page = || {
                matches!(words.len(), 12 | 24)
                    && self.row_centres.iter().map(Vec::len).sum::<usize>() == words.len()
                    && slots.iter().all(|(c, r)| c.is_some() && r.is_some())
            };
            if !matches!(rows.len(), 12 | 24) && !(rows.len() >= 3 && complete_page()) {
                continue;
            }
            let mut indices = vec![None; rows.len()];
            let mut duplicate = false;
            for (i, &(c, r)) in slots.iter().enumerate() {
                if c == Some(ci)
                    && let Some(slot) = r.and_then(|r| indices.get_mut(r))
                {
                    duplicate |= slot.replace(i).is_some();
                }
            }
            let Some(indices) = indices.into_iter().collect::<Option<Vec<_>>>() else {
                continue;
            };
            if duplicate {
                continue;
            }
            let pitch = median(rows.windows(2).map(|p| p[1] - p[0]).collect());
            let marks: Vec<_> = rows
                .iter()
                .map(|&y| {
                    self.labels
                        .iter()
                        .filter(|b| {
                            (b.y() - y).abs() < 0.5 * pitch
                                && (b.r - column.left(y)).abs() < pitch * 0.65
                        })
                        .min_by(|a, b| (a.y() - y).abs().total_cmp(&(b.y() - y).abs()))
                })
                .collect();
            if marks.iter().flatten().count() * 2 < rows.len() {
                continue;
            }
            let ys: Vec<_> = marks
                .iter()
                .zip(rows)
                .map(|(b, &y)| b.map_or(y, |b| b.y()))
                .collect();
            occupied.push(StrokeRows {
                column: *column,
                indices,
                centres: ys,
                pitch,
            });
        }
        if self.columns.is_empty() {
            occupied.extend(bracketed_rows(writing, words, evidence));
        }
        let unlabelled = self.columns.is_empty()
            && occupied.is_empty()
            && evidence
                .iter()
                .all(|w| !w.labels.iter().any(|l| l.ordinal.is_some() && !l.ambiguous));
        if unlabelled {
            occupied = aligned_word_rows(writing, words, false);
        }
        // The label grid can have too few confirmed numerals to supply a
        // column even after the reader has located every word. The actual
        // reader crops can still establish repeated spacing and clear gutters.
        // Use these rows only to follow strokes attached inside existing crops.
        let mut from_final_boxes = false;
        let mut field_boxes = words;
        if occupied.is_empty()
            && let Some(crops) = final_crops
        {
            occupied = aligned_word_rows(writing, crops, true);
            from_final_boxes = !occupied.is_empty();
            field_boxes = crops;
        }
        for StrokeRows {
            column,
            indices,
            centres: mut ys,
            pitch,
        } in occupied
        {
            let fields: Vec<_> = indices
                .iter()
                .map(|&i| Bounds::of(&writing.project(&field_boxes[i])))
                .collect();
            // Under-sized detector boxes can leave clear gaps even when
            // their actual strokes interleave. Check the assigned ink below
            // to establish whether the old box needs to change.
            if ys.windows(2).any(|p| p[1] - p[0] < 0.45 * pitch) {
                continue;
            }
            let step = (photo.width().max(photo.height()) as f32 / 1536.)
                .max(pitch / 100.)
                .max(1.);
            let left = ys
                .iter()
                .map(|&y| column.left(y))
                .fold(f32::INFINITY, f32::min);
            let right = fields.iter().map(|f| f.r).fold(left, f32::max) + 0.5 * pitch;
            let top = ys[0] - pitch;
            let w = ((right - left) / step).ceil() as u32;
            let h = ((ys[ys.len() - 1] + pitch - top) / step).ceil() as u32;
            if w < 4 || h < 4 || w.saturating_mul(h) > 2_000_000 {
                continue;
            }
            let overlapping = !from_final_boxes
                && !unlabelled
                && matches!(fields.len(), 12 | 24)
                && fields
                    .windows(2)
                    .filter(|p| p[0].b - p[1].t > 0.08 * pitch)
                    .count()
                    >= 2;
            if overlapping == final_crops.is_some() {
                continue;
            }
            let gray = GrayImage::from_fn(w, h, |ix, iy| {
                let (x, y) = dir.to_photo((left + ix as f32 * step, top + iy as f32 * step));
                if x < 0. || y < 0. || x >= photo.width() as f32 || y >= photo.height() as f32 {
                    return Luma([255]);
                }
                image::Pixel::to_luma(photo.get_pixel(x as u32, y as u32))
            });
            let radius = (20. * photo.width().min(photo.height()) as f32 / (1024. * step))
                .round()
                .max(1.) as u32;
            let mask = if overlapping {
                adaptive_threshold(&gray, radius, 45)
            } else {
                let Some(pen) = writing_colour(photo, &fields, |p| dir.to_photo(p), pitch) else {
                    continue;
                };
                let sample_radius = (0.12 * pitch).round().max(2.) as u32;
                let mut mask = GrayImage::from_fn(w, h, |ix, iy| {
                    let (x, y) = dir.to_photo((left + ix as f32 * step, top + iy as f32 * step));
                    if x < 0. || y < 0. || x >= photo.width() as f32 || y >= photo.height() as f32 {
                        return Luma([255]);
                    }
                    let (v, darkness) =
                        super::colour_edge::contrast(photo, x as u32, y as u32, sample_radius);
                    let strength = RowPen::signal(pen.colour, v, darkness);
                    let level_floor = (0.38 * pen.darkness).max(16.);
                    Luma([if darkness > level_floor && strength > pen.strength {
                        0
                    } else if darkness > 0.7 * level_floor
                        && strength
                            > if pen.colour.is_some() {
                                0.7 * pen.strength
                            } else {
                                (0.7 * pen.strength).max(pen.background)
                            }
                    {
                        128
                    } else {
                        255
                    }])
                });
                if pen.colour.is_none() {
                    remove_field_ruling(
                        &mut mask,
                        photo,
                        writing,
                        &fields,
                        pitch,
                        (left, top),
                        step,
                    );
                }
                mask
            };
            if !overlapping || self.columns.is_empty() {
                // Numerals establish order, but their height on the line can
                // differ from the writing. Seed each word at its own ink band.
                let band = (0.16 * pitch / step).round().max(1.) as usize;
                for (field, y) in fields.iter().zip(&mut ys) {
                    let x0 = ((field.l - left) / step).ceil().clamp(0., w as f32) as u32;
                    let x1 = ((field.r - left) / step).floor().clamp(0., w as f32) as u32;
                    let y0 = ((field.t.max(*y - 0.4 * pitch) - top) / step)
                        .ceil()
                        .max(0.) as u32;
                    let y1 = ((field.b.min(*y + 0.4 * pitch) - top) / step)
                        .floor()
                        .min(h as f32) as u32;
                    let counts: Vec<usize> = (y0..y1)
                        .map(|iy| {
                            (x0..x1)
                                .filter(|&ix| mask.get_pixel(ix, iy)[0] == 0)
                                .count()
                        })
                        .collect();
                    if let Some((start, _)) = counts
                        .windows(band)
                        .enumerate()
                        .map(|(i, slice)| (i, slice.iter().sum::<usize>()))
                        .filter(|(_, ink)| *ink > 0)
                        .max_by_key(|(_, ink)| *ink)
                    {
                        *y = top + (y0 as f32 + start as f32 + (band - 1) as f32 * 0.5) * step;
                    }
                }
                if ys.windows(2).any(|p| p[1] - p[0] < 0.45 * pitch) {
                    continue;
                }
            }
            let bands: Vec<_> = (0..h)
                .map(|i| {
                    let y = top + i as f32 * step;
                    ys.iter().position(|t| (t - y).abs() < 0.18 * pitch)
                })
                .collect();
            let ink = GrayImage::from_fn(w, h, |ix, iy| {
                let x = left + ix as f32 * step;
                let y = top + iy as f32 * step;
                Luma([u8::from(
                    mask.get_pixel(ix, iy)[0] == 0
                        && x > column.left(y) + step
                        && x < column.right_at(y),
                )])
            });
            let part = crate::ink_partition::partition_ink(&ink, &bands, true);
            let mut groups = std::collections::HashMap::new();
            for (i, (&id, &row)) in part.labels.iter().zip(&part.owner).enumerate() {
                if id == 0 {
                    continue;
                }
                let (r, mass) = groups.entry((id, row)).or_insert_with(|| {
                    (
                        [
                            f32::INFINITY,
                            f32::INFINITY,
                            f32::NEG_INFINITY,
                            f32::NEG_INFINITY,
                        ],
                        0usize,
                    )
                });
                let x = (i % w as usize) as f32;
                let y = (i / w as usize) as f32;
                include(r, (x, y));
                *mass += 1;
            }
            let mut extents = vec![
                [
                    f32::INFINITY,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY
                ];
                fields.len()
            ];
            let mut assignments = std::collections::HashMap::new();
            let mut joined_body = vec![false; fields.len()];
            let mut letter_spans = vec![Vec::new(); fields.len()];
            let letter_size = |r: &[f32; 4]| (r[3] - r[1]).max(r[2] - r[0]) > 0.18 * pitch / step;
            for (&key, &(r, mass)) in &groups {
                let (component, row) = key;
                let gap = pitch / step;
                let row = if row != 0 && letter_size(&r) {
                    row
                } else {
                    // An i dot may sit between the bands. Follow the nearest stem
                    // beneath it, within the span of a detached handwriting mark.
                    if mass < 3 || r[2] - r[0] > 0.18 * gap || r[3] - r[1] > 0.18 * gap {
                        continue;
                    }
                    let x = (r[0] + r[2]) * 0.5;
                    let mut nearest = (f32::INFINITY, 0);
                    let reach = (0.35 * gap).ceil() as usize;
                    for yy in r[3] as usize + 1..(r[3] as usize + reach + 1).min(h as usize) {
                        for xx in (x - 0.13 * gap).max(0.) as usize
                            ..((x + 0.13 * gap) as usize + 1).min(w as usize)
                        {
                            let id = part.owner[yy * w as usize + xx];
                            let dist = (xx as f32 - x).hypot(yy as f32 - r[3]);
                            let other = part.labels[yy * w as usize + xx];
                            if id != 0
                                && other != component
                                && groups
                                    .get(&(other, id))
                                    .is_some_and(|(b, _)| letter_size(b))
                                && dist < nearest.0
                            {
                                nearest = (dist, id);
                            }
                        }
                    }
                    nearest.1
                };
                if row == 0 || mass < 3 {
                    continue;
                }
                let k = usize::from(row) - 1;
                let old = fields[k];
                let a = (left + r[0] * step, top + r[1] * step);
                let b = (left + r[2] * step, top + r[3] * step);
                if b.0 < old.l - 0.15 * pitch
                    || a.0 > old.r + 0.15 * pitch
                    || r[2] - r[0] > 30. * (r[3] - r[1] + 1.)
                {
                    continue;
                }
                assignments.insert(key, k);
                if final_crops.is_some()
                    && key.1 == row
                    && a.1 <= ys[k]
                    && b.1 >= ys[k]
                    && b.1 - a.1 >= 0.35 * old.h()
                    && b.0 - a.0 <= old.h() * 2.
                    && mass as f32 > 0.04 * (r[2] - r[0]) * (r[3] - r[1])
                {
                    let span = (a.0.max(old.l), b.0.min(old.r));
                    if span.1 > span.0 {
                        letter_spans[k].push(span);
                    }
                }
                joined_body[k] |= b.0 - a.0 > 0.45 * old.w()
                    && b.1 - a.1 > 0.38 * pitch
                    && mass as f32 > 0.04 * (r[2] - r[0]) * (r[3] - r[1]);
                include(&mut extents[k], a);
                include(&mut extents[k], b);
            }

            let joined_column = joined_body.iter().filter(|v| **v).count() * 2 >= fields.len();
            if !joined_column {
                for ((supported, spans), &field) in
                    joined_body.iter_mut().zip(&mut letter_spans).zip(&fields)
                {
                    *supported |= separated_body(spans, field);
                }
                if joined_body.iter().filter(|v| **v).count() * 2 < fields.len() {
                    continue;
                }
            }
            let mut strokes = vec![Vec::new(); fields.len()];
            for (i, (&id, &row)) in part.labels.iter().zip(&part.owner).enumerate() {
                if id != 0
                    && let Some(&k) = assignments.get(&(id, row))
                {
                    strokes[k].push(Point::new((i % w as usize) as f32, (i / w as usize) as f32));
                }
            }
            // Edge pixels on a photographed stroke contain both pen and paper.
            // Associate these after segmentation so faint pixels cannot join
            // neighbouring words or make a printed line part of a letter.
            let mut fringes = vec![Vec::new(); fields.len()];
            if final_crops.is_some() {
                for (x, y, level) in mask.enumerate_pixels() {
                    if level[0] != 128 {
                        continue;
                    }
                    let xx = left + x as f32 * step;
                    let yy = top + y as f32 * step;
                    if xx <= column.left(yy) + step || xx >= column.right_at(yy) {
                        continue;
                    }
                    let mut owner = None;
                    let mut contested = false;
                    for j in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                        for i in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                            let pos = (j * w + i) as usize;
                            if part.labels[pos] == 0 {
                                continue;
                            }
                            match assignments.get(&(part.labels[pos], part.owner[pos])) {
                                Some(&k) if owner.is_none_or(|prior| prior == k) => owner = Some(k),
                                _ => contested = true,
                            }
                        }
                    }
                    if let Some(k) = owner.filter(|_| !contested) {
                        fringes[k].push(Point::new(x as f32, y as f32));
                    }
                }
            }
            let raster = |q: Quad| Quad(q.0.map(|(x, y)| ((x - left) / step, (y - top) / step)));
            let context = Bounds {
                l: 0.,
                t: 0.,
                r: w as f32 - 1.,
                b: h as f32 - 1.,
            };
            for (k, r) in extents.into_iter().enumerate() {
                if !joined_column && !joined_body[k] {
                    continue;
                }
                let old = fields[k];
                if r[2] - r[0] < 0.45 * old.w()
                    || r[3] - r[1] < 0.2 * pitch
                    || r[3] - r[1] > 2.1 * pitch
                {
                    continue;
                }
                let changed = (old.t - r[1])
                    .abs()
                    .max((old.b - r[3]).abs())
                    .max((old.l - r[0]).abs())
                    .max((old.r - r[2]).abs());
                if final_crops.is_none() && changed < 0.12 * pitch {
                    continue;
                }
                let gap = pitch / step;
                let original = raster(writing.project(&final_crops.unwrap_or(words)[indices[k]]));
                let prior = Bounds::of(&original);
                let measured = raster(
                    Bounds {
                        l: r[0] - step,
                        t: r[1] - step,
                        r: r[2] + step,
                        b: r[3] + step,
                    }
                    .quad(),
                );
                let rect = Bounds::of(&measured);
                if rect.l < prior.l - 0.45 * gap || rect.r > prior.r + 0.45 * gap {
                    continue;
                }
                let nearby = |p: &&Point<f32>| {
                    p.x >= prior.l.min(rect.l) - gap
                        && p.x <= prior.r.max(rect.r) + gap
                        && p.y >= prior.t.min(rect.t) - gap
                        && p.y <= prior.b.max(rect.b) + gap
                };
                let adjacent: Vec<_> = strokes
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| i.abs_diff(k) == 1)
                    .flat_map(|(_, pts)| pts.iter())
                    .filter(nearby)
                    .copied()
                    .collect();
                // In an inferred row a stroke shared with another word has no
                // independent label evidence to resolve the crossing.
                let shared_stroke = final_crops.is_some()
                    && assignments.iter().any(|(&(id, _), &owner)| {
                        owner == k
                            && assignments
                                .iter()
                                .any(|(&(other, _), &r)| other == id && r != k)
                    });
                let own = &strokes[k];
                let covered = |q: &Quad, ps: &[Point<f32>]| {
                    ps.iter()
                        .filter(|p| crate::split::inside(&q.0, p.x, p.y))
                        .count()
                };
                let missing = own.len() - covered(&original, own);
                let intrusion = covered(&original, &adjacent);
                // A detached dot or the end of a pen stroke can occupy only
                // a few pixels even when the rest of the word is very long.
                let minimum_error = if final_crops.is_some() {
                    3
                } else {
                    (0.012 * own.len() as f32).max(6.) as usize
                };
                if missing + intrusion < minimum_error {
                    // The count above tests the centres of strong samples.
                    // A side can still bisect the last sampled pixel, or
                    // miss its attached low-contrast edge, when that count
                    // is zero. Move only faces reached by measured pen.
                    if let Some(crops) = final_crops {
                        // The mask was sampled with floor(photo coordinate).
                        // Its source pixel occupies one square in the photo,
                        // regardless of the rotation or stride of this raster.
                        let pixel = |p: &Point<f32>| {
                            let (x, y) = dir.to_photo((left + p.x * step, top + p.y * step));
                            Point::new(x.floor() + 0.5, y.floor() + 0.5)
                        };
                        let ink_edges: Vec<_> = own.iter().chain(&fringes[k]).map(pixel).collect();
                        let obstacles: Vec<_> = adjacent
                            .iter()
                            .chain(
                                fringes
                                    .iter()
                                    .enumerate()
                                    .filter(|(row, _)| row.abs_diff(k) == 1)
                                    .flat_map(|(_, points)| points),
                            )
                            .map(pixel)
                            .collect();
                        let source = crops[indices[k]];
                        let image = Bounds {
                            l: 0.,
                            t: 0.,
                            r: photo.width() as f32,
                            b: photo.height() as f32,
                        };
                        let fit = super::stroke_box::include_fringe(
                            source, &ink_edges, &obstacles, image,
                        );
                        if fit != source {
                            output[indices[k]] = Some(fit);
                        }
                    }
                    continue;
                }
                let in_context = |q: &Quad| {
                    q.0.iter().all(|&(x, y)| {
                        x >= context.l && x <= context.r && y >= context.t && y <= context.b
                    })
                };
                if from_final_boxes || !joined_column {
                    // Disconnected letters can show where a known word was
                    // clipped. They do not establish that every mark outside
                    // our pen mask is blank. Preserve the original crop and
                    // follow only components anchored inside it.
                    let key = |p: &Point<f32>| {
                        let i = p.y as usize * w as usize + p.x as usize;
                        (part.labels[i], part.owner[i])
                    };
                    let mut interior = std::collections::HashMap::new();
                    for p in own
                        .iter()
                        .filter(|p| crate::split::inside(&original.0, p.x, p.y))
                    {
                        *interior.entry(key(p)).or_insert(0usize) += 1;
                    }
                    let supported: Vec<_> = own
                        .iter()
                        .copied()
                        .filter(|p| {
                            let id = key(p);
                            let (r, count) = &groups[&id];
                            interior.get(&id).is_some_and(|n| 2 * n >= *count)
                                && (r[2] - r[0] <= 2. * prior.h()
                                    || (from_final_boxes && r[2] - r[0] <= prior.w()))
                                && r[3] - r[1] >= 0.18 * gap
                                && bands[p.y as usize].is_none_or(|row| row == k)
                        })
                        .collect();
                    let outside: Vec<_> = adjacent
                        .iter()
                        .copied()
                        .filter(|p| !crate::split::inside(&original.0, p.x, p.y))
                        .collect();
                    // A truncated detector box can be shorter than its missing
                    // descender. Limit recovery by the neighbouring row centres.
                    let allowed = |q: &Quad| {
                        let bounds = Bounds::of(q);
                        in_context(q)
                            && (k == 0 || bounds.t >= prior.t.min((ys[k - 1] - top) / step))
                            && (k + 1 == ys.len()
                                || bounds.b <= prior.b.max((ys[k + 1] - top) / step))
                    };
                    let mut fit = super::stroke_box::recover_until_neighbour(
                        original, &supported, gap, &outside, allowed,
                    );
                    let moved = fit.unwrap_or(original);
                    let missed_tip = |p: &Point<f32>| {
                        moved
                            .0
                            .iter()
                            .zip(moved.0.iter().cycle().skip(1))
                            .any(|(a, b)| {
                                let (dx, dy) = (b.0 - a.0, b.1 - a.1);
                                dy * (p.x - a.0) - dx * (p.y - a.1) > 0.08 * gap * dx.hypot(dy)
                            })
                    };
                    if !shared_stroke && supported.iter().any(missed_tip) {
                        // The old detector corners can be empty paper. Keeping them
                        // forces a complete loop to compete with the next word's
                        // ascenders even when four different tangents would fit.
                        // Keep all unassigned pen inside the original word as well
                        // as the anchored components that cross its boundary.
                        let mut retained = supported;
                        for y in prior.t.floor().max(0.) as u32..(prior.b.ceil() as u32 + 1).min(h)
                        {
                            for x in
                                prior.l.floor().max(0.) as u32..(prior.r.ceil() as u32 + 1).min(w)
                            {
                                if mask[(x, y)][0] == 255
                                    || !crate::split::inside(&original.0, x as f32, y as f32)
                                {
                                    continue;
                                }
                                let pt = Point::new(x as f32, y as f32);
                                if assignments.get(&key(&pt)).is_none_or(|owner| *owner == k) {
                                    retained.push(pt);
                                }
                            }
                        }
                        let hull = crate::detect::convex_hull(&retained);
                        // A tangent to a descender may meet the end of the word
                        // slightly beyond its final pen sample. Bound the corner
                        // travel by row spacing; the enclosing fit also limits area.
                        let mut limits = [
                            f32::INFINITY,
                            f32::INFINITY,
                            f32::NEG_INFINITY,
                            f32::NEG_INFINITY,
                        ];
                        for p in &hull {
                            include(&mut limits, (p.x, p.y));
                        }
                        let slack = 0.15 * gap;
                        let local = Bounds {
                            l: context.l.max(limits[0] - slack),
                            t: context.t.max(limits[1] - slack),
                            r: context.r.min(limits[2] + slack),
                            b: context.b.min(limits[3] + slack),
                        };
                        let foreign: Vec<_> = adjacent
                            .iter()
                            .copied()
                            .filter(|p| {
                                p.x >= local.l && p.x <= local.r && p.y >= local.t && p.y <= local.b
                            })
                            .collect();
                        // A neighbouring tip inside the word hull is already inside
                        // every convex enclosure. Only veto avoidable overlaps.
                        let protected: Vec<_> = foreign
                            .iter()
                            .copied()
                            .filter(|p| {
                                // The fit encloses source samples with half a pixel of
                                // support on both axes. Only the neighbour centres
                                // outside that footprint are geometrically avoidable.
                                p.x < limits[0] - 0.5
                                    || p.x > limits[2] + 0.5
                                    || p.y < limits[1] - 0.5
                                    || p.y > limits[3] + 0.5
                                    || hull.iter().zip(hull.iter().cycle().skip(1)).any(|(a, b)| {
                                        let (dx, dy) = (b.x - a.x, b.y - a.y);
                                        dy * (p.x - a.x) - dx * (p.y - a.y)
                                            > 0.5 * (dx.abs() + dy.abs())
                                    })
                            })
                            .collect();
                        if let Some(q) = super::stroke_box::enclosing_fit(
                            &hull,
                            &foreign,
                            local,
                            Some(&protected),
                        ) && allowed(&q)
                        {
                            fit = Some(q);
                        }
                    }
                    if let Some(fit) = fit {
                        let projected = Quad(fit.0.map(|(x, y)| (left + x * step, top + y * step)));
                        output[indices[k]] = Some(writing.unproject(&projected));
                    }
                    continue;
                }
                let hull = crate::detect::convex_hull(own);
                // Only independently assigned strokes can establish this lower
                // bound. For a shared stroke we can only extend a clear edge.
                let boundary: Vec<_> = hull.iter().map(|p| (p.x, p.y)).collect();
                let proven_overlap = !shared_stroke
                    && final_crops.is_some()
                    && adjacent
                        .iter()
                        .any(|p| crate::split::inside(&boundary, p.x, p.y));
                let sloped =
                    super::stroke_box::reduce_intrusion(&hull, &adjacent, &measured, context, 0, 0)
                        .unwrap_or(measured);
                // Within separated rows keep the measured horizontal span.
                // Intersecting four tangents near a long letter tail can put a
                // corner far beyond that tail even as the polygon area falls.
                let mut fit = if overlapping {
                    super::stroke_box::compact_outline(sloped, &hull, &adjacent, context)
                } else {
                    // An entering descender can come through a side as well
                    // as through the top. Fit all four sides to this word's
                    // hull, with corners bounded by its measured extremes.
                    let clearance = if proven_overlap {
                        0.5 * gap
                    } else {
                        0.08 * gap
                    };
                    // A slanted top or bottom tangent can meet the side
                    // beyond the vertical extremum of the pen. Give that
                    // corner room up to the nearest row's writing band.

                    let local = Bounds {
                        l: context.l.max(rect.l - clearance),
                        t: context.t.max(rect.t - clearance),
                        r: context.r.min(rect.r + clearance),
                        b: context.b.min(rect.b + clearance),
                    };
                    if proven_overlap {
                        let nearby: Vec<_> = adjacent
                            .iter()
                            .copied()
                            .filter(|p| {
                                p.x >= local.l && p.x <= local.r && p.y >= local.t && p.y <= local.b
                            })
                            .collect();
                        let protected: Vec<_> = own
                            .iter()
                            .chain(nearby.iter())
                            .copied()
                            .filter(|p| {
                                bands[p.y as usize].is_some_and(|row| row != k)
                                    && !crate::split::inside(&original.0, p.x, p.y)
                            })
                            .collect();
                        super::stroke_box::enclosing_fit(&hull, &nearby, local, Some(&protected))
                            .unwrap_or(sloped)
                    } else {
                        super::stroke_box::enclosing(&hull, &adjacent, local).unwrap_or(sloped)
                    }
                };
                fit = super::stroke_box::bound_word_ends(fit, &hull, &adjacent, context);
                if final_crops.is_some() {
                    // A shared component can be split at the wrong junction.
                    // Keep the incumbent if the fit takes ink out of the word
                    // body, or draws a neighbouring stroke into the crop.
                    let cut_body = bands
                        .iter()
                        .enumerate()
                        .filter(|(_, band)| **band == Some(k))
                        .any(|(y, _)| {
                            (prior.l.floor().max(0.) as u32..(prior.r.ceil() as u32).min(w)).any(
                                |x| {
                                    let pos = y * w as usize + x as usize;
                                    let protected = !proven_overlap
                                        || assignments
                                            .get(&(part.labels[pos], part.owner[pos]))
                                            .is_none_or(|&row| row == k);
                                    protected
                                        && ink.get_pixel(x, y as u32)[0] != 0
                                        && crate::split::inside(&original.0, x as f32, y as f32)
                                        && !crate::split::inside(&fit.0, x as f32, y as f32)
                                },
                            )
                        });
                    let outside: Vec<_> = adjacent
                        .iter()
                        .copied()
                        .filter(|p| !crate::split::inside(&original.0, p.x, p.y))
                        .collect();
                    // An interleaved tip can fall inside the word's hull. Ink
                    // in the middle of an adjacent word is stronger evidence
                    // that the inferred stroke ownership itself is wrong.
                    let enters_neighbour_body = proven_overlap
                        && own.iter().chain(adjacent.iter()).any(|p| {
                            bands[p.y as usize].is_some_and(|row| row != k)
                                && !crate::split::inside(&original.0, p.x, p.y)
                                && crate::split::inside(&fit.0, p.x, p.y)
                        });
                    if enters_neighbour_body {
                        continue;
                    }
                    if shared_stroke
                        || cut_body
                        || (!proven_overlap && covered(&fit, &outside) != 0)
                    {
                        // If one edge is obstructed we can still recover ink
                        // across the other faces of the reader's actual crop.
                        let Some(partial) = super::stroke_box::recover_until_neighbour(
                            original,
                            &own.iter()
                                .copied()
                                .filter(|p| {
                                    !shared_stroke || bands[p.y as usize].is_none_or(|r| r == k)
                                })
                                .collect::<Vec<_>>(),
                            0.65 * prior.h(),
                            &outside,
                            in_context,
                        ) else {
                            continue;
                        };
                        fit = partial;
                    }
                }
                let complete_recovery =
                    proven_overlap && missing != 0 && covered(&fit, own) == own.len();
                if !complete_recovery
                    && missing + intrusion
                        <= own.len() - covered(&fit, own) + covered(&fit, &adjacent)
                {
                    continue;
                }
                // Keep the tangents chosen from the solid pen. A pale
                // boundary pixel can move its side outward, but cannot
                // change which side of a descender the crop follows.
                if !fringes[k].is_empty() {
                    let obstacles = adjacent
                        .iter()
                        .copied()
                        .chain(
                            fringes
                                .iter()
                                .enumerate()
                                .filter(|(row, _)| row.abs_diff(k) == 1)
                                .flat_map(|(_, points)| points.iter().copied()),
                        )
                        .collect::<Vec<_>>();
                    fit = super::stroke_box::include_fringe(fit, &fringes[k], &obstacles, context);
                }
                let projected = Quad(fit.0.map(|(x, y)| (left + x * step, top + y * step)));
                output[indices[k]] = Some(writing.unproject(&projected));
            }
            // Some letter endings lift off the paper before a short final
            // stroke. Partitioning already puts that stroke in the correct
            // word band, but the stem search for detached dots discarded it.
            if let Some(crops) = final_crops {
                let mut tips = vec![Vec::new(); indices.len()];
                for (&key, &(b, mass)) in &groups {
                    let (_, row) = key;
                    if row == 0 || mass < 3 || assignments.contains_key(&key) {
                        continue;
                    }
                    let k = usize::from(row) - 1;
                    let index = indices[k];
                    let crop = raster(writing.project(&output[index].unwrap_or(crops[index])));
                    let prior = Bounds::of(&crop);
                    // Only consider a terminal stroke beyond the writing. The
                    // left of a numbered field can contain a numeral or period.
                    if b[0] <= prior.r
                        || b[0] - prior.r > 0.25 * prior.h()
                        || b[1] <= prior.t
                        || b[3] >= prior.b
                        || b[2] - b[0] > 0.5 * prior.h()
                        || b[2] - b[0] + 1. < 2. * (b[3] - b[1] + 1.)
                    {
                        continue;
                    }
                    let mut tip = Vec::new();
                    for y in b[1] as u32..=b[3] as u32 {
                        for x in b[0] as u32..=b[2] as u32 {
                            let i = (y * w + x) as usize;
                            if (part.labels[i], part.owner[i]) == key {
                                tip.push(Point::new(x as f32, y as f32));
                            }
                        }
                    }
                    let near = Point::new(b[0], 0.5 * (b[1] + b[3]));
                    let distance = |p: &Point<f32>| (p.x - near.x).hypot(p.y - near.y);
                    let gap = strokes[k]
                        .iter()
                        .map(distance)
                        .fold(f32::INFINITY, f32::min);
                    if gap > 0.28 * prior.h() || !curved_tip(&tip, b) {
                        continue;
                    }
                    // A remaining strip or succession of dots past the mark
                    // indicates a printed baseline. Check the original paper
                    // here, including ink already removed from the row mask.
                    let length = prior.h().ceil() as u32;
                    let ink_columns = (1..=length)
                        .filter(|dx| {
                            let x = left + (b[2] + *dx as f32) * step;
                            (b[1] as i32 - 1..=b[3] as i32 + 1).any(|iy| {
                                let (xx, yy) = dir.to_photo((x, top + iy as f32 * step));
                                if xx < 0.
                                    || yy < 0.
                                    || xx >= photo.width() as f32
                                    || yy >= photo.height() as f32
                                {
                                    return false;
                                }
                                let (_, level) = super::colour_edge::contrast(
                                    photo,
                                    xx as u32,
                                    yy as u32,
                                    (0.12 * pitch).round().max(2.) as u32,
                                );
                                level > 30.
                            })
                        })
                        .count();
                    if ink_columns * 8 > length as usize {
                        continue;
                    }
                    let Some(fit) = super::stroke_box::extend_to_strokes(crop, &tip, prior.h())
                    else {
                        continue;
                    };
                    if fit.0.iter().any(|&(x, y)| {
                        x < context.l || x > context.r || y < context.t || y > context.b
                    }) || strokes
                        .iter()
                        .enumerate()
                        .filter(|(j, _)| j.abs_diff(k) == 1)
                        .flat_map(|(_, pts)| pts)
                        .any(|p| {
                            distance(p) < 2. * gap
                                || (crate::split::inside(&fit.0, p.x, p.y)
                                    && !crate::split::inside(&crop.0, p.x, p.y))
                        })
                    {
                        continue;
                    }
                    let projected = Quad(fit.0.map(|(x, y)| (left + x * step, top + y * step)));
                    tips[k].push(writing.unproject(&projected));
                }
                for (k, candidates) in tips.iter().enumerate() {
                    if let [fit] = candidates.as_slice() {
                        output[indices[k]] = Some(*fit);
                    }
                }
            }
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detached_arch_and_sloping_rule_of_the_same_width() {
        let points = |centres: &[i32]| {
            centres
                .iter()
                .enumerate()
                .flat_map(|(x, &y)| {
                    [
                        Point::new(x as f32, y as f32),
                        Point::new(x as f32, y as f32 + 1.),
                    ]
                })
                .collect::<Vec<_>>()
        };
        let arch = points(&[2, 1, 1, 0, 0, 0, 1, 1, 2]);
        let rule = points(&[0, 0, 1, 1, 1, 1, 2, 2, 2]);
        assert!(curved_tip(&arch, [0., 0., 8., 3.]));
        assert!(!curved_tip(&rule, [0., 0., 8., 3.]));
    }
}
