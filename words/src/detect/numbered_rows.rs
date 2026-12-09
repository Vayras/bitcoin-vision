//! Reinspect an apparently vacant word position beside a repeated label rail.
//! Each returned box is a detector contour from a local photo crop.
use super::{Detector, Quad, intersects};
use crate::layout::bounds;
use crate::page_frame::PageAxis;
use image::{RgbImage, imageops};

type Rect = [f32; 4];

fn centre_y(b: Rect) -> f32 {
    (b[1] + b[3]) / 2.
}

fn adjacent_word(mark: Rect, boxes: &[Rect]) -> Option<f32> {
    let height = mark[3] - mark[1];
    boxes
        .iter()
        .copied()
        .filter(|b| {
            let h = b[3] - b[1];
            b[2] - b[0] >= 1.7 * h
                && h > 0.65 * height
                && h < 2.6 * height
                && (centre_y(*b) - centre_y(mark)).abs() < 0.8 * height
                && b[0] < mark[2] + 2.5 * height
                && b[0] >= mark[0] - 0.9 * height
                && b[2] > mark[2] + height
        })
        .map(|b| b[2] - mark[2])
        .reduce(f32::max)
}

/// Look for other compact marks on this rail with adjacent word contours.
/// A column of printed numbers beside empty lines supplies no such pairs.
fn vacant(mark: Rect, marks: &[(Rect, Option<f32>)], detections: &[Rect]) -> Option<(f32, f32)> {
    let height = mark[3] - mark[1];
    let mut rows: Vec<_> = marks
        .iter()
        .filter_map(|&(m, end)| {
            let h = m[3] - m[1];
            ((0.65 * height..1.5 * height).contains(&h)
                && (mark[2] - m[2]).abs() <= height
                && (centre_y(m) - centre_y(mark)).abs() >= height)
                .then_some((centre_y(m), end?))
        })
        .collect();
    // On a numbered list the detector can join several labels to their words
    // and still resolve the bare numerals on other rows. Use joined contours
    // to estimate the search extent only after independent compact marks
    // establish the same left margin at multiple distinct row positions.
    let mut labels: Vec<_> = marks
        .iter()
        .map(|(m, _)| *m)
        .filter(|m| {
            (m[0] - mark[0]).abs() < height
                && (m[2] - mark[2]).abs() < height
                && (0.55 * height..1.8 * height).contains(&(m[3] - m[1]))
        })
        .map(centre_y)
        .collect();
    labels.sort_by(f32::total_cmp);
    labels.dedup_by(|a, b| (*a - *b).abs() < height);
    if labels.len() >= 3 {
        for &body in detections {
            let h = body[3] - body[1];
            let length = body[2] - mark[2];
            if (body[0] - mark[0]).abs() < 0.75 * height
                && (centre_y(body) - centre_y(mark)).abs() > height
                && (0.7 * height..3.5 * height).contains(&h)
                && length > 3. * h
            {
                rows.push((centre_y(body), length));
            }
        }
    }
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    rows.dedup_by(|a, b| (a.0 - b.0).abs() < height);
    if rows.len() < 2 {
        return None;
    }
    let distance = rows
        .iter()
        .map(|&(y, _)| (y - centre_y(mark)).abs())
        .reduce(f32::min)?;
    if distance > 12. * height {
        return None;
    }
    rows.sort_by(|a, b| a.1.total_cmp(&b.1));
    let side = 1.25 * rows[rows.len() / 2].1;
    Some((mark[2] + 0.12 * height, side))
}

/// A regular run can have an interior gap even when neither of the first
/// two detector scales produced a contour there. The gap is only a search
/// window. Each recovered word still needs a measured contour.
struct RowGap {
    above: Rect,
    below: Rect,
    all_rows_vacant: bool,
    slots: Vec<Rect>,
}

fn interior_gaps(boxes: &[Rect]) -> Vec<RowGap> {
    let mut windows = Vec::new();
    for &above in boxes {
        let width = above[2] - above[0];
        if width < 1.5 * (above[3] - above[1]) || width < 12. {
            continue;
        }
        let mut column: Vec<_> = boxes
            .iter()
            .copied()
            .filter(|r| {
                let w = r[2] - r[0];
                w > 1.4 * (r[3] - r[1])
                    && (0.5 * width..2. * width).contains(&w)
                    && ((r[0] - above[0]).abs() < 0.4 * width
                        // A contour may include the ordinal on just one of
                        // two adjacent lines. Their writing still overlaps.
                        || (r[2].min(above[2]) - r[0].max(above[0])) >= w.min(width))
            })
            .collect();
        if column.len() < 5 {
            continue;
        }
        column.sort_unstable_by(|a, b| centre_y(*a).total_cmp(&centre_y(*b)));
        let Some(below) = column
            .iter()
            .copied()
            .find(|r| centre_y(*r) > centre_y(above) + 0.3 * (above[3] - above[1]))
        else {
            continue;
        };
        let spacings: Vec<_> = column
            .windows(2)
            .map(|p| centre_y(p[1]) - centre_y(p[0]))
            .collect();
        let pitch = super::writing_lines::median(spacings.clone());
        if pitch < 8.
            || spacings
                .iter()
                .filter(|&&v| (v - pitch).abs() < 0.2 * pitch)
                .count()
                < 3
        {
            continue;
        }
        let distance = centre_y(below) - centre_y(above);
        let intervals = (distance / pitch).round();
        if !(2. ..=5.).contains(&intervals) || (distance - intervals * pitch).abs() > 0.24 * pitch {
            continue;
        }
        let mut slots = Vec::new();
        for i in 1..intervals as usize {
            let fraction = i as f32 / intervals;
            let y = centre_y(above) + fraction * distance;
            let left = above[0] + fraction * (below[0] - above[0]);
            let right = above[2] + fraction * (below[2] - above[2]);
            if boxes.iter().any(|r| {
                (centre_y(*r) - y).abs() < 0.4 * pitch
                    && r[2].min(right) - r[0].max(left) > 0.32 * (right - left)
            }) {
                continue;
            }
            slots.push([left, y - 0.32 * pitch, right, y + 0.32 * pitch]);
        }
        if !slots.is_empty() {
            windows.push(RowGap {
                above,
                below,
                all_rows_vacant: slots.len() + 1 == intervals as usize,
                slots,
            });
        }
    }
    windows
}

fn fits_gap(q: &Quad, [left, top, right, bottom]: Rect) -> bool {
    let r = bounds(q);
    let width = right - left;
    // The column fixes position. Measure the contour's thickness across its
    // own writing line: a tilted long word projects taller in the column.
    let f = crate::split::frame_of(q);
    (top..bottom).contains(&centre_y(r))
        && (r[0] - left).abs() < 0.40 * width
        && (0.45 * width..1.9 * width).contains(&(r[2] - r[0]))
        && f.angle.abs() < 45.
        && (0.35 * (bottom - top)..2.6 * (bottom - top)).contains(&f.h)
}

/// A short detection can be the only evidence of the first or last word
/// left by whole-page downsampling. Three successive word bodies crossing
/// its x position establish the column, the row spacing and a local scale.
fn fragment_tile(seed: Rect, boxes: &[Rect], numbered: bool) -> Option<f32> {
    let x = (seed[0] + seed[2]) * 0.5;
    let y = centre_y(seed);
    let width = seed[2] - seed[0];
    let height = seed[3] - seed[1];
    if width < 4. || height < 4. { return None; }
    let bodies: Vec<_> = boxes.iter().copied().filter(|b| {
        b[0] < x && x < b[2] && b[2] - b[0] > width * if numbered { 1.2 } else { 2.5 }
            && b[2] - b[0] > 1.5 * (b[3] - b[1])
    }).collect();
    if bodies.iter().any(|b| b[1] <= y && y <= b[3]) { return None; }
    for sign in [1., -1.] {
        let mut rows: Vec<_> = bodies.iter().filter(|b| (centre_y(**b) - y) * sign > 0.).collect();
        rows.sort_by(|a,b| ((centre_y(**a)-y).abs()).total_cmp(&(centre_y(**b)-y).abs()));
        let [a,b,c,..] = rows.as_slice() else { continue };
        let pitch = (centre_y(**c) - y).abs() / 3.;
        if pitch < 1.6 * height || pitch > 6. * height { continue; }
        if [*a,*b,*c].iter().enumerate().any(|(i,r)| {
            ((centre_y(**r) - y) * sign - (i + 1) as f32 * pitch).abs() > 0.23 * pitch
        }) { continue; }
        // A substantial central body needs stronger evidence. Require a
        // distinct compact numeral at the writing side of each supporting
        // row and a common label track across those independent observations.
        if numbered {
            let mut rail = Vec::new();
            for row in [*a, *b, *c] {
                let mut adjacent = boxes.iter().filter(|m| {
                    let h = m[3] - m[1];
                    let w = m[2] - m[0];
                    (0.18*pitch..0.72*pitch).contains(&h) && w < 1.6*h
                        && (centre_y(**m) - centre_y(*row)).abs() < 0.24*pitch
                        && (0.0..pitch).contains(&(row[0] - m[2]))
                });
                if let (Some(mark), None) = (adjacent.next(), adjacent.next()) {
                    rail.push(mark[2]);
                }
            }
            if rail.len() != 3 || (rail[1] - (rail[0]+rail[2])*0.5).abs() > 0.18*pitch {
                continue;
            }
        }
        let typical = super::writing_lines::median([*a,*b,*c].iter().map(|r| r[2]-r[0]).collect());
        return Some(typical + pitch);
    }
    None
}

fn enlarge_column_fragments(
    detector: &Detector, photo: &RgbImage, primary: &mut [Quad],
    direction: crate::page_frame::Direction, boxes: &[Rect],
) -> Result<bool, String> {
    let mut changed = false;
    for (i, &seed) in boxes.iter().enumerate() {
        let compact = fragment_tile(seed, boxes, false);
        let Some(side) = compact.or_else(|| fragment_tile(seed, boxes, true)) else { continue };
        let limit = photo.width().min(photo.height()) as f32;
        if side < 32. || side * 1.4 > limit { continue; }
        let original = primary[i];
        let center = direction.to_photo(((seed[0] + seed[2]) * 0.5, centre_y(seed)));
        let candidates = |size| -> Result<Vec<Quad>, String> {
            Ok(tile_quads(detector, photo, center, size)?.into_iter().filter(|q| {
                let r = bounds(&direction.quad_to_page(q));
                let required = if compact.is_some() {
                    r[2]-r[0] > 2. * (seed[2]-seed[0])
                } else {
                    let h = seed[3]-seed[1];
                    seed[0]-r[0] > 0.45*h && r[2]-seed[2] > 0.45*h
                };
                required
                    && original.0.iter().all(|&(x,y)| crate::split::inside(&q.0,x,y))
                    && primary.iter().enumerate().all(|(k,old)| k == i || !intersects(old,q))
            }).collect())
        };
        let first = candidates(side.round() as u32)?;
        let [proposed] = first.as_slice() else { continue };
        let second = candidates((side * 1.4).round() as u32)?;
        if let [confirm] = second.as_slice() {
            if super::same_word_extent(proposed, confirm) {
                primary[i] = *proposed;
                changed = true;
            }
        }
    }
    Ok(changed)
}

pub(super) fn finer_rows(
    detector: &Detector,
    photo: &RgbImage,
    primary: &mut Vec<Quad>,
    finer: Option<Vec<Quad>>,
) -> Result<Option<PageAxis>, String> {
    let axis = PageAxis::from_detections(primary);
    let dir = axis.direction(false);
    let rect = |q: &Quad| bounds(&dir.quad_to_page(q));
    let all: Vec<_> = primary.iter().map(rect).collect();
    let mut changed = enlarge_column_fragments(detector, photo, primary, dir, &all)?;
    let gaps = interior_gaps(&primary.iter().map(rect).collect::<Vec<_>>());
    if gaps.is_empty() {
        return Ok(changed.then_some(axis));
    }
    let candidates = match finer {
        Some(q) => q,
        None => detector.probability_map_with_limit(photo, 1280)?.quads(),
    };
    for group in gaps {
        let single_vacancy = group.all_rows_vacant && group.slots.len() == 1;
        let ink_rows = if group.all_rows_vacant {
            super::ink_rows::occupied_gap(photo, dir, group.above, group.below, &group.slots)
        } else {
            None
        };
        for (i, gap @ [_, top, _, bottom]) in group.slots.into_iter().enumerate() {
            let mut hits = candidates
                .iter()
                .filter(|q| fits_gap(&dir.quad_to_page(q), gap));
            let measured = ink_rows.as_ref().map(|rows| &rows[i]);
            let local;
            let q = match (measured, hits.next(), hits.next()) {
                (Some(q), _, _) => q,
                (None, Some(q), None) => q,
                (None, None, None) if single_vacancy => {
                    // Two occupied rows establish where to search. Reuse the
                    // same local detector as a vacancy beside a visible label.
                    let [left, _, right, _] = gap;
                    let side = ((right - left) + 2. * (bottom - top))
                        .ceil()
                        .min(photo.width().min(photo.height()) as f32)
                        as u32;
                    let center = dir.to_photo(((left + right) / 2., (top + bottom) / 2.));
                    local = tile_quads(detector, photo, center, side)?;
                    let mut candidates =
                        local.iter().filter(|q| fits_gap(&dir.quad_to_page(q), gap));
                    let Some(only) = candidates.next() else {
                        continue;
                    };
                    if candidates.next().is_some() {
                        continue;
                    }
                    only
                }
                _ => continue,
            };
            let r = rect(q);
            let in_row =
                |b: Rect| (top..bottom).contains(&centre_y(b)) && r[2].min(b[2]) > r[0].max(b[0]);
            let mut existing = primary.iter().enumerate().filter(|(_, p)| in_row(rect(p)));
            match (existing.next(), existing.next()) {
                (None, None) => primary.push(*q),
                (Some((index, p)), None) if measured.is_some() => {
                    let fragment = rect(p);
                    if fragment[2] - fragment[0] >= 0.32 * (r[2] - r[0])
                        || !p.0.iter().all(|&(x, y)| crate::split::inside(&q.0, x, y))
                    {
                        continue;
                    }
                    primary[index] = *q;
                }
                _ => continue,
            }
            changed = true;
        }
    }
    Ok(changed.then_some(axis))
}

fn tile_quads(
    detector: &Detector,
    photo: &RgbImage,
    center: (f32, f32),
    side: u32,
) -> Result<Vec<Quad>, String> {
    let x0 = (center.0 - side as f32 / 2.)
        .round()
        .clamp(0., (photo.width() - side) as f32) as u32;
    let y0 = (center.1 - side as f32 / 2.)
        .round()
        .clamp(0., (photo.height() - side) as f32) as u32;
    const SIZE: u32 = 640;
    let crop = imageops::crop_imm(photo, x0, y0, side, side);
    let tile = imageops::resize(&*crop, SIZE, SIZE, imageops::FilterType::CatmullRom);
    Ok(detector
        .probability_map(&tile)?
        .quads()
        .into_iter()
        .filter_map(|q| {
            let edges = bounds(&q);
            if edges[0]
                .min(edges[1])
                .min(SIZE as f32 - edges[2])
                .min(SIZE as f32 - edges[3])
                < 2.
            {
                return None;
            }
            Some(Quad(q.0.map(|(x, y)| {
                (
                    x0 as f32 + x * side as f32 / SIZE as f32,
                    y0 as f32 + y * side as f32 / SIZE as f32,
                )
            })))
        })
        .collect())
}

pub(super) fn detect(
    detector: &Detector,
    photo: &RgbImage,
    primary: &mut Vec<Quad>,
) -> Result<(), String> {
    let axis = PageAxis::from_detections(primary);
    let original = primary.clone();
    // A half turn changes which side of a mark holds its writing.
    for flip in [false, true] {
        let direction = axis.direction(flip);
        let projected: Vec<_> = original
            .iter()
            .map(|q| bounds(&direction.quad_to_page(q)))
            .collect();
        let marks: Vec<_> = projected
            .iter()
            .copied()
            .filter(|m| {
                let h = m[3] - m[1];
                let w = m[2] - m[0];
                h >= 6. && w >= 0.35 * h && w <= 1.7 * h
            })
            .map(|m| (m, adjacent_word(m, &projected)))
            .collect();
        for &(mark, body) in &marks {
            if body.is_some() {
                continue;
            }
            let Some((left, side)) = vacant(mark, &marks, &projected) else {
                continue;
            };
            let side = side.ceil().min(photo.width().min(photo.height()) as f32) as u32;
            if side < 32 {
                continue;
            }
            let y = centre_y(mark);
            let center = direction.to_photo((left + side as f32 / 2., y));
            let h = mark[3] - mark[1];
            let hits: Vec<_> = tile_quads(detector, photo, center, side)?
                .into_iter()
                .filter_map(|q| {
                    let b = bounds(&direction.quad_to_page(&q));
                    (b[0] >= left
                        && b[0] - left < 2.5 * h
                        && (centre_y(b) - y).abs() < 0.8 * h
                        && b[2] - b[0] > h
                        && b[3] - b[1] > 0.45 * h
                        && b[3] - b[1] < 3.5 * h
                        && primary.iter().filter(|old| intersects(old, &q)).all(|old| {
                            // A few letters in a full-image detection already
                            // occupy the row. Prefer the measured full word
                            // only when it contains that complete fragment.
                            let fragment = bounds(&direction.quad_to_page(old));
                            fragment[2] - fragment[0] < 0.5 * (b[2] - b[0])
                                && old.0.iter().all(|&(x, y)| crate::split::inside(&q.0, x, y))
                        }))
                    .then_some(q)
                })
                .collect();
            if let [q] = hits.as_slice() {
                primary.retain(|old| !intersects(old, q));
                primary.push(*q);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tilting_a_long_word_in_its_row_does_not_increase_its_thickness() {
        let word = Quad(
            [(-130., -54.), (130., -54.), (130., 54.), (-130., 54.)]
                .map(|(x, y)| crate::split::turn(x, y, 14.)),
        );
        let slot = [-110., -28., 110., 28.];
        assert!(bounds(&word)[3] - bounds(&word)[1] > 2.6 * 56.);
        assert!(fits_gap(&word, slot));
        let displaced = Quad(word.0.map(|(x, y)| (x, y + 90.)));
        assert!(!fits_gap(&displaced, slot));
    }

    #[test]
    fn finer_scale_searches_an_interior_gap_in_a_repeated_column() {
        let row = |y: f32| [30., y - 8., 82., y + 8.];
        let mut column = [20., 44., 68., 116., 140., 164.].map(row).to_vec();
        let vacancies = interior_gaps(&column);
        assert_eq!(vacancies.len(), 1);
        assert!(vacancies[0].slots[0][1] < 92. && vacancies[0].slots[0][3] > 92.);
        column.push(row(92.));
        assert!(interior_gaps(&column).is_empty());
    }

    #[test]
    fn joined_rows_support_a_missing_word_beside_repeated_numerals() {
        let mark = [10., 90., 28., 114.];
        let labels = [
            (mark, None),
            ([11., 150., 29., 174.], None),
            ([12., 210., 30., 234.], None),
        ];
        let joined = [[10., 27., 200., 59.], [10., 263., 169., 297.]];
        assert!(vacant(mark, &labels, &joined).is_some());
        assert!(vacant(mark, &labels[..1], &joined).is_none());
        assert!(vacant(mark, &labels, &[]).is_none());
    }
}
