//! Reinspect a long detector contour that runs across the apparent writing
//! direction. Only a succession of independent, transverse lines can replace
//! it. All detections returned here are mapped back to the original photo.
use super::{Detector, Quad};
use crate::page_frame::PageAxis;
use crate::split::{Frame, frame_of, turn};
use image::{RgbImage, imageops};

const MODEL_SIDE: u32 = 832;

fn axial_position(parent: Frame, child: Frame) -> (f32, f32) {
    turn(child.cx - parent.cx, child.cy - parent.cy, -parent.angle)
}

#[derive(Clone, Copy)]
struct Row {
    quad: Quad,
    along: f32,
    depth: f32,
    clearance: f32,
}

fn rows_cover_parent(candidates: &mut [Row], length: f32) -> Option<Vec<Quad>> {
    // A line visible in two tiles is best measured furthest from a tile's edge.
    candidates.sort_by(|a, b| b.clearance.total_cmp(&a.clearance));
    let mut rows: Vec<Row> = Vec::new();
    for row in candidates.iter() {
        if rows
            .iter()
            .all(|r| (r.along - row.along).abs() > 0.55 * r.depth.max(row.depth))
        {
            rows.push(*row);
        }
    }
    if rows.len() < 3 {
        return None;
    }
    rows.sort_by(|a, b| a.along.total_cmp(&b.along));
    let mut gaps: Vec<_> = rows
        .windows(2)
        .map(|pair| pair[1].along - pair[0].along)
        .collect();
    gaps.sort_by(f32::total_cmp);
    let pitch = gaps[gaps.len() / 2];
    // Both ends and the interior must be explained. A few isolated words in
    // a tall piece of furniture or a page border cannot support replacement.
    if length / 2. + rows[0].along > pitch
        || length / 2. - rows.last()?.along > pitch
        || gaps.last()? > &(pitch * 1.8)
    {
        return None;
    }
    Some(rows.into_iter().map(|r| r.quad).collect())
}

fn inspect(
    detector: &Detector,
    photo: &RgbImage,
    parent: Frame,
) -> Result<Option<Vec<Quad>>, String> {
    // Tile along the suspect region. A square leaves space on both sides
    // for full words even when the contour has clipped a pen stroke.
    let side = (1.8 * parent.h).ceil().max(32.) as u32;
    let count = (parent.w / (0.65 * side as f32)).ceil() as usize;
    if count > 16 {
        return Ok(None);
    }
    let mut candidates = Vec::new();
    for i in 0..count {
        let along = parent.w * ((i as f32 + 0.5) / count as f32 - 0.5);
        let (dx, dy) = turn(along, 0., parent.angle);
        let w = side.min(photo.width());
        let h = side.min(photo.height());
        let x = (parent.cx + dx - w as f32 / 2.)
            .round()
            .clamp(0., (photo.width() - w) as f32) as u32;
        let y = (parent.cy + dy - h as f32 / 2.)
            .round()
            .clamp(0., (photo.height() - h) as f32) as u32;
        let tile = imageops::crop_imm(photo, x, y, w, h);
        let enlarged = imageops::resize(
            &*tile,
            MODEL_SIDE,
            MODEL_SIDE,
            imageops::FilterType::CatmullRom,
        );
        for q in detector.probability_map(&enlarged)?.quads() {
            let bounds = crate::layout::bounds(&q);
            let clearance = bounds[0]
                .min(bounds[1])
                .min(MODEL_SIDE as f32 - bounds[2])
                .min(MODEL_SIDE as f32 - bounds[3]);
            if clearance < 2. {
                continue;
            }
            let mapped = Quad(q.0.map(|(u, v)| {
                (
                    x as f32 + u * w as f32 / MODEL_SIDE as f32,
                    y as f32 + v * h as f32 / MODEL_SIDE as f32,
                )
            }));
            let f = frame_of(&mapped);
            let (along, across) = axial_position(parent, f);
            let transverse = (f.angle - parent.angle).to_radians().cos().abs() < 0.5;
            if transverse
                && f.w >= 1.25 * f.h
                && f.w >= 0.30 * parent.h
                && across.abs() <= parent.h * 0.5
                && along.abs() <= parent.w * 0.5
            {
                candidates.push(Row {
                    quad: mapped,
                    along,
                    depth: f.h,
                    clearance,
                });
            }
        }
    }
    Ok(rows_cover_parent(&mut candidates, parent.w))
}

/// A detector contour can cover two normally oriented words. Re-detect it
/// together with a neighbouring line so the network sees the local line
/// spacing. Require two independently measured word bodies inside the parent.
fn paired_words(
    detector: &Detector,
    photo: &RgbImage,
    parent: Frame,
    frames: &[Frame],
    across_rows: bool,
) -> Result<Option<Vec<Quad>>, String> {
    if (!across_rows && parent.w < parent.h) || parent.h < 12. {
        return Ok(None);
    }
    let mut neighbours: Vec<_> = frames
        .iter()
        .copied()
        .filter(|&f| {
            let (x, y) = axial_position(parent, f);
            f.w > 1.6 * f.h
                && x.abs() < 0.65 * parent.w
                && (0.4 * parent.h..4. * parent.h).contains(&y.abs())
                && (f.angle - parent.angle).to_radians().cos().abs() > 0.9
        })
        .collect();
    if neighbours.len() < 3 {
        return Ok(None);
    }
    neighbours.sort_by(|a, b| a.h.total_cmp(&b.h));
    let height = neighbours[neighbours.len() / 2].h;
    let mut pitch = None;
    if across_rows {
        // The longest edge of a contour enclosing two short words can run
        // down the sheet. Independently aligned neighbours supply the writing
        // direction and spacing before a higher resolution reinspection.
        let mut centres: Vec<_> = neighbours
            .iter()
            .map(|f| axial_position(parent, *f).1)
            .collect();
        centres.sort_by(f32::total_cmp);
        let mut intervals: Vec<_> = centres
            .windows(2)
            .map(|p| p[1] - p[0])
            .filter(|gap| *gap > 0.6 * height && *gap < 3. * height)
            .collect();
        if intervals.len() < 2 {
            return Ok(None);
        }
        intervals.sort_by(f32::total_cmp);
        let step = intervals[intervals.len() / 2];
        if !(1.6 * step..3.6 * step).contains(&parent.h) || parent.w < step {
            return Ok(None);
        }
        pitch = Some(step);
    } else if !(1.55 * height..3.4 * height).contains(&parent.h) {
        return Ok(None);
    }
    let neighbour = *neighbours
        .iter()
        .min_by(|a, b| {
            axial_position(parent, **a)
                .1
                .abs()
                .total_cmp(&axial_position(parent, **b).1.abs())
        })
        .unwrap();
    let y = axial_position(parent, neighbour).1;
    let top = (-parent.h / 2.).min(y - neighbour.h / 2.) - height / 2.;
    let bottom = (parent.h / 2.).max(y + neighbour.h / 2.) + height / 2.;
    let side = parent.w / 2. + height;
    let corners = [(-side, top), (side, top), (side, bottom), (-side, bottom)].map(|(x, y)| {
        let (dx, dy) = turn(x, y, parent.angle);
        (parent.cx + dx, parent.cy + dy)
    });
    let [l, t, r, b] = crate::layout::bounds(&Quad(corners));
    let x = l.floor().max(0.) as u32;
    let y = t.floor().max(0.) as u32;
    let w = (r.ceil() as u32).min(photo.width()).saturating_sub(x);
    let h = (b.ceil() as u32).min(photo.height()).saturating_sub(y);
    if w < 32 || h < 32 {
        return Ok(None);
    }
    let crop = imageops::crop_imm(photo, x, y, w, h).to_image();
    let crop = if across_rows && w.max(h) < MODEL_SIDE {
        let scale = MODEL_SIDE as f32 / w.max(h) as f32;
        imageops::resize(
            &crop,
            (scale * w as f32).round() as u32,
            (scale * h as f32).round() as u32,
            imageops::FilterType::CatmullRom,
        )
    } else {
        crop
    };
    let sx = w as f32 / crop.width() as f32;
    let sy = h as f32 / crop.height() as f32;
    let mut children = Vec::new();
    for q in detector.probability_map(&crop)?.quads() {
        let q = Quad(q.0.map(|(u, v)| (u * sx + x as f32, v * sy + y as f32)));
        let f = frame_of(&q);
        let (along, across) = axial_position(parent, f);
        if along.abs() < parent.w * 0.4
            && across.abs() < parent.h * 0.52
            && f.w > 0.42 * parent.w
            && f.w > if across_rows { 1.15 } else { 1.5 } * f.h
            && f.h > 0.4 * height
            && f.h < pitch.map_or(1.55 * height, |step| 1.4 * step)
            && (f.angle - parent.angle).to_radians().cos().abs() > 0.9
        {
            children.push((across, q));
        }
    }
    children.sort_by(|a, b| a.0.total_cmp(&b.0));
    if let [(upper, a), (lower, b)] = children.as_slice() {
        if let Some(step) = pitch {
            let adjacent = |gap: f32| (0.65 * step..1.5 * step).contains(&gap);
            if !adjacent(lower - upper)
                || !neighbours.iter().any(|f| {
                    let y = axial_position(parent, *f).1;
                    adjacent(upper - y) || adjacent(y - lower)
                })
            {
                return Ok(None);
            }
        }
        if *upper < -0.1 * parent.h && *lower > 0.1 * parent.h && (lower - upper) > 0.65 * height {
            return Ok(Some(vec![*a, *b]));
        }
    }
    Ok(None)
}

pub(super) fn separate(
    detector: &Detector,
    photo: &RgbImage,
    quads: &mut Vec<Quad>,
) -> Result<(), String> {
    let frames: Vec<_> = quads.iter().map(frame_of).collect();
    let direction = PageAxis::from_detections(quads).direction(false);
    let mut recovered = Vec::new();
    for (i, &parent) in frames.iter().enumerate() {
        let page_frame = direction.frame(&quads[i], 0.);
        let across = page_frame
            .filter(|f| f.h > f.w && (f.angle - parent.angle).to_radians().cos().abs() < 0.5);
        if let Some(pair) = paired_words(
            detector,
            photo,
            across.unwrap_or(parent),
            &frames,
            across.is_some(),
        )? {
            recovered.push((i, pair));
            continue;
        }
        if across.is_some() {
            if let Some(pair) = paired_words(detector, photo, parent, &frames, false)? {
                recovered.push((i, pair));
                continue;
            }
        }
        if parent.w < 3. * parent.h || parent.w < 0.25 * photo.width().max(photo.height()) as f32 {
            continue;
        }
        let parallel = frames
            .iter()
            .enumerate()
            .filter(|(k, f)| {
                *k != i
                    && f.w >= 1.5 * f.h
                    && (f.angle - parent.angle).to_radians().cos().abs() > 0.866
            })
            .count();
        let transverse = frames
            .iter()
            .filter(|f| f.w >= 1.5 * f.h && (f.angle - parent.angle).to_radians().cos().abs() < 0.5)
            .count();
        if parallel >= 2 && parallel >= transverse {
            continue;
        }
        if let Some(rows) = inspect(detector, photo, parent)? {
            recovered.push((i, rows));
        }
    }
    for (i, rows) in recovered.into_iter().rev() {
        quads.splice(
            i..=i,
            rows.into_iter().filter(|row| {
                let f = frame_of(row);
                !frames.iter().enumerate().any(|(k, &existing)| {
                    if k == i {
                        return false;
                    }
                    let (a, b) = axial_position(existing, f);
                    a.abs() < existing.w / 2.
                        && b.abs() < existing.h / 2.
                        && f.w <= 1.5 * existing.w
                })
            }),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinct_rows_must_span_the_detector_region() {
        fn row(y: f32, clearance: f32) -> Row {
            Row {
                quad: Quad([(0., y), (35., y), (35., y + 9.), (0., y + 9.)]),
                along: y,
                depth: 9.,
                clearance,
            }
        }
        let mut covered = [
            row(-31., 9.),
            row(-30., 20.),
            row(-10., 9.),
            row(10., 9.),
            row(30., 9.),
        ];
        let rows = rows_cover_parent(&mut covered, 80.).unwrap();
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[0], row(-30., 20.).quad);
        let mut partial = [row(10., 9.), row(20., 9.), row(30., 9.)];
        assert!(rows_cover_parent(&mut partial, 80.).is_none());
        let mut interrupted = [row(-34., 9.), row(-25., 9.), row(24., 9.), row(33., 9.)];
        assert!(rows_cover_parent(&mut interrupted, 80.).is_none());
    }
}
