//! A detector contour can surround only the loop of a descender or ascender.
//! Leave it with its word if its ink is physically continuous into a single
//! neighbouring word body. Later stroke following measures the final outline.
use crate::detect::Quad;
use crate::layout::bounds;
use crate::page_frame::WritingFrame;
use image::{Luma, RgbImage, imageops};
use imageproc::region_labelling::{Connectivity, connected_components};

type Rect = [f32; 4];

fn near(body: Rect, part: Rect) -> bool {
    let height = body[3] - body[1];
    let width = body[2] - body[0];
    let gap = (part[1] - body[3]).max(body[1] - part[3]);
    width >= 2. * height
        && part[0] >= body[0]
        && part[2] <= body[2]
        && part[2] - part[0] <= 0.32 * width
        && part[3] - part[1] <= height
        && gap >= -0.12 * height
        && gap <= 0.5 * height
}

fn continuous(photo: &RgbImage, body: &Quad, part: &Quad) -> bool {
    let frame = crate::split::frame_of(body);
    let a = bounds(body);
    let b = bounds(part);
    let pad = frame.h.ceil().max(2.);
    let x = (a[0].min(b[0]) - pad).max(0.) as u32;
    let y = (a[1].min(b[1]) - pad).max(0.) as u32;
    let right = (a[2].max(b[2]) + pad).ceil().min(photo.width() as f32) as u32;
    let bottom = (a[3].max(b[3]) + pad).ceil().min(photo.height() as f32) as u32;
    let (w, h) = (right.saturating_sub(x), bottom.saturating_sub(y));
    if w < 3 || h < 3 || u64::from(w) * u64::from(h) > crate::read_budget::MAX_READ_PIXELS as u64 {
        return false;
    }
    let gray = imageops::grayscale(&*imageops::crop_imm(photo, x, y, w, h));
    let mut mask = imageproc::contrast::adaptive_threshold(&gray, (pad * 0.5).max(1.) as u32, 45);
    imageops::invert(&mut mask);
    let labels = connected_components(&mask, Connectivity::Eight, Luma([0]));
    let mut id = None;
    let mut pixels = 0;
    for (col, row, label) in labels.enumerate_pixels() {
        if label[0] == 0
            || !crate::split::inside(&part.0, (x + col) as f32 + 0.5, (y + row) as f32 + 0.5)
        {
            continue;
        }
        if id.is_some_and(|i| i != label[0]) {
            return false;
        }
        id = Some(label[0]);
        pixels += 1;
    }
    if pixels < 6 {
        return false;
    }
    let core_pixels = labels
        .enumerate_pixels()
        .filter(|(col, row, label)| {
            if Some(label[0]) != id {
                return false;
            }
            let (along, across) = crate::split::turn(
                (x + col) as f32 + 0.5 - frame.cx,
                (y + row) as f32 + 0.5 - frame.cy,
                -frame.angle,
            );
            along.abs() < 0.5 * frame.w && across.abs() < 0.25 * frame.h
        })
        .take(pixels / 2 + 1)
        .count();
    core_pixels > pixels / 2
}

pub(super) fn owners(
    photo: &RgbImage,
    writing: WritingFrame,
    boxes: &[Quad],
    eligible: impl Fn(usize) -> bool,
) -> Vec<Option<usize>> {
    let rects: Vec<_> = boxes.iter().map(|q| bounds(&writing.project(q))).collect();
    let mut owners = vec![None; boxes.len()];
    for (i, &part) in rects.iter().enumerate() {
        let (w, h) = (part[2] - part[0], part[3] - part[1]);
        if !eligible(i) || w < 3. || h < 3. || w > 1.7 * h || h > 2. * w {
            continue;
        }
        let mut parents = rects
            .iter()
            .enumerate()
            .filter(|(j, b)| near(**b, part) && continuous(photo, &boxes[*j], &boxes[i]));
        if let (Some((owner, _)), None) = (parents.next(), parents.next()) {
            owners[i] = Some(owner);
        }
    }
    owners
}

/// A detector can return a whole numbered word and a second contour
/// covering its first or last letters. The shorter literal and its position
/// have to agree about which end of the word owns those pixels.
pub(super) fn numbered_fragments(
    writing: WritingFrame,
    boxes: &[Quad],
    words: &[super::WordBox],
    kept: &[usize],
) -> Vec<Option<usize>> {
    let rects: Vec<_> = boxes.iter().map(|q| bounds(&writing.project(q))).collect();
    let mut parents = Vec::new();
    for (i, &index) in kept.iter().enumerate() {
        let word = &words[index];
        let Some(n @ 1..=24) = word.number else { continue };
        if !word.evidence.labels.iter().any(|l| !l.ambiguous && l.ordinal == Some(n)) {
            continue;
        }
        let Some(raw) = &word.raw else { continue };
        let text = raw.text.trim_matches(|c: char| !c.is_ascii_alphabetic());
        if text.bytes().all(|c| c.is_ascii_alphabetic()) {
            parents.push((i, text.to_ascii_lowercase()));
        }
    }
    kept.iter().enumerate().map(|(i, &index)| {
        let word = &words[index];
        if word.number.is_some() || word.geometry_owned() || word.label.is_some() {
            return None;
        }
        let part = word.raw.as_ref()?.text.trim().to_ascii_lowercase();
        if part.len() < 2 || !part.bytes().all(|c| c.is_ascii_lowercase()) {
            return None;
        }
        let [l, t, r, b] = rects[i];
        let mut matches = parents.iter().filter(|(j, whole)| {
            let [left, top, right, bottom] = rects[*j];
            let tolerance = 0.25 * (bottom - top);
            part.len() < whole.len() && r - l < right - left
                && l >= left - tolerance && r <= right + tolerance
                && b.min(bottom) - t.max(top) >= 0.75 * (b - t)
                && ((whole.starts_with(&part) && (l - left).abs() <= tolerance)
                    || (whole.ends_with(&part) && (r - right).abs() <= tolerance))
        });
        let &(owner, _) = matches.next()?;
        matches.next().is_none().then_some(owner)
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_small_word_under_a_longer_word_needs_a_continuous_stroke() {
        let q = |x, y, w, h| Quad([(x, y), (x + w, y), (x + w, y + h), (x, y + h)]);
        let body = q(15., 17., 72., 20.);
        let tail = q(44., 41., 12., 9.);
        let mut photo = RgbImage::from_pixel(100, 80, image::Rgb([235; 3]));
        for y in 22..49 {
            for x in 46..49 {
                photo.put_pixel(x, y, image::Rgb([30; 3]));
            }
        }
        assert!(continuous(&photo, &body, &tail));
        let detected = [body, tail];
        assert_eq!(
            owners(&photo, WritingFrame::Local, &detected, |_| true),
            vec![None, Some(0)]
        );
        assert_eq!(
            owners(&photo, WritingFrame::Local, &detected, |_| false),
            vec![None, None]
        );
        for x in 46..49 {
            photo.put_pixel(x, 38, image::Rgb([235; 3]));
        }
        assert!(!continuous(&photo, &body, &tail));
    }
}
