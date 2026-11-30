//! Ruling must continue outside both sides of the measured word box.
use super::*;

/// Printed ruling can be darker than faint handwriting and can begin
/// inside a crop. Where their colours separate, remove only long thin
/// components of the *other* ink. A different-coloured letter or a small
/// mark alone cannot establish a rule. The reader still sees the photo.
pub(super) fn strip_different_ink(
    photo: &RgbImage,
    frame: Frame,
    body: Bounds,
    ink: &mut [Vec<bool>],
) -> usize {
    let h = ink.len();
    let Some(w) = ink.first().map(Vec::len) else {
        return 0;
    };
    let (ox, oy) = (w as f32 / 2., h as f32 / 2.);
    let (s, c) = frame.angle.to_radians().sin_cos();
    let colour = |x: usize, y: usize| {
        let (x, y) = (x as f32 + 0.5 - ox, y as f32 + 0.5 - oy);
        let (px, py) = (frame.cx + x * c + y * s, frame.cy - x * s + y * c);
        if px < 0. || py < 0. || px >= photo.width() as f32 || py >= photo.height() as f32 {
            return None;
        }
        let [r, g, b] = photo.get_pixel(px as u32, py as u32).0.map(i16::from);
        Some([r - g, g - b, b - r])
    };
    let mut samples: [Vec<i16>; 3] = Default::default();
    for (y, row) in ink.iter().enumerate() {
        let cy = y as f32 + 0.5 - oy;
        if cy < body.t + 0.25 * body.h() || cy > body.b - 0.25 * body.h() {
            continue;
        }
        for (x, &dark) in row.iter().enumerate() {
            let cx = x as f32 + 0.5 - ox;
            if dark && cx >= body.l && cx < body.r {
                if let Some(value) = colour(x, y) {
                    for (channel, v) in samples.iter_mut().zip(value) {
                        channel.push(v);
                    }
                }
            }
        }
    }
    if samples[0].len() < 20 {
        return 0;
    }
    let pen = samples.map(|mut channel| {
        let n = channel.len();
        channel.sort_unstable();
        let centre = channel[n / 2];
        let spread = channel[3 * n / 4] - channel[n / 4];
        (centre, (3 * spread).max(24))
    });
    let mut different = Vec::with_capacity(h);
    let mut n_different = 0;
    for (y, row) in ink.iter().enumerate() {
        let mask = row
            .iter()
            .enumerate()
            .map(|(x, &dark)| {
                dark && colour(x, y).is_some_and(|pixel| {
                    pen.iter()
                        .zip(pixel)
                        .any(|(&(centre, limit), v)| (centre - v).abs() > limit)
                })
            })
            .collect::<Vec<_>>();
        n_different += mask.iter().filter(|&&v| v).count();
        different.push(mask);
    }
    if (n_different as f32) < body.h() {
        return 0;
    }
    let components = ink_width::label_components(&different);
    let ruled: Vec<_> = components
        .bounds
        .iter()
        .enumerate()
        .map(|(id, &[l, t, r, b])| {
            let (width, height) = ((r - l) as f32, (b - t) as f32);
            if id == 0 {
                return false;
            }
            let thin = (0.09 * body.h()).max(2.);
            if width >= body.h()
                && height <= 0.18 * width
                && components.sizes[id] as f32 <= width * thin
            {
                return true;
            }
            // An adaptive threshold can break a pale notebook margin into
            // letter-height pieces. Examine the original colour on both
            // extensions before treating an isolated upright as printed ink.
            if height < 0.45 * body.h()
                || width > 0.18 * height
                || components.sizes[id] as f32 > height * thin
                || !(r as f32 <= ox + body.l || l as f32 >= ox + body.r)
            {
                return false;
            }
            let centre = |y: usize| {
                let mut xs = (l..r).filter(|&x| components.ids[y * w + x] == id);
                let first = xs.next()?;
                Some((first + xs.last().unwrap_or(first)) as f32 / 2.)
            };
            let (Some(first), Some(last)) = (centre(t), centre(b - 1)) else {
                return false;
            };
            let slope = (last - first) / (height - 1.).max(1.);
            let flank = thin.ceil() as usize + 2;
            let strength = |y: usize| {
                let x = (first + slope * (y as f32 - t as f32)).round() as isize;
                if x < flank as isize || x + flank as isize >= w as isize {
                    return false;
                }
                let x = x as usize;
                let (Some(left), Some(right)) = (colour(x - flank, y), colour(x + flank, y)) else {
                    return false;
                };
                (x.saturating_sub(2)..=(x + 2).min(w - 1)).any(|u| {
                    colour(u, y).is_some_and(|v| {
                        (0..3).any(|c| {
                            let lo = left[c].min(right[c]);
                            let hi = left[c].max(right[c]);
                            v[c] < lo - 16 || v[c] > hi + 16
                        })
                    })
                })
            };
            let reach = (body.h() * 0.5).ceil() as usize;
            t >= reach
                && b + reach <= h
                && (0..reach).filter(|&i| strength(t - 1 - i)).count() * 5 >= 4 * reach
                && (0..reach).filter(|&i| strength(b + i)).count() * 5 >= 4 * reach
        })
        .collect();
    // A pen stem divides a printed line into two colour components. The
    // second piece can be shorter than a letter at the end of the field.
    // Recognize the continuation only across an inked crossing of the same
    // band. Preserve the intervening pen pixels.
    let mut segments = ruled.clone();
    let crossing_width = (0.09 * body.h()).ceil().max(2.) as usize;
    for (id, &[l, t, r, b]) in components.bounds.iter().enumerate().skip(1) {
        if ruled[id] || r - l <= b - t || b - t > crossing_width {
            continue;
        }
        segments[id] =
            components
                .bounds
                .iter()
                .enumerate()
                .skip(1)
                .any(|(source, &[sl, st, sr, sb])| {
                    if !ruled[source] || sr - sl <= sb - st {
                        return false;
                    }
                    let (a, z) = if sr <= l {
                        (sr, l)
                    } else if r <= sl {
                        (r, sl)
                    } else {
                        return false;
                    };
                    let top = t.max(st);
                    let bottom = b.min(sb);
                    top > 0
                        && bottom < h
                        && top < bottom
                        && a < z
                        && z - a <= crossing_width
                        && (a..z).all(|x| (top..bottom).any(|y| ink[y][x]))
                        && (a..z).any(|x| ink[top - 1][x] && ink[bottom][x])
                });
    }
    // At the intersection of two inks, their mixed colour can resemble the
    // form. Preserve a short crossing where the same column has continuous
    // pen ink immediately above and below a measured horizontal rule.
    let mut removed = 0;
    let thin = (0.09 * body.h()).ceil().max(2.) as usize;
    for x in 0..w {
        let mut y = 0;
        while y < h {
            let id = components.ids[y * w + x];
            if !segments[id] {
                y += 1;
                continue;
            }
            let start = y;
            while y < h && components.ids[y * w + x] == id {
                y += 1;
            }
            let [l, t, r, b] = components.bounds[id];
            let pen_at = |row: usize| ink[row][x] && !different[row][x];
            if r - l > b - t
                && y - start <= thin
                && start >= 2
                && y + 1 < h
                && pen_at(start - 1)
                && pen_at(start - 2)
                && pen_at(y)
                && pen_at(y + 1)
            {
                continue;
            }
            for row in &mut ink[start..y] {
                row[x] = false;
            }
            removed += y - start;
        }
    }
    removed
}

pub(super) fn strip_context_rules(
    photo: &RgbImage,
    frame: Frame,
    ink: &mut [Vec<bool>],
) -> Vec<serde_json::Value> {
    let mut evidence = Vec::new();
    let (w, h) = (frame.w.round() as usize, frame.h.round() as usize);
    if w < 2 * h || h < 8 || ink.len() != h {
        return evidence;
    }
    let pad = (w as f32 * 0.12).ceil() as usize;
    let vertical = (h as f32 * 0.25).ceil() as usize;
    let expanded = Frame {
        w: (w + 2 * pad) as f32,
        h: (h + 2 * vertical) as f32,
        ..frame
    };
    let q = Quad(
        [
            (-expanded.w / 2., -expanded.h / 2.),
            (expanded.w / 2., -expanded.h / 2.),
            (expanded.w / 2., expanded.h / 2.),
            (-expanded.w / 2., expanded.h / 2.),
        ]
        .map(|(x, y)| {
            let (x, y) = turn(x, y, frame.angle);
            (frame.cx + x, frame.cy + y)
        }),
    );
    // The two paper borders are evidence too: artificial out-of-photo fill
    // must never make a candidate appear thin or locally high-contrast.
    if q.0
        .iter()
        .any(|&(x, y)| x < 0. || y < 0. || x >= photo.width() as f32 || y >= photo.height() as f32)
    {
        return evidence;
    }
    let crop = level_crop_in(photo, expanded);
    let mask = source_ink(photo, &q, expanded, &crop);
    let thickness = (h as f32 * 0.12).ceil() as usize;
    let runs = |x: usize| {
        let mut out = Vec::new();
        let mut y = 0;
        while y < mask.len() {
            if !mask[y][x] {
                y += 1;
                continue;
            }
            let start = y;
            while y < mask.len() && mask[y][x] {
                y += 1;
            }
            if start > 0 && y < mask.len() && y - start <= thickness {
                out.push((start as f32, (y - 1) as f32));
            }
        }
        out
    };
    let span = crop.width() as usize - 1;
    for (lt, lb) in runs(0) {
        for (rt, rb) in runs(span) {
            let left = (lt + lb) / 2.;
            let right = (rt + rb) / 2.;
            let slope = (right - left) / span as f32;
            if slope.abs() > 0.15 {
                continue;
            }
            let radius = ((lb - lt).max(rb - rt) / 2. + 1.).max(1.);
            // Word strokes and notebook ruling need not have the same ink
            // darkness. Fit the candidate's contrast using exactly its band
            // and paper borders, not unrelated text elsewhere in the crop.
            let bands: Vec<_> = (0..=span)
                .map(|x| {
                    let cy = left + slope * x as f32;
                    let top = (cy - radius).floor() as isize;
                    let bottom = (cy + radius).ceil() as isize;
                    (top >= 1 && bottom + 1 < mask.len() as isize).then_some((top, bottom))
                })
                .collect();
            let mut samples = Vec::new();
            for (x, band) in bands.iter().enumerate() {
                if let Some((top, bottom)) = band {
                    for y in top - 1..=bottom + 1 {
                        samples.push(crop.get_pixel(x as u32, y as u32).0[0]);
                    }
                }
            }
            if samples
                .first()
                .is_none_or(|first| samples.iter().all(|p| p == first))
            {
                continue;
            }
            let histogram = GrayImage::from_raw(samples.len() as u32, 1, samples).unwrap();
            let threshold = imageproc::contrast::otsu_level(&histogram);
            // A thin band, bounded by paper above and below, must continue
            // across almost the full extended width. Crossed letter stems
            // may interrupt that evidence, but cannot supply most of it.
            let mut supported = 0;
            for x in 0..=span {
                let Some((top, bottom)) = bands[x] else {
                    continue;
                };
                let dark_at = |y| crop.get_pixel(x as u32, y as u32).0[0] <= threshold;
                let dark = (top..=bottom).any(dark_at);
                if dark && !dark_at(top - 1) && !dark_at(bottom + 1) {
                    supported += 1;
                }
            }
            if supported * 5 < (span + 1) * 4 {
                continue;
            }
            evidence.push(json!({"context_quad":q.0,"sample_size":[crop.width(),crop.height()],
                "left_y":left,"right_y":right,"radius":radius,"slope":slope,
                "contrast_region":"candidate_band_and_paper_borders","threshold":threshold,
                "supported_columns":supported,"total_columns":span+1,"minimum_support_fraction":0.8}));
            for (y, row) in ink.iter_mut().enumerate() {
                for (x, dark) in row.iter_mut().enumerate() {
                    let cy = left + slope * (x + pad) as f32;
                    // Use exactly the raster band that supplied the support
                    // above; centre-only removal leaves fractional edge tails.
                    let sample_y = (y + vertical) as f32;
                    if sample_y >= (cy - radius).floor() && sample_y <= (cy + radius).ceil() {
                        *dark = false;
                    }
                }
            }
        }
    }
    evidence
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requires_thin_continuation_beyond_both_word_edges() {
        for angle in [0., 18.] {
            for (full, faint, broken) in [
                (false, false, false),
                (true, false, false),
                (true, true, false),
                (true, true, true),
            ] {
                let mut photo = RgbImage::from_pixel(440, 300, image::Rgb([240; 3]));
                let frame = Frame {
                    cx: 220.,
                    cy: 150.,
                    w: 200.,
                    h: 60.,
                    angle,
                };
                for (x, y, p) in photo.enumerate_pixels_mut() {
                    let (x, y) = turn(x as f32 + 0.5 - frame.cx, y as f32 + 0.5 - frame.cy, -angle);
                    let stroke = (!broken || x.abs() > 35.)
                        && x.abs() < (if full { 150. } else { 80. })
                        && (y - 15. - 0.04 * x).abs() < 1.5;
                    let word = x.abs() < 65. && y > -20. && y < 2. && (x + 65.) % 30. < 8.;
                    if word {
                        *p = image::Rgb([20; 3]);
                    } else if stroke {
                        *p = image::Rgb(
                            [if faint {
                                if x.abs() < 90. { 180 } else { 120 }
                            } else {
                                20
                            }; 3],
                        );
                    }
                }
                let crop = level_crop_in(&photo, frame);
                let mut ink = crate::split::binarise(&crop);
                let before = ink.clone();
                let evidence = strip_context_rules(&photo, frame, &mut ink);
                if full && !broken {
                    assert!(!evidence.is_empty(), "angle={angle}, faint={faint}");
                    if faint {
                        assert!(
                            evidence
                                .iter()
                                .any(|e| e["threshold"].as_u64().unwrap() >= 180)
                        );
                    }
                    assert!(before.iter().any(|row| row[0]));
                    assert!(
                        ink.iter().all(|row| !row[0]),
                        "angle={angle}, evidence={evidence:?}, left={:?}",
                        ink.iter()
                            .enumerate()
                            .filter_map(|(y, r)| r[0].then_some(y))
                            .collect::<Vec<_>>()
                    );
                    assert!(ink.iter().flatten().any(|p| *p));
                    assert_eq!(&ink[5..30], &before[5..30]);
                } else {
                    assert!(evidence.is_empty());
                    assert_eq!(ink, before, "a word stroke is not external ruling");
                }
                let mut edge_ink = before.clone();
                assert!(
                    strip_context_rules(&photo, Frame { cx: 20., ..frame }, &mut edge_ink)
                        .is_empty()
                );
                assert_eq!(edge_ink, before, "out-of-photo fill is not paper evidence");
            }
        }
    }
}
