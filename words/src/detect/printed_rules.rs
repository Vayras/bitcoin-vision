//! Suppress a coloured form line for detection when several long contours
//! run along the printed rules. The reader always crops the original photo.
use super::Quad;
use image::{GrayImage, Luma, RgbImage, imageops};
use imageproc::{
    filter::box_filter,
    region_labelling::{Connectivity, connected_components},
};

#[derive(Default)]
struct Samples {
    count: usize,
    lo: u32,
    hi: u32,
    sum: [f64; 4],
    color: [f32; 3],
}
struct Line {
    lo: u32,
    hi: u32,
    slope: f32,
    intercept: f32,
    color: [f32; 3],
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn extrema(q: &Quad, vertical: bool, scale: f32) -> [f32; 4] {
    let mut b = [
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    for (x, y) in q.0 {
        let (u, v) = if vertical {
            (y * scale, x * scale)
        } else {
            (x * scale, y * scale)
        };
        b = [b[0].min(u), b[1].min(v), b[2].max(u), b[3].max(v)];
    }
    b
}

pub(super) fn detection_view(photo: &RgbImage, boxes: &[Quad]) -> Option<RgbImage> {
    let scale = (1536. / photo.width().max(photo.height()) as f32).min(1.);
    let unit = photo.width().min(photo.height()) as f32 * scale / 1024.;
    let count = |vertical| {
        boxes
            .iter()
            .filter(|q| {
                let [l, t, r, b] = extrema(q, vertical, scale);
                r - l > 55. * unit && r - l > 4. * (b - t)
            })
            .count()
    };
    let (h, v) = (count(false), count(true));
    if h.max(v) < 2 {
        return None;
    }
    let vertical = v > h;
    let small = if scale == 1. {
        std::borrow::Cow::Borrowed(photo)
    } else {
        std::borrow::Cow::Owned(imageops::resize(
            photo,
            (photo.width() as f32 * scale).round().max(1.) as u32,
            (photo.height() as f32 * scale).round().max(1.) as u32,
            imageops::FilterType::Triangle,
        ))
    };
    let (w, h) = small.dimensions();
    let radius = (24. * unit).round().max(1.) as u32;
    let mean: [GrayImage; 3] = std::array::from_fn(|c| {
        box_filter(
            &GrayImage::from_fn(w, h, |x, y| Luma([small.get_pixel(x, y)[c]])),
            radius,
            radius,
        )
    });
    let contrast = |x: u32, y: u32| -> [f32; 3] {
        std::array::from_fn(|c| mean[c].get_pixel(x, y)[0] as f32 - small.get_pixel(x, y)[c] as f32)
    };
    let mask = GrayImage::from_fn(w, h, |x, y| {
        let d = contrast(x, y);
        let high = d.into_iter().fold(f32::NEG_INFINITY, f32::max);
        let low = d.into_iter().fold(f32::INFINITY, f32::min);
        Luma([if high > 24. && high - low > 16. {
            255
        } else {
            0
        }])
    });
    let ids = connected_components(&mask, Connectivity::Eight, Luma([0]));
    let mut stats = Vec::<Samples>::new();
    for (x, y, id) in ids.enumerate_pixels() {
        let id = id[0] as usize;
        if id == 0 {
            continue;
        }
        if id >= stats.len() {
            stats.resize_with(id + 1, Samples::default);
        }
        let s = &mut stats[id];
        let (u, v) = if vertical { (y, x) } else { (x, y) };
        if s.count == 0 {
            s.lo = u;
        }
        s.lo = s.lo.min(u);
        s.hi = s.hi.max(u);
        s.count += 1;
        let (u, v) = (u as f64, v as f64);
        for (sum, n) in s.sum.iter_mut().zip([u, v, u * u, u * v]) {
            *sum += n;
        }
        for (sum, n) in s.color.iter_mut().zip(contrast(x, y)) {
            *sum += n;
        }
    }
    let mut lines = Vec::new();
    for s in stats {
        let length = (s.hi - s.lo) as f32;
        if length < 55. * unit || s.count as f32 > 6. * unit * length {
            continue;
        }
        let [x, y, xx, xy] = s.sum.map(|a| a / s.count as f64);
        let slope = ((xy - x * y) / (xx - x * x)) as f32;
        if slope.abs() > 0.25 || !slope.is_finite() {
            continue;
        }
        let intercept = y as f32 - slope * x as f32;
        let color = s.color.map(|v| v / s.count as f32);
        let avg = color.iter().sum::<f32>() / 3.;
        let dir = color.map(|n| n - avg);
        let strength = dot(dir, dir).sqrt();
        if strength < 15. {
            continue;
        }
        // Sample across the line: letter strokes and textured patches do
        // not occupy a narrow band along the fitted trajectory.
        let mut supported = 0;
        let mut total = 0;
        for u in (s.lo..=s.hi).step_by(4) {
            let v = (slope * u as f32 + intercept).round() as i32;
            total += 1;
            if (-2..=2).any(|dv| {
                let v = v + dv;
                if v < 0 {
                    return false;
                }
                let (x, y) = if vertical {
                    (v as u32, u)
                } else {
                    (u, v as u32)
                };
                x < w && y < h && dot(contrast(x, y), dir) > 8. * strength
            }) {
                supported += 1;
            }
        }
        if supported * 4 >= total * 3 {
            lines.push(Line {
                lo: s.lo,
                hi: s.hi,
                slope,
                intercept,
                color: dir.map(|x| x / strength),
            });
        }
    }
    let lines: Vec<_> = lines
        .iter()
        .filter(|a| {
            lines
                .iter()
                .filter(|b| {
                    (a.slope - b.slope).abs() < 0.08
                        && (a.intercept - b.intercept).abs() > 7. * unit
                        && a.lo < b.hi
                        && b.lo < a.hi
                        && dot(a.color, b.color) > 0.93
                })
                .take(3)
                .count()
                == 3
        })
        .collect();
    let contaminated = boxes
        .iter()
        .filter(|q| {
            let [l, t, r, b] = extrema(q, vertical, scale);
            lines.iter().any(|line| {
                let y = line.slope * ((line.hi + line.lo) as f32 * 0.5) + line.intercept;
                let start = l.max(line.lo as f32).ceil() as u32;
                let end = r.min(line.hi as f32).floor() as u32;
                let length = (line.hi - line.lo) as f32;
                if y < t || y > b || end.saturating_sub(start) as f32 <= 0.8 * length {
                    return false;
                }
                // A real word can fill the width of its form field. Only
                // retry when the contour follows a long stretch of ruling
                // without any contrasting pen strokes along that stretch.
                let required = (0.5 * length).max(2. * (b - t));
                let mut empty = 0;
                let limit = if vertical { w } else { h };
                let top = t.max(0.).floor() as u32;
                let bottom = b.ceil().max(0.).min(limit as f32) as u32;
                for u in start..=end {
                    let pen = (top..bottom).any(|v| {
                        let (x, y) = if vertical { (v, u) } else { (u, v) };
                        let delta = contrast(x, y);
                        let dark = delta.into_iter().fold(f32::INFINITY, f32::min);
                        dark > 24. && dark >= 2.2 * dot(delta, line.color)
                    });
                    empty = if pen { 0 } else { empty + 1 };
                    if empty as f32 >= required {
                        return true;
                    }
                }
                false
            })
        })
        .take(2)
        .count();
    if contaminated < 2 {
        return None;
    }
    let mut out = small.clone().into_owned();
    let reach = (4. * unit).ceil() as i32;
    for line in lines {
        for u in line.lo..=line.hi {
            let center = (line.slope * u as f32 + line.intercept).round() as i32;
            let xy = |v: i32| {
                let (x, y) = if vertical {
                    (v as u32, u)
                } else {
                    (u, v as u32)
                };
                (v >= 0 && x < w && y < h).then_some((x, y))
            };
            for v in center - reach..=center + reach {
                let Some((x, y)) = xy(v) else {
                    continue;
                };
                let delta = contrast(x, y);
                let strength = dot(delta, line.color);
                if strength <= 5.
                    || delta.into_iter().fold(f32::INFINITY, f32::min) >= 2.2 * strength
                {
                    continue;
                }
                let px = out.get_pixel_mut(x, y);
                for dv in [-reach - 1, reach + 1] {
                    if let Some((sx, sy)) = xy(v + dv) {
                        for (a, b) in px.0.iter_mut().zip(small.get_pixel(sx, sy).0) {
                            *a = (*a).max(b);
                        }
                    }
                }
            }
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn repeated_form_lines_can_be_removed_without_erasing_crossing_handwriting() {
        let paper = Rgb([240, 234, 224]);
        let pen = Rgb([24, 25, 30]);
        let mut photo = RgbImage::from_pixel(420, 420, paper);
        let mut detections = Vec::new();
        for k in 0..6 {
            let y = 60 + 45 * k;
            for x in 100..340 {
                photo.put_pixel(x, y, Rgb([196, 96, 84]));
            }
            for yy in y - 12..=y + 3 {
                photo.put_pixel(140, yy, pen);
            }
            let y = y as f32;
            detections.push(Quad([
                (97., y - 17.),
                (341., y - 17.),
                (341., y + 5.),
                (97., y + 5.),
            ]));
        }
        let view = detection_view(&photo, &detections).unwrap();
        assert_eq!(view.get_pixel(210, 60), &paper);
        assert_eq!(view.get_pixel(140, 60), &pen);
        assert_ne!(photo.get_pixel(210, 60), &paper);
        assert!(detection_view(&photo, &detections[..1]).is_none());
        for k in 0..6 {
            let y = 60 + 45 * k;
            for x in (115..340).step_by(26) {
                for yy in y - 12..=y + 3 {
                    photo.put_pixel(x, yy, pen);
                }
            }
        }
        assert!(detection_view(&photo, &detections).is_none());
    }
}
