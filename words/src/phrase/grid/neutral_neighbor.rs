//! Separate dark handwriting on grainy paper when the stroke entering the
//! word is independently anchored in the writing band of a neighboring row.
use super::{Bounds, Quad, ink_width, paper_margin, stroke_box};
use image::{GrayImage, RgbImage};
use imageproc::{contrast::otsu_level, point::Point};

fn quantile(samples: &mut [u8], percent: usize) -> u8 {
    let k = (samples.len() - 1) * percent / 100;
    *samples.select_nth_unstable(k).1
}

fn band(values: &mut [f32]) -> Option<(f32, f32)> {
    if values.len() < 25 {
        return None;
    }
    values.sort_unstable_by(f32::total_cmp);
    Some((
        values[values.len() * 27 / 100],
        values[values.len() * 73 / 100],
    ))
}

// A bright fibre in a paper texture can make a local maximum much lighter
// than the sheet. Measure the typical paper and its grain in overlapping tiles.
fn paper_samples(photo: &RgbImage, x: u32, y: u32, radius: i32) -> (u8, u8) {
    let mut samples = Vec::with_capacity(81);
    let step = (radius / 4).max(1) as usize;
    for dy in (-radius..=radius).step_by(step) {
        for dx in (-radius..=radius).step_by(step) {
            let xx = x.saturating_add_signed(dx).min(photo.width() - 1);
            let yy = y.saturating_add_signed(dy).min(photo.height() - 1);
            samples.push(*photo.get_pixel(xx, yy).0.iter().max().unwrap());
        }
    }
    let paper = quantile(&mut samples, 65);
    let median = quantile(&mut samples, 50);
    for s in &mut samples {
        *s = s.abs_diff(median);
    }
    (paper, quantile(&mut samples, 50))
}

// No connected pen can enter a quad without crossing its perimeter. Use a
// cheap contrast check there before allocating masks for the surrounding rows.
fn edge_has_ink(photo: &RgbImage, q: &Quad, height: f32) -> bool {
    let value = |x: f32, y: f32| {
        let rgb = photo
            .get_pixel(
                (x as u32).min(photo.width() - 1),
                (y as u32).min(photo.height() - 1),
            )
            .0;
        rgb[0].max(rgb[1]).max(rgb[2])
    };
    q.0.iter()
        .zip(q.0.iter().cycle().skip(1))
        .any(|(&(x, y), &(u, v))| {
            let len = (u - x).hypot(v - y).ceil() as usize;
            (0..len).any(|i| {
                let f = i as f32 / len as f32;
                let (px, py) = (x + f * (u - x), y + f * (v - y));
                let radius = (0.16 * height).max(3.);
                let a = value(px, py);
                [(radius, 0.), (-radius, 0.), (0., radius), (0., -radius)]
                    .iter()
                    .filter(|&&(dx, dy)| value(px + dx, py + dy).saturating_sub(a) >= 20)
                    .take(2)
                    .count()
                    == 2
            })
        })
}

pub(in crate::phrase) fn trim(photo: &RgbImage, boxes: &[Quad], index: usize) -> Option<Quad> {
    let q = boxes[index];
    let [(ax, ay), (bx, by), _, (dx, dy)] = q.0;
    let length = (bx - ax).hypot(by - ay);
    let height = ((bx - ax) * (dy - ay) - (by - ay) * (dx - ax)).abs() / length;
    if !(12. ..=320.).contains(&height) || length < height {
        return None;
    }
    let normal = ((ay - by) / length, (bx - ax) / length);
    let bounds = Bounds::of(&q);
    let pad = 0.9 * height;
    let left = (bounds.l - pad).floor().max(0.) as u32;
    let top = (bounds.t - pad).floor().max(0.) as u32;
    let right = (bounds.r + pad).ceil().min(photo.width() as f32) as u32;
    let bottom = (bounds.b + pad).ceil().min(photo.height() as f32) as u32;
    let w = right.checked_sub(left)? as usize;
    let h = bottom.checked_sub(top)? as usize;
    if w == 0 || h == 0 || w.checked_mul(h)? > crate::read_budget::MAX_READ_PIXELS as usize {
        return None;
    }
    let peers: Vec<_> = boxes
        .iter()
        .enumerate()
        .filter_map(|(j, p)| {
            let b = Bounds::of(p);
            (j != index
                && b.r >= left as f32
                && b.l < right as f32
                && b.b >= top as f32
                && b.t < bottom as f32)
                .then_some(p)
        })
        .collect();
    if peers.is_empty() || !edge_has_ink(photo, &q, height) {
        return None;
    }
    let radius = (height * 0.18).round().clamp(4., 30.) as usize;
    let cols = w.div_ceil(radius) + 1;
    let rows = h.div_ceil(radius) + 1;
    let tiles: Vec<_> = (0..cols * rows)
        .map(|i| {
            paper_samples(
                photo,
                left + (i % cols * radius) as u32,
                top + (i / cols * radius) as u32,
                radius as i32,
            )
        })
        .collect();
    let size = w * h;
    let point = |i: usize| {
        Point::new(
            left as f32 + (i % w) as f32 + 0.5,
            top as f32 + (i / w) as f32 + 0.5,
        )
    };
    let ordinate = |i| {
        let p = point(i);
        normal.0 * p.x + normal.1 * p.y
    };
    let mut membership = Vec::with_capacity(size);
    let mut strength = Vec::with_capacity(size);
    let mut grain = Vec::with_capacity(size);
    let mut samples = Vec::new();
    for i in 0..size {
        let (x, y) = (i % w, i / w);
        let p = point(i);
        let own = crate::split::inside(&q.0, p.x, p.y);
        let peer = peers
            .iter()
            .position(|b| crate::split::inside(&b.0, p.x, p.y));
        membership.push((own, peer));
        let k = x / radius + cols * (y / radius);
        let (tx, ty) = (
            (x % radius) as f32 / radius as f32,
            (y % radius) as f32 / radius as f32,
        );
        let (mut bg, mut noise) = (0., 0.);
        for (j, weight) in [
            (k, (1. - tx) * (1. - ty)),
            (k + 1, tx * (1. - ty)),
            (k + cols, (1. - tx) * ty),
            (k + cols + 1, tx * ty),
        ] {
            bg += weight * tiles[j].0 as f32;
            noise += weight * tiles[j].1 as f32;
        }
        let rgb = photo.get_pixel(left + x as u32, top + y as u32);
        let light = *rgb.0.iter().max().unwrap() as f32;
        let signal = ((bg - light) * 255. / bg.max(32.)).clamp(0., 255.) as u8;
        strength.push(signal);
        grain.push(5.2 * noise * 255. / bg.max(32.));
        if own {
            samples.push(signal);
        }
    }
    if samples.is_empty() {
        return None;
    }
    let core = otsu_level(&GrayImage::from_raw(samples.len() as u32, 1, samples)?) as f32;
    if core < 28. {
        return None;
    }
    let mut own_y = Vec::new();
    let mut peer_y = vec![Vec::new(); peers.len()];
    let mut neutral = 0;
    for (i, &(own, peer)) in membership
        .iter()
        .enumerate()
        .filter(|(i, _)| strength[*i] as f32 >= core)
    {
        match (own, peer) {
            (true, None) => {
                own_y.push(ordinate(i));
                let c = photo
                    .get_pixel(left + (i % w) as u32, top + (i / w) as u32)
                    .0;
                neutral += usize::from(c.iter().max()? - c.iter().min()? < 35);
            }
            (false, Some(j)) => peer_y[j].push(ordinate(i)),
            _ => {}
        }
    }
    if 2 * neutral < own_y.len() {
        return None;
    }
    let own_band = band(&mut own_y)?;
    let peer_bands: Vec<_> = peer_y.iter_mut().map(|ys| band(ys)).collect();
    let foreign_at = |cut: f32| {
        let labels = ink_width::label_components(
            &strength
                .chunks_exact(w)
                .map(|row| row.iter().map(|&x| x as f32 >= cut.max(16.)).collect())
                .collect::<Vec<_>>(),
        );
        let mut own_votes = vec![0; labels.sizes.len()];
        let mut other_votes = vec![0; labels.sizes.len()];
        for (i, &id) in labels.ids.iter().enumerate() {
            if id == 0 || (strength[i] as f32) < core {
                continue;
            }
            let y = ordinate(i);
            match membership[i] {
                (true, None) if y >= own_band.0 && y <= own_band.1 => own_votes[id] += 1,
                (false, Some(j)) if peer_bands[j].is_some_and(|(l, r)| y >= l && y <= r) => {
                    other_votes[id] += 1
                }
                _ => {}
            }
        }
        labels
            .ids
            .iter()
            .map(|&id| {
                id != 0
                    && own_votes[id] == 0
                    && other_votes[id] >= 12
                    && other_votes[id] * 100 >= labels.sizes[id] * 12
            })
            .collect::<Vec<_>>()
    };
    let strong = foreign_at(0.90 * core);
    if !strong.iter().zip(&membership).any(|(&f, m)| f && m.0) {
        return None;
    }
    let weak = foreign_at(0.65 * core);
    let foreign: Vec<_> = (0..size)
        .filter(|&i| strong[i] && weak[i] && membership[i].0)
        .map(point)
        .collect();
    if foreign.len() < 3 {
        return None;
    }
    let mut owner: Vec<_> = (0..size)
        .map(|i| {
            if weak[i] {
                2u8
            } else if strength[i] as f32 >= (0.65 * core).max(16.) {
                1
            } else {
                0
            }
        })
        .collect();
    for _ in 0..(height * 0.075).round().clamp(3., 9.) as usize {
        let mut next = owner.clone();
        for i in 0..size {
            if owner[i] != 0 || (strength[i] as f32) < (0.19 * core).max(9.).max(grain[i]) {
                continue;
            }
            let (x, y) = (i % w, i / w);
            let mut group = 0;
            for yy in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for &v in &owner[yy * w + x.saturating_sub(1)..=yy * w + (x + 1).min(w - 1)] {
                    if v != 0 && (group == 0 || v == 1) {
                        group = v;
                    }
                }
            }
            next[i] = group;
        }
        if next == owner {
            break;
        }
        owner = next;
    }
    let ink: Vec<_> = (0..size)
        .filter(|&i| owner[i] == 1 && membership[i].0)
        .map(point)
        .collect();
    let outside: Vec<_> = (0..size)
        .filter(|&i| !membership[i].0 && strength[i] as f32 >= (0.65 * core).max(16.))
        .map(point)
        .collect();
    let context = Bounds {
        l: left as f32,
        r: right as f32,
        t: top as f32,
        b: bottom as f32,
    };
    let boundary: Vec<_> = crate::detect::convex_hull(&ink)
        .iter()
        .map(|p| (p.x, p.y))
        .collect();
    if boundary.len() < 3 {
        return None;
    }

    // The center of a neighboring stroke can lie outside the new box
    // while the lighter edge still enters it. Fit against the entire traced
    // stroke. A pixel inside the target hull cannot be excluded by any quad.
    let traced: Vec<_> = (0..size)
        .filter(|&i| owner[i] == 2 && membership[i].0)
        .map(point)
        .collect();
    let unavoidable = traced
        .iter()
        .filter(|p| crate::split::inside(&boundary, p.x, p.y))
        .count();
    let fit =
        stroke_box::separate_neighbor(q, &ink, &traced, &outside, context, height, unavoidable)
            .or_else(|| {
                stroke_box::separate_neighbor(q, &ink, &foreign, &outside, context, height, 0)
            })?;
    // A separating side may leave its other corner far over empty paper.
    // Pivot inward only while protecting the native-pixel stroke perimeter.
    Some(paper_margin::trim_empty_corners(
        None, fit, &boundary, 2., false,
    ))
}
