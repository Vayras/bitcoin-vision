//! Split a light contact between two darker letter strokes rooted in adjacent rows.
use super::{
    Bounds, Quad, WritingFrame,
    ink_width::{Components, label_components},
    stroke_box,
};
use image::{GrayImage, Luma};
use imageproc::{distance_transform::euclidean_squared_distance_transform, point::Point};

pub(super) fn recover(
    original: Quad,
    neighbours: &[&Quad],
    writing: WritingFrame,
    contrast: &[u8],
    threshold: u8,
    components: &Components,
    inside: &[bool],
    width: usize,
    point: impl Fn(usize) -> (f32, f32),
) -> Option<Quad> {
    let frame = writing.project(&original);
    let b = Bounds::of(&frame);
    let peer = neighbours
        .iter()
        .filter_map(|q| {
            let p = Bounds::of(&writing.project(q));
            let gap = p.y() - b.y();
            (gap > 0.4 * b.h()
                && gap < 2.2 * b.h()
                && b.r.min(p.r) - b.l.max(p.l) > 0.5 * b.w().min(p.w()))
            .then_some((gap, *q))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))?
        .1;
    let edge = (0..4).max_by(|&i, &j| {
        let y = |i: usize| frame.0[i].1 + frame.0[(i + 1) % 4].1;
        y(i).total_cmp(&y(j))
    })?;
    let mut counts = vec![[0usize; 3]; components.sizes.len()];
    for (i, &id) in components.ids.iter().enumerate() {
        if id == 0 {
            continue;
        }
        let (x, y) = point(i);
        let in_peer = crate::split::inside(&peer.0, x, y);
        match (inside[i], in_peer) {
            (true, false) => counts[id][0] += 1,
            (false, true) => counts[id][1] += 1,
            (true, true) => counts[id][2] += 1,
            _ => {}
        }
    }
    for (id, &[a, peer_only, shared]) in counts.iter().enumerate().skip(1) {
        let size = components.sizes[id];
        if a.min(peer_only) < 16
            || a.min(peer_only) * 5 < size
            || 5 * (a + peer_only + shared) < 4 * size
        {
            continue;
        }
        let [x0, y0, x1, y1] = components.bounds[id];
        if x0 == 0 || y0 == 0 || x1 == width || y1 == inside.len() / width {
            continue;
        }
        let w = x1 - x0;
        let h = y1 - y0;
        let index = |i: usize| (y0 + i / w) * width + x0 + i % w;
        let mut samples = Vec::with_capacity(size);
        let mut field = vec![0; w * h];
        let mut membership = vec![0; w * h];
        for i in 0..w * h {
            let j = index(i);
            if components.ids[j] != id {
                continue;
            }
            field[i] = contrast[j];
            samples.push(contrast[j]);
            let (x, y) = point(j);
            membership[i] = u8::from(inside[j]) + 2 * u8::from(crate::split::inside(&peer.0, x, y));
        }
        let rank = samples.len() * 85 / 100;
        let high = *samples.select_nth_unstable(rank).1;
        let step = (usize::from(threshold) + 10) / 20;
        for cut in (threshold..high).step_by(step.max(2)) {
            let cores = label_components(
                &field
                    .chunks_exact(w)
                    .map(|row| row.iter().map(|&c| c > cut).collect())
                    .collect::<Vec<_>>(),
            );
            let mut votes = vec![[0usize; 2]; cores.sizes.len()];
            for (&k, &which) in cores.ids.iter().zip(&membership) {
                if k != 0 && (which == 1 || which == 2) {
                    votes[k][usize::from(which - 1)] += 1;
                }
            }
            let candidate = |side: usize, total: usize| {
                let k = (1..votes.len()).max_by_key(|&k| votes[k][side])?;
                let count: usize = votes[k][side];
                (count * 20 >= 11 * total && count * 5 >= 4 * cores.sizes[k]).then_some(k)
            };
            let (Some(own), Some(other)) =
                (candidate(0, a + shared), candidate(1, peer_only + shared))
            else {
                continue;
            };
            if own == other {
                continue;
            }
            let distances = |k| {
                euclidean_squared_distance_transform(&GrayImage::from_fn(
                    w as u32,
                    h as u32,
                    |x, y| Luma([u8::from(cores.ids[y as usize * w + x as usize] == k)]),
                ))
                .into_raw()
            };
            let da = distances(own);
            let db = distances(other);
            let neck = (0.06 * b.h()).max(3.).powi(2) as f64;
            if !(0..w * h).any(|i| cores.ids[i] == other && da[i] <= neck) {
                break;
            }
            let mut tips = Vec::new();
            let mut core_crosses = false;
            for i in 0..w * h {
                if field[i] == 0 || da[i] >= db[i] {
                    continue;
                }
                let (x, y) = point(index(i));
                if inside[index(i)] {
                    continue;
                }
                core_crosses |= cores.ids[i] == own;
                tips.push(Point::new(x, y));
            }
            if !core_crosses {
                break;
            }
            let Some(fit) = stroke_box::extend_one_end(original, &tips, edge, 0.36 * b.h()) else {
                break;
            };
            let bounds = Bounds::of(&fit);
            let (l, t) = point(0);
            let (r, bottom) = point(inside.len() - 1);
            if bounds.l < l - 0.5
                || bounds.r > r + 0.5
                || bounds.t < t - 0.5
                || bounds.b > bottom + 0.5
            {
                break;
            }
            // Newly enclosed ink must be the recovered letter or the
            // short connection where both pen cores reach the same pixels.
            let clear = components.ids.iter().enumerate().all(|(j, &k)| {
                if inside[j] || k == 0 {
                    return true;
                }
                let (x, y) = point(j);
                if !crate::split::inside(&fit.0, x, y) {
                    return true;
                }
                if k != id {
                    return false;
                }
                let i = (j / width - y0) * w + j % width - x0;
                da[i] < db[i] || (da[i] <= neck && db[i] <= neck)
            });
            if clear && tips.iter().all(|p| crate::split::inside(&fit.0, p.x, p.y)) {
                return Some(fit);
            }
            break;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_to_a_light_join_but_does_not_split_a_solid_stroke() {
        let width = 90;
        let ours = Bounds {
            l: 8.,
            r: 80.,
            t: 6.,
            b: 34.,
        }
        .quad();
        let peer = Bounds {
            l: 8.,
            r: 80.,
            t: 36.,
            b: 68.,
        }
        .quad();
        let point = |i: usize| ((i % width) as f32 + 0.5, (i / width) as f32 + 0.5);
        let mut contrast = vec![0; 70 * width];
        for y in 9..65 {
            for x in 30..34 {
                contrast[y * width + x] = 180;
            }
        }
        let inside = (0..contrast.len())
            .map(|i| {
                let (x, y) = point(i);
                crate::split::inside(&ours.0, x, y)
            })
            .collect::<Vec<_>>();
        let mask = contrast
            .chunks_exact(width)
            .map(|row| row.iter().map(|&c| c > 45).collect())
            .collect::<Vec<_>>();
        let components = label_components(&mask);
        let try_fit = |values: &[u8]| {
            recover(
                ours,
                &[&peer],
                WritingFrame::Page(crate::page_frame::test_direction(0.)),
                values,
                60,
                &components,
                &inside,
                width,
                point,
            )
        };
        assert!(try_fit(&contrast).is_none());
        for x in 30..34 {
            contrast[39 * width + x] = 75;
        }
        let fit = try_fit(&contrast).expect("two anchored dark cores");
        assert!(crate::split::inside(&fit.0, 31.5, 38.5));
        assert!(!crate::split::inside(&fit.0, 31.5, 43.5));
    }
}
