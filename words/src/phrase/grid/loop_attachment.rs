//! Recover a clipped pen loop when its only outgoing strokes lead back to the word.
use super::{Bounds, Quad, WritingFrame, ink_width::Components, stroke_box};
use image::{GrayImage, Luma};
use imageproc::{
    contours::{BorderType, find_contours},
    point::Point,
};
use std::collections::VecDeque;

pub(super) fn recover(
    original: Quad,
    peers: &[&Quad],
    writing: WritingFrame,
    components: &Components,
    contrast: &[u8],
    threshold: u8,
    inside: &[bool],
    width: usize,
    point: impl Fn(usize) -> (f32, f32),
) -> Option<Quad> {
    let WritingFrame::Page(direction) = writing else {
        return None;
    };
    let body = Bounds::of(&writing.project(&original));
    let mut retained = vec![false; inside.len()];
    let mut shared = vec![0usize; components.sizes.len()];
    for (i, &id) in components.ids.iter().enumerate() {
        if inside[i] {
            shared[id] += 1;
        }
    }
    shared[0] = 0;
    // A tall crop can overlap three rows. A loop has to belong to the
    // immediately adjacent pair before its outgoing paths can identify a writer.
    let mut closest = [None, None];
    for &peer in peers {
        let other = Bounds::of(&writing.project(peer));
        let spacing = other.y() - body.y();
        if spacing.abs() < 0.45 * body.h().min(other.h())
            || spacing.abs() > 3. * body.h().max(other.h())
            || other.r.min(body.r) - other.l.max(body.l) < 0.4 * body.w().min(other.w())
        {
            continue;
        }
        let slot = &mut closest[usize::from(spacing > 0.)];
        if slot.is_none_or(|(_, distance): (&Quad, f32)| spacing.abs() < distance.abs()) {
            *slot = Some((peer, spacing));
        }
    }
    for (peer, spacing) in closest.into_iter().flatten() {
        let sign = spacing.signum();
        let mut overlap = vec![0usize; shared.len()];
        for (i, &id) in components.ids.iter().enumerate() {
            if !inside[i] && shared[id] >= 15 {
                let (x, y) = point(i);
                if crate::split::inside(&peer.0, x, y) {
                    overlap[id] += 1;
                }
            }
        }
        for (id, _) in overlap.iter().enumerate().filter(|(_, n)| **n >= 15) {
            let [l, t, r, b] = components.bounds[id];
            let w = r - l + 2;
            let h = b - t + 2;
            let index = |x: usize, y: usize| (t + y - 1) * width + l + x - 1;
            let mask = GrayImage::from_fn(w as u32, h as u32, |x, y| {
                let (x, y) = (x as usize, y as usize);
                Luma([u8::from(
                    x > 0 && y > 0 && x + 1 < w && y + 1 < h && components.ids[index(x, y)] == id,
                )])
            });
            for hole in find_contours::<usize>(&mask) {
                if hole.border_type != BorderType::Hole || hole.points.len() < 12 {
                    continue;
                }
                let mapped = |k: usize| {
                    let (u, v) = direction.to_page(point(index(k % w, k / w)));
                    (u, sign * (v - body.y()))
                };
                let rim: Vec<_> = hole.points.iter().map(|p| p.y * w + p.x).collect();
                let mut low = f32::INFINITY;
                let mut high = f32::NEG_INFINITY;
                let mut left = f32::INFINITY;
                let mut right = f32::NEG_INFINITY;
                for &k in &rim {
                    let (x, y) = mapped(k);
                    low = low.min(y);
                    high = high.max(y);
                    left = left.min(x);
                    right = right.max(x);
                }
                let span = high - low;
                let middle = (high + low) * 0.5;
                if span < (0.12 * body.h()).max(4.)
                    || right - left > 1.6 * span
                    || !(0.2..0.85).contains(&(middle / spacing.abs()))
                    || !rim.iter().any(|&k| !inside[index(k % w, k / w)])
                {
                    continue;
                }
                // Follow the pen outwards from the inner rim. At two distances
                // every escaping path must leave from the word-facing end.
                let near = (0.18 * span).round().max(3.) as usize;
                let far = 2 * near;
                let mut seen = vec![false; w * h];
                let mut queue = VecDeque::new();
                for &k in &rim {
                    seen[k] = true;
                    queue.push_back((k, 0usize));
                }
                let mut exits = [false; 2];
                let mut disputed = false;
                while let Some((k, depth)) = queue.pop_front() {
                    if depth == near || depth == far {
                        if mapped(k).1 > middle - 0.22 * span {
                            disputed = true;
                            break;
                        }
                        exits[usize::from(depth == far)] = true;
                    }
                    if depth == far {
                        continue;
                    }
                    for y in (k / w - 1)..=(k / w + 1) {
                        for x in (k % w - 1)..=(k % w + 1) {
                            let n = y * w + x;
                            if mask.as_raw()[n] != 0 && !seen[n] {
                                seen[n] = true;
                                queue.push_back((n, depth + 1));
                            }
                        }
                    }
                }
                if disputed || exits != [true, true] {
                    continue;
                }
                // Keep the rim and the connected route back into this word.
                // Restrict the search to the side of the loop facing its body.
                let mut part = Vec::new();
                let mut todo = VecDeque::from(rim.clone());
                seen.fill(false);
                let mut root = 0usize;
                let mut crosses_body = false;
                while let Some(k) = todo.pop_front() {
                    if seen[k] {
                        continue;
                    }
                    seen[k] = true;
                    let (x, y) = mapped(k);
                    if y < -(near as f32)
                        || y > high + near as f32
                        || y >= spacing.abs()
                        || x < left - span
                        || x > right + span
                    {
                        continue;
                    }
                    let i = index(k % w, k / w);
                    if y >= spacing.abs() - near as f32 && !inside[i] {
                        crosses_body = true;
                    }
                    root += usize::from(inside[i]);
                    part.push(i);
                    for yy in (k / w - 1)..=(k / w + 1) {
                        for xx in (k % w - 1)..=(k % w + 1) {
                            let n = yy * w + xx;
                            if !seen[n] && mask.as_raw()[n] != 0 {
                                todo.push_back(n);
                            }
                        }
                    }
                }
                if !crosses_body && root >= 15 && part.iter().any(|&i| !inside[i]) {
                    for i in part {
                        retained[i] = true;
                    }
                }
            }
        }
    }
    if !retained.iter().any(|v| *v) {
        return None;
    }
    let h = inside.len() / width;
    let mut keep = Vec::new();
    let mut foreign = Vec::new();
    for (i, &v) in contrast.iter().enumerate() {
        if v <= threshold / 3 {
            continue;
        }
        let x = i % width;
        let y = i / width;
        let p = point(i);
        let p = Point::new(p.0, p.1);
        if inside[i]
            || (y.saturating_sub(1)..=(y + 1).min(h - 1)).any(|yy| {
                (x.saturating_sub(1)..=(x + 1).min(width - 1)).any(|xx| retained[yy * width + xx])
            })
        {
            keep.push(p);
        } else if v >= threshold {
            foreign.push(p);
        }
    }
    let hull = crate::detect::convex_hull(&keep);
    // The fitting constraints enclose complete source pixels. A peer pixel
    // centre can lie beyond the hull of their centres and still be inside
    // the outline of the pen. Such a point cannot constrain a tangent.
    let corners: Vec<_> = hull
        .iter()
        .flat_map(|p| {
            [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
                .map(|(dx, dy)| Point::new(p.x + dx, p.y + dy))
        })
        .collect();
    let polygon: Vec<_> = crate::detect::convex_hull(&corners)
        .into_iter()
        .map(|p| (p.x, p.y))
        .collect();
    let avoidable: Vec<_> = foreign
        .iter()
        .copied()
        .filter(|p| !crate::split::inside(&polygon, p.x, p.y))
        .collect();
    let (l, t) = point(0);
    let (r, b) = point(inside.len() - 1);
    let field = Bounds { l, t, r, b };
    let mut fit = stroke_box::enclosing_fit(&hull, &foreign, field, Some(&avoidable))?;
    fit = stroke_box::fit_within_word_ends(fit, original, &hull, &avoidable, &foreign, field);
    stroke_box::align_corners(&mut fit, &original);
    Some(fit)
}
