//! Measure the bottom edge from the photographed writing field, including the
//! dots immediately outside the crop. A partial dot at the old crop boundary
//! cannot establish its shape on its own.
use super::{Bounds, Patch, Quad, label_components, quantile};

fn density(pixel: [f32; 3]) -> f32 {
    pixel.into_iter().fold(0., f32::max)
}

fn edge_distance(a: (f32, f32), b: (f32, f32), p: (f32, f32)) -> f32 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    (dx * (p.1 - a.1) - dy * (p.0 - a.0) - 0.5 * (dx.abs() + dy.abs())) / dx.hypot(dy).max(0.001)
}

// Two adjacent dots estimate a pitch only to a fraction of a sampled pixel.
// Measure it across the observed run before matching its continuation.
fn continued_sites(
    dots: &[(f32, f32, usize)],
    group: &[(usize, usize, usize)],
    pitch: f32,
    radius: usize,
    bounds: (usize, usize),
) -> Vec<(usize, usize, usize)> {
    let same_site = |x: f32, y: f32, u, v| x.floor() as usize == u && y.floor() as usize == v;
    let observed: Vec<_> = dots
        .iter()
        .filter(|&&(x, y, _)| group.iter().any(|&(u, v, _)| same_site(x, y, u, v)))
        .collect();
    if observed.len() < 6 {
        return Vec::new();
    }
    let origin = observed[0].0;
    let slot = |x: f32| ((x - origin) / pitch).round();
    let count = observed.len() as f32;
    let (sk, sx, sy) = observed.iter().fold((0., 0., 0.), |(k, x, y), dot| {
        (k + slot(dot.0), x + dot.0, y + dot.1)
    });
    let (k0, x0, y0) = (sk / count, sx / count, sy / count);
    let (var, dx, dy) = observed.iter().fold((0., 0., 0.), |(v, x, y), dot| {
        let k = slot(dot.0) - k0;
        (v + k * k, x + k * (dot.0 - x0), y + k * (dot.1 - y0))
    });
    if var < 1. {
        return Vec::new();
    }
    let (px, py) = (dx / var, dy / var);
    let tolerance = (0.15 * px).max(1.4);
    let distance = |x: f32, y: f32, k: f32| (x - x0 - (k - k0) * px).hypot(y - y0 - (k - k0) * py);
    if observed
        .iter()
        .any(|dot| distance(dot.0, dot.1, slot(dot.0)) >= tolerance)
    {
        return Vec::new();
    }
    let mut remaining = Vec::new();
    for &(x, y, size) in dots {
        let k = ((x - x0) / px + k0).round();
        let (u, v) = (x.floor() as usize, y.floor() as usize);
        if distance(x, y, k) < tolerance
            && u >= radius
            && v >= radius
            && u + radius < bounds.0
            && v + radius < bounds.1
            && !observed.iter().any(|dot| slot(dot.0) == k)
        {
            remaining.push((k as i32, (u, v, size)));
        }
    }
    remaining
        .iter()
        .filter(|(k, _)| remaining.iter().filter(|(other, _)| other == k).count() == 1)
        .map(|&(_, site)| site)
        .collect()
}

/// A shifted dot can leave a dark crescent after the aligned template is
/// removed. Compare the *whole* isolated mark with nearby sites on the rule.
/// When handwriting joins the dot its component extends beyond the dot patch.
fn mark_isolated_dots(
    p: &Patch,
    level: &[f32],
    low: f32,
    radius: usize,
    dots: &[(f32, f32, usize)],
    sites: &[(usize, usize, usize)],
    pitch: f32,
    print: &mut [bool],
) {
    let weak: Vec<_> = level
        .chunks_exact(p.w)
        .map(|row| row.iter().map(|&v| v >= low).collect())
        .collect();
    let components = label_components(&weak);
    let count = sites.len() as f32;
    let mx = sites.iter().map(|s| s.0 as f32).sum::<f32>() / count;
    let my = sites.iter().map(|s| s.1 as f32).sum::<f32>() / count;
    let (xx, xy) = sites.iter().fold((0., 0.), |(xx, xy), &(x, y, _)| {
        let dx = x as f32 - mx;
        (xx + dx * dx, xy + dx * (y as f32 - my))
    });
    let sy = xy / xx.max(1.);
    let step = pitch / 1f32.hypot(sy);
    struct Mark {
        id: usize,
        x: f32,
        y: f32,
        w: usize,
        h: usize,
        area: usize,
        mass: f32,
        colour: [f32; 3],
        observed: bool,
    }
    let mut marks = Vec::new();
    for &(cx, cy, _) in dots {
        let (u, v) = (cx.floor() as usize, cy.floor() as usize);
        if u < radius || v < radius || u + radius >= p.w || v + radius >= p.h {
            continue;
        }
        let id = components.ids[v * p.w + u];
        if id == 0 {
            continue;
        }
        let [l, t, r, b] = components.bounds[id];
        if (r - l).max(b - t) > 2 * radius {
            continue;
        }
        let observed = sites.iter().any(|&(x, y, _)| (x, y) == (u, v));
        if !observed {
            let near = |k: f32| {
                sites.iter().any(|&(x, y, _)| {
                    (x as f32 + 0.5 - cx - k * step).hypot(y as f32 + 0.5 - cy - k * step * sy)
                        < (0.16 * pitch).max(1.55)
                })
            };
            if !(near(-1.) && (near(-2.) || near(1.)) || near(1.) && near(2.)) {
                continue;
            }
        }
        let (mut sumx, mut sumy, mut mass, mut colour) = (0., 0., 0., [0.; 3]);
        for y in t..b {
            for x in l..r {
                let i = y * p.w + x;
                if components.ids[i] == id {
                    sumx += x as f32 + 0.5;
                    sumy += y as f32 + 0.5;
                    mass += level[i];
                    for (sum, value) in colour.iter_mut().zip(p.ink[i]) {
                        *sum += value;
                    }
                }
            }
        }
        let area = components.sizes[id];
        let (x, y) = (sumx / area as f32, sumy / area as f32);
        if (cx - x).abs().max((cy - y).abs()) <= 1.2 {
            marks.push(Mark {
                id,
                x,
                y,
                w: r - l,
                h: b - t,
                area,
                mass,
                colour: super::unit(colour),
                observed,
            });
        }
    }
    for m in &marks {
        let mut peers: Vec<_> = marks
            .iter()
            .filter(|s| s.observed && s.id != m.id)
            .collect();
        if peers.len() < 4 {
            continue;
        }
        peers.sort_by(|a, b| {
            (m.x - a.x)
                .hypot(m.y - a.y)
                .total_cmp(&(m.x - b.x).hypot(m.y - b.y))
        });
        let matches = peers
            .into_iter()
            .take(12)
            .filter(|s| {
                m.w.abs_diff(s.w) <= 1
                    && m.h.abs_diff(s.h) <= 1
                    && m.area.abs_diff(s.area) as f32 <= (0.30 * s.area as f32).max(2.)
                    && (m.mass - s.mass).abs() < 0.27 * s.mass
                    && super::norm(std::array::from_fn(|k| m.colour[k] - s.colour[k])) < 0.11
            })
            .take(3)
            .count();
        if matches == 3 {
            let [l, t, r, b] = components.bounds[m.id];
            for y in t..b {
                for x in l..r {
                    let i = y * p.w + x;
                    print[i] |= components.ids[i] == m.id;
                }
            }
        }
    }
}

/// Where pen and print have different colours, measure the pen signal
/// perpendicular to the colour of the exposed printed field. This also
/// works at the boundary where a pen stroke and a printed dot touch.
fn separate_pen_at_dots(
    patch: &Patch,
    level: &[f32],
    sites: &[(usize, usize, usize)],
    dots: &[(f32, f32, usize)],
    pitch: f32,
    cutoff: f32,
    print: &mut [bool],
) {
    let bounds = Bounds::of(&patch.q);
    let exposed: Vec<_> = sites
        .iter()
        .copied()
        .filter(|&(x, _, size)| {
            x as f32 + (size as f32) < bounds.l || x as f32 - (size as f32) > bounds.r
        })
        .collect();
    if exposed.len() < 4 {
        return;
    }
    let pigment = super::colour_middle(
        &exposed
            .iter()
            .map(|&(x, y, _)| patch.ink[y * patch.w + x])
            .collect::<Vec<_>>(),
    );
    let projection = super::dot(pigment, patch.pen);
    let axis = std::array::from_fn(|i| patch.pen[i] - projection * pigment[i]);
    if super::norm(axis) < 0.15 {
        return;
    }
    let axis = super::unit(axis);
    let signal = |i: usize| super::dot(patch.ink[i], axis);
    let mut paper = Vec::new();
    let mut dots_signal = Vec::new();
    let mut print_errors = Vec::new();
    for &(x, y, size) in &exposed {
        let radius = size.div_ceil(2);
        let surround = radius + 2;
        for v in y.saturating_sub(surround)..=(y + surround).min(patch.h - 1) {
            for u in x.saturating_sub(surround)..=(x + surround).min(patch.w - 1) {
                let i = v * patch.w + u;
                let distance = x.abs_diff(u).max(y.abs_diff(v));
                if distance == surround {
                    paper.push(signal(i));
                } else if distance <= radius && level[i] >= cutoff {
                    dots_signal.push(signal(i));
                    print_errors.push(super::residual(
                        patch.ink[i],
                        pigment,
                        super::dot(patch.ink[i], pigment),
                    ));
                }
            }
        }
    }
    let grain = quantile(paper, 97).max(4.);
    let print_error = grain + quantile(print_errors, 97);
    let typical = quantile(
        level
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| patch.inside[i].then_some(v))
            .collect(),
        92,
    );
    let dark: Vec<_> = level
        .iter()
        .enumerate()
        .filter(|&(i, &v)| patch.inside[i] && v >= typical.max(cutoff))
        .map(|(i, _)| signal(i))
        .collect();
    if dark.len() < 20 {
        return;
    }
    let core = (grain + 4.)
        .max(quantile(dots_signal, 96) + 2.)
        .max(0.22 * quantile(dark.clone(), 50));
    if quantile(dark, 5) < 2. * core {
        return;
    }
    // Include runs whose spacing gradually changes along the form. Require
    // independent observed dots beside a site before using it as a print sample.
    let spacing = |dx: f32, dy: f32| {
        dx.abs() >= 0.65 * pitch && dx.abs() <= 1.4 * pitch && dy.abs() <= 2. + 0.15 * dx.abs()
    };
    let origin = *exposed.iter().min_by_key(|site| site.0).unwrap();
    let last = *exposed.iter().max_by_key(|site| site.0).unwrap();
    let slope = if origin.0 != last.0 {
        (last.1 as f32 - origin.1 as f32) / (last.0 as f32 - origin.0 as f32)
    } else {
        return;
    };
    let diameter = quantile(exposed.iter().map(|s| s.2 as f32).collect(), 50);
    for &(cx, cy, size) in dots {
        if ((cy - origin.1 as f32) - (cx - origin.0 as f32) * slope).abs()
            > 3f32.max(0.09 * patch.height)
            || (size as f32) > 1.75 * diameter
            || (size as f32) < 0.45 * diameter
        {
            continue;
        }
        let adjacent = dots
            .iter()
            .filter(|&&(x, y, _)| spacing(x - cx, y - cy - (x - cx) * slope))
            .count();
        if adjacent < 2
            && !sites
                .iter()
                .any(|&(x, y, _)| x == cx as usize && y == cy as usize)
        {
            continue;
        }
        let radius = (size as f32 / 2.).ceil() as usize + 2;
        let (x, y) = (cx as usize, cy as usize);
        for v in y.saturating_sub(radius)..=(y + radius).min(patch.h - 1) {
            for u in x.saturating_sub(radius)..=(x + radius).min(patch.w - 1) {
                let i = v * patch.w + u;
                if level[i] >= cutoff
                    && (x.abs_diff(u).max(y.abs_diff(v)) + 1 >= radius
                        || super::residual(
                            patch.ink[i],
                            pigment,
                            super::dot(patch.ink[i], pigment),
                        ) > print_error)
                {
                    continue;
                }
                if signal(i) >= grain
                    && (v.saturating_sub(2)..=(v + 2).min(patch.h - 1)).any(|yy| {
                        (u.saturating_sub(2)..=(u + 2).min(patch.w - 1))
                            .any(|xx| signal(yy * patch.w + xx) >= core)
                    })
                {
                    print[i] = false;
                } else {
                    print[i] = true;
                }
            }
        }
    }
}

pub(super) fn trim(p: &Patch) -> Option<Quad> {
    let b = Bounds::of(&p.q);
    let left = &p.q.0[3];
    let right = &p.q.0[2];
    if right.0 - left.0 < 1.2 * b.h() {
        return None;
    }
    let slope = (right.1 - left.1) / (right.0 - left.0);
    let level: Vec<_> = p.ink.iter().copied().map(density).collect();
    let near_line = |x: f32, y: f32| (y - left.1 - (x - left.0) * slope).abs() < 0.40 * p.height;
    let mut strip = Vec::new();
    for (i, &v) in level.iter().enumerate() {
        if near_line((i % p.w) as f32 + 0.5, (i / p.w) as f32 + 0.5) {
            strip.push(v.round().clamp(0., 255.) as u8);
        }
    }
    if strip.len() < 100 {
        return None;
    }
    let n = strip.len() as u32;
    let sample = image::GrayImage::from_raw(n, 1, strip)?;
    let split = imageproc::contrast::otsu_level(&sample) as f32;
    let cutoff = (0.72 * split).max(24.);
    let mask = level
        .chunks_exact(p.w)
        .enumerate()
        .map(|(y, row)| {
            row.iter()
                .enumerate()
                .map(|(x, &v)| v >= cutoff && near_line(x as f32 + 0.5, y as f32 + 0.5))
                .collect()
        })
        .collect::<Vec<_>>();
    let parts = label_components(&mask);
    let mut dots = Vec::new();
    for (id, &[l, t, r, b]) in parts.bounds.iter().enumerate().skip(1) {
        let (w, h) = (r - l, b - t);
        if parts.sizes[id] >= 2
            && w.max(h) as f32 <= 0.20 * p.height
            && w.max(h) <= 2 * w.min(h)
            && 2 * parts.sizes[id] >= w * h
        {
            dots.push(((l + r) as f32 * 0.5, (t + b) as f32 * 0.5, w.max(h)));
        }
    }
    if !(6..=180).contains(&dots.len()) {
        return None;
    }
    dots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut group = Vec::new();
    let mut group_pitch = 0.;
    for (j, &(x, y, size)) in dots.iter().enumerate() {
        for &(u, v, _) in dots.iter().skip(j + 1).take(4) {
            let pitch = u - x;
            let dy = v - y;
            if pitch < (size as f32 * 1.2).max(2.4)
                || pitch > (0.44 * p.height).min(9. * size as f32)
                || (dy - slope * pitch).abs() > 0.38 * pitch
            {
                continue;
            }
            let mut sites = Vec::new();
            let mut prev = None;
            for &(xx, yy, ss) in &dots {
                let k = ((xx - x) / pitch).round() as i32;
                if (xx - x - k as f32 * pitch).hypot(yy - y - k as f32 * dy)
                    < (0.15 * pitch).max(1.4)
                {
                    if prev == Some(k) {
                        sites.clear();
                        break;
                    }
                    sites.push((xx.floor() as usize, yy.floor() as usize, ss));
                    prev = Some(k);
                }
            }
            if sites.len() > group.len()
                && sites[sites.len() - 1].0.abs_diff(sites[0].0) as f32 >= 0.55 * b.w()
            {
                group = sites;
                group_pitch = pitch;
            }
        }
    }
    if group.len() < 6 {
        return None;
    }
    let radius =
        (quantile(group.iter().map(|x| x.2 as f32).collect(), 50) * 0.5).ceil() as usize + 2;
    group.retain(|&(x, y, _)| x >= radius && x + radius < p.w && y >= radius && y + radius < p.h);
    if group.len() < 6 {
        return None;
    }
    // Compare aligned source neighbourhoods. Use spread across the measured
    // dots to allow for paper texture, optical blur and raster sampling.
    let width = 2 * radius + 1;
    let mut typical = vec![[0.; 3]; width * width];
    let mut spread = typical.clone();
    let mut paper = Vec::new();
    for y in 0..width {
        for x in 0..width {
            let k = y * width + x;
            for c in 0..3 {
                let values = group
                    .iter()
                    .map(|&(u, v, _)| p.ink[(v + y - radius) * p.w + u + x - radius][c])
                    .collect::<Vec<_>>();
                let middle = quantile(values.clone(), 50);
                typical[k][c] = middle;
                spread[k][c] = quantile(values.iter().map(|&v| (v - middle).abs()).collect(), 85);
            }
            if x == 0 || y == 0 || x + 1 == width || y + 1 == width {
                for &(u, v, _) in &group {
                    paper.push(level[(v + y - radius) * p.w + u + x - radius]);
                }
            }
        }
    }
    let peak = typical.iter().copied().map(density).fold(0., f32::max);
    let noise = quantile(paper.clone(), 90).max(8.);
    if peak < 25. || noise > 0.36 * peak {
        return None;
    }
    let mut print = vec![false; level.len()];
    let continued = continued_sites(&dots, &group, group_pitch, radius, (p.w, p.h));
    for &(u, v, _) in group.iter().chain(&continued) {
        let mut residual = vec![false; width * width];
        for k in 0..residual.len() {
            let i = (v + k / width - radius) * p.w + u + k % width - radius;
            residual[k] = (0..3).any(|c| {
                p.ink[i][c] > typical[k][c] + noise + 1.8 * spread[k][c] + 0.14 * typical[k][c]
            });
        }
        for y in 1..width - 1 {
            for x in 1..width - 1 {
                if density(typical[y * width + x]) > noise * 0.4
                    && !(y - 1..=y + 1).any(|j| (x - 1..=x + 1).any(|i| residual[j * width + i]))
                {
                    print[(v + y - radius) * p.w + u + x - radius] = true;
                }
            }
        }
    }
    let middle = quantile(paper.clone(), 50);
    let low = (middle
        + 3. * quantile(paper.into_iter().map(|v| (v - middle).abs()).collect(), 50).max(1.))
    .max(8.);
    let mut sites = group;
    sites.extend(continued);
    mark_isolated_dots(
        p,
        &level,
        low,
        radius,
        &dots,
        &sites,
        group_pitch,
        &mut print,
    );
    separate_pen_at_dots(p, &level, &sites, &dots, group_pitch, cutoff, &mut print);
    let strong = (0.56 * split).max(low + 6.);
    let weak = level
        .chunks_exact(p.w)
        .enumerate()
        .map(|(y, row)| {
            row.iter()
                .enumerate()
                .map(|(x, &v)| v >= low && !print[y * p.w + x])
                .collect()
        })
        .collect::<Vec<_>>();
    let marks = label_components(&weak);
    let mut cores = vec![0; marks.sizes.len()];
    for (i, &id) in marks.ids.iter().enumerate() {
        if id != 0 && level[i] >= strong {
            cores[id] += 1;
        }
    }
    let mut ink = Vec::new();
    let mut dots_in_box = Vec::new();
    let mut outside_ink = Vec::new();
    let pivot_room = (0.12 * p.height).min(6.);

    for (i, &id) in marks.ids.iter().enumerate() {
        let xy = ((i % p.w) as f32 + 0.5, (i / p.w) as f32 + 0.5);
        if !p.inside[i] {
            if level[i] >= low
                && near_line(xy.0, xy.1)
                && edge_distance(*right, *left, xy) >= -pivot_room - 2.
            {
                outside_ink.push(xy);
            }
            continue;
        }
        if print[i] && level[i] >= cutoff {
            dots_in_box.push(xy);
        }
        if id == 0 {
            continue;
        }
        let [l, t, r, b] = marks.bounds[id];
        if cores[id] >= 2
            || (marks.sizes[id] >= 3.max((0.0008 * p.height * p.height) as usize)
                && (r - l).max(b - t) as f32 > (0.065 * p.height).max(4.))
        {
            let distance = edge_distance(*right, *left, xy);
            if distance < 0.45 * p.height + 4. {
                ink.push((xy, distance.min(1.25)));
            }
        }
    }
    if ink.len() < 3 || dots_in_box.is_empty() {
        return None;
    }
    let move_corner = |i: usize, dist: f32| {
        let (x, y) = p.q.0[i];
        let (u, v) = p.q.0[3 - i];
        let len = (u - x).hypot(v - y).max(1.);
        (x + dist * (u - x) / len, y + dist * (v - y) / len)
    };
    let mut best = None;
    let mut gain = 1.5;
    // If a descender touches the old edge between its corners, an inward
    // move at either end alone will cut it. Permit a pivot about that stroke
    // only where the outward-moving corner stays on observed bare paper.
    for step in -8..40 {
        let l = if step < 0 {
            pivot_room * step as f32 / 8.
        } else {
            0.35 * p.height * step as f32 / 39.
        };
        let a = move_corner(3, l);
        let fits = |b| {
            ink.iter()
                .all(|&(point, keep)| edge_distance(b, a, point) >= keep - 0.0001)
        };
        if !fits(move_corner(2, -pivot_room)) {
            continue;
        }
        let (mut lo, mut hi) = (-pivot_room, 0.35 * p.height);
        for _ in 0..10 {
            let mid = (hi + lo) * 0.5;
            if fits(move_corner(2, mid)) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        if l + lo > gain {
            let mut q = p.q;
            q.0[2] = move_corner(2, lo);
            q.0[3] = a;
            if l < 0. || lo < 0. {
                if [q.0[2], q.0[3]].iter().any(|&(x, y)| {
                    x < 0.5 || y < 0.5 || x > p.w as f32 - 0.5 || y > p.h as f32 - 0.5
                }) {
                    continue;
                }
                if outside_ink
                    .iter()
                    .any(|&(x, y)| crate::split::inside(&q.0, x, y))
                {
                    continue;
                }
            }
            best = Some(q);
            gain = l + lo;
        }
    }
    let fit = best?;
    let removed = dots_in_box
        .iter()
        .filter(|&&(x, y)| !crate::split::inside(&fit.0, x, y))
        .take(3)
        .count();
    if removed < 3 && gain < 0.11 * p.height {
        return None;
    }
    Some(Quad(fit.0.map(|(x, y)| (x + p.origin.0, y + p.origin.1))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page_frame::{WritingFrame, test_direction};
    use image::{Rgb, RgbImage};

    #[test]
    fn exposed_gray_dots_leave_blue_ink_in_the_word() {
        let (w, h) = (152, 40);
        let field = [100., 100., 100.];
        let blue = [195., 150., 50.];
        let mut ink = vec![[0.; 3]; w * h];
        let mut sites = Vec::new();
        for x in (8..145).step_by(8) {
            sites.push((x, 24, 3));
            for y in 23..=25 {
                for u in x - 1..=x + 1 {
                    ink[y * w + u] = field;
                }
            }
        }
        for y in 10..=25 {
            for x in 56..=64 {
                ink[y * w + x] = blue;
            }
        }
        let q = Bounds {
            l: 48.,
            t: 6.,
            r: 104.,
            b: 28.,
        }
        .quad();
        let inside = (0..w * h)
            .map(|i| crate::split::inside(&q.0, (i % w) as f32 + 0.5, (i / w) as f32 + 0.5))
            .collect();
        let mut patch = Patch {
            w,
            h,
            height: 22.,
            origin: (0., 0.),
            q,
            pixels: ink.iter().map(|v| v.map(|c| (255. - c) as u8)).collect(),
            ink,
            strength: vec![],
            inside,
            pen: super::super::unit(blue),
        };
        let mut print = vec![false; w * h];
        let dots = sites
            .iter()
            .map(|&(x, y, s)| (x as f32 + 0.5, y as f32 + 0.5, s))
            .collect::<Vec<_>>();
        let level = patch.ink.iter().copied().map(density).collect::<Vec<_>>();
        separate_pen_at_dots(&patch, &level, &sites, &dots, 8., 80., &mut print);
        assert!(print[24 * w + 80]);
        assert!(!print[24 * w + 64]);
        patch.pen = super::super::unit(field);
        print.fill(false);
        separate_pen_at_dots(&patch, &level, &sites, &dots, 8., 80., &mut print);
        assert!(!print[24 * w + 80]);
    }

    #[test]
    fn a_dot_joined_to_a_letter_cannot_match_an_isolated_print_mark() {
        let (w, h) = (118, 32);
        let mut ink = vec![[0.; 3]; w * h];
        let mut dots = Vec::new();
        let mut sites = Vec::new();
        for x in (10..109).step_by(9) {
            dots.push((x as f32 + 0.5, 20.5, 3));
            sites.push((x, 20, 3));
            for y in 19..=21 {
                for u in x - 1..=x + 1 {
                    ink[y * w + u] = [135.; 3];
                }
            }
        }
        for y in 7..19 {
            ink[y * w + 55] = [45.; 3];
        }
        let level = ink.iter().copied().map(density).collect::<Vec<_>>();
        let patch = Patch {
            w,
            h,
            height: 18.,
            origin: (0., 0.),
            q: Bounds {
                l: 8.,
                t: 5.,
                r: 109.,
                b: 23.,
            }
            .quad(),
            strength: vec![],
            inside: vec![],
            pen: [0.; 3],
            pixels: ink.iter().map(|v| v.map(|c| (255. - c) as u8)).collect(),
            ink,
        };
        let mut print = vec![false; w * h];
        mark_isolated_dots(&patch, &level, 20., 4, &dots, &sites, 9., &mut print);
        assert!(print[20 * w + 46]);
        assert!(!print[20 * w + 55]);
        assert!(!print[15 * w + 55]);
    }

    #[test]
    fn observed_pitch_extends_past_the_drift_of_a_single_dot_pair() {
        let mut dots: Vec<_> = (0..38)
            .map(|k| {
                let x = (2. * (15. + k as f32 * 7.72)).round() / 2.;
                let y = (2. * (40. + k as f32 * 0.12)).round() / 2.;
                (x, y, 3)
            })
            .collect();
        // Two plausible components at the same site cannot identify bare print.
        dots.push((dots[32].0 + 0.5, dots[32].1 + 0.5, 2));
        dots.push((dots[34].0 + 3., dots[34].1, 3));
        let group: Vec<_> = dots[..12]
            .iter()
            .map(|&(x, y, s)| (x as usize, y as usize, s))
            .collect();
        let more = continued_sites(&dots, &group, 7.5, 4, (330, 90));
        let at = |i: usize| (dots[i].0 as usize, dots[i].1 as usize, dots[i].2);
        assert!(more.contains(&at(37)));
        assert!(!more.contains(&at(32)));
        assert!(!more.contains(&at(38)));
        assert!(!more.contains(&at(39)));
    }

    #[test]
    fn surrounding_print_can_tighten_the_edge_without_cutting_a_descender() {
        let mut photo = RgbImage::from_pixel(230, 130, Rgb([235; 3]));
        for start in (24..209).step_by(9) {
            for x in start..start + 3 {
                for y in 79..82 {
                    photo.put_pixel(x, y, Rgb([91; 3]));
                }
            }
        }
        for x in (57..175).step_by(21) {
            for y in 48..74 {
                for xx in x..x + 3 {
                    photo.put_pixel(xx, y, Rgb([33, 40, 90]));
                }
            }
        }
        for y in 73..87 {
            for x in 162..165 {
                photo.put_pixel(x, y, Rgb([33, 40, 90]));
            }
        }
        let frame = WritingFrame::Page(test_direction(0.).pixel_aligned());
        let q = Bounds {
            l: 52.,
            t: 44.,
            r: 180.,
            b: 88.,
        }
        .quad();
        let patch = Patch::sample(&photo, frame, q).unwrap();
        let fit = trim(&patch).unwrap();
        assert!(fit.0[3].1 < 84.);
        assert!(crate::split::inside(&fit.0, 163.5, 86.5));

        // An adjacent word starts in the small wedge swept by the right
        // corner. Refit or retain the old box when that wedge contains pen.
        let mut neighbor = Vec::new();
        for y in 88..96 {
            for x in 165..180 {
                let point = (x as f32 + 0.5, y as f32 + 0.5);
                if crate::split::inside(&fit.0, point.0, point.1) {
                    neighbor.push(point);
                    photo.put_pixel(x, y, Rgb([22, 25, 46]));
                }
            }
        }
        assert!(!neighbor.is_empty());
        let patch = Patch::sample(&photo, frame, q).unwrap();
        let guarded = trim(&patch).unwrap_or(q);
        assert!(
            neighbor
                .iter()
                .all(|&(x, y)| !crate::split::inside(&guarded.0, x, y))
        );
        assert!(crate::split::inside(&guarded.0, 163.5, 86.5));
    }
}
