//! Measure a printed line against local paper and against the word's pen.
//! A bare line may end inside the detector crop. Separate its colour and
//! density from handwriting before fitting the crop to the remaining strokes.
use super::{Bounds, Quad, WritingFrame, ink_width::label_components, paper_margin::local_paper};
use image::RgbImage;
#[path = "colour_rule.rs"]
mod colour_rule;
#[path = "detached_rule.rs"]
mod detached_rule;
#[path = "printed_dot_edge.rs"]
mod printed_dot_edge;
#[path = "ruled_descender.rs"]
mod ruled_descender;
type Colour = [f32; 3];
fn dot(a: Colour, b: Colour) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm(a: Colour) -> f32 {
    dot(a, a).sqrt()
}
fn unit(a: Colour) -> Colour {
    let n = norm(a).max(0.001);
    a.map(|x| x / n)
}
fn quantile(mut values: Vec<f32>, percent: usize) -> f32 {
    if values.is_empty() {
        return 0.;
    }
    let i = (values.len() - 1) * percent / 100;
    *values.select_nth_unstable_by(i, f32::total_cmp).1
}
fn colour_middle(samples: &[Colour]) -> Colour {
    unit(std::array::from_fn(|c| {
        quantile(samples.iter().map(|x| x[c]).collect(), 50)
    }))
}
fn residual(a: Colour, colour: Colour, level: f32) -> f32 {
    norm(std::array::from_fn(|c| a[c] - level * colour[c]))
}

struct Patch {
    w: usize,
    h: usize,
    height: f32,
    origin: (f32, f32),
    q: Quad,
    pixels: Vec<[u8; 3]>,
    ink: Vec<Colour>,
    strength: Vec<f32>,
    inside: Vec<bool>,
    pen: Colour,
}

impl Patch {
    fn sample(photo: &RgbImage, writing: WritingFrame, q: Quad) -> Option<Self> {
        Self::with_margins(photo, writing, q, 0.4, 0.)
    }

    fn with_margins(
        photo: &RgbImage,
        writing: WritingFrame,
        q: Quad,
        vertical: f32,
        min_flank: f32,
    ) -> Option<Self> {
        let page = writing.project(&q);
        let body = Bounds::of(&page);
        let height = body.h();
        if !writing.shared() || height < 12. || body.w() < height * 0.9 {
            return None;
        }
        let WritingFrame::Page(dir) = writing else {
            return None;
        };
        // Near a photo border the outer paper margin can be unavailable
        // while the complete word and a usable run of ruling remain visible.
        // Choose a sampled rectangle entirely within the original image.
        let (origin, w, h) = [1., 0.75, 0.5, 0.25, 0.].into_iter().find_map(|fraction| {
            let pad = fraction * height;
            // A word near the top or bottom can still have exposed paper on
            // both sides. Keep the side margin required by this measurement.
            let flank = (pad * 0.85).max(height * min_flank);
            let origin = ((body.l - flank).floor(), (body.t - pad * vertical).floor());
            let w = (body.r + flank - origin.0).ceil() as usize;
            let h = (body.b + pad * vertical - origin.1).ceil() as usize;
            let right = origin.0 + w as f32 - 0.5;
            let bottom = origin.1 + h as f32 - 0.5;
            let left = origin.0 + 0.5;
            let top = origin.1 + 0.5;
            [(left, top), (right, top), (right, bottom), (left, bottom)]
                .into_iter()
                .map(|corner| dir.to_photo(corner))
                .all(|(x, y)| {
                    x >= 0. && y >= 0. && x <= photo.width() as f32 && y <= photo.height() as f32
                })
                .then_some((origin, w, h))
        })?;
        let size = w.checked_mul(h)?;
        if size == 0 || size > crate::read_budget::MAX_READ_PIXELS as usize {
            return None;
        }
        let (px, py) = dir.to_photo(origin);
        let theta = (-dir.angle_degrees()).to_radians();
        let (s, c) = theta.sin_cos();
        let mut raw = Vec::with_capacity(size);
        for y in 0..h {
            let x0 = px - (y as f32 + 0.5) * s;
            let y0 = py + (y as f32 + 0.5) * c;
            for x in 0..w {
                let u = x0 + (x as f32 + 0.5) * c;
                let v = y0 + (x as f32 + 0.5) * s;
                raw.push(
                    image::imageops::sample_bilinear(
                        photo,
                        u / photo.width() as f32,
                        v / photo.height() as f32,
                    )?
                    .0,
                );
            }
        }
        let radius = (height * 0.14).round().max(3.) as usize;
        let mut ink = vec![[0.; 3]; size];
        for channel in 0..3 {
            let values = raw.iter().map(|rgb| rgb[channel]).collect::<Vec<_>>();
            let paper = local_paper(&values, w, h, radius);
            for ((pixel, bg), src) in ink.iter_mut().zip(paper).zip(values) {
                pixel[channel] = 255. * f32::from(bg.saturating_sub(src)) / f32::from(bg.max(32));
            }
        }
        let q = Quad(page.0.map(|(x, y)| (x - origin.0, y - origin.1)));
        let inside = (0..size)
            .map(|i| crate::split::inside(&q.0, (i % w) as f32 + 0.5, (i / w) as f32 + 0.5))
            .collect::<Vec<_>>();
        let strength: Vec<_> = ink.iter().copied().map(norm).collect();
        let central: Vec<_> = (0..size)
            .filter(|&i| {
                let y = (i / w) as f32 + 0.5 + origin.1;
                inside[i] && y > body.t + 0.22 * height && y < body.b - 0.22 * height
            })
            .collect();
        let threshold = quantile(central.iter().map(|&i| strength[i]).collect(), 92).max(24.);
        let dark: Vec<_> = central
            .iter()
            .filter(|&&i| strength[i] >= threshold)
            .map(|&i| unit(ink[i]))
            .collect();
        if dark.len() < 25 {
            return None;
        }
        Some(Self {
            w,
            h,
            height,
            origin,
            q,
            pixels: raw,
            ink,
            strength,
            inside,
            pen: colour_middle(&dark),
        })
    }

    // Thin peaks at opposite ends of a short horizontal interval define a
    // candidate line. Verify the intervening samples and refit their slope.
    fn peaks(&self, x: usize, flank: usize) -> Vec<usize> {
        let at = |y: usize| self.strength[y * self.w + x];
        (flank..self.h.saturating_sub(flank))
            .filter(|&y| {
                at(y) >= 25.
                    && at(y) > at(y - 1)
                    && at(y) >= at(y + 1)
                    && at(y - flank).max(at(y + flank)) < 0.38 * at(y)
            })
            .collect()
    }
    fn lines(&self) -> Vec<Rule> {
        let span = (self.height * 0.63).round() as usize;
        let step = (self.height * 0.36).round().max(2.) as usize;
        let radius = (self.height * 0.035).round().max(1.) as usize;
        let flank = radius + (self.height * 0.06).round().max(2.) as usize;
        let mut lines = Vec::new();
        for x0 in (step / 3..self.w.saturating_sub(span + 1)).step_by(step) {
            let x1 = x0 + span;
            let right = self.peaks(x1, flank);
            for y0 in self.peaks(x0, flank) {
                for &y1 in &right {
                    let slope = (y1 as f32 - y0 as f32) / span as f32;
                    if slope.abs() > 0.19 {
                        continue;
                    }
                    let mut samples = Vec::new();
                    for x in x0..=x1 {
                        let y = (y0 as f32 + slope * (x - x0) as f32).round() as usize;
                        let Some(yy) = (y.saturating_sub(radius)..=(y + radius).min(self.h - 1))
                            .max_by(|&a, &b| {
                                self.strength[a * self.w + x]
                                    .total_cmp(&self.strength[b * self.w + x])
                            })
                        else {
                            continue;
                        };
                        if yy < flank || yy + flank >= self.h {
                            continue;
                        }
                        let i = yy * self.w + x;
                        if self.strength[i] > 25.
                            && self.strength[i - flank * self.w]
                                .max(self.strength[i + flank * self.w])
                                < self.strength[i] * 0.38
                        {
                            samples.push((x, yy));
                        }
                    }
                    if samples.len() * 100 < 78 * (span + 1) {
                        continue;
                    }
                    if let Some(rule) = Rule::from_samples(self, &samples) {
                        lines.push(rule);
                    }
                }
            }
        }
        lines.sort_by(|a, b| b.separation.total_cmp(&a.separation));
        // Parallel corroboration comes from other word rows. Avoid measuring
        // the same local band multiple times as the probe slides along it.
        let mut distinct: Vec<Rule> = Vec::new();
        for line in lines {
            if !distinct.iter().any(|r| {
                (r.row(self.w / 2) - line.row(self.w / 2)).abs() < flank as f32
                    && dot(r.colour, line.colour) > 0.992
            }) {
                distinct.push(line);
                if distinct.len() == 3 {
                    break;
                }
            }
        }
        distinct
    }
    /// When several sides expose quiet paper, use that measured contrast to
    /// protect faint strokes on a plain field. Printed marks are protected
    /// along with the handwriting unless the separate rule fit identifies them.
    fn paper_corner(&self) -> Option<Quad> {
        let bounds = Bounds::of(&self.q);
        let mut flanks: [Vec<f32>; 4] = Default::default();
        for (i, &level) in self.strength.iter().enumerate().step_by(3) {
            let x = (i % self.w) as f32 + 0.5;
            let y = (i / self.w) as f32 + 0.5;
            if x >= bounds.l && x <= bounds.r {
                if y < bounds.t {
                    flanks[0].push(level);
                } else if y > bounds.b {
                    flanks[2].push(level);
                }
            } else if y >= bounds.t && y <= bounds.b {
                flanks[if x > bounds.r { 1 } else { 3 }].push(level);
            }
        }
        // A flank can cross other writing or a printed line. Estimate the
        // local paper population from its median and median absolute
        // deviation. Require three independent flanks before using it.
        let mut paper = Vec::new();
        for flank in flanks.iter().filter(|f| f.len() >= 20) {
            let middle = quantile(flank.clone(), 50);
            let spread = quantile(flank.iter().map(|x| (x - middle).abs()).collect(), 50);
            if middle < 40. && spread < 12. {
                paper.push((middle, spread));
            }
        }
        if paper.len() < 3 {
            return None;
        }
        let middle = quantile(paper.iter().map(|v| v.0).collect(), 50);
        let spread = quantile(paper.iter().map(|v| v.1).collect(), 50).max(1.);
        let threshold = middle + 2.5 * spread;
        let strong = middle + 5. * spread;
        let contrast = quantile(
            self.strength
                .iter()
                .zip(&self.inside)
                .filter_map(|(&v, &inside)| inside.then_some(v))
                .collect(),
            95,
        );
        if contrast < (strong * 3.).max(40.) {
            return None;
        }
        let mask = self
            .strength
            .chunks_exact(self.w)
            .map(|row| row.iter().map(|&v| v >= threshold).collect())
            .collect::<Vec<_>>();
        let components = label_components(&mask);
        let mut distinct = vec![false; components.sizes.len()];
        for (i, &id) in components.ids.iter().enumerate() {
            if id != 0 && self.strength[i] > strong {
                distinct[id] = true;
            }
        }
        // Preserve every detectable stroke in the incumbent box, including
        // detached marks. Include its immediate outer pixel footprint too.
        // The distant end of a line outside the crop cannot lose any more
        // pixels when we remove bare paper from the opposite corner.
        let mut support = Vec::with_capacity(2 * self.w);
        for x in 0..self.w {
            let mut ys = (0..self.h).filter(|&y| {
                let i = y * self.w + x;
                let id = components.ids[i];
                if !distinct[id] {
                    return false;
                }
                self.inside[i] || outside_distance(self.q, (x as f32 + 0.5, y as f32 + 0.5)) < 2.
            });
            if let Some(first) = ys.next() {
                for y in [first, ys.next_back().unwrap_or(first)] {
                    support.push((x as f32 + 0.5, y as f32 + 0.5));
                }
            }
        }
        if support.len() < 20 {
            return None;
        }
        let fit = super::paper_margin::trim_empty_corners(
            None,
            self.q,
            &support,
            (0.12 * self.height).max(5.),
            false,
        );
        let safe = fit == self.q
            || !support.iter().any(|&p| {
                let old = outside_distance(self.q, p);
                old > 0. && outside_distance(fit, p) > old + 0.01
            });
        let prior = if safe { fit } else { self.q };
        // Points just outside the polygon constrain the conservative pass
        // above. For the pivot use pen currently inside the crop and test the
        // added triangle separately against the full component map.
        let fit = self
            .fit_past_tip(prior, &components, &distinct)
            .unwrap_or(prior);
        if fit == self.q {
            return None;
        }
        Some(Quad(
            fit.0.map(|(x, y)| (x + self.origin.0, y + self.origin.1)),
        ))
    }

    /// A descender near one end can touch a side while the opposite corner
    /// is mostly paper. Keep the stroke fixed and let both ends of that side
    /// slide on the existing side lines. Only a small outward move at one end
    /// can pay for a substantially larger inward move at the other.
    fn fit_past_tip(
        &self,
        source: Quad,
        components: &super::ink_width::Components,
        distinct: &[bool],
    ) -> Option<Quad> {
        let mut inside_count = vec![0usize; components.sizes.len()];
        for (i, &id) in components.ids.iter().enumerate() {
            if self.inside[i] && distinct[id] {
                inside_count[id] += 1;
            }
        }
        let owned: Vec<_> = inside_count
            .iter()
            .zip(&components.sizes)
            .map(|(&count, &total)| count >= 3 && count * 3 >= total * 2)
            .collect();
        // Preserve the photographed continuation of a letter rooted in this
        // crop, and any already enclosed ink from a less certain component.
        // A stray descender grazing the old edge cannot claim the new corner.
        let mut support = Vec::with_capacity(2 * self.w);
        for x in 0..self.w {
            let mut ys = (0..self.h).filter(|&y| {
                let i = y * self.w + x;
                let id = components.ids[i];
                distinct[id] && (self.inside[i] || owned[id])
            });
            if let Some(first) = ys.next() {
                for y in [first, ys.next_back().unwrap_or(first)] {
                    support.push((x as f32 + 0.5, y as f32 + 0.5));
                }
            }
        }
        if support.len() < 20 {
            return None;
        }
        let mut candidates = Vec::new();
        let min_gain = (0.12 * self.height).max(5.);
        for edge in [0, 2] {
            let next = (edge + 1) % 4;
            let a = source.0[edge];
            let b = source.0[next];
            let length = (b.0 - a.0).hypot(b.1 - a.1);
            if length < self.height {
                continue;
            }
            let u = ((b.0 - a.0) / length, (b.1 - a.1) / length);
            let along = |p: (f32, f32)| (p.0 - a.0) * u.0 + (p.1 - a.1) * u.1;
            let depth = |p: (f32, f32)| (p.1 - a.1) * u.0 - (p.0 - a.0) * u.1;
            let limits: Vec<_> = support
                .iter()
                .map(|&p| {
                    let n = depth(p);
                    (along(p), n - n.min(2.))
                })
                .collect();
            'orientation: for step in -24..=24 {
                if step == 0 {
                    continue;
                }
                let slope = step as f32 / 40.;
                let offset = limits
                    .iter()
                    .map(|&(x, n)| n - slope * x)
                    .fold(f32::INFINITY, f32::min);
                let mut candidate = source;
                let mut advance = [0.; 2];
                for (k, (end, opposite)) in [(edge, (edge + 3) % 4), (next, (next + 1) % 4)]
                    .into_iter()
                    .enumerate()
                {
                    let start = source.0[end];
                    let far = source.0[opposite];
                    let span = depth(far) - slope * (along(far) - along(start));
                    if span <= 1. {
                        continue 'orientation;
                    }
                    let fraction = (offset + slope * along(start)) / span;
                    candidate.0[end] = (
                        start.0 + fraction * (far.0 - start.0),
                        start.1 + fraction * (far.1 - start.1),
                    );
                    advance[k] = fraction * depth(far);
                }
                let outward = -advance[0].min(advance[1]);
                let gain = advance[0] + advance[1];
                if outward <= 0.
                    || outward > self.height * 0.10
                    || gain < outward * 4.
                    || gain <= min_gain
                    || advance[0].max(advance[1]) > self.height * 0.60
                    || candidate.0.iter().any(|&(x, y)| {
                        x < 1. || y < 1. || x >= self.w as f32 - 1. || y >= self.h as f32 - 1.
                    })
                {
                    continue;
                }
                candidates.push((gain, candidate));
            }
        }
        if candidates.is_empty() {
            return None;
        }
        candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        // Validate in order. The best area reduction can encounter another
        // letter, while a shallower slope along the same edge clears it.
        let nearby = Bounds::of(&source);
        let margin = 0.15 * self.height + 3.;
        let points: Vec<_> = components
            .ids
            .iter()
            .enumerate()
            .filter_map(|(i, &id)| {
                if !distinct[id] {
                    return None;
                }
                let p = ((i % self.w) as f32 + 0.5, (i / self.w) as f32 + 0.5);
                if p.0 < nearby.l - margin
                    || p.0 > nearby.r + margin
                    || p.1 < nearby.t - margin
                    || p.1 > nearby.b + margin
                {
                    return None;
                }
                let inside = self.inside[i];
                (inside || !owned[id]).then_some((p, inside))
            })
            .collect();
        candidates.into_iter().map(|(_, q)| q).find(|q| {
            points
                .iter()
                .all(|&(p, inside)| crate::split::inside(&q.0, p.0, p.1) == inside)
        })
    }

    // A short stretch can have a pixel of quantisation error at either
    // end. Its extrapolation can miss the stripe on the other side of the
    // word. Refit the centre from exposed ink across the whole patch.
    fn field_axis(&self, line: &Rule, radius: usize, low: f32) -> Option<(f32, f32)> {
        let bounds = Bounds::of(&self.q);
        let mut ridges = Vec::new();
        let step = self.w.div_ceil(96).max(1);
        for x in (0..self.w).step_by(step) {
            let y = line.row(x).round() as isize;
            let radius = radius as isize;
            if y < radius || y + radius >= self.h as isize {
                continue;
            }
            let level = |y: isize| self.strength[y as usize * self.w + x];
            let peak = (y - radius..=y + radius).max_by(|&a, &b| level(a).total_cmp(&level(b)))?;
            if peak < radius
                || peak + radius >= self.h as isize
                || level(peak) <= low.max(25.)
                || level(peak - radius).max(level(peak + radius)) >= low
            {
                continue;
            }
            let mut mass = 0.;
            let mut moment = 0.;
            for dy in -2..=2 {
                let value = level(peak + dy);
                mass += value;
                moment += dy as f32 * value;
            }
            ridges.push((x as f32, peak as f32 + moment / mass));
        }
        let mut slopes = Vec::new();
        for (i, &(x, y)) in ridges.iter().enumerate() {
            for &(xx, yy) in &ridges[i + 1..] {
                if xx - x > bounds.w() * 0.3 {
                    slopes.push((yy - y) / (xx - x));
                }
            }
        }
        if slopes.is_empty() {
            return None;
        }
        let m = quantile(slopes, 50);
        if m.abs() > 0.19 {
            return None;
        }
        Some((
            m,
            quantile(ridges.iter().map(|&(x, y)| y - m * x).collect(), 50),
        ))
    }

    // On monochrome forms colour alone cannot distinguish the baseline
    // from pen. Compare the full stripe, including paper on both sides,
    // against independent measurements from the two halves of the word.
    fn bare_sections(&self, line: &Rule) -> Option<Vec<bool>> {
        let bounds = Bounds::of(&self.q);
        let radius = (self.height * 0.14).round().clamp(5., 16.) as usize;
        let mut halves = [Vec::new(), Vec::new()];
        let low = (line.noise * 2.).max(16.);
        let (slope, intercept) = self.field_axis(line, radius, low)?;
        let center = |x: usize| slope * x as f32 + intercept;
        let valid =
            |x| center(x) >= radius as f32 && center(x) + ((radius + 1) as f32) < self.h as f32;
        let profile = |x: usize, k: usize| -> Colour {
            let y = center(x) + k as f32 - radius as f32;
            let i = y.floor() as usize * self.w + x;
            std::array::from_fn(|c| {
                self.ink[i][c] + y.fract() * (self.ink[i + self.w][c] - self.ink[i][c])
            })
        };
        for x in (0..self.w).filter(|&x| valid(x)) {
            let xf = x as f32;
            let flank = [0, 1, 2 * radius - 1, 2 * radius]
                .into_iter()
                .all(|k| norm(profile(x, k)) < low);
            if flank && norm(profile(x, radius)) > low.max(25.) {
                halves[usize::from(xf > (bounds.l + bounds.r) * 0.5)].push(x);
            }
        }
        if halves
            .iter()
            .any(|xs| xs.len() < (0.12 * bounds.w()).max(8.) as usize)
        {
            return None;
        }
        let median = |xs: &[usize], k| -> Colour {
            std::array::from_fn(|c| quantile(xs.iter().map(|&x| profile(x, k)[c]).collect(), 50))
        };
        let shapes = halves.map(|xs| (0..=2 * radius).map(|k| median(&xs, k)).collect::<Vec<_>>());
        let distance = |a: Colour, b: Colour| norm(std::array::from_fn(|c| a[c] - b[c]));
        let paired = shapes[0].iter().copied().zip(shapes[1].iter().copied());
        let difference = paired
            .clone()
            .map(|(a, b)| distance(a, b))
            .fold(0., f32::max);
        let stripe: Vec<Colour> = paired
            .clone()
            .map(|(a, b)| std::array::from_fn(|c| (a[c] + b[c]) * 0.5))
            .collect();
        let peak = norm(stripe[radius]);
        if peak < low.max(28.) {
            return None;
        }
        let tolerance = (0.23 * peak).clamp(12., 35.).max(low);
        let agreement = (0.30 * peak).max(15.);
        // A sampled stripe can gain a shoulder pixel without moving its
        // ridge. The mean of two such profiles may occur nowhere on the
        // paper. Keep the observed profiles only if the core and exposed
        // paper agree, and the change at the shoulders has the same pigment.
        let varying_width = difference > agreement.min(2. * tolerance)
            && paired.enumerate().all(|(k, (a, b))| {
                distance(a, b) <= tolerance
                    || (1..=2).contains(&k.abs_diff(radius))
                        && norm(a).max(norm(b)) <= peak
                        && [a, b]
                            .into_iter()
                            .all(|v| norm(v) <= low || dot(unit(v), unit(stripe[radius])) > 0.992)
            });
        if difference > agreement && !varying_width {
            return None;
        }
        let active: Vec<_> = (0..stripe.len())
            .filter(|&k| norm(stripe[k]) > 0.35 * peak)
            .collect();
        if active.len() as f32 > (0.085 * self.height).max(4.) {
            return None;
        }
        let start = active.first()?.saturating_sub(2);
        let end = (active.last()? + 2).min(2 * radius);
        // Compare where ink falls across the stripe separately from its
        // darkness. A finite printed line can have a darker last column
        // with the same width, hue and location as its exposed length.
        let distribution = |section: &[Colour], integral: &mut [f32]| {
            let mut mass = 0.;
            let mut pigment = [0.; 3];
            for (i, &rgb) in section.iter().enumerate() {
                let level = norm(rgb);
                let weight = (level - low).max(0.);
                mass += weight;
                integral[i] = mass;
                if weight > 0. {
                    for c in 0..3 {
                        pigment[c] += rgb[c] * weight / level;
                    }
                }
            }
            (mass, unit(pigment))
        };
        let mut template = vec![0.; stripe.len()];
        let (mass, pigment) = distribution(&stripe, &mut template);
        if mass <= 0. {
            return None;
        }
        for value in &mut template {
            *value /= mass;
        }
        let mut observed = vec![0.; stripe.len()];
        let mut section = vec![[0.; 3]; stripe.len()];
        let mut matches = vec![false; self.w];
        let mut observed_widths = varying_width.then(|| [vec![false; self.w], vec![false; self.w]]);
        let mut continuation = matches.clone();
        let mut cap = matches.clone();
        for x in (0..self.w).filter(|&x| valid(x)) {
            for (k, rgb) in section.iter_mut().enumerate() {
                *rgb = profile(x, k);
            }
            let fits = |shape: &[Colour]| {
                section
                    .iter()
                    .zip(shape)
                    .all(|(&src, &sample)| distance(src, sample) <= tolerance)
            };
            matches[x] = fits(&stripe);
            if let Some(widths) = &mut observed_widths {
                for (columns, shape) in widths.iter_mut().zip(&shapes) {
                    columns[x] = fits(shape);
                }
            }
            let clear = norm(section[start]).max(norm(section[end])) < low;
            let (current, colour) = distribution(&section, &mut observed);
            // The integral of the difference of the normalized cumulative
            // profiles is the mean displacement of the ink in sampled pixels.
            // A crossing that thickens the line moves ink into the flanks.
            continuation[x] = clear
                && current >= 0.45 * mass
                && current <= 1.5 * mass
                && dot(colour, pigment) > 0.992
                && template
                    .iter()
                    .zip(&observed)
                    .map(|(a, b)| (a - b / current).abs())
                    .sum::<f32>()
                    <= 0.4;
            cap[x] = clear
                && (start..=end).all(|k| {
                    let src = profile(x, k);
                    (0..3).all(|c| {
                        src[c]
                            <= stripe[k.saturating_sub(1)..=(k + 1).min(2 * radius)]
                                .iter()
                                .map(|v| v[c])
                                .fold(0., f32::max)
                                + tolerance / 1.73
                    })
                });
        }
        if let Some(widths) = observed_widths {
            // The same width must form a continuous run in both clear
            // margins. Opposite halves alone cannot establish one line.
            let exposed = |columns: &[bool]| {
                columns
                    .windows(5)
                    .any(|run| run.iter().all(|&matched| matched))
            };
            let left = (bounds.l.floor() as usize).min(self.w);
            let right = (bounds.r.ceil() as usize).min(self.w);
            if widths
                .iter()
                .any(|w| exposed(&w[..left]) && exposed(&w[right..]))
            {
                for (x, matched) in matches.iter_mut().enumerate() {
                    *matched |= widths[0][x] || widths[1][x];
                }
            } else if difference > agreement {
                return None;
            }
        }
        let mut bare = vec![false; self.ink.len()];
        let mut seeds = vec![false; self.w];
        for (x, window) in matches.windows(5).enumerate() {
            seeds[x + 2] = window.iter().all(|b| *b);
        }
        if seeds.iter().filter(|&&x| x).count() < (0.25 * bounds.w()).max(16.) as usize {
            return None;
        }
        for x in 1..self.w {
            seeds[x] |= continuation[x] && seeds[x - 1];
        }
        for x in (0..self.w - 1).rev() {
            seeds[x] |= continuation[x] && seeds[x + 1];
        }
        for _ in 0..(active.len() * 3).max(8) {
            let next = (0..self.w)
                .map(|x| {
                    seeds[x] || cap[x] && (x > 0 && seeds[x - 1] || x + 1 < self.w && seeds[x + 1])
                })
                .collect();
            seeds = next;
        }
        for x in (0..self.w).filter(|&x| seeds[x]) {
            for k in start..=end {
                bare[(center(x).round() as usize + k - radius) * self.w + x] = true;
            }
        }
        Some(bare)
    }

    fn cut(&self, line: &Rule, sections: Option<Vec<bool>>) -> Option<(Quad, bool)> {
        let bare: Vec<bool> = if let Some(mask) = sections {
            mask
        } else {
            (0..self.ink.len())
                .map(|i| {
                    if ((i / self.w) as f32 - line.row(i % self.w)).abs()
                        > (0.07 * self.height).max(2.)
                    {
                        return false;
                    }
                    let a = self.ink[i];
                    let strength = dot(a, line.colour);
                    strength <= line.max_density
                        && residual(a, line.colour, strength) <= line.tolerance
                })
                .collect()
        };
        let (fit, parallel) = self
            .cut_ends(line, &bare)
            .or_else(|| detached_rule::trim(self, line, &bare).map(|q| (q, false)))?;
        Some((
            Quad(fit.0.map(|(x, y)| (x + self.origin.0, y + self.origin.1))),
            parallel,
        ))
    }

    fn cut_ends(&self, line: &Rule, bare: &[bool]) -> Option<(Quad, bool)> {
        let low = (line.noise + 2.).max(10.);
        let high = (2. * low).max(25.);
        let weak: Vec<_> = (0..self.h)
            .map(|y| {
                (0..self.w)
                    .map(|x| {
                        let i = y * self.w + x;
                        self.strength[i] > low && !bare[i]
                    })
                    .collect()
            })
            .collect();
        let labels = label_components(&weak);
        let mut rooted = vec![false; labels.sizes.len()];
        let mut dark = rooted.clone();
        for (i, &id) in labels.ids.iter().enumerate().filter(|(_, id)| **id != 0) {
            rooted[id] |= self.inside[i];
            dark[id] |= self.strength[i] > high;
        }
        let mut supports = Vec::new();
        for (i, &id) in labels.ids.iter().enumerate() {
            if !rooted[id] || !dark[id] {
                continue;
            }
            let [l, t, r, b] = labels.bounds[id];
            // A letter can already be clipped by the old top or bottom.
            // Trace it outside that box. A cut cannot rely on an incomplete
            // component that continues beyond this measurement window.
            if l == 0 || t == 0 || r == self.w || b == self.h {
                return None;
            }
            supports.push(((i % self.w) as f32 + 0.5, (i / self.w) as f32 + 0.5));
        }
        if supports.len() < 30 {
            return None;
        }
        let mut result = self.q;
        for j in [1, 3] {
            let k = (j + 1) % 4;
            let a = self.q.0[j];
            let b = self.q.0[k];
            let dx = b.0 - a.0;
            let dy = b.1 - a.1;
            let len = dx.hypot(dy);
            if dy.abs() < 0.8 * len || len < 1. {
                continue;
            }
            let distance = |(x, y): (f32, f32)| (dx * (y - a.1) - dy * (x - a.0)) / len;
            let shift = supports
                .iter()
                .copied()
                .map(distance)
                .fold(f32::INFINITY, f32::min)
                - 2.;
            if shift < (0.09 * self.height).max(3.) {
                continue;
            }
            let exposed = bare
                .iter()
                .enumerate()
                .filter(|&(i, yes)| {
                    *yes && self.inside[i]
                        && self.strength[i] > high
                        && distance(((i % self.w) as f32 + 0.5, (i / self.w) as f32 + 0.5)) < shift
                })
                .count();
            if (exposed as f32) < (shift * 0.6).max(4.) {
                continue;
            }
            for (i, opposite) in [(j, (j + 3) % 4), (k, (k + 1) % 4)] {
                let p = self.q.0[i];
                let far = self.q.0[opposite];
                let span = distance(far);
                if span <= shift + 2. {
                    return None;
                }
                let t = shift / span;
                result.0[i] = (p.0 + t * (far.0 - p.0), p.1 + t * (far.1 - p.1));
            }
        }
        let parallel_cut = result != self.q;
        // Distinct form ink must actually run through this word crop. A
        // separate rule in the surrounding photograph says nothing about a
        // wedge of apparent paper inside the box.
        let measured_inside = bare
            .iter()
            .enumerate()
            .filter(|&(i, &is_bare)| is_bare && self.inside[i] && self.strength[i] > high)
            .count();
        if measured_inside as f32 >= 0.35 * self.height {
            let prior = result;
            result = super::paper_margin::trim_empty_corners(
                None,
                prior,
                &supports,
                (0.09 * self.height).max(3.),
                false,
            );
            // For pen already beyond two adjacent sides, distance to the
            // nearest corner matters too (preserving perpendicular clearance
            // on the individual edges is insufficient).
            if result != prior
                && supports.iter().any(|&p| {
                    let old = outside_distance(prior, p);
                    old > 0. && outside_distance(result, p) > old + 0.01
                })
            {
                result = prior;
            }
            // Fit the remaining paper corner using the same verified line
            // mask. A ruling cut can tighten one side while a descender still
            // holds the opposite side away from most of the word.
            if let Some(pivot) = self.fit_past_tip(result, &labels, &dark) {
                result = pivot;
            }
        }
        (result != self.q).then_some((result, parallel_cut))
    }
}

fn outside_distance(q: Quad, p: (f32, f32)) -> f32 {
    if crate::split::inside(&q.0, p.0, p.1) {
        return 0.;
    }
    (0..4)
        .map(|i| {
            let a = q.0[i];
            let b = q.0[(i + 1) % 4];
            let (dx, dy) = (b.0 - a.0, b.1 - a.1);
            let t = (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / (dx * dx + dy * dy).max(0.0001))
                .clamp(0., 1.);
            (p.0 - a.0 - t * dx).hypot(p.1 - a.1 - t * dy)
        })
        .fold(f32::INFINITY, f32::min)
}

#[derive(Clone, Copy)]
struct Rule {
    m: f32,
    b: f32,
    colour: Colour,
    tolerance: f32,
    max_density: f32,
    noise: f32,
    separation: f32,
    profile_only: bool,
}
impl Rule {
    fn row(&self, x: usize) -> f32 {
        self.m * x as f32 + self.b
    }
    fn from_samples(p: &Patch, samples: &[(usize, usize)]) -> Option<Self> {
        let n = samples.len() as f32;
        let (cx, cy) = samples.iter().fold((0., 0.), |(x, y), &(a, b)| {
            (x + a as f32 / n, y + b as f32 / n)
        });
        let mut xx = 0.;
        let mut xy = 0.;
        let mut shades = Vec::new();
        for &(x, y) in samples {
            let delta = x as f32 - cx;
            xx += delta * delta;
            xy += delta * (y as f32 - cy);
            shades.push(unit(p.ink[y * p.w + x]));
        }
        let m = xy / xx;
        let b = cy - m * cx;
        if !m.is_finite()
            || m.abs() > 0.19
            || quantile(
                samples
                    .iter()
                    .map(|&(x, y)| (y as f32 - m * x as f32 - b).abs())
                    .collect(),
                80,
            ) > (0.025 * p.height).max(1.5)
        {
            return None;
        }
        let colour = colour_middle(&shades);
        if quantile(shades.iter().map(|&v| dot(v, colour)).collect(), 10) < 0.985 {
            return None;
        }
        let cosine = dot(p.pen, colour);
        let profile_only = cosine > 0.9798;
        let flank = (0.09 * p.height).round().max(3.) as usize;
        let band = (0.065 * p.height).round().max(2.) as usize;
        let mut noise = Vec::new();
        let mut errors = Vec::new();
        let mut densities = Vec::new();
        for &(x, y) in samples {
            if y < flank || y + flank >= p.h {
                continue;
            }
            for yy in [y - flank, y + flank] {
                let v = p.strength[yy * p.w + x];
                if v < 25. {
                    noise.push(v);
                }
            }
            for yy in y - band..=y + band {
                let a = p.ink[yy * p.w + x];
                let level = dot(a, colour);
                errors.push(residual(a, colour, level));
                densities.push(level);
            }
        }
        if noise.len() < 15 || errors.is_empty() {
            return None;
        }
        if profile_only {
            return Some(Self {
                m,
                b,
                colour,
                tolerance: 0.,
                max_density: 0.,
                noise: quantile(noise, 94),
                separation: 0.,
                profile_only,
            });
        }
        let tolerance = (quantile(errors, 99) + 2.).max(8.);
        let pen_axis = unit(std::array::from_fn(|c| p.pen[c] - cosine * colour[c]));
        let separation = quantile(
            p.ink
                .iter()
                .zip(&p.inside)
                .step_by(4)
                .filter_map(|(&ink, &inside)| inside.then(|| dot(ink, pen_axis)))
                .collect(),
            98,
        );
        if separation < 25f32.max(3. * tolerance) {
            return None;
        }
        Some(Self {
            m,
            b,
            colour,
            tolerance,
            max_density: quantile(densities, 100) + 8.,
            noise: quantile(noise, 94),
            separation,
            profile_only,
        })
    }
}

struct MeasuredField {
    // The intercept and centre are in page coordinates so the same printed
    // line can be sampled again after another side of the word has moved.
    rule: Rule,
    centre_y: f32,
    cut: Option<(Quad, bool)>,
}

#[derive(Default)]
struct WordFields {
    fields: Vec<MeasuredField>,
    height: f32,
    paper: Option<Quad>,
    crossing: Option<Quad>,
}

impl MeasuredField {
    fn repeated(&self, page: &[WordFields], height: f32) -> bool {
        let mut rows = vec![self.centre_y];
        for word in page {
            if let Some(other) = word.fields.iter().find(|other| {
                self.rule.profile_only == other.rule.profile_only
                    && dot(self.rule.colour, other.rule.colour) > 0.992
                    && rows
                        .iter()
                        .all(|&y| (other.centre_y - y).abs() > 0.45 * height)
            }) {
                rows.push(other.centre_y);
                if rows.len() >= 3 {
                    return true;
                }
            }
        }
        false
    }
}

fn trim_profile(
    lines: &[Rule],
    photo: &RgbImage,
    writing: WritingFrame,
    q: Quad,
    permits: impl Fn(Quad) -> bool,
) -> Quad {
    if lines.is_empty() {
        return q;
    }
    let Some(patch) = Patch::sample(photo, writing, q) else {
        return q;
    };
    lines
        .iter()
        .find_map(|&line| {
            let mut local = line;
            local.b += local.m * patch.origin.0 - patch.origin.1;
            let bare = patch.bare_sections(&local)?;
            let fit = detached_rule::trim(&patch, &local, &bare)
                .or_else(|| colour_rule::trim(&patch, &local, &bare))?;
            let page = Quad(fit.0.map(|(x, y)| (x + patch.origin.0, y + patch.origin.1)));
            let cut = writing.unproject(&page);
            permits(cut).then_some(cut)
        })
        .unwrap_or(q)
}

pub(in crate::phrase) fn measure(
    photo: &RgbImage,
    writing: WritingFrame,
    boxes: &[Quad],
    permits: impl Fn(usize, Quad) -> bool,
) -> Vec<Quad> {
    // Retain only the small observations between words. Each image patch and
    // component map is released before sampling the next one.
    let proposals: Vec<_> = boxes
        .iter()
        .enumerate()
        .map(|(i, &q)| {
            let Some(patch) = Patch::sample(photo, writing, q) else {
                return WordFields::default();
            };
            let lines = patch.lines();
            let crossing = ruled_descender::recover(photo, writing, boxes, i, &patch, &lines)
                .filter(|&fit| permits(i, fit));
            let paper = if lines.iter().all(|rule| rule.profile_only) || boxes.len() >= 3 {
                patch.paper_corner().map(|q| writing.unproject(&q))
            } else {
                None
            };
            let mut fits: Vec<_> = lines
                .into_iter()
                .filter_map(|mut line| {
                    let mask = if line.profile_only {
                        Some(patch.bare_sections(&line)?)
                    } else {
                        None
                    };
                    let centre_y = patch.origin.1 + line.row(patch.w / 2);
                    let cut = patch
                        .cut(&line, mask)
                        .map(|(q, parallel)| (writing.unproject(&q), parallel));
                    line.b += patch.origin.1 - line.m * patch.origin.0;
                    Some(MeasuredField {
                        rule: line,
                        centre_y,
                        cut,
                    })
                })
                .collect();
            // Retain the line chosen by the established end-cut pass when a
            // second, higher-contrast rule only supports a corner pivot.
            fits.sort_by_key(|field| {
                (
                    field.rule.profile_only,
                    !field.cut.is_some_and(|(_, parallel)| parallel),
                )
            });
            // A paper-corner fit can trim the top of a word while a dotted
            // baseline still holds the bottom open. Measure the surviving
            // polygon so that the two cuts preserve each other's edges.
            let dotted = if crossing.is_some() {
                None
            } else if let Some(fit) = paper {
                Patch::sample(photo, writing, fit).and_then(|p| printed_dot_edge::trim(&p))
            } else if fits.iter().all(|field| field.cut.is_none()) {
                printed_dot_edge::trim(&patch)
            } else {
                None
            };
            let dotted = dotted
                .map(|q| writing.unproject(&q))
                .filter(|&q| permits(i, q));
            WordFields {
                fields: fits,
                height: patch.height,
                paper: dotted.or(paper),
                crossing,
            }
        })
        .collect();
    boxes
        .iter()
        .enumerate()
        .map(|(i, &q)| {
            let word = &proposals[i];
            if let Some(fit) = word.crossing {
                return fit;
            }
            let confirmed: Vec<_> = word
                .fields
                .iter()
                .filter(|field| field.repeated(&proposals, word.height))
                .collect();
            let fit = confirmed
                .iter()
                .take_while(|field| !field.rule.profile_only || word.paper.is_none())
                .find_map(|field| field.cut.map(|(cut, _)| cut))
                .or(word.paper)
                .unwrap_or(q);
            if fit == q {
                return q;
            }
            let same_colour: Vec<_> = confirmed.into_iter().map(|field| field.rule)
                .filter(|line| line.profile_only).collect();
            trim_profile(&same_colour, photo, writing, fit, |cut| permits(i, cut))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn a_detached_baseline_and_a_tighter_upper_edge_survive_together() {
        let writing = WritingFrame::Page(crate::page_frame::test_direction(0.));
        let mut photo = RgbImage::from_pixel(220, 230, Rgb([226; 3]));
        let mut words = Vec::new();
        for line in [68u32, 132, 196] {
            for x in 17..201 {
                for y in line..line + 2 {
                    photo.put_pixel(x, y, Rgb([101; 3]));
                }
            }
            for (i, x) in [55, 73, 91, 109, 127].into_iter().enumerate() {
                for xx in x..x + 4 {
                    for y in line - 32 + 3 * i as u32..line - 5 {
                        photo.put_pixel(xx, y, Rgb([53; 3]));
                    }
                }
            }
            words.push(
                Bounds {
                    l: 51.,
                    t: (line - 38) as f32,
                    r: 135.,
                    b: (line + 4) as f32,
                }
                .quad(),
            );
        }
        let fits = measure(&photo, writing, &words, |_, _| true);
        for (q, line) in fits.into_iter().zip([68., 132., 196.]) {
            assert!(!crate::split::inside(&q.0, 95., line + 0.5), "{q:?}");
            assert!(!crate::split::inside(&q.0, 126., line - 35.), "{q:?}");
            for (i, x) in [55.5, 73.5, 91.5, 109.5, 127.5].into_iter().enumerate() {
                assert!(crate::split::inside(&q.0, x, line - 31.5 + 3. * i as f32));
                assert!(crate::split::inside(&q.0, x, line - 5.5));
            }
        }
    }

    #[test]
    fn a_short_sloping_probe_can_find_a_level_field_without_erasing_a_crossing() {
        let mut photo = RgbImage::from_pixel(270, 160, Rgb([240; 3]));
        for x in 58..240 {
            for y in 84..87 {
                photo.put_pixel(x, y, Rgb([70; 3]));
            }
        }
        // A darker end on the form and a vertical stroke in the same ink.
        for y in 84..87 {
            photo.put_pixel(59, y, Rgb([24; 3]));
        }
        for x in [82, 112, 130, 152] {
            for xx in x..x + 4 {
                for y in 59..95 {
                    photo.put_pixel(xx, y, Rgb([70; 3]));
                }
            }
        }
        let writing = WritingFrame::Page(crate::page_frame::test_direction(0.));
        let patch = Patch::sample(
            &photo,
            writing,
            Bounds {
                l: 53.,
                t: 55.,
                r: 187.,
                b: 100.,
            }
            .quad(),
        )
        .unwrap();
        let offset = (53. - patch.q.0[0].0, 55. - patch.q.0[0].1);
        let m = 0.04;
        let line = Rule {
            m,
            b: 85. - offset.1 - m * (90. - offset.0),
            colour: unit([1.; 3]),
            tolerance: 0.,
            max_density: 0.,
            noise: 2.,
            separation: 0.,
            profile_only: true,
        };
        let mask = patch.bare_sections(&line).unwrap();
        let at = |x: usize, y: usize| {
            mask[(y as isize - offset.1 as isize) as usize * patch.w
                + (x as isize - offset.0 as isize) as usize]
        };
        assert!(at(59, 85));
        assert!(at(60, 85));
        assert!(at(182, 85));
        assert!(!at(113, 85));
    }

    #[test]
    fn a_descender_can_anchor_the_bottom_edge_inside_the_word() {
        let mut photo = RgbImage::from_pixel(260, 170, Rgb([239; 3]));
        for x in [66, 92, 118, 142, 171] {
            let end = if x == 66 { 105 } else { 72 };
            for dx in 0..5 {
                for y in 45..end {
                    photo.put_pixel(x + dx, y, Rgb([48; 3]));
                }
            }
        }
        let q = Bounds {
            l: 60.,
            t: 43.,
            r: 180.,
            b: 104.,
        }
        .quad();
        let writing = WritingFrame::Page(crate::page_frame::test_direction(0.));
        let fit = measure(&photo, writing, &[q], |_, _| true)[0];
        assert!(fit.0[2].1 < 86., "{fit:?}");
        for y in [45.5, 71.5, 103.5] {
            assert!(crate::split::inside(&fit.0, 66.5, y), "{fit:?}");
        }
    }

    #[test]
    fn repeated_ruling_and_an_off_centre_descender_can_constrain_different_sides() {
        let mut photo = RgbImage::from_pixel(310, 415, Rgb([241; 3]));
        let mut boxes = Vec::new();
        for top in [46, 170, 294] {
            for x in 24..270 {
                for y in top + 25..top + 28 {
                    photo.put_pixel(x, y, Rgb([198, 83, 77]));
                }
            }
            for x in [76, 97, 119, 150, 176] {
                let bottom = if x == 76 { top + 61 } else { top + 25 };
                for xx in x..x + 5 {
                    for yy in top..=bottom {
                        photo.put_pixel(xx, yy, Rgb([45; 3]));
                    }
                }
            }
            boxes.push(
                Bounds {
                    l: 67.,
                    t: (top - 3) as f32,
                    r: 228.,
                    b: (top + 63) as f32,
                }
                .quad(),
            );
        }
        let writing = WritingFrame::Page(crate::page_frame::test_direction(0.));
        for (k, q) in measure(&photo, writing, &boxes, |_, _| true)
            .iter()
            .enumerate()
        {
            let top = (46 + 124 * k) as f32;
            assert!(Bounds::of(q).r < 200. && q.0[2].1 < top + 50., "{q:?}");
            for (x, y) in [(76.5, top + 61.5), (180.5, top + 25.5)] {
                assert!(crate::split::inside(&q.0, x, y), "{q:?}");
            }
        }
    }

    #[test]
    fn a_blank_corner_can_close_while_a_detached_pencil_dot_stays_inside() {
        let mut photo = RgbImage::from_pixel(240, 150, Rgb([240; 3]));
        for x in [70, 87, 106, 125, 143] {
            for dx in 0..5 {
                for y in 65..89 {
                    photo.put_pixel(x + dx, y, Rgb([48; 3]));
                }
            }
        }
        for y in 53..56 {
            for x in 71..74 {
                photo.put_pixel(x, y, Rgb([222; 3]));
            }
        }
        let q = Bounds {
            l: 60.,
            t: 41.,
            r: 151.,
            b: 92.,
        }
        .quad();
        let writing = WritingFrame::Page(crate::page_frame::test_direction(0.));
        let fit = measure(&photo, writing, &[q], |_, _| true)[0];
        assert_ne!(fit, q);
        for (x, y, pixel) in photo.enumerate_pixels() {
            if pixel[0] < 240 {
                assert!(crate::split::inside(&fit.0, x as f32 + 0.5, y as f32 + 0.5));
            }
        }
    }

    #[test]
    fn repeated_red_field_can_be_cut_after_last_letter_but_not_through_a_descender() {
        let mut photo = RgbImage::from_pixel(300, 350, Rgb([245, 242, 237]));
        let mut boxes = Vec::new();
        for top in [30, 130, 230] {
            let baseline = top + 35;
            for x in 22..255 {
                for y in baseline..baseline + 2 {
                    photo.put_pixel(x, y, Rgb([185, 58, 52]));
                }
            }
            for x in [65, 77, 91, 116, 131] {
                for xx in x..x + 4 {
                    for yy in top + 6..baseline + 1 {
                        photo.put_pixel(xx, yy, Rgb([39, 35, 30]));
                    }
                }
            }
            boxes.push(
                Bounds {
                    l: 50.,
                    t: top as f32,
                    r: 195.,
                    b: (baseline + 4) as f32,
                }
                .quad(),
            );
        }
        let writing = WritingFrame::Page(crate::page_frame::test_direction(0.));
        assert_eq!(measure(&photo, writing, &boxes[..1], |_, _| true), boxes[..1]);
        let fits = measure(&photo, writing, &boxes, |_, _| true);
        for (i, fit) in fits.iter().enumerate() {
            let bounds = Bounds::of(fit);
            assert!(bounds.r < 145. && bounds.r > 134., "{:?}", fit);
            assert!(bounds.l > 52. && bounds.l < 65.);
            assert!(crate::split::inside(&fit.0, 132.5, 63.5 + 100. * i as f32));
        }
        // A sloping left side meets the first letter at the top but
        // encloses a long bare printed line below it. A parallel shift alone
        // cannot remove the lower corner without cutting the stem.
        let mut sloped = boxes.clone();
        for q in &mut sloped {
            q.0[0].0 = 63.;
            q.0[3].0 = 32.;
        }
        let tight = measure(&photo, writing, &sloped, |_, _| true)[0];
        assert!(tight.0[3].0 > 52., "{tight:?}");
        for y in [36.5, 64.5] {
            assert!(crate::split::inside(&tight.0, 65.5, y));
        }
        // The old bottom already clips this lower-left stroke. An end cut
        // must respect the photographed continuation beyond the bottom edge.
        for k in 0..22 {
            for j in 0..3 {
                photo.put_pixel(66 - k + j, 61 + k, Rgb([39, 35, 30]));
            }
        }
        let fit = measure(&photo, writing, &boxes, |_, _| true)[0];
        assert!(Bounds::of(&fit).l <= 50.1);
    }
}
