//! A printed field can share its colour with pen or touch its sharpening halo.
//! Follow the dark line across both margins, then measure the edge of the
//! handwriting against the photographed paper on the other side of that line.
use super::{Bounds, Colour, Patch, Quad, Rule, label_components, quantile};
use std::ops::Range;

fn contrast(paper: [u8; 3], pixel: [u8; 3]) -> f32 {
    (0..3)
        .map(|c| paper[c].saturating_sub(pixel[c]))
        .max()
        .unwrap() as f32
}

// Sample the same strip of clear paper along the far side of the line.
// The centre of each column has its own background level under uneven light.
struct PaperStrip {
    slope: f32,
    intercept: f32,
    side: f32,
    offset: usize,
    count: usize,
}

impl PaperStrip {
    // Compare both exposed pieces of the same surface before pooling their
    // samples. If one side is a visibly different material or contains ink,
    // it cannot raise the allowance from the quieter side.
    fn noise_limit(&self, [mut left, mut right]: [Vec<f32>; 2]) -> Option<f32> {
        if left.len().min(right.len()) < 4 * self.count {
            return None;
        }
        let envelope = |samples: &mut [f32]| {
            samples.sort_unstable_by(f32::total_cmp);
            let last = samples.len() - 1;
            let high = samples[last * 99 / 100];
            (high, high + (high - samples[last / 2]) + 1.)
        };
        let (l, left_limit) = envelope(&mut left);
        let (r, right_limit) = envelope(&mut right);
        let limit = if l <= right_limit && r <= left_limit {
            left.extend(right);
            envelope(&mut left).1
        } else {
            left_limit.min(right_limit)
        };
        Some(limit.clamp(3., 15.))
    }

    fn column(&self, p: &Patch, x: usize) -> Option<([u8; 3], [[u8; 3]; 16])> {
        let mut samples = [[0; 3]; 16];
        for (k, pixel) in samples[..self.count].iter_mut().enumerate() {
            let row =
                (self.slope * x as f32 + self.intercept + self.side * (self.offset + k) as f32)
                    .round() as isize;
            if !(0..p.h as isize).contains(&row) {
                return None;
            }
            *pixel = p.pixels[row as usize * p.w + x];
        }
        let paper = std::array::from_fn(|c| {
            let mut values = samples.map(|s| s[c]);
            *values[..self.count].select_nth_unstable(self.count / 2).1
        });
        Some((paper, samples))
    }

    fn grain(&self, p: &Patch, columns: Range<usize>, noise: f32) -> Option<(usize, f32)> {
        if columns.len() < self.count {
            return None;
        }
        let mut mask = vec![vec![false; columns.len()]; self.count];
        let mut peak = 0.0_f32;
        for (i, x) in columns.enumerate() {
            let (paper, samples) = self.column(p, x)?;
            for (y, &rgb) in samples[..self.count].iter().enumerate() {
                let dark = contrast(paper, rgb);
                mask[y][i] = dark > noise;
                peak = peak.max(dark);
            }
        }
        let regions = label_components(&mask);
        Some((regions.sizes.into_iter().max().unwrap_or(0), peak))
    }
}

// A single dark sample on the far side of an intact line can hold open
// the entire word box. Ignore only isolated grains also present on BOTH
// exposed margins. Keep a stroke touching the word side, a larger island,
// or one darker than either margin.
fn pen_without_paper_grain(
    p: &Patch,
    strip: &PaperStrip,
    cols: Range<usize>,
    backgrounds: &[[u8; 3]],
    print: &[u8],
    noise: f32,
    rule: f32,
) -> Option<f32> {
    let flank = (0.5 * p.height).ceil() as usize;
    let (ls, lv) = strip.grain(p, cols.start.saturating_sub(flank)..cols.start, noise)?;
    let (rs, rv) = strip.grain(p, cols.end..(cols.end + flank).min(p.w), noise)?;
    let size = ls.min(rs).min(4);
    let peak = lv.min(rv).min(2. * noise);
    if size == 0 || peak <= noise {
        return None;
    }
    let mut weak = vec![vec![false; cols.len()]; p.h];
    for (x, &paper) in cols.clone().zip(backgrounds) {
        for (y, row) in weak.iter_mut().enumerate() {
            let i = y * p.w + x;
            row[x - cols.start] = print[i] == 0 && contrast(paper, p.pixels[i]) > noise;
        }
    }
    let regions = label_components(&weak);
    let mut grain: Vec<_> = regions
        .sizes
        .iter()
        .map(|&area| area != 0 && area <= size)
        .collect();
    let level = |x, y| strip.side * (y as f32 + 0.5 - strip.slope * (x as f32 + 0.5));
    for (j, &id) in regions.ids.iter().enumerate() {
        if grain[id] {
            let (xx, y) = (j % cols.len(), j / cols.len());
            let x = cols.start + xx;
            grain[id] = level(x, y) > rule
                && xx != 0
                && xx + 1 < cols.len()
                && contrast(backgrounds[xx], p.pixels[y * p.w + x]) <= peak;
        }
    }
    regions
        .ids
        .iter()
        .enumerate()
        .filter_map(|(j, &id)| {
            let (x, y) = (cols.start + j % cols.len(), j / cols.len());
            (id != 0 && !grain[id] && p.inside[y * p.w + x]).then(|| level(x, y))
        })
        .max_by(f32::total_cmp)
}

// At the edge of a printed line, a faint pencil stroke can be darker than
// nearby points along that same line while still much lighter than the print.
fn lateral_contrast(p: &Patch, x: usize, y: usize, slope: f32) -> Option<f32> {
    let step = (0.055 * p.height).round().clamp(2., 16.) as isize;
    let half = (step + 1) / 2;
    let mut sides = [[0f32; 4]; 3];
    for (k, offset) in [-step, -half, half, step].into_iter().enumerate() {
        let col = x.checked_add_signed(offset)?;
        let at = y as f32 + slope * offset as f32;
        if col >= p.w || at < 0. || at.ceil() >= p.h as f32 {
            return None;
        }
        let a = p.pixels[at.floor() as usize * p.w + col];
        let b = p.pixels[at.ceil() as usize * p.w + col];
        for c in 0..3 {
            sides[c][k] = f32::from(a[c]) + at.fract() * (f32::from(b[c]) - f32::from(a[c]));
        }
    }
    let pixel = p.pixels[y * p.w + x];
    Some(
        sides
            .into_iter()
            .enumerate()
            .map(|(c, mut values)| {
                values.sort_unstable_by(f32::total_cmp);
                (values[1] + values[2]) * 0.5 - f32::from(pixel[c])
            })
            .fold(0., f32::max),
    )
}

fn clear_of_crossings(
    p: &Patch,
    halo: &[usize],
    cols: Range<usize>,
    slope: f32,
    side: isize,
    noise: f32,
) -> bool {
    // Use the exposed part of the same stripe to measure ordinary variation.
    let (left, right) = halo
        .iter()
        .map(|&i| i % p.w)
        .fold((p.w, 0), |(l, r), x| (l.min(x), r.max(x)));
    let margin = (0.055 * p.height).round().clamp(2., 16.) as usize;
    let controls: Vec<_> = halo
        .iter()
        .filter_map(|&i| {
            let x = i % p.w;
            if x <= left + margin
                || x + margin >= right
                || (x + 2 >= cols.start && x <= cols.end + 1)
            {
                return None;
            }
            lateral_contrast(p, x, i / p.w, slope)
        })
        .collect();
    if controls.len() < 12 {
        return false;
    }
    let threshold = noise.max(quantile(controls, 99) + 1.);
    let dark = |x, y| lateral_contrast(p, x, y, slope).is_some_and(|v| v > threshold);
    let neighbors = |x: usize| x.saturating_sub(1)..=(x + 1).min(p.w - 1);
    !halo.iter().any(|&i| {
        let (x, y) = (i % p.w, i / p.w);
        if !p.inside[i] || !dark(x, y) {
            return false;
        }
        let (Some(first), Some(second)) =
            (y.checked_add_signed(-side), y.checked_add_signed(-2 * side))
        else {
            return false;
        };
        second < p.h
            && neighbors(x).any(|u| dark(u, first) && neighbors(u).any(|v| dark(v, second)))
    })
}

pub(super) fn trim(p: &Patch, line: &Rule, bare: &[bool]) -> Option<Quad> {
    let bounds = Bounds::of(&p.q);
    let below = line.row(p.w / 2) >= (bounds.t + bounds.b) * 0.5;
    let corners = if below { [3, 2] } else { [0, 1] };
    if corners.iter().any(|&i| {
        let (x, y) = p.q.0[i];
        (y - line.m * x - line.b).abs() > 0.30 * p.height
    }) {
        return None;
    }
    let density: Vec<_> = p.ink.iter().map(|v| v[0].max(v[1]).max(v[2])).collect();
    let median = quantile(density.clone(), 50);
    let deviation = quantile(density.iter().map(|v| (v - median).abs()).collect(), 50);
    let threshold = 2. * (median + 4. * deviation.max(1.)).max(10.);
    let strong = density
        .chunks_exact(p.w)
        .map(|row| row.iter().map(|&v| v >= threshold).collect())
        .collect::<Vec<_>>();
    let components = label_components(&strong);
    for (id, &[left, top, right, bottom]) in components.bounds.iter().enumerate().skip(1) {
        if left as f32 > bounds.l - 2.
            || (right as f32) < bounds.r + 2.
            || ((right - left) as f32) < bounds.w() + 0.17 * p.height
            || top == 0
            || bottom == p.h
        {
            continue;
        }
        let mut points = Vec::with_capacity(components.sizes[id]);
        let mut seen = 0;
        for y in top..bottom {
            for x in left..right {
                let i = y * p.w + x;
                if components.ids[i] == id {
                    points.push((x, y));
                    seen += usize::from(p.inside[i] && bare[i]);
                }
            }
        }
        if (seen as f32) >= 0.15 * bounds.w() {
            if let Some(q) = fit(p, line, &points, &density, below, corners) {
                return Some(q);
            }
        }
    }
    trim_across_paper(p, line, bare, &density, below, corners)
}

// Blur can join the dark components of a printed line and a letter even
// when a lighter strip of paper is visible between them. Measure the line
// from its exposed ends. A sloping stripe falls at different fractions of
// a pixel in different columns, so compare samples at the same offset.
struct PrintedProfile {
    upper: Vec<Option<Colour>>,
    peak: f32,
    noise: f32,
    paper: Vec<Option<[u8; 3]>>,
    paper_noise: Option<f32>,
}

// A sloping printed line can fall between two pixel rows under the word
// and on a pixel centre at its exposed ends. The spaces between letters
// give additional views of the same stripe. Only sample the centre of a
// continuous stretch with bare paper on both sides of the print.
fn interletter_samples(
    p: &Patch,
    axis: &impl Fn(usize) -> f32,
    cols: Range<usize>,
    density: &[f32],
    bare: &[bool],
    noise: f32,
    strongest: f32,
) -> Vec<(usize, isize)> {
    let width = (0.10 * p.height).round().clamp(3., 9.) as usize | 1;
    let mut samples = Vec::new();
    let mut run = 0;
    for x in cols {
        let y = axis(x).round() as isize;
        if y < 8 || y + 8 >= p.h as isize {
            run = 0;
            continue;
        }
        let i = |dy: isize| (y + dy) as usize * p.w + x;
        let peak = (-1..=1).map(|dy| density[i(dy)]).fold(0., f32::max);
        let clear = peak > (5. * noise).max(26.)
            && peak <= strongest + noise
            && (-1..=1).any(|dy| bare[i(dy)])
            && (4..=7).all(|dy| {
                let limit = if dy <= 5 { noise } else { 1.5 * noise };
                density[i(-dy)].max(density[i(dy)]) < limit
            });
        if clear {
            run += 1;
            if run >= width {
                let centre = x - width / 2;
                samples.push((centre, axis(centre).round() as isize));
            }
        } else {
            run = 0;
        }
    }
    samples
}

fn stripe_upper(samples: &[(f32, Colour)], offset: f32, noise: f32) -> Option<Colour> {
    [0.35, 0.65].into_iter().find_map(|radius| {
        let matching: Vec<_> = samples
            .iter()
            .filter(|(d, _)| (d - offset).abs() < radius)
            .map(|(_, rgb)| *rgb)
            .collect();
        (matching.len() >= 4).then(|| {
            std::array::from_fn(|c| {
                quantile(matching.iter().map(|rgb| rgb[c]).collect(), 95) + noise
            })
        })
    })
}

impl PrintedProfile {
    fn measure(
        p: &Patch,
        axis: &impl Fn(usize) -> f32,
        side: f32,
        cols: Range<usize>,
        density: &[f32],
        bare: &[bool],
    ) -> Option<Self> {
        let mut controls = Vec::new();
        let mut paper = Vec::new();
        for x in 0..p.w {
            if x + 2 >= cols.start && x < cols.end + 2 {
                continue;
            }
            let y = axis(x).round() as isize;
            if y < 10 || y + 10 >= p.h as isize {
                continue;
            }
            let index = |dy: isize| (y + dy) as usize * p.w + x;
            if !(-1..=1).any(|dy| bare[index(dy)]) {
                continue;
            }
            let peak = (-1..=1).map(|dy| density[index(dy)]).fold(0., f32::max);
            let flank = [-5, -4, 4, 5]
                .map(|dy| density[index(dy)])
                .into_iter()
                .fold(0., f32::max);
            controls.push((x, y, peak, flank));
            paper.extend((4..=10).map(|dy| density[index(side as isize * dy)]));
        }
        let noise = (quantile(paper, 99) + 1.).max(5.);
        let stripe: Vec<_> = controls
            .iter()
            .copied()
            .filter(|&(_, _, peak, flank)| peak > (5. * noise).max(26.) && flank < noise)
            .collect();
        if stripe.len() < 12 {
            return None;
        }
        let peak = quantile(stripe.iter().map(|c| c.2).collect(), 50);
        // The bright halo of the line raises the local white level used by
        // the ink mask. Measure the surface beyond that halo in the original
        // RGB samples. A dark downstroke must not set its own paper level:
        // include paper beside the column as well as immediately below it.
        let strip = PaperStrip {
            slope: axis(1) - axis(0),
            intercept: axis(0),
            side,
            offset: 4,
            count: (0.12 * p.height).round().clamp(6., 16.) as usize,
        };
        let columns: Vec<_> = (0..p.w).map(|x| strip.column(p, x)).collect();
        let step = (0.10 * p.height).round().max(2.) as usize;
        let paper: Vec<_> = (0..p.w)
            .map(|x| {
                let center = columns[x]?.0;
                let left = columns[x.saturating_sub(step)]?.0;
                let right = columns[(x + step).min(p.w - 1)]?.0;
                Some(std::array::from_fn(|c| {
                    center[c].clamp(left[c].min(right[c]), left[c].max(right[c]))
                }))
            })
            .collect();
        let mut deviations: [Vec<f32>; 2] = Default::default();
        // The optical profile needs particularly clean columns. Measuring
        // paper grain only in those columns would underestimate it. Use
        // the full exposed stripe on each side for this independent check.
        for &(x, _, _, _) in controls.iter().filter(|c| c.2 > (4. * noise).max(26.)) {
            if let (Some(background), Some((_, samples))) = (paper[x], &columns[x]) {
                deviations[usize::from(x >= cols.end)].extend(
                    samples[..strip.count]
                        .iter()
                        .map(|&rgb| contrast(background, rgb)),
                );
            }
        }
        let paper_noise = strip.noise_limit(deviations);
        let strongest = stripe.iter().map(|s| s.2).fold(0., f32::max);
        let interior = interletter_samples(p, axis, cols, density, bare, noise, strongest);
        let mut samples = Vec::with_capacity(stripe.len() * 17 + interior.len() * 7);
        let profile_at =
            |x: usize, y: isize| (side * (y as f32 - axis(x)), p.ink[y as usize * p.w + x]);
        for (x, y, _, _) in stripe {
            samples.extend((y - 8..=y + 8).map(|row| profile_at(x, row)));
        }
        let margins = samples.len();
        for (x, y) in interior {
            samples.extend((y - 3..=y + 3).map(|row| profile_at(x, row)));
        }
        let upper = (-32..=32)
            .map(|bin| {
                let d = bin as f32 / 4.;
                let outside = stripe_upper(&samples[..margins], d, noise)?;
                if d.abs() <= 2.5 && samples.len() > margins {
                    let pooled = stripe_upper(&samples, d, noise)?;
                    return Some(std::array::from_fn(|c| pooled[c].max(outside[c])));
                }
                Some(outside)
            })
            .collect();
        Some(Self {
            upper,
            peak,
            noise,
            paper,
            paper_noise,
        })
    }

    fn unexplained(&self, p: &Patch, x: usize, y: usize, offset: f32) -> Option<bool> {
        let bin = (offset * 4.).round() as i32;
        let printed = if (-32..=32).contains(&bin) {
            self.upper[(bin + 32) as usize]?
        } else {
            [0.; 3]
        };
        let i = y * p.w + x;
        let paper_like = offset > 3.
            && self.paper[x]
                .zip(self.paper_noise)
                .is_some_and(|(background, noise)| contrast(background, p.pixels[i]) <= noise);
        // Only the weak tail of the normalized signal can be explained by
        // paper. Strong ink, and faint ink darker than the local surface,
        // both veto a cut even when they reappear beyond the printed band.
        Some(p.ink[i].into_iter().zip(printed).any(|(v, ink)| {
            if offset > 3. && ink <= 2. * self.noise {
                v > self.noise && (!paper_like || v > 2. * self.noise)
            } else {
                v > ink + self.noise
            }
        }))
    }
}

fn trim_across_paper(
    p: &Patch,
    line: &Rule,
    bare: &[bool],
    density: &[f32],
    below: bool,
    corners: [usize; 2],
) -> Option<Quad> {
    let bounds = Bounds::of(&p.q);
    let cols = bounds.l.floor().max(0.) as usize..(bounds.r.ceil() as usize).min(p.w);
    let side = if below { 1. } else { -1. };
    let radius = (p.height * 0.14).round().clamp(5., 16.) as usize;
    let (slope, intercept) = p.field_axis(line, radius, (line.noise * 2.).max(16.))?;
    let axis = |x: usize| slope * x as f32 + intercept;
    let offset = |(x, y): (f32, f32)| side * (y - 0.5 - slope * (x - 0.5) - intercept);
    if corners.iter().all(|&i| offset(p.q.0[i]) < 0.) {
        return None;
    }
    let profile = PrintedProfile::measure(p, &axis, side, cols.clone(), density, bare)?;
    let depth = (0.18 * p.height).max(4.);
    let mut last_pen = f32::NEG_INFINITY;
    for x in cols {
        let centre = axis(x).round() as isize;
        if centre < 4 || centre + 4 >= p.h as isize {
            return None;
        }
        let peak = (-1..=1)
            .map(|dy| density[(centre + dy) as usize * p.w + x])
            .fold(0., f32::max);
        if peak < 0.5 * profile.peak {
            return None;
        }
        // Sharpening raises the white level used by the normalized ink
        // signal. For a faint gap compare both the valley and the crest
        // against the same measured local paper in the original RGB image.
        let raw = profile.paper[x]
            .zip(profile.paper_noise)
            .and_then(|(paper, noise)| {
                let crest = (-1..=1)
                    .map(|dy| contrast(paper, p.pixels[(centre + dy) as usize * p.w + x]))
                    .fold(0., f32::max);
                (crest > 4. * noise).then_some((paper, crest))
            });
        let mut end = -0.34 * p.height;
        for y in 0..p.h {
            let d = side * (y as f32 - axis(x));
            let i = y * p.w + x;
            if d >= end
                && (p.inside[i] || (0. ..5.).contains(&d))
                && profile.unexplained(p, x, y, d)?
            {
                end = d;
            }
        }
        // In every column there must be visible paper between the last
        // possible pen pixel and the core of the printed line. A real
        // descender either crosses this strip or leaves ink on its far side.
        let mut y = centre - side as isize;
        let mut gap = false;
        while (0..p.h as isize).contains(&y) {
            let d = side * (y as f32 - axis(x));
            if d <= end || d < -depth {
                break;
            }
            let i = y as usize * p.w + x;
            if d < -0.7
                && (density[i] < peak / 3.
                    || raw.is_some_and(|(paper, crest)| contrast(paper, p.pixels[i]) < crest / 3.))
            {
                gap = true;
                break;
            }
            y -= side as isize;
        }
        if !gap {
            return None;
        }
        last_pen = last_pen.max(end);
    }
    let limit = last_pen + 1.1 + 0.5 * slope.abs();
    if limit >= -0.8 {
        return None;
    }
    let mut fit = p.q;
    let mut movement = 0.0_f32;
    for i in corners {
        let a = p.q.0[i];
        let b = p.q.0[3 - i];
        let shift = offset(a) - limit;
        let span = offset(a) - offset(b);
        if span <= 0. || !(0. ..=0.32 * span).contains(&shift) {
            return None;
        }
        let f = shift / span;
        fit.0[i] = (a.0 + f * (b.0 - a.0), a.1 + f * (b.1 - a.1));
        movement = movement.max(shift);
    }
    (movement > 1.).then_some(fit)
}

fn fit(
    p: &Patch,
    line: &Rule,
    points: &[(usize, usize)],
    density: &[f32],
    below: bool,
    corners: [usize; 2],
) -> Option<Quad> {
    // Fractional pixel errors in a rule detected on a short section grow
    // across the word. Measure the slope on the entire connected line.
    let n = points.len() as f32;
    let (sx, sy) = points
        .iter()
        .fold((0., 0.), |(sx, sy), &(x, y)| (sx + x as f32, sy + y as f32));
    let (mx, my) = (sx / n, sy / n);
    let (xx, xy) = points.iter().fold((0., 0.), |(xx, xy), &(x, y)| {
        let dx = x as f32 - mx;
        (xx + dx * dx, xy + dx * (y as f32 - my))
    });
    let slope = xy / xx;
    let intercept = my - slope * mx;
    let at = |x: usize| slope * x as f32 + intercept;
    let bounds = Bounds::of(&p.q);
    let cols = bounds.l.floor().max(0.) as usize..(bounds.r.ceil() as usize).min(p.w);
    let rows = bounds.t.floor().max(0.) as usize..(bounds.b.ceil() as usize).min(p.h);
    if slope.abs() > 0.25
        || [cols.start, cols.end]
            .into_iter()
            .any(|x| (at(x) - line.row(x)).abs() > (0.08 * p.height).max(3.))
    {
        return None;
    }
    let (low, high) = points
        .iter()
        .map(|&(x, y)| y as f32 - at(x))
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), v| {
            (a.min(v), b.max(v))
        });
    if high - low > (0.115 * p.height).max(5.) {
        return None; // The connected component includes more than a thin printed line.
    }
    let side = if below { 1. } else { -1. };
    let level = |x: f32, y: f32| side * (y - slope * x);
    let rule = quantile(
        points
            .iter()
            .map(|&(x, y)| level(x as f32 + 0.5, y as f32 + 0.5))
            .collect(),
        15,
    );
    let peak = quantile(
        points.iter().map(|&(x, y)| density[y * p.w + x]).collect(),
        85,
    );
    let mut print = vec![0u8; p.w * p.h];
    for &(x, y) in points {
        for row in y - 1..=y + 1 {
            print[row * p.w + x.saturating_sub(1)..=row * p.w + (x + 1).min(p.w - 1)].fill(1);
        }
    }
    for &(x, y) in points {
        print[y * p.w + x] = 2;
    }
    let halo: Vec<_> = (0..print.len()).filter(|&i| print[i] == 1).collect();

    // Estimate paper in each column. A page-wide maximum includes the bright
    // sharpening halo of the printed stripe and makes bare paper look like ink.
    let strip = PaperStrip {
        slope,
        intercept,
        side,
        offset: low.abs().max(high.abs()).ceil() as usize + 3,
        count: (0.12 * p.height).round().clamp(6., 16.) as usize,
    };
    let mut backgrounds = Vec::with_capacity(cols.len());
    let mut variation = Vec::with_capacity(cols.len() * strip.count);
    for x in cols.clone() {
        let (paper, samples) = strip.column(p, x)?;
        variation.extend(
            samples[..strip.count]
                .iter()
                .map(|s| (0..3).map(|c| s[c].abs_diff(paper[c])).max().unwrap() as f32),
        );
        backgrounds.push(paper);
    }
    let noise = (quantile(variation, 98) + 1.).max(5.);
    if noise > (0.12 * peak).min(18.)
        || !clear_of_crossings(p, &halo, cols.clone(), slope, side as isize, noise)
    {
        return None;
    }
    let mut pen = f32::NEG_INFINITY;
    let mut count = 0;
    for (x, &paper) in cols.clone().zip(&backgrounds) {
        for y in rows.clone() {
            let i = y * p.w + x;
            if p.inside[i] && print[i] == 0 && contrast(paper, p.pixels[i]) > noise {
                pen = pen.max(level(x as f32 + 0.5, y as f32 + 0.5));
                count += 1;
            }
        }
    }
    // Keep the complete sampled pen pixel plus half a native pixel of clearance.
    if (count as f32) < (0.6 * bounds.w()).max(25.) {
        return None;
    }
    let clearance = 1. + 0.5 * slope.abs();
    if pen + clearance >= rule {
        pen = pen_without_paper_grain(p, &strip, cols, &backgrounds, &print, noise, rule)?;
    }
    let limit = pen + clearance;
    if limit >= rule {
        return None;
    }
    let mut fitted = p.q;
    let mut moved = 0f32;
    for corner in corners {
        let (x, y) = p.q.0[corner];
        let (u, v) = p.q.0[3 - corner];
        let shift = level(x, y) - limit;
        let span = level(x, y) - level(u, v);
        if shift < 0. || shift > 0.32 * p.height || span <= shift {
            return None;
        }
        fitted.0[corner] = (x + shift / span * (u - x), y + shift / span * (v - y));
        moved = moved.max(shift);
    }
    (moved > 1.).then_some(fitted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page_frame::{WritingFrame, test_direction};
    use image::{Rgb, RgbImage};

    #[test]
    fn clear_spaces_between_letters_show_the_local_width_of_the_print() {
        let direction = test_direction(0.);
        let frame = WritingFrame::Page(direction);
        let word = Bounds {
            l: 48.,
            r: 164.,
            t: 37.,
            b: 76.,
        };
        let mut page = RgbImage::from_pixel(215, 122, Rgb([224; 3]));
        for x in 4..210 {
            // The line's core is continuous. Its optical shoulders are
            // wider in the middle of the photographed field than at its ends.
            let shoulder = if (59..151).contains(&x) { 148 } else { 196 };
            for (y, shade) in [
                (69, 215),
                (70, shoulder),
                (71, 81),
                (72, shoulder),
                (73, 215),
            ] {
                page.put_pixel(x, y, Rgb([shade; 3]));
            }
        }
        for x in [54, 78, 112, 145] {
            for xx in x..x + 4 {
                for y in 42..67 {
                    page.put_pixel(xx, y, Rgb([54; 3]));
                }
            }
        }
        let printed_line = |p: &Patch| Rule {
            m: 0.,
            b: 71. - direction.to_photo(p.origin).1,
            colour: super::super::unit([1.; 3]),
            tolerance: 0.,
            max_density: 0.,
            noise: 1.,
            separation: 0.,
            profile_only: true,
        };
        // The third sample ends in the print itself. Detecting a crossing
        // cannot depend solely on a continuation on the far side.
        for end in [None, Some(78), Some(71)] {
            let mut sheet = page.clone();
            if let Some(y1) = end {
                for y in 65..=y1 {
                    let shade = sheet.get_pixel(113, y)[0].min(125);
                    sheet.put_pixel(113, y, Rgb([shade; 3]));
                }
            }
            let p = Patch::sample(&sheet, frame, word.quad()).unwrap();
            let rule = printed_line(&p);
            let bare = p.bare_sections(&rule).unwrap();
            let density = p
                .ink
                .iter()
                .map(|v| v[0].max(v[1]).max(v[2]))
                .collect::<Vec<_>>();
            let fitted = trim_across_paper(&p, &rule, &bare, &density, true, [3, 2]);
            match end {
                None => {
                    let q = fitted.expect("uninterrupted paper above the printed stripe");
                    assert!((67. ..70.).contains(&(q.0[2].1 + direction.to_photo(p.origin).1)));
                }
                Some(_) => assert!(fitted.is_none(), "handwriting reaches the printed core"),
            }
        }
        // With one width on each entire side, neither has an independently
        // matching exposed run on the opposite side.
        for x in 4..210 {
            let shoulder = if x < 106 { 196 } else { 148 };
            for y in [70, 72] {
                page.put_pixel(x, y, Rgb([shoulder; 3]));
            }
        }
        let patch = Patch::sample(&page, frame, word.quad()).unwrap();
        assert!(patch.bare_sections(&printed_line(&patch)).is_none());
    }

    #[test]
    fn optical_shoulders_can_touch_while_pen_and_print_remain_separate() {
        let frame = WritingFrame::Page(test_direction(0.));
        let bounds = Bounds {
            l: 48.,
            r: 164.,
            t: 36.,
            b: 76.,
        };
        let mut photo = RgbImage::from_pixel(215, 120, Rgb([220; 3]));
        // A gradual change of paper tone under the word is darker than the
        // exposed margins. A thin uniform line above it still has clear paper
        // on its writing side. The faint crossing below must also survive.
        for x in 48u32..164 {
            let shade = 220 - ((x - 48).min(164 - x) / 4).min(7) as u8;
            for y in 74..81 {
                photo.put_pixel(x, y, Rgb([shade; 3]));
            }
        }
        for x in 10..201 {
            for (y, shade) in [
                (67, 216),
                (68, 198),
                (69, 151),
                (70, 85),
                (71, 150),
                (72, 200),
                (73, 217),
            ] {
                photo.put_pixel(x, y, Rgb([shade; 3]));
            }
        }
        for x in [54, 78, 112, 143] {
            for xx in x..x + 5 {
                for y in 41..66 {
                    photo.put_pixel(xx, y, Rgb([48; 3]));
                }
                photo.put_pixel(xx, 66, Rgb([100; 3]));
                photo.put_pixel(xx, 67, Rgb([162; 3]));
            }
        }
        for crossing_shade in [None, Some(112), Some(206)] {
            let mut sample = photo.clone();
            if let Some(shade) = crossing_shade {
                for y in 62..79 {
                    let existing = sample.get_pixel(113, y)[0];
                    sample.put_pixel(113, y, Rgb([existing.min(shade); 3]));
                }
            }
            let p = Patch::sample(&sample, frame, bounds.quad()).unwrap();
            let line_y = 70. - (bounds.t - p.q.0[0].1);
            let line = Rule {
                m: 0.,
                b: line_y,
                colour: super::super::unit([1.; 3]),
                tolerance: 0.,
                max_density: 0.,
                noise: 1.,
                separation: 0.,
                profile_only: true,
            };
            let bare = p
                .bare_sections(&line)
                .expect("both ends expose the same printed stripe");
            let density: Vec<_> = p.ink.iter().map(|v| v[0].max(v[1]).max(v[2])).collect();
            let fitted = trim_across_paper(&p, &line, &bare, &density, true, [3, 2]);
            if crossing_shade.is_some() {
                assert!(
                    fitted.is_none(),
                    "a stroke continues below the printed line"
                );
            } else {
                let result = fitted.expect("visible paper between the two optical shoulders");
                let bottom = bounds.t - p.q.0[0].1 + result.0[2].1;
                assert!((68. ..70.).contains(&bottom), "bottom at {bottom}");
            }
        }
    }

    #[test]
    fn isolated_paper_grain_requires_matching_samples_on_both_sides() {
        let writing = WritingFrame::Page(test_direction(0.));
        let bounds = Bounds {
            l: 42.,
            r: 106.,
            // A cut from y=76 to y=61.5 is within the allowed fraction of
            // this crop's height in every case, including the clean control.
            t: 28.,
            b: 76.,
        };
        let mut form = RgbImage::from_pixel(160, 100, Rgb([218; 3]));
        for x in 10..151 {
            for y in 65..=67 {
                form.put_pixel(x, y, Rgb([70; 3]));
            }
        }
        for x in [46, 63, 81, 98] {
            for dx in 0..4 {
                for y in 40..61 {
                    form.put_pixel(x + dx, y, Rgb([40; 3]));
                }
            }
        }
        for (grains, expect_cut) in [
            (&[][..], true),
            (&[(33, 73), (86, 73)][..], false),
            (&[(33, 73), (86, 73), (115, 73)][..], true),
            (&[(33, 73), (86, 73), (115, 73), (86, 74)][..], false),
        ] {
            let mut photo = form.clone();
            for &(x, y) in grains {
                photo.put_pixel(x, y, Rgb([209; 3]));
            }
            let patch = Patch::sample(&photo, writing, bounds.quad()).unwrap();
            // The page frame has its own origin. Locate the printed row using
            // the same photographed corner in both coordinate systems.
            let photo_top = bounds.t - patch.q.0[0].1;
            let y0 = 66. - photo_top;
            let margin_x = patch.q.0[0].0 as usize - 4;
            assert_eq!(
                patch.pixels[y0.round() as usize * patch.w + margin_x],
                [70; 3]
            );
            let rule = Rule {
                m: 0.,
                b: y0,
                noise: 1.,
                colour: super::super::unit([1.; 3]),
                max_density: 300.,
                tolerance: 8.,
                separation: 80.,
                profile_only: false,
            };
            let bare: Vec<_> = (0..patch.w * patch.h)
                .map(|i| ((i / patch.w) as f32 - y0).abs() <= 1.)
                .collect();
            let fit = trim(&patch, &rule, &bare);
            assert_eq!(fit.is_some(), expect_cut, "grain samples {grains:?}");
            if let Some(q) = fit {
                assert!((61. ..64.).contains(&(q.0[2].1 + photo_top)));
            }
        }
    }

    #[test]
    fn a_detached_rule_can_leave_the_box_while_a_faint_crossing_stays() {
        let writing = WritingFrame::Page(test_direction(0.));
        for mirrored in [false, true] {
            let y = |v: u32| if mirrored { 99 - v } else { v };
            let mut photo = RgbImage::from_pixel(160, 100, Rgb([218; 3]));
            for x in 12..147 {
                for v in 65..=67 {
                    photo.put_pixel(x, y(v), Rgb([74; 3]));
                }
            }
            for x in [44, 62, 80, 96] {
                for dx in 0..4 {
                    for v in 40..61 {
                        photo.put_pixel(x + dx, y(v), Rgb([30, 45, 113]));
                    }
                }
            }
            let q = Bounds {
                l: 42.,
                r: 102.,
                t: y(37).min(y(68)) as f32,
                b: 1. + y(37).max(y(68)) as f32,
            }
            .quad();
            for pencil in [None, Some(193), Some(206)] {
                let mut page = photo.clone();
                if let Some(shade) = pencil {
                    // The print stays intact where faint pencil crosses it. The
                    // palest continuation only appears in the raw paper samples.
                    for v in (60..=69).filter(|v| !(65..=67).contains(v)) {
                        page.put_pixel(63, y(v), Rgb([shade; 3]));
                    }
                }
                let p = Patch::sample(&page, writing, q).unwrap();
                let start = y(65).min(y(67)) as f32 - (q.0[0].1 - p.q.0[0].1);
                let line = Rule {
                    m: 0.,
                    b: start + 1.,
                    noise: 1.,
                    colour: super::super::unit([1.; 3]),
                    max_density: 300.,
                    tolerance: 8.,
                    separation: 80.,
                    profile_only: false,
                };
                let mask = (0..p.w * p.h)
                    .map(|i| {
                        let y = (i / p.w) as f32;
                        // The colour estimate misses the middle of the solid
                        // line in part of the field. Its photographed ink is continuous.
                        y >= start && y <= start + 2. && !(y == start + 1. && i % p.w > p.w / 2)
                    })
                    .collect::<Vec<_>>();
                let fit = trim(&p, &line, &mask);
                if pencil.is_some() {
                    assert!(fit.is_none(), "a faint stroke reaches the printed line");
                } else {
                    let fit = fit.unwrap();
                    let offset = q.0[0].1 - p.q.0[0].1;
                    let edge = fit.0[if mirrored { 0 } else { 2 }].1 + offset;
                    assert!((edge - y(60) as f32).abs() <= 2.5, "{edge}");
                    assert_eq!(
                        fit.0[if mirrored { 2 } else { 0 }],
                        p.q.0[if mirrored { 2 } else { 0 }]
                    );
                }
            }
        }
    }
}
