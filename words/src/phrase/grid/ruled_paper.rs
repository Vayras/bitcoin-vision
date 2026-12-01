//! Fit the final crop to handwritten ink measured against the surrounding paper.
//! Straight lines visible outside the words provide independent evidence of print.
use super::{Bounds, Quad, WritingFrame, paper_margin, paper_surface::PaperGrid};
use image::RgbImage;
use imageproc::hough;

mod handwriting;
mod tangents;
mod word_body;

type Offset = (i32, i32);
type Colour = [u8; 3];

/// Signed perpendicular distances in native photo pixels. Positive is inside.
struct Sides([(f32, f32, f32); 4]);

impl Sides {
    fn new(q: Quad) -> Option<Self> {
        let mut edges = [(0., 0., 0.); 4];
        for (i, edge) in edges.iter_mut().enumerate() {
            let ((x, y), (u, v)) = (q.0[i], q.0[(i + 1) % 4]);
            let (dx, dy) = (u - x, v - y);
            let len = dx.hypot(dy);
            if !len.is_finite() || len < 2. {
                return None;
            }
            *edge = (-dy / len, dx / len, (dy * x - dx * y) / len);
        }
        Some(Self(edges))
    }

    fn gap(&self, x: f32, y: f32) -> f32 {
        self.0
            .iter()
            .map(|&(a, b, c)| a * x + b * y + c)
            .fold(f32::INFINITY, f32::min)
    }

    fn clip(&self, mut polygon: Vec<(f32, f32)>) -> Vec<(f32, f32)> {
        for (a, b, c) in self.0 {
            let Some(mut last) = polygon.last().copied() else {
                break;
            };
            let mut last_gap = a * last.0 + b * last.1 + c;
            let mut clipped = Vec::with_capacity(polygon.len() + 1);
            for point in polygon {
                let gap = a * point.0 + b * point.1 + c;
                if (gap < 0.) != (last_gap < 0.) {
                    let t = last_gap / (last_gap - gap);
                    clipped.push((
                        last.0 + t * (point.0 - last.0),
                        last.1 + t * (point.1 - last.1),
                    ));
                }
                if gap >= 0. {
                    clipped.push(point);
                }
                last = point;
                last_gap = gap;
            }
            polygon = clipped;
        }
        polygon
    }
}

fn margins(bounds: Bounds, pad: f32, w: u32, h: u32) -> (u32, u32, u32, u32) {
    (
        (bounds.l - pad).floor().clamp(0., w as f32) as u32,
        (bounds.t - pad).floor().clamp(0., h as f32) as u32,
        (bounds.r + pad).ceil().clamp(0., w as f32) as u32,
        (bounds.b + pad).ceil().clamp(0., h as f32) as u32,
    )
}

const LINE_ANGLE_RANGE: i32 = 12;

fn line_directions(photo: &RgbImage, words: &[Quad], height: f32, angle: f32) -> Vec<(f32, usize)> {
    let scale = (640. / photo.width().max(photo.height()) as f32).min(1.);
    let w = (photo.width() as f32 * scale).round() as u32;
    let h = (photo.height() as f32 * scale).round() as u32;
    if w.min(h) < 16 || height * scale < 4. {
        return Vec::new();
    }
    let small = image::imageops::thumbnail(photo, w, h);
    let mut edges = imageproc::edges::canny(&image::imageops::grayscale(&small), 14., 32.);
    // A long crossbar or a row of letter tops must not vote for a paper line.
    let mut mask = vec![0; (w * h) as usize];
    for word in words {
        let q = Quad(word.0.map(|(x, y)| (x * scale, y * scale)));
        let (l, t, r, b) = margins(Bounds::of(&q), height * scale, w, h);
        for y in t..b {
            for x in l..r {
                let i = (y * w + x) as usize;
                if crate::split::inside(&q.0, x as f32 + 0.5, y as f32 + 0.5) {
                    mask[i] = 2;
                } else if mask[i] == 0 {
                    mask[i] = 1;
                }
            }
        }
    }
    for (pixel, region) in edges.pixels_mut().zip(mask) {
        if region != 1 {
            pixel[0] = 0;
        }
    }
    let lines = hough::detect_lines(
        &edges,
        hough::LineDetectionOptions {
            vote_threshold: (1.1 * height * scale).round().max(18.) as u32,
            suppression_radius: 2,
        },
    );
    let mut offsets: [Vec<f32>; 180] = std::array::from_fn(|_| Vec::new());
    for line in lines {
        offsets[line.angle_in_degrees as usize].push(line.r);
    }
    let pitch = (0.20 * height * scale).max(4.);
    let counts = offsets.map(|mut positions| {
        positions.sort_unstable_by(f32::total_cmp);
        let mut last = f32::NEG_INFINITY;
        positions
            .into_iter()
            .filter(|&r| {
                if r - last < pitch {
                    return false;
                }
                last = r;
                true
            })
            .count()
    });
    // The Hough angle is the normal in photo coordinates. The page frame
    // maps its writing axis to the photo by rotating through minus 'angle'.
    [90. - angle, -angle]
        .into_iter()
        .filter_map(|normal| {
            let centre = normal.round() as i32;
            let best = (centre - LINE_ANGLE_RANGE..=centre + LINE_ANGLE_RANGE)
                .max_by_key(|a| (counts[a.rem_euclid(180) as usize], -(a - centre).abs()))?;
            let count = counts[best.rem_euclid(180) as usize];
            (count >= 3).then_some(((best as f32 - 90.).to_radians(), count))
        })
        .collect()
}

struct Patch {
    origin: (u32, u32),
    w: usize,
    h: usize,
    ink: Vec<Colour>,
}

fn pigment(background: [f32; 3], pixel: Colour) -> Colour {
    std::array::from_fn(|c| {
        (255. * (background[c] - f32::from(pixel[c])) / background[c].max(32.)).round() as u8
    })
}

impl Patch {
    fn new(photo: &RgbImage, q: Quad, height: f32) -> Option<Self> {
        let (l, t, r, b) = margins(
            Bounds::of(&q),
            1.5 * height + 8.,
            photo.width(),
            photo.height(),
        );
        let (w, h) = ((r - l) as usize, (b - t) as usize);
        if w == 0 || h == 0 || w.checked_mul(h)? > crate::read_budget::MAX_READ_PIXELS as usize {
            return None;
        }
        let grid = PaperGrid::sample(
            photo,
            (l, t),
            w,
            h,
            (0.20 * height).round().max(4.) as usize,
            (0.5 * height).round() as i32,
        );
        let mut ink = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let paper = grid.at(x, y);
                let source = photo.get_pixel(l + x as u32, t + y as u32);
                ink.push(pigment(paper, source.0));
            }
        }
        Some(Self {
            origin: (l, t),
            w,
            h,
            ink,
        })
    }

    fn at(&self, x: i32, y: i32) -> Option<Colour> {
        (x >= 0 && y >= 0 && x < self.w as i32 && y < self.h as i32)
            .then(|| self.ink[y as usize * self.w + x as usize])
    }
}

fn strongest(rgb: Colour) -> u8 {
    rgb[0].max(rgb[1]).max(rgb[2])
}
fn mean(rgb: Colour) -> f32 {
    (u32::from(rgb[0]) + u32::from(rgb[1]) + u32::from(rgb[2])) as f32 / 3.
}

struct Profile {
    shoulders: [Offset; 2],
    stations: [[Offset; 7]; 10],
}

impl Profile {
    fn new(angle: f32, height: f32) -> Self {
        let (s, c) = angle.sin_cos();
        let offset = |along: f32, across: f32| {
            (
                (along * c - across * s).round() as i32,
                (along * s + across * c).round() as i32,
            )
        };
        let flank = (0.07 * height).clamp(3., 7.);
        Self {
            shoulders: [-flank, flank].map(|v| offset(0., v)),
            stations: [
                -1.4, -0.86, -0.65, -0.43, -0.25, 0.25, 0.43, 0.65, 0.86, 1.4,
            ]
            .map(|away| [-2., -1., 0., 1., 2., -flank, flank].map(|v| offset(away * height, v))),
        }
    }

    // Compare the pixel with the pigment of the same stripe on both
    // sides. A station can be hidden by handwriting or fall off the photo.
    fn printed_ridge(
        &self,
        patch: &Patch,
        x: i32,
        y: i32,
        pixel: Colour,
        gap: &impl Fn(i32, i32) -> f32,
        paper_tone: Option<&dyn Fn(Colour) -> bool>,
    ) -> Option<bool> {
        let read = |(dx, dy): Offset| patch.at(x + dx, y + dy);
        let dark = mean(pixel);
        let transverse_is_paper = self
            .shoulders
            .into_iter()
            .all(|p| read(p).is_some_and(|c| mean(c) < 0.75 * dark));
        if paper_tone.is_some() && !transverse_is_paper {
            return None;
        }
        let mut samples = [[0; 10]; 3];
        let mut observed = 0;
        let mut sides = [0; 2];
        let mut distant = 0;
        let mut exposed = false;
        let mut matching_tone = [0; 2];
        let mut distant_matches = 0;
        'station: for (i, station) in self.stations.iter().enumerate() {
            let Some(mut ridge) = read(station[0]) else {
                continue;
            };
            for &p in &station[1..5] {
                let Some(sample) = read(p) else {
                    continue 'station;
                };
                if mean(sample) > mean(ridge) {
                    ridge = sample;
                }
            }
            let (Some(a), Some(b)) = (read(station[5]), read(station[6])) else {
                continue;
            };
            if mean(ridge) <= (mean(a).max(mean(b)) + 6.).max(9.) {
                continue;
            }
            for c in 0..3 {
                samples[c][observed] = ridge[c];
            }
            sides[i / 5] += 1;
            distant += usize::from(i < 2 || i >= 8);
            if let Some(is_paper) = paper_tone {
                let tolerance = 7. + 0.14 * f32::from(strongest(pixel));
                if (0..3).all(|c| f32::from(pixel[c].abs_diff(ridge[c])) <= tolerance)
                    && is_paper(ridge)
                {
                    matching_tone[i / 5] += 1;
                    distant_matches += usize::from(i <= 2 || i >= 7);
                }
            }
            let (dx, dy) = station[2];
            exposed |= gap(x + dx, y + dy) < -2.;
            observed += 1;
        }
        if observed < 6 || sides.iter().any(|&n| n < 2) || distant < 2 || !exposed {
            return None;
        }
        // A local direction must trace the same pale pigment in the photo,
        // including distant samples and observations on both sides of the word edge.
        if paper_tone.is_some()
            && (matching_tone.contains(&0)
                || matching_tone.iter().sum::<usize>() < 3
                || distant_matches < 2)
        {
            return None;
        }
        let reference = samples.map(|mut a| {
            a[..observed].sort_unstable();
            (f32::from(a[(observed - 1) / 2]) + f32::from(a[observed / 2])) * 0.5
        });
        let p = pixel.map(f32::from);
        let magnitude = reference.iter().map(|v| v * v).sum::<f32>();
        if magnitude < 16. {
            return None;
        }
        let scale = (0..3).map(|c| p[c] * reference[c]).sum::<f32>() / magnitude;
        let residual = (0..3)
            .map(|c| (p[c] - scale * reference[c]).powi(2))
            .sum::<f32>();
        (scale <= 1.20 && residual <= (9. + 0.10 * dark).powi(2)).then_some(transverse_is_paper)
    }
}

/// Paper lines witnessed on both sides of the writing, in patch coordinates.
/// Use the same observations when fitting a stripe and when assigning a stroke.
struct Ruling {
    left: i32,
    top: i32,
    width: usize,
    height: usize,
    floor: u8,
    exposed: Vec<bool>,
}

impl Ruling {
    fn index(&self, x: i32, y: i32) -> Option<usize> {
        let (u, v) = ((x - self.left) as usize, (y - self.top) as usize);
        (u < self.width && v < self.height).then(|| v * self.width + u)
    }

    fn exposed_at(&self, x: i32, y: i32) -> bool {
        self.index(x, y).is_some_and(|i| self.exposed[i])
    }

    fn paper_at(&self, patch: &Patch, pen: &handwriting::PageInk, x: i32, y: i32) -> bool {
        let (u, v) = (x - patch.origin.0 as i32, y - patch.origin.1 as i32);
        self.index(u, v).is_some_and(|i| {
            self.exposed[i]
                || patch.at(u, v).is_some_and(|pixel| {
                    strongest(pixel) <= self.floor && pen.strength(pixel) <= 0.
                })
        })
    }
}

fn measure_ruling(patch: &Patch, q: Quad, height: f32, profiles: &[Profile]) -> Option<Ruling> {
    let origin = patch.origin;
    let local = Quad(q.0.map(|(x, y)| (x - origin.0 as f32, y - origin.1 as f32)));
    let edges = Sides::new(local)?;
    let gap = |x: i32, y: i32| edges.gap(x as f32 + 0.5, y as f32 + 0.5);
    let bounds = Bounds::of(&local);
    let (l, t, r, b) = margins(bounds, 0.38 * height, patch.w as u32, patch.h as u32);
    let mut paper = [0usize; 256];
    let mut word = [0usize; 256];
    for y in (t..b).step_by(2) {
        for x in (l..r).step_by(2) {
            let d = gap(x as i32, y as i32);
            let value = strongest(patch.ink[y as usize * patch.w + x as usize]) as usize;
            if d >= 0. {
                word[value] += 1;
            } else if d < -0.12 * height {
                paper[value] += 1;
            }
        }
    }
    let paper_samples = paper.iter().sum::<usize>();
    let word_samples = word.iter().sum::<usize>();
    if paper_samples < 40 || word_samples < 40 {
        return None;
    }
    let rank = (paper_samples - 1) * 35 / 100;
    let quiet = paper_margin::percentile(&paper, rank);
    let mut deviations = [0usize; 256];
    for (v, n) in paper.iter().enumerate() {
        deviations[v.abs_diff(quiet)] += n;
    }
    let floor = (quiet + 3 * paper_margin::percentile(&deviations, rank)).clamp(7, 16) as u8;
    let pen = paper_margin::percentile(&word, (word_samples - 1) * 96 / 100) as u8;
    if pen < 6 * floor || pen < 65 {
        return None;
    }
    let core = (0.43 * f32::from(pen)).max(51.) as u8;
    // Observe both sides of a possible corner pivot, including the fringe of a stripe.
    let reach = (height * 0.18).min(12.) + 10.;
    let (l, t, r, b) = margins(bounds, reach, patch.w as u32, patch.h as u32);
    let (l, t, r, b) = (l as i32, t as i32, r as i32, b as i32);
    let w = (r - l) as usize;
    let mut bare = vec![0u8; w * (b - t) as usize];
    let mut near_pen = vec![false; bare.len()];
    let mut observed = 0;
    for y in t..b {
        for x in l..r {
            let k = (y - t) as usize * w + (x - l) as usize;
            let rgb = patch.ink[y as usize * patch.w + x as usize];
            let v = strongest(rgb);
            if v < floor {
                continue;
            }
            near_pen[k] = (-2..=2).any(|dy| {
                (-2..=2).any(|dx| {
                    dx * dx + dy * dy <= 5
                        && patch
                            .at(x + dx, y + dy)
                            .is_some_and(|p| strongest(p) >= core)
                })
            });
            if !near_pen[k] && {
                let mut seen = profiles
                    .iter()
                    .filter_map(|p| p.printed_ridge(patch, x, y, rgb, &gap, None));
                // At a grid intersection the perpendicular line fills the
                // shoulders. Both lines must independently explain the pigment.
                seen.next()
                    .is_some_and(|clear| clear || seen.next().is_some())
            } {
                bare[k] = v;
                if gap(x, y) >= 0. {
                    observed += 1;
                }
            }
        }
    }
    if (observed as f32) < 0.35 * height {
        return None;
    }
    let mut exposed = vec![false; bare.len()];
    for y in t..b {
        for x in l..r {
            let i = (y - t) as usize * w + (x - l) as usize;
            let value = strongest(patch.ink[y as usize * patch.w + x as usize]);
            if near_pen[i] || value < floor {
                continue;
            }
            // A thin printed stripe has an antialiased fringe of the same ink.
            let mut print = 0;
            for yy in (y - 2).max(t)..=(y + 2).min(b - 1) {
                for xx in (x - 2).max(l)..=(x + 2).min(r - 1) {
                    print = print.max(bare[(yy - t) as usize * w + (xx - l) as usize]);
                }
            }
            exposed[i] = print > 0 && f32::from(value) <= 1.2 * f32::from(print) + 5.;
        }
    }
    Some(Ruling {
        left: l,
        top: t,
        width: w,
        height: (b - t) as usize,
        floor,
        exposed,
    })
}

fn word_height(writing: WritingFrame, words: &[Quad]) -> Option<f32> {
    if !writing.shared() || words.len() < 4 {
        return None;
    }
    let mut heights: Vec<_> = words.iter().map(|q| writing.frame_of(q).h).collect();
    let n = heights.len() / 2;
    let height = *heights.select_nth_unstable_by(n, f32::total_cmp).1;
    (height.is_finite() && height >= 12.).then_some(height)
}

/// Test a faint mark just outside the word against the pigment on a measured
/// paper line. Close to a letter or grid crossing the shoulders of that line
/// can be obscured. Two nearby samples must each match distant stations on
/// both sides of the mark.
fn on_printed_stripe(
    patch: &Patch,
    x: i32,
    y: i32,
    pixel: Colour,
    profiles: &[Profile],
    gap: &impl Fn(i32, i32) -> f32,
    paper_tone: Option<&dyn Fn(Colour) -> bool>,
) -> bool {
    let mut witnesses = 0;
    for dy in -2..=2 {
        for dx in -2..=2 {
            if dx * dx + dy * dy > 4 {
                continue;
            }
            let (u, v) = (x + dx, y + dy);
            let Some(sample) = patch.at(u, v) else {
                continue;
            };
            let peak = strongest(sample);
            let tolerance = 7. + 0.12 * f32::from(peak);
            if peak < 7
                || (0..3).any(|c| f32::from(pixel[c].abs_diff(sample[c])) > tolerance)
                || paper_tone.is_some_and(|is_paper| !is_paper(sample))
            {
                continue;
            }
            if profiles.iter().any(|p| {
                p.printed_ridge(patch, u, v, sample, gap, paper_tone)
                    .is_some()
            }) {
                witnesses += 1;
                if witnesses == 2 {
                    return true;
                }
            }
        }
    }
    false
}

struct RuledPage<'a> {
    photo: &'a RgbImage,
    words: &'a [Quad],
    height: f32,
    pen: handwriting::PageInk,
    profiles: Vec<Profile>,
    local_profiles: Vec<Profile>,
}

impl<'a> RuledPage<'a> {
    fn measure(photo: &'a RgbImage, writing: WritingFrame, words: &'a [Quad]) -> Option<Self> {
        let height = word_height(writing, words)?;
        let pen = handwriting::PageInk::measure(photo, words, height)?;
        let directions = line_directions(photo, words, height, writing.angle_or(0.));
        let profiles = directions
            .iter()
            .map(|&(a, _)| Profile::new(a, height))
            .collect();
        let local_profiles = directions
            .iter()
            .flat_map(|&(a, _)| {
                (-LINE_ANGLE_RANGE..=LINE_ANGLE_RANGE)
                    .step_by(3)
                    .filter(|&d| d != 0)
                    .map(move |d| Profile::new(a + (d as f32).to_radians(), height))
            })
            .collect();
        Some(Self {
            photo,
            words,
            height,
            pen,
            profiles,
            local_profiles,
        })
    }

    fn field(&self, i: usize) -> Option<(Patch, Option<Ruling>)> {
        if !self.pen.reliable(i) {
            return None;
        }
        let word = self.words[i];
        let patch = Patch::new(self.photo, word, self.height)?;
        let ruling = measure_ruling(&patch, word, self.height, &self.profiles);
        Some((patch, ruling))
    }

    fn fit_word(&self, i: usize, reach: f32, permits: impl Fn(Quad) -> bool) -> Option<Quad> {
        let q = self.words[i];
        let (patch, ruling) = self.field(i)?;
        let mut sites = self
            .pen
            .sites(&patch, self.words, i, q, self.height, ruling.as_ref())?;
        let (ox, oy) = (patch.origin.0 as f32, patch.origin.1 as f32);
        let local = Sides::new(Quad(q.0.map(|(x, y)| (x - ox, y - oy))))?;
        let gap = |x: i32, y: i32| local.gap(x as f32 + 0.5, y as f32 + 0.5);
        let is_paper_tone = |rgb| self.pen.strength(rgb) <= 0.;
        let mut uncertain = Vec::new();
        let outside = std::mem::take(&mut sites.outside);
        for p in outside {
            let (x, y) = ((p.x - ox).floor() as i32, (p.y - oy).floor() as i32);
            let d = gap(x, y);
            let pigment = patch.at(x, y).filter(|&rgb| is_paper_tone(rgb));
            if let Some(rgb) = pigment.filter(|_| d < 0. && d >= -reach - 1.) {
                if !on_printed_stripe(&patch, x, y, rgb, &self.profiles, &gap, None) {
                    uncertain.push((p, x, y, rgb, d));
                }
            } else {
                sites.outside.push(p);
            }
        }
        let fixed = sites.outside.len();
        sites.outside.extend(uncertain.iter().map(|v| v.0));
        let fit = |sites: &handwriting::Sites, r| {
            tangents::fit_corners(q, sites, self.height, r).filter(|&cut| permits(cut))
        };
        let standard = fit(&sites, reach);
        if standard.is_some() || reach == 0. {
            return standard;
        }
        let inside = fit(&sites, 0.);
        if inside.is_some() || uncertain.is_empty() {
            return inside;
        }
        // A printed line can change slope across a perspective photo. Seek
        // local evidence only for pixels that would actually enter the crop.
        sites.outside.truncate(fixed);
        let candidate = fit(&sites, reach)?;
        let edges = Sides::new(candidate)?;
        let clear = uncertain.iter().all(|&(p, x, y, rgb, prior)| {
            edges.gap(p.x, p.y) <= prior.max(-0.5) + 0.006
                || self.local_profiles.iter().any(|profile| {
                    on_printed_stripe(
                        &patch,
                        x,
                        y,
                        rgb,
                        std::slice::from_ref(profile),
                        &gap,
                        Some(&is_paper_tone),
                    )
                })
        });
        clear.then_some(candidate)
    }
}

/// The pen and ruling belong to a particular set of word boxes. Both fits
/// can share the measurement until a recovered stroke changes that set.
pub(in crate::phrase) fn fit_reader_boxes(
    photo: &RgbImage,
    writing: WritingFrame,
    words: &[Quad],
    permits: impl Fn(usize, Quad) -> bool,
) -> (Vec<Quad>, Vec<Quad>) {
    let Some(page) = RuledPage::measure(photo, writing, words) else {
        return (words.to_vec(), words.to_vec());
    };
    let tips = word_body::recover(&page, writing, &permits);
    let crops = if tips == words {
        fit_final_words(&page, permits)
    } else if let Some(changed) = RuledPage::measure(photo, writing, &tips) {
        fit_final_words(&changed, permits)
    } else {
        tips.clone()
    };
    (tips, crops)
}

fn fit_final_words(page: &RuledPage<'_>, permits: impl Fn(usize, Quad) -> bool) -> Vec<Quad> {
    let words = page.words;
    if page.profiles.is_empty() {
        return words.to_vec();
    }
    let reach = (0.18 * page.height).min(12.);
    let fit_word = |i, r| page.fit_word(i, r, |q| permits(i, q));
    let proposals: Vec<_> = words
        .iter()
        .enumerate()
        .map(|(i, &q)| fit_word(i, reach).unwrap_or(q))
        .collect();
    let fields: Vec<_> = words.iter().map(|_| std::cell::OnceCell::new()).collect();
    let field = |i: usize| {
        fields[i]
            .get_or_init(|| {
                let (patch, ruling) = page.field(i)?;
                Some((patch, ruling?))
            })
            .as_ref()
    };
    proposals
        .iter()
        .enumerate()
        .map(|(i, &fit)| {
            let q = words[i];
            if fit == q {
                return q;
            }
            let Some(old) = Sides::new(q) else { return q };
            // Check each neighbor in both snapshots. If either proposal falls back
            // its replacement is inside the original box, which was also checked.
            let conflicts = |j, peer| {
                if !adds_overlap(&old, fit, peer) {
                    return false;
                }
                let Some(((patch, ruling), (other, other_ruling))) = field(i).zip(field(j)) else {
                    return true;
                };
                !shared_pixels_are_clear(&old, fit, peer, |x, y| {
                    ruling.paper_at(patch, &page.pen, x, y)
                        && other_ruling.paper_at(other, &page.pen, x, y)
                })
            };
            let blocked = words
                .iter()
                .zip(&proposals)
                .enumerate()
                .any(|(j, (&before, &after))| {
                    i != j && (conflicts(j, before) || (after != before && conflicts(j, after)))
                });
            if blocked {
                fit_word(i, 0.).unwrap_or(q)
            } else {
                fit
            }
        })
        .collect()
}

/// Check the source pixels a moving corner would newly share with another
/// crop. Half the diagonal covers every unit pixel square touched by an edge.
fn shared_pixels_are_clear(
    old: &Sides,
    candidate: Quad,
    peer: Quad,
    clear: impl Fn(i32, i32) -> bool,
) -> bool {
    let (Some(fit), Some(neighbor)) = (Sides::new(candidate), Sides::new(peer)) else {
        return false;
    };
    let bounds = Bounds::from_points(&neighbor.clip(candidate.0.to_vec()));
    let radius = std::f32::consts::FRAC_1_SQRT_2;
    for y in (bounds.t - radius).floor() as i32..=(bounds.b + radius).ceil() as i32 {
        for x in (bounds.l - radius).floor() as i32..=(bounds.r + radius).ceil() as i32 {
            let (u, v) = (x as f32 + 0.5, y as f32 + 0.5);
            if old.gap(u, v) <= radius
                && fit.gap(u, v) >= -radius
                && neighbor.gap(u, v) >= -radius
                && !clear(x, y)
            {
                return false;
            }
        }
    }
    true
}

/// The intersection of the proposed box and its peer is convex. The old
/// enclosure must already contain every vertex of that intersection.
fn adds_overlap(old: &Sides, proposed: Quad, peer: Quad) -> bool {
    if !Bounds::of(&proposed).overlap(Bounds::of(&peer)) {
        return false;
    }
    let Some(sides) = Sides::new(peer) else {
        return true;
    };
    sides
        .clip(proposed.0.to_vec())
        .iter()
        .any(|&(x, y)| old.gap(x, y) < -0.001)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn a_printed_grid_crossing_and_a_nearby_pen_stroke_have_distinct_evidence() {
        let w = 180;
        let h = 120;
        let stripe = [45, 42, 12];
        let pen = [132, 146, 38];
        let mut patch = Patch {
            origin: (0, 0),
            w,
            h,
            ink: vec![[0; 3]; w * h],
        };
        for y in 0..h {
            for x in 0..w {
                if (49..=50).contains(&y) || (80..=81).contains(&x) {
                    patch.ink[y * w + x] = stripe;
                }
            }
        }
        for y in 50..80 {
            patch.ink[y * w + 84] = pen;
        }
        patch.ink[42 * w + 72] = stripe;
        let profiles = [
            Profile::new(0., 30.),
            Profile::new(std::f32::consts::FRAC_PI_2, 30.),
        ];
        let word = Sides::new(Quad([(63., 53.), (101., 53.), (101., 89.), (63., 89.)])).unwrap();
        let gap = |x: i32, y: i32| word.gap(x as f32 + 0.5, y as f32 + 0.5);
        assert!(on_printed_stripe(
            &patch, 81, 50, stripe, &profiles, &gap, None
        ));
        assert!(!on_printed_stripe(
            &patch, 84, 50, pen, &profiles, &gap, None
        ));
        assert!(!on_printed_stripe(
            &patch, 72, 42, stripe, &profiles, &gap, None
        ));
    }

    #[test]
    fn a_tilted_printed_line_must_match_across_the_word_edge() {
        let w = 220;
        let h = 220;
        let stripe = [40, 36, 19];
        let mut patch = Patch {
            origin: (0, 0),
            w,
            h,
            ink: vec![[0; 3]; w * h],
        };
        let inclination = 9_f32.to_radians();
        for y in 0..h {
            let center = (110. + (110. - y as f32) * inclination.tan()).round() as usize;
            for x in center - 1..=center + 1 {
                patch.ink[y * w + x] = stripe;
            }
        }
        // Two isolated marks have the same pigment as the line.
        patch.ink[110 * w + 135] = stripe;
        patch.ink[109 * w + 135] = stripe;
        let global = -std::f32::consts::FRAC_PI_2;
        let primary = [Profile::new(global, 58.)];
        let local = [Profile::new(global + inclination, 58.)];
        let gap = |_: i32, y: i32| (y - 112) as f32;
        let paper_tone = |v| v == stripe;
        assert!(!on_printed_stripe(
            &patch, 110, 110, stripe, &primary, &gap, None
        ));
        assert!(on_printed_stripe(
            &patch,
            110,
            110,
            stripe,
            &local,
            &gap,
            Some(&paper_tone)
        ));
        assert!(!on_printed_stripe(
            &patch,
            135,
            110,
            stripe,
            &local,
            &gap,
            Some(&paper_tone)
        ));
        assert!(!on_printed_stripe(
            &patch,
            110,
            110,
            stripe,
            &local,
            &gap,
            Some(&|_| false)
        ));
    }

    #[test]
    fn a_pivot_can_remove_old_overlap_but_cannot_add_overlap_between_two_moving_boxes() {
        let old = Quad([(0., 10.), (90., 10.), (90., 40.), (0., 40.)]);
        let fit = Quad([(3., 10.), (85., 10.), (85., 46.), (3., 29.)]);
        let sides = Sides::new(old).unwrap();
        let before = Quad([(55., 48.), (98., 48.), (98., 67.), (55., 67.)]);
        let toward = Quad([(55., 47.), (95., 40.), (95., 67.), (55., 64.)]);
        let old_crossing = Quad([(2., 25.), (18., 25.), (18., 52.), (2., 52.)]);
        assert!(!adds_overlap(&sides, fit, before));
        assert!(!adds_overlap(&sides, fit, old_crossing));
        assert!(adds_overlap(&sides, fit, toward));
    }

    #[test]
    fn only_confirmed_paper_can_be_shared_with_the_next_reader_crop() {
        let word = Quad([(0., 0.), (30., 0.), (30., 12.), (0., 12.)]);
        let fit = Quad([(0., 0.), (30., 0.), (30., 16.), (0., 8.)]);
        let next = Quad([(23., 13.), (36., 13.), (36., 28.), (23., 28.)]);
        let old = Sides::new(word).unwrap();
        assert!(adds_overlap(&old, fit, next));
        assert!(shared_pixels_are_clear(&old, fit, next, |_, _| true));
        assert!(!shared_pixels_are_clear(&old, fit, next, |x, y| (x, y) != (29, 14)));
        assert!(shared_pixels_are_clear(&old, fit, next, |x, y| (x, y) != (27, 18)));
    }

    #[test]
    fn a_single_underline_does_not_establish_a_ruled_page() {
        let photo = RgbImage::from_fn(390, 190, |_, y| {
            Rgb(if y == 75 { [40; 3] } else { [223; 3] })
        });
        let words = [(20., 30.), (200., 30.), (20., 110.), (200., 110.)]
            .map(|(x, y)| Quad([(x, y), (x + 130., y), (x + 130., y + 44.), (x, y + 44.)]));
        let writing = WritingFrame::Page(crate::page_frame::test_direction(0.));
        assert!(line_directions(&photo, &words, 44., 0.).is_empty());
        let (tips, crops) = fit_reader_boxes(&photo, writing, &words, |_, _| true);
        assert_eq!(tips, words);
        assert_eq!(crops, words);
    }
}
