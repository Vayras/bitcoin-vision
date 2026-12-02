//! Estimate the writer's pigment from several fields on the same sheet. The two
//! observations for each field are the lettering and the exposed paper immediately
//! around it, including any ruling. Samples from other words never stand for paper.
use super::super::ink_width::label_components;
use super::{
    Bounds, Colour, PaperGrid, Patch, Quad, Ruling, Sides, margins, mean, pigment, strongest,
};
use image::{GrayImage, RgbImage};
use imageproc::distance_transform::Norm;
use imageproc::morphology::dilate_mut;
use imageproc::point::Point;

type Vector = [f32; 3];

fn dot(a: Vector, b: Vector) -> f32 {
    a.into_iter().zip(b).map(|(a, b)| a * b).sum()
}

fn unit(v: Vector) -> Vector {
    let length = dot(v, v).sqrt().max(0.001);
    v.map(|s| s / length)
}

fn quantile(mut values: Vec<f32>, fraction: f32) -> f32 {
    let rank = ((values.len() - 1) as f32 * fraction).round() as usize;
    *values.select_nth_unstable_by(rank, f32::total_cmp).1
}

fn middle(values: &[Vector]) -> Vector {
    std::array::from_fn(|c| quantile(values.iter().map(|v| v[c]).collect(), 0.5))
}

struct Field {
    word: Vec<Colour>,
    surrounding: Vec<Colour>,
    pen: Vector,
    print: Vector,
}

fn dark_band(samples: &[Colour], low: f32, high: f32) -> Vector {
    let brightness: Vec<_> = samples.iter().copied().map(mean).collect();
    let lower = quantile(brightness.clone(), low);
    let upper = quantile(brightness, high);
    middle(
        &samples
            .iter()
            .copied()
            .filter(|&v| (lower..=upper).contains(&mean(v)))
            .map(|v| v.map(f32::from))
            .collect::<Vec<_>>(),
    )
}

impl Field {
    fn sample(photo: &RgbImage, words: &[Quad], index: usize, height: f32) -> Option<Self> {
        let q = words[index];
        let bounds = Bounds::of(&q);
        let (w, h) = photo.dimensions();
        let (x0, y0, x1, y1) = margins(bounds, 1.5 * height + 8., w, h);
        let width = (x1 - x0) as usize;
        let rows = (y1 - y0) as usize;
        if width.checked_mul(rows)? > crate::read_budget::MAX_READ_PIXELS as usize {
            return None;
        }
        let grid = PaperGrid::sample(
            photo,
            (x0, y0),
            width,
            rows,
            (0.20 * height).round().max(4.) as usize,
            (0.5 * height).round() as i32,
        );
        let ring = (0.34 * height).max(5.);
        let (l, t, r, b) = margins(bounds, ring, w, h);
        let sample_bounds = Bounds {
            l: l as f32,
            t: t as f32,
            r: r as f32,
            b: b as f32,
        };
        let others: Vec<_> = words
            .iter()
            .enumerate()
            .filter(|(j, word)| *j != index && sample_bounds.overlap(Bounds::of(word)))
            .filter_map(|(_, word)| Sides::new(*word))
            .collect();
        let sides = Sides::new(q)?;
        let step = (((r - l) as f32 * (b - t) as f32 / 6000.).sqrt().ceil() as usize).max(1);
        let mut word = Vec::new();
        let mut surrounding = Vec::new();
        for (row, y) in (t..b).step_by(step).enumerate() {
            for x in (l.saturating_add((row % step) as u32)..r).step_by(step) {
                let (u, v) = (x as f32 + 0.5, y as f32 + 0.5);
                let d = sides.gap(u, v);
                if d < -ring || (d < 0. && others.iter().any(|peer| peer.gap(u, v) >= 0.)) {
                    continue;
                }
                let rgb = pigment(
                    grid.at((x - x0) as usize, (y - y0) as usize),
                    photo.get_pixel(x, y).0,
                );
                if d >= 0. {
                    word.push(rgb);
                } else {
                    surrounding.push(rgb);
                }
            }
        }
        if word.len() < 80 || surrounding.len() < 80 {
            return None;
        }
        let pen = dark_band(&word, 0.89, 0.984);
        let print = dark_band(&surrounding, 0.97, 0.995);
        Some(Self {
            word,
            surrounding,
            pen,
            print,
        })
    }
}

struct Channel {
    background: f32,
    contrast: f32,
}

#[derive(Clone, Copy, Default)]
struct StrokeSupport {
    dark_core: bool,
    in_word: usize,
    in_peer: usize,
}

impl StrokeSupport {
    fn belongs_to_word(self) -> bool {
        self.in_word >= 12 && self.in_peer == 0
    }

    fn belongs_to_peer(self) -> bool {
        self.in_peer >= 12 && self.in_word == 0
    }
}

pub(super) struct PageInk {
    colour_axis: Vector,
    channels: [Option<Channel>; 2],
    reliable: Vec<bool>,
}

fn responses(rgb: Colour, axis: Vector) -> [f32; 2] {
    [dot(rgb.map(f32::from), axis), f32::from(strongest(rgb))]
}

impl PageInk {
    pub(super) fn measure(photo: &RgbImage, words: &[Quad], height: f32) -> Option<Self> {
        let fields: Vec<_> = (0..words.len())
            .map(|i| Field::sample(photo, words, i, height))
            .collect();
        let tones: Vec<_> = fields.iter().flatten().map(|f| unit(f.pen)).collect();
        if tones.len() < 4 {
            return None;
        }
        let typical = unit(middle(&tones));
        let same_pen =
            |f: &Field| dot(f.pen, f.pen).sqrt() > 38. && dot(unit(f.pen), typical) > 0.964;
        let matching: Vec<_> = fields.iter().flatten().filter(|f| same_pen(f)).collect();
        if matching.len() < 4 || matching.len() * 100 < words.len() * 65 {
            return None;
        }
        let pen = middle(&matching.iter().map(|f| f.pen).collect::<Vec<_>>());
        let print = middle(&matching.iter().map(|f| f.print).collect::<Vec<_>>());
        let print_axis = unit(print);
        let projection = dot(pen, print_axis);
        let residual = std::array::from_fn(|c| pen[c] - projection * print_axis[c]);
        // Use colour only when it distinguishes the ink on independent fields.
        // Black ink on neutral print can still be measured by its density.
        let normalise = |v: Vector| v.map(|c| 255. * c / dot(v, pen).max(1.));
        let distinct = normalise(residual);
        let pen_floor = quantile(
            matching.iter().map(|f| dot(f.pen, distinct)).collect(),
            0.15,
        );
        let print_ceiling = quantile(
            matching.iter().map(|f| dot(f.print, distinct)).collect(),
            0.93,
        );
        let colour_axis = if dot(residual, residual).sqrt() > 20. && pen_floor > print_ceiling + 92.
        {
            distinct
        } else {
            normalise(pen)
        };
        let reliable: Vec<_> = fields
            .iter()
            .map(|field| {
                field.as_ref().is_some_and(|f| {
                    same_pen(f) && (140.25..=420.75).contains(&dot(f.pen, colour_axis))
                })
            })
            .collect();
        let observations: Vec<_> = fields
            .into_iter()
            .zip(&reliable)
            .filter_map(|(field, ok)| field.filter(|_| *ok))
            .map(|f| {
                std::array::from_fn::<_, 2, _>(|c| {
                    let levels = |values: &[Colour], p| {
                        quantile(
                            values
                                .iter()
                                .map(|&v| responses(v, colour_axis)[c])
                                .collect(),
                            p,
                        )
                    };
                    (levels(&f.word, 0.972), levels(&f.surrounding, 0.99))
                })
            })
            .collect();
        if observations.len() < 4 {
            return None;
        }
        let channels = std::array::from_fn(|c| {
            let mut foreground = f32::INFINITY;
            let mut background: f32 = [10.2, 11.5][c];
            for parity in 0..2 {
                let half = observations.iter().skip(parity).step_by(2);
                foreground = foreground.min(quantile(half.clone().map(|v| v[c].0).collect(), 0.20));
                background = background.max(quantile(half.map(|v| v[c].1).collect(), 0.80));
            }
            let contrast = foreground - background;
            (contrast > [71.4, 35.7][c] && foreground > 2. * background).then_some(Channel {
                background,
                contrast,
            })
        });
        channels.iter().any(Option::is_some).then_some(Self {
            colour_axis,
            channels,
            reliable,
        })
    }

    pub(super) fn reliable(&self, index: usize) -> bool {
        self.reliable[index]
    }

    pub(super) fn strength(&self, rgb: Colour) -> f32 {
        responses(rgb, self.colour_axis)
            .into_iter()
            .zip(&self.channels)
            .filter_map(|(value, ch)| ch.as_ref().map(|ch| (value - ch.background) / ch.contrast))
            .fold(f32::NEG_INFINITY, f32::max)
    }

    pub(super) fn sites(
        &self,
        patch: &Patch,
        words: &[Quad],
        index: usize,
        q: Quad,
        height: f32,
        ruling: Option<&Ruling>,
    ) -> Option<Sites> {
        if !self.reliable[index] {
            return None;
        }
        let (ox, oy) = (patch.origin.0 as f32, patch.origin.1 as f32);
        let local = Quad(q.0.map(|(x, y)| (x - ox, y - oy)));
        let edges = Sides::new(local)?;
        // Include surrounding context so a pale stroke meeting the boundary
        // can connect to its dark core on either side.
        let reach = (height * 0.18).min(12.) + 8.;
        let (l, t, r, b) = margins(Bounds::of(&local), reach, patch.w as u32, patch.h as u32);
        let (w, h) = ((r - l) as usize, (b - t) as usize);
        if w < 5 || h < 5 {
            return None;
        }
        let mut levels = Vec::with_capacity(w * h);
        let mut raw = Vec::with_capacity(w * h);
        let mut print = Vec::with_capacity(w * h);
        for y in t..b {
            for x in l..r {
                let p = patch.ink[y as usize * patch.w + x as usize];
                levels.push(self.strength(p));
                raw.push(strongest(p));
                print.push(ruling.is_some_and(|line| line.exposed_at(x as i32, y as i32)));
            }
        }
        let trace: Vec<Vec<_>> = levels
            .chunks_exact(w)
            .zip(print.chunks_exact(w))
            .map(|(row, printed)| {
                row.iter()
                    .zip(printed)
                    .map(|(&p, &ruled)| p >= 0.035 && !ruled)
                    .collect()
            })
            .collect();
        let components = label_components(&trace);
        let sampled = Bounds {
            l: ox + l as f32,
            t: oy + t as f32,
            r: ox + r as f32,
            b: oy + b as f32,
        };
        let peers: Vec<_> = words
            .iter()
            .enumerate()
            .filter(|(j, word)| *j != index && sampled.overlap(Bounds::of(word)))
            .filter_map(|(_, word)| Sides::new(*word))
            .collect();
        let mut support = vec![StrokeSupport::default(); components.sizes.len()];
        for (i, (&id, &level)) in components.ids.iter().zip(&levels).enumerate() {
            if id == 0 || level < 0.27 {
                continue;
            }
            let component = &mut support[id];
            component.dark_core = true;
            let (x, y) = (
                l as f32 + (i % w) as f32 + 0.5,
                t as f32 + (i / w) as f32 + 0.5,
            );
            let word_gap = edges.gap(x, y);
            let peer_gap = peers
                .iter()
                .map(|peer| peer.gap(ox + x, oy + y))
                .fold(f32::NEG_INFINITY, f32::max);
            // Only the exclusive interiors can identify which word drew a stroke.
            // Pixels in the overlap provide no vote for either owner.
            if word_gap >= 2. && peer_gap < 0. {
                component.in_word += 1;
            } else if peer_gap >= 2. && word_gap < 0. {
                component.in_peer += 1;
            }
        }
        let mut word_ink = GrayImage::new(w as u32, h as u32);
        let mut other_ink = GrayImage::new(w as u32, h as u32);
        for i in 0..w * h {
            let id = components.ids[i];
            if id == 0 {
                continue;
            }
            let faint_dot = || {
                let (x, y) = (i % w, i / w);
                if x < 2 || y < 2 || x + 2 >= w || y + 2 >= h {
                    return false;
                }
                let weights = [1., 4., 6., 4., 1.];
                let mut sum = 0.;
                for (j, wy) in weights.iter().enumerate() {
                    for (k, wx) in weights.iter().enumerate() {
                        sum += wy * wx * levels[(y + j - 2) * w + x + k - 2];
                    }
                }
                sum > 0.09 * 256.
            };
            let stroke = support[id];
            if stroke.dark_core || faint_dot() {
                if !stroke.belongs_to_peer() {
                    word_ink.as_mut()[i] = 255;
                }
                if !stroke.belongs_to_word() {
                    other_ink.as_mut()[i] = 255;
                }
            }
        }
        // Keep the provenance of the fringe with its stroke. Where the fringes
        // meet, both masks apply and the existing word boundary is protected.
        dilate_mut(&mut word_ink, Norm::L2, 3);
        dilate_mut(&mut other_ink, Norm::L2, 3);
        let mut hist = [0usize; 256];
        for &value in &raw {
            hist[value as usize] += 1;
        }
        let rank = (raw.len() - 1) * 35 / 100;
        let quiet = super::paper_margin::percentile(&hist, rank);
        let mut deviations = [0usize; 256];
        for (value, count) in hist.iter().enumerate() {
            deviations[value.abs_diff(quiet)] += count;
        }
        let floor =
            (quiet + 3 * super::paper_margin::percentile(&deviations, rank)).clamp(7, 16) as u8;
        let mut inside = Vec::new();
        let mut boundary = Vec::new();
        let mut outside = Vec::new();
        for x in 0..w {
            let mut extremes: Option<(Point<f32>, Point<f32>)> = None;
            for y in 0..h {
                let i = y * w + x;
                if raw[i] < floor || print[i] {
                    continue;
                }
                let (u, v) = ((l as usize + x) as f32 + 0.5, (t as usize + y) as f32 + 0.5);
                let d = edges.gap(u, v);
                let p = Point::new(u + ox, v + oy);
                let target = word_ink.as_raw()[i] != 0;
                let other = other_ink.as_raw()[i] != 0;
                // A disconnected mark of another colour may fall close to an
                // owned stroke. It still obstructs an outward pivot.
                let unexplained =
                    raw[i] >= (3 * floor).max(36) && (!target || components.ids[i] == 0);
                if (other && !target) || (d < 0. && (other || unexplained)) {
                    outside.push(p);
                }
                if !target {
                    continue;
                }
                if d >= 2. {
                    extremes.get_or_insert((p, p)).1 = p;
                } else if d >= -2. {
                    boundary.push(p);
                }
            }
            if let Some((first, last)) = extremes {
                inside.extend([first, last]);
            }
        }
        if inside.len() < 12 {
            return None;
        }
        let mut target = crate::detect::convex_hull(&inside);
        target.extend(boundary);
        Some(Sites {
            target,
            outside,
            sampled,
        })
    }
}

pub(super) struct Sites {
    pub(super) target: Vec<Point<f32>>,
    pub(super) outside: Vec<Point<f32>>,
    pub(super) sampled: Bounds,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_word_can_keep_its_descender_and_drop_a_tip_connected_to_the_row_below() {
        let (w, h) = (160, 140);
        let mut patch = Patch {
            origin: (0, 0),
            w,
            h,
            ink: vec![[0; 3]; w * h],
        };
        let mut ruling = Ruling {
            left: 0,
            top: 0,
            width: w,
            height: h,
            floor: 7,
            exposed: vec![false; w * h],
        };
        for x in 20..140 {
            patch.ink[21 * w + x] = [80; 3];
            ruling.exposed[21 * w + x] = !(115..125).contains(&x);
        }
        for y in 0..h {
            for x in 0..w {
                let own_descender = (118..123).contains(&x) && (21..84).contains(&y);
                let next_ascender = (40..45).contains(&x) && (79..108).contains(&y);
                let crossing_both = (72..77).contains(&x) && (60..103).contains(&y);
                if own_descender || next_ascender || crossing_both {
                    patch.ink[y * w + x] = [185; 3];
                }
            }
        }
        let words = [
            Quad([(15., 20.), (145., 20.), (145., 80.), (15., 80.)]),
            Quad([(20., 80.), (90., 80.), (90., 121.), (20., 121.)]),
        ];
        let model = PageInk {
            colour_axis: [1., 0., 0.],
            channels: [
                Some(Channel {
                    background: 12.,
                    contrast: 150.,
                }),
                None,
            ],
            reliable: vec![true, true],
        };
        let sites = model
            .sites(&patch, &words, 0, words[0], 60., Some(&ruling))
            .unwrap();
        let p = Point::new;
        // The next row owns the dark stem below the word. Its tip was already
        // half a pixel inside this crop. It cannot hold this word's edge open.
        assert!(sites.outside.contains(&p(42.5, 79.5)));
        assert!(!sites.target.contains(&p(42.5, 79.5)));
        // The other descender continues into empty space beside the next word.
        assert!(sites.target.contains(&p(120.5, 81.5)));
        assert!(!sites.outside.contains(&p(120.5, 81.5)));
        // A stroke anchored to both fields stays protected at the old boundary.
        assert!(sites.target.contains(&p(74.5, 80.5)));
        assert!(sites.outside.contains(&p(74.5, 80.5)));
        // Changing the ownership of strokes cannot reintroduce exposed print.
        assert!(!sites.target.contains(&p(65.5, 21.5)));
        assert!(sites.target.contains(&p(120.5, 21.5)));
    }
}
