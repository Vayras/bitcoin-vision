//! Assign connected pen strokes to the writing bands that seed them.
use image::{GrayImage, Luma};
use imageproc::contours::{BorderType, find_contours};
use imageproc::region_labelling::{Connectivity, connected_components};
use std::collections::{HashMap, VecDeque};

pub(crate) struct InkPartition {
    pub(crate) owner: Vec<u8>,
    pub(crate) labels: Vec<u32>,
    pub(crate) band_counts: HashMap<(u32, usize), usize>,
    pub(crate) largest: Vec<usize>,
}

/// Attribute strokes to the measured word bodies that reach them along
/// connected ink. Bands are in raster coordinates, one entry per scanline.
pub(crate) fn partition_ink(
    ink: &GrayImage,
    bands: &[Option<usize>],
    require_breadth: bool,
) -> InkPartition {
    let (w, h) = (ink.width() as usize, ink.height() as usize);
    let mut owner = vec![0; w * h];
    let mut seeds = VecDeque::new();
    let labels = connected_components(ink, Connectivity::Eight, Luma([0])).into_raw();
    let mut band_counts = HashMap::new();
    let mut largest = vec![0; *labels.iter().max().unwrap_or(&0) as usize + 1];
    let mut widths = HashMap::new();
    let mut widest = vec![0; largest.len()];
    // Count occupied x coordinates independently of stroke thickness. A
    // loop descending into another line can be thick but spans little of it.
    for x in 0..w {
        for (y, &band) in bands.iter().enumerate() {
            let label = labels[y * w + x];
            if let Some(r) = band.filter(|_| label != 0) {
                let key = (label, r);
                let count = band_counts.entry(key).or_insert(0usize);
                *count += 1;
                largest[label as usize] = largest[label as usize].max(*count);
                let (breadth, last_x) = widths.entry(key).or_insert((0usize, usize::MAX));
                if *last_x != x {
                    *last_x = x;
                    *breadth += 1;
                    widest[label as usize] = widest[label as usize].max(*breadth);
                }
            }
        }
    }
    // A short cluster of letters can connect to a much longer word on
    // the next line. Measure whether the smaller band has several distinct
    // pen crossings of its own. A single descending loop has at most two.
    let mut crossings = HashMap::<(u32, usize), usize>::new();
    let mut band_height = vec![0usize; bands.iter().flatten().max().map_or(0, |r| r + 1)];
    if require_breadth {
        let mut runs = HashMap::<u32, usize>::new();
        for (line, band) in labels.chunks_exact(w).zip(bands) {
            let Some(r) = *band else { continue };
            band_height[r] += 1;
            runs.clear();
            let mut previous = 0;
            for &id in line {
                if id != 0 && id != previous {
                    *runs.entry(id).or_default() += 1;
                }
                previous = id;
            }
            for (&id, &n) in &runs {
                if n >= 3 {
                    *crossings.entry((id, r)).or_default() += 1;
                }
            }
        }
    }
    for (i, &label) in labels.iter().enumerate() {
        if let Some(r) = bands[i / w].filter(|_| label != 0) {
            let n = band_counts[&(label, r)];
            // A descender can enter the following row's central band. Let
            // that row compete for the component only if it has substantial
            // ink there, relative to the strongest word body on this stroke.
            let wide = n * 4 >= largest[label as usize]
                && (!require_breadth || widths[&(label, r)].0 * 3 >= widest[label as usize]);
            let letters = require_breadth
                && widths[&(label, r)].0 >= band_height[r]
                && crossings
                    .get(&(label, r))
                    .is_some_and(|&count| count >= 2 && count * 4 >= band_height[r]);
            if n >= 4 && (wide || letters) {
                owner[i] = (r + 1) as u8;
                seeds.push_back(i);
            }
        }
    }
    // A shortest-path cut through the middle of a closed pen loop clips a
    // descender. When a substantial part of the loop lies in one established
    // writing band, trace its entire rim back to the same word.
    let contours = find_contours::<u32>(ink);
    for contour in &contours {
        if contour.border_type != BorderType::Hole {
            continue;
        }
        let rim = contour
            .points
            .iter()
            .map(|p| p.y as usize * w + p.x as usize);
        let mut supported = rim
            .clone()
            .filter_map(|i| (owner[i] > 0).then_some(owner[i]));
        let Some(row) = supported.next() else {
            continue;
        };
        if supported.any(|r| r != row) {
            continue;
        }
        let n = rim.clone().filter(|&i| owner[i] == row).count();
        if n * 4 < contour.points.len() {
            continue;
        }
        for i in rim.filter(|&i| labels[i] != 0) {
            if owner[i] == 0 {
                owner[i] = row;
                seeds.push_back(i)
            }
        }
    }
    if require_breadth {
        attach_interrow_loops(&contours, &labels, bands, w, &mut owner, &mut seeds);
    }
    // Follow a letter beyond its row band until the connected ink ends or
    // another word's pen strokes have a shorter path to the same pixel.
    while let Some(i) = seeds.pop_front() {
        let x = i % w;
        let y = i / w;
        for yy in y.saturating_sub(1)..=(y + 1).min(h - 1) {
            for xx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                let j = yy * w + xx;
                if labels[j] != 0 && owner[j] == 0 {
                    owner[j] = owner[i];
                    seeds.push_back(j)
                }
            }
        }
    }
    InkPartition {
        owner,
        labels,
        band_counts,
        largest,
    }
}

/// Closed strokes can project into the next word's band. Check which end of
/// an inter-row loop actually connects to writing outside its rim.
fn attach_interrow_loops(
    contours: &[imageproc::contours::Contour<u32>],
    labels: &[u32],
    bands: &[Option<usize>],
    width: usize,
    owner: &mut [u8],
    seeds: &mut VecDeque<usize>,
) {
    struct Loop {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        slant: f32,
        upper: u8,
        attached: Option<u8>,
        rim: Vec<usize>,
    }
    let count = bands.iter().flatten().copied().max().map_or(0, |r| r + 1);
    let mut ranges = vec![(usize::MAX, 0usize); count];
    for (y, band) in bands.iter().enumerate() {
        if let Some(r) = *band {
            ranges[r].0 = ranges[r].0.min(y);
            ranges[r].1 = y;
        }
    }
    let centers: Vec<_> = ranges
        .iter()
        .map(|&(lo, hi)| (lo as f32 + hi as f32) * 0.5)
        .collect();
    let mut loops = Vec::new();
    for c in contours
        .iter()
        .filter(|c| c.border_type == BorderType::Hole && !c.points.is_empty())
    {
        let Some(top) = c.points.iter().min_by_key(|p| p.y) else {
            continue;
        };
        let bottom = c.points.iter().max_by_key(|p| p.y).unwrap();
        let cy = (top.y + bottom.y) as f32 * 0.5;
        let next = centers.partition_point(|&y| y < cy);
        if next == 0 || next == count {
            continue;
        }
        let pitch = centers[next] - centers[next - 1];
        let dy = (bottom.y - top.y) as f32;
        let phase = (cy - centers[next - 1]) / pitch;
        if !(0.22..0.82).contains(&phase) || !(0.27 * pitch..0.90 * pitch).contains(&dy) {
            continue;
        }
        let l = c.points.iter().map(|p| p.x as usize).min().unwrap();
        let r = c.points.iter().map(|p| p.x as usize).max().unwrap();
        if (r - l) as f32 > dy * 1.4 {
            continue;
        }
        // Walk through ink from the complete inner boundary. Only a stroke
        // leaving this collar provides evidence for the loop's attachment.
        let radius = (pitch * 0.08).round().max(3.) as usize;
        let x0 = l.saturating_sub(radius + 1);
        let y0 = (top.y as usize).saturating_sub(radius + 1);
        let x1 = (r + radius + 2).min(width);
        let y1 = (bottom.y as usize + radius + 2).min(bands.len());
        let w = x1 - x0;
        let mut distance = vec![usize::MAX; w * (y1 - y0)];
        let mut todo = VecDeque::new();
        for p in &c.points {
            let j = (p.y as usize - y0) * w + p.x as usize - x0;
            if distance[j] != 0 {
                distance[j] = 0;
                todo.push_back(j);
            }
        }
        let mut reach = (usize::MAX, 0usize);
        let mut rim = Vec::new();
        while let Some(j) = todo.pop_front() {
            let (x, y) = (j % w, j / w);
            let i = (y0 + y) * width + x0 + x;
            if distance[j] <= radius / 2 + 1 {
                rim.push(i);
            }
            if distance[j] == radius {
                reach.0 = reach.0.min(y0 + y);
                reach.1 = reach.1.max(y0 + y);
                continue;
            }
            for yy in y.saturating_sub(1)..=(y + 1).min(y1 - y0 - 1) {
                for xx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let k = yy * w + xx;
                    if distance[k] == usize::MAX && labels[(y0 + yy) * width + x0 + xx] != 0 {
                        distance[k] = distance[j] + 1;
                        todo.push_back(k);
                    }
                }
            }
        }
        if reach.0 == usize::MAX {
            continue;
        }
        let upper = next as u8;
        let attached = if (reach.1 as f32) < top.y as f32 + 0.35 * dy {
            Some(upper)
        } else if reach.0 as f32 > bottom.y as f32 - 0.35 * dy {
            Some(upper + 1)
        } else {
            None
        };
        loops.push(Loop {
            x: (l + r) as f32 * 0.5,
            y: cy,
            width: (r - l) as f32,
            height: dy,
            slant: (top.x as f32 - bottom.x as f32) / dy,
            upper,
            attached,
            rim,
        });
    }
    for a in &loops {
        // Two matching adjacent loops can belong to one word even if one
        // touches the next line. Require the same height, slope and row gap
        // and an unambiguous attachment on the other loop.
        let mut matches = loops.iter().filter(|b| {
            b.attached.is_some()
                && a.upper == b.upper
                && (a.x - b.x).abs() < 1.8 * a.width.max(b.width)
                && (a.y - b.y).abs() < 0.18 * a.height
                && (a.height - b.height).abs() < 0.2 * a.height
                && (a.slant - b.slant).abs() < 0.28
        });
        let row = a.attached.or_else(|| {
            let r = matches.next()?.attached?;
            matches.all(|b| b.attached == Some(r)).then_some(r)
        });
        if let Some(row) = row {
            for &i in &a.rim {
                owner[i] = row;
                seeds.push_back(i);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_short_group_of_letters_keeps_its_row_when_it_touches_a_long_word() {
        let ink = GrayImage::from_fn(100, 28, |x, y| {
            let short = (3..17).contains(&x)
                && (y == 6 || ([4, 9, 15].contains(&x) && (3..6).contains(&y)));
            let long = (3..92).contains(&x) && (19..23).contains(&y);
            let joining_stroke = x == 9 && (6..19).contains(&y);
            Luma([u8::from(short || long || joining_stroke)])
        });
        let bands = (0..28)
            .map(|y| match y {
                3..=6 => Some(0),
                19..=22 => Some(1),
                _ => None,
            })
            .collect::<Vec<_>>();
        let part = partition_ink(&ink, &bands, true);
        assert_eq!(part.owner[5 * 100 + 15], 1);
        assert_eq!(part.owner[20 * 100 + 9], 2);
    }

    #[test]
    fn a_thick_descender_stays_with_its_wider_word_body() {
        let ink = GrayImage::from_fn(50, 24, |x, y| {
            let body = (3..43).contains(&x) && y == 5;
            let tail = (8..13).contains(&x) && (5..21).contains(&y);
            let next = (17..45).contains(&x) && y == 18;
            Luma([u8::from(body || tail || next)])
        });
        let bands: Vec<_> = (0..24)
            .map(|y| match y {
                4..=6 => Some(0),
                16..=20 => Some(1),
                _ => None,
            })
            .collect();
        let partition = partition_ink(&ink, &bands, true);
        assert_eq!(partition.owner[20 * 50 + 10], 1);
        assert_eq!(partition.owner[18 * 50 + 20], 2);
    }
}
