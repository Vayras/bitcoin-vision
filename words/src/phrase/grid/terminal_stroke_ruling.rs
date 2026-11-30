//! Find repeated pale ruling in the same source-pixel contrast image used
//! to trace letters. A partially visible line can be measured across many
//! columns even when it disappears at the two ends of the word crop.

pub(super) fn repeated_lines(
    contrast: &[u8],
    width: usize,
    along: (f32, f32),
    threshold: u8,
    pitch: f32,
) -> Vec<bool> {
    parallel_line_mask(contrast, width, along, threshold, pitch, false)
}

/// Return only pixels consistent with the measured strength of two exposed
/// printed lines. Dark handwriting crossing a line stays in the pen mask.
pub(super) fn printed_pixels(
    contrast: &[u8],
    width: usize,
    along: (f32, f32),
    threshold: u8,
    pitch: f32,
) -> Vec<bool> {
    parallel_line_mask(contrast, width, along, threshold, pitch, true)
}

fn parallel_line_mask(
    contrast: &[u8],
    width: usize,
    along: (f32, f32),
    threshold: u8,
    pitch: f32,
    measure_strength: bool,
) -> Vec<bool> {
    let height = contrast.len() / width;
    let horizontal = along.0.abs() >= along.1.abs();
    let (span, rows, slope) = if horizontal {
        (width, height, along.1 / along.0)
    } else {
        (height, width, along.0 / along.1)
    };
    let index = |x, y| {
        if horizontal {
            y * width + x
        } else {
            x * width + y
        }
    };
    let flank = (0.05 * pitch).round().max(3.) as usize;
    let mid = span as f32 / 2.;
    let mut peaks = Vec::new();
    let mut marked = vec![false; contrast.len()];
    let step = if measure_strength {
        (span / 64).max(1)
    } else {
        1
    };
    let columns = span.div_ceil(step);
    for x in (0..span).step_by(step) {
        for y in flank..rows.saturating_sub(flank) {
            let v = contrast[index(x, y)];
            if v >= threshold / 4
                && (if measure_strength {
                    v < threshold.saturating_add(threshold / 2)
                } else {
                    v < threshold - threshold / 4
                })
                && v >= contrast[index(x, y - 1)]
                && v >= contrast[index(x, y + 1)]
                && contrast[index(x, y - flank)].max(contrast[index(x, y + flank)]) < v / 2
            {
                peaks.push((x, y));
            }
        }
    }
    let mut candidates = Vec::new();
    for degrees in -18..=18 {
        let m = (slope.atan() + (degrees as f32).to_radians()).tan();
        let margin = (mid * m.abs()).ceil() as usize + 2;
        let mut votes = vec![(0usize, 0u8); rows + 2 * margin + 1];
        for &(x, y) in &peaks {
            let level = (y as f32 - (x as f32 - mid) * m).round() as isize;
            let bin = (level + margin as isize) as usize;
            votes[bin].0 += 1;
            votes[bin].1 |= 1 << (8 * x / span);
        }
        for (i, bins) in votes.windows(3).enumerate() {
            let score = bins.iter().map(|v| v.0).sum::<usize>();
            if 5 * score < 3 * columns || (bins[0].1 | bins[1].1 | bins[2].1).count_ones() < 7 {
                continue;
            }
            candidates.push((score, m, (i + 1) as f32 - margin as f32));
        }
    }
    candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let mut lines: Vec<(f32, f32)> = Vec::new();
    for (_, m, level) in candidates {
        if lines
            .iter()
            .all(|&(_, old)| (old - level).abs() > 2. * flank as f32)
        {
            lines.push((m, level));
        }
    }
    for &(m, level) in &lines {
        if !lines.iter().any(|&(other, y)| {
            y != level
                && (m - other).abs() * span as f32 <= 2. * flank as f32
                && (!measure_strength
                    || ((0.5 * pitch)..=(1.6 * pitch)).contains(&(y - level).abs()))
        }) {
            continue;
        }
        let band = |x: usize| {
            let centre = (m * (x as f32 - mid) + level).round() as isize;
            (centre - 2).max(0)..=(centre + 2).min(rows as isize - 1)
        };
        let ceiling = if measure_strength {
            // A field line is visible across most of the sample. Use
            // the typical peak and its spread to distinguish crossings.
            let mut levels: Vec<_> = (0..span)
                .step_by(step)
                .filter_map(|x| {
                    band(x)
                        .map(|y| contrast[index(x, y as usize)])
                        .max()
                        .filter(|&v| v >= threshold / 4)
                })
                .collect();
            if levels.len() * 2 < columns {
                continue;
            }
            levels.sort_unstable();
            let median = levels[levels.len() / 2];
            let spread = levels[3 * levels.len() / 4] - levels[levels.len() / 4];
            median.saturating_add(spread.saturating_mul(2).max(4))
        } else {
            u8::MAX
        };
        for x in 0..span {
            let centre = (m * (x as f32 - mid) + level).round() as isize;
            for y in (centre - 2).max(0)..=(centre + 2).min(rows as isize - 1) {
                let i = index(x, y as usize);
                if !measure_strength
                    || (contrast[i] <= ceiling
                        && !(x.saturating_sub(1)..=(x + 1).min(span - 1)).any(|u| {
                            (y.saturating_sub(1).max(0)..=(y + 1).min(rows as isize - 1))
                                .any(|v| contrast[index(u, v as usize)] > ceiling)
                        }))
                {
                    marked[i] = true;
                }
            }
        }
    }
    marked
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separates_a_dark_pen_stem_from_strong_printed_lines() {
        let w = 160;
        let mut contrast = vec![0; w * 140];
        for x in 17..w {
            for y in [30, 100] {
                contrast[y * w + x] = 91;
            }
        }
        for y in 20..115 {
            contrast[y * w + 65] = 176;
        }
        let bare = printed_pixels(&contrast, w, (1., 0.), 80, 70.);
        for y in [30, 100] {
            assert!(bare[y * w + 38]);
            assert!(!bare[y * w + 65]);
        }
    }

    #[test]
    fn measures_pale_parallel_lines_in_both_photo_orientations() {
        for transpose in [false, true] {
            let n = 140;
            let at = |x, y| if transpose { x * n + y } else { y * n + x };
            let mut v = vec![0u8; n * n];
            for x in 0..n {
                v[at(x, 25 + x / 10)] = 34;
            }
            let along = if transpose { (0., 1.) } else { (1., 0.) };
            assert!(!repeated_lines(&v, n, along, 70, 80.).into_iter().any(|b| b));
            for x in 0..n {
                v[at(x, 70 + x / 10)] = 31;
            }
            let mask = repeated_lines(&v, n, along, 70, 80.);
            assert!(mask[at(80, 33)] && mask[at(80, 78)]);
            assert!(!mask[at(80, 51)]);
        }
    }
}
