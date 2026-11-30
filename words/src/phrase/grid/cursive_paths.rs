//! Trace two handwritten loops where they touch between observed writing rows.
//! Each loop must return to the same row it entered from. At a crossing use
//! the directions of the pen on both sides. A short shared stroke can belong
//! to both loops.
use image::{GrayImage, Luma};
use imageproc::distance_transform::euclidean_squared_distance_transform;
use std::collections::{BTreeMap, BTreeSet};

// Clockwise neighbours of an interior pixel, starting due north.
fn ring(i: usize, w: usize) -> [usize; 8] {
    [
        i - w,
        i - w + 1,
        i + 1,
        i + w + 1,
        i + w,
        i + w - 1,
        i - 1,
        i - w - 1,
    ]
}

pub(super) fn centreline(mut mask: Vec<bool>, w: usize) -> Option<Vec<bool>> {
    let h = mask.len() / w;
    let pixels: Vec<_> = (w..mask.len() - w)
        .filter(|&i| mask[i] && i % w > 0 && i % w + 1 < w)
        .collect();
    mask[..w].fill(false);
    mask[(h - 1) * w..].fill(false);
    for row in mask.chunks_exact_mut(w) {
        row[0] = false;
        row[w - 1] = false;
    }
    // Zhang-Suen thinning preserves loop connections. Both subiterations
    // inspect the same image until all their deletions have been selected.
    for _ in 0..64 {
        let mut changed = false;
        for second in [false, true] {
            let mut remove = Vec::new();
            for &i in &pixels {
                if !mask[i] {
                    continue;
                }
                let n = ring(i, w).map(|j| mask[j]);
                let count = n.iter().filter(|&&v| v).count();
                let starts = (0..8).filter(|&j| !n[j] && n[(j + 1) % 8]).count();
                let protected = if second {
                    n[0] && n[6] && (n[2] || n[4])
                } else {
                    n[2] && n[4] && (n[0] || n[6])
                };
                if (2..=6).contains(&count) && starts == 1 && !protected {
                    remove.push(i);
                }
            }
            changed |= !remove.is_empty();
            for i in remove {
                mask[i] = false;
            }
        }
        if !changed {
            return Some(mask);
        }
    }
    None
}

fn neighbours(i: usize, w: usize, mask: &[bool]) -> impl Iterator<Item = usize> + '_ {
    let n = ring(i, w);
    (0..8).filter_map(move |j| {
        // The diagonal through an existing orthogonal link would make a
        // spurious three-pixel loop at every staircase in a sloping line.
        (mask[n[j]] && (j % 2 == 0 || !(mask[n[(j + 7) % 8]] || mask[n[(j + 1) % 8]])))
            .then_some(n[j])
    })
}

struct Arc {
    ends: [usize; 2],
    pixels: Vec<usize>,
}

impl Arc {
    fn other(&self, node: usize) -> usize {
        if self.ends[0] == node {
            self.ends[1]
        } else {
            self.ends[0]
        }
    }

    fn tangent(&self, node: usize, w: usize, reach: f32) -> (f32, f32) {
        let forward = self.ends[0] == node;
        let at = |i: usize| {
            self.pixels[if forward {
                i
            } else {
                self.pixels.len() - 1 - i
            }]
        };
        let start = at(0);
        let mut dir = (0., 0.);
        let mut longest = 0.;
        for i in 1..self.pixels.len() {
            let p = at(i);
            let dx = (p % w) as f32 - (start % w) as f32;
            let dy = (p / w) as f32 - (start / w) as f32;
            let dist = dx.hypot(dy);
            if dist > longest {
                dir = (dx / dist, dy / dist);
                longest = dist;
            }
            if dist >= reach {
                break;
            }
        }
        dir
    }
}

struct Graph {
    nodes: Vec<Vec<usize>>,
    index: BTreeMap<usize, usize>,
    arcs: Vec<Arc>,
    incident: Vec<Vec<usize>>,
}

impl Graph {
    fn trace(
        pixels: &[usize],
        w: usize,
        mask: &[bool],
        in_gap: &impl Fn(usize) -> bool,
    ) -> Option<Self> {
        let adjacent = |i| neighbours(i, w, mask).filter(|&j| in_gap(j));
        let mut joints: BTreeSet<_> = pixels
            .iter()
            .copied()
            .filter(|&i| adjacent(i).count() != 2)
            .collect();
        let mut index = BTreeMap::new();
        let mut nodes = Vec::new();
        while let Some(first) = joints.pop_first() {
            let mut node = vec![first];
            let mut pos = 0;
            while pos < node.len() {
                for j in adjacent(node[pos]) {
                    if joints.remove(&j) {
                        node.push(j);
                    }
                }
                pos += 1;
            }
            for &i in &node {
                index.insert(i, nodes.len());
            }
            nodes.push(node);
        }
        // Two returning loops have at most four roots, two forks and two
        // crossings. Defer a more complicated junction to the existing crop.
        if !(3..=8).contains(&nodes.len()) {
            return None;
        }
        let mut arcs = Vec::new();
        let mut incident = vec![Vec::new(); nodes.len()];
        let mut used = BTreeSet::new();
        for (&start, &a) in &index {
            for mut cur in adjacent(start) {
                if index.get(&cur) == Some(&a) || !used.insert((start.min(cur), start.max(cur))) {
                    continue;
                }
                let mut prev = start;
                let mut path = vec![start];
                while !index.contains_key(&cur) {
                    path.push(cur);
                    let next = adjacent(cur).find(|&j| j != prev)?;
                    used.insert((cur.min(next), cur.max(next)));
                    prev = cur;
                    cur = next;
                }
                path.push(cur);
                let b = index[&cur];
                if a == b {
                    return None;
                }
                incident[a].push(arcs.len());
                incident[b].push(arcs.len());
                arcs.push(Arc {
                    ends: [a, b],
                    pixels: path,
                });
            }
        }
        Some(Self {
            nodes,
            index,
            arcs,
            incident,
        })
    }

    /// A descender can leave through a single stem and fork into two arms
    /// further down. Follow that stem first and take both outgoing arms.
    fn arms(&self, roots: &[usize], owner: u8, labels: &mut [u8]) -> Option<[(usize, usize); 2]> {
        let root_nodes: BTreeSet<_> = roots
            .iter()
            .map(|p| self.index.get(p).copied())
            .collect::<Option<_>>()?;
        let mut arms = Vec::new();
        for root in root_nodes.iter().copied() {
            let &[first] = self.incident[root].as_slice() else {
                return None;
            };
            labels[first] |= owner;
            let node = self.arcs[first].other(root);
            if root_nodes.len() == 1 {
                if self.incident[node].len() != 3 {
                    return None;
                }
                for &arc in self.incident[node].iter().filter(|&&k| k != first) {
                    labels[arc] |= owner;
                    arms.push((self.arcs[arc].other(node), arc));
                }
            } else {
                arms.push((node, first));
            }
        }
        arms.sort_unstable();
        arms.try_into().ok()
    }

    fn resolve(
        &self,
        roots: &[Vec<usize>; 2],
        w: usize,
        reach: f32,
        owners: &mut [u8],
    ) -> Option<()> {
        let mut labels = vec![0; self.arcs.len()];
        let upper = self.arms(&roots[0], 1, &mut labels)?;
        let lower = self.arms(&roots[1], 2, &mut labels)?;
        let nodes = upper.map(|p| p.0);
        if lower.map(|p| p.0) != nodes || labels.contains(&3) {
            return None;
        }
        let bridges: Vec<_> = (0..labels.len()).filter(|&k| labels[k] == 0).collect();
        for &k in &bridges {
            let mut ends = self.arcs[k].ends;
            ends.sort_unstable();
            if ends != nodes {
                return None;
            }
        }
        match bridges.as_slice() {
            [] if nodes[0] == nodes[1] => {}
            &[bridge] => labels[bridge] = 3,
            &[a, b] => {
                let turn = |arms: [(usize, usize); 2], bridge: usize| -> f32 {
                    arms.into_iter()
                        .map(|(node, k)| {
                            let (x, y) = self.arcs[k].tangent(node, w, reach);
                            let (u, v) = self.arcs[bridge].tangent(node, w, reach);
                            (-(x * u + y * v)).clamp(-1., 1.).acos().powi(2)
                        })
                        .sum()
                };
                let a_upper = turn(upper, a) + turn(lower, b);
                let b_upper = turn(upper, b) + turn(lower, a);
                if (a_upper - b_upper).abs() < 0.25 {
                    return None;
                }
                if a_upper < b_upper {
                    labels[a] = 1;
                    labels[b] = 2;
                } else {
                    labels[b] = 1;
                    labels[a] = 2;
                }
            }
            _ => return None,
        }
        for (arc, label) in self.arcs.iter().zip(labels) {
            for &i in &arc.pixels {
                owners[i] |= label;
            }
            for node in arc.ends {
                for &i in &self.nodes[node] {
                    owners[i] |= label;
                }
            }
        }
        Some(())
    }
}

/// Divide a photographed stroke at the blank band between two word bodies.
/// Work only with junctions that demonstrably return to both physical rows.
pub(super) fn between_rows(
    skel: &[bool],
    w: usize,
    across: &impl Fn(usize) -> f32,
    centres: [f32; 2],
    target: usize,
) -> Option<Vec<bool>> {
    let pitch = centres[1] - centres[0];
    let left = centres[0] + 0.18 * pitch;
    let right = centres[1] - 0.18 * pitch;
    let in_gap = |i| {
        let y = across(i);
        y > left && y < right
    };
    let mut owners = vec![0u8; skel.len()];
    let mut visited = vec![false; skel.len()];
    let mut crossings = 0;
    for i in (0..skel.len()).filter(|&i| skel[i]) {
        if !in_gap(i) {
            owners[i] = if across(i) <= left { 1 } else { 2 };
            continue;
        }
        if visited[i] {
            continue;
        }
        let mut section = vec![i];
        let mut next = 0;
        visited[i] = true;
        let mut roots: [Vec<usize>; 2] = Default::default();
        while next < section.len() {
            let p = section[next];
            next += 1;
            for j in neighbours(p, w, skel) {
                if !in_gap(j) {
                    roots[usize::from(across(j) >= right)].push(p);
                } else if !visited[j] {
                    visited[j] = true;
                    section.push(j);
                }
            }
        }
        let sides = u8::from(!roots[0].is_empty()) | (u8::from(!roots[1].is_empty()) << 1);
        match sides {
            3 => {
                let graph = Graph::trace(&section, w, skel, &in_gap)?;
                graph.resolve(&roots, w, (0.08 * pitch).clamp(4., 14.), &mut owners)?;
                crossings += 1;
            }
            1 | 2 => {
                for p in section {
                    owners[p] = sides;
                }
            }
            _ if section.len() <= 2 => {}
            _ => return None,
        }
    }
    if crossings == 0 {
        return None;
    }
    let height = skel.len() / w;
    let distances = |label| {
        euclidean_squared_distance_transform(&GrayImage::from_fn(
            w as u32,
            height as u32,
            |x, y| Luma([u8::from(owners[y as usize * w + x as usize] & label != 0)]),
        ))
    };
    let own = distances(1 << target);
    let other = distances(1 << (1 - target));
    Some(
        own.as_raw()
            .iter()
            .zip(other.as_raw())
            .map(|(&a, &b)| a.sqrt() <= b.sqrt() + 0.35)
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use imageproc::drawing::draw_line_segment_mut;

    fn photo(paths: &[&[(u32, u32)]]) -> Vec<bool> {
        let mut image = GrayImage::new(96, 100);
        for path in paths {
            for p in path.windows(2) {
                draw_line_segment_mut(
                    &mut image,
                    (p[0].0 as f32, p[0].1 as f32),
                    (p[1].0 as f32, p[1].1 as f32),
                    Luma([255u8]),
                );
            }
        }
        image.as_raw().iter().map(|&v| v != 0).collect()
    }

    #[test]
    fn loops_entering_from_opposite_rows_follow_their_own_tangents() {
        // The upper loop turns below the apex of the lower loop. Both
        // cross twice before returning to their two observed writing rows.
        let upper = &[
            (29, 14),
            (30, 32),
            (30, 47),
            (34, 54),
            (40, 54),
            (46, 49),
            (48, 37),
            (48, 14),
        ];
        let lower = &[
            (34, 91),
            (34, 61),
            (37, 47),
            (43, 40),
            (49, 40),
            (54, 46),
            (55, 55),
            (47, 72),
            (46, 91),
        ];
        let ink = centreline(photo(&[upper, lower]), 96).unwrap();
        let at = |i: usize| (i / 96) as f32 + 0.5;
        let upper_mask = between_rows(&ink, 96, &at, [16., 88.], 0).unwrap();
        let lower_mask = between_rows(&ink, 96, &at, [16., 88.], 1).unwrap();
        for (x, y) in [(30, 44), (40, 54), (48, 33)] {
            assert!(
                upper_mask[y * 96 + x] && !lower_mask[y * 96 + x],
                "upper ({x},{y}) lies in masks {:?}, {:?}",
                upper_mask[y * 96 + x],
                lower_mask[y * 96 + x]
            );
        }
        assert!(upper_mask[54 * 96 + 35] && lower_mask[54 * 96 + 35]);
        for (x, y) in [(46, 40), (54, 47), (34, 62)] {
            assert!(
                lower_mask[y * 96 + x] && !upper_mask[y * 96 + x],
                "lower ({x},{y}) lies in masks {:?}, {:?}",
                upper_mask[y * 96 + x],
                lower_mask[y * 96 + x]
            );
        }
    }

    #[test]
    fn two_returning_loops_can_share_one_short_stroke() {
        let upper = &[
            (17, 12),
            (20, 30),
            (31, 44),
            (42, 48),
            (44, 53),
            (56, 59),
            (65, 55),
            (69, 38),
            (70, 12),
        ];
        let lower = &[
            (21, 90),
            (22, 72),
            (24, 64),
            (31, 53),
            (37, 49),
            (42, 48),
            (44, 53),
            (43, 67),
            (48, 79),
            (48, 90),
        ];
        let ink = centreline(photo(&[upper, lower]), 96).unwrap();
        let at = |i: usize| (i / 96) as f32 + 0.5;
        let upper_mask = between_rows(&ink, 96, &at, [17., 86.], 0).unwrap();
        let lower_mask = between_rows(&ink, 96, &at, [17., 86.], 1).unwrap();
        assert!(upper_mask[59 * 96 + 56] && !lower_mask[59 * 96 + 56]);
        assert!(lower_mask[53 * 96 + 31] && !upper_mask[53 * 96 + 31]);
        assert!(upper_mask[50 * 96 + 43] && lower_mask[50 * 96 + 43]);
    }

    #[test]
    fn a_single_stroke_crossing_between_rows_has_no_observed_return() {
        let ink = centreline(photo(&[&[(20, 15), (41, 45), (42, 90)]]), 96).unwrap();
        assert!(between_rows(&ink, 96, &|i| (i / 96) as f32, [16., 88.], 0).is_none());
    }
}
