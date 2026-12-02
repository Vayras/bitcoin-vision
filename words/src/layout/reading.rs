//! Reading order on the final word boxes. Segmentation may use provisional
//! boxes, including labels and fragments that never become words.
use super::{PageLayout, bounds};
use crate::detect::Quad;
use crate::page_frame::WritingFrame;

type Bounds = [f32; 4];

fn middle(b: Bounds, axis: usize) -> f32 {
    (b[axis] + b[axis + 2]) * 0.5
}

impl PageLayout {
    pub(crate) fn reading<'a>(
        quads: impl IntoIterator<Item = &'a Quad>,
        retained: &[usize],
        writing: WritingFrame,
    ) -> Self {
        let bounds: Vec<_> = quads
            .into_iter()
            .map(|q| bounds(&writing.project(q)))
            .collect();
        let columns = word_columns(&bounds, retained);
        let rows = word_rows(&bounds, &columns);
        Self {
            columns,
            rows,
            bounds,
            writing,
        }
    }

    /// Excluded observations remain available for restoration. Insert them
    /// into each walk only after the retained words have established its order.
    pub(crate) fn including_excluded(&self, excluded: &[usize]) -> (Vec<usize>, Vec<usize>) {
        let insert = |groups: &[Vec<usize>], axis: usize| {
            let retained: Vec<_> = groups.iter().flatten().copied().collect();
            if excluded.is_empty() {
                return retained;
            }
            let mut slots = vec![Vec::new(); retained.len() + 1];
            let mut starts = Vec::with_capacity(groups.len());
            let mut offset = 0;
            for group in groups {
                starts.push(offset);
                offset += group.len();
            }
            for &i in excluded {
                let other = self.bounds[i];
                let distance = |j: usize| {
                    let b = self.bounds[j];
                    let gap = |d: usize| (other[d] - b[d + 2]).max(b[d] - other[d + 2]).max(0.);
                    let dx = middle(other, 0) - middle(b, 0);
                    let dy = middle(other, 1) - middle(b, 1);
                    (gap(0).hypot(gap(1)), dx.hypot(dy))
                };
                let nearest = groups
                    .iter()
                    .enumerate()
                    .flat_map(|(g, members)| members.iter().map(move |&j| (g, j)))
                    .min_by(|&(_, a), &(_, b)| {
                        let (ad, ac) = distance(a);
                        let (bd, bc) = distance(b);
                        ad.total_cmp(&bd).then(ac.total_cmp(&bc))
                    });
                let Some((g, _)) = nearest else {
                    slots[0].push(i);
                    continue;
                };
                let group = &groups[g];
                let at = if group
                    .iter()
                    .all(|&j| other[axis + 2] < self.bounds[j][axis])
                {
                    0
                } else if group
                    .iter()
                    .all(|&j| other[axis] > self.bounds[j][axis + 2])
                {
                    group.len()
                } else {
                    group
                        .iter()
                        .position(|&j| middle(self.bounds[j], 1 - axis) > middle(other, 1 - axis))
                        .unwrap_or(group.len())
                };
                slots[starts[g] + at].push(i);
            }
            let mut order = Vec::with_capacity(self.bounds.len());
            for (rank, slot) in slots.iter_mut().enumerate() {
                slot.sort_by(|&a, &b| {
                    middle(self.bounds[a], 1 - axis).total_cmp(&middle(self.bounds[b], 1 - axis))
                });
                order.append(slot);
                order.extend(retained.get(rank));
            }
            order
        };
        (insert(&self.columns, 0), insert(&self.rows, 1))
    }
}

fn word_columns(b: &[Bounds], retained: &[usize]) -> Vec<Vec<usize>> {
    // Each column shares a vertical line. The earliest right edge locates the
    // leftmost column even when the shortest word ends before a longer word's centre.
    let mut pending = retained.to_vec();
    pending.sort_by(|&a, &d| b[a][2].total_cmp(&b[d][2]));
    let mut columns: Vec<Vec<usize>> = Vec::new();
    while let Some(&anchor) = pending.first() {
        let mut column = Vec::new();
        pending.retain(|&i| {
            if i == anchor || b[i][0] < b[anchor][2] {
                column.push(i);
                false
            } else {
                true
            }
        });
        column.sort_by(|&a, &d| middle(b[a], 1).total_cmp(&middle(b[d], 1)));
        // A slanting margin can carry the end of a column beyond the initial
        // vertical line. Join its two runs only when one ends above the other
        // and the two words at that seam share at least half the shorter span.
        if let Some(previous) = columns.last_mut() {
            let (upper, lower) = if middle(b[previous[0]], 1) < middle(b[column[0]], 1) {
                (*previous.last().unwrap(), column[0])
            } else {
                (*column.last().unwrap(), previous[0])
            };
            let (u, l) = (b[upper], b[lower]);
            let overlap = u[2].min(l[2]) - u[0].max(l[0]);
            if middle(u, 1) < l[1]
                && u[3] < middle(l, 1)
                && overlap >= 0.5 * (u[2] - u[0]).min(l[2] - l[0])
            {
                previous.extend(column);
                previous.sort_by(|&a, &d| middle(b[a], 1).total_cmp(&middle(b[d], 1)));
                continue;
            }
        }
        columns.push(column);
    }
    columns
}

fn word_rows(b: &[Bounds], columns: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let Some(first) = columns.first() else {
        return Vec::new();
    };
    let y = |i: usize| middle(b[i], 1);
    // On a complete array, corresponding words in neighboring columns make
    // a row when both centres lie above both centres in the following row.
    // The printed line may slope or curve between columns.
    if first.len() > 1
        && first.windows(2).all(|pair| y(pair[0]) < y(pair[1]))
        && columns.windows(2).all(|pair| {
            let (a, d) = (&pair[0], &pair[1]);
            a.len() == d.len()
                && a.windows(2)
                    .zip(d.windows(2))
                    .all(|(a, d)| y(a[0]).max(y(d[0])) < y(a[1]).min(y(d[1])))
        })
    {
        return (0..first.len())
            .map(|row| columns.iter().map(|col| col[row]).collect())
            .collect();
    }

    // On ragged lines the words need not share a centre height. A horizontal
    // line through the earliest lower edge reaches every word in this row.
    // Only the next word in each column is eligible, preserving vertical order.
    let mut pending: Vec<_> = columns.iter().map(Vec::as_slice).collect();
    let mut rows = Vec::new();
    while let Some(first) = pending
        .iter()
        .filter_map(|col| col.first().copied())
        .min_by(|&a, &d| b[a][3].total_cmp(&b[d][3]))
    {
        let mut row = Vec::new();
        for col in &mut pending {
            if let Some(&i) = col.first()
                && (i == first || b[i][1] < b[first][3])
            {
                // Coincident observations give no evidence for a second row.
                let tied = 1 + col[1..].partition_point(|&next| y(next) == y(i));
                let (here, rest) = col.split_at(tied);
                row.extend_from_slice(here);
                *col = rest;
            }
        }
        rows.push(row);
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(x: f32, y: f32, w: f32, h: f32) -> Quad {
        Quad([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])
    }

    #[test]
    fn unequal_word_lengths_and_discarded_boxes_preserve_both_readings() {
        let quads = [
            rect(100., 28., 50., 10.),
            rect(5., 21., 75., 8.),
            rect(102., 9., 32., 6.),
            rect(0., 0., 24., 9.),
            rect(-15., -22., 185., 10.),
            rect(-18., 19., 7., 8.),
        ];
        let kept = [0, 1, 2, 3];
        for angle in [0., 32., 90., 180., 270.] {
            let writing = WritingFrame::Page(crate::page_frame::test_direction(angle));
            let photo = quads.each_ref().map(|q| writing.unproject(q));
            let layout = PageLayout::reading(&photo, &kept, writing);
            assert_eq!(layout.columns, [vec![3, 1], vec![2, 0]]);
            assert_eq!(layout.rows, [vec![3, 2], vec![1, 0]]);
            let (columns, rows) = layout.including_excluded(&[4, 5]);
            for (walk, expected) in [(columns, [3, 1, 2, 0]), (rows, [3, 2, 1, 0])] {
                assert_eq!(
                    walk.iter()
                        .copied()
                        .filter(|i| kept.contains(i))
                        .collect::<Vec<_>>(),
                    expected
                );
                let mut sorted = walk;
                sorted.sort_unstable();
                assert_eq!(sorted, [0, 1, 2, 3, 4, 5]);
            }
        }
    }

    #[test]
    fn slanting_column_and_missing_cell_keep_their_vertical_neighbors() {
        let slant = [
            rect(30., 0., 22., 8.),
            rect(21., 17., 25., 8.),
            rect(12., 34., 21., 8.),
            rect(3., 51., 22., 8.),
        ];
        let layout = PageLayout::reading(&slant, &[1, 3, 2, 0], WritingFrame::Local);
        assert_eq!(layout.column_order(), [0, 1, 2, 3]);
        assert_eq!(layout.row_order(), [0, 1, 2, 3]);

        let ragged = [
            rect(0., 1., 20., 8.),
            rect(0., 17., 20., 10.),
            rect(0., 34., 20., 8.),
            rect(60., 0., 20., 8.),
            rect(60., 32., 20., 8.),
        ];
        let layout = PageLayout::reading(&ragged, &[0, 1, 2, 3, 4], WritingFrame::Local);
        assert_eq!(layout.columns, [vec![0, 1, 2], vec![3, 4]]);
        assert_eq!(layout.rows, [vec![0, 3], vec![1], vec![2, 4]]);
    }

    #[test]
    fn a_ragged_line_shares_an_ink_band_even_when_its_end_words_share_no_centre() {
        let words = [
            rect(0., 15., 40., 20.),
            rect(55., 8., 35., 20.),
            rect(100., 0., 35., 20.),
            rect(0., 44., 35., 20.),
            rect(55., 40., 45., 20.),
            rect(0., 74., 42., 20.),
        ];
        let layout = PageLayout::reading(&words, &[2, 1, 0, 4, 3, 5], WritingFrame::Local);
        assert_eq!(layout.rows, [vec![0, 1, 2], vec![3, 4], vec![5]]);
    }
}
