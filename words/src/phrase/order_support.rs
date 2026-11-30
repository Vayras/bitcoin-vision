//! Choose a geometric traversal from observed item numbers and layout dimensions.
use super::*;

/// Counts of physical columns and rows supplying the reading-order decision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrderSupport {
    /// Number of columns in the measured layout.
    pub columns: usize,
    /// Number of rows in the measured layout.
    pub rows: usize,
    source: &'static str,
}

impl OrderSupport {
    /// The longer dimension in cells, not pixels: words are wider than tall.
    pub fn preferred(&self) -> Option<InitialOrder> {
        use std::cmp::Ordering;
        match self.rows.cmp(&self.columns) {
            Ordering::Greater => Some(InitialOrder::Columns),
            Ordering::Less => Some(InitialOrder::Rows),
            Ordering::Equal => None,
        }
    }

    /// Record the counts and default policy independently of checksum results.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({"preferred":self.preferred().map(InitialOrder::as_str),
            "columns":self.columns,"rows":self.rows,
            "one_group_sensitive":self.columns.abs_diff(self.rows) <= 1,
            "source":self.source,"policy":"longest_dimension_first"})
    }

    pub(super) fn measure(quads: &[Quad], writing: WritingFrame) -> Self {
        let retained: Vec<_> = (0..quads.len()).collect();
        let layout = crate::layout::PageLayout::reading(quads, &retained, writing);
        Self::from_layout(&layout)
    }

    fn from_layout(layout: &crate::layout::PageLayout) -> Self {
        Self {
            columns: layout.columns.len(),
            rows: layout.rows.len(),
            source: "retained_box_groups",
        }
    }
}

/// The walk used to number the cells of a complete, measured word grid.
#[derive(Clone, Debug)]
pub struct GridTraversal {
    pub(super) order: InitialOrder,
    pub(super) requires_review: bool,
    pub(super) basis: &'static str,
    pub(super) support: OrderSupport,
    /// Independent gutter readings, indexed down each column.
    observed: Vec<Option<u32>>,
}

impl GridTraversal {
    pub(super) fn from_gutters(columns: usize, rows: usize, observed: Vec<Option<u32>>) -> Self {
        debug_assert_eq!(observed.len(), columns * rows);
        let down: Vec<_> = (0..observed.len()).collect();
        let across: Vec<_> = (0..rows)
            .flat_map(|r| (0..columns).map(move |c| c * rows + r))
            .collect();
        let support = OrderSupport {
            columns,
            rows,
            source: "measured_grid_cells",
        };
        let (order, requires_review, basis) = decide(&down, &across, Some(&observed), &support);
        Self { order, requires_review, basis, support, observed }
    }

    pub(super) fn gutter_numbers(&self, column: usize) -> &[Option<u32>] {
        let rows = self.support.rows;
        &self.observed[column * rows..(column + 1) * rows]
    }

    pub(super) fn ordinal(&self, column: usize, row: usize) -> usize {
        let slot = match self.order {
            InitialOrder::Rows => row * self.support.columns + column,
            InitialOrder::Columns => column * self.support.rows + row,
        };
        slot + 1
    }
}

/// A measured grid has already selected its walk. Elsewhere the label fitter
/// can still compare both physical orders.
pub(super) fn candidate_orders<'a>(
    grid: Option<&GridTraversal>,
    columns: &'a [usize],
    rows: &'a [usize],
) -> [&'a [usize]; 2] {
    match grid.map(|g| g.order) {
        Some(InitialOrder::Rows) => [rows, rows],
        Some(InitialOrder::Columns) => [columns, columns],
        None => [columns, rows],
    }
}

impl PageScan {
    /// Freeze the physical walks after every cut, replacement and keep decision.
    /// A removed heading or a replacement's parent must not set a word's final position.
    pub(super) fn settle_reading_order(
        &mut self,
        writing: WritingFrame,
        progress: &mut Stage<'_>,
    ) -> Option<Vec<usize>> {
        let (retained, excluded): (Vec<_>, _) =
            (0..self.words.len()).partition(|&i| !self.words[i].stray);
        if retained.is_empty() {
            return None;
        }
        let layout =
            crate::layout::PageLayout::reading(self.words.iter().map(|w| &w.quad), &retained, writing);
        let (columns, rows) = layout.including_excluded(&excluded);
        for (rank, &i) in rows.iter().enumerate() {
            self.words[i].row_rank = rank;
        }
        if columns.iter().copied().eq(0..self.words.len()) {
            return None;
        }
        for (rank, &i) in columns.iter().enumerate() {
            self.words[i].column_rank = rank;
        }
        Some(self.reindex_words(progress))
    }
}

/// Compare the two physical walks against absolute labels on a complete array.
/// Two distinguishing matches are needed so one misread cannot choose the walk.
fn order_from_slots(
    columns: &[usize],
    rows: &[usize],
    numbers: &[Option<u32>],
) -> Option<InitialOrder> {
    let matches = |walk: &[usize]| {
        walk.iter().enumerate().filter(|&(slot, &i)| numbers[i] == Some(slot as u32 + 1)).count()
    };
    let down = matches(columns);
    let across = matches(rows);
    if across >= down + 2 {
        Some(InitialOrder::Rows)
    } else if down >= across + 2 {
        Some(InitialOrder::Columns)
    } else {
        None
    }
}

// Deliberately no checksum or word-confidence parameters: neither is layout.
pub(super) fn decide(
    columns: &[usize],
    rows: &[usize],
    observed: Option<&[Option<u32>]>,
    support: &OrderSupport,
) -> (InitialOrder, bool, &'static str) {
    if columns == rows {
        return (InitialOrder::Columns, false, "same_retained_traversal");
    }
    if let Some(numbers) = observed {
        use crate::numbering::inversions;
        use std::cmp::Ordering;
        match inversions(numbers, columns).cmp(&inversions(numbers, rows)) {
            Ordering::Less => return (InitialOrder::Columns, false, "held_numbers"),
            Ordering::Greater => return (InitialOrder::Rows, false, "held_numbers"),
            Ordering::Equal => {}
        }
        // Two labels in the same column can increase in both walks, but only
        // one walk puts them in their printed slots (e.g. 4 and 7 in a 3×4 grid).
        if matches!(columns.len(), 12 | 15 | 18 | 21 | 24)
            && columns.len() == support.columns * support.rows
            && let Some(order) = order_from_slots(columns, rows, numbers)
        {
            return (order, false, "observed_number_slots");
        }
    }
    if let Some(order) = support.preferred() {
        // Preserve the user's default even near a tie, but do not present it
        // as settled when one missed/extra group could erase the preference.
        let sensitive = support.columns.abs_diff(support.rows) <= 1;
        (
            order,
            sensitive,
            if sensitive {
                "longest_dimension_first_near_tie"
            } else {
                "longest_dimension_first"
            },
        )
    } else {
        (
            InitialOrder::Columns,
            true,
            "equal_dimensions_unverified_layout",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rect(x: f32, y: f32, w: f32, h: f32) -> Quad {
        Quad([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])
    }

    #[test]
    fn longest_dimension_counts_cells_not_pixels_in_shared_writing_frame() {
        for scale in [0.2, 1., 8.] {
            for angle in [0., 17., 90., 180., 270.] {
                let writing = WritingFrame::Page(crate::page_frame::test_direction(angle));
                for (columns, rows, expected) in [
                    (2, 6, Some(InitialOrder::Columns)),
                    (6, 2, Some(InitialOrder::Rows)),
                    (1, 12, Some(InitialOrder::Columns)),
                    (12, 1, Some(InitialOrder::Rows)),
                    (2, 2, None),
                    (3, 4, Some(InitialOrder::Columns)),
                    (4, 3, Some(InitialOrder::Rows)),
                ] {
                    // Very wide words make even 2x6 physically wider than tall.
                    let quads: Vec<_> = (0..rows)
                        .flat_map(|row| {
                            (0..columns).map(move |col| {
                                writing.unproject(&rect(
                                    (71. + col as f32 * 250.) * scale,
                                    (43. + row as f32 * 25.) * scale,
                                    200. * scale,
                                    20. * scale,
                                ))
                            })
                        })
                        .collect();
                    let support = OrderSupport::measure(&quads, writing);
                    assert_eq!((support.columns, support.rows), (columns, rows));
                    assert_eq!(support.preferred(), expected);
                }
            }
        }
        assert_eq!(
            OrderSupport::measure(&[], WritingFrame::Local).preferred(),
            None
        );
    }

    #[test]
    fn only_distinguishing_labels_override_the_layout_default() {
        let down = [0, 1, 2, 3];
        let across = [0, 2, 1, 3];
        for (columns, rows) in [
            (2, 6),
            (6, 2),
            (2, 2),
            (0, 0),
            (3, 4),
            (4, 3),
            (2, 4),
            (4, 2),
        ] {
            let support = OrderSupport { columns, rows, source: "retained_box_groups" };
            let ascending = [None, Some(2), Some(3), None];
            let swapped = [None, Some(3), Some(2), None];
            assert_eq!(decide(&down, &across, Some(&ascending), &support),
                (InitialOrder::Columns, false, "held_numbers"));
            assert_eq!(decide(&down, &across, Some(&swapped), &support),
                (InitialOrder::Rows, false, "held_numbers"));
            assert_eq!(decide(&down, &down, Some(&swapped), &support),
                (InitialOrder::Columns, false, "same_retained_traversal"));
            let tied = [Some(1), None, None, Some(4)];
            let fallback = decide(&down, &across, None, &support);
            assert_eq!(decide(&down, &across, Some(&tied), &support), fallback);
            let (order, review, _) = fallback;
            assert_eq!(review, columns.abs_diff(rows) <= 1);
            assert_eq!(order, support.preferred().unwrap_or(InitialOrder::Columns));
        }
    }

    #[test]
    fn two_numbered_slots_on_one_margin_distinguish_a_complete_grid() {
        let columns: Vec<_> = (0..12).collect();
        let rows = [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11];
        let support = OrderSupport { columns: 3, rows: 4, source: "retained_box_groups" };
        let mut labels = [None; 12];
        labels[1] = Some(4);
        assert_eq!(decide(&columns, &rows, Some(&labels), &support).0, InitialOrder::Columns);
        labels[2] = Some(7);
        assert_eq!(decide(&columns, &rows, Some(&labels), &support),
            (InitialOrder::Rows, false, "observed_number_slots"));
    }
}
