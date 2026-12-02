//! Reconcile sparse numbered-label rows with the observed word/dot rows.
//! A terminal pair's local pitch must not override distinct rows farther away.
use super::*;
use crate::phrase::{GridTraversal, InitialOrder};

/// Where a guide's own numbered rows put its list, with half a row's pitch
/// of tolerance at each end. None when the guide carries no such rows.
fn label_row_span(view: &serde_json::Value, writing: WritingFrame) -> Option<(f32, f32)> {
    let rows = view["rows"].as_array()?;
    if rows.len() < 2 {
        return None;
    }
    let ys: Vec<f32> = rows
        .iter()
        .filter_map(|r| {
            let line: [(f32, f32); 2] = serde_json::from_value(r["line"].clone()).ok()?;
            Some(Bounds::of(&writing.project(&Quad([line[0], line[1], line[1], line[0]]))).y())
        })
        .collect();
    if ys.len() != rows.len() {
        return None;
    }
    let pitch = median(ys.windows(2).map(|p| p[1] - p[0]).collect());
    Some((ys[0] - 0.5 * pitch, ys[ys.len() - 1] + 0.5 * pitch))
}

/// A counted window can be off by a whole row even when all its gaps look
/// regular. Preserve the ordinal origin from the numbered guide if the
/// complete predicted run is occupied, including the newly admitted end.
fn numbered_span(
    guides: &[(ColumnBounds, serde_json::Value)],
    boxes: &[Bounds],
    writing: WritingFrame,
) -> Option<(f32, f32)> {
    let count = guides.first()?.1["rows"].as_array()?.len();
    if count < 2 || !matches!(count * guides.len(), 12 | 24) {
        return None;
    }
    let mut shifted = false;
    let mut top = f32::INFINITY;
    let mut bottom = f32::NEG_INFINITY;
    for (column, (bounds, guide)) in guides.iter().enumerate() {
        let rows = guide["rows"].as_array()?;
        if rows.len() != count {
            return None;
        }
        let first = rows[0]["ordinal"].as_u64()?;
        let start = (1 + column * count) as u64;
        let end = start + count as u64;
        let mut measured = 0;
        for (i, row) in rows.iter().enumerate() {
            let ordinal = row["ordinal"].as_u64()?;
            if ordinal != first + i as u64 {
                return None;
            }
            if row["observed_label"] == true {
                if !(start..end).contains(&ordinal) {
                    return None;
                }
                measured += 1;
            }
        }
        if measured < 2 {
            return None;
        }
        let (lo, hi) = label_row_span(guide, writing)?;
        let pitch = (hi - lo) / count as f32;
        let offset = (start as f32 - first as f32) * pitch;
        shifted |= first != start;
        for i in 0..count {
            let centre = lo + offset + (i as f32 + 0.5) * pitch;
            if !boxes.iter().any(|b| {
                let overlap = b.r.min(bounds.right_at(b.y())) - b.l.max(bounds.left(b.y()));
                (b.y() - centre).abs() < 0.45 * pitch && overlap >= 1.2 * b.h() && b.h() > 0.
            }) {
                return None;
            }
        }
        top = top.min(lo + offset);
        bottom = bottom.max(hi + offset);
    }
    shifted.then_some((top, bottom))
}

/// Two neighboring numerals can predict too short a list on a perspective
/// photograph. Before clipping membership to that prediction, check whether
/// the photographed word bodies form a full run at the measured ordinals.
fn occupied_word_span(
    guides: &[(ColumnBounds, serde_json::Value)],
    boxes: &[Bounds],
    writing: WritingFrame,
) -> Option<(f32, f32)> {
    let mut count = None;
    let mut span = (f32::INFINITY, f32::NEG_INFINITY);
    let mut extended = false;
    for (column, (bounds, view)) in guides.iter().enumerate() {
        let labels = view["rows"].as_array()?;
        let members: Vec<_> = boxes.iter().enumerate().filter_map(|(i, b)| {
            let overlap = b.r.min(bounds.right_at(b.y())) - b.l.max(bounds.left(b.y()));
            (b.y() >= bounds.top && b.y() <= bounds.bottom && b.h() > 0.
                && overlap >= 1.2 * b.h()).then_some(i)
        }).collect();
        let rows = layout::detector_rows(boxes, &members);
        let n = rows.len();
        if n < 2 || !matches!(n * guides.len(), 12 | 24)
            || count.replace(n).is_some_and(|old| old != n) || labels.len() > n {
            return None;
        }
        extended |= labels.len() < n;
        let centres: Vec<_> = rows.iter().map(|ids| {
            median(ids.iter().map(|&id| boxes[id].y()).collect())
        }).collect();
        let gaps: Vec<_> = centres.windows(2).map(|p| p[1] - p[0]).collect();
        let pitch = median(gaps.clone());
        // Half-row and double-row gaps signal a split or a vacancy.
        if pitch <= 0. || gaps.iter().any(|g| *g <= pitch * 0.5 || *g >= pitch * 1.5) {
            return None;
        }
        let mut matched = std::collections::BTreeSet::new();
        for row in labels.iter().filter(|r| r["observed_label"] == true) {
            let ordinal = row["ordinal"].as_u64()? as usize;
            let i = ordinal.checked_sub(1 + column * n)?;
            let [a, b] = serde_json::from_value::<[(f32, f32); 2]>(row["line"].clone()).ok()?;
            let label_y = Bounds::of(&writing.project(&Quad([a, b, b, a]))).y();
            if (label_y - centres.get(i)?).abs() >= 0.45 * pitch { return None; }
            matched.insert(i);
        }
        if matched.len() < 2 { return None; }
        span.0 = span.0.min(centres[0] - 0.5 * gaps[0]);
        span.1 = span.1.max(centres[n - 1] + 0.5 * gaps[n - 2]);
    }
    extended.then_some(span)
}

// When every row has both a photographed number and a distinct word-side
// contour, those observations fix the cells. A footer cannot stand in for
// a missed word merely because it brings a layout cluster up to twelve.
fn complete_numbered_rows(
    guides: &[(ColumnBounds, serde_json::Value)],
    anchors: &[Anchor],
    boxes: &[Bounds],
    writing: WritingFrame,
    observed: &[Vec<serde_json::Value>],
) -> Option<Vec<Vec<serde_json::Value>>> {
    let largest = anchors
        .iter()
        .filter(|a| a.split.is_none())
        .filter_map(|a| a.ordinal)
        .max()? as usize;
    if !matches!(largest, 12 | 24) || largest % guides.len() != 0 {
        return None;
    }
    let count = largest / guides.len();
    if count < 2 {
        return None;
    }
    // An isolated dot can turn a cluster of eleven word rows into an apparent
    // twelve-row list. Bridge unread numerals only to resolve that ambiguity.
    // When the layout itself is incomplete, leave recovery to its own pass.
    let dot_only_slot = observed.iter().all(|rows| rows.len() == count)
        && observed.iter().flatten().any(|r| {
            r["source_observations"]
                .as_array()
                .is_some_and(Vec::is_empty)
                && r["dots"].as_array().is_some_and(|dots| !dots.is_empty())
        });
    let mut columns = Vec::new();
    for (i, (guide, view)) in guides.iter().enumerate() {
        let predicted = view["rows"]
            .as_array()
            .filter(|rows| dot_only_slot && rows.len() == count);
        let mut measured = 0;
        let mut ys = Vec::new();
        for n in i * count + 1..=(i + 1) * count {
            let mut marks = anchors.iter().filter(|a| {
                a.split.is_none()
                    && a.ordinal == Some(n as u32)
                    && (a.bounds.r - guide.left(a.bounds.y())).abs() < 1.2 * a.bounds.h()
            });
            // A missed numeral does not invalidate all the others. Only a
            // complete, ordinal-indexed fit can bridge it, and every proposed
            // position must still have a distinct contour on the word side.
            let y = if let Some(mark) = marks.next() {
                measured += 1;
                mark.bounds.y()
            } else {
                let row = &predicted?[n - i * count - 1];
                if row["ordinal"].as_u64()? != n as u64 {
                    return None;
                }
                let [a, b] = serde_json::from_value::<[(f32, f32); 2]>(row["line"].clone()).ok()?;
                Bounds::of(&writing.project(&Quad([a, b, b, a]))).y()
            };
            if marks.next().is_some() || ys.last().is_some_and(|p| *p >= y) {
                return None;
            }
            ys.push(y);
        }
        if measured < 2 || 2 * measured < count {
            return None;
        }
        let mut rows = Vec::new();
        for (k, &y) in ys.iter().enumerate() {
            let up = if k > 0 { y - ys[k - 1] } else { ys[1] - y };
            let down = ys.get(k + 1).map_or(up, |v| v - y);
            let sources: Vec<_> = boxes
                .iter()
                .enumerate()
                .filter_map(|(j, b)| {
                    let overlap = b.r.min(guide.right_at(b.y())) - b.l.max(guide.left(b.y()));
                    (b.y() > y - 0.5 * up
                        && b.y() < y + 0.5 * down
                        && overlap > 0.85 * b.h()
                        && b.h() > 0.18 * up.min(down)
                        && b.h() < 1.8 * up.max(down))
                    .then_some(j)
                })
                .collect();
            if sources.is_empty() {
                return None;
            }
            rows.push(json!({"y":y,"source_observations":sources,"dots":[]}));
        }
        columns.push(rows);
    }
    Some(columns)
}

/// Some 24-place forms contain only twelve words. Printed numbers still
/// delimit the writing area even when their column has no handwriting.
fn occupied_first_half(
    guides: &[(ColumnBounds, serde_json::Value)],
    observed: &[Vec<serde_json::Value>],
    writing: WritingFrame,
) -> Option<std::ops::Range<usize>> {
    let [(_, first), (_, second)] = guides else {
        return None;
    };
    let [words, empty] = observed else {
        return None;
    };
    if !empty.is_empty() {
        return None;
    }
    let labels = first["rows"].as_array()?;
    if labels.len() != 12
        || !labels
            .iter()
            .enumerate()
            .all(|(i, r)| r["ordinal"].as_u64() == Some(1 + i as u64))
        || labels
            .iter()
            .filter(|r| r["observed_label"] == true)
            .count()
            < 2
    {
        return None;
    }
    let printed: Vec<_> = second["rows"]
        .as_array()?
        .iter()
        .filter(|r| r["observed_label"] == true)
        .filter_map(|r| r["ordinal"].as_u64())
        .collect();
    if printed.first() != Some(&13)
        || printed.last() != Some(&24)
        || !printed.windows(2).all(|p| p[0] < p[1])
    {
        return None;
    }
    let centres: Option<Vec<_>> = labels
        .iter()
        .map(|r| {
            let [a, b]: [(f32, f32); 2] = serde_json::from_value(r["line"].clone()).ok()?;
            Some(Bounds::of(&writing.project(&Quad([a, b, b, a]))).y())
        })
        .collect();
    let centres = centres?;
    let pitch = median(centres.windows(2).map(|p| p[1] - p[0]).collect());
    let start = words.windows(12).position(|window| {
        window.iter().zip(&centres).all(|(w, c)| {
            w["source_observations"]
                .as_array()
                .is_some_and(|s| !s.is_empty())
                && (y(w) - c).abs() < 0.45 * pitch
        })
    })?;
    Some(start..start + 12)
}

/// A detector may isolate a descender halfway between two numbered lines.
/// Keep a row for each photographed word when the label guide independently
/// accounts for every word body and the extra contour lies within a body's width.
fn interrow_fragment(
    rows: &[serde_json::Value], view: &serde_json::Value, boxes: &[Bounds], writing: WritingFrame,
) -> Option<usize> {
    let labels = view["rows"].as_array()?;
    if labels.len() < 3 || rows.len() != labels.len() + 1
        || labels.iter().filter(|r| r["observed_label"] == true).count() * 2 < labels.len() {
        return None;
    }
    let first = labels[0]["ordinal"].as_u64()?;
    let mut centres = Vec::new();
    for (i, label) in labels.iter().enumerate() {
        if label["ordinal"].as_u64()? != first + i as u64 { return None; }
        let [a, b]: [(f32, f32); 2] = serde_json::from_value(label["line"].clone()).ok()?;
        centres.push(Bounds::of(&writing.project(&Quad([a, b, b, a]))).y());
    }
    let pitch = median(centres.windows(2).map(|p| p[1]-p[0]).collect());
    if pitch <= 0. { return None; }
    let mut unused = None;
    for (j, r) in rows.iter().enumerate() {
        if centres.iter().any(|&c| (y(r) - c).abs() < pitch / 3.) { continue; }
        if unused.replace(j).is_some() { return None; }
    }
    let j = unused?;
    if j == 0 || j + 1 == rows.len() || !rows[j]["dots"].as_array()?.is_empty() { return None; }
    if !centres.iter().zip(rows.iter().enumerate().filter(|(i, _)| *i != j))
        .all(|(c, (_, row))| (y(row)-c).abs() < pitch / 3. && row["source_observations"].as_array().is_some_and(|s| !s.is_empty())) {
        return None;
    }
    let [source] = rows[j]["source_observations"].as_array()?.as_slice() else { return None };
    let fragment = boxes[source.as_u64()? as usize];
    if fragment.h().max(fragment.r-fragment.l) >= pitch * 0.5 { return None; }
    let inside_word_span = [j-1,j+1].iter().any(|&i| {
        rows[i]["source_observations"].as_array().into_iter().flatten().filter_map(|s| s.as_u64())
            .any(|s| { let body = boxes[s as usize]; body.l <= fragment.l && fragment.r <= body.r })
    });
    inside_word_span.then_some(j)
}

pub(super) fn reconcile(
    guides: &mut [(ColumnBounds, serde_json::Value)],
    all: &[Quad],
    anchors: &[Anchor],
    writing: WritingFrame,
    trace: &mut Option<DecisionTrace>,
) -> (usize, Option<GridTraversal>) {
    if guides.is_empty() {
        return (0, None);
    }
    let boxes: Vec<_> = all
        .iter()
        .map(|q| Bounds::of(&writing.project(q)))
        .collect();
    // Before partitioning, one detector rectangle may bridge two columns.
    // Its row exists in BOTH domains. Likewise an isolated first row must not
    // disappear just because dominant_word_block chose the lower four rows.
    // Geometry owns these observations; membership from clustering is a seed,
    // not a veto on spatially present word ink.
    // Numbers that establish rows 1..N say where the list is, and a heading or
    // a footer is not a cell of it however close the sheet prints them:
    // page-18 sets its title two line-heights above row 1 and a second section
    // a line-height below row 12, and the block a guide's span comes from
    // never breaks for either. The span is every guide's rows together, not
    // each guide's own: page-12 numbers four columns of six, and a column
    // bounded by its own rows keeps a quarter of a 24-word list.
    let measured_span = numbered_span(guides, &boxes, writing)
        .or_else(|| occupied_word_span(guides, &boxes, writing));
    let list = measured_span.or_else(|| {
        guides
            .iter()
            .filter_map(|(_, view)| label_row_span(view, writing))
            .reduce(|(t, b), (t2, b2)| (t.min(t2), b.max(b2)))
    });
    for (column, view) in guides.iter_mut() {
        let mut members: Vec<usize> =
            serde_json::from_value(view["word_layout_members"].clone()).unwrap_or_default();
        if let Some((top, bottom)) = list {
            members.retain(|&i| boxes[i].y() >= top && boxes[i].y() <= bottom);
            view["label_row_span"] = json!([top, bottom]);
        }
        let heights: Vec<_> = members.iter().map(|&i| boxes[i].h()).collect();
        // When letter spacing breaks word clustering, measured numbers still
        // give us a scale and a row centre. Require word-side detector ink.
        let mut labelled_rows = Vec::new();
        let height = if heights.is_empty() {
            let Some(scale) = view["measured_label_height"].as_f64() else {
                continue;
            };
            for row in view["rows"].as_array().into_iter().flatten() {
                if row["observed_label"] == true {
                    if let Ok([a, b]) =
                        serde_json::from_value::<[(f32, f32); 2]>(row["line"].clone())
                    {
                        labelled_rows.push(Bounds::of(&writing.project(&Quad([a, b, b, a]))).y());
                    }
                }
            }
            if labelled_rows.len() < 2 || scale <= 0. {
                continue;
            }
            scale as f32
        } else {
            median(heights)
        };
        let mut added = Vec::new();
        for (i, b) in boxes.iter().enumerate() {
            let overlap = b.r.min(column.right_at(b.y())) - b.l.max(column.left(b.y()));
            if !members.contains(&i)
                && b.y() >= list.map_or(column.top, |(t, _)| t)
                && b.y() <= list.map_or(column.bottom, |(_, b)| b)
                && b.h() >= 0.5 * height
                && b.h() <= 2. * height
                && if labelled_rows.is_empty() {
                    overlap >= 1.2 * b.h()
                } else {
                    overlap >= 0.45 * b.h()
                        && labelled_rows.iter().any(|&y| (y - b.y()).abs() < height)
                }
            {
                members.push(i);
                added.push(i);
            }
        }
        view["spatial_row_additions"] = json!(added);
        view["word_layout_members"] = json!(members);
    }
    let mut observed: Vec<Vec<serde_json::Value>> = guides
        .iter()
        .map(|(column, view)| {
            let members: Vec<_> = view["word_layout_members"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|v| v.as_u64().map(|i| i as usize))
                .filter(|&i| i < boxes.len())
                .collect();
            let groups = layout::detector_rows(&boxes, &members);
            let mut rows: Vec<_> = groups
                .iter()
                .map(|g| {
                    let top = g.iter().map(|&i| boxes[i].t).reduce(f32::min).unwrap();
                    let bottom = g.iter().map(|&i| boxes[i].b).reduce(f32::max).unwrap();
                    json!({"y":(top+bottom)/2., "source_observations":g, "dots":[]})
                })
                .collect();
            if rows.len() < 2 {
                return rows;
            }
            let ys: Vec<_> = rows
                .iter()
                .map(|r| r["y"].as_f64().unwrap() as f32)
                .collect();
            let pitch = median(ys.windows(2).map(|p| p[1] - p[0]).collect());
            // Dots locate rows without requiring the adjacent digit to be detected
            // or readable. Use only isolated marks belonging to the accepted track.
            let dots: Vec<_> = view["dot_reconciliation"]["measured_dot_edges"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|d| {
                    view["dot_reconciliation"]["supports"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .any(|s| {
                            s["candidate"] == d["candidate"] && s["isolation"]["isolated"] == true
                        })
                })
                .filter_map(|d| {
                    let [l, t, r, b] =
                        serde_json::from_value::<[f32; 4]>(d["photo_bounds"].clone()).ok()?;
                    let y = Bounds::of(&writing.project(&Bounds { l, t, r, b }.quad())).y();
                    Some((d["candidate"].clone(), y))
                })
                .collect();
            let nearest = |y: f32| {
                (0..ys.len())
                    .min_by(|&a, &b| (ys[a] - y).abs().total_cmp(&(ys[b] - y).abs()))
                    .unwrap()
            };
            let offsets: Vec<_> = dots
                .iter()
                .filter_map(|(_, y)| {
                    let delta = y - ys[nearest(*y)];
                    (delta.abs() < pitch * 0.45).then_some(delta)
                })
                .collect();
            if !offsets.is_empty() {
                // Dot centres usually sit below word centres. Estimate that offset
                // from observed rows, rather than treating the dot as a word centre.
                let offset = median(offsets);
                for (id, dot_y) in dots {
                    let y = dot_y - offset;
                    let i = nearest(y);
                    if (ys[i] - y).abs() < pitch * 0.45 {
                        rows[i]["dots"].as_array_mut().unwrap().push(id);
                    } else if y >= column.top && y <= column.bottom {
                        rows.push(json!({"y":y,"source_observations":[],"dots":[id]}));
                    }
                }
            }
            rows.sort_by(|a, b| {
                a["y"]
                    .as_f64()
                    .unwrap()
                    .total_cmp(&b["y"].as_f64().unwrap())
            });
            rows
        })
        .collect();
    let original = observed.clone();
    for ((_, view), rows) in guides.iter().zip(&mut observed) {
        if let Some(j) = interrow_fragment(rows, view, &boxes, writing) {
            let fragment = rows.remove(j);
            DecisionTrace::push(trace, || json!({"rule":"interrow_detector_fragment",
                "source_observations":fragment["source_observations"],"y":y(&fragment)}));
        }
    }
    let occupied = occupied_first_half(guides, &observed, writing);
    let active_count = if let Some(range) = occupied {
        observed[0] = observed[0][range].to_vec();
        observed.truncate(1);
        DecisionTrace::push(trace, || {
            json!({"rule":"unwritten_numbered_column",
            "printed_ordinals":[13,24],"occupied_ordinals":[1,12]})
        });
        1
    } else {
        guides.len()
    };
    let guides = &mut guides[..active_count];
    let mut numbering_restored = false;
    if let Some(numbered) = complete_numbered_rows(guides, anchors, &boxes, writing, &observed) {
        let agrees = numbered.iter().zip(&observed).all(|(labels, words)| {
            let pitch = median(labels.windows(2).map(|p| y(&p[1]) - y(&p[0])).collect());
            labels.len() == words.len()
                && labels
                    .iter()
                    .zip(words)
                    .all(|(l, w)| (y(l) - y(w)).abs() < 0.45 * pitch)
        });
        if !agrees {
            observed = numbered;
            numbering_restored = true;
        }
    }
    let selected = select_layout(&observed);
    if let Some(ref ranges) = selected {
        for (rows, range) in observed.iter_mut().zip(ranges) {
            *rows = rows[range.clone()].to_vec();
        }
        // Use a shared list span. A heading excluded by the layout must not
        // become ink in its first cell merely because the old span included it.
        let top = observed
            .iter()
            .map(|rows| y(&rows[0]) - (y(&rows[1]) - y(&rows[0])) / 2.)
            .reduce(f32::min)
            .unwrap();
        let bottom = observed
            .iter()
            .map(|rows| {
                let n = rows.len();
                y(&rows[n - 1]) + (y(&rows[n - 1]) - y(&rows[n - 2])) / 2.
            })
            .reduce(f32::max)
            .unwrap();
        for (bounds, view) in guides.iter_mut() {
            let (lo, hi) = measured_span.unwrap_or((bounds.top, bounds.bottom));
            bounds.top = lo.max(top);
            bounds.bottom = hi.min(bottom);
            view["shared_list_y_span"] = json!([bounds.top, bounds.bottom]);
        }
    }
    let counts: Vec<_> = observed.iter().map(Vec::len).collect();
    let total: usize = counts.iter().sum();
    let accepted = selected.is_some();
    let traversal = accepted.then(|| grid_traversal(guides, &observed, anchors));
    for (column, ((bounds, view), rows)) in guides.iter_mut().zip(observed).enumerate() {
        let previous = view["rows"].clone();
        let diagnostic = json!({"rule":"grid_row_reconciliation","status":"evaluated",
            "accepted":accepted,"column":column,"observed_rows":rows,
            "column_counts":counts,"total_cells":total,"allowed_totals":[12,24],
            "numbered_across":traversal.as_ref().is_some_and(|g| g.order == InitialOrder::Rows),
            "observed_gutter_numbers":traversal.as_ref().map(|g| g.gutter_numbers(column)),
            "traversal_basis":traversal.as_ref().map(|g| g.basis),
            "previous_rows":previous,"all_observed_rows":original[column],"extra_ocr_calls":0,
            "reason":if numbering_restored {"complete_numbered_rows_with_word_ink"} else if accepted {"observed_word_and_dot_rows"} else {"layout_count_unresolved"}});
        DecisionTrace::push(trace, || diagnostic.clone());
        view["row_fit"] = diagnostic;
        let Some(grid) = &traversal else {
            // The caller must disable global enforcement for this unresolved
            // layout. The old rows remain diagnostic, never fallback cells.
            view["rows"] = json!([]);
            continue;
        };
        view["rows"] = json!(rows.iter().enumerate().map(|(row, observation)| {
            let y = observation["y"].as_f64().unwrap() as f32;
            let q = writing.unproject(&Quad([(bounds.left(y),y),(bounds.right,y),
                                             (bounds.right,y),(bounds.left(y),y)]));
            json!({"line":[q.0[0],q.0[1]],"ordinal":grid.ordinal(column, row),
                "ordinal_inferred":true,"observed_label":false,
                "method":"observed_word_and_dot_rows",
                "source_observations":observation["source_observations"],"dots":observation["dots"]})
        }).collect::<Vec<_>>());
    }
    (active_count, traversal)
}

fn y(row: &serde_json::Value) -> f32 {
    row["y"].as_f64().unwrap() as f32
}

/// On a complete rectangular grid the same fields admit two numbering schemes.
/// Locate the actual numerals before assigning an ordinal to any unlabeled field.
fn grid_traversal(
    guides: &[(ColumnBounds, serde_json::Value)],
    observed: &[Vec<serde_json::Value>],
    anchors: &[Anchor],
) -> GridTraversal {
    let columns = guides.len();
    let rows = observed[0].len();
    let fields: Vec<_> = guides.iter().zip(observed)
        .map(|((guide, view), cells)| {
            let centers: Vec<_> = cells.iter().map(y).collect();
            let pitch = median(centers.windows(2).map(|p| p[1] - p[0]).collect());
            let width = view["label_gutter_width"].as_f64().unwrap_or(0.) as f32;
            (guide, width, centers, pitch)
        })
        .collect();
    let mut digits = vec![std::collections::BTreeSet::new(); columns * rows];
    for mark in anchors {
        let Some(n) = mark.ordinal.filter(|&n| (1..=digits.len() as u32).contains(&n)) else {
            continue;
        };
        let mut owners = fields.iter().enumerate().filter_map(|(c, (guide, width, centers, pitch))| {
            guide.label_row(mark.bounds, *width, centers, *pitch).map(|r| c * rows + r)
        });
        if let Some(cell) = owners.next() && owners.next().is_none() {
            digits[cell].insert(n);
        }
    }
    let numbers: Vec<_> = digits.iter()
        .map(|found| found.first().copied().filter(|_| found.len() == 1))
        .collect();
    GridTraversal::from_gutters(columns, rows, numbers)
}

/// Fit complete rectangular layouts, preserving every dot-supported row.
/// Compare contiguous row windows by spacing smoothness, not word recognition.
/// A heading can be outside a list; an internal observed row cannot be skipped.
fn select_layout(rows: &[Vec<serde_json::Value>]) -> Option<Vec<std::ops::Range<usize>>> {
    for total in [24, 12] {
        if total % rows.len() != 0 {
            continue;
        }
        // At most one peripheral heading per column may be outside the list.
        // Never turn a nearly complete 24-word layout into twelve by silently
        // discarding half its rows to satisfy the count.
        if rows.iter().any(|r| r.len() > total / rows.len() + 1) {
            continue;
        }
        let n = total / rows.len();
        if n < 2 || rows.iter().any(|r| r.len() < n) {
            continue;
        }
        let windows: Option<Vec<_>> = rows
            .iter()
            .map(|column| {
                (0..=column.len() - n)
                    .filter(|&start| {
                        column.iter().enumerate().all(|(i, r)| {
                            (start..start + n).contains(&i)
                                || r["dots"].as_array().unwrap().is_empty()
                        })
                    })
                    .map(|start| {
                        let gaps: Vec<_> = column[start..start + n]
                            .windows(2)
                            .map(|p| y(&p[1]) - y(&p[0]))
                            .collect();
                        let pitch = median(gaps.clone()).max(1.);
                        let cost = gaps
                            .windows(2)
                            .map(|p| ((p[1] - p[0]) / pitch).powi(2))
                            .sum::<f32>();
                        (start, cost)
                    })
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(start, _)| start..start + n)
            })
            .collect();
        if windows.is_some() {
            return windows;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(y: f32, ordinal: u32) -> serde_json::Value {
        json!({"line":[[10., y],[40., y]],"ordinal":ordinal,"observed_label":false})
    }

    #[test]
    fn gutter_readings_choose_both_cell_ordinals_and_the_emitted_walk() {
        use crate::numbering::Numbering;
        use crate::phrase::{PageScan, WordBox};

        let mut guides = Vec::new();
        let mut quads = Vec::new();
        for left in [20., 120., 220.] {
            let first = quads.len();
            for y in [10., 30., 50., 70.] {
                quads.push(Bounds { l: left + 3., r: left + 60., t: y - 5., b: y + 5. }.quad());
            }
            let bounds = ColumnBounds {
                intercept: left, slope: 0., right: left + 85., right_slope: 0., top: 0., bottom: 80.,
            };
            guides.push((bounds, json!({"word_layout_members":(first..quads.len()).collect::<Vec<_>>(),
                "label_gutter_width":15., "rows":[]})));
        }
        let mark = |x: f32, y: f32, n| Anchor {
            source: 0, bounds: Bounds { l:x-2., r:x+2., t:y-3., b:y+3. },
            ordinal: Some(n), literal: n.to_string(), confidence: 1., split: None,
        };
        for (marks, expected) in [
            (vec![mark(12., 30., 4), mark(12., 50., 7)], InitialOrder::Rows),
            // A duplicate read and a digit inside a word leave the geometric default.
            (vec![mark(12., 30., 4), mark(12., 30., 4), mark(35., 50., 7)], InitialOrder::Columns),
        ] {
            let mut guides = guides.clone();
            let (_, grid_traversal) = reconcile(&mut guides, &quads, &marks, WritingFrame::Local, &mut None);
            assert_eq!(grid_traversal.as_ref().unwrap().order, expected);
            let words: Vec<_> = quads.iter().enumerate().map(|(i, &q)| {
                let mut word = WordBox::read_at(q);
                word.column_rank = i;
                word.number = guides[i / 4].1["rows"][i % 4]["ordinal"].as_u64().map(|n| n as u32);
                assert_eq!(word.evidence.observed_number(), None);
                word
            }).collect();
            let mut page = PageScan {
                page_direction: None, grid_traversal: None, width: 320, height: 80,
                numbering: Numbering::Held {
                    numbers: words.iter().map(|w| w.number).collect(), count: 12,
                    missing: vec![], out_of_place: vec![], unresolved: vec![],
                },
                words, sources: vec![], join_trials: vec![],
            };
            page.settle_reading_order(WritingFrame::Local, &mut Stage::new(None, quads.len()));
            assert_eq!(page.initial_traversal().order, InitialOrder::Columns);
            page.grid_traversal = grid_traversal;
            assert_eq!(page.initial_traversal().order, expected);
            for (slot, i) in page.by_numbers().into_iter().enumerate() {
                assert_eq!(page.words[i].number, Some(slot as u32 + 1));
            }
        }
    }

    #[test]
    fn an_empty_printed_half_preserves_the_twelve_occupied_rows() {
        let bounds = ColumnBounds {
            intercept: 10.,
            slope: 0.,
            right: 240.,
            right_slope: 0.,
            top: 10.,
            bottom: 630.,
        };
        let printed = |start: u32| {
            json!({"rows": (0..12).map(|i| {
            let mut label = row(50. * (i+1) as f32, start + i as u32);
            label["observed_label"] = json!(true);
            label
        }).collect::<Vec<_>>()})
        };
        let guides = [(bounds, printed(1)), (bounds, printed(13))];
        let words: Vec<_> = (0..=12)
            .map(|i| {
                json!({"y":50.*i as f32,
            "source_observations":[i], "dots":[]})
            })
            .collect();
        assert_eq!(
            occupied_first_half(&guides, &[words.clone(), vec![]], WritingFrame::Local),
            Some(1..13)
        );
        assert!(
            occupied_first_half(
                &guides,
                &[words.clone(), vec![words[1].clone()]],
                WritingFrame::Local
            )
            .is_none()
        );
        let mut missing = words;
        missing.remove(6);
        assert!(occupied_first_half(&guides, &[missing, vec![]], WritingFrame::Local).is_none());
    }

    /// page-18 prints a title two line-heights above row 1 and a second
    /// section a line-height below row 12, and the word block a guide's span
    /// comes from breaks for neither. The rows its numbers establish say where
    /// the list is, and half a pitch either side is all the tolerance they need.
    #[test]
    fn a_guides_numbered_rows_bound_its_list() {
        let view = json!({"rows":(1..=12).map(|i| row(441. + 55.6 * (i - 1) as f32, i)).collect::<Vec<_>>()});
        let (top, bottom) = label_row_span(&view, WritingFrame::Local).unwrap();
        assert!((top - (441. - 27.8)).abs() < 1., "{top}");
        assert!((bottom - (1052.6 + 27.8)).abs() < 1., "{bottom}");
        // A title at 250 and a footer at 1140 are outside it; every list row is in.
        assert!(250. < top && 1140. > bottom);
        for i in 0..12 {
            let y = 441. + 55.6 * i as f32;
            assert!(y >= top && y <= bottom, "row {i} at {y}");
        }
    }

    #[test]
    fn a_footer_cannot_displace_row_one_from_a_measured_numbered_list() {
        let bounds = ColumnBounds {
            intercept: 10.,
            slope: 0.,
            right: 240.,
            right_slope: 0.,
            top: 86.,
            bottom: 674.,
        };
        let boxes: Vec<_> = (1..=13)
            .map(|n| Bounds {
                l: 35.,
                r: 180.,
                t: 50. * n as f32 - 12.,
                b: 50. * n as f32 + 12.,
            })
            .collect();
        let rows: Vec<_> = (2..=13)
            .map(|n| {
                let mut r = row(50. * n as f32, n);
                r["observed_label"] = json!((4..=12).contains(&n));
                r
            })
            .collect();
        let guide = json!({"rows":rows,"word_layout_members":(1..13).collect::<Vec<_>>()});
        let mut guides = vec![(bounds, guide)];
        assert!(numbered_span(&guides, &boxes[1..], WritingFrame::Local).is_none());
        let quads: Vec<_> = boxes.iter().map(|b| b.quad()).collect();
        reconcile(&mut guides, &quads, &[], WritingFrame::Local, &mut None);
        let (bounds, v) = &guides[0];
        assert_eq!(v["rows"][0]["source_observations"], json!([0]));
        assert_eq!(v["rows"][11]["source_observations"], json!([11]));
        assert!(bounds.top < 50. && bounds.bottom < 650.);
    }

    #[test]
    fn an_unread_numeral_can_restore_an_occupied_row_displaced_by_a_dot() {
        let guide = ColumnBounds {
            intercept: 30.,
            slope: 0.,
            right: 240.,
            right_slope: 0.,
            top: 25.,
            bottom: 625.,
        };
        let words: Vec<_> = (1..=12)
            .map(|n| {
                let y = 50. * n as f32;
                Bounds {
                    l: 42.,
                    r: 180.,
                    t: y - 15.,
                    b: y + 15.,
                }
            })
            .collect();
        let anchors: Vec<_> = (1..=12)
            .filter(|n| *n != 4)
            .map(|n| Anchor {
                source: n as usize,
                bounds: Bounds {
                    l: 10.,
                    r: 29.,
                    ..words[n as usize - 1]
                },
                ordinal: Some(n),
                literal: n.to_string(),
                confidence: 1.,
                split: None,
            })
            .collect();
        let guides = [(
            guide,
            json!({"rows": (1..=12).map(|n| row(n as f32 * 50., n)).collect::<Vec<_>>() }),
        )];
        let mut observed: Vec<_> = (0..12)
            .filter(|i| *i != 3)
            .map(|i| json!({"y":words[i].y(), "source_observations":[i], "dots":[]}))
            .collect();
        let recover = |boxes: &[Bounds], rows: &[serde_json::Value]| {
            complete_numbered_rows(
                &guides,
                &anchors,
                boxes,
                WritingFrame::Local,
                &[rows.to_vec()],
            )
        };
        assert!(recover(&words, &observed).is_none());
        observed.insert(8, json!({"y":475., "source_observations":[], "dots":[0]}));
        assert_eq!(
            recover(&words, &observed).unwrap()[0][3]["source_observations"],
            json!([3])
        );
        let mut blank = words;
        blank.remove(3);
        assert!(recover(&blank, &observed).is_none());
    }

    #[test]
    fn a_guide_without_numbered_rows_bounds_nothing() {
        assert!(label_row_span(&json!({}), WritingFrame::Local).is_none());
        assert!(label_row_span(&json!({"rows":[]}), WritingFrame::Local).is_none());
        // One row cannot give a pitch, so it cannot give a span either.
        assert!(label_row_span(&json!({"rows":[row(100., 1)]}), WritingFrame::Local).is_none());
    }

    /// page-12 numbers one 24-word list across four columns. Each column's
    /// rows vouch for a quarter of it, so a list bounded by one guide's rows
    /// keeps a quarter; the span is every guide's rows together.
    #[test]
    fn a_list_numbered_across_columns_is_bounded_by_all_of_its_rows() {
        let top_half = json!({"rows":(1..=6).map(|i| row(100. + 50. * (i - 1) as f32, i)).collect::<Vec<_>>()});
        let bottom_half = json!({"rows":(7..=12).map(|i| row(400. + 50. * (i - 7) as f32, i)).collect::<Vec<_>>()});
        let alone = label_row_span(&top_half, WritingFrame::Local).unwrap();
        assert!(alone.1 < 400., "one guide's rows stop at its own last row");
        let union = [&top_half, &bottom_half]
            .into_iter()
            .filter_map(|v| label_row_span(v, WritingFrame::Local))
            .reduce(|(t, b), (t2, b2)| (t.min(t2), b.max(b2)))
            .unwrap();
        assert!(union.0 <= alone.0 && union.1 >= 625., "{union:?}");
    }

    #[test]
    fn nearly_twenty_four_rows_cannot_be_discarded_to_make_twelve() {
        let rows = |n| {
            (0..n)
                .map(|i| json!({"y":i as f32*50.,"dots":[]}))
                .collect::<Vec<_>>()
        };
        assert!(select_layout(&[rows(11), rows(12)]).is_none());
        assert!(select_layout(&[rows(12), rows(12)]).is_some());
    }

    #[test]
    fn complete_photographed_rows_can_extend_a_short_numbered_guide() {
        let bounds = ColumnBounds { intercept: 30., slope: 0., right: 220.,
            right_slope: 0., top: 0., bottom: 710. };
        let words: Vec<_> = (1..=12).map(|n| {
            let y = 48. * n as f32 + (n * n) as f32 / 2.;
            Bounds { l: 55., r: 175., t: y - 12., b: y + 12. }
        }).collect();
        let guides = |shift: f32| [(bounds, json!({"rows":(1..=10).map(|n| {
            let mut r = row(50. * n as f32 + shift, n);
            r["observed_label"] = json!(n == 3 || n == 4);
            r
        }).collect::<Vec<_>>() }))];
        assert!(occupied_word_span(&guides(0.), &words, WritingFrame::Local).unwrap().1 > words[11].y());
        assert!(occupied_word_span(&guides(50.), &words, WritingFrame::Local).is_none());
        assert!(occupied_word_span(&guides(0.), &words[..11], WritingFrame::Local).is_none());
    }

    #[test]
    fn numbered_guide_recovers_rows_of_separate_letters_without_a_word_cluster() {
        let bounds = ColumnBounds {
            intercept: 40.,
            slope: 0.,
            right: 150.,
            right_slope: 0.,
            top: 0.,
            bottom: 610.,
        };
        let rows: Vec<_> = (1..=12)
            .map(|n| {
                let mut r = row(50. * n as f32, n);
                r["observed_label"] = json!(true);
                r
            })
            .collect();
        let guide = json!({"rows":rows,"measured_label_height":20.});
        let mut quads = Vec::new();
        for n in 1..=12 {
            let y = 50. * n as f32;
            for x in [60., 84.] {
                quads.push(
                    Bounds {
                        l: x,
                        r: x + 16.,
                        t: y - 10.,
                        b: y + 10.,
                    }
                    .quad(),
                );
            }
        }
        for (input, accepted) in [(&quads[..], true), (&quads[..22], false)] {
            let mut guides = vec![(bounds, guide.clone())];
            reconcile(&mut guides, input, &[], WritingFrame::Local, &mut None);
            assert_eq!(guides[0].1["row_fit"]["accepted"], accepted);
            if accepted {
                assert_eq!(
                    guides[0].1["rows"][11]["source_observations"],
                    json!([22, 23])
                );
            }
        }
    }

    #[test]
    fn a_spanning_detector_box_supplies_a_row_to_both_columns() {
        let mut all = Vec::new();
        let mut guides = Vec::new();
        for column in 0..2 {
            let mut ids = Vec::new();
            for row in 0..6 {
                if row == 1 {
                    continue;
                }
                ids.push(all.len());
                all.push(
                    Bounds {
                        l: column as f32 * 200. + 40.,
                        r: column as f32 * 200. + 160.,
                        t: row as f32 * 50.,
                        b: row as f32 * 50. + 30.,
                    }
                    .quad(),
                );
            }
            let bounds = ColumnBounds {
                intercept: column as f32 * 200. + 30.,
                slope: 0.,
                right: column as f32 * 200. + 190.,
                right_slope: 0.,
                top: 0.,
                bottom: 300.,
            };
            guides.push((bounds, json!({"word_layout_members":ids,"rows":[]})));
        }
        let spanning = all.len();
        all.push(
            Bounds {
                l: 40.,
                r: 360.,
                t: 50.,
                b: 80.,
            }
            .quad(),
        );
        reconcile(&mut guides, &all, &[], WritingFrame::Local, &mut None);
        for (_, v) in &guides {
            assert_eq!(v["row_fit"]["accepted"], true);
            assert_eq!(v["rows"].as_array().unwrap().len(), 6);
            assert_eq!(v["rows"][1]["source_observations"], json!([spanning]));
        }
    }

    #[test]
    fn local_terminal_pitch_cannot_merge_two_observed_rows() {
        let ys = [
            240., 370., 477., 598., 710., 830., 950., 1070., 1210., 1350., 1470., 1620.,
        ];
        let mut words: Vec<_> = ys
            .iter()
            .map(|&y| {
                Bounds {
                    l: 100.,
                    r: 300.,
                    t: y - 35.,
                    b: y + 35.,
                }
                .quad()
            })
            .collect();
        // A detached unread ending belongs to the same ninth row.
        words.push(
            Bounds {
                l: 305.,
                r: 330.,
                t: 1180.,
                b: 1220.,
            }
            .quad(),
        );
        let c = ColumnBounds {
            right_slope: 0.,
            intercept: 80.,
            slope: 0.,
            right: 400.,
            top: 190.,
            bottom: 1670.,
        };
        let previous: Vec<_> = (2..=12)
            .map(|n| {
                let y = 1350. + (n as f32 - 10.) * 136.;
                json!({"ordinal":n,"line":[[80.,y],[400.,y]]})
            })
            .collect();
        let mut guides = vec![(
            c,
            json!({"rows":previous,"word_layout_members":(0..words.len()).collect::<Vec<_>>()}),
        )];
        reconcile(&mut guides, &words, &[], WritingFrame::Local, &mut None);
        assert_eq!(guides[0].1["row_fit"]["accepted"], true);
        let rows = guides[0].1["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 12);
        assert_eq!(rows[2]["line"][0][1], 477.);
        assert_eq!(rows[3]["line"][0][1], 598.);
        assert_eq!(rows[8]["source_observations"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn twelve_is_total_not_per_column_and_partial_lists_are_not_stretched() {
        for (columns, height, accepted) in [
            (2, 6, true),
            (2, 12, true),
            (3, 4, true),
            (1, 8, false),
            (1, 11, false),
        ] {
            let mut words = Vec::new();
            let mut guides = Vec::new();
            for col in 0..columns {
                let first = words.len();
                let x = col as f32 * 300.;
                for row in 0..height {
                    let y = row as f32 * 100. + 50.;
                    words.push(
                        Bounds {
                            l: x + 40.,
                            r: x + 240.,
                            t: y - 25.,
                            b: y + 25.,
                        }
                        .quad(),
                    );
                }
                let c = ColumnBounds {
                    right_slope: 0.,
                    intercept: x + 20.,
                    slope: 0.,
                    right: x + 280.,
                    top: 0.,
                    bottom: height as f32 * 100.,
                };
                let old: Vec<_> = (0..height)
                    .map(|row| {
                        let y = row as f32 * 100. + 50.;
                        json!({"ordinal":row+1,"line":[[x+20.,y],[x+280.,y]]})
                    })
                    .collect();
                guides.push((c,json!({"rows":old,"word_layout_members":(first..words.len()).collect::<Vec<_>>()})));
            }
            reconcile(&mut guides, &words, &[], WritingFrame::Local, &mut None);
            assert_eq!(guides[0].1["row_fit"]["accepted"], accepted);
            if accepted {
                assert_eq!(
                    guides
                        .iter()
                        .map(|(_, v)| v["rows"].as_array().unwrap().len())
                        .sum::<usize>(),
                    columns * height
                );
            } else {
                assert!(
                    guides
                        .iter()
                        .all(|(_, v)| v["rows"].as_array().unwrap().is_empty()),
                    "an invalid count must not keep enforcing the old rows"
                );
            }
        }
    }

    #[test]
    fn a_heading_is_not_a_seventh_row_and_supported_rows_cannot_be_dropped() {
        let row = |y, dot| json!({"y":y,"dots":if dot {vec![1]} else {vec![]}});
        let left = vec![
            row(-150., false),
            row(0., true),
            row(100., true),
            row(195., true),
            row(290., true),
            row(380., true),
            row(470., true),
        ];
        let right = vec![
            row(-10., true),
            row(80., true),
            row(170., true),
            row(260., true),
            row(345., true),
            row(450., true),
        ];
        assert_eq!(
            select_layout(&[left.clone(), right.clone()]),
            Some(vec![1..7, 0..6])
        );
        let mut supported = left;
        supported[0]["dots"] = json!([2]);
        assert_eq!(select_layout(&[supported, right]), None);
    }
}
