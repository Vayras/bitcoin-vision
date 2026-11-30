//! Remove side whitespace before recognition; returned and read boxes agree.
use super::*;

// Original grid-stage tightening stays unchanged before repair/extent decisions.
impl Grid {
    pub(in crate::phrase) fn ink_width(
        &self,
        photo: &RgbImage,
        q: &Quad,
        writing: WritingFrame,
    ) -> Option<(Quad, Vec<serde_json::Value>)> {
        self.assigned_column(q, writing)?;
        let projected = writing.project(q);
        let b = Bounds::of(&projected);
        // Only shrink rectangles already expressed in the common writing
        // frame; do not replace a differently angled polygon with its AABB.
        if projected.0.iter().any(|&(x, y)| {
            (x - b.l).abs().min((x - b.r).abs()) > 0.001
                || (y - b.t).abs().min((y - b.b).abs()) > 0.001
        }) {
            return None;
        }
        let frame = writing.crop_frame(q, 0.);
        let crop = level_crop_in(photo, frame);
        let mut ink = source_ink(photo, q, frame, &crop);
        strip_rules(&mut ink);
        let ruling = super::ruling::strip_context_rules(photo, frame, &mut ink);
        let mut lo = usize::MAX;
        let mut hi = 0;
        for row in ink {
            for (x, dark) in row.into_iter().enumerate() {
                if dark {
                    lo = lo.min(x);
                    hi = hi.max(x);
                }
            }
        }
        if lo == usize::MAX {
            return None;
        }
        // level_crop_in samples a rounded-size pixel grid at unit spacing.
        // A sampled centre can be displaced from its source pixel centre by
        // half a pixel on each photo axis (nearest-neighbour sampling). Keep
        // that half-diagonal uncertainty when mapping back to photo geometry.
        let origin = (b.l + b.r - crop.width() as f32) / 2.;
        let guard = std::f32::consts::FRAC_1_SQRT_2;
        let l = (origin + lo as f32 - guard).max(b.l);
        let r = (origin + hi as f32 + 1. + guard).min(b.r);
        if r <= l || (l - b.l < 0.001 && b.r - r < 0.001) {
            return None;
        }
        Some((writing.unproject(&Bounds { l, r, ..b }.quad()), ruling))
    }
}

/// Small components affect neither horizontal extreme. This does not erase
/// their source pixels or use model probabilities to decide which ink matters.
pub(super) const SMALL_PIXELS: usize = 20;

pub(super) struct Components {
    pub(super) ids: Vec<usize>,
    pub(super) sizes: Vec<usize>,
    pub(super) bounds: Vec<[usize; 4]>, // exclusive right/bottom, indexed by component ID
}

pub(super) fn label_components(ink: &[Vec<bool>]) -> Components {
    let h = ink.len();
    let w = ink.first().map_or(0, Vec::len);
    let mut ids = vec![0usize; w * h];
    let mut sizes = vec![0usize];
    let mut bounds = vec![[0; 4]];
    for y in 0..h {
        for x in 0..w {
            if !ink[y][x] || ids[y * w + x] != 0 {
                continue;
            }
            let id = sizes.len();
            ids[y * w + x] = id;
            let mut stack = vec![(x, y)];
            let (mut count, mut lo, mut hi) = (0, x, x);
            let (mut top, mut bottom) = (y, y);
            while let Some((xx, yy)) = stack.pop() {
                count += 1;
                lo = lo.min(xx);
                hi = hi.max(xx);
                top = top.min(yy);
                bottom = bottom.max(yy);
                for ny in yy.saturating_sub(1)..=(yy + 1).min(h - 1) {
                    for nx in xx.saturating_sub(1)..=(xx + 1).min(w - 1) {
                        if ink[ny][nx] && ids[ny * w + nx] == 0 {
                            ids[ny * w + nx] = id;
                            stack.push((nx, ny));
                        }
                    }
                }
            }
            sizes.push(count);
            bounds.push([lo, top, hi + 1, bottom + 1]);
        }
    }
    Components { ids, sizes, bounds }
}

/// Only the final extent measurement may ignore detached, short leading marks.
/// Do not reuse this in prefix discovery: punctuation is useful label evidence.
/// Connected strokes and components whose x projections overlap cannot qualify.
fn leading_marks(c: &Components, boundary_connected: &[usize]) -> Vec<serde_json::Value> {
    let mut ordered: Vec<_> = (1..c.sizes.len())
        .filter(|&i| c.sizes[i] > SMALL_PIXELS)
        .collect();
    ordered.sort_by_key(|&i| c.bounds[i][0]);
    let glyph_height = ordered
        .iter()
        .map(|&i| c.bounds[i][3] - c.bounds[i][1])
        .max()
        .unwrap_or(0);
    let mut ignored = Vec::new();
    for (index, &id) in ordered.iter().enumerate() {
        let [left, top, right, bottom] = c.bounds[id];
        let Some(next_left) = ordered[index + 1..].iter().map(|&i| c.bounds[i][0]).min() else {
            break;
        };
        let width = right - left;
        let height = bottom - top;
        let gap = next_left.saturating_sub(right);
        if width * 4 > glyph_height || height * 4 > glyph_height || gap < width {
            break;
        }
        if boundary_connected.contains(&id) {
            break; // A clipped stroke is not an isolated mark.
        }
        ignored.push(
            json!({"component":id,"reason":"isolated_short_leading_mark",
            "bounds":[left,top,right,bottom],"pixels":c.sizes[id],"gap":gap,
            "glyph_height":glyph_height,"max_dimension_fraction":0.25,"min_gap_width_ratio":1.0}),
        );
    }
    ignored
}

/// Reuse final shrinking's component definition for a proposal-only mask.
/// Source pixels and recognition crops are never modified by this operation.
pub(super) fn filter_small(ink: &mut [Vec<bool>]) -> (usize, usize) {
    let Components { ids, sizes, .. } = label_components(ink);
    let mut removed_pixels = 0;
    for (pixel, id) in ink.iter_mut().flatten().zip(ids) {
        if id != 0 && sizes[id] <= SMALL_PIXELS {
            *pixel = false;
            removed_pixels += 1;
        }
    }
    (
        sizes.iter().skip(1).filter(|&&n| n <= SMALL_PIXELS).count(),
        removed_pixels,
    )
}

#[cfg(test)]
fn components(ink: &[Vec<bool>], trace: bool) -> (Option<(usize, usize)>, serde_json::Value) {
    component_extents(ink, trace, |_, _| Some(false))
}

fn component_extents(
    ink: &[Vec<bool>],
    trace: bool,
    outside_ink: impl Fn(isize, isize) -> Option<bool>,
) -> (Option<(usize, usize)>, serde_json::Value) {
    let h = ink.len();
    let w = ink.first().map_or(0, Vec::len);
    let labelled = label_components(ink);
    // A cropped letter can look like a dot. Follow each proposed mark into
    // source context. A tiny visible remnant may belong to a smaller printed
    // label, but must not belong to a full-height word stroke. Allow its source
    // component up to 3/4 glyph height in either dimension, leaving a 25% size
    // separation from the word. Joining other word ink always vetoes removal.
    let mut boundary_connected = Vec::new();
    let mut context_checks = Vec::new();
    for proposal in leading_marks(&labelled, &[]) {
        let id = proposal["component"].as_u64().unwrap() as usize;
        let glyph_height = proposal["glyph_height"].as_u64().unwrap() as isize;
        let [l, t, r, b] = labelled.bounds[id];
        let mut full = [l as isize, t as isize, r as isize, b as isize];
        let mut stack = Vec::new();
        for y in t..b {
            for x in l..r {
                if labelled.ids[y * w + x] == id && (x == 0 || x + 1 == w || y == 0 || y + 1 == h) {
                    for yy in y as isize - 1..=y as isize + 1 {
                        for xx in x as isize - 1..=x as isize + 1 {
                            if xx < 0 || yy < 0 || xx >= w as isize || yy >= h as isize {
                                stack.push((xx, yy));
                            }
                        }
                    }
                }
            }
        }
        let mut visited = std::collections::HashSet::new();
        let mut reason = "isolated_in_source_context";
        'flood: while let Some((x, y)) = stack.pop() {
            if !visited.insert((x, y)) {
                continue;
            }
            match outside_ink(x, y) {
                Some(false) => continue,
                None => {
                    reason = "unknown_source_context";
                    break;
                }
                Some(true) => {}
            }
            full = [
                full[0].min(x),
                full[1].min(y),
                full[2].max(x + 1),
                full[3].max(y + 1),
            ];
            if (full[2] - full[0]) * 4 > 3 * glyph_height
                || (full[3] - full[1]) * 4 > 3 * glyph_height
            {
                reason = "continues_as_larger_source_component";
                break;
            }
            for yy in y - 1..=y + 1 {
                for xx in x - 1..=x + 1 {
                    if xx < 0 || yy < 0 || xx >= w as isize || yy >= h as isize {
                        stack.push((xx, yy));
                    } else {
                        let other = labelled.ids[yy as usize * w + xx as usize];
                        if other != 0 && other != id {
                            reason = "joins_other_component_outside_box";
                            break 'flood;
                        }
                    }
                }
            }
        }
        let next_left = r as isize + proposal["gap"].as_u64().unwrap() as isize;
        let source_gap = next_left - full[2];
        if reason == "isolated_in_source_context" && source_gap < (r - l) as isize {
            reason = "source_component_too_close_to_word";
        }
        if reason != "isolated_in_source_context" {
            boundary_connected.push(id);
        }
        context_checks.push(json!({"component":id,"reason":reason,"bounds":full,
            "outside_samples":visited.len(),"glyph_height":glyph_height,"source_gap":source_gap,
            "max_source_dimension_fraction":0.75}));
    }
    let leading = leading_marks(&labelled, &boundary_connected);
    let ignored: Vec<_> = leading
        .iter()
        .map(|v| v["component"].as_u64().unwrap() as usize)
        .collect();
    let limits = (1..labelled.sizes.len())
        .filter(|i| labelled.sizes[*i] > SMALL_PIXELS && !ignored.contains(i))
        .map(|i| (labelled.bounds[i][0], labelled.bounds[i][2] - 1))
        .reduce(|(l, r), (lo, hi)| (l.min(lo), r.max(hi)));
    let Components { ids, sizes, .. } = labelled;
    let mut runs = Vec::new();
    if trace {
        for y in 0..h {
            let mut x = 0;
            while x < w {
                let id = ids[y * w + x];
                if id == 0 {
                    x += 1;
                    continue;
                }
                let start = x;
                while x < w && ids[y * w + x] == id {
                    x += 1;
                }
                runs.push([y, start, x - start, id]);
            }
        }
    }
    (
        limits,
        if trace {
            json!({"size":[w,h],"small_cutoff":SMALL_PIXELS,
        "connectivity":8,"component_sizes":sizes,"runs":runs,
        "ignored_leading_components":ignored,"leading_component_decisions":leading,
        "boundary_protected_components":boundary_connected,"leading_context_checks":context_checks,
        "boundary_policy":"follow_source_component_until_small_dimensions_exceeded; unknown_context_retains",
        "run_encoding":"y,x,length,component_id; id 0 is background",
        "extents":limits,"mask":"source_valid_otsu_after_ruling_removal"})
        } else {
            serde_json::Value::Null
        },
    )
}

/// The detector can end in the inter-letter gap, leaving no connected
/// ink to follow across that edge. Estimate that gap from letters which
/// already belong to this word and sit across its central writing band.
fn repeated_shape(components: &Components, stride: usize, a: usize, b: usize) -> bool {
    let silhouette = |id: usize| {
        let [l, t, r, bottom] = components.bounds[id];
        let mut cells = 0u64;
        for y in t..bottom {
            for x in l..r {
                if components.ids[y * stride + x] == id {
                    let col = 8 * (x - l) / (r - l);
                    let row = 8 * (y - t) / (bottom - t);
                    cells |= 1 << (row * 8 + col);
                }
            }
        }
        cells
    };
    let (left, right) = (silhouette(a), silhouette(b));
    (left & right).count_ones() * 3 >= (left | right).count_ones() * 2
}

fn letter_spacing(spans: &mut [(usize, usize)], height: f32) -> Option<f32> {
    spans.sort_unstable();
    let mut spans = spans.iter().copied();
    let (_, mut end) = spans.next()?;
    let mut gaps = Vec::new();
    for (left, right) in spans {
        if left > end {
            gaps.push((left - end) as f32);
        }
        end = end.max(right);
    }
    if gaps.len() < 2 {
        return None;
    }
    gaps.sort_by(f32::total_cmp);
    // A generous interval around the measured spacing, capped within one
    // character. Splitting a letter into components can also produce gaps.
    Some((2. * gaps[gaps.len() / 2] + 2.).min(0.6 * height))
}

/// Fit one straight side between a word's extremities and adjacent handwriting.
/// Distances point outwards from the old side. Each sampled column records the
/// furthest owned pixel and the nearest foreign pixel in the inspection window.
fn separating_side(
    profiles: &[(f32, f32, f32)],
    left: f32,
    right: f32,
    height: f32,
) -> Option<(f32, f32)> {
    let width = right - left;
    if profiles.is_empty() || width <= 1. {
        return None;
    }
    let mid = (left + right) / 2.;
    let guard = std::f32::consts::FRAC_1_SQRT_2;
    let mut best = None;
    let mut least_area = f32::INFINITY;
    // Search by the difference in the two endpoint heights. One step moves
    // an endpoint by at most a pixel on an ordinary handwritten row. Every
    // proposed side is independently checked against all measured strokes.
    // A clipped detector height can be much shorter than a full cursive
    // loop. Fit within the actual inspection window (four body heights).
    // Let an empty corner move inward while keeping the central band.
    let inset = height * 0.25;
    let extent = height * 1.5;
    let range = extent + inset;
    let steps = range.ceil().clamp(1., 128.) as i32;
    for step in -steps..=steps {
        let delta = step as f32 / steps as f32 * range;
        let slope = delta / width;
        let margin = guard * (1. + slope.abs());
        let mut lower = delta.abs() / 2. - inset;
        let mut upper = f32::INFINITY;
        for &(x, owned, foreign) in profiles {
            let offset = slope * (x - mid);
            lower = lower.max(owned + margin - offset);
            upper = upper.min(foreign - margin - offset);
        }
        if lower <= upper && lower < least_area && lower + delta.abs() / 2. <= extent {
            best = Some((lower - delta / 2., lower + delta / 2.));
            least_area = lower;
        }
    }
    best
}

/// Move the original edge inward only as far as an intruding stroke requires.
/// Distances increase outward. Keep both endpoints inside the detector edge,
/// and leave the whole edge alone if no line preserves the measured word ink.
fn exclude_tip_side(
    profiles: &[(f32, f32, f32)],
    left: f32,
    right: f32,
    height: f32,
) -> Option<(f32, f32)> {
    let width = right - left;
    if width <= 1. || !profiles.iter().any(|&(_, _, tip)| tip <= 0.) {
        return None;
    }
    let mid = (right + left) / 2.;
    let depth = height / 2.;
    let steps = depth.ceil().clamp(1., 128.) as i32;
    let mut best = None;
    let mut least_retreat = f32::NEG_INFINITY;
    for step in -steps..=steps {
        let delta = depth * step as f32 / steps as f32;
        let slope = delta / width;
        let guard = std::f32::consts::FRAC_1_SQRT_2 * (1. + slope.abs());
        let mut upper = -delta.abs() / 2.;
        let mut lower = -depth + delta.abs() / 2.;
        for &(x, keep, tip) in profiles {
            let offset = slope * (x - mid);
            lower = lower.max(keep + guard - offset);
            upper = upper.min(tip - guard - offset);
        }
        if upper >= lower && upper > least_retreat {
            least_retreat = upper;
            best = Some((upper - delta / 2., upper + delta / 2.));
        }
    }
    best
}

/// A printed dotted baseline offers the same small mark at a regular pitch.
/// Reject a putative letter dot if three other similar marks continue its
/// line. Check in both directions so the end of a printed line is covered.
pub(super) fn on_dotted_line(c: &Components, id: usize) -> bool {
    let [l, t, r, b] = c.bounds[id];
    let diameter = (r - l).max(b - t) as f32;
    let mut nearby = Vec::new();
    for (k, &[left, top, right, bottom]) in c.bounds.iter().enumerate().skip(1) {
        if k == id || c.sizes[k] * 3 < c.sizes[id] || c.sizes[k] > 3 * c.sizes[id] {
            continue;
        }
        let dx = ((left + right) as f32 - (l + r) as f32) / 2.;
        let dy = ((top + bottom) as f32 - (t + b) as f32) / 2.;
        if dx.abs() <= 22. * diameter && dy.abs() <= 0.20 * dx.abs() + 1.5 {
            nearby.push((dx, dy));
        }
    }
    nearby.iter().any(|&(dx, dy)| {
        if dx.abs() < diameter || dx.abs() > 7. * diameter {
            return false;
        }
        let tolerance_x = (dx.abs() * 0.16).max(1.5);
        let tolerance_y = (diameter * 0.45).max(1.5);
        let repeats = |n: f32| {
            nearby.iter().any(|&(x, y)| {
                (x - n * dx).abs() <= tolerance_x && (y - n * dy).abs() <= tolerance_y
            })
        };
        repeats(2.) && (repeats(-1.) || repeats(3.))
    })
}

/// A hooked descender can be broad overall while its tip is a narrow,
/// slanted stroke. Project the measured tip upwards to locate its dot.
fn dot_over_slanted_stem(
    components: &Components,
    stride: usize,
    dot: usize,
    upright: bool,
    body_height: f32,
    anchors: &[usize],
) -> bool {
    let [l, t, r, b] = components.bounds[dot];
    let (w, h) = ((r - l) as f32, (b - t) as f32);
    if w.max(h) > body_height / 4.
        || w.min(h) < w.max(h) / 2.
        || components.sizes[dot] * 2 < (r - l) * (b - t)
    {
        return false;
    }
    let dot_x = (l + r) as f32 / 2.;
    let dot_y = (t + b) as f32 / 2.;
    anchors.iter().any(|&id| {
        let [left, top, right, bottom] = components.bounds[id];
        let height = bottom - top;
        // Only the whole-component width veto of the simple stem test
        // needs this local measurement.
        if height < 5
            || (right - left) as f32 <= 0.45 * height as f32
            || (height as f32) < 0.5 * body_height
        {
            return false;
        }
        let gap = if upright {
            top.checked_sub(b)
        } else {
            t.checked_sub(bottom)
        };
        if !gap.is_some_and(|d| d as f32 <= 3. * h) {
            return false;
        }
        let depth = ((0.3 * body_height).ceil() as usize).max(4).min(height - 1);
        let section = |offset: usize| -> Option<(f32, f32)> {
            let y = if upright {
                top + offset
            } else {
                bottom - 1 - offset
            };
            let row = &components.ids[y * stride..(y + 1) * stride];
            let mut xs = (left..right).filter(|&x| row[x] == id);
            let a = xs.next()?;
            let z = xs.last().unwrap_or(a);
            ((z - a + 1) as f32 <= 2. * w).then_some(((a + z + 1) as f32 / 2., y as f32 + 0.5))
        };
        let (Some((x0, y0)), Some((xm, _)), Some((x1, y1))) =
            (section(1), section((depth + 1) / 2), section(depth))
        else {
            return false;
        };
        let slope = (x1 - x0) / (y1 - y0);
        slope.abs() <= 1.
            && (xm - (x0 + x1) * 0.5).abs() <= w * 0.5
            && (dot_x - (x0 + slope * (dot_y - y0))).abs() <= w
    })
}

/// Trace a narrow upright directly below a pen tick. When the upright
/// touches a neighbouring letter or a printed baseline, the whole connected
/// component no longer gives a meaningful measurement of the stem's width.
fn tick_over_joined_stem(
    components: &Components,
    stride: usize,
    id: usize,
    upright: bool,
    body_height: f32,
    anchors: &[usize],
) -> bool {
    let [left, top, right, bottom] = components.bounds[id];
    let (width, height) = (right - left, bottom - top);
    if height <= width
        || height as f32 > body_height / 3.
        || 2 * components.sizes[id] < width * height
    {
        return false;
    }
    let rows = components.ids.len() / stride;
    let centre = (left + right - 1) / 2;
    let lo = left.saturating_sub(width);
    let hi = right.saturating_add(width).min(stride);
    let needed = (3 * height).max((0.4 * body_height).ceil() as usize);
    let mut length = 0;
    let mut stem = None;
    for offset in 0..height + needed {
        let y = if upright {
            bottom.checked_add(offset)
        } else {
            top.checked_sub(offset + 1)
        };
        let Some(y) = y.filter(|&y| y < rows) else {
            break;
        };
        let row = &components.ids[y * stride..(y + 1) * stride];
        let Some(x) = (lo..hi)
            .filter(|&x| row[x] != 0)
            .min_by_key(|&x| x.abs_diff(centre))
        else {
            if stem.is_some() || offset >= height {
                break;
            }
            continue;
        };
        let part = row[x];
        if !anchors.contains(&part) || stem.is_some_and(|previous| previous != part) {
            break;
        }
        let mut l = x;
        while l > 0 && row[l - 1] == part {
            l -= 1;
        }
        let mut r = x + 1;
        while r < stride && row[r] == part {
            r += 1;
        }
        // Allow the pen to lean by one stroke width while staying beneath
        // the tick. A nearby letter's broad shoulder ends the narrow run.
        if r - l > 2 * width + 1 || (l + r).abs_diff(left + right) > 2 * width + 1 {
            break;
        }
        stem = Some(part);
        length += 1;
        if length >= needed {
            return true;
        }
    }
    false
}

/// The detector's outline is a text probability contour. A loop or crossbar
/// can leave that contour even when the body of the word is well located.
/// Follow components from inside the returned word into the surrounding photo.
/// The surrounding pixels are evidence only; only occupied extents can grow it.
pub(in crate::phrase) fn follow_strokes(
    photo: &RgbImage,
    cell: Option<Quad>,
    q: &Quad,
    writing: WritingFrame,
    others: &[Quad],
    trace: &mut Option<DecisionTrace>,
) -> Quad {
    follow_in_window(photo, cell, q, writing, others, trace, StrokeWindow::Word)
        .unwrap_or(*q)
}

enum StrokeWindow {
    Word,
    RepeatedLetter,
    CellEnding(f32),
}

fn follow_in_window(
    photo: &RgbImage,
    cell: Option<Quad>,
    q: &Quad,
    writing: WritingFrame,
    others: &[Quad],
    trace: &mut Option<DecisionTrace>,
    window: StrokeWindow,
) -> Option<Quad> {
    let mut frame = crate::split::frame_of(q);
    if (frame.angle - writing.angle_or(frame.angle))
        .to_radians()
        .cos()
        .abs()
        < std::f32::consts::FRAC_1_SQRT_2
    {
        std::mem::swap(&mut frame.w, &mut frame.h);
        frame.angle += 90.;
    }
    if frame.h < 3. || frame.w < frame.h {
        return None;
    }
    // Keep each word in its own orientation. A page-frame envelope would
    // silently include the corners outside a rotated detector rectangle.
    let local = Quad(q.0.map(|(x, y)| turn(x - frame.cx, y - frame.cy, -frame.angle)));
    let b = Bounds::of(&local);
    if local.0.iter().any(|&(x, y)| {
        (x - b.l).abs().min((x - b.r).abs()) > 0.01 || (y - b.t).abs().min((y - b.b).abs()) > 0.01
    }) {
        return None;
    }
    // A two-letter detection may end before a complete third letter.
    // Inspect another body height on each side, retaining the same sampling
    // phase; ownership still requires an observed component with an endpoint.
    let short = frame.w <= 3. * frame.h;
    let wider = matches!(window, StrokeWindow::RepeatedLetter);
    let context = Frame {
        w: frame.w
            + 3. * frame.h
            + match window {
                StrokeWindow::Word => 0.,
                StrokeWindow::RepeatedLetter => 2. * frame.h.ceil(),
                StrokeWindow::CellEnding(pad) => pad,
            },
        h: 4. * frame.h,
        ..frame
    };
    if !matches!(
        crate::read_budget::pixels_ceil(context),
        Ok(1..=crate::read_budget::MAX_READ_PIXELS)
    ) {
        return None;
    }
    let crop = level_crop_in(photo, context);
    // Anchor dark ink to the word body. A dark desk or a bright patch beyond
    // the box must not change which side of the threshold its strokes occupy.
    let body = level_crop_in(photo, frame);
    let (crop, threshold) = crate::split::stroke_context(crop, &body);
    let contrast =
        imageproc::contrast::adaptive_threshold(&crop, (frame.h * 0.6).round().max(1.) as u32, 12);
    let mut ink: Vec<Vec<bool>> = crop
        .rows()
        .zip(contrast.rows())
        .map(|(grey, local)| {
            grey.zip(local)
                .map(|(p, mask)| p[0] <= threshold && mask[0] == 0)
                .collect()
        })
        .collect();
    let other_ink = super::ruling::strip_different_ink(photo, context, b, &mut ink);
    strip_rules(&mut ink);
    super::ruling::strip_context_rules(photo, context, &mut ink);
    // A finite form line attached to a descender makes its component run
    // through the next field. Separate the exposed line before assigning
    // components to words, while its crossings still have both flanks.
    let extended = Frame {
        w: context.w.round() + 2. * frame.h.ceil(),
        ..context
    };
    let (w, h) = (crop.width() as usize, crop.height() as usize);
    let (ox, oy) = (w as f32 / 2., h as f32 / 2.);
    let mut components = label_components(&ink);
    let edge = ox + b.r;
    // A baseline alone supplies no reason to refit a word. Look for a
    // separate vertical stroke whose foot is inside the current right edge
    // and whose far end is well outside. Do this on the original mask so
    // cutting the field line cannot manufacture the evidence for its removal.
    let crossing_stem = cell.is_some()
        && components
            .bounds
            .iter()
            .enumerate()
            .skip(1)
            .any(|(id, &[l, t, r, bottom])| {
                let height = (bottom - t) as f32;
                let width = (r - l) as f32;
                if !(0.5 * b.h()..=1.5 * b.h()).contains(&height)
                    || width >= height
                    || !(0.0..width * 0.5).contains(&(edge - l as f32))
                    || (r as f32) - edge < b.h() * 0.15
                    || r == w
                    || t == 0
                    || bottom == h
                {
                    return false;
                }
                let lo = t.max((oy + b.t + b.h() * 0.25).ceil() as usize);
                let hi = bottom.min((oy + b.b - b.h() * 0.25).ceil() as usize);
                let inside: usize = (lo..hi)
                    .map(|y| {
                        components.ids[y * w + l..y * w + edge.ceil() as usize]
                            .iter()
                            .filter(|&&v| v == id)
                            .count()
                    })
                    .sum();
                inside > SMALL_PIXELS
            });
    let printed_field = crossing_stem
        && matches!(
            crate::read_budget::pixels_ceil(extended),
            Ok(1..=crate::read_budget::MAX_READ_PIXELS)
        )
        && super::ruling::strip_field_extension(&level_crop_in(photo, extended), b, &mut ink);
    if printed_field {
        components = label_components(&ink);
    }
    // Use the same immutable pre-expansion boxes for every word. A
    // descender entering this box from above remains its neighbor's ink.
    let cores: Vec<_> = others
        .iter()
        .filter(|p| *p != q)
        .filter_map(|p| {
            let local = Quad(p.0.map(|(x, y)| turn(x - frame.cx, y - frame.cy, -frame.angle)));
            let mut bounds = Bounds::of(&local);
            if bounds.l >= ox || bounds.r <= -ox || bounds.t >= oy || bounds.b <= -oy {
                return None;
            }
            let inset = bounds.h() / 4.;
            bounds.t += inset;
            bounds.b -= inset;
            Some(bounds)
        })
        .collect();
    let mut interior = vec![0; components.sizes.len()];
    let mut core = vec![0; components.sizes.len()];
    let mut foreign = vec![0; components.sizes.len()];
    let mut band = vec![0; components.sizes.len()];
    for (i, &id) in components.ids.iter().enumerate() {
        if id == 0 {
            continue;
        }
        let x = (i % w) as f32 + 0.5 - ox;
        let y = (i / w) as f32 + 0.5 - oy;
        let in_band = y >= b.t + b.h() / 4. && y < b.b - b.h() / 4.;
        if in_band {
            band[id] += 1;
        }
        if x >= b.l && x < b.r && y >= b.t && y < b.b {
            interior[id] += 1;
            if in_band {
                core[id] += 1;
            }
        }
        if cores
            .iter()
            .any(|c| x >= c.l && x < c.r && y >= c.t && y < c.b)
        {
            foreign[id] += 1;
        }
    }
    let attached = |id: usize| core[id] > SMALL_PIXELS && 4 * interior[id] >= components.sizes[id];
    // Measure spacing between established letters. A clipped initial can
    // touch the core with just its last stroke. Including it as an anchor
    // would make it its own neighbour and prevent recovery.
    let anchors: Vec<_> = (1..core.len())
        .filter(|&id| attached(id) && foreign[id] <= SMALL_PIXELS)
        .collect();
    // A detector may start halfway through a cursive stroke. The threshold
    // can split its narrow join at a single lighter pixel. Test that pixel
    // against local contrast and require dark ink on both sides of it.
    // A pixel removed as ruling must stay removed.
    let pen_level = std::cell::OnceCell::new();
    let measured_pen_level = || {
        *pen_level.get_or_init(|| {
            let mut samples = Vec::new();
            for (i, &part) in components.ids.iter().enumerate() {
                let x = (i % w) as f32 + 0.5 - ox;
                let y = (i / w) as f32 + 0.5 - oy;
                if x >= b.l && x < b.r && y >= b.t && y < b.b && anchors.contains(&part) {
                    samples.push(crop.as_raw()[i]);
                }
            }
            let upper_quartile = 3 * samples.len() / 4;
            *samples.select_nth_unstable(upper_quartile).1
        })
    };
    let matches_pen = |id: usize, outside_ends: bool| {
        let limit = measured_pen_level();
        let [l, t, r, bottom] = components.bounds[id];
        let mut extension = 0;
        let mut pen = 0;
        for y in t..bottom {
            for x in l..r {
                let i = y * w + x;
                let local_x = x as f32 + 0.5 - ox;
                if components.ids[i] == id && (!outside_ends || !(b.l..b.r).contains(&local_x)) {
                    extension += 1;
                    pen += usize::from(crop.as_raw()[i] <= limit);
                }
            }
        }
        extension > 0 && 2 * pen >= extension
    };
    let joined_at_edge = |id: usize| {
        let [l, t, r, bottom] = components.bounds[id];
        if core[id] == 0
            || foreign[id] != 0
            || components.sizes[id] <= SMALL_PIXELS
            || (l as f32 >= ox + b.l && r as f32 <= ox + b.r)
        {
            return false;
        }
        let x0 = l.saturating_sub(1).max((ox + b.l).floor() as usize);
        let x1 = (r + 1).min(w).min((ox + b.r).ceil() as usize);
        let y0 = t
            .saturating_sub(1)
            .max((oy + b.t + b.h() / 4.).floor() as usize);
        let y1 = (bottom + 1)
            .min(h)
            .min((oy + b.b - b.h() / 4.).ceil() as usize);
        for y in y0..y1 {
            for x in x0..x1 {
                if crop.get_pixel(x as u32, y as u32)[0] <= threshold
                    || contrast.get_pixel(x as u32, y as u32)[0] != 0
                {
                    continue;
                }
                let neighbours = (y.saturating_sub(1)..=(y + 1).min(h - 1)).flat_map(|row| {
                    let start = row * w + x.saturating_sub(1);
                    let end = row * w + (x + 1).min(w - 1);
                    components.ids[start..=end].iter()
                });
                if neighbours.clone().any(|&n| n == id)
                    && neighbours.into_iter().any(|n| anchors.contains(n))
                {
                    return matches_pen(id, true);
                }
            }
        }
        false
    };
    let mut inside: Vec<_> = anchors
        .iter()
        .map(|&id| (components.bounds[id][0], components.bounds[id][2]))
        .collect();
    // A dot over an i or j is disconnected from the stem and may contain
    // fewer pixels than the speckle cutoff. Establish the stem first: the
    // crop must already contain its central ink, and neighbouring word
    // cores cannot claim it. Measure the pen width from the stem itself.
    let upright = (frame.angle - writing.angle_or(frame.angle))
        .to_radians()
        .cos()
        >= 0.;
    let visible_spacing = letter_spacing(&mut inside, b.h());
    // Pale ruling can connect several otherwise separate letters. Measure
    // their spacing from the darker pen in the middle of the field. This
    // projection supplies a distance only; full-strength strokes still
    // determine the returned outline.
    let pen_spacing = if visible_spacing.is_none()
        && upright
        && cell.is_some()
        && anchors.iter().any(|&id| {
            let [l, _, r, _] = components.bounds[id];
            (r - l) as f32 > 1.5 * b.h() && r as f32 >= ox + b.r - 1.
        }) {
        let level = measured_pen_level();
        let mut spans = Vec::new();
        for x in ((ox + b.l).ceil().max(0.) as usize)..((ox + b.r).floor() as usize).min(w) {
            let hits = ((oy + b.t + 0.25 * b.h()).ceil() as usize
                ..((oy + b.b - 0.25 * b.h()).floor() as usize).min(h))
                .filter(|&y| {
                    anchors.contains(&components.ids[y * w + x])
                        && crop.as_raw()[y * w + x] <= level
                })
                .count();
            if hits < 2 {
                continue;
            }
            match spans.last_mut() {
                Some((_, end)) if *end == x => *end = x + 1,
                _ => spans.push((x, x + 1)),
            }
        }
        // Single dark specks cannot establish the distance between letters.
        spans.retain(|&(l, r)| r - l >= 2);
        letter_spacing(&mut spans, b.h())
    } else {
        None
    };
    let reach = visible_spacing.or(pen_spacing);
    let edges = inside
        .first()
        .zip(inside.iter().map(|s| s.1).max())
        .map(|(first, end)| (first.0, end));
    let centre = |(left, right): (usize, usize)| (left + right) as f32 / 2.;
    let tracked_pitch = if inside.len() >= 4 && inside.windows(2).all(|pair| pair[0].1 < pair[1].0)
    {
        let mut low = f32::INFINITY;
        let mut high = 0.0_f32;
        for pair in inside.windows(2) {
            let pitch = centre(pair[1]) - centre(pair[0]);
            low = low.min(pitch);
            high = high.max(pitch);
        }
        (high <= 1.35 * low).then_some((low - 1.)..=(high + 1.))
    } else {
        None
    };
    // Use the wider window only to complete a stroke that already reached
    // the ordinary window's edge. Otherwise distant ruling could change the
    // crop even when this word has no candidate for a repeated letter.
    if !wider
        && short
        && anchors.len() == 2
        && (1..core.len()).any(|id| {
            let [l, t, r, bottom] = components.bounds[id];
            (l == 0 || r == w)
                && t > 0
                && bottom < h
                && interior[id] == 0
                && band[id] > SMALL_PIXELS
                && foreign[id] == 0
        })
    {
        if let Some(recovered) = follow_in_window(
            photo,
            cell,
            q,
            writing,
            others,
            trace,
            StrokeWindow::RepeatedLetter,
        ) {
            return Some(recovered);
        }
    }
    let continuation = (1..core.len()).find(|&id| {
        let [l, t, r, bottom] = components.bounds[id];
        // Two existing letters give only one interval. A third at the
        // predicted pitch is credible when its ink also repeats the shape
        // of the adjacent letter. Check this in the original ink mask.
        if let [first, second] = inside.as_slice() {
            let endpoint = if r <= first.0 { first } else { second };
            if short
                && l > 0
                && r < w
                && t > 0
                && bottom < h
                && first.1 < second.0
                && (r <= first.0 || l >= second.1)
                && band[id] > SMALL_PIXELS
                && foreign[id] == 0
            {
                let step = centre(*second) - centre(*first);
                let distance = (centre((l, r)) - centre(*endpoint)).abs();
                let adjacent = anchors
                    .iter()
                    .copied()
                    .find(|&a| components.bounds[a][0] == endpoint.0)
                    .unwrap();
                let [al, at, ar, ab] = components.bounds[adjacent];
                // A numbered cell can also corroborate a *different* trailing
                // letter at the observed pitch. Require a complete, in-cell
                // component that crosses the same central band as the word.
                if l >= second.1
                    && upright
                    && cell.is_some_and(|cell| {
                        let cw = (r - l) as f32;
                        let ch = (bottom - t) as f32;
                        let max_width = (first.1 - first.0).max(second.1 - second.0) as f32;
                        cw <= 1.5 * max_width
                            && cw < step
                            && (components.sizes[id] as f32) < 0.8 * cw * ch
                            && ch >= 0.5 * b.h()
                            && ch <= 2. * b.h()
                            && (distance - step).abs() <= (0.25 * max_width).max(1.)
                            && [(l, t), (r, t), (r, bottom), (l, bottom)]
                                .iter()
                                .all(|&(cx, cy)| {
                                    let (dx, dy) =
                                        turn(cx as f32 - ox, cy as f32 - oy, frame.angle);
                                    crate::split::inside(&cell.0, frame.cx + dx, frame.cy + dy)
                                })
                    })
                {
                    return true;
                }
                let tolerance = (ar - al).min(r - l) as f32 / 4.;
                if (distance - step).abs() <= tolerance
                    && (r - l).abs_diff(ar - al) as f32 <= tolerance
                    && t.abs_diff(at).max(bottom.abs_diff(ab)) as f32 <= (ab - at) as f32 / 4.
                    && repeated_shape(&components, w, adjacent, id)
                {
                    return true;
                }
            }
        }
        false
    });
    if wider && continuation.is_none() {
        return None;
    }
    // A thin i can leave a large whitespace gap but still be on the same
    // character pitch as three successive intervals inside the detector box.
    let in_cell = |cell: &Quad, id: usize| {
        let [l, t, r, bottom] = components.bounds[id];
        [(l, t), (r, t), (r, bottom), (l, bottom)]
            .iter()
            .all(|&(x, y)| {
                let (dx, dy) = turn(x as f32 - ox, y as f32 - oy, frame.angle);
                crate::split::inside(&cell.0, frame.cx + dx, frame.cy + dy)
            })
    };
    // A narrow initial can leave as much blank paper as the widest measured
    // gap between the other letters. Their centre spacings independently
    // constrain that gap; the full component must also lie in the word cell.
    let cell_intervals = if cell.is_some()
        && inside.len() >= 3
        && inside.windows(2).all(|pair| pair[0].1 < pair[1].0)
    {
        let mut min_pitch = f32::INFINITY;
        let mut max_pitch = 0.0_f32;
        let mut max_gap = 0;
        for pair in inside.windows(2) {
            let pitch = centre(pair[1]) - centre(pair[0]);
            min_pitch = min_pitch.min(pitch);
            max_pitch = max_pitch.max(pitch);
            max_gap = max_gap.max(pair[1].0 - pair[0].1);
        }
        Some((max_gap + 2, (min_pitch - 1.)..=(max_pitch + 1.)))
    } else {
        None
    };
    let neighbouring_letter = |id: usize| {
        let [l, t, r, bottom] = components.bounds[id];
        continuation == Some(id)
            || reach.zip(edges).is_some_and(|(gap, (start, end))| {
                let (distance, neighbour) = if r <= start {
                    (start - r, inside[0])
                } else if l >= end {
                    (l - end, inside[inside.len() - 1])
                } else {
                    return false;
                };
                let pitch = (centre((l, r)) - centre(neighbour)).abs();
                let ch = (bottom - t) as f32;
                let measured_in_cell = cell_intervals.as_ref().is_some_and(|(max_gap, pitches)| {
                    distance <= *max_gap
                        && pitches.contains(&pitch)
                        && cell.as_ref().is_some_and(|c| in_cell(c, id))
                        && matches_pen(id, false)
                });
                (distance as f32 <= gap
                    || measured_in_cell
                    || tracked_pitch
                        .as_ref()
                        .is_some_and(|range| range.contains(&pitch)))
                    && band[id] > SMALL_PIXELS
                    && (pen_spacing.is_none() || (l >= end && matches_pen(id, false)))
                    && ch >= 0.45 * b.h()
                    && ch <= 1.8 * b.h()
                    && (r - l) as f32 <= 2. * ch
            })
    };
    // A short detector box can end several letters before the writing ends.
    // Once a detached letter establishes that failure, follow the same pen
    // spacing through its numbered cell. Stop at the first unsupported gap.
    let mut ending = Vec::new();
    if let (Some(cell), Some(gap), Some((_, end))) = (cell, reach, edges)
        && upright
        && !wider
    {
        let first = (1..core.len())
            .filter(|&id| {
                components.bounds[id][0] >= end
                    && interior[id] == 0
                    && foreign[id] == 0
                    && neighbouring_letter(id)
                    && in_cell(&cell, id)
            })
            .min_by_key(|&id| components.bounds[id][0]);
        if let Some(first) = first {
            if matches!(window, StrokeWindow::Word) {
                let right = cell
                    .0
                    .iter()
                    .map(|&(x, y)| turn(x - frame.cx, y - frame.cy, -frame.angle).0)
                    .fold(0., f32::max);
                let pad = (right - ox + 2.).ceil().max(1.) * 2.;
                if let Some(extended) = follow_in_window(
                    photo,
                    Some(cell),
                    q,
                    writing,
                    others,
                    trace,
                    StrokeWindow::CellEnding(pad),
                ) {
                    return Some(extended);
                }
            } else {
                let mut edge = components.bounds[first][2];
                // The observed gap to a narrow stem can exceed a fraction of
                // the detector height. It is a measured letter gap in this
                // cell. Allow one sampled pixel at each edge.
                let gap = gap.max((components.bounds[first][0] - end + 2) as f32);
                let letter_height = median(
                    anchors
                        .iter()
                        .map(|&id| {
                            let [_, t, _, bottom] = components.bounds[id];
                            (bottom - t) as f32
                        })
                        .collect(),
                );
                let mut next: Vec<_> = (1..core.len())
                    .filter(|&id| {
                        let [l, t, r, bottom] = components.bounds[id];
                        let height = (bottom - t) as f32;
                        l >= edge
                            && r < w
                            && t > 0
                            && bottom < h
                            && foreign[id] == 0
                            && band[id] > SMALL_PIXELS
                            && (pen_spacing.is_none() || matches_pen(id, false))
                            && height >= 0.45 * b.h().min(letter_height)
                            && height <= 1.8 * b.h()
                            && (r - l) as f32 <= 2. * height
                            && in_cell(&cell, id)
                    })
                    .collect();
                next.sort_unstable_by_key(|&id| components.bounds[id][0]);
                for id in next {
                    let [left, _, right, _] = components.bounds[id];
                    if left.saturating_sub(edge) as f32 > gap {
                        break;
                    }
                    ending.push(id);
                    edge = edge.max(right);
                }
            }
        }
    }
    if matches!(window, StrokeWindow::CellEnding(_)) && ending.is_empty() {
        return None;
    }
    let neighbouring_letter = |id| neighbouring_letter(id) || ending.contains(&id);
    let stems: Vec<_> = (1..core.len())
        .filter_map(|id| {
            let [l, t, r, bottom] = components.bounds[id];
            let height = (bottom - t) as f32;
            let width = (r - l) as f32;
            if (core[id] <= SMALL_PIXELS && !neighbouring_letter(id))
                || l == 0
                || t == 0
                || r == w
                || bottom == h
                || foreign[id] != 0
                || height < 0.4 * b.h()
                || height > 1.7 * b.h()
                || width > 0.45 * height
            {
                return None;
            }
            let thickness = components.sizes[id] as f32 / height;
            let cap = if upright { t } else { bottom - 1 };
            let mut xs = (l..r).filter(|&x| components.ids[cap * w + x] == id);
            let first = xs.next()?;
            let last = xs.last().unwrap_or(first);
            Some(((first + last + 1) as f32 / 2., cap, thickness, height))
        })
        .collect();
    // A long hooked stroke can have most of its ink outside the detector.
    // When a separate dot lies inside this word, the measured direction of
    // the stem can independently associate both marks with this row.
    let mut dotted_stroke = vec![false; components.sizes.len()];
    for id in 1..components.sizes.len() {
        let [l, t, r, bottom] = components.bounds[id];
        if attached(id) || core[id] <= SMALL_PIXELS || foreign[id] != 0
            || l == 0 || t == 0 || r == w || bottom == h
            || !(if upright { bottom as f32 > oy + b.b } else { (t as f32) < oy + b.t })
        {
            continue;
        }
        for dot in 1..components.sizes.len() {
            if interior[dot] != components.sizes[dot] || foreign[dot] != 0
                || components.sizes[dot] < 3
                || !dot_over_slanted_stem(&components, w, dot, upright, b.h(), &[id])
                || on_dotted_line(&components, dot)
            {
                continue;
            }
            // A dot just as well explained by an established letter cannot
            // identify this otherwise ambiguous stroke.
            if !dot_over_slanted_stem(&components, w, dot, upright, b.h(), &anchors) {
                dotted_stroke[id] = true;
                dotted_stroke[dot] = true;
            }
        }
    }
    // A tapered ending can break at a lighter join. Follow the measured
    // direction of the exterior piece back to ink inside the word. Every
    // intervening column must still have pen contrast against nearby paper.
    let continuous_ending = |id: usize| {
        let [l, t, r, bottom] = components.bounds[id];
        let span = r - l;
        let size = components.sizes[id];
        if core[id] != 0 || foreign[id] != 0 || size <= SMALL_PIXELS || span < 4
            || l == 0 || r == w || t as f32 <= oy + b.t || bottom as f32 >= oy + b.b
        {
            return false;
        }
        let right_end = r as f32 > ox + b.r;
        if !right_end && l as f32 >= ox + b.l {
            return false;
        }
        let thickness = size as f32 / span as f32;
        let steps = (3. * thickness).ceil() as i32;
        let edge = if right_end { ox + b.r } else { ox + b.l };
        if thickness < 1. || (span as f32) < 3. * thickness
            || span as f32 > b.h() * 0.5
            || l as f32 > edge + steps as f32 || (r as f32) < edge - steps as f32
        {
            return false;
        }
        let center = |x: usize| {
            let mut sum = 0;
            let mut count = 0;
            for y in t..bottom {
                if components.ids[y * w + x] == id {
                    sum += y;
                    count += 1;
                }
            }
            sum as f32 / count as f32
        };
        let first = center(l);
        let slope = (center(r - 1) - first) / (span - 1) as f32;
        // A paper rule runs along the writing direction. Require a sloping
        // stroke with a consistent centreline and two measured endpoints.
        if !(0.25..=1.5).contains(&slope.abs()) || (l..r).any(|x| {
            (center(x) - (first + slope * (x-l) as f32)).abs() > thickness
        }) {
            return false;
        }
        let start = if right_end { l } else { r - 1 };
        let dir = if right_end { -1 } else { 1 };
        let radius = (thickness * 0.5).ceil() as i32;
        let flank = (2. * thickness).ceil() as i32 + 1;
        for step in 1..=steps {
            let x = start as i32 + step * dir;
            let y0 = (first + slope * (x - l as i32) as f32).round() as i32;
            if x < 0 || x >= w as i32 || y0 - radius - flank < 0 || y0 + radius + flank >= h as i32 {
                return false;
            }
            let mut visible = false;
            for y in y0-radius..=y0+radius {
                let k = y as usize * w + x as usize;
                let near = components.ids[k];
                if near != 0 && near != id && foreign[near] == 0
                    && interior[near] >= size && (attached(near) || interior[near] == components.sizes[near])
                    && (ox+b.l..ox+b.r).contains(&(x as f32+0.5))
                {
                    return true;
                }
                let grey = crop.as_raw()[k];
                let paper = crop.as_raw()[k - flank as usize*w].min(crop.as_raw()[k + flank as usize*w]);
                // The join may be paler than either end, but must retain
                // at least half the contrast of an ordinary dark pixel.
                visible |= contrast.as_raw()[k] == 0 && paper > threshold
                    && 2 * i32::from(grey) <= i32::from(paper) + i32::from(threshold);
            }
            if !visible {
                return false;
            }
        }
        false
    };
    let mut result = b;
    let mut owned = vec![false; components.sizes.len()];
    for id in 1..interior.len() {
        let [l, t, r, bottom] = components.bounds[id];
        // A component that continues across the inspection window has no
        // measured endpoint. A few pixels inside are insufficient evidence
        // for taking an adjacent word, a printed ruling or the paper edge.
        let adjacent_letter = neighbouring_letter(id);
        let dot_w = (r - l) as f32;
        let dot_h = (bottom - t) as f32;
        let stem_dot = foreign[id] == 0
            && components.sizes[id] >= 3
            && (stems.iter().any(|&(x, cap, thickness, height)| {
                let gap = if upright {
                    cap.checked_sub(bottom)
                } else {
                    t.checked_sub(cap + 1)
                };
                let offset = ((l + r) as f32 / 2. - x).abs();
                let round = dot_w.max(dot_h) <= (2.5 * thickness + 1.).min(height / 3.);
                // A pen can leave a short vertical tick for the dot. Like a
                // broken continuation of the stem, it has the same width,
                // sits over the cap, and is separated by at most its length.
                let tick = dot_h > dot_w
                    && dot_h <= height / 3.
                    && dot_w <= thickness + 2.
                    && offset <= thickness
                    && gap.is_some_and(|n| n as f32 <= dot_h);
                gap.is_some_and(|n| n as f32 <= 0.55 * height)
                    && offset <= thickness + 0.5 * dot_w
                    && (round || tick)
                    && dot_w.min(dot_h) >= 0.35 * thickness
                    && 2 * components.sizes[id] >= (r - l) * (bottom - t)
            }) || ((if upright {
                (t as f32) < oy + b.t
            } else {
                bottom as f32 > oy + b.b
            }) && (tick_over_joined_stem(
                &components,
                w,
                id,
                upright,
                b.h(),
                &anchors,
            ) || dot_over_slanted_stem(
                &components,
                w,
                id,
                upright,
                b.h(),
                &anchors,
            )) && matches_pen(id, false)))
            && !on_dotted_line(&components, id);
        // A tilted final stem can leave only its foot inside the detector
        // quad. It still crosses the word core and has the pen's darkness.
        // A horizontal printed extension cannot satisfy its vertical span.
        let clipped_stem = printed_field
            && !anchors.is_empty()
            && foreign[id] == 0
            && core[id] > SMALL_PIXELS
            && 8 * interior[id] >= components.sizes[id]
            && (l as f32) < ox + b.r
            && r as f32 > ox + b.r
            && dot_h >= 0.5 * b.h()
            && dot_h <= 1.5 * b.h()
            && dot_w < dot_h
            && matches_pen(id, true);
        if l == 0
            || t == 0
            || r == w
            || bottom == h
            || !(attached(id) || adjacent_letter || stem_dot || dotted_stroke[id] || clipped_stem || joined_at_edge(id) || continuous_ending(id))
            || foreign[id] > SMALL_PIXELS
        {
            continue;
        }
        owned[id] = true;
        let guard = std::f32::consts::FRAC_1_SQRT_2;
        let (l, t, r, bottom) = (
            l as f32 - ox,
            t as f32 - oy,
            r as f32 - ox,
            bottom as f32 - oy,
        );
        if l < b.l - guard {
            result.l = result.l.min(l - guard);
        }
        if t < b.t - guard {
            result.t = result.t.min(t - guard);
        }
        if r > b.r + guard {
            result.r = result.r.max(r + guard);
        }
        if bottom > b.b + guard {
            result.b = result.b.max(bottom + guard);
        }
    }
    // A descender can be ours while the additional rectangle it requires
    // takes ink from the word below. Test the entire new strip for pixels
    // connected to another word's core, including its stroke tips.
    let requested = result;
    for (i, &id) in components.ids.iter().enumerate() {
        if id == 0 || foreign[id] <= SMALL_PIXELS || foreign[id] <= core[id] {
            continue;
        }
        let x = (i % w) as f32 + 0.5 - ox;
        let y = (i / w) as f32 + 0.5 - oy;
        if x < requested.l || x >= requested.r || y < requested.t || y >= requested.b {
            continue;
        }
        if x < b.l {
            result.l = b.l;
        }
        if x >= b.r {
            result.r = b.r;
        }
        if y < b.t {
            result.t = b.t;
        }
        if y >= b.b {
            result.b = b.b;
        }
    }
    let mut quad = result.quad();
    for (side, edge, blocked, corners) in [
        (-1., b.t, result.t == b.t && requested.t < b.t, (0, 1)),
        (1., b.b, result.b == b.b && requested.b > b.b, (3, 2)),
    ] {
        if !blocked {
            continue;
        }
        let mut profiles = Vec::new();
        for col in 0..w {
            let x = col as f32 + 0.5 - ox;
            if x < result.l || x >= result.r {
                continue;
            }
            let mut outer = f32::NEG_INFINITY;
            let mut other = f32::INFINITY;
            for row in 0..h {
                let id = components.ids[row * w + col];
                if id == 0 {
                    continue;
                }
                let distance = side * (row as f32 + 0.5 - oy - edge);
                let y = row as f32 + 0.5 - oy;
                let originally_inside = x >= b.l && x < b.r && y >= b.t && y < b.b;
                let belongs_to_neighbour = foreign[id] > SMALL_PIXELS && foreign[id] > core[id];
                if owned[id] || (originally_inside && !belongs_to_neighbour) {
                    outer = outer.max(distance);
                } else if distance >= 0. && belongs_to_neighbour {
                    other = other.min(distance);
                }
            }
            if outer.is_finite() || other.is_finite() {
                profiles.push((x, outer, other));
            }
        }
        if let Some((left, right)) = separating_side(&profiles, result.l, result.r, b.h()) {
            quad.0[corners.0].1 = edge + side * left;
            quad.0[corners.1].1 = edge + side * right;
        }
    }
    // When a rectangular expansion would cross into another word, the
    // separating edge can be the left or right side as well as the top
    // or bottom. Fit all four sides against the same source evidence.
    let corner_conflict = result.t != requested.t || result.b != requested.b;
    // Closely spaced cursive may put a few pixels of a descender in both
    // central bands. Attribute it to its neighbour only when that band
    // contains a majority of the whole stroke and ours contains very little.
    let neighbour_tip = |id: usize| {
        foreign[id] > SMALL_PIXELS
            && (core[id] == 0
                || (foreign[id] * 2 >= components.sizes[id] && core[id] * 16 < foreign[id]))
    };
    let foreign_tip_inside = (1..interior.len()).any(|id| interior[id] > 0 && neighbour_tip(id));
    let mut tip_needs_hull = false;
    if foreign_tip_inside && !corner_conflict {
        // A tip in an existing box only justifies moving the edge it crossed.
        // Keep every in-box mark with any evidence in our own central band,
        // even when it also extends into the neighbour's central band.
        let centre = (b.t + b.b) / 2.;
        for (side, edge, corners) in [(-1., result.t, (0, 1)), (1., result.b, (3, 2))] {
            let mut profiles = Vec::new();
            for col in 0..w {
                let x = col as f32 + 0.5 - ox;
                if x < result.l || x >= result.r {
                    continue;
                }
                let mut keep = f32::NEG_INFINITY;
                let mut tip = f32::INFINITY;
                for row in 0..h {
                    let y = row as f32 + 0.5 - oy;
                    if y < result.t || y >= result.b {
                        continue;
                    }
                    let id = components.ids[row * w + col];
                    if id == 0 {
                        continue;
                    }
                    let distance = side * (y - edge);
                    if neighbour_tip(id) {
                        if side * (y - centre) > 0. {
                            tip = tip.min(distance);
                        }
                    } else {
                        keep = keep.max(distance);
                    }
                }
                profiles.push((x, keep, tip));
            }
            if let Some((left, right)) = exclude_tip_side(&profiles, result.l, result.r, b.h()) {
                quad.0[corners.0].1 = edge + side * left;
                quad.0[corners.1].1 = edge + side * right;
            } else if profiles.iter().any(|&(_, _, tip)| tip <= 0.) {
                tip_needs_hull = true;
            }
        }
    }
    let mut used_ink_hull = false;
    if corner_conflict || tip_needs_hull {
        use imageproc::point::Point;
        let mut outline = Vec::new();
        let mut fringe = Vec::new();
        let mut clipped_pixels = 0usize;
        let mut clipped_continuous_ink = 0usize;
        // A printed baseline attached to a cursive word can also run through
        // the side of its box. A loop returns through the same x coordinate
        // at two different heights, with paper visible between the strokes.
        let mut returning_left = vec![false; owned.len()];
        let mut returning_right = vec![false; owned.len()];
        for (id, &belongs) in owned.iter().enumerate().skip(1) {
            if !belongs || core[id] <= 4 * foreign[id].max(SMALL_PIXELS) {
                continue;
            }
            let [left, top, right, bottom] = components.bounds[id];
            if (right as f32 - ox).min(b.r) - (left as f32 - ox).max(b.l) < 0.5 * b.w() {
                continue;
            }
            for col in left..right {
                let x = col as f32 + 0.5 - ox;
                let returning = if x < b.l {
                    &mut returning_left[id]
                } else if x >= b.r {
                    &mut returning_right[id]
                } else {
                    continue;
                };
                if *returning {
                    continue;
                }
                let mut previous = None;
                for row in top..bottom {
                    if components.ids[row * w + col] == id {
                        if previous.is_some_and(|last| row - last > 2) {
                            *returning = true;
                            break;
                        }
                        previous = Some(row);
                    }
                }
            }
        }
        let mut obstacles = Vec::new();
        for (row, ids) in components.ids.chunks_exact(w).enumerate() {
            let y = row as f32 + 0.5 - oy;
            let mut span: Option<(f32, f32)> = None;
            let mut fringe_span: Option<(f32, f32)> = None;
            for (col, &id) in ids.iter().enumerate() {
                let x = col as f32 + 0.5 - ox;
                if id == 0 {
                    // Edge pixels can be lighter than the body-wide threshold
                    // while still darker than the local paper. Include only the
                    // immediate fringe of an owned stroke. Removed ruling and
                    // pixels bordering a competing component cannot supply it.
                    if crop.get_pixel(col as u32, row as u32)[0] > threshold
                        && contrast.get_pixel(col as u32, row as u32)[0] == 0
                    {
                        let mut touching_owned = false;
                        let mut touching_other = false;
                        for yy in row.saturating_sub(1)..=(row + 1).min(h - 1) {
                            for xx in col.saturating_sub(1)..=(col + 1).min(w - 1) {
                                let neighbour = components.ids[yy * w + xx];
                                if neighbour != 0 {
                                    touching_owned |= owned[neighbour];
                                    touching_other |= !owned[neighbour];
                                }
                            }
                        }
                        if touching_owned && !touching_other {
                            fringe_span = Some((fringe_span.map_or(x, |s| s.0), x));
                        }
                    }
                    continue;
                }
                let originally_inside = x >= b.l && x < b.r && y >= b.t && y < b.b;
                // For an interior correction, only remove components with
                // zero support in our central band. Otherwise the middle of a
                // letter spanning both bands could be lost from the outline.
                let competing = foreign[id] > SMALL_PIXELS
                    && if corner_conflict {
                        // A single connected component can contain letters
                        // from two rows. Preserve the part inside this box
                        // when both central bands substantially support it.
                        neighbour_tip(id) || (core[id] <= SMALL_PIXELS && foreign[id] > core[id])
                    } else {
                        neighbour_tip(id)
                    };
                if owned[id] || (originally_inside && !competing) {
                    if owned[id] && !crate::split::inside(&quad.0, x, y) {
                        clipped_pixels += 1;
                        // A closed endpoint on the same pen stroke as the
                        // word establishes horizontal extent independently
                        // of the detector. Count only missed pixels beyond
                        // its sides and require a substantial in-box body.
                        if (x < b.l && returning_left[id]) || (x >= b.r && returning_right[id]) {
                            clipped_continuous_ink += 1;
                        }
                    }
                    span = Some((span.map_or(x, |s| s.0), x));
                } else if competing || components.sizes[id] > SMALL_PIXELS {
                    obstacles.push(Point::new(x, y));
                }
            }
            if let Some((first, last)) = fringe_span {
                fringe.push(Point::new(first, y));
                fringe.push(Point::new(last, y));
            }
            if let Some((first, last)) = span {
                outline.push(Point::new(first, y));
                outline.push(Point::new(last, y));
            }
        }
        let left = outline.iter().map(|p| p.x).fold(f32::INFINITY, f32::min);
        let right = outline
            .iter()
            .map(|p| p.x)
            .fold(f32::NEG_INFINITY, f32::max);
        // The occupied hull must represent the width of the word. One
        // isolated stem gives no evidence about the ends of the word.
        if right - left >= b.w() - b.h() {
            let context = Bounds {
                l: -ox,
                r: ox,
                t: -oy,
                b: oy,
            };
            if let Some(fit) = super::stroke_box::enclosing(&outline, &obstacles, context) {
                quad = fit;
                used_ink_hull = true;
            } else if tip_needs_hull || corner_conflict {
                if let Some(fit) = super::stroke_box::reduce_intrusion(
                    &outline,
                    &obstacles,
                    &quad,
                    context,
                    clipped_pixels,
                    clipped_continuous_ink,
                ) {
                    quad = fit;
                    used_ink_hull = true;
                }
            }
            let compact = super::stroke_box::compact(quad, &outline, &obstacles, context);
            used_ink_hull |= compact != quad;
            quad = compact;
            if used_ink_hull {
                quad = super::stroke_box::bound_word_ends(quad, &outline, &obstacles, context);
                quad = super::stroke_box::include_fringe(quad, &fringe, &obstacles, context);
            }
        }
    }
    DecisionTrace::push(trace, || {
        let candidates: Vec<_> = (1..core.len())
            .filter(|&id| {
                components.sizes[id] > SMALL_PIXELS
                    && (interior[id] > 0 || band[id] > 0 || foreign[id] > 0)
            })
            .map(|id| {
                json!({"bounds":components.bounds[id],"pixels":components.sizes[id],
                "inside":interior[id],"core":core[id],"foreign":foreign[id],"owned":owned[id]})
            })
            .collect();
        json!({"rule":"word_stroke_ownership","threshold":threshold,
            "different_colour_ruling_pixels":other_ink,"exposed_field_line_removed":printed_field,"context_centre":[frame.cx,frame.cy],"context_angle":frame.angle,
            "sample_size":[w,h],"body":b.quad().0,"desired":requested.quad().0,
            "tip_needs_hull":tip_needs_hull,"used_ink_hull":used_ink_hull,"foreign_tip_inside":foreign_tip_inside,"after_neighbour_veto":result.quad().0,"final":quad.0,"components":candidates})
    });
    if quad == b.quad() {
        return None;
    }
    Some(Quad(quad.0.map(|(x, y)| {
        let (dx, dy) = turn(x, y, frame.angle);
        (frame.cx + dx, frame.cy + dy)
    })))
}

/// Final word tightening does not require a grid. Preserve a rectangle's own
/// skew; choose its edge closest to the shared writing axis without changing
/// the reader's page direction. Unsupported nonrectangles stay unchanged.
pub(in crate::phrase) fn shrink(
    photo: &RgbImage,
    q: &Quad,
    writing: WritingFrame,
    trace: bool,
) -> (Quad, Option<serde_json::Value>) {
    let refuse = |reason| {
        (
            q.clone(),
            trace.then(|| {
                json!({"rule":"box_ink_width",
            "status":"unchanged","reason":reason,"input_quad":q.0,"final_quad":q.0})
            }),
        )
    };
    let mut frame = crate::split::frame_of(q);
    if (frame.angle - writing.angle_or(frame.angle))
        .to_radians()
        .cos()
        .abs()
        < std::f32::consts::FRAC_1_SQRT_2
    {
        std::mem::swap(&mut frame.w, &mut frame.h);
        frame.angle += 90.;
    }
    if crate::read_budget::pixels_ceil(frame).is_err() {
        return refuse("invalid_or_oversized_frame");
    }
    let projected = Quad(q.0.map(|(x, y)| turn(x - frame.cx, y - frame.cy, -frame.angle)));
    let b = Bounds::of(&projected);
    if projected.0.iter().any(|&(x, y)| {
            (x - b.l).abs().min((x - b.r).abs()) > 0.01
                || (y - b.t).abs().min((y - b.b).abs()) > 0.01
        })
    {
        return refuse("nonrectangular_quad");
    }
    let crop = level_crop_in(photo, frame);
    let (mut ink, threshold) = source_ink_with_level(photo, q, frame, &crop);
    let other_ink = super::ruling::strip_different_ink(photo, frame, b, &mut ink);
    strip_rules(&mut ink);
    let ruling = super::ruling::strip_context_rules(photo, frame, &mut ink);
    let (extents, mask) = component_extents(&ink, trace, |x, y| {
        let (dx, dy) = turn(
            x as f32 + 0.5 - crop.width() as f32 / 2.,
            y as f32 + 0.5 - crop.height() as f32 / 2.,
            frame.angle,
        );
        let (px, py) = (frame.cx + dx, frame.cy + dy);
        if px < 0. || py < 0. || px >= photo.width() as f32 || py >= photo.height() as f32 {
            return None;
        }
        let p = photo.get_pixel(px as u32, py as u32).0;
        let gray = (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32).round() as u8;
        threshold.map(|level| gray <= level)
    });
    // level_crop_in samples a rounded-size pixel grid at unit spacing.
    // A sampled centre can be displaced from its source pixel centre by
    // half a pixel on each photo axis (nearest-neighbour sampling). Keep
    // that half-diagonal uncertainty when mapping back to photo geometry.
    let origin = (b.l + b.r - crop.width() as f32) / 2.;
    let guard = std::f32::consts::FRAC_1_SQRT_2;
    let usable = extents;
    let (l, r) = usable.map_or((b.l, b.r), |(lo, hi)| {
        (
            (origin + lo as f32 - guard).max(b.l),
            (origin + hi as f32 + 1. + guard).min(b.r),
        )
    });
    let changed = r > l && (l - b.l >= 0.001 || b.r - r >= 0.001);
    let result = if changed {
        Quad(Bounds { l, r, ..b }.quad().0.map(|(x, y)| {
            let (x, y) = turn(x, y, frame.angle);
            (x + frame.cx, y + frame.cy)
        }))
    } else {
        q.clone()
    };
    let event = trace.then(|| json!({"rule":"box_ink_width","status":if changed {"shrunk"} else {"unchanged"},
            "reason":if extents.is_none() {"no_large_component_retain_box"} else {"component_extents"},
            "input_quad":q.0,"final_quad":result.0,"before_recognition":true,"height_unchanged":true,
            "frame":{"cx":frame.cx,"cy":frame.cy,"angle_degrees":frame.angle},
            "mask":mask,"threshold":threshold,"ruling_bands":ruling,"different_colour_ruling_pixels":other_ink,"source_pixel_guard":guard}));
    (result, event)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn block(ink: &mut [Vec<bool>], l: usize, t: usize, r: usize, b: usize) {
        for row in &mut ink[t..b] {
            row[l..r].fill(true);
        }
    }

    #[test]
    fn two_letter_crop_recovers_a_repeated_stroke_on_pitch() {
        let mut photo = RgbImage::from_pixel(250, 140, image::Rgb([240; 3]));
        for start in [65, 100, 135] {
            for y in 48..83 {
                for x in start..start + 14 {
                    if x < start + 3 || y < 52 || (63..66).contains(&y) {
                        photo.put_pixel(x, y, image::Rgb([24; 3]));
                    }
                }
            }
        }
        let body = Quad([(62., 53.), (115., 53.), (115., 79.), (62., 79.)]);
        let recover = |photo: &RgbImage| {
            Bounds::of(&follow_strokes(
                photo,
                None,
                &body,
                WritingFrame::Local,
                &[body],
                &mut None,
            ))
            .r
        };
        assert!(recover(&photo) >= 149.);
        for y in 48..83 {
            for x in 135..149 {
                photo.put_pixel(x, y, image::Rgb([24; 3]));
            }
        }
        assert!(recover(&photo) < 135.);
    }

    #[test]
    fn a_different_trailing_letter_needs_pitch_and_a_cell_containing_the_whole_stroke() {
        let mut photo = RgbImage::from_pixel(200, 120, image::Rgb([240; 3]));
        for start in [65, 106, 135] {
            for y in 48..83 {
                for x in start..start + 14 {
                    let ink = if start == 106 {
                        x < start + 3
                    } else {
                        x < start + 3 || y < 51 || (63..66).contains(&y)
                    };
                    if ink {
                        photo.put_pixel(x, y, image::Rgb([24; 3]));
                    }
                }
            }
        }
        let body = Quad([(62., 53.), (109., 53.), (109., 79.), (62., 79.)]);
        let reach = |right| {
            let cell = Quad([(45., 35.), (right, 35.), (right, 95.), (45., 95.)]);
            Bounds::of(&follow_strokes(
                &photo,
                Some(cell),
                &body,
                WritingFrame::Local,
                &[body],
                &mut None,
            ))
            .r
        };
        assert!(reach(165.) >= 149.);
        assert!(reach(144.) < 135.);
    }

    #[test]
    fn a_leading_stem_can_match_the_gap_and_pitch_inside_its_cell() {
        let mut photo = RgbImage::from_pixel(210, 140, image::Rgb([235; 3]));
        for (l, t, r, b) in [
            (42, 47, 47, 82),
            (68, 59, 94, 82),
            (97, 56, 119, 82),
            (139, 56, 159, 79),
        ] {
            for y in t..b {
                for x in l..r {
                    if x < l + 3 || y < t + 3 || y >= b - 2 {
                        photo.put_pixel(x, y, image::Rgb([35; 3]));
                    }
                }
            }
        }
        let body = Bounds {
            l: 68.,
            t: 49.,
            r: 159.,
            b: 82.,
        }
        .quad();
        let left_edge = |left| {
            let cell = Bounds {
                l: left,
                t: 30.,
                r: 175.,
                b: 94.,
            }
            .quad();
            Bounds::of(&follow_strokes(
                &photo,
                Some(cell),
                &body,
                WritingFrame::Local,
                &[body],
                &mut None,
            ))
            .l
        };
        assert!(left_edge(27.) <= 42.);
        assert!(left_edge(49.) >= 67.);
    }

    #[test]
    fn recovers_one_detached_letter_at_word_spacing_and_leaves_a_remote_mark() {
        let mut photo = RgbImage::from_pixel(210, 130, image::Rgb([240; 3]));
        let body = Quad([(65., 45.), (115., 45.), (115., 78.), (65., 78.)]);
        for x_start in [28, 67, 86, 105, 125] {
            for y in 48..75 {
                for x in x_start..x_start + 7 {
                    photo.put_pixel(x, y, image::Rgb([22; 3]));
                }
            }
        }
        let output = Bounds::of(&follow_strokes(
            &photo,
            None,
            &body,
            WritingFrame::Local,
            &[body],
            &mut None,
        ));
        assert_eq!(output.l, 65.);
        assert!(output.r >= 132. && output.r < 135.);
    }

    #[test]
    fn letter_pitch_recovers_a_narrow_initial_and_its_detached_dot() {
        let mut photo = RgbImage::from_pixel(350, 120, image::Rgb([240; 3]));
        let body = Bounds {
            l: 96.,
            t: 51.,
            r: 268.,
            b: 81.,
        }
        .quad();
        // Four wide letters with a regular pitch, then the same pitch to the
        // narrow first upright. A further mark belongs to neither group.
        for (l, t, r, b) in [
            (57, 56, 61, 79),
            (57, 44, 61, 48),
            (96, 53, 120, 79),
            (145, 53, 167, 79),
            (195, 53, 218, 79),
            (244, 53, 268, 79),
            (292, 53, 298, 79),
        ] {
            for y in t..b {
                for x in l..r {
                    photo.put_pixel(x, y, image::Rgb([20; 3]));
                }
            }
        }
        let full = Bounds::of(&follow_strokes(
            &photo,
            None,
            &body,
            WritingFrame::Local,
            &[body],
            &mut None,
        ));
        assert!(full.l <= 57. && full.t <= 44. && full.r < 292., "{full:?}");
    }

    #[test]
    fn a_short_pen_tick_can_dot_a_stem() {
        let body = Quad([(30., 47.), (125., 47.), (125., 112.), (30., 112.)]);
        for (offset, recovered) in [(0, true), (9, false)] {
            let mut photo = RgbImage::from_pixel(155, 140, image::Rgb([235; 3]));
            for (l, t, r, b) in [(60, 52, 63, 108), (60 + offset, 33, 63 + offset, 46)] {
                for y in t..b {
                    for x in l..r {
                        photo.put_pixel(x, y, image::Rgb([20; 3]));
                    }
                }
            }
            let q = follow_strokes(&photo, None, &body, WritingFrame::Local, &[body], &mut None);
            assert_eq!(Bounds::of(&q).t <= 33., recovered);
        }
    }

    #[test]
    fn a_tick_can_belong_to_a_stem_joined_to_another_letter_at_its_foot() {
        let body = Quad([(30., 47.), (125., 47.), (125., 112.), (30., 112.)]);
        let mut photo = RgbImage::from_pixel(155, 140, image::Rgb([235; 3]));
        for (l, t, r, b) in [
            (60, 52, 63, 108),
            (60, 33, 63, 46),
            (61, 105, 95, 108),
            (92, 61, 95, 108),
        ] {
            for y in t..b {
                for x in l..r {
                    photo.put_pixel(x, y, image::Rgb([20; 3]));
                }
            }
        }
        let q = follow_strokes(&photo, None, &body, WritingFrame::Local, &[body], &mut None);
        assert!(Bounds::of(&q).t <= 33.);
    }

    #[test]
    fn a_small_dot_above_its_stem_survives_an_underheight_detection() {
        let body = Quad([(30., 47.), (110., 47.), (110., 79.), (30., 79.)]);
        for (dot_x, expected_top) in [(60, 38.), (72, 47.)] {
            let mut photo = RgbImage::from_pixel(145, 120, image::Rgb([235; 3]));
            for (l, t, r, b) in [(60, 52, 64, 77), (dot_x, 38, dot_x + 4, 42)] {
                for y in t..b {
                    for x in l..r {
                        photo.put_pixel(x, y, image::Rgb([15; 3]));
                    }
                }
            }
            let q = follow_strokes(&photo, None, &body, WritingFrame::Local, &[body], &mut None);
            assert!((Bounds::of(&q).t - expected_top).abs() <= 1., "{q:?}");
        }
    }

    #[test]
    fn dotted_baseline_above_a_stem_belongs_to_the_form() {
        let body = Quad([(30., 47.), (110., 47.), (110., 79.), (30., 79.)]);
        let mut photo = RgbImage::from_pixel(145, 120, image::Rgb([235; 3]));
        for y in 52..77 {
            for x in 60..64 {
                photo.put_pixel(x, y, image::Rgb([15; 3]));
            }
        }
        for start in (15..135).step_by(9) {
            for y in 38..42 {
                for x in start..start + 4 {
                    photo.put_pixel(x, y, image::Rgb([15; 3]));
                }
            }
        }
        let q = follow_strokes(&photo, None, &body, WritingFrame::Local, &[body], &mut None);
        assert_eq!(q, body);
    }

    #[test]
    fn removes_a_neighbours_tip_already_inside_the_detector_rectangle() {
        let mut photo = RgbImage::from_pixel(180, 130, image::Rgb([240; 3]));
        let body = Bounds {
            l: 35.,
            t: 52.,
            r: 130.,
            b: 86.,
        }
        .quad();
        let previous = Bounds {
            l: 40.,
            t: 20.,
            r: 110.,
            b: 48.,
        }
        .quad();
        for (l, t, r, b) in [(42, 30, 48, 59), (40, 67, 124, 72), (113, 54, 119, 81)] {
            for y in t..b {
                for x in l..r {
                    photo.put_pixel(x, y, image::Rgb([20; 3]));
                }
            }
        }
        let out = follow_strokes(
            &photo,
            None,
            &body,
            WritingFrame::Local,
            &[previous, body],
            &mut None,
        );
        // Only the top border was crossed. Insets on the remaining sides
        // could remove a faint stroke missed by the binary ink mask.
        assert_eq!(out.0[2], body.0[2]);
        assert_eq!(out.0[3], body.0[3]);
        assert!(!crate::split::inside(&out.0, 45.5, 57.5));
        for (x, y) in [(40.5, 67.5), (123.5, 71.5), (114.5, 54.5), (115.5, 80.5)] {
            assert!(crate::split::inside(&out.0, x, y), "{out:?}");
        }
    }

    #[test]
    fn a_side_can_pivot_through_an_empty_corner_around_a_long_loop() {
        let none = f32::INFINITY;
        let positions = [(2., 44., none), (65., -3., 20.), (95., -12., 3.)];
        let (left, right) = separating_side(&positions, 0., 100., 40.).unwrap();
        let edge = |x: f32| left + (right - left) * x / 100.;
        for (x, owned, foreign) in positions {
            assert!(edge(x) > owned && edge(x) < foreign);
        }
    }

    #[test]
    fn a_dot_can_anchor_a_stem_with_most_of_its_ink_outside_the_detector() {
        let body = Quad([(100., 80.), (220., 80.), (220., 136.), (100., 136.)]);
        for (dot_x, should_recover) in [(120, true), (180, false)] {
            let photo = RgbImage::from_fn(280, 210, |x, y| {
                let (x, y) = (x as i32, y as i32);
                let stem = (107..178).contains(&y)
                    && (x - (108 - (y - 107) * 7 / 10)).abs() <= 2;
                let dot = (x - dot_x).pow(2) + (y - 90).pow(2) <= 9;
                let body_letters = (106..130).contains(&y) && (153..202).contains(&x)
                    && (y > 125 || (x - 153) % 16 < 5);
                image::Rgb([if stem || dot || body_letters { 30 } else { 240 }; 3])
            });
            let found = follow_strokes(&photo, None, &body, WritingFrame::Local, &[body], &mut None);
            assert_eq!(crate::split::inside(&found.0, 60., 176.), should_recover);
        }
    }

    #[test]
    fn follows_a_clipped_stem_with_a_side_that_excludes_the_next_word() {
        let mut photo = RgbImage::from_pixel(180, 150, image::Rgb([245; 3]));
        let body = Quad([(30., 40.), (125., 40.), (125., 70.), (30., 70.)]);
        let next = Quad([(30., 80.), (125., 80.), (125., 105.), (30., 105.)]);
        for y in 48..88 {
            for x in 54..58 {
                photo.put_pixel(x, y, image::Rgb([25; 3]));
            }
        }
        let recovered = follow_strokes(
            &photo,
            None,
            &body,
            WritingFrame::Local,
            &[body, next],
            &mut None,
        );
        assert!(Bounds::of(&recovered).b >= 88.);
        for y in 82..101 {
            for x in 96..100 {
                photo.put_pixel(x, y, image::Rgb([25; 3]));
            }
        }
        let grown = follow_strokes(
            &photo,
            None,
            &body,
            WritingFrame::Local,
            &[body, next],
            &mut None,
        );
        let [_, _, right, left] = grown.0;
        let edge = |x: f32| left.1 + (right.1 - left.1) * (x - left.0) / (right.0 - left.0);
        assert!(edge(58.) >= 88., "{grown:?}");
        assert!(edge(96.) < 82., "{grown:?}");
        // A straight line cannot separate a descender from foreign ink on
        // both sides if the foreign tips are higher than the descender.
        for y in 82..101 {
            for x in 40..44 {
                photo.put_pixel(x, y, image::Rgb([25; 3]));
            }
        }
        assert_eq!(
            follow_strokes(
                &photo,
                None,
                &body,
                WritingFrame::Local,
                &[body, next],
                &mut None
            ),
            body
        );
    }

    #[test]
    fn detached_leading_marks_do_not_anchor_final_width_or_change_prefix_mask() {
        for scale in [1, 2, 4] {
            let mut ink = vec![vec![false; 90 * scale]; 50 * scale];
            block(&mut ink, 0, 20 * scale, 5 * scale, 27 * scale);
            block(&mut ink, 15 * scale, 20 * scale, 22 * scale, 26 * scale);
            block(&mut ink, 33 * scale, 3 * scale, 65 * scale, 45 * scale);
            let original = ink.clone();
            let (extents, trace) = components(&ink, true);
            assert_eq!(extents, Some((33 * scale, 65 * scale - 1)));
            assert_eq!(
                trace["ignored_leading_components"]
                    .as_array()
                    .unwrap()
                    .len(),
                2
            );
            assert_eq!(components(&ink, false).0, extents);
            assert_eq!(ink, original);
            assert_eq!(filter_small(&mut ink), (0, 0));
            assert_eq!(ink, original); // Leading punctuation is still useful for labels.
        }
    }

    #[test]
    fn connected_short_stroke_dot_over_stem_and_tall_narrow_letter_survive() {
        for case in 0..3 {
            let mut ink = vec![vec![false; 90]; 50];
            block(&mut ink, 33, 3, 65, 45);
            match case {
                0 => {
                    // A short stroke connected to the C/word, not a speck.
                    block(&mut ink, 5, 20, 34, 27);
                }
                1 => {
                    // Dot and stem overlap in x, even if disconnected in y.
                    block(&mut ink, 5, 0, 10, 7);
                    block(&mut ink, 6, 14, 9, 43);
                }
                _ => block(&mut ink, 5, 3, 7, 45), // Narrow tall letter.
            }
            assert_eq!(components(&ink, false).0, Some((5, 64)));
        }
    }

    #[test]
    fn short_letter_with_close_neighbour_and_all_short_crop_survive() {
        let mut ink = vec![vec![false; 90]; 50];
        block(&mut ink, 5, 20, 10, 27);
        block(&mut ink, 12, 3, 45, 45); // Gap2 < mark width5.
        assert_eq!(components(&ink, false).0, Some((5, 44)));
        let mut short = vec![vec![false; 50]; 50];
        block(&mut short, 5, 20, 10, 27);
        block(&mut short, 30, 20, 35, 27);
        assert_eq!(components(&short, false).0, Some((5, 34)));
    }

    #[test]
    fn cropped_stroke_is_not_isolated_when_it_continues_outside_the_box() {
        let mut ink = vec![vec![false; 90]; 50];
        block(&mut ink, 0, 20, 5, 27);
        block(&mut ink, 33, 3, 65, 45);
        assert_eq!(components(&ink, false).0, Some((33, 64)));
        for context in [Some(true), None] {
            let (extent, trace) = component_extents(&ink, true, |_, _| context);
            assert_eq!(extent, Some((0, 64)));
            assert!(
                !trace["boundary_protected_components"]
                    .as_array()
                    .unwrap()
                    .is_empty()
            );
        }
        // A diagonal connection outside the top also protects a clipped glyph.
        let mut top = vec![vec![false; 90]; 50];
        block(&mut top, 5, 0, 10, 7);
        block(&mut top, 33, 3, 65, 45);
        assert_eq!(
            component_extents(&top, false, |x, y| Some(x == 4 && y < 0)).0,
            Some((5, 64))
        );
        // One extra pixel outside is still a genuinely small, isolated mark.
        assert_eq!(
            component_extents(&top, false, |x, y| Some(x == 4 && y == -1)).0,
            Some((33, 64))
        );
    }

    #[test]
    fn small_printed_label_remnant_can_be_removed_but_full_size_letter_cannot() {
        let mut ink = vec![vec![false; 90]; 50];
        block(&mut ink, 0, 20, 5, 27);
        block(&mut ink, 33, 3, 65, 45); // Glyph height42.
        // A clipped 25x24 label still has a tiny isolated remnant in this box.
        let (extent, trace) = component_extents(&ink, true, |x, y| {
            Some((-20..0).contains(&x) && (7..31).contains(&y))
        });
        assert_eq!(extent, Some((33, 64)));
        assert_eq!(
            trace["leading_context_checks"][0]["bounds"],
            json!([-20, 7, 5, 31])
        );
        // A word-sized clipped C/f stays, even if disconnected from other letters.
        assert_eq!(
            component_extents(&ink, false, |x, y| Some(
                (-20..0).contains(&x) && (3..45).contains(&y)
            ))
            .0,
            Some((0, 64))
        );
    }

    #[test]
    fn proposal_filter_shares_exact_cutoff_and_diagonal_connectivity() {
        let mut ink = vec![vec![false; 60]; 30];
        for (y, row) in ink.iter_mut().enumerate().take(21) {
            row[y] = true; // 21 diagonally connected pixels survive.
            if y < 20 {
                row[40] = true;
            }
        }
        let (extents, _) = components(&ink, false);
        assert_eq!(extents, Some((0, 20)));
        assert_eq!(filter_small(&mut ink), (1, 20));
        assert_eq!(ink.iter().flatten().filter(|&&v| v).count(), 21);
        assert_eq!(components(&ink, false).0, extents);
        assert_eq!(filter_small(&mut []), (0, 0));
        assert_eq!(filter_small(&mut vec![vec![false; 3]; 2]), (0, 0));
    }

    #[test]
    fn small_components_are_only_excluded_from_extent_measurement() {
        let mut ink = vec![vec![false; 70]; 30];
        for row in ink.iter_mut().take(22).skip(1) {
            row[30] = true;
        }
        for row in ink.iter_mut().take(21).skip(1) {
            row[5] = true;
        }
        ink[0][60] = true;
        let (extents, trace) = components(&ink, true);
        assert_eq!(extents, Some((30, 30))); // 21 survives, 20 does not.
        assert_eq!(trace["component_sizes"], json!([0, 1, 20, 21]));
        assert!(ink[0][60] && ink[1][5]); // The raster was not changed.
        let mut restored = vec![vec![false; 70]; 30];
        for run in trace["runs"].as_array().unwrap() {
            let y = run[0].as_u64().unwrap() as usize;
            let x = run[1].as_u64().unwrap() as usize;
            let n = run[2].as_u64().unwrap() as usize;
            restored[y][x..x + n].fill(true);
        }
        assert_eq!(restored, ink);
        assert!(components(&vec![vec![false; 10]; 10], true).0.is_none());
        assert!(components(&[], false).0.is_none());
    }

    #[test]
    fn diagonal_strokes_are_eight_connected_and_dot_above_stem_does_not_shrink_width() {
        let mut ink = vec![vec![false; 40]; 40];
        for (y, row) in ink.iter_mut().enumerate().take(30).skip(5) {
            row[y] = true;
        }
        ink[0][12] = true;
        assert_eq!(components(&ink, false).0, Some((5, 29)));
    }

    #[test]
    fn no_grid_tightens_speckled_boxes_but_retains_all_small_and_preserves_pixels() {
        let q = Quad([(10., 10.), (110., 10.), (110., 70.), (10., 70.)]);
        let mut photo = RgbImage::from_pixel(130, 90, image::Rgb([240; 3]));
        photo.put_pixel(11, 12, image::Rgb([20; 3]));
        assert_eq!(shrink(&photo, &q, WritingFrame::Local, true).0, q);
        for y in 20..60 {
            for x in 40..70 {
                photo.put_pixel(x, y, image::Rgb([100; 3]));
            }
        }
        let original = photo.clone();
        let (tight, trace) = shrink(&photo, &q, WritingFrame::Local, true);
        let b = Bounds::of(&tight);
        assert!(b.l > 38. && b.l < 40. && b.r > 70. && b.r < 72.);
        assert_eq!((b.t, b.b), (10., 70.));
        assert_eq!(photo, original);
        assert_eq!(trace.unwrap()["status"], "shrunk");
    }

    #[test]
    fn crossing_rule_does_not_remove_connected_letter_stems() {
        let q = Quad([(10., 10.), (210., 10.), (210., 100.), (10., 100.)]);
        let mut photo = RgbImage::from_pixel(230, 120, image::Rgb([240; 3]));
        for x in 0..230 {
            photo.put_pixel(x, 60, image::Rgb([20; 3]));
        }
        for y in 25..85 {
            for x in [45, 46, 47, 130, 131, 132] {
                photo.put_pixel(x, y, image::Rgb([20; 3]));
            }
        }
        let (tight, _) = shrink(&photo, &q, WritingFrame::Local, true);
        let b = Bounds::of(&tight);
        assert!(b.l <= 45. && b.r >= 133.);
    }

    #[test]
    fn side_component_is_never_cut_from_the_final_box() {
        let q = Quad([(10., 10.), (110., 10.), (110., 70.), (10., 70.)]);
        for edge in [10, 109] {
            let mut photo = RgbImage::from_pixel(130, 90, image::Rgb([240; 3]));
            for y in 20..60 {
                photo.put_pixel(edge, y, image::Rgb([20; 3]));
            }
            let (out, event) = shrink(&photo, &q, WritingFrame::Local, true);
            let b = Bounds::of(&out);
            assert!(b.l <= edge as f32 && b.r >= (edge + 1) as f32);
            assert_eq!(event.unwrap()["reason"], "component_extents");
        }
    }
    #[test]
    fn trims_sides_preserving_height_and_all_ink_in_rotated_frames() {
        for angle in [0., 20.] {
            let map = |x, y| {
                let (x, y) = turn(x, y, angle);
                (x + 100., y + 100.)
            };
            let q = Quad([(0., 0.), (150., 0.), (150., 80.), (0., 80.)].map(|(x, y)| map(x, y)));
            let writing = WritingFrame::Page(
                crate::page_frame::PageAxis::from_detections(&[q.clone()]).direction(false),
            );
            let b = Bounds::of(&writing.project(&q));
            let grid = Grid {
                columns: vec![ColumnBounds {
                    right_slope: 0.,
                    intercept: b.l,
                    slope: 0.,
                    right: b.r,
                    top: b.t,
                    bottom: b.b,
                }],
                ..Grid::default()
            };
            let mut photo = RgbImage::from_pixel(350, 300, image::Rgb([240; 3]));
            for y in 0..80 {
                for x in 30..120 {
                    if ((10..50).contains(&y) && x % 20 < 8)
                        || (y >= 50 && (108..116).contains(&x))
                        || (y < 10 && (32..40).contains(&x))
                    {
                        let (x, y) = map(x as f32, y as f32);
                        photo.put_pixel(x.round() as u32, y.round() as u32, image::Rgb([20; 3]));
                    }
                }
            }
            let (result, _) = shrink(&photo, &q, writing, false);
            let tight = Bounds::of(&writing.project(&result));
            assert!(tight.l > b.l + 20. && tight.r < b.r - 20.);
            assert!((tight.t - b.t).abs() < 0.001 && (tight.b - b.b).abs() < 0.001);
            let f = writing.crop_frame(&q, 0.);
            let crop = level_crop_in(&photo, f);
            let ink = source_ink(&photo, &q, f, &crop);
            for row in ink {
                for (x, dark) in row.into_iter().enumerate() {
                    if dark {
                        let x = (b.l + b.r - crop.width() as f32) / 2. + x as f32 + 0.5;
                        assert!(x >= tight.l - 0.001 && x <= tight.r + 0.001);
                    }
                }
            }
            // Independently check original photo pixel centres, not only the
            // rotated mask against which the bounds were fitted.
            for (x, y, pixel) in photo.enumerate_pixels() {
                if pixel.0[0] < 80 {
                    let p = (x as f32 + 0.5, y as f32 + 0.5);
                    let (x, y) = writing.project(&Quad([p; 4])).0[0];
                    if x >= b.l && x <= b.r && y >= b.t && y <= b.b {
                        assert!(x >= tight.l - 0.001 && x <= tight.r + 0.001);
                    }
                }
            }
            assert!(
                shrink(
                    &RgbImage::from_pixel(350, 300, image::Rgb([240; 3])),
                    &q,
                    writing,
                    false
                )
                .0 == q
            );
            let _ = grid; // The same geometry is tightened without a column.
        }
    }
}
