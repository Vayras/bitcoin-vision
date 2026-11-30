//! Separate two list entries on one physical line when its literal reading and
//! the gaps between the marks and words agree. An ordinal never supplies a slot.
use super::*;
use crate::numbering::label_of;

fn marked_word(token: &str) -> Option<&str> {
    let (mark, rest) = token.split_once([')', ']', '.', ':'])?;
    label_of(mark)?;
    Some(rest)
}

fn reads_two_entries(literal: &str) -> bool {
    let mut tokens = literal.split_whitespace();
    let Some(first) = tokens.next() else {
        return false;
    };
    let Some(head) = marked_word(first).or_else(|| label_of(first).map(|_| "")) else {
        return false;
    };
    let mut has_word = head.chars().any(char::is_alphabetic);
    let mut second = false;
    for token in tokens {
        if let Some(rest) = marked_word(token) {
            if !has_word || second {
                return false;
            }
            second = true;
            has_word = rest.chars().any(char::is_alphabetic);
        } else {
            has_word |= token.chars().any(char::is_alphabetic);
        }
    }
    second && has_word
}

// The middle space separates entries. The two shorter spaces separate their
// labels from their words. Measure label widths from independent reads on
// this page. A thin paper rule may still cross an otherwise open space.
fn dividers(ink: &[Vec<bool>], label_aspect: f32) -> Option<[usize; 3]> {
    let height = ink.len();
    let width = ink.first()?.len();
    if height < 8 || width < 4 * height {
        return None;
    }
    let mut mass = vec![0usize; width];
    for row in ink {
        for (total, pixel) in mass.iter_mut().zip(row) {
            *total += usize::from(*pixel);
        }
    }
    let occupied: Vec<_> = (0..width).filter(|&x| mass[x] > height / 16).collect();
    let start = *occupied.first()?;
    let end = occupied.last()? + 1;
    let gaps: Vec<_> = occupied
        .windows(2)
        .map(|p| (p[0] + 1, p[1]))
        .filter(|(left, right)| right - left >= height.div_ceil(8))
        .collect();
    let typical = height as f32 * label_aspect;
    let prefix_gap = |start: usize, end: usize| {
        gaps.iter()
            .copied()
            .filter(|&(l, r)| {
                l > start
                    && r < end
                    && end - r >= height
                    && (0.5 * typical..=1.5 * typical).contains(&((l - start) as f32))
            })
            .min_by(|a, b| {
                ((a.0 - start) as f32 - typical)
                    .abs()
                    .total_cmp(&((b.0 - start) as f32 - typical).abs())
            })
    };
    let midpoint = |(l, r): (usize, usize)| l + (r - l) / 2;
    let mut candidates = gaps.iter().copied().filter_map(|middle| {
        let gap = middle.1 - middle.0;
        if (gap as f32) < crate::split::Split::LOCKED.gap * height as f32 {
            return None;
        }
        let a = prefix_gap(start, middle.0)?;
        let b = prefix_gap(middle.1, end)?;
        (gap > (a.1 - a.0).max(b.1 - b.0)).then_some([midpoint(a), midpoint(middle), midpoint(b)])
    });
    let only = candidates.next()?;
    candidates.next().is_none().then_some(only)
}

impl Grid {
    pub(super) fn find_row_entries(
        &mut self,
        photo: &RgbImage,
        ordinary: &[(usize, Quad)],
        anchors: &[Anchor],
        writing: WritingFrame,
        budget: &mut Budget,
        progress: &Stage<'_>,
        recognise: &mut impl FnMut(&GrayImage) -> Result<LineRead, String>,
    ) -> Result<(), String> {
        let mut marks: Vec<_> = anchors
            .iter()
            .filter(|a| a.split.is_none() && a.ordinal.is_some())
            .collect();
        marks.sort_by_key(|a| a.ordinal);
        marks.dedup_by_key(|a| a.ordinal);
        if marks.len() < 2 {
            return Ok(());
        }
        let aspect = median(marks.iter().map(|a| a.bounds.w() / a.bounds.h()).collect());
        for (source, q) in ordinary {
            let local = writing.project(q);
            let bounds = Bounds::of(&local);
            if bounds.w() < 4. * bounds.h() {
                continue;
            }
            let frame = writing.crop_frame(q, 0.);
            let crop = word_crop(photo, frame, q, 0.);
            let ink = source_ink(photo, q, frame, &crop);
            let Some(dividers) = dividers(&ink, aspect) else {
                continue;
            };
            if budget
                .crop(u64::from(crop.width()) * u64::from(crop.height()))
                .is_err()
            {
                break;
            }
            budget.ocr()?;
            progress.region(*source, q, RegionState::Reading);
            let read = recognise(&crop)?;
            let confirmed = reads_two_entries(&read.text);
            DecisionTrace::push(&mut self.decisions, || {
                json!({
                    "rule":"two_numbered_entries_on_row","source_observation":source,
                    "literal":read.text,"cut_columns":dividers,"accepted":confirmed
                })
            });
            self.cache.lock().unwrap().insert(key(&crop), read);
            if confirmed {
                let x = |offset| bounds.l + bounds.w() * offset as f32 / crop.width() as f32;
                let [a, b, c] = dividers.map(x);
                let parts = [(bounds.l, a), (a, b), (b, c), (c, bounds.r)]
                    .map(|(l, r)| writing.unproject(&clip_to_strip(&local, l, r)));
                self.row_entries.push((*q, parts));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_entries_need_word_text_on_either_side_of_the_second_label() {
        for literal in ["3)oak 8)gum", "q oak s)gum", "4. oak 2. gum"] {
            assert!(reads_two_entries(literal), "{literal}");
        }
        for literal in [
            "oak gum",
            "q oak gum",
            "3) 4)gum",
            "3)oak 4)",
            "3)oak 4)gum 5)fir",
        ] {
            assert!(!reads_two_entries(literal), "{literal}");
        }
    }

    #[test]
    fn measure_three_gaps_even_when_a_rule_crosses_the_word_spaces() {
        let mut ink = vec![vec![false; 240]; 32];
        for row in &mut ink[4..28] {
            for (l, r) in [(4, 28), (45, 95), (133, 157), (168, 238)] {
                row[l..r].fill(true);
            }
        }
        ink[25].fill(true);
        assert_eq!(dividers(&ink, 0.75), Some([36, 114, 162]));
        for row in &mut ink {
            row[157..168].fill(true);
        }
        assert_eq!(dividers(&ink, 0.75), None);
    }
}
