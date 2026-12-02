//! A phrase that fails the BIP39 checksum, healed by the scanner's own
//! doubts: the words it flagged for checking try their next likeliest
//! readings, and a passing phrase that clearly beats the others is offered.
//!
//! The offer is a [`Suggestion`] beside the readings, never in place of
//! them. A 12-word phrase passes the checksum by chance about one time in 16,
//! so a search over alternatives can find a plausible wrong wallet: each
//! changed word must be confirmed against the paper before a suggested
//! phrase is used to recover or verify anything.

use crate::output::Alternative;
use crate::vocabulary::{Word, checksum_ok};

/// At most this many doubted words are searched, the least confident first.
pub const DOUBTED: usize = 4;
/// Each doubted word tries its reading and this many ranked alternatives.
pub const ALTERNATIVES: usize = 4;
/// At most this many combinations, the likeliest first, are tried.
pub const COMBINATIONS: usize = 512;
/// A suggestion's posterior must reach this.
pub const MIN_POSTERIOR: f64 = 0.9;
/// And it must be at least this many times as likely as the runner-up.
pub const MIN_RATIO: f64 = 10.0;

/// One word of the phrase as the scanner read it.
#[derive(Clone, Copy, Debug)]
pub struct Reading<'a> {
    pub word: &'static str,
    pub confidence: f32,
    /// The scanner asks for this word to be checked; only such a word may
    /// be changed.
    pub check: bool,
    pub alternatives: &'a [Alternative],
}

/// How the search ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The phrase as read passes the checksum: nothing to heal.
    AlreadyPassing,
    /// One passing phrase cleared both bars and is offered.
    Suggested,
    /// Passing phrases were found, but none cleared both bars.
    Ambiguous,
    /// No combination within the bounds passes.
    NoPassing,
    /// No word is doubted, or the phrase is not a BIP39 length.
    NotTried,
}

/// One word the suggestion changes.
#[derive(Clone, Debug, PartialEq)]
pub struct Change {
    pub position: usize,
    pub read: &'static str,
    pub suggested: &'static str,
    /// The suggested word's own confidence, on the reading's scale.
    pub confidence: f32,
}

/// A passing phrase offered in place of a failing one, for review.
#[derive(Clone, Debug, PartialEq)]
pub struct Suggestion {
    pub words: Vec<&'static str>,
    pub changed: Vec<Change>,
    /// Its share of the likelihood of every phrase that passes, counting
    /// the combinations left unsearched at the chance they pass.
    pub posterior: f64,
    /// How many times likelier it is than the next passing phrase found;
    /// infinite when it is the only one.
    pub ratio: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Healing {
    pub outcome: Outcome,
    pub suggestion: Option<Suggestion>,
    /// The best passing phrase's posterior, whether or not it was offered.
    pub posterior: Option<f64>,
    /// Passing combinations found among those searched.
    pub passing: usize,
    pub searched: usize,
}

impl Healing {
    fn ended(outcome: Outcome) -> Self {
        Healing {
            outcome,
            suggestion: None,
            posterior: None,
            passing: 0,
            searched: 0,
        }
    }
}

/// Searches the doubted words' alternatives for a passing phrase.
pub fn heal(phrase: &[Reading]) -> Healing {
    let read: Option<Vec<Word>> = phrase.iter().map(|r| Word::from_bip39(r.word)).collect();
    let Some(read) = read.filter(|w| matches!(w.len(), 12 | 15 | 18 | 21 | 24)) else {
        return Healing::ended(Outcome::NotTried);
    };
    if checksum_ok(&read) {
        return Healing::ended(Outcome::AlreadyPassing);
    }
    let mut doubted: Vec<usize> = (0..phrase.len()).filter(|&k| phrase[k].check).collect();
    doubted.sort_by(|&a, &b| phrase[a].confidence.total_cmp(&phrase[b].confidence));
    doubted.truncate(DOUBTED);
    if doubted.is_empty() {
        return Healing::ended(Outcome::NotTried);
    }

    // Each doubted word's choices: its reading, then its alternatives.
    let choices: Vec<Vec<(Word, f64)>> = doubted
        .iter()
        .map(|&k| {
            let r = &phrase[k];
            std::iter::once((read[k], f64::from(r.confidence)))
                .chain(
                    r.alternatives
                        .iter()
                        .filter_map(|a| Some((Word::from_bip39(a.word)?, f64::from(a.confidence)))),
                )
                .take(1 + ALTERNATIVES)
                .collect()
        })
        .collect();
    let mut combinations: Vec<(f64, Vec<usize>)> = vec![(1.0, Vec::new())];
    for options in &choices {
        combinations = combinations
            .into_iter()
            .flat_map(|(likelihood, picks)| {
                options.iter().enumerate().map(move |(i, &(_, p))| {
                    let mut picks = picks.clone();
                    picks.push(i);
                    (likelihood * p, picks)
                })
            })
            .collect();
        combinations.sort_by(|a, b| b.0.total_cmp(&a.0));
        combinations.truncate(COMBINATIONS);
    }

    let words_of = |picks: &[usize]| {
        let mut words = read.clone();
        for (slot, &i) in picks.iter().enumerate() {
            words[doubted[slot]] = choices[slot][i].0;
        }
        words
    };
    let searched_mass: f64 = combinations.iter().map(|c| c.0).sum();
    let passing: Vec<&(f64, Vec<usize>)> = combinations
        .iter()
        .filter(|(_, picks)| checksum_ok(&words_of(picks)))
        .collect();
    let mut healing = Healing {
        outcome: Outcome::NoPassing,
        suggestion: None,
        posterior: None,
        passing: passing.len(),
        searched: combinations.len(),
    };
    let Some(&&(best, ref picks)) = passing.first() else {
        return healing;
    };
    // Twelve words carry four checksum bits, twenty-four carry eight.
    let chance = 0.5f64.powi(read.len() as i32 / 3);
    let unsearched = (1.0 - searched_mass).max(0.0);
    let total: f64 = passing.iter().map(|c| c.0).sum::<f64>() + chance * unsearched;
    let posterior = best / total;
    let ratio = passing.get(1).map_or(f64::INFINITY, |c| best / c.0);
    healing.posterior = Some(posterior);
    if posterior < MIN_POSTERIOR || ratio < MIN_RATIO {
        healing.outcome = Outcome::Ambiguous;
        return healing;
    }
    let words = words_of(picks);
    healing.outcome = Outcome::Suggested;
    healing.suggestion = Some(Suggestion {
        words: words.iter().map(|w| w.as_str()).collect(),
        changed: picks
            .iter()
            .enumerate()
            .filter(|&(_, &i)| i != 0)
            .map(|(slot, &i)| Change {
                position: doubted[slot],
                read: read[doubted[slot]].as_str(),
                suggested: choices[slot][i].0.as_str(),
                confidence: choices[slot][i].1 as f32,
            })
            .collect(),
        posterior,
        ratio,
    });
    healing
}

#[cfg(test)]
mod tests {
    use super::*;

    fn alt(word: &'static str, confidence: f32) -> Alternative {
        Alternative { word, confidence }
    }

    /// Eleven `abandon`s and a last word the test chooses.
    fn phrase<'a>(
        last: &'static str,
        check: bool,
        alternatives: &'a [Alternative],
    ) -> Vec<Reading<'a>> {
        let mut words: Vec<Reading> = (0..11)
            .map(|_| Reading {
                word: "abandon",
                confidence: 0.99,
                check: false,
                alternatives: &[],
            })
            .collect();
        words.push(Reading {
            word: last,
            confidence: 0.4,
            check,
            alternatives,
        });
        words
    }

    /// Last words that complete eleven `abandon`s, and one that does not.
    fn passing() -> Vec<&'static str> {
        let abandon = Word::from_bip39("abandon").unwrap();
        (0..2048u16)
            .map(|i| Word::from_index(i).unwrap())
            .filter(|&w| {
                let mut words = vec![abandon; 11];
                words.push(w);
                checksum_ok(&words)
            })
            .map(Word::as_str)
            .collect()
    }

    #[test]
    fn a_doubted_word_heals_to_the_alternative_that_passes() {
        assert!(!passing().contains(&"above"));
        let alternatives = [alt("about", 0.35), alt("absent", 0.01)];
        let healing = heal(&phrase("above", true, &alternatives));
        assert_eq!(healing.outcome, Outcome::Suggested);
        let suggestion = healing.suggestion.unwrap();
        assert_eq!(suggestion.words[11], "about");
        assert_eq!(
            suggestion.changed,
            [Change {
                position: 11,
                read: "above",
                suggested: "about",
                confidence: 0.35
            }]
        );
    }

    #[test]
    fn a_word_the_scanner_did_not_flag_is_never_changed() {
        let alternatives = [alt("about", 0.35)];
        let healing = heal(&phrase("above", false, &alternatives));
        assert_eq!(healing.outcome, Outcome::NotTried);
        assert_eq!(healing.suggestion, None);
    }

    #[test]
    fn a_passing_phrase_is_left_alone() {
        let healing = heal(&phrase("about", true, &[alt("above", 0.5)]));
        assert_eq!(healing.outcome, Outcome::AlreadyPassing);
    }

    #[test]
    fn two_passing_phrases_near_a_tie_are_ambiguous() {
        let pass = passing();
        let (a, b) = (pass[0], pass[1]);
        let alternatives = [alt(a, 0.3), alt(b, 0.25)];
        let healing = heal(&phrase("above", true, &alternatives));
        assert_eq!(healing.outcome, Outcome::Ambiguous);
        assert_eq!(healing.suggestion, None);
        assert_eq!(healing.passing, 2);
    }

    #[test]
    fn nothing_passing_within_the_bounds_is_said_so() {
        let fail: Vec<&str> = ["above", "absent", "absorb"]
            .into_iter()
            .filter(|w| !passing().contains(w))
            .collect();
        let alternatives: Vec<Alternative> = fail[1..].iter().map(|&w| alt(w, 0.2)).collect();
        let healing = heal(&phrase(fail[0], true, &alternatives));
        assert_eq!(healing.outcome, Outcome::NoPassing);
    }

    #[test]
    fn a_phrase_of_no_bip39_length_is_not_tried() {
        let mut words = phrase("above", true, &[]);
        words.pop();
        assert_eq!(heal(&words).outcome, Outcome::NotTried);
    }
}
