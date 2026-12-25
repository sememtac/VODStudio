//! A second look at a candidate: the judge's pick read again on its own, with the text around its line and the
//! moments kept before it (docs/ARCHITECTURE.md).

use std::collections::HashMap;
use std::io::Write as _;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::GIVE_UP_AFTER;
use super::Pick;
use super::judge::{file_safe, fnv1a};
use super::screen::{SEEN_ONLY_NOTE, SHOWN_NOTE, Screen};
use super::windows::{Line, stamp};
use crate::cancel::CancelToken;
use crate::criteria::Criteria;
use crate::llm::{JsonRequest, LlmProvider, complete_checked, context_for};
use crate::senses::Lead;
use crate::{Error, Result};

/// Seconds of transcript the second look reads before and after the picked line.
const BEFORE_S: f64 = 75.0;
const AFTER_S: f64 = 45.0;
/// How many of the moments kept before a candidate are listed for it: a line judged alone cannot know what was
/// already picked.
const EARLIER: usize = 5;
const MAX_OUTPUT_TOKENS: u32 = 300;

/// Whether picks get a second look, set in a profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
#[serde(default)]
pub struct CheckOptions {
    /// Each candidate is judged again on its own before it is kept ([`Check`]).
    pub on: bool,
    /// The second look also reads what was on screen around the line, described by a model that reads pictures
    /// ([`super::Describer`]). Part of the second look: nothing without `on`.
    pub screen: bool,
}

/// What the model says of a candidate on the second look, in the order it is asked to say it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Checked {
    /// One sentence: what is going on in the video at the picked line.
    pub what_happens: String,
    /// The id of the profile's Skip item that applies (`S1`, `S2`, ...), or "none".
    pub skip: String,
    /// The category that fits, or "none".
    pub category: String,
    pub score: u8,
}

impl Checked {
    /// Whether the candidate stays a highlight after this second look. The two looks have to agree: a candidate is
    /// set aside for review when what the second look finds does not match what the first pass said it was (it
    /// leaves the montage and stays in the lists, with [`Checked::doubt`] beside it). That covers a pick
    /// that drifted from its line, what was on screen not fitting what was said, and commentary or sounds the
    /// first pass misread. In what the model answers, a mismatch is a Skip item named, another category than the
    /// first pass gave (`first_category`) or none, or a score under the profile's minimum.
    pub fn keeps(&self, first_category: &str, min_score: u8) -> bool {
        self.skip == "none" && self.category == first_category && self.score >= min_score
    }

    /// Why the two looks disagree, for whoever reads the moment list: the Skip item named, the other category or
    /// the score, then what the second look says is going on.
    pub fn doubt(&self, first_category: &str, min_score: u8, criteria: &Criteria) -> String {
        let why = match criteria.skip_ids().iter().position(|id| *id == self.skip) {
            Some(i) => format!("Skip: {}", criteria.exclude[i]),
            None if self.category != first_category => format!("second look: {}, not {first_category}", self.category),
            None => format!("second look: score {}, under {min_score}", self.score),
        };
        format!("{why}. {}", self.what_happens.trim())
    }
}

/// One line of the check's log.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Logged {
    /// Start of the picked line, seconds.
    at: f64,
    /// A hash of what the model was given: a second look is reused only for the same text.
    text: String,
    checked: Checked,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    input_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    output_tokens: Option<u32>,
}

/// A candidate's second look (asked now, or found in the log), as it happens.
pub struct CheckDone<'a> {
    pub index: usize,
    pub total: usize,
    pub pick: &'a Pick,
    pub checked: &'a Checked,
    pub kept: bool,
    /// How long the model took; `None` when the answer came from the log or from the same line just checked.
    pub millis: Option<u64>,
}

/// What a run of the check did.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CheckTotals {
    /// Candidates given a second look.
    pub checked: usize,
    /// Those the two looks disagreed on: set aside for review.
    pub doubted: usize,
    /// Candidates whose second look got no usable answer: they stay as first judged.
    pub unanswered: usize,
    pub input_tokens: u64,
    pub output_tokens: u64,
}

/// The second look: each candidate judged again on its own by the model that picked it.
pub struct Check<'a> {
    pub provider: &'a dyn LlmProvider,
    pub model: String,
    pub criteria: &'a Criteria,
    pub min_score: u8,
    /// What was on screen around the candidates' lines, when a describer looked (else empty).
    pub screen: &'a Screen,
    /// Whose lines the second look is given: what was said, what was shown, or both as one timeline.
    pub lines: Lead,
    /// Checked before each model call; answers already given stay in the log.
    pub cancel: CancelToken,
}

impl Check<'_> {
    /// The criteria's check prompt, saying how to read the lines about the screen when there are some.
    fn system_prompt(&self) -> String {
        let prompt = self.criteria.check_prompt();
        match (self.lines, self.screen.is_empty()) {
            (Lead::Shown, _) => prompt + SEEN_ONLY_NOTE,
            (Lead::Both, _) | (Lead::Said, false) => prompt + SHOWN_NOTE,
            (Lead::Said, true) => prompt,
        }
    }

    /// The reply's JSON Schema. Property order is generation order: what is going on first, the score last.
    pub fn schema(&self) -> Value {
        let mut skips = vec!["none".to_string()];
        skips.extend(self.criteria.skip_ids());
        let mut categories: Vec<&str> = self.criteria.categories.iter().map(|c| c.id.as_str()).collect();
        categories.push("none");
        json!({
            "type": "object",
            "properties": {
                "what_happens": { "type": "string" },
                "skip": { "type": "string", "enum": skips },
                "category": { "type": "string", "enum": categories },
                "score": { "type": "integer", "enum": [1, 2, 3, 4, 5] },
            },
            "required": ["what_happens", "skip", "category", "score"],
            "additionalProperties": false,
        })
    }

    /// File name of the check's resumable log for these settings.
    pub fn log_name(&self) -> String {
        let print = fnv1a(&[&self.model, &self.system_prompt(), &self.schema().to_string(), "greedy plain"]);
        format!("check-{}-{}.jsonl", file_safe(&self.model), &format!("{print:016x}")[..8])
    }

    /// Gives every pick a second look, in the order of the video, and returns them all: the ones both looks agree
    /// on with the check's score, the others with their [`Pick::doubt`]; and what it did. `lines` are the
    /// transcript's; answers go to the log at `log` as they come, so a stopped run resumes. A reply that stays
    /// invalid after the retry leaves its candidate as first judged; a second look that has answered nothing by
    /// the first few candidates stops the run, as a judge that answers nothing does.
    pub async fn run(
        &self,
        mut picks: Vec<Pick>,
        lines: &[Line],
        log: Option<&Path>,
        on_check: &(dyn Fn(CheckDone<'_>) + Sync),
    ) -> Result<(Vec<Pick>, CheckTotals)> {
        picks.sort_by(|a, b| a.quote_span.start.total_cmp(&b.quote_span.start));
        let (system, schema, skips) = (self.system_prompt(), self.schema(), self.criteria.skip_ids());
        let shown = |at: &Line| self.screen.around(at.t);
        let valid = |c: &Checked| {
            if !(1..=5).contains(&c.score) {
                return Err(format!("score {} outside 1-5", c.score));
            }
            if c.skip != "none" && !skips.contains(&c.skip) {
                return Err(format!("skip {:?} isn't none or one of {}", c.skip, skips.join(", ")));
            }
            if c.category != "none" && !self.criteria.categories.iter().any(|k| k.id == c.category) {
                return Err(format!("category {:?} isn't one of the criteria's", c.category));
            }
            Ok(())
        };

        let key = |at: f64, text: &str| ((at * 1000.0).round() as i64, format!("{:016x}", fnv1a(&[text])));
        let mut done: HashMap<(i64, String), Logged> = HashMap::new();
        let mut file = None;
        if let Some(path) = log {
            let io = |source| Error::Io { path: path.into(), source };
            let existing = match std::fs::read_to_string(path) {
                Ok(s) => s,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
                Err(e) => return Err(io(e)),
            };
            for l in existing.lines().filter_map(|l| serde_json::from_str::<Logged>(l).ok()) {
                done.insert(((l.at * 1000.0).round() as i64, l.text.clone()), l);
            }
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path).map_err(io)?;
            if !existing.is_empty() && !existing.ends_with('\n') {
                f.write_all(b"\n").map_err(io)?;
            }
            file = Some((f, path));
        }
        // One context size for every request (Ollama reloads the model when it changes): room for the longest
        // stretch any candidate reads, and for the list of earlier picks.
        let longest = picks
            .iter()
            .filter_map(|p| marked(lines, p))
            .map(|at| around(lines, at, shown(at)).len())
            .max()
            .unwrap_or(0);
        let context_tokens = context_for(system.len() + longest + EARLIER * 200, MAX_OUTPUT_TOKENS);

        let total = picks.len();
        let (mut out, mut totals) = (Vec::with_capacity(total), CheckTotals::default());
        // Whether the second look has answered anything, now or in an earlier run; and what it said last when it
        // gave no usable answer.
        let mut answers = !done.is_empty();
        let mut unanswered: Option<(String, String)> = None;
        let stop = |n: usize, (provider, why): (String, String)| Error::Provider {
            provider,
            message: format!(
                "{} answered none of the first {n} second looks ({why}): turn the second look off, or pick another \
                 model",
                self.model
            ),
        };
        // (line start, line, category) of the moments kept so far; and the line looked at last, with its answer:
        // two windows often pick the same line.
        let mut kept: Vec<(f64, String, String)> = vec![];
        let mut last: Option<(f64, String, Checked)> = None;
        for (index, mut pick) in picks.into_iter().enumerate() {
            let Some(at) = marked(lines, &pick) else {
                out.push(pick);
                continue;
            };
            let same_line = last
                .as_ref()
                .filter(|(t, text, _)| (t - at.t).abs() < 0.5 && *text == at.text)
                .map(|(.., c)| c.clone());
            let (checked, millis) = match same_line {
                Some(c) => (c, None),
                None => {
                    let mut text = around(lines, at, shown(at));
                    let earlier: Vec<_> = kept.iter().filter(|(t, ..)| *t < at.t - 1.0).collect();
                    if !earlier.is_empty() {
                        let from = earlier.len().saturating_sub(EARLIER);
                        let listed: String = earlier[from..]
                            .iter()
                            .map(|(t, line, cat)| format!("[{}] {line} ({cat})\n", stamp(*t)))
                            .collect();
                        text = format!("Picked earlier in this video:\n{listed}\nNow check the marked line:\n{text}");
                    }
                    let k = key(at.t, &text);
                    match done.get(&k) {
                        Some(l) => (l.checked.clone(), None),
                        None => {
                            self.cancel.check()?;
                            let req = JsonRequest {
                                model: self.model.clone(),
                                system: system.clone(),
                                user: text,
                                schema: schema.clone(),
                                // Greedy: a yes-or-no look gains nothing from sampling, and says the same twice.
                                temperature: 0.0,
                                max_output_tokens: MAX_OUTPUT_TOKENS,
                                context_tokens: Some(context_tokens),
                                probabilities: false,
                                images: vec![],
                            };
                            let started = std::time::Instant::now();
                            let (c, resp) = match complete_checked::<Checked>(self.provider, &req, &valid).await {
                                Ok(reply) => reply,
                                Err(Error::InvalidReply { provider, message }) => {
                                    totals.unanswered += 1;
                                    if !answers && totals.unanswered >= GIVE_UP_AFTER {
                                        return Err(stop(totals.unanswered, (provider, message)));
                                    }
                                    unanswered = Some((provider, message));
                                    out.push(pick);
                                    continue;
                                }
                                Err(e) => return Err(e),
                            };
                            answers = true;
                            totals.input_tokens += u64::from(resp.input_tokens.unwrap_or(0));
                            totals.output_tokens += u64::from(resp.output_tokens.unwrap_or(0));
                            let logged = Logged {
                                at: at.t,
                                text: k.1.clone(),
                                checked: c.clone(),
                                input_tokens: resp.input_tokens,
                                output_tokens: resp.output_tokens,
                            };
                            if let Some((f, path)) = &mut file {
                                let line = serde_json::to_string(&logged)? + "\n";
                                f.write_all(line.as_bytes())
                                    .map_err(|source| Error::Io { path: (*path).into(), source })?;
                            }
                            done.insert(k, logged);
                            (c, Some(started.elapsed().as_millis() as u64))
                        }
                    }
                }
            };
            totals.checked += 1;
            let keep = checked.keeps(&pick.category, self.min_score);
            on_check(CheckDone { index, total, pick: &pick, checked: &checked, kept: keep, millis });
            if keep {
                pick.score = checked.score;
                if kept.last().is_none_or(|(t, ..)| (t - at.t).abs() >= 0.5) {
                    kept.push((at.t, at.text.clone(), pick.category.clone()));
                }
            } else {
                pick.doubt = Some(checked.doubt(&pick.category, self.min_score, self.criteria));
                totals.doubted += 1;
            }
            out.push(pick);
            last = Some((at.t, at.text.clone(), checked));
        }
        // Deciding is what a run is for: a second look that answered nothing stops it, however few it was asked.
        if let (false, Some(why)) = (answers, unanswered) {
            return Err(stop(totals.unanswered, why));
        }
        Ok((out, totals))
    }
}

/// The line a pick's quote starts in: the nearest one at or before it that holds the quote's first words (a line
/// said and a line shown can start together, and the pick is of one of them), else the nearest.
pub(super) fn marked<'a>(lines: &'a [Line], pick: &Pick) -> Option<&'a Line> {
    let before = &lines[..lines.partition_point(|l| l.t <= pick.quote_span.start + 0.05)];
    let opening = pick.quote.split_whitespace().take(3).collect::<Vec<_>>().join(" ");
    before.iter().rev().take(8).find(|l| !opening.is_empty() && l.text.contains(&opening)).or(before.last())
}

/// The transcript around the picked line as the model reads it, that line marked with `>>`, with what was on
/// screen (`shown`: time and description) between the lines said, each after what was said at its time.
fn around(lines: &[Line], at: &Line, shown: &[(f64, String)]) -> String {
    let mut rows: Vec<(f64, u8, String)> = lines
        .iter()
        .filter(|l| (at.t - BEFORE_S..=at.t + AFTER_S).contains(&l.t))
        .map(|l| {
            let mark = if std::ptr::eq(l, at) { ">> " } else { "" };
            (l.t, 0, format!("{mark}[{}] {}{}\n", stamp(l.t), if l.loud { "!" } else { "" }, l.text))
        })
        .collect();
    rows.extend(
        shown
            .iter()
            .filter(|(_, s)| !s.is_empty())
            .map(|(t, s)| (*t, 1, format!("[{}] {}\n", stamp(*t), super::screen::shown(s)))),
    );
    rows.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    rows.into_iter().map(|row| row.2).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_two_looks_have_to_agree() {
        let second = |skip: &str, category: &str, score| Checked {
            what_happens: String::new(),
            skip: skip.into(),
            category: category.into(),
            score,
        };
        assert!(second("none", "hype", 4).keeps("hype", 4));
        // A Skip item, another category, no category, a score under the minimum: each is a mismatch.
        assert!(!second("S2", "hype", 5).keeps("hype", 4));
        assert!(!second("none", "funny", 5).keeps("hype", 4));
        assert!(!second("none", "none", 5).keeps("hype", 4));
        assert!(!second("none", "hype", 3).keeps("hype", 4));
        // What the list says of each.
        let criteria = crate::profile::Profile::default().criteria;
        let said = |c: Checked| c.doubt("hype", 4, &criteria);
        assert_eq!(said(second("S2", "hype", 5)), format!("Skip: {}. ", criteria.exclude[1]));
        assert_eq!(said(second("none", "funny", 5)), "second look: funny, not hype. ");
        assert_eq!(said(second("none", "hype", 3)), "second look: score 3, under 4. ");
    }

    #[test]
    fn the_line_is_marked_in_what_surrounds_it() {
        let lines: Vec<Line> =
            (0..30).map(|i| Line { t: 10.0 * i as f64, text: format!("line {i}"), loud: i == 12 }).collect();
        let at = &lines[12];
        let text = around(&lines, at, &[]);
        // 75 s before to 45 s after: lines 5 to 16.
        assert!(text.starts_with("[0:00:50] line 5\n") && text.ends_with("[0:02:40] line 16\n"), "{text}");
        assert!(text.contains("\n>> [0:02:00] !line 12\n"));
        assert_eq!(text.matches(">> ").count(), 1);
        // What was on screen reads after what was said at its time; an empty description is no line.
        let shown = [(116.0, "a wide shot".to_string()), (120.0, "a close-up".to_string()), (124.0, String::new())];
        let text = around(&lines, at, &shown);
        assert!(
            text.contains("[0:01:50] line 11\n[0:01:56] (on screen: a wide shot)\n>> [0:02:00] !line 12\n"),
            "{text}"
        );
        assert!(text.contains(">> [0:02:00] !line 12\n[0:02:00] (on screen: a close-up)\n[0:02:10] line 13\n"));
        assert_eq!(text.matches("on screen:").count(), 2);
    }
}
