//! The window judge: the model reads one short window at a time and returns its best moment with a score.
//! Small prompts that small local models handle, and tight cuts (docs/ARCHITECTURE.md).

use std::collections::HashMap;
use std::io::Write as _;
use std::path::Path;

use futures_util::{StreamExt, stream};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::GIVE_UP_AFTER;
use super::windows::Window;
use crate::cancel::CancelToken;
use crate::criteria::Criteria;
use crate::llm::{JsonRequest, LlmProvider, TokenChoice, complete_checked, context_for};
use crate::senses::Lead;
use crate::{Error, Result};

/// How requests are decoded, as far as it changes verdicts: part of the judge's fingerprint.
const DECODING: &str = "plain";

/// What the model says about one moment of a window. Times and the line are the model's words: grounding
/// checks them against the transcript.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Verdict {
    pub score: u8,
    pub category: String,
    pub title: String,
    pub setup_time: String,
    pub payoff_time: String,
    pub payoff_line: String,
    /// The score the model's probabilities add up to, when the provider gives them: finer than the one digit it
    /// printed, and the same on every rerun. Not part of the reply: read from the alternatives of its tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected: Option<f32>,
}

impl Verdict {
    /// What the schema allows: a score of 1-5 and one of `categories` (the criteria's ids and "none").
    pub fn check(&self, categories: &[&str]) -> std::result::Result<(), String> {
        if !(1..=5).contains(&self.score) {
            return Err(format!("score {} outside 1-5", self.score));
        }
        if !categories.contains(&self.category.as_str()) {
            return Err(format!("category {:?} isn't one of {}", self.category, categories.join(", ")));
        }
        Ok(())
    }
}

/// One line of the judge's log: a window's verdicts, or why it has none.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Judged {
    /// Window start, seconds.
    pub window: f64,
    #[serde(default)]
    pub verdicts: Vec<Verdict>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_tokens: Option<u32>,
    /// Times the request was sent again (a dropped connection, a timeout, a busy API).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub retries: u32,
}

fn is_zero(n: &u32) -> bool {
    *n == 0
}

/// One window judged (or found in the log of an earlier run), as it happens.
pub struct WindowDone<'a> {
    pub index: usize,
    pub total: usize,
    pub window: &'a Window,
    pub judged: &'a Judged,
    /// How long the model took; `None` when the answer came from the log.
    pub millis: Option<u64>,
    /// The context size every request of the run uses.
    pub context_tokens: u32,
}

/// What the model reads at a time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Reads {
    /// A window of this many seconds.
    Window(f64),
    /// A chunk of about this many tokens, each starting `overlap_s` before the one before it ended.
    Chunk { tokens: u32, overlap_s: f64 },
}

pub struct WindowJudge<'a> {
    pub provider: &'a dyn LlmProvider,
    pub model: String,
    pub criteria: &'a Criteria,
    pub reads: Reads,
    pub picks_per_window: u32,
    pub temperature: f32,
    /// Whose lines the windows hold ([`super::Selection::lead`]): the model is told how to read them.
    pub lines: Lead,
    /// Checked before each model call; judged windows stay in the log.
    pub cancel: CancelToken,
}

impl WindowJudge<'_> {
    /// The criteria's system prompt plus the judge's task.
    pub fn system_prompt(&self) -> String {
        let span = match self.reads {
            Reads::Window(s) if s % 60.0 == 0.0 => format!("{}-minute", s / 60.0),
            Reads::Window(s) => format!("{s}-second"),
            Reads::Chunk { .. } => "long".into(),
        };
        let task = if self.picks_per_window <= 1 {
            format!(
                "You are shown one {span} slice of the stream. Pick the single best moment in it and score it. If \
                 nothing in the slice is worth cutting, score it 1 with category \"none\"."
            )
        } else {
            format!(
                "You are shown one {span} slice of the stream. List the {} best distinct moments in it, best \
                 first, and score each on its own (later ones may be weak). Use score 1 and category \"none\" for \
                 filler.",
                self.picks_per_window
            )
        };
        let lines = match self.lines {
            Lead::Said => "",
            Lead::Shown => super::screen::SEEN_ONLY_NOTE,
            Lead::Both => super::screen::SHOWN_NOTE,
        };
        format!("{}\n\n{task}{lines}", self.criteria.system_prompt())
    }

    /// The reply's JSON Schema. Property order is generation order: the score first, the line last.
    pub fn schema(&self) -> Value {
        let mut categories: Vec<&str> = self.criteria.categories.iter().map(|c| c.id.as_str()).collect();
        categories.push("none");
        let verdict = json!({
            "type": "object",
            "properties": {
                "score": { "type": "integer", "enum": [1, 2, 3, 4, 5] },
                "category": { "type": "string", "enum": categories },
                "title": { "type": "string" },
                "setup_time": { "type": "string" },
                "payoff_time": { "type": "string" },
                "payoff_line": { "type": "string" },
            },
            "required": ["score", "category", "title", "setup_time", "payoff_time", "payoff_line"],
            "additionalProperties": false,
        });
        if self.picks_per_window <= 1 {
            return verdict;
        }
        json!({
            "type": "object",
            "properties": { "moments": { "type": "array", "items": verdict } },
            "required": ["moments"],
            "additionalProperties": false,
        })
    }

    pub fn max_output_tokens(&self) -> u32 {
        200 + 250 * self.picks_per_window.max(1)
    }

    /// One context size for the whole run, from its longest prompt: Ollama reloads the model whenever the
    /// size changes.
    pub fn context_tokens(&self, windows: &[Window]) -> u32 {
        let longest = windows.iter().map(|w| w.render().len()).max().unwrap_or(0);
        context_for(self.system_prompt().len() + longest, self.max_output_tokens())
    }

    /// Identifies everything that decides the verdicts (model, prompt, schema, window, temperature), so a log
    /// written for other settings is never reused.
    pub fn fingerprint(&self) -> String {
        let schema = self.schema().to_string();
        // The settings, then a mark for how requests are decoded (penalties sent as none): a log written before
        // holds scores the model's own penalties bent, so it is judged again.
        let settings = match self.reads {
            Reads::Window(s) => format!("{s} {} {} {DECODING}", self.picks_per_window, self.temperature),
            Reads::Chunk { tokens, overlap_s } => {
                format!("chunk {tokens} {overlap_s} {} {} {DECODING}", self.picks_per_window, self.temperature)
            }
        };
        format!("{:016x}", fnv1a(&[&self.model, &self.system_prompt(), &schema, &settings]))
    }

    /// Judges one window. A reply that stays invalid after the retry is recorded as the window's error
    /// rather than failing the run; connection and API errors fail it.
    pub async fn judge(&self, window: &Window, context_tokens: u32) -> Result<Judged> {
        let req = JsonRequest {
            model: self.model.clone(),
            system: self.system_prompt(),
            user: window.render(),
            schema: self.schema(),
            temperature: self.temperature,
            max_output_tokens: self.max_output_tokens(),
            context_tokens: Some(context_tokens),
            probabilities: true,
            images: vec![],
        };
        #[derive(Deserialize)]
        struct Many {
            moments: Vec<Verdict>,
        }
        let n = self.picks_per_window.max(1) as usize;
        let ids: Vec<&str> = self.criteria.categories.iter().map(|c| c.id.as_str()).chain(["none"]).collect();
        let reply = if n == 1 {
            let check = |v: &Verdict| v.check(&ids);
            complete_checked::<Verdict>(self.provider, &req, &check).await.map(|(v, r)| (vec![v], r))
        } else {
            let check = |m: &Many| m.moments.iter().try_for_each(|v| v.check(&ids));
            complete_checked::<Many>(self.provider, &req, &check)
                .await
                .map(|(m, r)| (m.moments.into_iter().take(n).collect(), r))
        };
        let mut judged = Judged {
            window: window.start,
            verdicts: vec![],
            error: None,
            input_tokens: None,
            output_tokens: None,
            retries: 0,
        };
        match reply {
            Ok((mut verdicts, resp)) => {
                for (v, expected) in verdicts.iter_mut().zip(expected_scores(&resp.tokens)) {
                    v.expected = expected;
                }
                (judged.verdicts, judged.input_tokens, judged.output_tokens, judged.retries) =
                    (verdicts, resp.input_tokens, resp.output_tokens, resp.retries);
            }
            Err(e @ Error::InvalidReply { .. }) => judged.error = Some(e.to_string()),
            Err(e) => return Err(e),
        }
        Ok(judged)
    }

    /// Judges every window that has no good entry in the log at `log` yet, appending as it goes (a stopped
    /// run resumes where it stopped; windows that failed are tried again), and returns the entries for all
    /// `windows` in order. `progress` gets (windows done, total).
    pub async fn run<'w>(
        &self,
        windows: &'w [Window],
        log: Option<&Path>,
        on_window: &(dyn Fn(WindowDone<'_>) + Sync),
    ) -> Result<Vec<Judged>> {
        let key = |t: f64| (t * 1000.0).round() as i64;
        let mut done: HashMap<i64, Judged> = HashMap::new();
        let mut file = None;
        if let Some(path) = log {
            let io = |source| Error::Io { path: path.into(), source };
            let existing = match std::fs::read_to_string(path) {
                Ok(s) => s,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
                Err(e) => return Err(io(e)),
            };
            // A line cut short by a crash doesn't parse and is skipped.
            for j in existing.lines().filter_map(|l| serde_json::from_str::<Judged>(l).ok()) {
                if j.error.is_none() {
                    done.insert(key(j.window), j);
                }
            }
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path).map_err(io)?;
            if !existing.is_empty() && !existing.ends_with('\n') {
                f.write_all(b"\n").map_err(io)?;
            }
            file = Some((f, path));
        }
        let context_tokens = self.context_tokens(windows);
        // Whether the judge has answered anything (now or in an earlier run), and the windows it left without an
        // answer until then.
        let (mut answers, mut silent) = (!done.is_empty(), 0);
        let stop = |silent: usize, why: &str| Error::Provider {
            provider: self.provider.config().name.clone(),
            message: format!(
                "{} answered none of the first {silent} windows it was asked about ({why}): it can't judge this \
                 video as it is set up",
                self.model
            ),
        };
        // An API model judges several windows at once, a local one one at a time; either way they're handled in
        // order, so the log, the progress and the result keep window order. The first window to judge goes alone:
        // it writes the prompt cache the others then read.
        let first = windows.iter().position(|w| !done.contains_key(&key(w.start))).map_or(windows.len(), |i| i + 1);
        let judge = |w: &'w Window, cached: Option<Judged>| async move {
            match cached {
                Some(j) => Ok((j, None)),
                None => {
                    self.cancel.check()?;
                    let started = std::time::Instant::now();
                    let j = self.judge(w, context_tokens).await?;
                    Ok::<_, Error>((j, Some(started.elapsed().as_millis() as u64)))
                }
            }
        };
        let mut head: Vec<_> = windows.iter().map(|w| judge(w, done.remove(&key(w.start)))).collect();
        let tail = head.split_off(first);
        let at_once = self.provider.concurrency().max(1);
        let mut results = stream::iter(head).buffered(1).chain(stream::iter(tail).buffered(at_once));
        let mut out = Vec::with_capacity(windows.len());
        let mut i = 0;
        while let Some(result) = results.next().await {
            let (judged, millis) = result?;
            let w = &windows[i];
            if millis.is_some()
                && let Some((f, path)) = &mut file
            {
                let line = serde_json::to_string(&judged)? + "\n";
                f.write_all(line.as_bytes()).map_err(|source| Error::Io { path: (*path).into(), source })?;
            }
            on_window(WindowDone {
                index: i,
                total: windows.len(),
                window: w,
                judged: &judged,
                millis,
                context_tokens,
            });
            // Deciding is what a run is for: a judge that answers nothing stops it (fold 18).
            match &judged.error {
                None => answers = true,
                Some(why) => {
                    silent += 1;
                    if !answers && silent >= GIVE_UP_AFTER {
                        return Err(stop(silent, why));
                    }
                }
            }
            out.push(judged);
            i += 1;
        }
        if let (false, Some(why)) = (answers, out.last().and_then(|j| j.error.as_deref())) {
            return Err(stop(silent, why));
        }
        Ok(out)
    }
}

/// The score the model's probabilities add up to at each `"score": <digit>` of a reply, in the order written:
/// over the scores 1-5 among the alternatives it weighed at the digit, each times its share of their probability.
/// `None` where it weighed no such digit (or gave no alternatives).
pub fn expected_scores(tokens: &[TokenChoice]) -> Vec<Option<f32>> {
    const KEY: &str = "\"score\"";
    let text: String = tokens.iter().map(|t| t.token.as_str()).collect();
    let starts: Vec<usize> = tokens
        .iter()
        .scan(0, |at, t| {
            let start = *at;
            *at += t.token.len();
            Some(start)
        })
        .collect();
    let (mut out, mut from) = (vec![], 0);
    while let Some(found) = text[from..].find(KEY) {
        from += found + KEY.len();
        let rest = &text[from..];
        let Some(offset) = rest.find(|c: char| !(c.is_whitespace() || c == ':')) else { break };
        if !rest[offset..].starts_with(|c: char| c.is_ascii_digit()) {
            continue;
        }
        // The token holding the digit, and the scores among what was weighed there.
        let token = &tokens[starts.partition_point(|&s| s <= from + offset) - 1];
        let mut weights = [0f32; 6];
        for (alternative, logprob) in &token.alternatives {
            if let Ok(score @ 1..=5) = alternative.trim().parse::<usize>() {
                weights[score] += logprob.exp();
            }
        }
        let total: f32 = weights.iter().sum();
        let expected = (1..=5).map(|score| score as f32 * weights[score]).sum::<f32>() / total;
        out.push((total > 0.0).then_some(expected));
    }
    out
}

/// A model's name as part of a file name.
pub(super) fn file_safe(model: &str) -> String {
    model.chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' { c } else { '_' }).collect()
}

/// FNV-1a over the parts (each followed by a 0 byte): stable across Rust versions, unlike `DefaultHasher`.
pub(super) fn fnv1a(parts: &[&str]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in parts.iter().flat_map(|p| p.bytes().chain(std::iter::once(0))) {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A token with what was weighed at its place, given here as probabilities.
    fn token(text: &str, weighed: &[(&str, f32)]) -> TokenChoice {
        let alternatives = weighed.iter().map(|(t, p)| (t.to_string(), p.ln())).collect();
        TokenChoice { token: text.into(), alternatives }
    }

    #[test]
    fn the_expected_score_is_read_at_each_score_digit() {
        let reply = [
            token("{\n", &[]),
            token("  \"score", &[]),
            token("\":", &[]),
            token(" ", &[]),
            token("5", &[("5", 0.6), ("1", 0.3), (" 4", 0.05), ("none", 0.05)]),
            // The word in a title is not the field.
            token(",\n  \"title\": \"a \\\"score\\\": 3 in words\"", &[("3", 1.0)]),
            token("}", &[]),
        ];
        let expected = expected_scores(&reply);
        // (5 x 0.6 + 1 x 0.3 + 4 x 0.05) over the 0.95 the scores hold together.
        assert_eq!(expected.len(), 1);
        assert!((expected[0].unwrap() - 3.684).abs() < 0.001, "{expected:?}");
        // Two verdicts in one reply; no score was weighed at the second's digit.
        let two = [
            token("[{\"score\": ", &[]),
            token("4", &[("4", 1.0)]),
            token("}, {\"score\":", &[]),
            token("2", &[("two", 1.0)]),
            token("}]", &[]),
        ];
        assert_eq!(expected_scores(&two), [Some(4.0), None]);
        assert!(expected_scores(&[]).is_empty());
    }
}
