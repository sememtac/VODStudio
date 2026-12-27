//! Selection: a model judges the transcript against the user's criteria; the engine grounds what it picked in
//! the transcript, ranks it and trims it into moments (docs/ARCHITECTURE.md, Pipeline).

mod check;
mod ground;
mod judge;
mod rank;
mod screen;
mod trim;
mod windows;

use std::path::Path;

use serde::{Deserialize, Serialize};

pub use check::{Check, CheckDone, CheckOptions, CheckTotals, Checked};
pub use ground::{Located, WordIndex, normalise};
pub use judge::{Judged, Reads, Verdict, WindowDone, WindowJudge};
pub use rank::{RankOptions, passes, rank};
pub use screen::{
    DescribeDone, DescribeTotals, Describer, FRAME_HEIGHT, FRAMES, LOOK_EVERY_S, Screen, ScreenSource, Seeing,
    WATCH_EVERY_S, can_see, merged, watch_times,
};
pub use trim::{Lengths, TrimRules, trim};
pub use windows::{LOUD_Z, Line, Window, chunks, lines, parse_stamp, stamp, windows};

use crate::Result;
use crate::cancel::CancelToken;
use crate::criteria::Criteria;
use crate::llm::{LlmProvider, ModelRef};
use crate::media::FrameRate;
use crate::moments::{Moment, ReviewState, Span};
use crate::pipeline::SelectionStrategy;
use crate::senses::{Lead, Lost};
use crate::signals::{Envelope, Loudness};
use crate::transcript::Transcript;

/// Requests in a row, from the first one asked, that a model may leave without a usable answer before it is taken
/// not to work. What follows is the layer's (docs/ARCHITECTURE.md, fold 18): a sense is lost and the run goes on,
/// the deciding model stops the run.
const GIVE_UP_AFTER: usize = 3;

/// A verdict whose payoff line was found in the window's words.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pick {
    /// Start of the window it came from.
    pub window: f64,
    pub score: u8,
    /// The verdict's expected score ([`Verdict::expected`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected: Option<f32>,
    /// Why a second look disagreed with the pick ([`Checked::doubt`]): it is then for review, not a highlight.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doubt: Option<String>,
    pub category: String,
    pub title: String,
    /// The payoff line as the model wrote it.
    pub payoff_line: String,
    /// The transcript's words where it was found.
    pub quote: String,
    /// Their timing: the only source of a moment's times.
    pub quote_span: Span,
    /// Where the setup line the judge named starts, when it is one of the window's lines before the payoff (the
    /// transcript's time; the model's stamp only picks the line): the cut starts there when that is earlier than
    /// the lead-in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub setup_at: Option<f64>,
    /// That line (empty when there is none).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub setup: String,
    /// How closely the model's line matched, 0-1.
    pub ratio: f32,
    /// In a highlight category (see [`Criteria::is_highlight`]).
    pub highlight: bool,
}

/// A model's title without a leading article: "The Impossible Split" becomes "Impossible Split".
pub fn tidy_title(title: &str) -> String {
    let t = title.trim();
    for article in ["the ", "a ", "an "] {
        let starts = t.get(..article.len()).is_some_and(|head| head.eq_ignore_ascii_case(article));
        let rest = t.get(article.len()..).map(str::trim_start).unwrap_or_default();
        if starts && !rest.is_empty() {
            let mut chars = rest.chars();
            return chars.next().map(|c| c.to_uppercase().chain(chars).collect()).unwrap_or_default();
        }
    }
    t.to_string()
}

/// A verdict whose payoff line wasn't found in the words its window showed: dropped.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct Ungrounded {
    pub window: f64,
    pub score: u8,
    pub category: String,
    pub payoff_line: String,
}

/// The window's line the judge named as the setup, by its stamp (a window shows whole-second stamps), when it starts
/// before the payoff's first word. Its start is the transcript's; the model's stamp only picks the line.
fn setup_line<'w>(w: &'w Window, stamp: &str, payoff_start: f64) -> Option<&'w Line> {
    let t = parse_stamp(stamp)?;
    let off = |l: &Line| (l.t.round() - t).abs();
    w.lines.iter().filter(|l| l.t < payoff_start && off(l) <= 1.0).min_by(|a, b| off(a).total_cmp(&off(b)))
}

/// Grounds the verdicts that reach `min_score` (and aren't filler): each payoff line is looked up in the words
/// of the window it came from (`judged` and `windows` in the same order), and the setup line it names among the
/// window's lines; verdicts whose payoff isn't found are dropped and returned second.
pub fn ground_verdicts(
    judged: &[Judged],
    windows: &[Window],
    index: &WordIndex,
    min_score: u8,
) -> (Vec<Pick>, Vec<Ungrounded>) {
    let (mut picks, mut dropped) = (vec![], vec![]);
    for (j, w) in judged.iter().zip(windows) {
        for v in j.verdicts.iter().filter(|v| passes(v.score, v.expected, min_score) && v.category != "none") {
            let hint = parse_stamp(&v.payoff_time)
                .filter(|t| (w.start - 5.0..=w.end + 5.0).contains(t))
                .unwrap_or((w.start + w.end) / 2.0);
            if let Some(at) = index.locate(&v.payoff_line, index.tokens_of(&w.segments), hint) {
                let setup = setup_line(w, &v.setup_time, at.span.start);
                picks.push(Pick {
                    window: w.start,
                    score: v.score,
                    expected: v.expected,
                    doubt: None,
                    category: v.category.clone(),
                    title: tidy_title(&v.title),
                    payoff_line: v.payoff_line.clone(),
                    quote: at.text,
                    quote_span: at.span,
                    setup_at: setup.map(|l| l.t),
                    setup: setup.map(|l| l.text.clone()).unwrap_or_default(),
                    ratio: at.ratio,
                    highlight: true,
                });
            } else {
                dropped.push(Ungrounded {
                    window: w.start,
                    score: v.score,
                    category: v.category.clone(),
                    payoff_line: v.payoff_line.clone(),
                });
            }
        }
    }
    (picks, dropped)
}

/// Trims ranked picks into numbered moments, each as long as `lengths` allow.
pub fn to_moments(
    ranked: &[Pick],
    rules: &TrimRules,
    lengths: Lengths,
    media: MediaSignals<'_>,
    found_by: &ModelRef,
) -> Vec<Moment> {
    ranked
        .iter()
        .enumerate()
        .map(|(i, p)| Moment {
            rank: i as u32 + 1,
            title: p.title.clone(),
            category: p.category.clone(),
            pieces: vec![trim(
                p.quote_span,
                p.setup_at,
                rules,
                lengths,
                media.envelope,
                media.frame_rate,
                Span { start: media.start_s, end: media.duration_s },
            )],
            quote: p.quote.clone(),
            quote_span: Some(p.quote_span),
            setup: p.setup.clone(),
            payoff: p.payoff_line.clone(),
            score: p.score,
            expected: p.expected,
            doubt: p.doubt.clone(),
            highlight: p.highlight,
            found_by: found_by.clone(),
            review: ReviewState::Unreviewed,
        })
        .collect()
}

/// What selection reads from the media; everything is optional (`duration_s` 0 = unknown).
#[derive(Debug, Clone, Copy, Default)]
pub struct MediaSignals<'a> {
    /// Marks loud lines for the model, and weights ranking when the criteria ask.
    pub loudness: Option<&'a Loudness>,
    /// Snaps cuts into gaps between words.
    pub envelope: Option<&'a Envelope>,
    /// Quantises cuts to frames.
    pub frame_rate: Option<FrameRate>,
    pub duration_s: f64,
    /// Where cuts may start: 0, or the start of the segment a run covers (`duration_s` is then its end).
    pub start_s: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct SelectionReport {
    pub windows: usize,
    /// Windows whose reply stayed invalid after the retry.
    pub failed_windows: usize,
    pub verdicts: usize,
    /// Verdicts at or above the minimum score, before grounding.
    pub candidates: usize,
    /// Candidates whose payoff line was found in the transcript.
    pub grounded: usize,
    /// Candidates given a second look ([`CheckOptions`]), and how many of them it set aside for review.
    #[serde(default)]
    pub checked: usize,
    #[serde(default)]
    pub check_doubted: usize,
    /// Candidates whose second look got no usable answer: kept as first judged.
    #[serde(default)]
    pub check_unanswered: usize,
    /// Candidate lines the second look read with what was on screen around them.
    #[serde(default)]
    pub described: usize,
    /// Lines of what was shown over the whole video that the deciding model could read (a watch: [`Lead`]).
    #[serde(default)]
    pub watched: usize,
    /// After dedupe.
    pub moments: usize,
    /// Tokens the run's answers took, whenever each was asked for: the first pass, the second looks and the frames
    /// described (around picks, and over the whole video when it was watched).
    pub input_tokens: u64,
    pub output_tokens: u64,
    /// The context size every request used.
    #[serde(default)]
    pub context_tokens: u32,
    /// Verdicts dropped because their payoff line wasn't in the transcript.
    #[serde(default)]
    pub ungrounded: Vec<Ungrounded>,
}

/// One selection run: criteria, model and strategy in, ranked and trimmed moments out.
pub struct Selection<'a> {
    pub criteria: &'a Criteria,
    pub provider: &'a dyn LlmProvider,
    pub model: ModelRef,
    pub strategy: SelectionStrategy,
    pub rank: RankOptions,
    /// Whether each candidate gets a second look before ranking.
    pub check: CheckOptions,
    /// The video's frames and the model that reads them, for a second look that reads the screen
    /// ([`CheckOptions::screen`]); none: the second look reads the transcript alone.
    pub screen: Option<ScreenSource<'a>>,
    /// Which sense's lines the first pass reads; what was shown needs `shown`, and without it what was said leads.
    pub lead: Lead,
    /// What was shown over the whole video, as lines ([`Screen::transcript`]), when it was watched. The second
    /// look reads it with what was said, whoever led.
    pub shown: Option<&'a Transcript>,
    /// What the describer is asked about a frame ([`Seeing::instruction`]); blank: the built-in instruction.
    pub instruction: &'a str,
    pub trim: TrimRules,
    pub temperature: f32,
    pub cancel: CancelToken,
}

impl Selection<'_> {
    fn judge(&self) -> Result<WindowJudge<'_>> {
        let (reads, picks_per_window) = match self.strategy {
            SelectionStrategy::WindowJudge { window_s, picks_per_window, .. } => {
                (Reads::Window(window_s), picks_per_window)
            }
            SelectionStrategy::ChunkReader { chunk_tokens, overlap_s, shortlist } => {
                (Reads::Chunk { tokens: chunk_tokens, overlap_s }, shortlist)
            }
        };
        Ok(WindowJudge {
            provider: self.provider,
            model: self.model.model.clone(),
            criteria: self.criteria,
            reads,
            picks_per_window,
            temperature: self.temperature,
            lines: self.first_reads(),
            cancel: self.cancel.clone(),
        })
    }

    /// Whose lines the first pass reads: the lead's, as far as there is something shown to read.
    fn first_reads(&self) -> Lead {
        if self.shown.is_some() { self.lead } else { Lead::Said }
    }

    /// File name of the judge's resumable log for these settings (model and a fingerprint of the rest).
    pub fn log_name(&self) -> Result<String> {
        let judge = self.judge()?;
        Ok(format!("judge-{}-{}.jsonl", judge::file_safe(&self.model.model), &judge.fingerprint()[..8]))
    }

    /// Judges the transcript (resuming from the log in `work_dir` when there is one), then grounds, ranks and
    /// trims. `progress` gets (windows judged, total).
    pub async fn run(
        &self,
        transcript: &Transcript,
        media: MediaSignals<'_>,
        work_dir: Option<&Path>,
        on_window: &(dyn Fn(WindowDone<'_>) + Sync),
    ) -> Result<(Vec<Moment>, SelectionReport)> {
        let (moments, report, _) = self.run_with(transcript, media, work_dir, on_window, &|_| (), &|_| ()).await?;
        Ok((moments, report))
    }

    /// [`Selection::run`], also told of each candidate's second look as it happens (when the check is on), and
    /// before the second looks of each line whose frames were described (when it reads the screen). With the
    /// moments comes what seeing lost on the way: a sense's failure is not the selection's (fold 18).
    pub async fn run_with(
        &self,
        transcript: &Transcript,
        media: MediaSignals<'_>,
        work_dir: Option<&Path>,
        on_window: &(dyn Fn(WindowDone<'_>) + Sync),
        on_check: &(dyn Fn(CheckDone<'_>) + Sync),
        on_seen: &(dyn Fn(DescribeDone<'_>) + Sync),
    ) -> Result<(Vec<Moment>, SelectionReport, Vec<Lost>)> {
        let describer = self.screen.as_ref().filter(|_| self.check.on && self.check.screen).map(|source| Describer {
            source,
            criteria: self.criteria,
            instruction: self.instruction,
            every_s: LOOK_EVERY_S,
            cancel: self.cancel.clone(),
        });
        let mut lost = vec![];
        // The first pass reads the leading sense's lines; a second look reads all that was perceived.
        let said = transcript;
        let both = self.shown.map(|shown| merged(said, shown));
        let transcript = match (self.first_reads(), self.shown, &both) {
            (Lead::Shown, Some(shown), _) => shown,
            (Lead::Both, _, Some(both)) => both,
            _ => said,
        };
        let (perceived, perceived_lines) = match &both {
            Some(both) if said.segments.is_empty() => (both, Lead::Shown),
            Some(both) => (both, Lead::Both),
            None => (said, Lead::Said),
        };
        let judge = self.judge()?;
        let ws = match self.strategy {
            SelectionStrategy::WindowJudge { window_s, hop_s, .. } => {
                windows(transcript, window_s, hop_s, media.loudness)
            }
            SelectionStrategy::ChunkReader { chunk_tokens, overlap_s, .. } => {
                chunks(transcript, chunk_tokens, overlap_s, media.loudness)
            }
        };
        let log = work_dir.map(|d| self.log_name().map(|name| d.join(name))).transpose()?;
        let judged = judge.run(&ws, log.as_deref(), on_window).await?;

        let index = WordIndex::new(transcript);
        let (picks, ungrounded) = ground_verdicts(&judged, &ws, &index, self.rank.min_score);
        let grounded = picks.len();
        let (mut screen, mut seen) = (Screen::default(), DescribeTotals::default());
        let (mut picks, checks) = if self.check.on {
            let said = lines(perceived, media.loudness);
            // What was on screen, described for every candidate before the first second look: a model of its own
            // for the pictures and the language model are then each loaded once.
            if let Some(describer) = &describer {
                let mut ats: Vec<f64> = picks.iter().filter_map(|p| check::marked(&said, p)).map(|l| l.t).collect();
                ats.sort_by(f64::total_cmp);
                ats.dedup();
                let log = work_dir.map(|d| d.join(describer.log_name()));
                (screen, seen) = describer.run(&ats, log.as_deref(), on_seen).await?;
                lost.extend(seen.lost(ats.len()));
            }
            let check = Check {
                provider: self.provider,
                model: self.model.model.clone(),
                criteria: self.criteria,
                min_score: self.rank.min_score,
                screen: &screen,
                lines: perceived_lines,
                cancel: self.cancel.clone(),
            };
            let log = work_dir.map(|d| d.join(check.log_name()));
            check.run(picks, &said, log.as_deref(), on_check).await?
        } else {
            (picks, CheckTotals::default())
        };
        for p in &mut picks {
            p.highlight = self.criteria.is_highlight(&p.category) && p.doubt.is_none();
        }
        let all: Vec<&Verdict> = judged.iter().flat_map(|j| &j.verdicts).collect();
        let mut report = SelectionReport {
            windows: ws.len(),
            failed_windows: judged.iter().filter(|j| j.error.is_some()).count(),
            verdicts: all.len(),
            candidates: all
                .iter()
                .filter(|v| passes(v.score, v.expected, self.rank.min_score) && v.category != "none")
                .count(),
            grounded,
            checked: checks.checked,
            check_doubted: checks.doubted,
            check_unanswered: checks.unanswered,
            described: seen.described,
            watched: self.shown.map_or(0, |shown| shown.segments.len()),
            moments: 0,
            input_tokens: judged.iter().filter_map(|j| j.input_tokens).map(u64::from).sum::<u64>()
                + checks.input_tokens
                + seen.input_tokens,
            output_tokens: judged.iter().filter_map(|j| j.output_tokens).map(u64::from).sum::<u64>()
                + checks.output_tokens
                + seen.output_tokens,
            context_tokens: judge.context_tokens(&ws),
            ungrounded,
        };
        let ranked = rank(picks, &self.rank, &self.criteria.signals, media.loudness);
        // One length for a moment: what the model is told is what the cut allows.
        let lengths =
            Lengths { min_s: f64::from(self.criteria.min_length_s), max_s: f64::from(self.criteria.max_length_s) };
        let moments = to_moments(&ranked, &self.trim, lengths, media, &self.model);
        report.moments = moments.len();
        Ok((moments, report, lost))
    }
}

#[cfg(test)]
mod tests {
    use axum::http::StatusCode;
    use serde_json::{Value, json};

    use super::*;
    use crate::llm::mock::{self, Reply};
    use crate::llm::{ProviderConfig, ProviderKind};
    use crate::testutil;
    use crate::transcript::{Segment, Word};

    /// Segments every 10 s from 0 to 590 s, words 0.5 s apart; a few planted lines.
    fn transcript() -> Transcript {
        let line = |i: usize| match i {
            12 => "okay this time we definitely won't fall off the bridge".to_string(),
            13 => "we fell off the bridge again".to_string(),
            40 => "thank you all so much for being here tonight".to_string(),
            _ => format!("routine line number {i} about the plan for the next round"),
        };
        let segments = (0..60)
            .map(|i| {
                let start = 10.0 * i as f64;
                let text = line(i);
                let words: Vec<Word> = text
                    .split_whitespace()
                    .enumerate()
                    .map(|(k, w)| Word {
                        start: start + 0.5 * k as f64,
                        end: start + 0.5 * k as f64 + 0.4,
                        text: w.into(),
                        prob: 0.9,
                    })
                    .collect();
                Segment { start, end: words.last().unwrap().end, text, words, speaker: None }
            })
            .collect();
        Transcript { model: "test".into(), language: None, segments, ..Default::default() }
    }

    /// An Ollama whose model answers each window with `verdict(window text)`.
    fn judge_runtime(verdict: fn(&str) -> Option<Value>) -> Reply {
        Box::new(move |path, body| match path {
            "/api/show" => (
                StatusCode::OK,
                json!({"capabilities": ["completion", "thinking"],
                "model_info": {"general.architecture": "x", "x.context_length": 32768}}),
            ),
            "/api/chat" => {
                let text = body["messages"][1]["content"].as_str().unwrap_or_default();
                let content = verdict(text).map_or_else(|| "not json".to_string(), |v| v.to_string());
                (
                    StatusCode::OK,
                    json!({"message": {"content": content}, "prompt_eval_count": 700,
                    "eval_count": 40, "done_reason": "stop"}),
                )
            }
            _ => (StatusCode::NOT_FOUND, json!({"error": "no route"})),
        })
    }

    fn filler() -> Value {
        json!({"score": 1, "category": "none", "title": "", "setup_time": "", "payoff_time": "", "payoff_line": ""})
    }

    /// Picks the bridge line when it's in the window, with a timestamp that is deliberately wrong.
    fn bridge_judge(text: &str) -> Option<Value> {
        if text.contains("BROKEN") {
            return None;
        }
        if text.contains("we fell off the bridge again") {
            return Some(json!({"score": 5, "category": "funny", "title": "Bridge jinx", "setup_time": "[0:02:00]",
                "payoff_time": "[0:00:01]", "payoff_line": "We fell off the bridge AGAIN!"}));
        }
        if text.contains("thank you all") {
            return Some(json!({"score": 4, "category": "wholesome", "title": "Invented", "setup_time": "0:06:40",
                "payoff_time": "0:06:40", "payoff_line": "this line was never said by anyone at all"}));
        }
        Some(filler())
    }

    async fn ollama(reply: Reply) -> (Box<dyn LlmProvider>, mock::Recorded) {
        let (base, log) = mock::serve(reply).await;
        let cfg = ProviderConfig {
            name: "Ollama (local)".into(),
            kind: ProviderKind::Ollama,
            base_url: base,
            keychain_entry: None,
        };
        (cfg.connect(None).unwrap(), log)
    }

    fn selection<'a>(criteria: &'a Criteria, provider: &'a dyn LlmProvider) -> Selection<'a> {
        Selection {
            criteria,
            provider,
            model: "ollama/judge:9b".parse().unwrap(),
            // The judges below answer one moment a window.
            strategy: SelectionStrategy::WindowJudge { window_s: 120.0, hop_s: 60.0, picks_per_window: 1 },
            rank: RankOptions::default(),
            check: CheckOptions::default(),
            screen: None,
            lead: Lead::Said,
            shown: None,
            instruction: "",
            trim: TrimRules::default(),
            temperature: 0.2,
            cancel: CancelToken::new(),
        }
    }

    /// Picks two lines that were said; on a second look (the text then marks a line with `>>`) it agrees on the
    /// bridge and names a Skip item for the thanks.
    fn two_looks(text: &str) -> Option<Value> {
        if let Some(marked) = text.lines().find(|l| l.starts_with(">> ")) {
            let (skip, category) = if marked.contains("bridge") { ("none", "funny") } else { ("S1", "wholesome") };
            return Some(json!({"what_happens": "Someone speaks.", "skip": skip, "category": category, "score": 5}));
        }
        if text.contains("we fell off the bridge again") {
            return Some(json!({"score": 5, "category": "funny", "title": "Bridge jinx", "setup_time": "",
                "payoff_time": "", "payoff_line": "we fell off the bridge again"}));
        }
        if text.contains("thank you all") {
            return Some(json!({"score": 4, "category": "wholesome", "title": "Thanks", "setup_time": "",
                "payoff_time": "", "payoff_line": "thank you all so much for being here tonight"}));
        }
        Some(filler())
    }

    /// `judge_runtime` for models that also read pictures.
    fn seeing_runtime(verdict: fn(&str) -> Option<Value>) -> Reply {
        let chat = judge_runtime(verdict);
        Box::new(move |path, body| match path {
            "/api/show" => (
                StatusCode::OK,
                json!({"capabilities": ["completion", "vision", "thinking"],
                "model_info": {"general.architecture": "x", "x.context_length": 32768}}),
            ),
            _ => chat(path, body),
        })
    }

    /// `two_looks` with eyes: asked to describe frames it says a bridge is on screen, and its second look agrees
    /// on the bridge line only when it reads that.
    fn three_senses(text: &str) -> Option<Value> {
        if text == "Describe each frame." {
            return Some(Value::Object(
                (1..=5).map(|i| (format!("frame_{i}"), json!("a  bridge over\nwater"))).collect(),
            ));
        }
        if let Some(marked) = text.lines().find(|l| l.starts_with(">> ")) {
            let agreed = marked.contains("bridge") && text.contains("(on screen: a bridge over water)");
            let (skip, category) = if agreed { ("none", "funny") } else { ("S1", "wholesome") };
            return Some(json!({"what_happens": "Someone speaks.", "skip": skip, "category": category, "score": 5}));
        }
        two_looks(text)
    }

    fn a_frame(t: f64) -> futures_util::future::BoxFuture<'static, crate::Result<Vec<u8>>> {
        Box::pin(async move { Ok(format!("frame at {t}").into_bytes()) })
    }

    #[tokio::test]
    async fn a_second_look_reads_what_was_on_screen() {
        let criteria = crate::profile::Profile::default().criteria;
        let (provider, log) = ollama(seeing_runtime(three_senses)).await;
        let work = testutil::scratch_dir("select_screen");
        let sel = Selection {
            check: CheckOptions { on: true, screen: true },
            screen: Some(ScreenSource {
                frame: &a_frame,
                model: "eyes:8b".into(),
                provider: provider.as_ref(),
                end_s: 600.0,
            }),
            ..selection(&criteria, provider.as_ref())
        };
        let media = MediaSignals { duration_s: 600.0, ..Default::default() };
        let (moments, report) = sel.run(&transcript(), media, Some(&work), &|_| ()).await.unwrap();
        let seen: Vec<_> = moments.iter().map(|m| (m.title.as_str(), m.highlight)).collect();
        assert_eq!(seen, [("Bridge jinx", true), ("Thanks", false)]);
        assert_eq!((report.checked, report.check_doubted, report.described), (4, 2, 2));
        let bodies = log.bodies("/api/chat");
        let user = |b: &Value| b["messages"][1]["content"].as_str().unwrap_or_default().to_string();
        // The model for the pictures is shown the frames around each line, once per line, after every window is
        // judged and before the first second look.
        let described: Vec<usize> = (0..bodies.len()).filter(|&i| user(&bodies[i]) == "Describe each frame.").collect();
        let looked: Vec<usize> = (0..bodies.len()).filter(|&i| user(&bodies[i]).contains("\n>> ")).collect();
        assert_eq!((described.len(), looked.len()), (2, 2));
        assert_eq!(described, [bodies.len() - 4, bodies.len() - 3]);
        let shown = &bodies[described[0]];
        assert_eq!(shown["model"], "eyes:8b");
        assert_eq!(shown["messages"][1]["images"].as_array().map(Vec::len), Some(FRAMES));
        assert!(shown["messages"][0]["content"].as_str().unwrap().contains("on-screen graphics"));
        // The second look is the language model's: it reads their lines with the transcript, told they are not
        // speech, and is sent no picture.
        let check = &bodies[looked[0]];
        let text = user(check);
        let around = "\n[0:02:06] (on screen: a bridge over water)\n>> [0:02:10] we fell off the bridge again\n\
                      [0:02:10] (on screen: a bridge over water)\n";
        assert!(text.contains(around), "{text}");
        assert!(check["messages"][0]["content"].as_str().unwrap().contains("it says what the picture showed"));
        assert_eq!(check["model"], "judge:9b");
        assert!(check["messages"][1].get("images").is_none());
        // Described once: a second run asks nothing.
        sel.run(&transcript(), media, Some(&work), &|_| ()).await.unwrap();
        assert_eq!(log.bodies("/api/chat").len(), bodies.len());
    }

    #[tokio::test]
    async fn a_model_that_cannot_read_pictures_is_seeing_lost_and_the_selection_goes_on() {
        let criteria = crate::profile::Profile::default().criteria;
        let (provider, log) = ollama(judge_runtime(two_looks)).await;
        let source =
            ScreenSource { frame: &a_frame, model: "judge:9b".into(), provider: provider.as_ref(), end_s: 600.0 };
        let sel = Selection {
            check: CheckOptions { on: true, screen: true },
            screen: Some(source),
            ..selection(&criteria, provider.as_ref())
        };
        let media = MediaSignals { duration_s: 600.0, ..Default::default() };
        let quiet = (&|_: CheckDone<'_>| (), &|_: DescribeDone<'_>| ());
        let (moments, report, lost) =
            sel.run_with(&transcript(), media, None, &|_| (), quiet.0, quiet.1).await.unwrap();
        // The second looks are had on the transcript alone, and whoever ran the selection is told what it went
        // without: a sense that fails is not the selection's failure.
        assert_eq!((moments.len(), report.checked, report.described), (2, 4, 0));
        assert_eq!(lost.len(), 1, "{lost:?}");
        assert!(lost[0].whole && lost[0].sense == crate::senses::Sense::See);
        assert!(lost[0].reason.contains("judge:9b can't read pictures"), "{lost:?}");
        assert!(log.bodies("/api/chat").iter().all(|b| b["messages"][1].get("images").is_none()));
        // Without the profile's switch the frames are left alone, whoever could read them: nothing is lost.
        let sel = Selection { check: CheckOptions { on: true, screen: false }, ..sel };
        let (_, report, lost) = sel.run_with(&transcript(), media, None, &|_| (), quiet.0, quiet.1).await.unwrap();
        assert_eq!((report.checked, report.described, lost.len()), (4, 0, 0));
    }

    /// What a describer saw, a frame every 10 s, as the transcript of a video in which nothing was heard: a bridge
    /// falls at 130 s.
    fn seen() -> Transcript {
        let mut t = transcript();
        for (i, s) in t.segments.iter_mut().enumerate() {
            let said =
                if i == 13 { "a bridge falls into the river".to_string() } else { format!("a test card, number {i}") };
            s.text = format!("(on screen: {said})");
            let word = |(k, w): (usize, &str)| Word {
                start: s.start + k as f64,
                end: s.start + k as f64 + 0.9,
                text: w.into(),
                prob: 1.0,
            };
            s.words = s.text.split_whitespace().enumerate().map(word).collect();
            s.end = s.start + 10.0;
        }
        t
    }

    /// Picks the line that shows the bridge, copied as it was shown.
    fn picture_judge(text: &str) -> Option<Value> {
        if text.contains("a bridge falls") {
            return Some(json!({"score": 5, "category": "funny", "title": "Bridge falls", "setup_time": "",
                "payoff_time": "[0:02:10]", "payoff_line": "(on screen: a bridge falls into the river)"}));
        }
        Some(filler())
    }

    #[tokio::test]
    async fn what_was_shown_is_judged_and_grounded_as_speech_is() {
        let criteria = crate::profile::Profile::default().criteria;
        let (provider, log) = ollama(judge_runtime(picture_judge)).await;
        let shown = seen();
        let sel = Selection { lead: Lead::Shown, shown: Some(&shown), ..selection(&criteria, provider.as_ref()) };
        let media = MediaSignals { duration_s: 600.0, ..Default::default() };
        // Nothing was heard: the picture's lines are all there is to read.
        let (moments, report) = sel.run(&Transcript::default(), media, None, &|_| ()).await.unwrap();
        assert_eq!((report.candidates, report.grounded, report.watched, moments.len()), (2, 2, 60, 1));
        // The line quoted is one the model was shown, and the moment's time is the frame's.
        let m = &moments[0];
        assert_eq!(m.quote_span.map(|s| s.start), Some(130.0));
        assert!(m.quote.contains("a bridge falls into the river"), "{}", m.quote);
        // The deciding model is told its lines are the picture's, and reads them as lines of a transcript.
        let asked = &log.bodies("/api/chat")[2];
        assert!(asked["messages"][0]["content"].as_str().unwrap().contains("Every line says what the picture showed"));
        let read = asked["messages"][1]["content"].as_str().unwrap();
        assert!(read.contains("[0:02:10] (on screen: a bridge falls into the river)\n"), "{read}");
        // Told so, it is another question than judging speech: the two never share a log.
        let said = selection(&criteria, provider.as_ref());
        assert_ne!(sel.log_name().unwrap(), said.log_name().unwrap());
        // A lead that has nothing shown to read is what was said, whatever it asks for.
        let alone = Selection { lead: Lead::Both, ..selection(&criteria, provider.as_ref()) };
        assert_eq!(alone.log_name().unwrap(), said.log_name().unwrap());
    }

    /// Picks the bridge from whichever line it is given, the picture's when it has both; agrees on a second look.
    fn either_judge(text: &str) -> Option<Value> {
        if text.lines().any(|l| l.starts_with(">> ")) {
            return Some(json!({"what_happens": "A bridge falls.", "skip": "none", "category": "funny", "score": 5}));
        }
        if text.contains("a bridge falls") {
            return picture_judge(text);
        }
        if text.contains("we fell off the bridge again") {
            return Some(json!({"score": 5, "category": "funny", "title": "Bridge jinx", "setup_time": "",
                "payoff_time": "", "payoff_line": "we fell off the bridge again"}));
        }
        Some(filler())
    }

    #[tokio::test]
    async fn the_leading_sense_is_what_the_first_pass_reads_and_a_second_look_reads_both() {
        let criteria = crate::profile::Profile::default().criteria;
        let (said, shown) = (transcript(), seen());
        let media = MediaSignals { duration_s: 600.0, ..Default::default() };
        let user = |b: &Value| b["messages"][1]["content"].as_str().unwrap_or_default().to_string();
        let system = |b: &Value| b["messages"][0]["content"].as_str().unwrap_or_default().to_string();
        let second_look = |b: &Value| user(b).lines().any(|l| l.starts_with(">> "));
        let spoken = "[0:02:10] we fell off the bridge again\n";
        let pictured = "[0:02:10] (on screen: a bridge falls into the river)\n";

        // What was shown leads: no window holds a line that was said, and the pick is of the picture.
        let (provider, log) = ollama(judge_runtime(either_judge)).await;
        let sel = Selection {
            lead: Lead::Shown,
            shown: Some(&shown),
            check: CheckOptions { on: true, screen: false },
            ..selection(&criteria, provider.as_ref())
        };
        let (moments, report) = sel.run(&said, media, None, &|_| ()).await.unwrap();
        assert_eq!((moments.len(), moments[0].title.as_str(), report.watched), (1, "Bridge falls", 60));
        let bodies = log.bodies("/api/chat");
        let (looks, windows): (Vec<&Value>, Vec<&Value>) = bodies.iter().partition(|b| second_look(b));
        assert!(windows.iter().all(|b| !user(b).contains("routine line number") && user(b).contains("(on screen:")));
        assert!(system(windows[0]).contains("Every line says what the picture showed"));
        // Its second look reads what was said there as well, with the picked line marked, and only that one.
        let look = user(looks[0]);
        assert!(look.contains(&format!("{spoken}>> {pictured}")), "{look}");
        assert_eq!(look.matches(">> ").count(), 1);
        assert!(system(looks[0]).contains("is not speech"));

        // Both lead: the windows hold the two timelines as one, what was said first where they start together.
        let (provider, log) = ollama(judge_runtime(either_judge)).await;
        let sel = Selection { lead: Lead::Both, ..Selection { provider: provider.as_ref(), ..sel } };
        let (moments, _) = sel.run(&said, media, None, &|_| ()).await.unwrap();
        assert_eq!((moments.len(), moments[0].quote_span.map(|s| s.start)), (1, Some(130.0)));
        let bodies = log.bodies("/api/chat");
        let window = bodies.iter().find(|b| !second_look(b) && user(b).contains("bridge again")).unwrap();
        assert!(user(window).contains(&format!("{spoken}{pictured}")), "{}", user(window));
        assert!(system(window).contains("is not speech") && !system(window).contains("Every line says"));

        // What was said leads: the windows are the transcript's, as before; with the picture watched all the same,
        // the second look reads it around the pick, and marks the line that was said.
        let (provider, log) = ollama(judge_runtime(either_judge)).await;
        let sel = Selection { lead: Lead::Said, ..Selection { provider: provider.as_ref(), ..sel } };
        let (moments, _) = sel.run(&said, media, None, &|_| ()).await.unwrap();
        assert_eq!(moments[0].title, "Bridge jinx");
        let bodies = log.bodies("/api/chat");
        let (looks, windows): (Vec<&Value>, Vec<&Value>) = bodies.iter().partition(|b| second_look(b));
        assert!(windows.iter().all(|b| !user(b).contains("(on screen:")));
        assert!(user(looks[0]).contains(&format!(">> {spoken}{pictured}")), "{}", user(looks[0]));
        assert_eq!(user(looks[0]).matches(">> ").count(), 1);
    }

    #[tokio::test]
    async fn a_second_look_keeps_what_both_looks_agree_on() {
        let criteria = crate::profile::Profile::default().criteria;
        let (provider, log) = ollama(judge_runtime(two_looks)).await;
        let work = testutil::scratch_dir("select_check");
        let sel =
            Selection { check: CheckOptions { on: true, screen: false }, ..selection(&criteria, provider.as_ref()) };
        let media = MediaSignals { duration_s: 600.0, ..Default::default() };
        let (moments, report) = sel.run(&transcript(), media, Some(&work), &|_| ()).await.unwrap();
        // The pick both looks agree on is the highlight; the other stays, for review, with the reason.
        let seen: Vec<_> = moments.iter().map(|m| (m.title.as_str(), m.highlight, m.doubt.is_some())).collect();
        assert_eq!(seen, [("Bridge jinx", true, false), ("Thanks", false, true)]);
        assert!(moments[1].doubt.as_deref().unwrap().starts_with(&format!("Skip: {}. ", criteria.exclude[0])));
        // Each line was picked by two windows: four candidates, two of them set aside, each line asked about once.
        assert_eq!((report.grounded, report.checked, report.check_doubted), (4, 4, 2));
        let bodies = log.bodies("/api/chat");
        let checks: Vec<&str> = bodies
            .iter()
            .filter_map(|b| b["messages"][1]["content"].as_str())
            .filter(|text| text.lines().any(|l| l.starts_with(">> ")))
            .collect();
        assert_eq!(checks.len(), 2);
        // The later candidate is told what was kept before it.
        let told = "Picked earlier in this video:\n[0:02:10] we fell off the bridge again (funny)\n";
        assert!(checks[1].starts_with(told), "{}", checks[1]);
        assert!(checks[1].contains("\n>> [0:06:40] thank you all so much for being here tonight\n"));
        // Greedy, and the answers are kept: a second run asks nothing.
        assert_eq!(bodies.iter().filter(|b| b["options"]["temperature"] == json!(0.0)).count(), 2);
        sel.run(&transcript(), media, Some(&work), &|_| ()).await.unwrap();
        assert_eq!(log.bodies("/api/chat").len(), bodies.len());
    }

    /// A server that ignores the schema: a category that isn't in the criteria.
    fn misspelling_judge(_: &str) -> Option<Value> {
        Some(json!({"score": 4, "category": "funy", "title": "Typo", "setup_time": "", "payoff_time": "",
                    "payoff_line": "routine line"}))
    }

    #[tokio::test]
    async fn a_judge_that_answers_nothing_stops_the_run() {
        let criteria = crate::profile::Profile::default().criteria;
        let (provider, log) = ollama(judge_runtime(misspelling_judge)).await;
        let sel = selection(&criteria, provider.as_ref());
        let work = testutil::scratch_dir("select_silent");
        let err = sel.run(&transcript(), MediaSignals::default(), Some(&work), &|_| ()).await.unwrap_err();
        // Every reply breaks the schema: each window is asked twice, and after the third the run is over.
        assert!(matches!(err, crate::Error::Provider { .. }), "{err}");
        assert!(err.to_string().contains("judge:9b answered none of the first 3 windows"), "{err}");
        assert_eq!(log.bodies("/api/chat").len(), 2 * 3, "one retry per window");
    }

    /// `bridge_judge`, but the first two windows it is asked about break the schema.
    fn slow_starter(text: &str) -> Option<Value> {
        if text.contains("routine line number 3 ") { misspelling_judge(text) } else { bridge_judge(text) }
    }

    #[tokio::test]
    async fn windows_without_an_answer_are_counted_when_the_judge_answers_others() {
        let criteria = crate::profile::Profile::default().criteria;
        let (provider, _) = ollama(judge_runtime(slow_starter)).await;
        let sel = selection(&criteria, provider.as_ref());
        // Windows at 0 and 60 s hold line 3 (30 s) or not: the first fails, the rest answer.
        let (moments, report) = sel.run(&transcript(), MediaSignals::default(), None, &|_| ()).await.unwrap();
        assert_eq!((report.windows, report.failed_windows, moments.len()), (10, 1, 1));
    }

    /// `two_looks`, but no second look gets an answer the schema allows.
    fn no_second_opinion(text: &str) -> Option<Value> {
        if text.lines().any(|l| l.starts_with(">> ")) {
            return Some(json!({"what_happens": "Someone speaks.", "skip": "none", "category": "funy", "score": 5}));
        }
        two_looks(text)
    }

    #[tokio::test]
    async fn a_second_look_that_answers_nothing_stops_the_run() {
        let criteria = crate::profile::Profile::default().criteria;
        let (provider, _) = ollama(judge_runtime(no_second_opinion)).await;
        let sel =
            Selection { check: CheckOptions { on: true, screen: false }, ..selection(&criteria, provider.as_ref()) };
        let media = MediaSignals { duration_s: 600.0, ..Default::default() };
        let err = sel.run(&transcript(), media, None, &|_| ()).await.unwrap_err().to_string();
        assert!(err.contains("judge:9b answered none of the first 3 second looks"), "{err}");
    }

    #[tokio::test]
    async fn moments_are_grounded_ranked_and_trimmed() {
        let criteria = crate::profile::Profile::default().criteria;
        let (provider, log) = ollama(judge_runtime(bridge_judge)).await;
        let sel = selection(&criteria, provider.as_ref());
        let sixty = FrameRate { num: 60, den: 1 };
        let media = MediaSignals { frame_rate: Some(sixty), duration_s: 600.0, ..Default::default() };
        let (moments, report) = sel.run(&transcript(), media, None, &|_| ()).await.unwrap();

        // Windows at 0, 60, ..., 540 s. The bridge line (130 s) is in two of them: picked twice, kept once. The
        // invented line (two windows) is not in the transcript.
        assert_eq!(report.windows, 10);
        assert_eq!((report.candidates, report.grounded, report.moments), (4, 2, 1), "{report:?}");
        let m = &moments[0];
        assert_eq!((m.rank, m.title.as_str(), m.category.as_str(), m.score), (1, "Bridge jinx", "funny", 5));
        // The setup it named ("[0:02:00]") is the line at 120 s: the cut starts there, before the 6-s lead-in.
        assert_eq!(m.setup, "okay this time we definitely won't fall off the bridge");
        // Times from the words of segment 13 (130 s, six words 0.5 s apart), not from the model's "0:00:01".
        assert_eq!(m.quote_span, Some(Span { start: 130.0, end: 132.9 }));
        assert_eq!(m.quote, "we fell off the bridge again");
        let cut = m.pieces[0];
        assert!((cut.start - 120.0).abs() < 1e-9 && (cut.end - 133.2).abs() < 1e-9, "{cut:?}");
        assert!(cut.len() <= f64::from(criteria.max_length_s));

        // Every call of the run asked for the same context size.
        let sizes: Vec<Value> = log.bodies("/api/chat").iter().map(|b| b["options"]["num_ctx"].clone()).collect();
        assert_eq!(sizes.len(), 10);
        assert!(sizes.iter().all(|s| *s == sizes[0]), "{sizes:?}");
    }

    /// The two best moments of a window: the bridge jinx and a plan line 30 s later, whenever both are in it.
    fn two_moments(text: &str) -> Option<Value> {
        let plan = "routine line number 16 about the plan for the next round";
        if text.contains("we fell off the bridge again") && text.contains(plan) {
            return Some(json!({"moments": [
                {"score": 5, "category": "funny", "title": "Bridge jinx", "setup_time": "", "payoff_time": "",
                 "payoff_line": "we fell off the bridge again"},
                {"score": 4, "category": "hype", "title": "The plan", "setup_time": "", "payoff_time": "",
                 "payoff_line": plan},
            ]}));
        }
        Some(json!({ "moments": [filler()] }))
    }

    #[tokio::test]
    async fn a_window_holding_two_moments_keeps_both() {
        let criteria = crate::profile::Profile::default().criteria;
        let (provider, log) = ollama(judge_runtime(two_moments)).await;
        // The default: two picks a window.
        let sel = Selection { strategy: SelectionStrategy::default(), ..selection(&criteria, provider.as_ref()) };
        let (moments, report) = sel.run(&transcript(), MediaSignals::default(), None, &|_| ()).await.unwrap();
        // Both are in the windows at 60 and 120 s: picked twice each, kept once each.
        let titles: Vec<&str> = moments.iter().map(|m| m.title.as_str()).collect();
        assert_eq!(titles, ["Bridge jinx", "Plan"], "{report:?}");
        let asked = &log.bodies("/api/chat")[0];
        assert!(asked["messages"][0]["content"].as_str().unwrap().contains("List the 2 best distinct moments"));
        assert!(asked["format"]["properties"]["moments"]["items"].is_object());
    }

    #[tokio::test]
    async fn the_chunk_reader_reads_long_chunks_and_shortlists_them() {
        let criteria = crate::profile::Profile::default().criteria;
        let t = transcript();
        let shortlist = |text: &str| {
            let mut moments = vec![];
            if text.contains("we fell off the bridge again") {
                moments
                    .push(json!({"score": 5, "category": "funny", "title": "Bridge jinx", "setup_time": "[0:02:00]",
                    "payoff_time": "[0:02:10]", "payoff_line": "we fell off the bridge again"}));
            }
            moments.push(filler());
            Some(json!({ "moments": moments }))
        };
        let (provider, log) = ollama(judge_runtime(shortlist)).await;
        let strategy = SelectionStrategy::ChunkReader { chunk_tokens: 500, overlap_s: 30.0, shortlist: 3 };
        let sel = Selection { strategy: strategy.clone(), ..selection(&criteria, provider.as_ref()) };
        let ws = chunks(&t, 500, 30.0, None);
        assert!(ws.len() >= 2 && ws.windows(2).all(|p| p[1].start < p[0].end), "overlapping chunks");
        let (moments, report) = sel.run(&t, MediaSignals::default(), None, &|_| ()).await.unwrap();
        assert_eq!((report.windows, log.bodies("/api/chat").len()), (ws.len(), ws.len()));
        assert_eq!((moments.len(), moments[0].title.as_str()), (1, "Bridge jinx"));
        let system = log.bodies("/api/chat")[0]["messages"][0]["content"].as_str().unwrap().to_string();
        assert!(system.contains("one long slice") && system.contains("List the 3 best"), "{system}");
        // Its log is its own: verdicts for windows aren't reused for chunks.
        assert_ne!(sel.log_name().unwrap(), selection(&criteria, provider.as_ref()).log_name().unwrap());
    }

    #[tokio::test]
    async fn the_judge_log_resumes_and_retries_failed_windows() {
        let criteria = crate::profile::Profile::default().criteria;
        let mut t = transcript();
        t.segments[30].text = "BROKEN".into(); // the windows at 240 s and 300 s get an invalid reply
        let (provider, log) = ollama(judge_runtime(bridge_judge)).await;
        let sel = selection(&criteria, provider.as_ref());
        let dir = testutil::scratch_dir("judge_log");
        let (first, report) = sel.run(&t, MediaSignals::default(), Some(&dir), &|_| ()).await.unwrap();
        assert_eq!(report.failed_windows, 2);
        assert_eq!(log.bodies("/api/chat").len(), 10 + 2, "each invalid reply is retried once");
        let log_file = dir.join(sel.log_name().unwrap());
        assert_eq!(std::fs::read_to_string(&log_file).unwrap().lines().count(), 10);

        // Again: only the two failed windows are asked again.
        let (second, _) = sel.run(&t, MediaSignals::default(), Some(&dir), &|_| ()).await.unwrap();
        assert_eq!(log.bodies("/api/chat").len(), 12 + 4);
        assert_eq!(first, second);

        // A log cut off mid-line by a crash: the partial line is skipped and the window judged again.
        let text = std::fs::read_to_string(&log_file).unwrap();
        let keep: Vec<&str> = text.lines().filter(|l| !l.contains("\"window\":0.0")).collect();
        std::fs::write(&log_file, format!("{}\n{{\"window\":0.0,\"verd", keep.join("\n"))).unwrap();
        let before = log.bodies("/api/chat").len();
        sel.run(&t, MediaSignals::default(), Some(&dir), &|_| ()).await.unwrap();
        assert_eq!(log.bodies("/api/chat").len(), before + 1 + 4);
    }

    #[test]
    fn titles_lose_a_leading_article() {
        assert_eq!(tidy_title(" The Impossible Split "), "Impossible Split");
        assert_eq!(tidy_title("the warrior's fate"), "Warrior's fate");
        assert_eq!(tidy_title("An Ambush"), "Ambush");
        assert_eq!(tidy_title("Theater Kid"), "Theater Kid");
        assert_eq!(tidy_title("The"), "The");
        assert_eq!(tidy_title("Él ganó"), "Él ganó");
    }

    #[test]
    fn log_name_depends_on_the_settings() {
        let criteria = crate::profile::Profile::default().criteria;
        let provider = ProviderConfig::builtin("ollama").unwrap().connect(None).unwrap();
        let a = selection(&criteria, provider.as_ref()).log_name().unwrap();
        assert!(a.starts_with("judge-judge_9b-") && a.ends_with(".jsonl"), "{a}");
        let mut other = crate::profile::Profile::default().criteria;
        other.context = "Two friends play a co-op game.".into();
        assert_ne!(a, selection(&other, provider.as_ref()).log_name().unwrap());
        // What only decides what's done with the verdicts keeps them: which categories are highlights.
        let mut same = crate::profile::Profile::default().criteria;
        same.categories[0].highlight = false;
        assert_eq!(a, selection(&same, provider.as_ref()).log_name().unwrap());
    }

    #[test]
    fn the_schema_lists_the_criteria_categories() {
        let criteria = crate::profile::Profile::default().criteria;
        let provider = ProviderConfig::builtin("ollama").unwrap().connect(None).unwrap();
        let sel = selection(&criteria, provider.as_ref());
        let judge = sel.judge().unwrap();
        let schema = judge.schema();
        assert_eq!(schema["properties"]["category"]["enum"], json!(["funny", "wholesome", "hype", "none"]));
        let keys: Vec<&String> = schema["properties"].as_object().unwrap().keys().collect();
        assert_eq!(keys, ["score", "category", "title", "setup_time", "payoff_time", "payoff_line"]);
        assert!(judge.system_prompt().ends_with("score it 1 with category \"none\"."));
    }
}
