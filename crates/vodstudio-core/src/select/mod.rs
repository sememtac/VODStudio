//! Selection: a model judges the transcript against the user's criteria; the engine grounds what it picked in
//! the transcript, ranks it and trims it into moments (docs/ARCHITECTURE.md, Pipeline).

mod check;
mod ground;
mod judge;
mod rank;
mod trim;
mod windows;

use std::path::Path;

use serde::{Deserialize, Serialize};

pub use check::{Check, CheckDone, CheckOptions, CheckTotals, Checked};
pub use ground::{Located, WordIndex, normalise};
pub use judge::{Judged, Reads, Verdict, WindowDone, WindowJudge};
pub use rank::{RankOptions, passes, rank};
pub use trim::{TrimRules, trim};
pub use windows::{LOUD_Z, Line, Window, chunks, lines, parse_stamp, stamp, windows};

use crate::Result;
use crate::cancel::CancelToken;
use crate::criteria::Criteria;
use crate::llm::{LlmProvider, ModelRef};
use crate::media::FrameRate;
use crate::moments::{Moment, ReviewState, Span};
use crate::pipeline::SelectionStrategy;
use crate::signals::{Envelope, Loudness};
use crate::transcript::Transcript;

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

/// Grounds the verdicts that reach `min_score` (and aren't filler): each payoff line is looked up in the words
/// of the window it came from (`judged` and `windows` in the same order); verdicts not found are dropped and
/// returned second.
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

/// Trims ranked picks into numbered moments.
pub fn to_moments(ranked: &[Pick], rules: &TrimRules, media: MediaSignals<'_>, found_by: &ModelRef) -> Vec<Moment> {
    ranked
        .iter()
        .enumerate()
        .map(|(i, p)| Moment {
            rank: i as u32 + 1,
            title: p.title.clone(),
            category: p.category.clone(),
            pieces: vec![trim(
                p.quote_span,
                rules,
                media.envelope,
                media.frame_rate,
                Span { start: media.start_s, end: media.duration_s },
            )],
            quote: p.quote.clone(),
            quote_span: Some(p.quote_span),
            setup: String::new(),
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
    /// After dedupe.
    pub moments: usize,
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
            cancel: self.cancel.clone(),
        })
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
        self.run_with(transcript, media, work_dir, on_window, &|_| ()).await
    }

    /// [`Selection::run`], also told of each candidate's second look as it happens (when the check is on).
    pub async fn run_with(
        &self,
        transcript: &Transcript,
        media: MediaSignals<'_>,
        work_dir: Option<&Path>,
        on_window: &(dyn Fn(WindowDone<'_>) + Sync),
        on_check: &(dyn Fn(CheckDone<'_>) + Sync),
    ) -> Result<(Vec<Moment>, SelectionReport)> {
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
        let (mut picks, checks) = if self.check.on {
            let check = Check {
                provider: self.provider,
                model: self.model.model.clone(),
                criteria: self.criteria,
                min_score: self.rank.min_score,
                cancel: self.cancel.clone(),
            };
            let log = work_dir.map(|d| d.join(check.log_name()));
            check.run(picks, &lines(transcript, media.loudness), log.as_deref(), on_check).await?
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
            moments: 0,
            input_tokens: judged.iter().filter_map(|j| j.input_tokens).map(u64::from).sum::<u64>()
                + checks.input_tokens,
            output_tokens: judged.iter().filter_map(|j| j.output_tokens).map(u64::from).sum::<u64>()
                + checks.output_tokens,
            context_tokens: judge.context_tokens(&ws),
            ungrounded,
        };
        let ranked = rank(picks, &self.rank, &self.criteria.signals, media.loudness);
        let moments = to_moments(&ranked, &self.trim, media, &self.model);
        report.moments = moments.len();
        Ok((moments, report))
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
            strategy: SelectionStrategy::default(),
            rank: RankOptions::default(),
            check: CheckOptions::default(),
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

    #[tokio::test]
    async fn a_second_look_keeps_what_both_looks_agree_on() {
        let criteria = crate::profile::Profile::default().criteria;
        let (provider, log) = ollama(judge_runtime(two_looks)).await;
        let work = testutil::scratch_dir("select_check");
        let sel = Selection { check: CheckOptions { on: true }, ..selection(&criteria, provider.as_ref()) };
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
    async fn a_reply_the_schema_forbids_is_retried_then_logged() {
        let criteria = crate::profile::Profile::default().criteria;
        let (provider, log) = ollama(judge_runtime(misspelling_judge)).await;
        let sel = selection(&criteria, provider.as_ref());
        let (moments, report) = sel.run(&transcript(), MediaSignals::default(), None, &|_| ()).await.unwrap();
        assert!(moments.is_empty());
        assert_eq!(report.failed_windows, report.windows);
        assert_eq!(log.bodies("/api/chat").len(), 2 * report.windows, "one retry per window");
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
        // Times from the words of segment 13 (130 s, six words 0.5 s apart), not from the model's "0:00:01".
        assert_eq!(m.quote_span, Some(Span { start: 130.0, end: 132.9 }));
        assert_eq!(m.quote, "we fell off the bridge again");
        let cut = m.pieces[0];
        assert!((cut.start - 124.0).abs() < 1e-9 && (cut.end - 133.2).abs() < 1e-9, "{cut:?}");
        assert!(cut.len() >= 6.0 && cut.len() <= 25.0);

        // Every call of the run asked for the same context size.
        let sizes: Vec<Value> = log.bodies("/api/chat").iter().map(|b| b["options"]["num_ctx"].clone()).collect();
        assert_eq!(sizes.len(), 10);
        assert!(sizes.iter().all(|s| *s == sizes[0]), "{sizes:?}");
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
