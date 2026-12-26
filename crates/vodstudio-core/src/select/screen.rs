//! What was on screen: a model that reads pictures writes a line about each of a few frames, and the deciding
//! model reads those lines (docs/ARCHITECTURE.md). Around a candidate's line, for its second look; over the whole
//! video when nothing was heard, as the transcript the first pass reads. The pictures never reach the deciding
//! model.

use std::collections::HashMap;
use std::io::Write as _;
use std::path::Path;

use futures_util::future::{BoxFuture, try_join_all};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::GIVE_UP_AFTER;
use super::judge::{file_safe, fnv1a};
use crate::cancel::CancelToken;
use crate::criteria::Criteria;
use crate::llm::{JsonRequest, LlmProvider, complete_checked, context_for, test_sight};
use crate::logging::error_chain;
use crate::senses::{Lost, Sense};
use crate::transcript::{Segment, Transcript, Word};
use crate::{Error, Result};

/// Frames shown to the model at a time: the middle one is at the line's start.
pub const FRAMES: usize = 5;
/// Seconds between the frames around a candidate's line: what the line talks about usually happened just before
/// it, the line is the call, and the aftermath follows.
pub const LOOK_EVERY_S: f64 = 4.0;
/// Seconds between frames when the whole video is watched because nothing was heard.
pub const WATCH_EVERY_S: f64 = 10.0;
/// Height of the frames shown to the model, pixels.
pub const FRAME_HEIGHT: u32 = 448;
/// Room kept in the context for one frame, tokens: a frame of that height is some hundreds, more in some models
/// (the provider makes room when a model needs more).
const FRAME_TOKENS: usize = 800;
/// The most the model may write about one frame, tokens.
const FRAME_OUTPUT_TOKENS: u32 = 220;

/// How a profile has the picture watched and described.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
#[serde(default)]
pub struct Seeing {
    /// Seconds between frames when the whole video is watched. A moment's sign on screen lasts a few seconds:
    /// measured on a broadcast, a frame every 20 s found a third of what one every 10 s did.
    pub every_s: f64,
    /// What the describer is asked to write about each frame; blank: the built-in instruction.
    pub instruction: String,
}

impl Default for Seeing {
    fn default() -> Self {
        Self { every_s: WATCH_EVERY_S, instruction: String::new() }
    }
}

/// What the describer is asked to write about each frame unless a profile says otherwise. Its lines are all the
/// deciding model knows of the picture: it reports what is there and leaves the judging to the deciding model.
const DESCRIBE_TASK: &str = "You are a computer vision feature designed specifically to identify individual frames of \
a video. You are to provide additional context for other models to better understand the context of the frame along \
with the transcribed audio. You will report things, people, activities, on-screen graphics overlay and any visual \
information you can obtain of a given frame.";

/// Told to the deciding model when some of the lines it reads say what was on screen.
pub(super) const SHOWN_NOTE: &str = " A line in parentheses that starts with \"on screen:\" is not speech: it says what \
the picture showed at that time.";
/// Told to the deciding model when every line it reads says what was on screen.
pub(super) const SEEN_ONLY_NOTE: &str = " Every line says what the picture showed at its time, as a model that \
looked at the frames described it: judge by what is shown, and for the line asked of you, copy the line that shows \
the moment.";

/// A description as the line the deciding model reads.
pub(super) fn shown(said: &str) -> String {
    format!("(on screen: {said})")
}

/// What was said and what was shown as one timeline, in the order of the video (what was said first where both
/// start together): what the deciding model reads when both senses lead, and around a pick on a second look.
pub fn merged(said: &Transcript, shown: &Transcript) -> Transcript {
    let mut lines: Vec<(u8, &Segment)> =
        said.segments.iter().map(|s| (0, s)).chain(shown.segments.iter().map(|s| (1, s))).collect();
    lines.sort_by(|a, b| a.1.start.total_cmp(&b.1.start).then(a.0.cmp(&b.0)));
    Transcript {
        model: [said.model.as_str(), shown.model.as_str()]
            .iter()
            .filter(|m| !m.is_empty())
            .copied()
            .collect::<Vec<_>>()
            .join(" + "),
        language: said.language.clone(),
        segments: lines.into_iter().map(|(_, s)| s.clone()).collect(),
        ..Default::default()
    }
}

/// What was on screen at the lines a describer looked around, as it put it.
#[derive(Debug, Default)]
pub struct Screen(HashMap<i64, Vec<(f64, String)>>);

impl Screen {
    /// A line's start in milliseconds: what its frames are kept under.
    fn key(at: f64) -> i64 {
        (at * 1000.0).round() as i64
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The frames around the line that starts at `at` (seconds): the time of each and what it showed, in the
    /// order shown. Nothing for a line the describer didn't look at.
    pub fn around(&self, at: f64) -> &[(f64, String)] {
        self.0.get(&Self::key(at)).map(Vec::as_slice).unwrap_or_default()
    }

    /// What was seen, as the transcript of a video in which nothing was heard: a line a frame, in order, its
    /// words spread over the `every_s` seconds to the next frame. A line the deciding model quotes is then found
    /// and timed as a spoken one is: the line must be one it was shown, and its time is the frame's.
    pub fn transcript(&self, every_s: f64, model: &str) -> Transcript {
        let mut frames: Vec<(f64, &str)> = self.0.values().flatten().map(|(t, said)| (*t, said.as_str())).collect();
        frames.sort_by(|a, b| a.0.total_cmp(&b.0));
        // The frames kept inside the video's end can fall on one time.
        frames.dedup_by(|later, earlier| (later.0 - earlier.0).abs() < 0.001);
        let line = |&(t, said): &(f64, &str)| {
            let text = shown(said);
            let parts: Vec<&str> = text.split_whitespace().collect();
            let step = every_s / parts.len() as f64;
            let word = |(k, part): (usize, &&str)| Word {
                start: t + step * k as f64,
                end: t + step * (k as f64 + 0.9),
                text: (*part).into(),
                prob: 1.0,
            };
            Segment {
                start: t,
                end: t + every_s,
                words: parts.iter().enumerate().map(word).collect(),
                text,
                speaker: None,
            }
        };
        Transcript {
            model: format!("picture described by {model}"),
            segments: frames.iter().filter(|(_, said)| !said.is_empty()).map(line).collect(),
            ..Default::default()
        }
    }
}

/// Where the pictures come from, and which model reads them where.
pub struct ScreenSource<'a> {
    /// The video's frame at a time (seconds), as a JPEG.
    pub frame: &'a (dyn Fn(f64) -> BoxFuture<'static, Result<Vec<u8>>> + Sync),
    /// The model that reads pictures.
    pub model: String,
    /// Its runtime: the language model's, or one of its own.
    pub provider: &'a dyn LlmProvider,
    /// Where the video ends, seconds (0 = unknown): no frame is asked for past it.
    pub end_s: f64,
}

/// Whether `model` can be shown pictures: `Ok`, or why not. Its runtime says (it reads them, it can't, or the
/// runtime doesn't know it); where the runtime can't say, the model is shown two test pictures and names them
/// ([`test_sight`]). What a run asks once, before its first frame.
pub async fn can_see(provider: &dyn LlmProvider, model: &str) -> Result<()> {
    match provider.sees(model).await? {
        Some(true) => Ok(()),
        Some(false) => Err(blind(provider, model)),
        None => test_sight(provider, model).await,
    }
}

/// `Ok` unless `model`'s runtime says it can't be shown pictures: what a describer asks before the first frame it
/// shows, for nothing (a runtime that can't say passes; [`can_see`] puts its model to the test).
async fn not_blind(provider: &dyn LlmProvider, model: &str) -> Result<()> {
    match provider.sees(model).await? {
        Some(false) => Err(blind(provider, model)),
        _ => Ok(()),
    }
}

fn blind(provider: &dyn LlmProvider, model: &str) -> Error {
    let message = format!("{model} can't read pictures: choose a vision model, or turn off reading the screen");
    Error::Provider { provider: provider.config().name.clone(), message }
}

/// The times of the frames around a line that starts at `at`, `every_s` apart, kept inside the video.
fn frame_times(at: f64, every_s: f64, end_s: f64) -> Vec<f64> {
    let last = if end_s > 0.0 { (end_s - 0.5).max(0.0) } else { f64::INFINITY };
    (0..FRAMES).map(|i| (at + (i as f64 - (FRAMES / 2) as f64) * every_s).clamp(0.0, last)).collect()
}

/// The lines' starts that have a describer watch all of `from..to` (seconds): its sets of frames, `every_s`
/// apart, laid end to end.
pub fn watch_times(from: f64, to: f64, every_s: f64) -> Vec<f64> {
    let (set, lead) = (FRAMES as f64 * every_s, (FRAMES / 2) as f64 * every_s);
    let sets = ((to - from) / set).ceil().max(0.0) as usize;
    (0..sets).map(|k| from + lead + k as f64 * set).collect()
}

/// The reply's name for the frame shown `i`th (from 0). A model left to list its frames writes such names itself,
/// sometimes in place of a description: as the reply's keys they can't take a frame's place.
fn frame_name(i: usize) -> String {
    format!("frame_{}", i + 1)
}

/// One line of the describer's log: the frames around a line, described.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Seen {
    /// Start of the line, seconds.
    at: f64,
    frames: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    input_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    output_tokens: Option<u32>,
}

/// What the describer tells its caller after each line.
pub struct DescribeDone<'a> {
    pub index: usize,
    pub total: usize,
    /// Start of the line, seconds.
    pub at: f64,
    /// What each frame showed, in the order shown; empty when there is no description (`error` says why).
    pub frames: &'a [String],
    /// Why the line has no description: a frame that couldn't be read, or a reply that stayed invalid.
    pub error: Option<String>,
    /// Time the frames and the model took, when asked now (none: from an earlier run's log).
    pub millis: Option<u64>,
}

/// What a run of the describer did.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DescribeTotals {
    /// Lines whose frames have a description (asked now or found in the log).
    pub described: usize,
    /// Tokens those descriptions took, whenever they were asked for: pictures are most of what goes in.
    pub input_tokens: u64,
    pub output_tokens: u64,
    /// Why the describer stopped before the last line, when it did: its model can't be shown pictures, failed,
    /// or had described nothing after the first few lines.
    pub stopped: Option<String>,
    /// Why the last line left without a description has none.
    pub missed: Option<String>,
}

impl DescribeTotals {
    /// What seeing lost over the `lines` it was to describe: nothing, some of them, or all.
    pub fn lost(&self, lines: usize) -> Option<Lost> {
        let why = self.stopped.as_deref().or(self.missed.as_deref());
        match (lines.saturating_sub(self.described), self.described) {
            (0, _) => None,
            (_, 0) => Some(Lost::whole(Sense::See, why.unwrap_or("no frame was described"))),
            (missing, _) => {
                let why = why.map(|w| format!(" ({w})")).unwrap_or_default();
                Some(Lost::part(Sense::See, format!("{missing} of {lines} sets of frames have no description{why}")))
            }
        }
    }
}

pub struct Describer<'a> {
    /// The frames, and the model that describes them in its runtime.
    pub source: &'a ScreenSource<'a>,
    pub criteria: &'a Criteria,
    /// What it is asked to write about each frame ([`Seeing::instruction`]); blank: the built-in instruction.
    pub instruction: &'a str,
    /// Seconds between the frames shown at a time ([`LOOK_EVERY_S`], [`Seeing::every_s`]).
    pub every_s: f64,
    /// Checked before each model call; what was described stays in the log.
    pub cancel: CancelToken,
}

impl Describer<'_> {
    fn system_prompt(&self) -> String {
        let about = match self.criteria.context.trim() {
            "" => String::new(),
            context => format!(" About this video: {context}"),
        };
        let task = match self.instruction.trim() {
            "" => DESCRIBE_TASK,
            asked => asked,
        };
        format!(
            "You are shown {FRAMES} frames from a recorded video, in the order they were shown. {task} Describe \
             each frame under its name: {} is the first shown.{about}",
            frame_name(0)
        )
    }

    /// The reply's JSON Schema: a description under each frame's name, in the order shown.
    fn schema() -> Value {
        let names: Vec<String> = (0..FRAMES).map(frame_name).collect();
        let described: serde_json::Map<String, Value> =
            names.iter().map(|name| (name.clone(), json!({ "type": "string" }))).collect();
        json!({ "type": "object", "properties": described, "required": names, "additionalProperties": false })
    }

    /// File name of the describer's resumable log: the model, and a fingerprint of what it is asked and shown.
    pub fn log_name(&self) -> String {
        let shown = format!("{FRAMES} {} {FRAME_HEIGHT} {}", self.every_s, Self::schema());
        let print = fnv1a(&[&self.source.model, &self.system_prompt(), &shown]);
        format!("screen-{}-{}.jsonl", file_safe(&self.source.model), &format!("{print:016x}")[..8])
    }

    /// Describes the frames around each of the line starts `ats` (seconds, each once) and returns what was on
    /// screen at them. Descriptions go to the log at `log` as they come, so a stopped run resumes and a later run
    /// asks nothing.
    ///
    /// Seeing is a sense, and its failures are not the run's: a line whose frames can't be read, or whose reply
    /// stays invalid after the retry, is left without a description (and asked about again by a later run). A
    /// model that can't be shown pictures, that fails, or that has described nothing by the time the first few
    /// lines were tried is not asked about the rest ([`DescribeTotals::stopped`], [`DescribeTotals::lost`]). Only
    /// a cancelled run and a log that can't be written are errors.
    pub async fn run(
        &self,
        ats: &[f64],
        log: Option<&Path>,
        on_line: &(dyn Fn(DescribeDone<'_>) + Sync),
    ) -> Result<(Screen, DescribeTotals)> {
        let (mut screen, mut totals) = (Screen::default(), DescribeTotals::default());
        let mut done: HashMap<i64, Seen> = HashMap::new();
        let mut file = None;
        if let Some(path) = log {
            let io = |source| Error::Io { path: path.into(), source };
            let existing = match std::fs::read_to_string(path) {
                Ok(s) => s,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
                Err(e) => return Err(io(e)),
            };
            for seen in existing.lines().filter_map(|l| serde_json::from_str::<Seen>(l).ok()) {
                done.insert(Screen::key(seen.at), seen);
            }
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path).map_err(io)?;
            if !existing.is_empty() && !existing.ends_with('\n') {
                f.write_all(b"\n").map_err(io)?;
            }
            file = Some((f, path));
        }
        let system = self.system_prompt();
        let max_output_tokens = FRAME_OUTPUT_TOKENS * FRAMES as u32;
        // One context size for every request: the instruction, the frames and the answer.
        let context_tokens = context_for(system.len() + FRAMES * FRAME_TOKENS * 3, max_output_tokens);
        let complete = |said: &HashMap<String, String>| match (0..FRAMES)
            .map(frame_name)
            .find(|name| said.get(name).is_none_or(|text| text.trim().is_empty()))
        {
            Some(name) => Err(format!("{name} has no description")),
            None => Ok(()),
        };
        // Whether the model has described anything (now or in an earlier run), the lines it failed until then, and
        // the requests in a row its runtime failed.
        let (mut works, mut failed, mut down) = (!done.is_empty(), 0, 0);
        // Whether the model was asked of its runtime that it reads pictures: before the first line it is shown.
        let mut asked_runtime = false;
        for (index, &at) in ats.iter().enumerate() {
            let times = frame_times(at, self.every_s, self.source.end_s);
            let (frames, error, millis) = match done.get(&Screen::key(at)) {
                Some(seen) => {
                    totals.input_tokens += u64::from(seen.input_tokens.unwrap_or(0));
                    totals.output_tokens += u64::from(seen.output_tokens.unwrap_or(0));
                    (seen.frames.clone(), None, None)
                }
                None => {
                    self.cancel.check()?;
                    if !std::mem::replace(&mut asked_runtime, true)
                        && let Err(e) = not_blind(self.source.provider, &self.source.model).await
                    {
                        totals.stopped = Some(error_chain(&e));
                        break;
                    }
                    let started = std::time::Instant::now();
                    let asked = async {
                        let images = try_join_all(times.iter().map(|&t| (self.source.frame)(t))).await?;
                        let req = JsonRequest {
                            model: self.source.model.clone(),
                            system: system.clone(),
                            user: "Describe each frame.".into(),
                            schema: Self::schema(),
                            temperature: 0.0,
                            max_output_tokens,
                            context_tokens: Some(context_tokens),
                            probabilities: false,
                            images,
                        };
                        complete_checked::<HashMap<String, String>>(self.source.provider, &req, &complete).await
                    };
                    let (frames, error) = match asked.await {
                        Ok((said, resp)) => {
                            totals.input_tokens += u64::from(resp.input_tokens.unwrap_or(0));
                            totals.output_tokens += u64::from(resp.output_tokens.unwrap_or(0));
                            let tidy = |i: usize| said[&frame_name(i)].split_whitespace().collect::<Vec<_>>().join(" ");
                            let seen = Seen {
                                at,
                                frames: (0..FRAMES).map(tidy).collect(),
                                input_tokens: resp.input_tokens,
                                output_tokens: resp.output_tokens,
                            };
                            if let Some((f, path)) = &mut file {
                                let line = serde_json::to_string(&seen)? + "\n";
                                f.write_all(line.as_bytes())
                                    .map_err(|source| Error::Io { path: (*path).into(), source })?;
                            }
                            (works, down) = (true, 0);
                            (seen.frames, None)
                        }
                        Err(Error::Cancelled) => return Err(Error::Cancelled),
                        // This line goes without: a frame that can't be read, a reply that stays invalid.
                        Err(e @ (Error::InvalidReply { .. } | Error::Tool { .. })) => {
                            down = 0;
                            (vec![], Some(error_chain(&e)))
                        }
                        // The model's runtime failed. Once may be this request's bad luck, and the line goes
                        // without; several in a row and it isn't answering: no use asking about the other lines.
                        Err(e) => {
                            down += 1;
                            if down >= GIVE_UP_AFTER {
                                let why = error_chain(&e);
                                totals.stopped = Some(format!("its runtime failed {down} requests in a row ({why})"));
                                break;
                            }
                            (vec![], Some(error_chain(&e)))
                        }
                    };
                    (frames, error, Some(started.elapsed().as_millis() as u64))
                }
            };
            if let Some(why) = &error {
                failed += 1;
                totals.missed = Some(why.clone());
            }
            on_line(DescribeDone { index, total: ats.len(), at, frames: &frames, error, millis });
            if !frames.is_empty() {
                totals.described += 1;
                screen.0.insert(Screen::key(at), times.into_iter().zip(frames).collect());
            } else if !works && failed >= GIVE_UP_AFTER {
                let why = totals.missed.as_deref().unwrap_or_default();
                let model = &self.source.model;
                totals.stopped = Some(format!("{model} described none of the first {failed} sets of frames ({why})"));
                break;
            }
        }
        Ok((screen, totals))
    }
}

#[cfg(test)]
mod tests {
    use axum::http::StatusCode;

    use super::*;
    use crate::llm::mock;
    use crate::llm::{ProviderConfig, ProviderKind};

    #[test]
    fn frames_stay_inside_the_video() {
        assert_eq!(frame_times(130.0, 4.0, 600.0), [122.0, 126.0, 130.0, 134.0, 138.0]);
        assert_eq!(frame_times(2.0, 4.0, 600.0), [0.0, 0.0, 2.0, 6.0, 10.0]);
        assert_eq!(frame_times(597.0, 4.0, 600.0), [589.0, 593.0, 597.0, 599.5, 599.5]);
        // A video whose length isn't known: nothing to keep them under.
        assert_eq!(frame_times(597.0, 4.0, 0.0), [589.0, 593.0, 597.0, 601.0, 605.0]);
    }

    #[test]
    fn a_whole_video_is_watched_in_sets_laid_end_to_end() {
        let ats = watch_times(0.0, 150.0, 10.0);
        assert_eq!(ats, [20.0, 70.0, 120.0]);
        let frames: Vec<f64> = ats.iter().flat_map(|&at| frame_times(at, 10.0, 150.0)).collect();
        assert_eq!(frames, (0..15).map(|i| 10.0 * f64::from(i)).collect::<Vec<_>>());
        // A part of a video starts where the part does; a last set that isn't full still looks.
        assert_eq!(watch_times(3600.0, 3660.0, 10.0), [3620.0, 3670.0]);
        assert!(watch_times(10.0, 10.0, 10.0).is_empty());
    }

    #[test]
    fn a_line_nobody_looked_at_has_nothing_on_screen() {
        let mut screen = Screen::default();
        assert!(screen.is_empty() && screen.around(130.0).is_empty());
        screen.0.insert(Screen::key(130.0), vec![(126.0, "a wide shot".into())]);
        assert_eq!(screen.around(130.0), [(126.0, "a wide shot".to_string())]);
        // Line starts are compared to the millisecond.
        assert_eq!(screen.around(130.0004).len(), 1);
        assert!(screen.around(130.01).is_empty());
    }

    #[test]
    fn what_was_seen_reads_as_a_transcript() {
        let mut screen = Screen::default();
        screen.0.insert(Screen::key(70.0), vec![(60.0, "a bridge".into()), (70.0, "it falls into the river".into())]);
        screen.0.insert(Screen::key(20.0), vec![(10.0, "a test card".into()), (20.0, String::new())]);
        // The frames of a last set, kept inside the video's end, fall on one time: one line.
        screen.0.insert(Screen::key(120.0), vec![(99.5, "the end".into()), (99.5, "the end".into())]);
        let t = screen.transcript(10.0, "eyes:8b");
        let lines: Vec<(f64, &str)> = t.segments.iter().map(|s| (s.start, s.text.as_str())).collect();
        let expected = [
            (10.0, "(on screen: a test card)"),
            (60.0, "(on screen: a bridge)"),
            (70.0, "(on screen: it falls into the river)"),
            (99.5, "(on screen: the end)"),
        ];
        assert_eq!(lines, expected);
        assert_eq!(t.model, "picture described by eyes:8b");
        // Its words fill the time to the next frame, in order: a quoted line is timed inside its frame's stretch.
        let words = &t.segments[2].words;
        assert_eq!(words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" "), t.segments[2].text);
        assert!(words.windows(2).all(|w| w[0].end <= w[1].start) && words[0].start == 70.0);
        assert!(words.last().unwrap().end <= 80.0);
    }

    #[test]
    fn what_was_said_and_shown_read_as_one_timeline() {
        let line = |start: f64, text: &str| Segment {
            start,
            end: start + 2.0,
            text: text.into(),
            words: vec![],
            speaker: None,
        };
        let said = Transcript {
            model: "ears".into(),
            segments: vec![line(10.0, "hello"), line(30.0, "bye")],
            ..Default::default()
        };
        let shown = Transcript {
            model: "eyes".into(),
            segments: vec![
                line(0.0, "(on screen: a door)"),
                line(10.0, "(on screen: a wave)"),
                line(40.0, "(on screen: a wall)"),
            ],
            ..Default::default()
        };
        let both = merged(&said, &shown);
        let read: Vec<&str> = both.segments.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(read, ["(on screen: a door)", "hello", "(on screen: a wave)", "bye", "(on screen: a wall)"]);
        assert_eq!(both.model, "ears + eyes");
        // With nothing said it is what was shown, no more.
        assert_eq!(merged(&Transcript::default(), &shown).segments, shown.segments);
    }

    #[tokio::test]
    async fn a_profile_can_word_the_instruction_itself() {
        let (provider, _) = ollama(Box::new(|_, _| (StatusCode::OK, json!({})))).await;
        let (source, criteria) = (
            ScreenSource { frame: &a_frame, model: "eyes:8b".into(), provider: provider.as_ref(), end_s: 0.0 },
            crate::profile::Profile::default().criteria,
        );
        let describer = |instruction| Describer {
            source: &source,
            criteria: &criteria,
            instruction,
            every_s: WATCH_EVERY_S,
            cancel: CancelToken::new(),
        };
        assert!(describer("").system_prompt().contains("computer vision feature"));
        let own = describer(" Report the score bug and the game clock. ");
        assert!(
            own.system_prompt().contains("were shown. Report the score bug and the game clock. Describe each frame")
        );
        // Asked something else, it is another describer: what it writes is kept apart.
        assert_ne!(own.log_name(), describer("").log_name());
    }

    #[test]
    fn what_seeing_lost_is_all_some_or_nothing() {
        let all =
            DescribeTotals { described: 0, stopped: Some("eyes:8b can't read pictures".into()), ..Default::default() };
        assert_eq!(all.lost(4), Some(Lost::whole(Sense::See, "eyes:8b can't read pictures")));
        let some = DescribeTotals { described: 3, missed: Some("reply cut off".into()), ..Default::default() };
        let lost = some.lost(4).unwrap();
        assert_eq!(
            (lost.whole, lost.reason.as_str()),
            (false, "1 of 4 sets of frames have no description (reply cut off)")
        );
        assert_eq!(DescribeTotals { described: 4, ..Default::default() }.lost(4), None);
        assert_eq!(DescribeTotals::default().lost(0), None);
    }

    #[test]
    fn each_frame_is_described_under_its_name() {
        let schema = Describer::schema();
        let names: Vec<&String> = schema["properties"].as_object().unwrap().keys().collect();
        assert_eq!(names, ["frame_1", "frame_2", "frame_3", "frame_4", "frame_5"]);
        assert_eq!(schema["required"], json!(names));
    }

    fn a_frame(t: f64) -> BoxFuture<'static, Result<Vec<u8>>> {
        Box::pin(async move { Ok(format!("frame at {t}").into_bytes()) })
    }

    async fn ollama(reply: mock::Reply) -> (Box<dyn LlmProvider>, mock::Recorded) {
        let (base, log) = mock::serve(reply).await;
        let cfg = ProviderConfig {
            name: "Ollama (local)".into(),
            kind: ProviderKind::Ollama,
            base_url: base,
            keychain_entry: None,
        };
        (cfg.connect(None).unwrap(), log)
    }

    #[tokio::test]
    async fn a_model_that_describes_nothing_is_not_asked_for_long() {
        // A model that thinks through every token it may write, whatever it is told.
        let (provider, log) = ollama(Box::new(|path, _| match path {
            "/api/show" => (StatusCode::OK, json!({"capabilities": ["completion", "vision"], "model_info": {}})),
            _ => (
                StatusCode::OK,
                json!({"message": {"content": "", "thinking": "Frame 1 shows"}, "prompt_eval_count": 900,
                       "eval_count": 1100, "done_reason": "length"}),
            ),
        }))
        .await;
        let (source, criteria) = (
            ScreenSource { frame: &a_frame, model: "eyes:8b".into(), provider: provider.as_ref(), end_s: 0.0 },
            crate::profile::Profile::default().criteria,
        );
        let describer = Describer {
            source: &source,
            criteria: &criteria,
            instruction: "",
            every_s: LOOK_EVERY_S,
            cancel: CancelToken::new(),
        };
        let told = std::sync::Mutex::new(Vec::new());
        let on_line = |d: DescribeDone<'_>| told.lock().unwrap().push((d.index, d.error.unwrap_or_default()));
        let ats = [10.0, 20.0, 30.0, 40.0, 50.0];
        let (screen, totals) = describer.run(&ats, None, &on_line).await.unwrap();
        assert!(screen.is_empty() && totals.described == 0);
        // The first lines are tried (each twice, the second time sampled), the others are not.
        let told = told.into_inner().unwrap();
        assert_eq!(told.iter().map(|(index, _)| *index).collect::<Vec<_>>(), [0, 1, 2]);
        assert!(told[0].1.contains("thinks even when asked not to"), "{}", told[0].1);
        let temperatures: Vec<Value> =
            log.bodies("/api/chat").iter().map(|b| b["options"]["temperature"].clone()).collect();
        assert_eq!(temperatures, [json!(0.0), json!(0.5), json!(0.0), json!(0.5), json!(0.0), json!(0.5)]);
        // Seeing is lost, whole, and the run that asked is told why: it is not an error.
        let lost = totals.lost(ats.len()).unwrap();
        assert!(
            lost.whole && lost.reason.starts_with("eyes:8b described none of the first 3 sets of frames ("),
            "{lost:?}"
        );
    }

    /// A runtime that fails the requests whose number (from 0) `fails` says, and describes a test card otherwise.
    fn flaky(fails: fn(usize) -> bool) -> mock::Reply {
        let asked = std::sync::atomic::AtomicUsize::new(0);
        Box::new(move |path, _| match path {
            "/api/show" => (StatusCode::OK, json!({"capabilities": ["completion", "vision"], "model_info": {}})),
            _ if fails(asked.fetch_add(1, std::sync::atomic::Ordering::SeqCst)) => {
                (StatusCode::INTERNAL_SERVER_ERROR, json!({"error": "out of memory"}))
            }
            _ => {
                let said: serde_json::Map<String, Value> =
                    (0..FRAMES).map(|i| (frame_name(i), json!("a test card"))).collect();
                (
                    StatusCode::OK,
                    json!({"message": {"content": Value::Object(said).to_string()}, "prompt_eval_count": 900,
                           "eval_count": 60, "done_reason": "stop"}),
                )
            }
        })
    }

    #[tokio::test]
    async fn one_request_a_runtime_fails_costs_one_line_and_several_in_a_row_the_rest() {
        let criteria = crate::profile::Profile::default().criteria;
        let ats = [20.0, 70.0, 120.0, 170.0, 220.0, 270.0, 320.0];
        // The second request fails: its line goes without a description, the others have theirs.
        let (provider, log) = ollama(flaky(|n| n == 1)).await;
        let source = ScreenSource { frame: &a_frame, model: "eyes:8b".into(), provider: provider.as_ref(), end_s: 0.0 };
        let describer = Describer {
            source: &source,
            criteria: &criteria,
            instruction: "",
            every_s: WATCH_EVERY_S,
            cancel: CancelToken::new(),
        };
        let (screen, totals) = describer.run(&ats, None, &|_| ()).await.unwrap();
        assert_eq!((totals.described, totals.stopped.is_none(), log.bodies("/api/chat").len()), (6, true, 7));
        assert!(screen.around(70.0).is_empty() && !screen.around(120.0).is_empty());
        let lost = totals.lost(ats.len()).unwrap();
        assert!(!lost.whole && lost.reason.starts_with("1 of 7 sets of frames have no description ("), "{lost:?}");
        // From the third request on every one fails: after three in a row the others are not asked.
        let (provider, log) = ollama(flaky(|n| n >= 2)).await;
        let again = ScreenSource { frame: &a_frame, model: "eyes:8b".into(), provider: provider.as_ref(), end_s: 0.0 };
        let describer = Describer { source: &again, ..describer };
        let (_, totals) = describer.run(&ats, None, &|_| ()).await.unwrap();
        assert_eq!((totals.described, log.bodies("/api/chat").len()), (2, 5));
        assert!(totals.stopped.as_deref().unwrap().starts_with("its runtime failed 3 requests in a row ("));
    }

    #[tokio::test]
    async fn a_model_that_cannot_be_shown_pictures_is_seeing_lost_not_an_error() {
        let (provider, log) = ollama(Box::new(|path, _| match path {
            "/api/show" => (StatusCode::OK, json!({"capabilities": ["completion"], "model_info": {}})),
            _ => (StatusCode::NOT_FOUND, json!({"error": "no route"})),
        }))
        .await;
        let (source, criteria) = (
            ScreenSource { frame: &a_frame, model: "blind:9b".into(), provider: provider.as_ref(), end_s: 0.0 },
            crate::profile::Profile::default().criteria,
        );
        let describer = Describer {
            source: &source,
            criteria: &criteria,
            instruction: "",
            every_s: WATCH_EVERY_S,
            cancel: CancelToken::new(),
        };
        let (screen, totals) = describer.run(&[20.0, 70.0], None, &|_| ()).await.unwrap();
        assert!(screen.is_empty() && log.bodies("/api/chat").is_empty());
        let lost = totals.lost(2).unwrap();
        assert!(lost.whole && lost.reason.contains("blind:9b can't read pictures"), "{lost:?}");
    }
}
