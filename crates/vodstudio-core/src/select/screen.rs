//! What was on screen: a model that reads pictures writes a line about each of a few frames around a candidate's
//! line, and the second look reads those lines with the transcript (docs/ARCHITECTURE.md). The pictures never
//! reach the deciding model.

use std::collections::HashMap;
use std::io::Write as _;
use std::path::Path;

use futures_util::future::{BoxFuture, try_join_all};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::judge::{file_safe, fnv1a};
use crate::cancel::CancelToken;
use crate::criteria::Criteria;
use crate::llm::{JsonRequest, LlmProvider, complete_checked, context_for};
use crate::{Error, Result};

/// Seconds around a candidate's line at which a frame is described: what the line talks about usually happened
/// just before it, the line is the call, and the aftermath follows.
pub const FRAME_OFFSETS_S: [f64; 5] = [-8.0, -4.0, 0.0, 4.0, 8.0];
/// Height of the frames shown to the model, pixels.
pub const FRAME_HEIGHT: u32 = 448;
/// Room kept in the context for one frame, tokens: a frame of that height is some hundreds, more in some models
/// (the provider makes room when a model needs more).
const FRAME_TOKENS: usize = 800;
/// The most the model may write about one frame, tokens.
const FRAME_OUTPUT_TOKENS: u32 = 220;
/// Lines in a row, from the first one asked, that may get no description before the describer stops asking: a
/// model that describes none of them won't describe the rest, and each try takes its full time.
const GIVE_UP_AFTER: usize = 3;

/// What the describer is asked to write about each frame. Its lines are all the deciding model knows of the
/// picture: it reports what is there and leaves the judging to the second look.
const DESCRIBE_TASK: &str = "You are a computer vision feature designed specifically to identify individual frames of \
a video. You are to provide additional context for other models to better understand the context of the frame along \
with the transcribed audio. You will report things, people, activities, on-screen graphics overlay and any visual \
information you can obtain of a given frame.";

/// What was on screen around the candidates' lines, as the describer put it.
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
}

/// Where the pictures come from and which model reads them.
pub struct ScreenSource<'a> {
    /// The video's frame at a time (seconds), as a JPEG.
    pub frame: &'a (dyn Fn(f64) -> BoxFuture<'static, Result<Vec<u8>>> + Sync),
    /// The model that reads pictures, in the runtime the language model runs in.
    pub model: String,
    /// Where the video ends, seconds (0 = unknown): no frame is asked for past it.
    pub end_s: f64,
}

/// The times of the frames around a line that starts at `at`, kept inside the video.
fn frame_times(at: f64, end_s: f64) -> Vec<f64> {
    let last = if end_s > 0.0 { (end_s - 0.5).max(0.0) } else { f64::INFINITY };
    FRAME_OFFSETS_S.iter().map(|offset| (at + offset).clamp(0.0, last)).collect()
}

/// The reply's name for the frame shown `i`th (from 0). A model left to list its frames writes such names itself,
/// sometimes in place of a description: as the reply's keys they can't take a frame's place.
fn frame_name(i: usize) -> String {
    format!("frame_{}", i + 1)
}

/// One line of the describer's log: the frames around a line, described.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Seen {
    /// Start of the candidate's line, seconds.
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
    /// Start of the candidate's line, seconds.
    pub at: f64,
    /// What each frame showed, in the order shown; empty when there is no description (`error` says why).
    pub frames: &'a [String],
    /// Why the line has no description: a frame that couldn't be read, or a reply that stayed invalid.
    pub error: Option<String>,
    /// Time the frames and the model took, when asked now (none: from an earlier run's log).
    pub millis: Option<u64>,
}

/// What a run of the describer did.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DescribeTotals {
    /// Lines whose frames have a description (asked now or found in the log).
    pub described: usize,
    pub input_tokens: u64,
    pub output_tokens: u64,
}

pub struct Describer<'a> {
    pub provider: &'a dyn LlmProvider,
    pub source: &'a ScreenSource<'a>,
    pub criteria: &'a Criteria,
    /// Checked before each model call; what was described stays in the log.
    pub cancel: CancelToken,
}

impl Describer<'_> {
    fn system_prompt(&self) -> String {
        let about = match self.criteria.context.trim() {
            "" => String::new(),
            context => format!(" About this video: {context}"),
        };
        format!(
            "You are shown {} frames from a recorded video, in the order they were shown. {DESCRIBE_TASK} Describe \
             each frame under its name: {} is the first shown.{about}",
            FRAME_OFFSETS_S.len(),
            frame_name(0)
        )
    }

    /// The reply's JSON Schema: a description under each frame's name, in the order shown.
    fn schema() -> Value {
        let names: Vec<String> = (0..FRAME_OFFSETS_S.len()).map(frame_name).collect();
        let described: serde_json::Map<String, Value> =
            names.iter().map(|name| (name.clone(), json!({ "type": "string" }))).collect();
        json!({ "type": "object", "properties": described, "required": names, "additionalProperties": false })
    }

    /// File name of the describer's resumable log: the model, and a fingerprint of what it is asked and shown.
    pub fn log_name(&self) -> String {
        let shown = format!("{FRAME_OFFSETS_S:?} {FRAME_HEIGHT} {}", Self::schema());
        let print = fnv1a(&[&self.source.model, &self.system_prompt(), &shown]);
        format!("screen-{}-{}.jsonl", file_safe(&self.source.model), &format!("{print:016x}")[..8])
    }

    /// Refuses a model that cannot read pictures (asked of its runtime), before anything is shown to it.
    pub async fn ready(&self) -> Result<()> {
        let model = &self.source.model;
        if self.provider.sees(model).await? {
            return Ok(());
        }
        let message = format!("{model} can't read pictures: choose a vision model, or turn off reading the screen");
        Err(Error::Provider { provider: self.provider.config().name.clone(), message })
    }

    /// Describes the frames around each of the line starts `ats` (seconds, each once) and returns what was on
    /// screen at them. Descriptions go to the log at `log` as they come, so a stopped run resumes and a later run
    /// asks nothing. A line whose frames can't be read, or whose reply stays invalid after the retry, is left
    /// without a description (and asked about again by a later run): its second look reads the transcript alone.
    /// A model that has described nothing by the time the first few lines were tried is not asked about the rest.
    pub async fn run(
        &self,
        ats: &[f64],
        log: Option<&Path>,
        on_line: &(dyn Fn(DescribeDone<'_>) + Sync),
    ) -> Result<(Screen, DescribeTotals)> {
        self.ready().await?;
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
        let (system, n) = (self.system_prompt(), FRAME_OFFSETS_S.len());
        let max_output_tokens = FRAME_OUTPUT_TOKENS * n as u32;
        // One context size for every request: the instruction, the frames and the answer.
        let context_tokens = context_for(system.len() + n * FRAME_TOKENS * 3, max_output_tokens);
        let complete = |said: &HashMap<String, String>| match (0..n)
            .map(frame_name)
            .find(|name| said.get(name).is_none_or(|text| text.trim().is_empty()))
        {
            Some(name) => Err(format!("{name} has no description")),
            None => Ok(()),
        };
        let (mut screen, mut totals) = (Screen::default(), DescribeTotals::default());
        // Whether the model has described anything (now or in an earlier run), and the lines it failed until then.
        let (mut works, mut failed) = (!done.is_empty(), 0);
        for (index, &at) in ats.iter().enumerate() {
            let times = frame_times(at, self.source.end_s);
            let (frames, error, millis) = match done.get(&Screen::key(at)) {
                Some(seen) => (seen.frames.clone(), None, None),
                None => {
                    if !works && failed >= GIVE_UP_AFTER {
                        break;
                    }
                    self.cancel.check()?;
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
                        complete_checked::<HashMap<String, String>>(self.provider, &req, &complete).await
                    };
                    let (frames, error) = match asked.await {
                        Ok((said, resp)) => {
                            totals.input_tokens += u64::from(resp.input_tokens.unwrap_or(0));
                            totals.output_tokens += u64::from(resp.output_tokens.unwrap_or(0));
                            let tidy = |i: usize| said[&frame_name(i)].split_whitespace().collect::<Vec<_>>().join(" ");
                            let seen = Seen {
                                at,
                                frames: (0..n).map(tidy).collect(),
                                input_tokens: resp.input_tokens,
                                output_tokens: resp.output_tokens,
                            };
                            if let Some((f, path)) = &mut file {
                                let line = serde_json::to_string(&seen)? + "\n";
                                f.write_all(line.as_bytes())
                                    .map_err(|source| Error::Io { path: (*path).into(), source })?;
                            }
                            works = true;
                            (seen.frames, None)
                        }
                        Err(e @ (Error::InvalidReply { .. } | Error::Tool { .. })) => {
                            failed += 1;
                            (vec![], Some(e.to_string()))
                        }
                        Err(e) => return Err(e),
                    };
                    (frames, error, Some(started.elapsed().as_millis() as u64))
                }
            };
            on_line(DescribeDone { index, total: ats.len(), at, frames: &frames, error, millis });
            if !frames.is_empty() {
                totals.described += 1;
                screen.0.insert(Screen::key(at), times.into_iter().zip(frames).collect());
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
        assert_eq!(frame_times(130.0, 600.0), [122.0, 126.0, 130.0, 134.0, 138.0]);
        assert_eq!(frame_times(2.0, 600.0), [0.0, 0.0, 2.0, 6.0, 10.0]);
        assert_eq!(frame_times(597.0, 600.0), [589.0, 593.0, 597.0, 599.5, 599.5]);
        // A video whose length isn't known: nothing to keep them under.
        assert_eq!(frame_times(597.0, 0.0), [589.0, 593.0, 597.0, 601.0, 605.0]);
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
    fn each_frame_is_described_under_its_name() {
        let schema = Describer::schema();
        let names: Vec<&String> = schema["properties"].as_object().unwrap().keys().collect();
        assert_eq!(names, ["frame_1", "frame_2", "frame_3", "frame_4", "frame_5"]);
        assert_eq!(schema["required"], json!(names));
    }

    fn a_frame(t: f64) -> BoxFuture<'static, Result<Vec<u8>>> {
        Box::pin(async move { Ok(format!("frame at {t}").into_bytes()) })
    }

    #[tokio::test]
    async fn a_model_that_describes_nothing_is_not_asked_for_long() {
        // A model that thinks through every token it may write, whatever it is told.
        let (base, log) = mock::serve(Box::new(|path, _| match path {
            "/api/show" => (StatusCode::OK, json!({"capabilities": ["completion", "vision"], "model_info": {}})),
            _ => (
                StatusCode::OK,
                json!({"message": {"content": "", "thinking": "Frame 1 shows"}, "prompt_eval_count": 900,
                       "eval_count": 1100, "done_reason": "length"}),
            ),
        }))
        .await;
        let cfg = ProviderConfig {
            name: "Ollama (local)".into(),
            kind: ProviderKind::Ollama,
            base_url: base,
            keychain_entry: None,
        };
        let provider = cfg.connect(None).unwrap();
        let (source, criteria) = (
            ScreenSource { frame: &a_frame, model: "eyes:8b".into(), end_s: 0.0 },
            crate::profile::Profile::default().criteria,
        );
        let describer =
            Describer { provider: provider.as_ref(), source: &source, criteria: &criteria, cancel: CancelToken::new() };
        let told = std::sync::Mutex::new(Vec::new());
        let on_line = |d: DescribeDone<'_>| told.lock().unwrap().push((d.index, d.error.unwrap_or_default()));
        let (screen, totals) = describer.run(&[10.0, 20.0, 30.0, 40.0, 50.0], None, &on_line).await.unwrap();
        assert!(screen.is_empty() && totals.described == 0);
        // The first lines are tried (each twice, the second time sampled), the others are not.
        let told = told.into_inner().unwrap();
        assert_eq!(told.iter().map(|(index, _)| *index).collect::<Vec<_>>(), [0, 1, 2]);
        assert!(told[0].1.contains("thinks even when asked not to"), "{}", told[0].1);
        let temperatures: Vec<Value> =
            log.bodies("/api/chat").iter().map(|b| b["options"]["temperature"].clone()).collect();
        assert_eq!(temperatures, [json!(0.0), json!(0.5), json!(0.0), json!(0.5), json!(0.0), json!(0.5)]);
    }
}
