//! Jobs: one VOD through the pipeline. Results go to the VOD's output folder (`<VOD name>/` with `Edit/`,
//! `Analysis/` and `Clips/`) and every stage's artifacts to its `Work/` folder, so a job resumes after a crash or a
//! cancel, and the agent API can run single stages. A run saves its results and log in the job file,
//! `<VOD name>.vodstudio`, at the output folder's root; its log is also appended to `Work/run.log` as it goes.

mod export;
mod prepare;
mod project;
mod request;
mod results;
mod stages;
#[cfg(test)]
mod tests;

use std::time::{SystemTime, UNIX_EPOCH};

use self::prepare::prepare_with;
pub use self::prepare::{Prepared, prepare, reusable_transcript};
pub use self::project::{Project, safe_name, segment_label};
use self::project::{open_project, write};
pub use self::request::{RunOptions, RunRequest, SelectionStrategy};
use self::results::save_job;
pub use self::results::{MontageSummary, RunSummary, StageTime, TranscriptInfo, load_results};
pub use self::stages::{Events, JobEvent, Stage};
use self::stages::{Stages, blocking, clock, count, open_log};
use crate::cancel::CancelToken;
use crate::llm::{LlmProvider, ModelRef};
use crate::logging::{LogRecord, RecordKind, error_chain};
use crate::moments::Moment;
use crate::profile::Profile;
use crate::select::{DescribeDone, FRAME_HEIGHT, FRAME_OFFSETS_S, MediaSignals, ScreenSource, Selection, WindowDone};
use crate::{Error, Result};

/// Runs a [`RunRequest`]: connects to its model provider (local runtimes need no key) and runs it.
pub async fn run_request(req: RunRequest, events: Events, cancel: CancelToken) -> Result<(RunSummary, Vec<Moment>)> {
    let provider = req.provider()?.connect(None)?;
    run(&req, provider.as_ref(), &RunOptions { cancel, ..RunOptions::default() }, events).await
}

/// One line about a judged window: its best verdict, the time it took and the tokens it used.
fn describe_window(w: &WindowDone<'_>) -> String {
    let j = w.judged;
    let verdict = match (&j.error, j.verdicts.iter().max_by_key(|v| v.score)) {
        (Some(e), _) => format!("no answer: {e}"),
        (None, Some(v)) if v.category != "none" => {
            format!("{} {} \"{}\" at {}", v.score, v.category, v.title, v.payoff_time)
        }
        (None, Some(v)) => format!("nothing ({})", v.score),
        (None, None) => "nothing".into(),
    };
    let took = match w.millis {
        Some(ms) => format!("{:.1} s", ms as f64 / 1000.0),
        None => "from an earlier run".into(),
    };
    let tokens = match (j.input_tokens, j.output_tokens) {
        (Some(i), Some(o)) => format!(", {i} + {o} tokens"),
        _ => String::new(),
    };
    let tokens = match j.retries {
        0 => tokens,
        1 => format!("{tokens}; sent again once (dropped connection, timeout or busy API)"),
        n => format!("{tokens}; sent again {n} times (dropped connection, timeout or busy API)"),
    };
    format!(
        "window {} of {} ({}-{}): {verdict}; {took}{tokens}",
        w.index + 1,
        w.total,
        clock(w.window.start),
        clock(w.window.end)
    )
}

/// One VOD through the whole pipeline: [`prepare`], then selection and the requested outputs. Stages whose
/// artifacts are already in `Work/` are skipped (the judge's log resumes window by window).
pub async fn run(
    request: &RunRequest,
    provider: &dyn LlmProvider,
    opts: &RunOptions,
    events: Events,
) -> Result<(RunSummary, Vec<Moment>)> {
    let problems = request.problems();
    if !problems.is_empty() {
        return Err(Error::Invalid(problems.join("\n")));
    }
    let project = open_project(request, opts)?;
    let job_file = project.job_file();
    // As the job file keeps it: the VOD's full path, the profile tidied.
    let request = RunRequest { vod: project.vod.clone(), profile: request.profile.tidy(), ..request.clone() };
    let stages = Stages::new(events.clone(), open_log(&project, "run", &events)?);
    stages.log.write(LogRecord::new(None, RecordKind::Detail, "Settings").with_data(serde_json::to_value(&request)?));
    let result = run_stages(&request, provider, opts, project, &stages).await;
    if let Err(e) = &result {
        let selecting = stages.current() == Some(Stage::Select);
        stages.stopped(e);
        if selecting {
            release(provider, &request.profile.model, &stages).await;
            if let Some(eyes) = second_model(&request.profile) {
                release(provider, eyes, &stages).await;
            }
        }
        // What happened stays in the job file, even when the run didn't finish.
        if let Err(save) = save_job(&job_file, None, &stages.log) {
            stages.warn(format!("couldn't save {}: {}", job_file.display(), error_chain(&save)));
        }
    }
    result
}

/// The profile's model for the pictures, when it is another than its language model.
fn second_model(profile: &Profile) -> Option<&ModelRef> {
    profile.vision_model().filter(|eyes| **eyes != profile.model)
}

/// Asks the model's runtime to free its memory now that selection is over.
async fn release(provider: &dyn LlmProvider, model: &ModelRef, stages: &Stages) {
    match provider.release(&model.model).await {
        Ok(true) => stages.detail(Stage::Select, format!("unloaded {model} (its memory is free again)")),
        Ok(false) => {}
        Err(e) => stages.warn(format!("couldn't unload {model}: {}", error_chain(&e))),
    }
}

async fn run_stages(
    request: &RunRequest,
    provider: &dyn LlmProvider,
    opts: &RunOptions,
    project: Project,
    stages: &Stages,
) -> Result<(RunSummary, Vec<Moment>)> {
    let profile = &request.profile;
    let Prepared { project, media, transcript, envelope, segment } =
        prepare_with(project, request, opts, stages).await?;
    let loudness = envelope.loudness();

    opts.cancel.check()?;
    stages.start(Stage::Select);
    let address = &provider.config().base_url;
    stages.note(format!("Finding moments with {} at {address} (first request loads it)", profile.model));
    // A second look that reads the screen: frames come from the VOD, off the async threads.
    let frame = |t: f64| -> futures_util::future::BoxFuture<'static, Result<Vec<u8>>> {
        let (tools, vod) = (opts.tools.clone(), project.vod.clone());
        Box::pin(blocking(move || tools.frame(&vod, t, FRAME_HEIGHT)))
    };
    let screen = match (profile.vision_model(), &media.video) {
        (Some(eyes), Some(_)) => {
            stages.note(format!("Second looks read the screen: {eyes} describes frames around each pick"));
            Some(ScreenSource { frame: &frame, model: eyes.model.clone(), end_s: media.duration_s })
        }
        (Some(_), None) => {
            stages.note("No picture in this file: second looks read the transcript alone");
            None
        }
        (None, _) => None,
    };
    let selection = Selection {
        criteria: &profile.criteria,
        provider,
        model: profile.model.clone(),
        strategy: profile.strategy.clone(),
        rank: profile.rank.clone(),
        check: profile.check,
        screen,
        trim: profile.trim.clone(),
        temperature: profile.temperature as f32,
        cancel: opts.cancel.clone(),
    };
    let signals = MediaSignals {
        loudness: Some(&loudness),
        envelope: Some(&envelope),
        frame_rate: media.video.as_ref().map(|v| v.frame_rate),
        // Cuts stay inside the segment when there is one.
        start_s: segment.map_or(0.0, |s| s.start),
        duration_s: segment.map_or(media.duration_s, |s| s.end),
    };
    // Whether the model was asked anything this time (else all verdicts came from an earlier run's log).
    let asked = std::sync::atomic::AtomicBool::new(false);
    let on_window = |w: WindowDone<'_>| {
        let done = w.index + 1;
        if w.millis.is_some() {
            asked.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        if w.index == 0 {
            let context = w.context_tokens;
            stages.detail(Stage::Select, format!("{} windows to judge, {context} tokens of context each", w.total));
        }
        let j = w.judged;
        let data = serde_json::json!({
            "window": done, "windows": w.total, "start_s": w.window.start, "end_s": w.window.end,
            "millis": w.millis, "input_tokens": j.input_tokens, "output_tokens": j.output_tokens, "retries": j.retries,
        });
        stages.detail_data(Stage::Select, describe_window(&w), data);
        let detail = Some(format!("window {done} of {}", w.total));
        stages.progress(Stage::Select, done as f32 / w.total.max(1) as f32, detail);
    };
    // Whether the model for the pictures was shown anything this time.
    let shown = std::sync::atomic::AtomicBool::new(false);
    let on_seen = |d: DescribeDone<'_>| {
        if d.millis.is_some() {
            shown.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let done = d.index + 1;
        let took = match d.millis {
            Some(ms) => format!("{:.1} s", ms as f64 / 1000.0),
            None => "from an earlier run".into(),
        };
        // The frame at the line stands for the others in the log's text; all of them are in its data.
        let at_line = FRAME_OFFSETS_S.iter().position(|offset| *offset == 0.0).and_then(|i| d.frames.get(i));
        let said = match (&d.error, at_line) {
            (Some(e), _) => format!("no description ({e})"),
            (None, Some(frame)) => frame.clone(),
            (None, None) => "no description".into(),
        };
        let data = serde_json::json!({ "at_s": d.at, "millis": d.millis, "frames": d.frames });
        let text = format!("on screen {done} of {} [{}]: {said}; {took}", d.total, clock(d.at));
        stages.detail_data(Stage::Select, text, data);
        let detail = Some(format!("frames for pick {done} of {}", d.total));
        stages.progress(Stage::Select, done as f32 / d.total.max(1) as f32, detail);
    };
    let on_check = |c: crate::select::CheckDone<'_>| {
        if c.millis.is_some() {
            asked.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let detail = Some(format!("second look {} of {}", c.index + 1, c.total));
        stages.progress(Stage::Select, (c.index + 1) as f32 / c.total.max(1) as f32, detail);
        let said = &c.checked;
        let verdict = match (c.kept, said.skip.as_str()) {
            (true, _) => format!("agreed ({} {})", said.category, said.score),
            (false, "none") => format!("for review ({} {} on a second look)", said.category, said.score),
            (false, skip) => format!("for review (Skip item {skip})"),
        };
        let at = clock(c.pick.quote_span.start);
        stages.detail(
            Stage::Select,
            format!("second look {} of {} [{at}]: {verdict}: {}", c.index + 1, c.total, said.what_happens),
        );
    };
    let (moments, report) =
        selection.run_with(&transcript, signals, Some(&project.work), &on_window, &on_check, &on_seen).await?;
    write(&project.path(Project::MOMENTS), serde_json::to_string_pretty(&moments)?.as_bytes())?;
    let r = &report;
    stages.detail(
        Stage::Select,
        format!(
            "{} ({} without an answer), {}, {} at {}+, {} found in transcript, {} after merging; {} + {} \
             tokens",
            count(r.windows, "window"),
            r.failed_windows,
            count(r.verdicts, "verdict"),
            count(r.candidates, "candidate"),
            profile.rank.min_score,
            r.grounded,
            count(r.moments, "moment"),
            r.input_tokens,
            r.output_tokens
        ),
    );
    if r.checked > 0 {
        let doubted = count(r.check_doubted, "candidate");
        let screen = match r.described {
            0 => String::new(),
            n => format!("; {} read with what was on screen", count(n, "line")),
        };
        stages.detail(
            Stage::Select,
            format!("second look: {} checked, {doubted} set aside for review{screen}", r.checked),
        );
        if let Some(eyes) = selection.screen.as_ref().filter(|_| r.described == 0) {
            let model = &eyes.model;
            stages.warn(format!(
                "{model} described no frames (why is in the lines above): second looks read the transcript alone"
            ));
        }
    }
    for u in &r.ungrounded {
        stages.detail(
            Stage::Select,
            format!(
                "not in transcript (window {}, {} {}): \"{}\"",
                clock(u.window),
                u.score,
                u.category,
                u.payoff_line
            ),
        );
    }
    if asked.into_inner() {
        release(provider, &profile.model, stages).await;
    }
    if let Some(eyes) = second_model(profile).filter(|_| shown.into_inner()) {
        release(provider, eyes, stages).await;
    }
    stages.finish(Stage::Select);

    let (outputs, montage) =
        export::write_outputs(profile, &project, &media, &transcript, &moments, opts, stages).await?;

    let words = transcript.segments.iter().map(|s| s.words.len()).sum();
    let summary = RunSummary {
        vodstudio: crate::VERSION.into(),
        finished_unix: SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()),
        vod: project.vod.clone(),
        output_dir: project.root.clone(),
        work_dir: project.work.clone(),
        media,
        transcript: TranscriptInfo { model: transcript.model.clone(), segments: transcript.segments.len(), words },
        selection: report,
        moments: moments.len(),
        montage,
        outputs,
        stages: stages.times(),
        request: Some(request.clone()),
        job_file: Some(project.job_file()),
    };
    let montage = match &summary.montage {
        Some(m) => format!("; montage runs {} with {}", clock(m.airtime_s), count(m.moments, "moment")),
        None => String::new(),
    };
    stages.note(format!("Saved results and log in {}", project.job_file().display()));
    let memory = match (stages.started_mb(), crate::resources::process_memory_mb()) {
        (Some(start), Some(now)) => format!("; VODStudio's memory {now} MB, {start} MB when the run started"),
        _ => String::new(),
    };
    stages.record(None, RecordKind::Done, format!("Finished: {}{montage}{memory}", count(summary.moments, "moment")));
    save_job(&project.job_file(), Some((&summary, &moments)), &stages.log)?;
    Ok((summary, moments))
}
