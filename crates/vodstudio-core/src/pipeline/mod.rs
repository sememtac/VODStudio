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
use self::project::{create_dir, open_project, write};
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
use crate::select::{
    DescribeDone, Describer, FRAME_HEIGHT, FRAMES, MediaSignals, ScreenSource, Selection, WindowDone, can_see,
    watch_times,
};
use crate::senses::{Lead, Lost, Sense, nothing_heard};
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
    // A run's job file and outputs go in the output folder.
    create_dir(&project.root)?;
    let job_file = project.job_file();
    // As the job file keeps it: the VOD's full path, the profile tidied.
    let request = RunRequest { vod: project.vod.clone(), profile: request.profile.tidy(), ..request.clone() };
    let stages = Stages::new(events.clone(), open_log(&project, "run", &events)?);
    stages.log.write(LogRecord::new(None, RecordKind::Detail, "Settings").with_data(serde_json::to_value(&request)?));
    // The model for the pictures runs where it is set up: in the language model's runtime (one connection for both)
    // or in one of its own. One that can't be reached is seeing lost, said when the picture is first asked for.
    let own_eyes = request.vision_provider().and_then(|config| config.map(|c| c.connect(None)).transpose());
    let result = run_stages(&request, provider, &own_eyes, opts, project, &stages).await;
    if let Err(e) = &result {
        let selecting = stages.current() == Some(Stage::Select);
        stages.stopped(e);
        if selecting {
            release(provider, &request.profile.model, &stages).await;
            if let Some((runtime, eyes)) = eyes_to_release(&request.profile, provider, &own_eyes) {
                release(runtime, eyes, &stages).await;
            }
        }
        // What happened stays in the job file, even when the run didn't finish.
        if let Err(save) = save_job(&job_file, None, &stages.log) {
            stages.warn(format!("couldn't save {}: {}", job_file.display(), error_chain(&save)));
        }
    }
    result
}

/// Why a run that heard nothing and saw nothing stops: there is nothing to decide on.
fn nothing_perceived(lost: &[Lost], vision_set: bool) -> Error {
    let why: Vec<String> =
        lost.iter().filter(|l| l.whole).map(|l| format!("{} lost: {}", l.sense.name(), l.reason)).collect();
    let way_out = if vision_set {
        "Set one of them right and run again."
    } else {
        "No vision model is set to watch the picture in its place: set the speech side right, or pick a vision \
         model, and run again."
    };
    Error::Invalid(format!("Nothing to judge. {}. {way_out}", why.join(". ")))
}

/// The runtime of the profile's model for the pictures, and the model, when it has memory of its own to free:
/// another model than the language model, or one in a runtime of its own.
fn eyes_to_release<'a>(
    profile: &'a Profile,
    provider: &'a dyn LlmProvider,
    own: &'a Result<Option<Box<dyn LlmProvider>>>,
) -> Option<(&'a dyn LlmProvider, &'a ModelRef)> {
    let eyes = profile.vision_model()?;
    match own {
        Ok(Some(runtime)) => Some((runtime.as_ref(), eyes)),
        Ok(None) if *eyes != profile.model => Some((provider, eyes)),
        _ => None,
    }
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
    own_eyes: &Result<Option<Box<dyn LlmProvider>>>,
    opts: &RunOptions,
    project: Project,
    stages: &Stages,
) -> Result<(RunSummary, Vec<Moment>)> {
    let profile = &request.profile;
    let Prepared { project, media, transcript, envelope, segment, .. } =
        prepare_with(project, request, opts, stages).await?;
    let loudness = (!envelope.db.is_empty()).then(|| envelope.loudness());

    opts.cancel.check()?;
    stages.start(Stage::Select);
    let address = &provider.config().base_url;
    stages.note(format!("Finding moments with {} at {address} (first request loads it)", profile.model));
    // Seeing: frames come from the VOD, off the async threads, for a model its runtime says reads pictures. A
    // model that can't, like a file without a picture, is seeing lost: said now, before anything is judged.
    let frame = |t: f64| -> futures_util::future::BoxFuture<'static, Result<Vec<u8>>> {
        let (tools, vod) = (opts.tools.clone(), project.vod.clone());
        Box::pin(blocking(move || tools.frame(&vod, t, FRAME_HEIGHT)))
    };
    let mut screen = None;
    if let Some(eyes) = profile.vision_model() {
        // Where it runs: the language model's runtime, or its own (an address it couldn't be reached at, said).
        let runtime: std::result::Result<&dyn LlmProvider, String> = match own_eyes {
            Ok(Some(runtime)) => {
                stages.note(format!("Pictures go to {eyes} at {}", runtime.config().base_url));
                Ok(runtime.as_ref())
            }
            Ok(None) => Ok(provider),
            Err(e) => Err(format!("{eyes} can't be reached: {}", error_chain(e))),
        };
        let seen = match (&media.video, runtime) {
            (None, _) => Err("this file has no picture".to_string()),
            (Some(_), Err(why)) => Err(why),
            (Some(_), Ok(runtime)) => match can_see(runtime, &eyes.model).await {
                Ok(()) => Ok(runtime),
                Err(Error::Cancelled) => return Err(Error::Cancelled),
                Err(e) => Err(error_chain(&e)),
            },
        };
        match seen {
            Err(why) => stages.lose(Lost::whole(Sense::See, why)),
            Ok(runtime) => {
                if profile.check.on && profile.check.screen {
                    stages.note(format!("Second looks read the screen: {eyes} describes frames around each pick"));
                }
                let model = eyes.model.clone();
                screen = Some(ScreenSource { frame: &frame, model, provider: runtime, end_s: media.duration_s });
            }
        }
    }
    let signals = MediaSignals {
        loudness: loudness.as_ref(),
        envelope: (!envelope.db.is_empty()).then_some(&envelope),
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
    let eyes_asked = std::sync::atomic::AtomicBool::new(false);
    let report_frames = |what: &str, d: DescribeDone<'_>| {
        if d.millis.is_some() {
            eyes_asked.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let done = d.index + 1;
        let took = match d.millis {
            Some(ms) => format!("{:.1} s", ms as f64 / 1000.0),
            None => "from an earlier run".into(),
        };
        // The frame at the line stands for the others in the log's text; all of them are in its data.
        let said = match (&d.error, d.frames.get(FRAMES / 2)) {
            (Some(e), _) => format!("no description ({e})"),
            (None, Some(frame)) => frame.clone(),
            (None, None) => "no description".into(),
        };
        let data = serde_json::json!({ "at_s": d.at, "millis": d.millis, "frames": d.frames });
        let text = format!("on screen {done} of {} [{}]: {said}; {took}", d.total, clock(d.at));
        stages.detail_data(Stage::Select, text, data);
        let detail = Some(format!("frames for {what} {done} of {}", d.total));
        stages.progress(Stage::Select, done as f32 / d.total.max(1) as f32, detail);
    };
    let on_seen = |d: DescribeDone<'_>| report_frames("pick", d);

    // Which sense leads is the profile's choice (fold 19), as far as its senses are there: one that is lost hands
    // the lead to the other, and with neither there is nothing to decide on. What was shown leads only once the
    // whole video has been watched: the describer's lines are then a timeline of their own.
    let heard = !nothing_heard(&stages.lost());
    let mut shown = None;
    // Tokens the watch took, counted with the selection's: a user of an API pays for the pictures.
    let mut watch_tokens = (0, 0);
    if let (Some(source), true) = (&screen, profile.lead.with(heard, screen.is_some()).is_some_and(Lead::watches)) {
        let (eyes, every) = (&source.model, profile.seeing.every_s);
        let why = if heard { "" } else { "Nothing was heard: " };
        stages.note(format!("{why}{eyes} watches the picture, a frame every {every} s"));
        let watcher = Describer {
            source,
            criteria: &profile.criteria,
            instruction: &profile.seeing.instruction,
            every_s: every,
            cancel: opts.cancel.clone(),
        };
        let ats = watch_times(signals.start_s, signals.duration_s, every);
        let log = project.work.join(watcher.log_name());
        let (seen, totals) = watcher.run(&ats, Some(&log), &|d| report_frames("stretch", d)).await?;
        watch_tokens = (totals.input_tokens, totals.output_tokens);
        if let Some(unseen) = totals.lost(ats.len()) {
            stages.lose(unseen);
        }
        let seen = seen.transcript(every, eyes);
        let seen = match segment {
            Some(part) => seen.within(part),
            None => seen,
        };
        if !seen.segments.is_empty() {
            shown = Some(seen);
        }
    }
    let Some(lead) = profile.lead.with(heard, shown.is_some()) else {
        return Err(nothing_perceived(&stages.lost(), profile.vision_model().is_some()));
    };
    if lead != profile.lead {
        let asked = profile.lead.reads();
        stages.note(format!("First pass reads {}, not {asked}: the other sense was lost", lead.reads()));
    }
    let selection = Selection {
        criteria: &profile.criteria,
        provider,
        model: profile.model.clone(),
        strategy: profile.strategy.clone(),
        rank: profile.rank.clone(),
        check: profile.check,
        screen,
        lead,
        shown: shown.as_ref(),
        instruction: &profile.seeing.instruction,
        trim: profile.trim.clone(),
        temperature: profile.temperature as f32,
        cancel: opts.cancel.clone(),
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
    let (moments, mut report, unseen) =
        selection.run_with(&transcript, signals, Some(&project.work), &on_window, &on_check, &on_seen).await?;
    report.input_tokens += watch_tokens.0;
    report.output_tokens += watch_tokens.1;
    if report.watched > 0 {
        let lines = count(report.watched, "line");
        stages.detail(Stage::Select, format!("first pass read {}: {lines} of what was shown", lead.reads()));
    }
    for sense in unseen {
        stages.lose(sense);
    }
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
    if r.checked > 0 || r.check_unanswered > 0 {
        let doubted = count(r.check_doubted, "candidate");
        let unanswered = match r.check_unanswered {
            0 => String::new(),
            n => format!("; {} without an answer, kept as first judged", count(n, "candidate")),
        };
        let screen = match r.described {
            0 => String::new(),
            n => format!("; {} read with what was on screen", count(n, "line")),
        };
        stages.detail(
            Stage::Select,
            format!("second look: {} checked, {doubted} set aside for review{unanswered}{screen}", r.checked),
        );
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
    if let Some((runtime, eyes)) = eyes_to_release(profile, provider, own_eyes).filter(|_| eyes_asked.into_inner()) {
        release(runtime, eyes, stages).await;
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
        lost: stages.lost(),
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
    // What the run went without is the last thing it says, too.
    let without: String = summary
        .lost
        .iter()
        .map(|l| format!("; {} {}", l.sense.name().to_lowercase(), if l.whole { "lost" } else { "lost in part" }))
        .collect();
    let moments_found = count(summary.moments, "moment");
    stages.record(None, RecordKind::Done, format!("Finished: {moments_found}{montage}{without}{memory}"));
    save_job(&project.job_file(), Some((&summary, &moments)), &stages.log)?;
    Ok((summary, moments))
}
