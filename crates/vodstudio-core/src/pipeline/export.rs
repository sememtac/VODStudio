//! The export stage: timelines, moment lists and transcript files, as the profile asks.

use std::path::{Path, PathBuf};

use super::project::{Project, create_dir, write};
use super::request::RunOptions;
use super::results::MontageSummary;
use super::stages::{Stage, Stages, blocking};
use crate::Result;
use crate::media::{FrameRate, MediaInfo};
use crate::moments::Moment;
use crate::output::{OutputRequest, TextFormat, moments_csv, moments_markdown};
use crate::profile::Profile;
use crate::senses::nothing_heard;
use crate::timeline::{Bumper, BumperSource, Fcp7Xml, Timeline, TimelineExporter, TimelineFormat};
use crate::transcript::{Transcript, TranscriptFormat};

/// The outputs the profile asks for, written to the project's `Edit/` and `Analysis/`: their paths, and the
/// montage's summary when one was made.
pub(super) async fn write_outputs(
    profile: &Profile,
    project: &Project,
    media: &MediaInfo,
    transcript: &Transcript,
    moments: &[Moment],
    opts: &RunOptions,
    stages: &Stages,
) -> Result<(Vec<PathBuf>, Option<MontageSummary>)> {
    stages.start(Stage::Export);
    // What the run went without: the lists say it, and nothing heard leaves no transcript to write.
    let lost = stages.lost();
    let stem = project.name();
    let (edit, analysis) = (project.edit(), project.analysis());
    let rate = media.video.as_ref().map(|v| v.frame_rate).unwrap_or(FrameRate { num: 30, den: 1 });
    let (mut outputs, mut montage) = (vec![], None);
    for output in &profile.outputs {
        let path = match output {
            OutputRequest::Transcript { .. } if nothing_heard(&lost) => {
                stages.note("No transcript file: nothing was heard");
                continue;
            }
            OutputRequest::Transcript { format } => {
                let ext = match format {
                    TranscriptFormat::Srt => "srt",
                    TranscriptFormat::Vtt => "vtt",
                    TranscriptFormat::Txt => "txt",
                    TranscriptFormat::Json => "json",
                };
                create_dir(&analysis)?;
                let path = analysis.join(format!("transcript.{ext}"));
                write(&path, transcript.export(*format)?.as_bytes())?;
                path
            }
            OutputRequest::Text { format } => {
                let (ext, text) = match format {
                    TextFormat::Markdown => ("md", moments_markdown(&format!("{stem}: moments"), moments, rate, &lost)),
                    TextFormat::Csv => ("csv", moments_csv(moments, rate)),
                    TextFormat::Json => ("json", serde_json::to_string_pretty(&moments)?),
                };
                create_dir(&analysis)?;
                let path = analysis.join(format!("moments.{ext}"));
                write(&path, text.as_bytes())?;
                path
            }
            OutputRequest::Selects { format, gap_s } => {
                create_dir(&edit)?;
                let timeline = Timeline::selects(&format!("{stem} selects"), media, moments, *gap_s)?;
                export_timeline(&timeline, *format, &edit.join(format!("{stem}_selects.xml")))?
            }
            OutputRequest::Montage { target_s, format, bumper } => {
                let highlights: Vec<Moment> = moments.iter().filter(|m| m.highlight).cloned().collect();
                if highlights.is_empty() {
                    stages.note("No highlight moments, so no montage (only highlight categories go in it)");
                    continue;
                }
                let bumper_media = match &bumper.source {
                    BumperSource::None => None,
                    BumperSource::File { path } => {
                        let (tools, path) = (opts.tools.clone(), path.clone());
                        Some(blocking(move || tools.probe(&path)).await?)
                    }
                };
                let b = bumper_media.as_ref().map(|m| Bumper {
                    media: m,
                    length_s: bumper.length_s,
                    at_ends: bumper.at_ends,
                });
                create_dir(&edit)?;
                let timeline = Timeline::montage(&format!("{stem} montage"), media, &highlights, *target_s, b)?;
                let n = timeline.markers.len();
                montage = Some(MontageSummary { moments: n, airtime_s: timeline.duration_s() });
                export_timeline(&timeline, *format, &edit.join(format!("{stem}_montage.xml")))?
            }
        };
        if !outputs.contains(&path) {
            outputs.push(path);
        }
    }
    for path in &outputs {
        stages.detail(Stage::Export, format!("wrote {}", path.strip_prefix(&project.root).unwrap_or(path).display()));
    }
    stages.finish(Stage::Export);
    Ok((outputs, montage))
}

fn export_timeline(timeline: &Timeline, format: TimelineFormat, path: &Path) -> Result<PathBuf> {
    let exporter = match format {
        TimelineFormat::Fcp7Xml => Fcp7Xml,
    };
    let path = path.with_extension(exporter.file_extension());
    let mut bytes = Vec::new();
    exporter.export(timeline, &mut bytes)?;
    write(&path, &bytes)?;
    Ok(path)
}
