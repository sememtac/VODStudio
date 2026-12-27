//! What a run is asked to do: a profile applied to a VOD, and what it checks before it starts.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::cancel::CancelToken;
use crate::llm::ProviderConfig;
use crate::media::MediaTools;
use crate::moments::Span;
use crate::output::OutputRequest;
use crate::profile::Profile;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum SelectionStrategy {
    /// The model judges short overlapping windows; works with small local models and gives tight cuts.
    WindowJudge { window_s: f64, hop_s: f64, picks_per_window: u32 },
    /// The model reads long chunks and returns a shortlist of each; needs a large context window.
    ChunkReader {
        chunk_tokens: u32,
        overlap_s: f64,
        #[serde(default = "default_shortlist")]
        shortlist: u32,
    },
}

fn default_shortlist() -> u32 {
    15
}

impl Default for SelectionStrategy {
    fn default() -> Self {
        // Two picks a window: with one, a window that holds two moments loses one (docs/ARCHITECTURE.md, fold 25).
        Self::WindowJudge { window_s: 120.0, hop_s: 60.0, picks_per_window: 2 }
    }
}

/// What a run needs besides its request: the machine's state, not settings.
#[derive(Debug, Clone, Default)]
pub struct RunOptions {
    /// Where the stages' artifacts go; `None` = `Work/` in the output folder.
    pub work_dir: Option<PathBuf>,
    pub tools: MediaTools,
    pub cancel: CancelToken,
}

/// What a run does: a profile applied to a VOD, or a part of it. JSON: what the desktop app sends, `vodstudio job`
/// reads and the job file keeps, with the profile's fields next to the VOD's.
#[derive(Debug, Clone, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct RunRequest {
    pub vod: PathBuf,
    /// The job's name, which its output folder, job file and timelines take; none = the VOD's (with the part of it,
    /// for a segment).
    #[serde(default)]
    pub job_name: Option<String>,
    /// Only this part of the VOD (VOD time); none = all of it.
    #[serde(default)]
    pub segment: Option<Span>,
    /// Results go to `<output_base>/<job name>/`; none = next to the VOD.
    #[serde(default)]
    pub output_base: Option<PathBuf>,
    /// Use this transcript instead of transcribing (copied into `Work/`).
    #[serde(default)]
    pub transcript: Option<PathBuf>,
    /// Where speech models are kept; none = `VODSTUDIO_MODELS` or the OS's local data folder.
    #[serde(default)]
    pub models_dir: Option<PathBuf>,
    #[serde(flatten)]
    pub profile: Profile,
}

impl RunRequest {
    pub fn provider(&self) -> Result<ProviderConfig> {
        ProviderConfig::resolve(&self.profile.model.provider, self.profile.base_url.as_deref())
    }

    /// Where the vision model runs when it isn't the language model's runtime: its provider at its address
    /// (`Profile::vision_base_url`, else the language model's address when the provider is the same). None: no
    /// model reads pictures in this run, or it runs where the language model does (one connection for both).
    pub fn vision_provider(&self) -> Result<Option<ProviderConfig>> {
        let Some(eyes) = self.profile.vision_model() else { return Ok(None) };
        let address = match self.profile.vision_base_url.as_deref() {
            Some(url) => Some(url),
            None if eyes.provider == self.profile.model.provider => self.profile.base_url.as_deref(),
            None => None,
        };
        let eyes = ProviderConfig::resolve(&eyes.provider, address)?;
        let language = self.provider()?;
        let url = |c: &ProviderConfig| c.base_url.trim().trim_end_matches('/').to_string();
        Ok((eyes.kind != language.kind || url(&eyes) != url(&language)).then_some(eyes))
    }

    /// What keeps this request from running, a sentence each, as the app lists them (none: it can run). The
    /// profile is checked as a run tidies it.
    pub fn problems(&self) -> Vec<String> {
        let p = self.profile.tidy();
        let mut out = p.criteria.problems();
        let mut check = |ok: bool, problem: &str| {
            if !ok {
                out.push(problem.to_string());
            }
        };
        check(self.vod.is_file(), &format!("VOD not found: {}", self.vod.display()));
        if let Some(name) = self.job_name.as_deref().filter(|n| !n.trim().is_empty()) {
            check(super::safe_name(name).is_some(), "Job name has nothing a file name can use.");
        }
        if let Some(s) = self.segment {
            check(s.start >= 0.0 && s.end > s.start, "Part of VOD must end after it starts.");
        }
        match &self.transcript {
            Some(path) if path.as_os_str().is_empty() => check(false, "Choose a transcript file."),
            Some(path) => check(path.is_file(), &format!("Transcript file not found: {}", path.display())),
            None => match crate::models::SpeechFile::parse(&p.speech.model) {
                Err(_) => check(false, &format!("Unknown speech model {:?}.", p.speech.model)),
                Ok(m) => {
                    let dir = self.models_dir.clone().unwrap_or_else(crate::models::models_dir);
                    let language = p.speech.language.as_deref().unwrap_or("auto");
                    match m.english_only(&dir) {
                        None => check(false, &format!("{} isn't downloaded: download it in Settings.", m.id())),
                        Some(english_only) => {
                            let english = !english_only || language == "en" || language == "auto";
                            let why = format!("{} hears English only: pick English, or another speech model.", m.id());
                            check(english, &why);
                        }
                    }
                }
            },
        }
        check(!p.model.model.trim().is_empty(), "Pick a model.");
        check(self.provider().is_ok(), "Enter server address.");
        match &p.strategy {
            SelectionStrategy::WindowJudge { window_s, hop_s, picks_per_window } => {
                check(*window_s > 0.0 && *hop_s > 0.0, "Window length and step must be more than 0 s.");
                check(*picks_per_window >= 1, "Picks per window must be at least 1.");
            }
            SelectionStrategy::ChunkReader { chunk_tokens, overlap_s, shortlist } => {
                check(*chunk_tokens >= 1000, "Chunks must be at least 1000 tokens.");
                check(*overlap_s >= 0.0, "Chunk overlap can't be negative.");
                check(*shortlist >= 1, "Shortlist must have at least 1 moment.");
            }
        }
        check((1..=5).contains(&p.rank.min_score), "Lowest score kept must be 1-5.");
        check(p.rank.dedupe_s >= 0.0, "Merge distance can't be negative.");
        check(p.trim.min_len_s < p.trim.max_len_s, "Shortest cut must be shorter than longest.");
        check(p.trim.lead_in_s >= 0.0 && p.trim.tail_s >= 0.0, "Lead-in and time kept after payoff can't be negative.");
        check((0.0..=2.0).contains(&p.temperature), "Temperature must be 0-2.");
        check((1.0..=60.0).contains(&p.seeing.every_s), "Watch pace must be 1-60 s.");
        check(
            RunRequest { profile: p.clone(), ..self.clone() }.vision_provider().is_ok(),
            "Enter vision model's server address.",
        );
        for o in &p.outputs {
            match o {
                OutputRequest::Montage { target_s, .. } => {
                    check(*target_s > 0.0, "Montage length must be more than 0 s.");
                    let highlights = p.criteria.categories.iter().any(|c| c.highlight);
                    check(
                        highlights || p.criteria.categories.is_empty(),
                        "Check at least one category as a highlight, or turn montage off: only highlights go in it.",
                    );
                }
                OutputRequest::Selects { gap_s, .. } => check(*gap_s >= 0.0, "Gap between selects can't be negative."),
                OutputRequest::Text { .. } | OutputRequest::Transcript { .. } => {}
            }
        }
        out
    }
}
