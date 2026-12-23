//! The model catalog: one vocabulary for both kinds of model, language models (they run in Ollama) and speech models
//! (whisper.cpp files VODStudio loads). A search finds models ([`Found`]: a Hugging Face repository, a whisper.cpp
//! family); a found model opens to its variants ([`Variant`]: what installs, each with its size and whether it fits
//! this PC); [`recommended`] is the curated list. Installing and deleting stay with each kind (Ollama's API,
//! [`crate::models`]); the catalog says what there is.

use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::llm::SUGGESTED;
use crate::models::{self, ModelFile, WHISPER_MODELS};
use crate::resources::{Fit, Resources};
use crate::{Error, Result};

const HUGGING_FACE: &str = "https://huggingface.co";

/// Uploaders of model files people rely on, and makers of models that publish their own: a default order, not a
/// judgment (every uploader shows on request). A maker can't be told from a repository alone: anyone publishing a
/// fine-tune of their own names themselves as its base model's owner.
const KNOWN_UPLOADERS: &[&str] = &[
    "unsloth",
    "bartowski",
    "ggml-org",
    "lmstudio-community",
    "Qwen",
    "google",
    "deepseek-ai",
    "mistralai",
    "meta-llama",
    "microsoft",
    "ibm-granite",
    "nvidia",
    "openai",
    "allenai",
    "HuggingFaceTB",
];

/// Hugging Face pipelines that aren't a model to chat with: embeddings, speech, images.
const NOT_LANGUAGE: &[&str] = &[
    "feature-extraction",
    "sentence-similarity",
    "text-ranking",
    "automatic-speech-recognition",
    "text-to-speech",
    "text-to-audio",
    "audio-to-audio",
    "text-to-image",
    "image-to-image",
    "image-classification",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Language,
    Speech,
}

/// Where a model comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    HuggingFace,
    WhisperCpp,
}

/// A model a search found, to open to its variants.
#[derive(Debug, Clone, PartialEq, Serialize, ts_rs::TS)]
#[ts(export)]
pub struct Found {
    pub kind: Kind,
    pub source: Source,
    /// What [`variants`] opens: a Hugging Face repository (`unsloth/Qwen3.5-9B-GGUF`), a speech family (`small`).
    pub name: String,
    /// Who published it.
    pub author: String,
    /// The model it's made from, when it says (Hugging Face's `base_model`).
    pub base_model: Option<String>,
    /// Parameters, from its name (`9B`) or its family.
    pub parameters: Option<String>,
    /// What it takes: text, or images too (Hugging Face's pipeline).
    pub pipeline: Option<String>,
    pub downloads: Option<u64>,
    pub likes: Option<u64>,
    /// From a known uploader of model files, or from the model's maker.
    pub trusted: bool,
    /// What it suits, when there's a note.
    pub note: Option<String>,
    /// Its page.
    pub url: String,
}

/// One installable form of a model: an Ollama tag, a Hugging Face quantization, a speech file.
#[derive(Debug, Clone, PartialEq, Serialize, ts_rs::TS)]
#[ts(export)]
pub struct Variant {
    /// What installs it: an Ollama tag (`qwen3.5:9b`, `hf.co/<repo>:<quant>`) or a speech model id.
    pub id: String,
    /// Download size, bytes.
    pub size: u64,
    pub parameters: Option<String>,
    pub quantization: Option<String>,
    /// Whether it fits this PC with nothing else running.
    pub fit: Fit,
    /// The largest of its list that fits the GPU with room left (`fits_gpu_with_room`), else the smallest that fits.
    pub best: bool,
    /// Ollama can't take it: a quantization split into several files.
    pub installable: bool,
    pub note: Option<String>,
    /// Tried with VODStudio.
    pub tried: bool,
}

fn http() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(30))
        .user_agent(concat!("VODStudio/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(hugging_face)
}

fn hugging_face(e: impl std::fmt::Display) -> Error {
    Error::Provider { provider: "Hugging Face".into(), message: e.to_string() }
}

async fn get(url: &str, query: &[(&str, &str)]) -> Result<String> {
    let url = reqwest::Url::parse_with_params(url, query).map_err(hugging_face)?;
    let resp = http()?.get(url.clone()).send().await.map_err(hugging_face)?;
    if !resp.status().is_success() {
        return Err(hugging_face(format!("{} from {url}", resp.status())));
    }
    resp.text().await.map_err(hugging_face)
}

/// Models of `kind` matching `query`: for language models, Hugging Face's GGUF repositories by downloads (known
/// uploaders and the models' makers first; the rest too with `all`, or when none is trusted); for speech models, the
/// official whisper.cpp families, offline.
pub async fn search(kind: Kind, query: &str, all: bool) -> Result<Vec<Found>> {
    match kind {
        Kind::Speech => Ok(search_speech(query)),
        Kind::Language => {
            let query = [
                ("search", query.trim()),
                ("filter", "gguf"),
                ("sort", "downloads"),
                ("direction", "-1"),
                ("limit", "60"),
            ];
            let body = get(&format!("{HUGGING_FACE}/api/models"), &query).await?;
            parse_search(&body, all)
        }
    }
}

/// A found model's variants, each with whether it fits `pc`: a Hugging Face repository's GGUF quantizations, or a
/// speech family's files.
pub async fn variants(kind: Kind, name: &str, pc: &Resources) -> Result<Vec<Variant>> {
    match kind {
        Kind::Speech => Ok(speech_variants(name, pc)),
        Kind::Language => {
            let repo = checked_repo(name)?;
            let body = get(&format!("{HUGGING_FACE}/api/models/{repo}/tree/main"), &[("recursive", "true")]).await?;
            parse_tree(repo, &body, pc)
        }
    }
}

/// The curated models of `kind`, each with whether it fits `pc`: language ones from [`SUGGESTED`] (the best fit: the
/// highest ranked that fits the GPU, the smaller of a tie), speech ones from the official files' marks.
pub fn recommended(kind: Kind, pc: &Resources) -> Vec<Variant> {
    let mut list: Vec<Variant> = match kind {
        Kind::Language => SUGGESTED
            .iter()
            .map(|m| Variant {
                id: m.id.into(),
                size: m.size,
                parameters: Some(m.parameters.into()),
                quantization: Some(m.quantization.into()),
                fit: pc.fit_capacity(m.size),
                best: false,
                installable: true,
                note: Some(m.note.into()),
                tried: m.tested,
            })
            .collect(),
        Kind::Speech => WHISPER_MODELS.iter().filter(|m| m.recommended()).map(|m| speech_variant(m, pc)).collect(),
    };
    if kind == Kind::Language {
        let pick = SUGGESTED
            .iter()
            .zip(&list)
            .enumerate()
            .filter(|(_, (_, v))| fits_gpu_with_room(v.size, pc))
            .max_by_key(|(_, (m, v))| (m.rank, std::cmp::Reverse(v.size)))
            .map(|(i, _)| i);
        if let Some(i) = pick {
            list[i].best = true;
        }
    }
    list
}

/// `owner/name`, as Hugging Face names repositories: nothing else goes into the URL.
fn checked_repo(name: &str) -> Result<&str> {
    let part = |p: &str| {
        p.starts_with(|c: char| c.is_ascii_alphanumeric())
            && !p.contains("..")
            && p.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c))
    };
    match name.split_once('/') {
        Some((owner, repo)) if part(owner) && part(repo) => Ok(name),
        _ => Err(Error::Invalid(format!("not a Hugging Face repository (owner/name): {name:?}"))),
    }
}

/// Hugging Face's search reply as found models.
fn parse_search(body: &str, all: bool) -> Result<Vec<Found>> {
    #[derive(Deserialize)]
    struct Repo {
        id: String,
        #[serde(default)]
        downloads: Option<u64>,
        #[serde(default)]
        likes: Option<u64>,
        #[serde(default)]
        pipeline_tag: Option<String>,
        #[serde(default)]
        tags: Vec<String>,
    }
    let repos: Vec<Repo> = serde_json::from_str(body).map_err(hugging_face)?;
    let found: Vec<Found> = repos
        .into_iter()
        .filter(|r| r.pipeline_tag.as_deref().is_none_or(|p| !NOT_LANGUAGE.contains(&p)))
        .map(|r| {
            let author = r.id.split('/').next().unwrap_or_default().to_string();
            // `base_model:<owner/name>`; `base_model:quantized:...` and the like say how, not which.
            let base_model = r.tags.iter().find_map(|t| t.strip_prefix("base_model:")).filter(|b| !b.contains(':'));
            Found {
                kind: Kind::Language,
                source: Source::HuggingFace,
                parameters: parameters(r.id.split('/').nth(1).unwrap_or_default()),
                url: format!("{HUGGING_FACE}/{}", r.id),
                trusted: KNOWN_UPLOADERS.contains(&author.as_str()),
                base_model: base_model.map(str::to_string),
                author,
                name: r.id,
                pipeline: r.pipeline_tag,
                downloads: r.downloads,
                likes: r.likes,
                note: None,
            }
        })
        .collect();
    // Already by downloads: trusted ones first, keeping that order.
    let (trusted, others): (Vec<Found>, Vec<Found>) = found.into_iter().partition(|f| f.trusted);
    Ok(if trusted.is_empty() || all { trusted.into_iter().chain(others).collect() } else { trusted })
}

/// A parameter count in a model's name: `9B` in `Qwen3.5-9B-GGUF`, `8x7B`, `31B` in `gemma-4-31b-it`.
fn parameters(name: &str) -> Option<String> {
    name.split(['-', '_']).find_map(|token| {
        let t = token.to_ascii_uppercase();
        let number = t.strip_suffix('B')?;
        let digits = number
            .split_once('X')
            .map_or(number, |(experts, each)| if experts.chars().all(|c| c.is_ascii_digit()) { each } else { "" });
        let ok = !digits.is_empty()
            && digits.chars().all(|c| c.is_ascii_digit() || c == '.')
            && digits.starts_with(|c: char| c.is_ascii_digit());
        ok.then_some(t)
    })
}

/// The quantization a GGUF file's name ends in (`Q4_K_M`, `UD-Q4_K_XL`, `IQ4_XS`, `BF16`), as Ollama takes it after
/// `hf.co/<repo>:`; none for files that aren't a quantization of the model (`mmproj-...`).
fn quantization(file: &str) -> Option<String> {
    let name = file.rsplit('/').next()?.strip_suffix(".gguf")?;
    if name.to_ascii_lowercase().starts_with("mmproj") {
        return None;
    }
    // `-00001-of-00002` on a part of a split file.
    let name = match name.rsplit_once("-of-") {
        Some((head, total)) if total.chars().all(|c| c.is_ascii_digit()) => head
            .rsplit_once('-')
            .map_or(head, |(before, part)| if part.chars().all(|c| c.is_ascii_digit()) { before } else { head }),
        _ => name,
    };
    let mut tokens: Vec<&str> = name.split('-').collect();
    let last = tokens.pop()?;
    let last = last.rsplit('.').next().unwrap_or(last);
    let upper = last.to_ascii_uppercase();
    let is_quant = matches!(upper.as_str(), "BF16" | "F16" | "F32" | "MXFP4" | "MXFP4_MOE") || {
        let rest = upper.strip_prefix('I').unwrap_or(&upper);
        rest.strip_prefix('Q').is_some_and(|q| q.starts_with(|c: char| c.is_ascii_digit()))
            && rest.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    };
    if !is_quant {
        return None;
    }
    Some(match tokens.last() {
        Some(&"UD") => format!("UD-{last}"),
        _ => last.to_string(),
    })
}

/// A repository's file list as its GGUF quantizations: parts of a split file summed into one, which Ollama's
/// registry won't take.
fn parse_tree(repo: &str, body: &str, pc: &Resources) -> Result<Vec<Variant>> {
    #[derive(Deserialize)]
    struct Entry {
        path: String,
        #[serde(default)]
        size: u64,
        #[serde(rename = "type", default)]
        kind: String,
    }
    let entries: Vec<Entry> = serde_json::from_str(body).map_err(hugging_face)?;
    let mut list: Vec<Variant> = vec![];
    for e in entries.iter().filter(|e| e.kind != "directory") {
        let Some(quant) = quantization(&e.path) else { continue };
        let split = e.path.contains("-of-0");
        match list.iter_mut().find(|v| v.quantization.as_deref() == Some(quant.as_str())) {
            Some(v) => {
                v.size += e.size;
                v.installable &= !split;
            }
            None => list.push(Variant {
                id: format!("hf.co/{repo}:{quant}"),
                size: e.size,
                parameters: parameters(repo.split('/').nth(1).unwrap_or_default()),
                quantization: Some(quant),
                fit: Fit::Gpu,
                best: false,
                installable: !split,
                note: split.then(|| "split into several files, which Ollama can't download".into()),
                tried: false,
            }),
        }
    }
    for v in &mut list {
        v.fit = pc.fit_capacity(v.size);
    }
    list.sort_by_key(|v| v.size);
    mark_best(&mut list, pc);
    Ok(list)
}

/// Whether a model of `size` bytes fits the PC's largest GPU with a quarter to spare: a run's context and the desktop
/// take room too (a model that only just fits runs partly from RAM).
fn fits_gpu_with_room(size: u64, pc: &Resources) -> bool {
    let vram = pc.gpus.iter().map(|g| g.total_mb).max().unwrap_or(0);
    size / (1024 * 1024) * 5 / 4 <= vram
}

/// Marks the largest installable variant that fits the GPU with room left, else the smallest that fits at all.
fn mark_best(list: &mut [Variant], pc: &Resources) {
    let installable = || list.iter().enumerate().filter(|(_, v)| v.installable);
    let on_gpu = installable().filter(|(_, v)| fits_gpu_with_room(v.size, pc)).max_by_key(|(_, v)| v.size);
    let fits = installable().filter(|(_, v)| !matches!(v.fit, Fit::TooBig { .. })).min_by_key(|(_, v)| v.size);
    if let Some(i) = on_gpu.or(fits).map(|(i, _)| i) {
        list[i].best = true;
    }
}

/// Parameters of each whisper family, as its model card gives them.
fn speech_parameters(family: &str) -> &'static str {
    match family {
        "tiny" => "39M",
        "base" => "74M",
        "small" => "244M",
        "medium" => "769M",
        "large-v3-turbo" => "809M",
        _ => "1550M",
    }
}

/// The whisper.cpp families matching `query` (in the name or the note; `en` or `english` finds the English-only
/// ones), each once, in the catalogue's order.
fn search_speech(query: &str) -> Vec<Found> {
    let q = query.trim().to_ascii_lowercase();
    let english = matches!(q.as_str(), "en" | "english");
    let mut found: Vec<Found> = vec![];
    for m in WHISPER_MODELS {
        let family = m.family();
        if found.iter().any(|f| f.name == family) {
            continue;
        }
        let plain = models::whisper_model(family).unwrap_or(m);
        let note = plain.note();
        let has_english = WHISPER_MODELS.iter().any(|v| v.family() == family && v.english_only());
        if q.is_empty() || family.contains(&q) || note.to_ascii_lowercase().contains(&q) || (english && has_english) {
            found.push(Found {
                kind: Kind::Speech,
                source: Source::WhisperCpp,
                name: family.into(),
                author: "ggerganov".into(),
                base_model: None,
                parameters: Some(speech_parameters(family).into()),
                pipeline: None,
                downloads: None,
                likes: None,
                trusted: true,
                note: Some(note),
                url: format!("{HUGGING_FACE}/ggerganov/whisper.cpp"),
            });
        }
    }
    found
}

fn speech_variant(m: &ModelFile, pc: &Resources) -> Variant {
    let quantization = m.id.split_once("-q").map(|(_, q)| format!("q{q}"));
    Variant {
        id: m.id.into(),
        size: m.size,
        parameters: Some(speech_parameters(m.family()).into()),
        quantization,
        fit: pc.fit_capacity(m.size),
        best: false,
        installable: true,
        note: Some(m.note()),
        tried: m.tried(),
    }
}

/// A whisper.cpp family's files: plain, quantized, English only.
fn speech_variants(family: &str, pc: &Resources) -> Vec<Variant> {
    WHISPER_MODELS.iter().filter(|m| m.family() == family).map(|m| speech_variant(m, pc)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resources::Gpu;

    fn pc() -> Resources {
        let gpu = Gpu { name: "gpu".into(), total_mb: 8192, used_mb: 0 };
        Resources { ram_total_mb: 32768, ram_available_mb: 16384, gpus: vec![gpu] }
    }

    #[test]
    fn quantizations_from_file_names() {
        let q = |f: &str| quantization(f);
        assert_eq!(q("Qwen3.5-0.8B-Q4_K_M.gguf").as_deref(), Some("Q4_K_M"));
        assert_eq!(q("DeepSeek-R1-0528-Qwen3-8B-UD-Q4_K_XL.gguf").as_deref(), Some("UD-Q4_K_XL"));
        assert_eq!(q("DeepSeek-R1-0528-Qwen3-8B-UD-IQ1_M.gguf").as_deref(), Some("UD-IQ1_M"));
        assert_eq!(q("x-IQ4_XS.gguf").as_deref(), Some("IQ4_XS"));
        assert_eq!(q("BF16/Qwen3.5-27B-BF16-00001-of-00002.gguf").as_deref(), Some("BF16"));
        assert_eq!(q("Qwen2.5-7B-Instruct.Q4_K_M.gguf").as_deref(), Some("Q4_K_M"));
        assert_eq!(q("qwen2.5-7b-instruct-q5_k_m.gguf").as_deref(), Some("q5_k_m"));
        assert_eq!(q("mmproj-F16.gguf"), None);
        assert_eq!(q("README.md"), None);
        assert_eq!(q("Model-Instruct.gguf"), None);
    }

    #[test]
    fn parameters_from_names() {
        assert_eq!(parameters("Qwen3.5-9B-GGUF").as_deref(), Some("9B"));
        assert_eq!(parameters("Qwen3-30B-A3B-GGUF").as_deref(), Some("30B"));
        assert_eq!(parameters("Mixtral-8x7B-v0.1-GGUF").as_deref(), Some("8X7B"));
        assert_eq!(parameters("gemma-4-31b-it-GGUF").as_deref(), Some("31B"));
        assert_eq!(parameters("Llama-3.1-8B-Instruct-GGUF").as_deref(), Some("8B"));
        assert_eq!(parameters("whisper-ggml"), None);
    }

    /// Trimmed from a real reply to `search=deepseek&filter=gguf`.
    const SEARCH: &str = r#"[
        {"id": "unsloth/DeepSeek-V4.1-Flash-1214-GGUF", "likes": 635, "downloads": 1849656,
         "tags": ["gguf", "base_model:deepseek-ai/DeepSeek-V4.1-Flash-1214",
                  "base_model:quantized:deepseek-ai/DeepSeek-V4.1-Flash-1214"],
         "pipeline_tag": "image-text-to-text"},
        {"id": "someone/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-GGUF", "likes": 439, "downloads": 1330029,
         "tags": ["gguf", "base_model:someone/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED"]},
        {"id": "someone/deepseek-embedding-GGUF", "downloads": 9000, "pipeline_tag": "feature-extraction", "tags": []},
        {"id": "deepseek-ai/DeepSeek-R2-8B-GGUF", "likes": 50, "downloads": 1000,
         "tags": ["gguf", "base_model:deepseek-ai/DeepSeek-R2-8B"], "pipeline_tag": "text-generation"}
    ]"#;

    #[test]
    fn search_puts_trusted_uploaders_first() {
        let found = parse_search(SEARCH, false).unwrap();
        let names: Vec<&str> = found.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["unsloth/DeepSeek-V4.1-Flash-1214-GGUF", "deepseek-ai/DeepSeek-R2-8B-GGUF"]);
        assert_eq!(found[1].base_model.as_deref(), Some("deepseek-ai/DeepSeek-R2-8B"));
        assert_eq!((found[1].parameters.as_deref(), found[1].downloads), (Some("8B"), Some(1000)));
        // All of them: the rest after, embeddings left out; a fine-tune naming itself its base isn't a maker's.
        let all = parse_search(SEARCH, true).unwrap();
        assert_eq!(all.len(), 3);
        assert!(!all[2].trusted && all[2].name.contains("UNCENSORED"));
    }

    /// Trimmed from a real `tree/main?recursive=true` reply.
    const TREE: &str = r#"[
        {"type": "file", "path": "README.md", "size": 5000},
        {"type": "directory", "path": "BF16", "size": 0},
        {"type": "file", "path": "BF16/M-27B-BF16-00001-of-00002.gguf", "size": 50000000000},
        {"type": "file", "path": "BF16/M-27B-BF16-00002-of-00002.gguf", "size": 3900000000},
        {"type": "file", "path": "M-27B-Q4_K_M.gguf", "size": 16500000000},
        {"type": "file", "path": "M-27B-UD-IQ2_XXS.gguf", "size": 7600000000},
        {"type": "file", "path": "M-27B-Q2_K.gguf", "size": 10000000000},
        {"type": "file", "path": "mmproj-F16.gguf", "size": 900000000}
    ]"#;

    #[test]
    fn variants_from_a_file_list() {
        let list = parse_tree("someone/M-27B-GGUF", TREE, &pc()).unwrap();
        let ids: Vec<&str> = list.iter().map(|v| v.id.as_str()).collect();
        assert_eq!(
            ids,
            [
                "hf.co/someone/M-27B-GGUF:UD-IQ2_XXS",
                "hf.co/someone/M-27B-GGUF:Q2_K",
                "hf.co/someone/M-27B-GGUF:Q4_K_M",
                "hf.co/someone/M-27B-GGUF:BF16"
            ]
        );
        // The split one is summed and can't be installed; the best is the largest that fits the GPU.
        assert_eq!((list[3].size, list[3].installable), (53_900_000_000, false));
        assert!(list[0].best && list[0].fit == Fit::Gpu && !list[1].best);
        assert_eq!(list[0].parameters.as_deref(), Some("27B"));
        assert!(checked_repo("../etc").is_err() && checked_repo("a/b/c").is_err());
    }

    #[test]
    fn speech_families_and_their_files() {
        let all = search_speech("");
        assert_eq!(all.len(), 8);
        assert_eq!(search_speech("turbo").iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), ["large-v3-turbo"]);
        assert_eq!(search_speech("english").len(), 4);
        let files: Vec<String> = speech_variants("base", &pc()).into_iter().map(|v| v.id).collect();
        assert_eq!(files, ["base", "base-q8_0", "base-q5_1", "base.en", "base.en-q8_0", "base.en-q5_1"]);
        let speech = recommended(Kind::Speech, &pc());
        assert!(speech.iter().any(|v| v.id == "large-v3-turbo" && v.tried));
        let best: Vec<String> =
            recommended(Kind::Language, &pc()).into_iter().filter(|v| v.best).map(|v| v.id).collect();
        assert_eq!(best, ["qwen3.5:9b"]);
    }
}
