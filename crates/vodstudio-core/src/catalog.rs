//! The model catalog: one vocabulary for both kinds of model, language models (they run in Ollama) and speech models
//! (whisper.cpp files VODStudio loads). A search finds models ([`Found`]: an Ollama library model, a Hugging Face
//! repository, a whisper.cpp family); a found model opens to its variants ([`Variant`]: what installs, each with its
//! size and whether it fits this PC); [`recommended`] is the curated list. [`held`] is what this PC has and offers in
//! Setup; [`install`] and [`delete`] serve both kinds: Ollama's API, the speech models folder ([`install_speech`]: a
//! fine-tune's size and SHA-256 read from its repository).

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::cancel::CancelToken;
use crate::llm::{InstallProgress, ProviderConfig, SUGGESTED, VISION};
use crate::models::{self, FineTune, ModelFile, Shape, SpeechFile, WHISPER_MODELS};
use crate::resources::{Fit, Resources};
use crate::settings::Settings;
use crate::{Error, Result};

const HUGGING_FACE: &str = "https://huggingface.co";
const OLLAMA: &str = "https://ollama.com";
const OLLAMA_REGISTRY: &str = "https://registry.ollama.ai";

/// Uploaders of model files people rely on, and makers of models that publish their own: a default order, not a
/// judgment (the rest follow, marked as other uploaders). A maker can't be told from a repository alone: anyone publishing a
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

/// Uploaders of whisper.cpp fine-tunes whose files come first in a speech search.
const KNOWN_SPEECH_UPLOADERS: &[&str] = &["distil-whisper", "ggml-org", "openai"];

/// Repositories of whisper.cpp files that aren't fine-tunes: the official files (found offline) and voice activity
/// detection's.
const NOT_FINE_TUNES: &[&str] = &["ggerganov/whisper.cpp", "ggml-org/whisper-vad"];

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

/// What a model is set up for, a layer each, and what the catalog finds for it: a language model decides, a vision
/// model describes what is on screen, a speech model hears. Out there a vision model is a language model with vision
/// support, found where language models are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Language,
    Vision,
    Speech,
}

/// Where this PC keeps models: a runtime at an address keeps language and vision models (Ollama installs them; LM
/// Studio and llama.cpp manage their own), the speech models folder of the settings in use keeps speech models.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
#[serde(tag = "at", rename_all = "snake_case")]
pub enum Place {
    /// `provider`'s runtime at `base_url` (none: its default address).
    Runtime { provider: String, base_url: Option<String> },
    /// The speech models folder of the settings in use.
    SpeechFolder,
}

impl Place {
    /// Whether two places are one: the speech models folder, or one provider's runtime at one address (each address
    /// as the provider resolves it; none: its default).
    pub fn same(&self, other: &Place) -> bool {
        match (self, other) {
            (Place::SpeechFolder, Place::SpeechFolder) => true,
            (Place::Runtime { provider, base_url: a }, Place::Runtime { provider: other, base_url: b }) => {
                let resolved = |url: &Option<String>| {
                    let url = ProviderConfig::resolve(provider, url.as_deref()).ok()?.base_url;
                    Some(url.trim_end_matches('/').to_string())
                };
                provider == other
                    && match (resolved(a), resolved(b)) {
                        (Some(a), Some(b)) => a == b,
                        _ => a.as_deref().map(str::trim) == b.as_deref().map(str::trim),
                    }
            }
            _ => false,
        }
    }
}

/// Where a model comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    OllamaLibrary,
    HuggingFace,
    WhisperCpp,
}

impl Source {
    /// Where its models are listed: `ollama.com`, `huggingface.co`, `whisper.cpp`.
    pub fn site(self) -> &'static str {
        match self {
            Source::OllamaLibrary => "ollama.com",
            Source::HuggingFace => "huggingface.co",
            Source::WhisperCpp => "whisper.cpp",
        }
    }
}

/// A model a search found, to open to its variants.
#[derive(Debug, Clone, PartialEq, Serialize, ts_rs::TS)]
#[ts(export)]
pub struct Found {
    pub kind: Kind,
    pub source: Source,
    /// What [`variants`] opens: an Ollama library model (`deepseek-r1`), a Hugging Face repository
    /// (`unsloth/Qwen3.5-9B-GGUF`), a speech family (`small`).
    pub name: String,
    /// Parameters, from its name (`9B`) or its family.
    pub parameters: Option<String>,
    /// What it can do besides text: `vision`, `tools`, `thinking`.
    pub capabilities: Vec<String>,
    pub downloads: Option<u64>,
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
    /// What it suits, or how it answers where its tag says ([`MANNERS`]).
    pub note: Option<String>,
    /// Tested with VODStudio.
    pub tested: bool,
    /// What it can do besides writing text, as the curated list or its model's page in the library says
    /// (`vision`, `audio`, `thinking`, `tools`); none: not said there (a runtime says once it is installed:
    /// [`Held::can`]).
    pub can: Option<Vec<String>>,
}

/// How a library tag answers, by the end of its name: a family that comes in two manners a size names both.
const MANNERS: [(&str, &str); 2] = [("instruct", "answers directly"), ("thinking", THINKS)];
const THINKS: &str = "thinks before it answers";

fn http() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(30))
        .user_agent(concat!("VODStudio/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| Error::Provider { provider: "http".into(), message: e.to_string() })
}

fn hugging_face(e: impl std::fmt::Display) -> Error {
    Error::Provider { provider: "Hugging Face".into(), message: e.to_string() }
}

/// A page from one of the catalog's sites; a failure names the site.
async fn get(url: &str, query: &[(&str, &str)]) -> Result<String> {
    let url = reqwest::Url::parse_with_params(url, query).map_err(|e| Error::Invalid(e.to_string()))?;
    let site = |message: String| Error::Provider { provider: url.host_str().unwrap_or_default().into(), message };
    let resp = http()?.get(url.clone()).send().await.map_err(|e| site(e.to_string()))?;
    if !resp.status().is_success() {
        return Err(site(format!("{} from {url}", resp.status())));
    }
    resp.text().await.map_err(|e| site(e.to_string()))
}

/// Where a search for models of `kind` looks, in the order its results come: language and vision models in Ollama's
/// library, then on Hugging Face; speech models among the official whisper.cpp files, then fine-tunes on Hugging Face.
pub fn sources(kind: Kind) -> &'static [Source] {
    match kind {
        Kind::Language | Kind::Vision => &[Source::OllamaLibrary, Source::HuggingFace],
        Kind::Speech => &[Source::WhisperCpp, Source::HuggingFace],
    }
}

/// Models of `kind` matching `query`, from `from` or every one of the kind's [`sources`]: Ollama's library (best
/// effort: its search page is HTML), Hugging Face's GGUF repositories by downloads (known uploaders and the models'
/// makers first, then the rest), the official whisper.cpp families (offline), whisper.cpp fine-tunes on Hugging Face.
/// Vision models are the language models that read pictures, as each site says (the query may then be empty: what
/// a user who knows no name can ask). A source failing leaves the others' results; its failure shows when nothing was
/// found.
pub async fn search(kind: Kind, query: &str, from: Option<Source>) -> Result<Vec<Found>> {
    let sources = match from {
        None => sources(kind).to_vec(),
        Some(source) if sources(kind).contains(&source) => vec![source],
        Some(source) => {
            let what = format!("{kind:?}").to_lowercase();
            return Err(Error::Invalid(format!("{} has no {what} models", source.site())));
        }
    };
    let query = query.trim();
    let sees = kind == Kind::Vision;
    let found = futures_util::future::join_all(sources.into_iter().map(|source| search_in(kind, source, query, sees)));
    let mut found = merged(found.await)?;
    // Whatever a site made of the filter: only what it says reads pictures.
    found.retain(|f| !sees || f.capabilities.iter().any(|c| c == VISION));
    for f in &mut found {
        f.kind = kind;
    }
    Ok(found)
}

/// One source's models of `kind` matching `query`; with `sees`, asked for those that read pictures: the library's
/// own filter (with the one for models to download, so a page isn't spent on cloud ones), Hugging Face's
/// image-text-to-text repositories.
async fn search_in(kind: Kind, source: Source, query: &str, sees: bool) -> Result<Vec<Found>> {
    match (source, kind) {
        (Source::WhisperCpp, _) => Ok(search_speech(query)),
        (Source::OllamaLibrary, _) => {
            let filter: &[(&str, &str)] = if sees { &[("c", VISION), ("c", "local")] } else { &[] };
            let asked: Vec<(&str, &str)> = [("q", query)].into_iter().chain(filter.iter().copied()).collect();
            Ok(parse_ollama_search(&get(&format!("{OLLAMA}/search"), &asked).await?))
        }
        (Source::HuggingFace, Kind::Language | Kind::Vision) => {
            let mut asked = vec![
                ("search", query),
                ("filter", "gguf"),
                ("sort", "downloads"),
                ("direction", "-1"),
                ("limit", "60"),
            ];
            if sees {
                asked.push(("pipeline_tag", "image-text-to-text"));
            }
            parse_search(&get(&format!("{HUGGING_FACE}/api/models"), &asked).await?)
        }
        (Source::HuggingFace, Kind::Speech) => search_fine_tunes(query).await,
    }
}

/// Fine-tunes on Hugging Face whose name holds `query`: speech recognition repositories with whisper.cpp files, from
/// the most downloaded matches and every repository named for ggml (a repository of whisper.cpp files alone counts no
/// downloads), either reply failing leaving the other's.
async fn search_fine_tunes(query: &str) -> Result<Vec<Found>> {
    let url = format!("{HUGGING_FACE}/api/models");
    let expand = ["siblings", "downloads", "tags"].map(|field| ("expand[]", field));
    let asr = ("pipeline_tag", "automatic-speech-recognition");
    let popular: Vec<(&str, &str)> =
        [("search", query), asr, ("sort", "downloads"), ("direction", "-1"), ("limit", "100")]
            .into_iter()
            .chain(expand)
            .collect();
    let named: Vec<(&str, &str)> = [("search", "ggml"), asr, ("limit", "500")].into_iter().chain(expand).collect();
    let (popular, named) = tokio::join!(get(&url, &popular), get(&url, &named));
    let bodies: Vec<String> = match (popular, named) {
        (Err(e), Err(_)) => return Err(e),
        (popular, named) => [popular, named].into_iter().flatten().collect(),
    };
    parse_fine_tune_search(&bodies, query)
}

/// The sources' results, in order; a source's failure only when none found anything.
fn merged(results: Vec<Result<Vec<Found>>>) -> Result<Vec<Found>> {
    let mut found = vec![];
    let mut failure = None;
    for result in results {
        match result {
            Ok(list) => found.extend(list),
            Err(e) => failure = failure.or(Some(e)),
        }
    }
    match failure {
        Some(e) if found.is_empty() => Err(e),
        _ => Ok(found),
    }
}

/// A found model's variants, each with whether it fits `pc`: an Ollama library model's tags, a Hugging Face
/// repository's GGUF quantizations or whisper.cpp files, or a speech family's files.
pub async fn variants(kind: Kind, name: &str, pc: &Resources) -> Result<Vec<Variant>> {
    match kind {
        Kind::Speech if name.contains('/') => fine_tune_variants(checked_repo(name)?, pc).await,
        Kind::Speech => Ok(speech_variants(name, pc)),
        // A tag (`qwen3.5:9b`) opens its model's tags.
        Kind::Language | Kind::Vision if !name.contains('/') => {
            let model = name.split_once(':').map_or(name, |(model, _)| model);
            ollama_variants(checked_ollama_name(model)?, pc).await
        }
        Kind::Language | Kind::Vision => {
            let repo = checked_repo(name)?;
            let body = get(&format!("{HUGGING_FACE}/api/models/{repo}/tree/main"), &[("recursive", "true")]).await?;
            parse_tree(repo, &body, pc)
        }
    }
}

/// The curated models of `kind`, each with whether it fits `pc`: language ones from [`SUGGESTED`] (the best fit: the
/// highest ranked that fits the GPU, the smaller of a tie), vision ones those of them with vision support, speech ones
/// from the official files' marks.
pub fn recommended(kind: Kind, pc: &Resources) -> Vec<Variant> {
    let curated: Vec<&crate::llm::Suggested> =
        SUGGESTED.iter().filter(|m| kind != Kind::Vision || m.capabilities.contains(&VISION)).collect();
    let mut list: Vec<Variant> = match kind {
        Kind::Language | Kind::Vision => curated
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
                tested: m.tested,
                can: Some(m.capabilities.iter().map(|c| c.to_string()).collect()),
            })
            .collect(),
        Kind::Speech => WHISPER_MODELS.iter().filter(|m| m.recommended()).map(|m| speech_variant(m, pc)).collect(),
    };
    if kind != Kind::Speech {
        let pick = curated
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

/// A name in Ollama's library (`deepseek-r1`, `qwen3.5`): nothing else goes into the URL.
fn checked_ollama_name(name: &str) -> Result<&str> {
    let ok = name.starts_with(|c: char| c.is_ascii_alphanumeric())
        && !name.contains("..")
        && name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || "._-".contains(c));
    if ok { Ok(name) } else { Err(Error::Invalid(format!("not a model in Ollama's library: {name:?}"))) }
}

/// HTML's text: tags dropped, the usual entities read, spaces run together.
fn text(html: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for c in html.chars() {
        match c {
            '<' => in_tag = true,
            '>' => in_tag = false,
            c if !in_tag => out.push(c),
            _ => {}
        }
    }
    let out = out
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&#x27;", "'");
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The text of each element whose opening tag carries `marker` (a class, here), once each (a page can repeat itself
/// for another layout), in order.
fn texts_after(html: &str, marker: &str) -> Vec<String> {
    let mut texts: Vec<String> = vec![];
    for rest in html.split(marker).skip(1) {
        let t = rest.split_once('>').map(|(_, after)| text(after.split('<').next().unwrap_or_default()));
        if let Some(t) = t.filter(|t| !t.is_empty() && !texts.contains(t)) {
            texts.push(t);
        }
    }
    texts
}

/// Ollama's library search page as found models: each card's name, description, downloads, capabilities and sizes.
/// The page is HTML (Ollama has no search API), so this reads a few landmarks and skips what it can't read; a model
/// with no size to download (cloud only) or for embeddings is left out.
fn parse_ollama_search(html: &str) -> Vec<Found> {
    let mut found: Vec<Found> = vec![];
    for card in html.split("<a href=\"/library/").skip(1) {
        let name = card.split('"').next().unwrap_or_default();
        if checked_ollama_name(name).is_err() || found.iter().any(|f| f.name == name) {
            continue;
        }
        // The card ends where the next one starts.
        let card = card.split("</li>").next().unwrap_or(card);
        let sizes = texts_after(card, "text-blue-600");
        let capabilities = texts_after(card, "text-indigo-600");
        if sizes.is_empty() || capabilities.iter().any(|c| c == "embedding") {
            continue;
        }
        // The first paragraph (`<p`, not an svg's `<path`).
        let description = card
            .split("<p")
            .skip(1)
            .find(|p| p.starts_with([' ', '>']))
            .and_then(|p| p.split_once('>'))
            .map(|(_, p)| text(p.split("</p>").next().unwrap_or_default()));
        // `title="96,179,154 downloads"`
        let downloads = card
            .split_once(" downloads\"")
            .and_then(|(before, _)| before.rsplit("title=\"").next()?.replace(',', "").parse().ok());
        found.push(Found {
            kind: Kind::Language,
            source: Source::OllamaLibrary,
            name: name.into(),
            parameters: Some(sizes.join(" ")),
            capabilities,
            downloads,
            trusted: true,
            note: description.filter(|d| !d.is_empty()),
            url: format!("{OLLAMA}/library/{name}"),
        });
    }
    found
}

/// A tag named for how it answers (`8b-instruct`, `30b-a3b-thinking`): what comes before the manner, and what the
/// manner is called.
fn manner(tag: &str) -> Option<(&str, &'static str)> {
    let (size, manner) = tag.rsplit_once('-')?;
    Some((size, MANNERS.iter().find(|(m, _)| *m == manner)?.1))
}

/// An Ollama library model's tags page as its tags to install, once each: those without a dash (one a size), and
/// those that end in a manner ([`manner`]). Other dashed tags name a quantization, a file format or a cloud model.
/// `latest` only when there's nothing else, as it repeats one of them.
fn parse_ollama_tags(name: &str, html: &str) -> Vec<String> {
    let word = |c: char| c.is_ascii_alphanumeric() || c == '.' || c == '_';
    let mut tags: Vec<String> = vec![];
    for part in html.split(&format!("href=\"/library/{name}:")).skip(1) {
        let tag = part.split('"').next().unwrap_or_default();
        let ok = match manner(tag) {
            Some((size, _)) => !size.is_empty() && size.chars().all(|c| word(c) || c == '-'),
            None => !tag.is_empty() && tag.chars().all(word),
        };
        if ok && !tags.iter().any(|t| t == tag) {
            tags.push(tag.into());
        }
    }
    if tags.len() > 1 {
        tags.retain(|t| t != "latest");
    }
    tags
}

/// A manifest or blob of an Ollama library model, from Ollama's registry.
async fn registry(name: &str, path: &str) -> Result<serde_json::Value> {
    Ok(serde_json::from_str(&get(&format!("{OLLAMA_REGISTRY}/v2/library/{name}/{path}"), &[]).await?)?)
}

/// One tag of an Ollama library model, as the registry has it.
struct LibraryTag {
    /// Its layers' bytes: what downloads.
    size: u64,
    parameters: Option<String>,
    quantization: Option<String>,
    /// What names its contents: two tags with one are one model under two names.
    digest: Option<String>,
}

/// One tag of an Ollama library model: its exact size (its layers, from the registry) and what its configuration
/// says of its parameters and quantization. A cloud-only tag isn't in the registry.
async fn ollama_tag(name: &str, tag: &str) -> Result<LibraryTag> {
    let manifest = registry(name, &format!("manifests/{tag}")).await?;
    let size: u64 = manifest["layers"].as_array().into_iter().flatten().filter_map(|l| l["size"].as_u64()).sum();
    let digest = manifest["config"]["digest"].as_str().map(str::to_string);
    let config = match &digest {
        Some(digest) => registry(name, &format!("blobs/{digest}")).await.ok(),
        None => None,
    };
    let field = |key: &str| config.as_ref().and_then(|c| c[key].as_str()).map(str::to_string);
    Ok(LibraryTag { size, parameters: field("model_type"), quantization: field("file_type"), digest })
}

/// An Ollama library model's tags, each with its size and fit, the best fit marked, and what the model can do
/// besides writing text, as its tags page says.
async fn ollama_variants(name: &str, pc: &Resources) -> Result<Vec<Variant>> {
    let html = get(&format!("{OLLAMA}/library/{name}/tags"), &[]).await?;
    // Two registry reads a tag: two dozen tags at most (a family in two manners has three tags a size).
    let tags: Vec<String> = parse_ollama_tags(name, &html).into_iter().take(24).collect();
    let read = futures_util::future::join_all(tags.iter().map(|tag| ollama_tag(name, tag))).await;
    let read: Vec<(String, LibraryTag)> = tags.into_iter().zip(read).filter_map(|(t, r)| Some((t, r.ok()?))).collect();
    // The page's capability badges; a page without any says nothing (rather than "text alone").
    let badges = texts_after(&html, "text-indigo-600");
    let mut list = library_variants(name, read, (!badges.is_empty()).then_some(badges), pc);
    mark_best(&mut list, pc);
    Ok(list)
}

/// A library model's tags as variants, smallest first. A tag named for its manner says it; one that is a plain tag
/// under another name (the registry has one model for both: `30b` and `30b-a3b-thinking`) is left out, and the
/// plain tag says the manner. A tag with nothing to download runs in Ollama's cloud (`cloud`): left out.
fn library_variants(
    name: &str,
    tags: Vec<(String, LibraryTag)>,
    can: Option<Vec<String>>,
    pc: &Resources,
) -> Vec<Variant> {
    let same = |a: &LibraryTag, b: &LibraryTag| a.digest.is_some() && a.digest == b.digest;
    let mut list: Vec<Variant> = tags
        .iter()
        .filter(|(_, read)| read.size > 0)
        .filter_map(|(tag, read)| {
            let note = match manner(tag) {
                // A plain tag under another name: listed once, as the plain tag.
                Some(_) if tags.iter().any(|(t, r)| manner(t).is_none() && same(r, read)) => return None,
                Some((_, said)) => Some(said),
                // A plain tag says the manner of the tag that is its other name.
                None => tags.iter().find_map(|(t, r)| manner(t).filter(|_| same(r, read)).map(|(_, said)| said)),
            };
            Some(Variant {
                id: format!("{name}:{tag}"),
                size: read.size,
                parameters: read.parameters.clone(),
                quantization: read.quantization.clone(),
                fit: pc.fit_capacity(read.size),
                best: false,
                installable: true,
                note: note.map(str::to_string),
                tested: false,
                can: can.clone(),
            })
        })
        .collect();
    list.sort_by_key(|v| v.size);
    list
}

/// Hugging Face's search reply as found models.
fn parse_search(body: &str) -> Result<Vec<Found>> {
    #[derive(Deserialize)]
    struct Repo {
        id: String,
        #[serde(default)]
        downloads: Option<u64>,
        #[serde(default)]
        pipeline_tag: Option<String>,
    }
    let repos: Vec<Repo> = serde_json::from_str(body).map_err(hugging_face)?;
    let found: Vec<Found> = repos
        .into_iter()
        .filter(|r| r.pipeline_tag.as_deref().is_none_or(|p| !NOT_LANGUAGE.contains(&p)))
        .map(|r| {
            let author = r.id.split('/').next().unwrap_or_default();
            Found {
                kind: Kind::Language,
                source: Source::HuggingFace,
                parameters: parameters(r.id.split('/').nth(1).unwrap_or_default()),
                url: format!("{HUGGING_FACE}/{}", r.id),
                trusted: KNOWN_UPLOADERS.contains(&author),
                capabilities: match r.pipeline_tag.as_deref() {
                    Some("image-text-to-text") => vec!["vision".into()],
                    _ => vec![],
                },
                name: r.id,
                downloads: r.downloads,
                note: None,
            }
        })
        .collect();
    Ok(trusted_first(found))
}

/// Trusted ones first, then the rest, each keeping its order (by downloads).
fn trusted_first(found: Vec<Found>) -> Vec<Found> {
    let (trusted, others): (Vec<Found>, Vec<Found>) = found.into_iter().partition(|f| f.trusted);
    trusted.into_iter().chain(others).collect()
}

/// A file whisper.cpp loads, by its name: `ggml…bin` at the top of a repository (PyTorch's `.bin` files sit beside
/// them).
fn whisper_cpp_file(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    !lower.contains('/') && lower.ends_with(".bin") && lower.contains("ggml")
}

/// Hugging Face's replies to a fine-tune search as found models: each repository with whisper.cpp files whose name
/// holds `query`, once, the most downloaded first, known uploaders first.
fn parse_fine_tune_search(bodies: &[String], query: &str) -> Result<Vec<Found>> {
    #[derive(Deserialize)]
    struct File {
        rfilename: String,
    }
    #[derive(Deserialize)]
    struct Repo {
        id: String,
        #[serde(default)]
        downloads: Option<u64>,
        #[serde(default)]
        tags: Vec<String>,
        #[serde(default)]
        siblings: Vec<File>,
    }
    let query = query.trim().to_ascii_lowercase();
    let mut found: Vec<Found> = vec![];
    for body in bodies {
        let repos: Vec<Repo> = serde_json::from_str(body).map_err(hugging_face)?;
        for r in repos {
            let files = r.siblings.iter().filter(|f| whisper_cpp_file(&f.rfilename)).count();
            let seen = found.iter().any(|f| f.name == r.id);
            if files == 0
                || seen
                || NOT_FINE_TUNES.contains(&r.id.as_str())
                || !r.id.to_ascii_lowercase().contains(&query)
            {
                continue;
            }
            // Languages are two-letter tags (`en`, `de`; `tf` is TensorFlow); a base model's card can list all of
            // whisper's.
            let languages: Vec<&str> = r
                .tags
                .iter()
                .map(String::as_str)
                .filter(|t| t.len() == 2 && t.chars().all(|c| c.is_ascii_lowercase()) && *t != "tf")
                .collect();
            let files =
                if files == 1 { "1 whisper.cpp file".to_string() } else { format!("{files} whisper.cpp files") };
            let note = match languages.len() {
                0 => files,
                1..=3 => format!("{}; {files}", languages.join(", ")),
                _ => format!("many languages; {files}"),
            };
            let author = r.id.split('/').next().unwrap_or_default();
            found.push(Found {
                kind: Kind::Speech,
                source: Source::HuggingFace,
                trusted: KNOWN_SPEECH_UPLOADERS.contains(&author),
                url: format!("{HUGGING_FACE}/{}", r.id),
                name: r.id,
                parameters: None,
                capabilities: vec![],
                downloads: r.downloads.filter(|d| *d > 0),
                note: Some(note),
            });
        }
    }
    found.sort_by_key(|f| std::cmp::Reverse(f.downloads.unwrap_or(0)));
    Ok(trusted_first(found))
}

/// A repository's top-level file list as its whisper.cpp files: name, size and SHA-256 (Git LFS).
fn parse_fine_tune_files(body: &str) -> Result<Vec<(String, u64, String)>> {
    #[derive(Deserialize)]
    struct Lfs {
        oid: String,
        size: u64,
    }
    #[derive(Deserialize)]
    struct Entry {
        #[serde(rename = "type", default)]
        kind: String,
        path: String,
        lfs: Option<Lfs>,
    }
    let entries: Vec<Entry> = serde_json::from_str(body).map_err(hugging_face)?;
    Ok(entries
        .into_iter()
        .filter(|e| e.kind == "file" && whisper_cpp_file(&e.path))
        .filter_map(|e| e.lfs.map(|lfs| (e.path, lfs.size, lfs.oid)))
        .collect())
}

/// What a fine-tune's header says, read with a range request: its first bytes, nothing more.
async fn header(fine_tune: &FineTune) -> Result<Option<Shape>> {
    let url = fine_tune.url();
    let site = |message: String| Error::Provider { provider: "huggingface.co".into(), message };
    let range = format!("bytes=0-{}", Shape::HEADER_BYTES - 1);
    let mut resp =
        http()?.get(&url).header(reqwest::header::RANGE, range).send().await.map_err(|e| site(e.to_string()))?;
    // A server that sends the whole file instead isn't read.
    if resp.status() != reqwest::StatusCode::PARTIAL_CONTENT {
        return Err(site(format!("{} for the first bytes of {url}", resp.status())));
    }
    let mut head = vec![];
    while head.len() < Shape::HEADER_BYTES {
        let Some(chunk) = resp.chunk().await.map_err(|e| site(e.to_string()))? else { break };
        head.extend_from_slice(&chunk);
    }
    Ok(Shape::parse(&head))
}

/// The quantization in a whisper.cpp file's name (`q5_0` in `ggml-model-q5_0.bin`, `fp32`); none for a plain (f16)
/// file.
fn speech_quantization(file: &str) -> Option<String> {
    let last = file.strip_suffix(".bin")?.rsplit(['-', '.']).next()?.to_ascii_lowercase();
    let quantized = last.strip_prefix('q').is_some_and(|q| {
        q.starts_with(|c: char| c.is_ascii_digit()) && q.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    });
    (quantized || matches!(last.as_str(), "f16" | "fp16" | "f32" | "fp32")).then_some(last)
}

/// A repository's whisper.cpp files, each with its size, what its header says (read with a range request, so nothing
/// is downloaded) and its fit (no best fit: as with the official files, a bigger one isn't better, only less
/// quantized); a file that isn't a whisper model can't be installed.
async fn fine_tune_variants(repo: &str, pc: &Resources) -> Result<Vec<Variant>> {
    let tree = get(&format!("{HUGGING_FACE}/api/models/{repo}/tree/main"), &[]).await?;
    let files: Vec<(FineTune, u64)> = parse_fine_tune_files(&tree)?
        .into_iter()
        .filter_map(|(file, size, _)| Some((FineTune::parse(&format!("hf.co/{repo}:{file}"))?, size)))
        .collect();
    let shapes = futures_util::future::join_all(files.iter().map(|(fine_tune, _)| header(fine_tune))).await;
    let mut list: Vec<Variant> = files
        .into_iter()
        .zip(shapes)
        .map(|((fine_tune, size), shape)| {
            let (installable, note) = match shape {
                Ok(Some(shape)) => (true, shape.note()),
                Ok(None) => (false, "not a whisper.cpp model".into()),
                Err(_) => (true, "its header couldn't be read".into()),
            };
            Variant {
                quantization: speech_quantization(&fine_tune.file),
                id: fine_tune.id(),
                size,
                parameters: None,
                fit: pc.fit_capacity(size),
                best: false,
                installable,
                note: Some(note),
                tested: false,
                can: None,
            }
        })
        .collect();
    list.sort_by_key(|v| v.size);
    Ok(list)
}

/// Downloads speech model `model` into `dir` unless it's there, and voice activity detection's model with it: an
/// official file checked against its pinned SHA-256; a fine-tune, once its header shows a whisper.cpp model, against
/// its repository's. `progress` gets the bytes done and the total.
pub async fn install_speech(
    dir: &Path,
    model: &SpeechFile,
    progress: &(dyn Fn(u64, u64) + Send + Sync),
    cancel: &CancelToken,
) -> Result<PathBuf> {
    let path = match model {
        SpeechFile::Official(m) => {
            let bytes = |f: f32| progress((f64::from(f) * m.size as f64) as u64, m.size);
            models::ensure(dir, m, &bytes, cancel).await?
        }
        SpeechFile::FineTune(f) => match model.installed(dir) {
            Some(path) => path,
            None => {
                if header(f).await?.is_none() {
                    return Err(Error::Invalid(format!("{} isn't a whisper.cpp model", f.id())));
                }
                let tree = get(&format!("{HUGGING_FACE}/api/models/{}/tree/main", f.repo), &[]).await?;
                let (_, size, sha256) = parse_fine_tune_files(&tree)?
                    .into_iter()
                    .find(|(file, ..)| *file == f.file)
                    .ok_or_else(|| Error::Invalid(format!("{} has no whisper.cpp file {}", f.repo, f.file)))?;
                let path = f.path(dir);
                let bytes = |p: f32| progress((f64::from(p) * size as f64) as u64, size);
                models::download(&f.url(), &path, size, &sha256, &bytes, cancel).await?;
                path
            }
        },
    };
    models::ensure(dir, &models::VAD_MODEL, &|_| (), cancel).await?;
    Ok(path)
}

/// A model this PC holds or offers: one a runtime or the speech models folder has, or a speech model Setup offers
/// before it's downloaded (a run downloads it).
#[derive(Debug, Clone, PartialEq, Serialize, ts_rs::TS)]
#[ts(export)]
pub struct Held {
    /// What a run names, and what installs it: an Ollama tag, a speech model id.
    pub id: String,
    /// Bytes, on disk or to download.
    pub size: Option<u64>,
    /// Parameters and quantization (language), what it suits (speech).
    pub about: String,
    /// The settings offer it in Setup.
    pub offered: bool,
    /// On this PC: in the runtime, or in the speech models folder.
    pub downloaded: bool,
    /// What it can do besides writing text, as its runtime says, asked for nothing
    /// ([`crate::llm::LlmProvider::capabilities`]); none: the runtime can't say, or it is a speech model.
    pub can: Option<Vec<String>>,
}

/// The models of `kind` this PC keeps at `place`, each with whether `settings` offers it as one: what a runtime has at
/// its address (for vision, those with vision support, or all where the runtime can't say: the sight test decides at
/// run time), or the speech models folder's files and the speech models offered before they're downloaded.
pub async fn held(place: &Place, kind: Kind, settings: &Settings) -> Result<Vec<Held>> {
    if let Place::Runtime { provider, base_url } = place {
        let runtime = ProviderConfig::resolve(provider, base_url.as_deref())?.connect(None)?;
        let models = runtime.list_models().await?;
        // A model the runtime has no answer for is left unsaid: the list is what was asked for.
        let can = futures_util::future::join_all(models.iter().map(|m| runtime.capabilities(&m.id))).await;
        let sees = |can: &Option<Vec<String>>| can.as_ref().is_none_or(|c| c.iter().any(|w| w == VISION));
        return Ok(models
            .into_iter()
            .zip(can)
            .map(|(m, can)| (m, can.ok().flatten()))
            .filter(|(_, can)| kind != Kind::Vision || sees(can))
            .map(|(m, can)| {
                let about: Vec<String> = [m.parameters, m.quantization].into_iter().flatten().collect();
                let offered = settings.offers(place, kind, &m.id);
                Held { id: m.id, size: m.size_bytes, about: about.join(" · "), offered, downloaded: true, can }
            })
            .collect());
    }
    let (dir, offered) = (settings.speech.dir(), settings.speech.offered());
    let offers = |id: &str| offered.iter().any(|o| o == id);
    let official = WHISPER_MODELS.iter().filter_map(|m| {
        let downloaded = models::installed(&dir, m).is_some();
        let (about, offered) = (m.note(), offers(m.id));
        let held = Held { id: m.id.into(), size: Some(m.size), about, offered, downloaded, can: None };
        (held.downloaded || held.offered).then_some(held)
    });
    let fine_tunes = models::fine_tunes(&dir).into_iter().map(|f| {
        let (id, path) = (f.id(), f.path(&dir));
        let about = Shape::read(&path).map_or_else(|_| "not a whisper.cpp model".into(), |s| s.note());
        let size = std::fs::metadata(&path).ok().map(|m| m.len());
        Held { offered: offers(&id), id, size, about, downloaded: true, can: None }
    });
    Ok(official.chain(fine_tunes).collect())
}

/// What a model at `place` is set up as when it is set up from `kind`'s list: as that kind; a language model with
/// vision support, as a vision model too (it shows up in both lists), as its runtime says.
pub async fn kinds_to_offer(place: &Place, kind: Kind, id: &str) -> Vec<Kind> {
    if let (Kind::Language, Place::Runtime { provider, base_url }) = (kind, place)
        && let Ok(runtime) = ProviderConfig::resolve(provider, base_url.as_deref()).and_then(|c| c.connect(None))
        && runtime.sees(id).await.ok().flatten() == Some(true)
    {
        return vec![Kind::Language, Kind::Vision];
    }
    vec![kind]
}

/// Installs model `id` at `place`: into a runtime (Ollama pulls it), or a speech model into the settings' speech
/// models folder ([`install_speech`]). `progress` gets its steps.
pub async fn install(
    place: &Place,
    id: &str,
    settings: &Settings,
    progress: &(dyn Fn(InstallProgress) + Send + Sync),
    cancel: &CancelToken,
) -> Result<()> {
    if let Place::Runtime { provider, base_url } = place {
        return ProviderConfig::resolve(provider, base_url.as_deref())?.connect(None)?.pull(id, progress, cancel).await;
    }
    let bytes = |done: u64, total: u64| {
        progress(InstallProgress { status: "downloading".into(), completed: Some(done), total: Some(total) })
    };
    install_speech(&settings.speech.dir(), &SpeechFile::parse(id)?, &bytes, cancel).await.map(|_| ())
}

/// Deletes model `id` from `place`: from a runtime, or its file in the settings' speech models folder; whether it was
/// there. Setup stops offering it once the settings forget it (`Settings::forget`).
pub async fn delete(place: &Place, id: &str, settings: &Settings) -> Result<bool> {
    match place {
        Place::Runtime { provider, base_url } => {
            ProviderConfig::resolve(provider, base_url.as_deref())?.connect(None)?.delete(id).await
        }
        Place::SpeechFolder => SpeechFile::parse(id)?.delete(&settings.speech.dir()),
    }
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
                tested: false,
                can: None,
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

/// Marks the largest installable variant that fits the GPU with room left, else the smallest that fits at all: of
/// those that answer directly, where one of them fits (a run asks for the answer, not the thinking).
fn mark_best(list: &mut [Variant], pc: &Resources) {
    let best = |thinkers: bool| {
        let among = || {
            let direct = |v: &Variant| thinkers || v.note.as_deref() != Some(THINKS);
            list.iter().enumerate().filter(move |(_, v)| v.installable && direct(v))
        };
        let on_gpu = among().filter(|(_, v)| fits_gpu_with_room(v.size, pc)).max_by_key(|(_, v)| v.size);
        let fits = among().filter(|(_, v)| !matches!(v.fit, Fit::TooBig { .. })).min_by_key(|(_, v)| v.size);
        on_gpu.or(fits).map(|(i, _)| i)
    };
    if let Some(i) = best(false).or_else(|| best(true)) {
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
                parameters: Some(speech_parameters(family).into()),
                capabilities: vec![],
                downloads: None,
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
        tested: m.tested(),
        can: None,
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
        let found = parse_search(SEARCH).unwrap();
        let names: Vec<&str> = found.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names[..2], ["unsloth/DeepSeek-V4.1-Flash-1214-GGUF", "deepseek-ai/DeepSeek-R2-8B-GGUF"]);
        assert_eq!((found[1].parameters.as_deref(), found[1].downloads), (Some("8B"), Some(1000)));
        // The rest after, embeddings left out; a fine-tune naming itself its base isn't a maker's.
        assert_eq!(found.len(), 3);
        assert!(!found[2].trusted && found[2].name.contains("UNCENSORED"));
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

    /// Trimmed from ollama.com/search?q=deepseek: a cloud-only card, a model with sizes (its chips repeated, as a
    /// second layout would), an embedding one.
    const OLLAMA_SEARCH: &str = r#"<ul><li><a href="/library/deepseek-v4-pro" class="group grid">
        <h2 title="deepseek-v4-pro"><span>deepseek-v4-pro</span></h2>
        <span class="rounded-md bg-indigo-50 text-indigo-600">tools</span>
        <p class="mt-1 line-clamp-2">Cloud only.</p><span title="Extra High usage">$$$$</span></a></li>
        <li><a href="/library/deepseek-r1" class="group grid"><h2 title="deepseek-r1"><span >deepseek-r1</span></h2>
        <span class="tabular-nums text-muted" title="Updated July 2, 2025">1y</span>
        <span class="rounded-md bg-indigo-50 text-indigo-600 sm:text-[13px]">tools</span>
        <span class="rounded-md bg-indigo-50 text-indigo-600 sm:text-[13px]">thinking</span>
        <p class="mt-1 line-clamp-2 text-black">DeepSeek-R1 is a family of open reasoning models &amp; more.</p>
        <span class="tabular-nums" title="96,179,154 downloads"><svg></svg><span >96.2M</span></span>
        <span class="tabular-nums"><span >35 tags</span></span>
        <span class="rounded-md bg-[#ddf4ff] text-blue-600 sm:text-[13px]">1.5b</span>
        <span class="rounded-md bg-[#ddf4ff] text-blue-600 sm:text-[13px]">8b</span>
        <span class="text-indigo-600">tools</span><span class="text-blue-600">8b</span></a></li>
        <li><a href="/library/deepseek-embed" class="group grid"><h2 title="deepseek-embed"></h2>
        <span class="text-indigo-600">embedding</span><span class="text-blue-600">1b</span></a></li></ul>"#;

    /// Trimmed from ollama.com/library/deepseek-r1/tags: each tag twice (two layouts), dashed ones, `latest`.
    const OLLAMA_TAGS: &str = r#"<a href="/library/deepseek-r1:latest">latest</a>
        <a href="/library/deepseek-r1:1.5b">1.5b</a><a href="/library/deepseek-r1:1.5b">1.5b</a>
        <a href="/library/deepseek-r1:8b">8b</a><a href="/library/deepseek-r1:8b-qwen-distill-q4_K_M">q4</a>
        <a href="/library/deepseek-r1:671b-cloud">cloud</a><a href="/library/deepseek-r1:8b">8b</a>"#;

    #[test]
    fn ollama_library_cards_and_tags() {
        let found = parse_ollama_search(OLLAMA_SEARCH);
        assert_eq!(found.len(), 1, "{found:?}");
        let r1 = &found[0];
        assert_eq!((r1.name.as_str(), r1.source, r1.trusted), ("deepseek-r1", Source::OllamaLibrary, true));
        assert_eq!((r1.parameters.as_deref(), r1.downloads), (Some("1.5b 8b"), Some(96_179_154)));
        assert_eq!(r1.capabilities, ["tools", "thinking"]);
        assert_eq!(r1.note.as_deref(), Some("DeepSeek-R1 is a family of open reasoning models & more."));
        assert_eq!(parse_ollama_tags("deepseek-r1", OLLAMA_TAGS), ["1.5b", "8b"]);
        assert!(checked_ollama_name("deepseek-r1").is_ok() && checked_ollama_name("../x").is_err());
    }

    #[test]
    fn a_source_failing_shows_only_when_nothing_was_found() {
        let down = || Err(Error::Invalid("down".into()));
        let tiny = search_speech("tiny");
        assert_eq!(merged(vec![Ok(tiny.clone()), down()]).unwrap(), tiny);
        assert_eq!(merged(vec![down(), Ok(tiny.clone()), Ok(tiny.clone())]).unwrap().len(), 2 * tiny.len());
        assert!(merged(vec![Ok(vec![]), down()]).is_err());
    }

    /// As a family in two manners lists its tags: its badges, then plain tags, `-instruct` and `-thinking` ones,
    /// their quantizations, another file format, a size with a dash of its own.
    const MANNER_TAGS: &str = r#"<span class="text-indigo-600">vision</span><span class="text-indigo-600">tools</span>
        <a href="/library/eyes:latest">latest</a><a href="/library/eyes:4b">4b</a><a href="/library/eyes:8b">8b</a>
        <a href="/library/eyes:4b-instruct">4b-instruct</a><a href="/library/eyes:4b-instruct-q4_K_M">q4</a>
        <a href="/library/eyes:4b-thinking">4b-thinking</a><a href="/library/eyes:8b-instruct">8b-instruct</a>
        <a href="/library/eyes:8b-thinking">8b-thinking</a><a href="/library/eyes:8b-thinking-bf16">bf16</a>
        <a href="/library/eyes:8b-mlx">mlx</a><a href="/library/eyes:30b">30b</a>
        <a href="/library/eyes:30b-a3b">30b-a3b</a><a href="/library/eyes:30b-a3b-instruct">30b-a3b-instruct</a>
        <a href="/library/eyes:30b-a3b-thinking">t</a><a href="/library/eyes:30b-a3b-instruct-q8_0">q8</a>"#;

    #[test]
    fn a_family_in_two_manners_lists_both_and_its_best_fit_answers_directly() {
        let tags = parse_ollama_tags("eyes", MANNER_TAGS);
        assert_eq!(
            tags,
            [
                "4b",
                "8b",
                "4b-instruct",
                "4b-thinking",
                "8b-instruct",
                "8b-thinking",
                "30b",
                "30b-a3b-instruct",
                "30b-a3b-thinking"
            ]
        );
        // As the registry has them: each plain tag is its thinking one under another name.
        let read = |tag: &str, tenths_gb: u64, digest: &str| {
            let size = tenths_gb * 100_000_000;
            (tag.to_string(), LibraryTag { size, parameters: None, quantization: None, digest: Some(digest.into()) })
        };
        let registry = vec![
            read("4b", 33, "think4"),
            read("8b", 62, "think8"),
            read("4b-instruct", 32, "direct4"),
            read("4b-thinking", 33, "think4"),
            read("8b-instruct", 61, "direct8"),
            read("8b-thinking", 62, "think8"),
            // A size whose manners are named after more than the size.
            read("30b", 196, "think30"),
            read("30b-a3b-instruct", 195, "direct30"),
            read("30b-a3b-thinking", 196, "think30"),
            // In Ollama's cloud: the registry has it, with nothing to download.
            read("cloud", 0, "remote"),
        ];
        let badges = texts_after(MANNER_TAGS, "text-indigo-600");
        assert_eq!(badges, ["vision", "tools"]);
        let mut list = library_variants("eyes", registry, Some(badges), &pc());
        mark_best(&mut list, &pc());
        let said: Vec<(&str, Option<&str>)> = list.iter().map(|v| (v.id.as_str(), v.note.as_deref())).collect();
        let (direct, thinks) = (Some("answers directly"), Some("thinks before it answers"));
        assert_eq!(
            said,
            [
                ("eyes:4b-instruct", direct),
                ("eyes:4b", thinks),
                ("eyes:8b-instruct", direct),
                ("eyes:8b", thinks),
                ("eyes:30b-a3b-instruct", direct),
                ("eyes:30b", thinks),
            ]
        );
        assert!(list.iter().all(|v| v.can.as_deref() == Some(&["vision".to_string(), "tools".to_string()][..])));
        // The largest that fits the GPU with room is the 8b that thinks, by a hair: the best fit answers directly.
        let best: Vec<&str> = list.iter().filter(|v| v.best).map(|v| v.id.as_str()).collect();
        assert_eq!(best, ["eyes:8b-instruct"]);
        // A family in one manner keeps its plain tags, and says nothing it wasn't told.
        let mut plain = library_variants("words", vec![read("9b", 60, "a")], None, &pc());
        mark_best(&mut plain, &pc());
        assert_eq!((plain[0].id.as_str(), plain[0].note.as_deref(), &plain[0].can), ("words:9b", None, &None));
        assert!(plain[0].best);
    }

    #[tokio::test]
    async fn a_search_looks_only_where_its_kind_is_listed() {
        let official = search(Kind::Speech, " turbo ", Some(Source::WhisperCpp)).await.unwrap();
        assert_eq!(official, search_speech("turbo"));
        let refused = search(Kind::Speech, "turbo", Some(Source::OllamaLibrary)).await.unwrap_err();
        assert_eq!(refused.to_string(), "ollama.com has no speech models");
        // Vision models are found where language models are.
        assert_eq!(sources(Kind::Vision), sources(Kind::Language));
        let refused = search(Kind::Vision, "", Some(Source::WhisperCpp)).await.unwrap_err();
        assert_eq!(refused.to_string(), "whisper.cpp has no vision models");
    }

    /// Trimmed from Hugging Face's search with `expand[]=siblings`: whisper.cpp files beside PyTorch's, PyTorch's
    /// alone, the official files; then the search for ggml: a repository of whisper.cpp files alone (no downloads
    /// counted), and one seen already.
    const FINE_TUNE_SEARCH: &str = r#"[
        {"id":"distil-whisper/distil-small.en","downloads":21171,"likes":96,"tags":["transformers","en","license:mit"],
         "siblings":[{"rfilename":"ggml-distil-small.en.bin"},{"rfilename":"ggml-distil-small.en.fp32.bin"},
                     {"rfilename":"pytorch_model.bin"}]},
        {"id":"someone/whisper-small-de","downloads":5000,"tags":["de"],"siblings":[{"rfilename":"pytorch_model.bin"}]},
        {"id":"ggerganov/whisper.cpp","downloads":0,"siblings":[{"rfilename":"ggml-small.bin"}]}]"#;
    const FINE_TUNE_NAMED: &str = r#"[
        {"id":"someone/whisper-large-v3-turbo-german-ggml","downloads":0,"tags":["de"],
         "siblings":[{"rfilename":"ggml-model.bin"},{"rfilename":"ggml-model-q5_0.bin"}]},
        {"id":"distil-whisper/distil-small.en","downloads":21171,"siblings":[{"rfilename":"ggml-distil-small.en.bin"}]}]"#;

    #[test]
    fn fine_tunes_found_by_their_whisper_cpp_files() {
        let bodies = [FINE_TUNE_SEARCH.to_string(), FINE_TUNE_NAMED.to_string()];
        let found = parse_fine_tune_search(&bodies, "").unwrap();
        let names: Vec<&str> = found.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["distil-whisper/distil-small.en", "someone/whisper-large-v3-turbo-german-ggml"]);
        assert_eq!((found[0].trusted, found[0].note.as_deref()), (true, Some("en; 2 whisper.cpp files")));
        let german = &found[1];
        assert_eq!(
            (german.trusted, german.downloads, german.note.as_deref()),
            (false, None, Some("de; 2 whisper.cpp files"))
        );
        // The query is matched in the name.
        let named = parse_fine_tune_search(&bodies, " German ").unwrap();
        assert_eq!(named.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), [german.name.as_str()]);
    }

    #[test]
    fn a_fine_tunes_files_and_quantizations() {
        let tree = r#"[{"type":"file","path":"README.md","size":10},
            {"type":"file","path":"ggml-model-q5_0.bin","size":574,"lfs":{"oid":"ab12","size":574000000,"pointerSize":134}},
            {"type":"file","path":"pytorch_model.bin","size":9,"lfs":{"oid":"cd34","size":900,"pointerSize":134}},
            {"type":"directory","path":"ggml","size":0}]"#;
        assert_eq!(
            parse_fine_tune_files(tree).unwrap(),
            [("ggml-model-q5_0.bin".to_string(), 574000000, "ab12".to_string())]
        );
        let q = |f: &str| speech_quantization(f);
        assert_eq!(q("ggml-model-q5_0.bin").as_deref(), Some("q5_0"));
        assert_eq!(q("ggml-distil-small.en.fp32.bin").as_deref(), Some("fp32"));
        assert_eq!(q("ggml-distil-small.en-q4_k.bin").as_deref(), Some("q4_k"));
        assert_eq!((q("ggml-model.bin"), q("ggml-distil-small.en.bin")), (None, None));
    }

    #[tokio::test]
    async fn a_pc_holds_its_speech_models_and_offers_some() {
        let dir = crate::testutil::scratch_dir("catalog_held");
        let tiny = models::whisper_model("tiny").unwrap();
        std::fs::File::create(dir.join(tiny.file)).unwrap().set_len(tiny.size).unwrap();
        let fine_tune = FineTune::parse("hf.co/someone/whisper-x:ggml-x.bin").unwrap();
        // A distilled, English-only header: small's encoder, 4 decoder layers.
        let header: Vec<u8> = [0x6767_6d6c, 51864, 1500, 768, 12, 12, 448, 768, 12, 4, 80, 1]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        std::fs::create_dir_all(fine_tune.path(&dir).parent().unwrap()).unwrap();
        std::fs::write(fine_tune.path(&dir), header).unwrap();
        let mut settings = Settings::default();
        settings.speech.models_dir = Some(dir.clone());
        settings.speech.models = vec!["small".into(), fine_tune.id()];
        let held = held(&Place::SpeechFolder, Kind::Speech, &settings).await.unwrap();
        let what: Vec<(&str, bool, bool)> = held.iter().map(|h| (h.id.as_str(), h.offered, h.downloaded)).collect();
        // On disk and not offered; offered, downloaded on first use; a fine-tune, both.
        assert_eq!(what, [("tiny", false, true), ("small", true, false), (fine_tune.id().as_str(), true, true)]);
        assert_eq!(held[2].about, "distilled, 4 decoder layers; English only");
        let offers = |id: &str| settings.offers(&Place::SpeechFolder, Kind::Speech, id);
        assert!(offers("small") && !offers("tiny"));
        // Deleted: off the disk, and out of what Setup offers once the settings forget it.
        assert!(delete(&Place::SpeechFolder, &fine_tune.id(), &settings).await.unwrap());
        assert!(settings.forget(&Place::SpeechFolder, &fine_tune.id()));
        let ids: Vec<String> = held_ids(&settings).await;
        assert_eq!(ids, ["tiny", "small"]);
    }

    async fn held_ids(settings: &Settings) -> Vec<String> {
        held(&Place::SpeechFolder, Kind::Speech, settings).await.unwrap().into_iter().map(|h| h.id).collect()
    }

    #[test]
    fn a_place_is_one_runtime_at_one_address_or_the_speech_folder() {
        let ollama = |url: Option<&str>| Place::Runtime { provider: "ollama".into(), base_url: url.map(Into::into) };
        let default = ProviderConfig::resolve("ollama", None).unwrap().base_url;
        assert!(ollama(None).same(&ollama(Some(&default))) && ollama(None).same(&ollama(Some(&format!("{default}/")))));
        assert!(!ollama(None).same(&ollama(Some("http://10.0.0.3:11434"))));
        let other = Place::Runtime { provider: "lmstudio".into(), base_url: Some(default) };
        assert!(!ollama(None).same(&other) && !ollama(None).same(&Place::SpeechFolder));
        assert!(Place::SpeechFolder.same(&Place::SpeechFolder));
        // As the app sends it.
        let sent = serde_json::json!({"at": "runtime", "provider": "ollama", "base_url": null});
        assert_eq!(serde_json::from_value::<Place>(sent).unwrap(), ollama(None));
        assert_eq!(serde_json::to_value(Place::SpeechFolder).unwrap(), serde_json::json!({"at": "speech_folder"}));
    }

    #[tokio::test]
    async fn a_runtimes_models_say_which_are_offered_there() {
        use axum::http::StatusCode;
        let reply: crate::llm::mock::Reply =
            Box::new(|_, _| (StatusCode::OK, serde_json::json!({"data": [{"id": "a"}, {"id": "b"}]})));
        let (base, _) = crate::llm::mock::serve(reply).await;
        let url = format!("{base}/v1");
        let server = |url: &str| Place::Runtime { provider: "custom".into(), base_url: Some(url.into()) };
        let mut settings = Settings::default();
        settings.offer(&server(&url), &[Kind::Language], "b", None, true);
        settings.offer(&server("http://10.0.0.9:8000/v1"), &[Kind::Language], "a", None, true);
        let language = held(&server(&url), Kind::Language, &settings).await.unwrap();
        let what: Vec<(&str, bool)> = language.iter().map(|h| (h.id.as_str(), h.offered)).collect();
        // `a` is offered on another server, not this one.
        assert_eq!(what, [("a", false), ("b", true)]);
        // A server of this kind can't say what its models can do: for vision it lists them all, offered as none.
        assert!(language.iter().all(|h| h.can.is_none()));
        let vision = held(&server(&url), Kind::Vision, &settings).await.unwrap();
        let what: Vec<(&str, bool)> = vision.iter().map(|h| (h.id.as_str(), h.offered)).collect();
        assert_eq!(what, [("a", false), ("b", false)]);
    }

    #[tokio::test]
    async fn what_a_runtime_holds_says_what_each_model_can_do() {
        use axum::http::StatusCode;
        use serde_json::json;
        let reply: crate::llm::mock::Reply = Box::new(|path, body| match path {
            "/api/tags" => (StatusCode::OK, json!({"models": [{"name": "words:9b"}, {"name": "eyes:8b"}]})),
            "/api/show" => {
                let can = match body["model"].as_str() {
                    Some("eyes:8b") => json!(["completion", "vision", "audio", "thinking"]),
                    _ => json!(["completion"]),
                };
                (StatusCode::OK, json!({"capabilities": can, "model_info": {}}))
            }
            _ => (StatusCode::NOT_FOUND, json!({"error": "no route"})),
        });
        let (base, _) = crate::llm::mock::serve(reply).await;
        let place = Place::Runtime { provider: "ollama".into(), base_url: Some(base) };
        // A model with vision support is listed for vision; one the runtime says reads no pictures isn't.
        let vision: Vec<String> =
            held(&place, Kind::Vision, &Settings::default()).await.unwrap().into_iter().map(|h| h.id).collect();
        assert_eq!(vision, ["eyes:8b"]);
        let held = held(&place, Kind::Language, &Settings::default()).await.unwrap();
        // As the runtime words it, `completion` (every model) left out.
        let can: Vec<(&str, Option<Vec<String>>)> = held.iter().map(|h| (h.id.as_str(), h.can.clone())).collect();
        let words = |w: &[&str]| Some(w.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert_eq!(can, [("words:9b", words(&[])), ("eyes:8b", words(&["vision", "audio", "thinking"]))]);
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
        assert!(speech.iter().any(|v| v.id == "large-v3-turbo" && v.tested));
        let best: Vec<String> =
            recommended(Kind::Language, &pc()).into_iter().filter(|v| v.best).map(|v| v.id).collect();
        assert_eq!(best, ["qwen3.5:9b"]);
    }
}
