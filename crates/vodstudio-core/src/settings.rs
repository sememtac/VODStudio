//! What this installation runs, kept as settings profiles (one for a desktop and one for a laptop, say): the
//! language and vision models set up here, where speech models are kept, whether to transcribe on the GPU. A job profile names
//! the models a job uses; settings fill in the rest as its request is built ([`Settings::apply`]). The pipeline never
//! reads them: a [`RunRequest`] is complete. They're kept like profiles ([`crate::store`]), and
//! `<data folder>/vodstudio.toml` names the one in use ([`active_id`]).

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::catalog::{Kind, Place};
use crate::llm::ModelRef;
use crate::models;
use crate::pipeline::RunRequest;
use crate::store::{self, Stored};
use crate::transcript::TranscribeOptions;
use crate::{Error, Result};

const FORMAT: &str = "vodstudio-settings";
/// The version this build writes; files of a newer one are refused.
const VERSION: i64 = 1;
/// `vodstudio.toml`, which names the settings profile in use.
const STATE_FORMAT: &str = "vodstudio-state";
const STATE_VERSION: i64 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct Settings {
    /// Shown in lists.
    #[serde(default)]
    pub name: String,
    /// The language and vision models set up here, each with what Setup offers it as, in the order Setup offers
    /// them.
    #[serde(default)]
    pub models: Vec<ModelSetup>,
    #[serde(default)]
    pub speech: SpeechSetup,
}

/// A language or vision model set up here: where it runs, and what Setup offers it as.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct ModelSetup {
    pub model: ModelRef,
    /// The provider's address, for a runtime elsewhere or an OpenAI-compatible server that isn't built in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    /// Its size, when the runtime said: whether it fits in memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    /// What Setup offers it as: a language model, a vision model, or both, in that order. A settings file from
    /// before says nothing: a language model.
    #[serde(default = "as_language")]
    pub kinds: Vec<Kind>,
}

fn as_language() -> Vec<Kind> {
    vec![Kind::Language]
}

impl ModelSetup {
    /// Where it's kept: its provider's runtime at its address.
    pub fn place(&self) -> Place {
        Place::Runtime { provider: self.model.provider.clone(), base_url: self.base_url.clone() }
    }
}

/// How speech is recognized here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
#[serde(default)]
pub struct SpeechSetup {
    /// Where speech models are kept; none = `VODSTUDIO_MODELS` or the OS's local data folder.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub models_dir: Option<PathBuf>,
    /// Transcribe on the GPU, in builds that can.
    pub use_gpu: bool,
    /// The speech models set up here: what Setup offers ([`SpeechSetup::offered`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<String>,
}

impl Default for SpeechSetup {
    fn default() -> Self {
        Self { models_dir: None, use_gpu: true, models: vec![] }
    }
}

impl SpeechSetup {
    /// Takes speech model `id` out of those set up here; whether it was there.
    pub fn forget(&mut self, id: &str) -> bool {
        let before = self.models.len();
        self.models.retain(|m| m != id);
        self.models.len() != before
    }

    /// Where speech models are kept: this folder, else the default one.
    pub fn dir(&self) -> PathBuf {
        self.models_dir.clone().unwrap_or_else(models::models_dir)
    }

    /// The speech models Setup offers, in the catalogue's order, fine-tunes after the official files: those set up
    /// here (a fine-tune while it's in the folder); none chosen yet, the ones downloaded already, else the build's
    /// default.
    pub fn offered(&self) -> Vec<String> {
        let dir = self.dir();
        let official = |keep: &dyn Fn(&models::ModelFile) -> bool| -> Vec<String> {
            models::WHISPER_MODELS.iter().filter(|m| keep(m)).map(|m| m.id.to_string()).collect()
        };
        let fine_tunes: Vec<String> = models::fine_tunes(&dir).iter().map(models::FineTune::id).collect();
        let mut chosen = official(&|m| self.models.iter().any(|id| id == m.id));
        chosen.extend(fine_tunes.iter().filter(|id| self.models.contains(*id)).cloned());
        if !chosen.is_empty() {
            return chosen;
        }
        let mut downloaded = official(&|m| models::installed(&dir, m).is_some());
        downloaded.extend(fine_tunes);
        if downloaded.is_empty() { vec![TranscribeOptions::default().model] } else { downloaded }
    }

    /// Offers speech model `id` in Setup, or stops offering it; the others offered now stay offered.
    pub fn offer(&mut self, id: &str, on: bool) {
        let mut offered = self.offered();
        offered.retain(|o| o != id);
        if on {
            offered.push(id.into());
        }
        offered.sort_by_key(|o| models::WHISPER_MODELS.iter().position(|m| m.id == o.as_str()).unwrap_or(usize::MAX));
        self.models = offered;
    }
}

impl Default for Settings {
    /// VODStudio's `default`: no language models set up yet.
    fn default() -> Self {
        Self { name: "Default".into(), models: vec![], speech: SpeechSetup::default() }
    }
}

impl Settings {
    /// Offers model `id` kept at `place` in Setup as each of `kinds`, or stops offering it as them: a language or
    /// vision model of a runtime at its address (with its size, when known: whether it fits), a speech model among
    /// those offered now. A model offered as nothing is no longer set up. Whether anything changed.
    pub fn offer(&mut self, place: &Place, kinds: &[Kind], id: &str, size: Option<u64>, on: bool) -> bool {
        let Place::Runtime { provider, base_url } = place else {
            self.speech.offer(id, on);
            return true;
        };
        let Some(at) = self.models.iter().position(|m| m.model.model == id && m.place().same(place)) else {
            if on {
                let model = ModelRef { provider: provider.clone(), model: id.into() };
                let mut kinds = kinds.to_vec();
                kinds.sort();
                kinds.dedup();
                self.models.push(ModelSetup { model, base_url: base_url.clone(), size_bytes: size, kinds });
            }
            return on;
        };
        let m = &mut self.models[at];
        let before = m.clone();
        if on {
            m.kinds.extend(kinds);
            m.kinds.sort();
            m.kinds.dedup();
            m.size_bytes = size.or(m.size_bytes);
        } else {
            m.kinds.retain(|k| !kinds.contains(k));
        }
        let changed = *m != before;
        if m.kinds.is_empty() {
            self.models.remove(at);
        }
        changed
    }

    /// Takes a model deleted from `place` out of what Setup offers: a language or vision model at that runtime's
    /// address, as every kind (at other addresses it stays), a speech model. Whether it was offered.
    pub fn forget(&mut self, place: &Place, id: &str) -> bool {
        match place {
            Place::Runtime { .. } => {
                let before = self.models.len();
                self.models.retain(|m| !(m.model.model == id && m.place().same(place)));
                self.models.len() != before
            }
            Place::SpeechFolder => self.speech.forget(id),
        }
    }

    /// Whether Setup offers model `id` kept at `place` as a model of `kind`.
    pub fn offers(&self, place: &Place, kind: Kind, id: &str) -> bool {
        match place {
            Place::Runtime { .. } => {
                self.models.iter().any(|m| m.model.model == id && m.place().same(place) && m.kinds.contains(&kind))
            }
            Place::SpeechFolder => self.speech.offered().iter().any(|o| o == id),
        }
    }

    /// `model` as set up here.
    pub fn model(&self, model: &ModelRef) -> Option<&ModelSetup> {
        self.models.iter().find(|m| m.model == *model)
    }

    /// Fills in what this installation decides as `request` is built: its language and vision models' addresses
    /// when the request has none, GPU use, and the speech models folder when the request has none.
    pub fn apply(&self, request: &mut RunRequest) {
        let profile = &mut request.profile;
        if profile.base_url.as_deref().is_none_or(|u| u.trim().is_empty()) {
            profile.base_url = self.model(&profile.model).and_then(|m| m.base_url.clone());
        }
        if let Some(eyes) = &profile.vision
            && profile.vision_base_url.as_deref().is_none_or(|u| u.trim().is_empty())
        {
            profile.vision_base_url = self.model(eyes).and_then(|m| m.base_url.clone());
        }
        profile.speech.use_gpu = self.speech.use_gpu;
        if request.models_dir.is_none() {
            request.models_dir = self.speech.models_dir.clone();
        }
    }
}

impl Stored for Settings {
    const FOLDER: &'static str = "settings";
    const NOUN: &'static str = "settings";

    fn shipped() -> Vec<(&'static str, Self)> {
        vec![("default", Self::default())]
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn read(text: &str) -> Result<Self> {
        let table: toml::Table = text.parse().map_err(|e: toml::de::Error| Error::Stored(e.to_string()))?;
        store::read_versioned(table, FORMAT, VERSION, "settings file")
    }

    fn write(&self) -> Result<String> {
        store::write_versioned(self, FORMAT, VERSION)
    }
}

/// `vodstudio.toml`.
#[derive(Serialize, Deserialize)]
struct State {
    /// The settings profile in use.
    settings: String,
}

/// The id of the settings profile in use in data folder `data`: the one its `vodstudio.toml` names while it's
/// there, else `default`.
pub fn active_id(data: &Path) -> String {
    let named = std::fs::read_to_string(data.join("vodstudio.toml"))
        .ok()
        .and_then(|text| text.parse::<toml::Table>().ok())
        .and_then(|table| store::read_versioned::<State>(table, STATE_FORMAT, STATE_VERSION, "state file").ok());
    let dir = data.join(Settings::FOLDER);
    named.map(|s| s.settings).filter(|id| store::get::<Settings>(id, &dir).is_ok()).unwrap_or_else(|| "default".into())
}

/// The settings profile in use in data folder `data` ([`store::data_dir`]).
pub fn active(data: &Path) -> Settings {
    store::get(&active_id(data), &data.join(Settings::FOLDER)).unwrap_or_default()
}

/// Changes settings profile `id` in data folder `data` with `change`, saving it when `change` says it changed
/// anything; a profile that isn't there is left alone.
pub fn update(data: &Path, id: &str, change: impl FnOnce(&mut Settings) -> bool) -> Result<()> {
    let dir = data.join(Settings::FOLDER);
    if let Ok(mut s) = store::get::<Settings>(id, &dir)
        && change(&mut s)
    {
        store::save(&dir, Some(id), &s)?;
    }
    Ok(())
}

/// Makes settings profile `id` the one in use in data folder `data`.
pub fn set_active(data: &Path, id: &str) -> Result<()> {
    store::get::<Settings>(id, &data.join(Settings::FOLDER))?;
    let text = store::write_versioned(&State { settings: id.into() }, STATE_FORMAT, STATE_VERSION)?;
    store::write_file(&data.join("vodstudio.toml"), &text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::ProviderConfig;
    use crate::profile::Profile;
    use crate::testutil;

    fn home() -> Settings {
        let model = |id: &str| ModelRef { provider: "ollama".into(), model: id.into() };
        Settings {
            name: "Home".into(),
            models: vec![
                ModelSetup {
                    model: model("qwen3.5:9b"),
                    base_url: Some("http://studio:11434".into()),
                    size_bytes: None,
                    kinds: vec![Kind::Language, Kind::Vision],
                },
                ModelSetup {
                    model: model("gemma4:e4b"),
                    base_url: None,
                    size_bytes: Some(3_000_000_000),
                    kinds: vec![Kind::Vision],
                },
            ],
            speech: SpeechSetup { models_dir: Some("models".into()), use_gpu: false, models: vec![] },
        }
    }

    fn request(model: &str) -> RunRequest {
        let mut profile = Profile::default();
        profile.model.model = model.into();
        RunRequest {
            vod: "v.mp4".into(),
            job_name: None,
            segment: None,
            output_base: None,
            transcript: None,
            models_dir: None,
            profile,
        }
    }

    #[test]
    fn toml_round_trip_and_newer_refused() {
        let text = home().write().unwrap();
        assert!(text.starts_with("format = \"vodstudio-settings\"\nversion = 1\n"), "{text}");
        assert_eq!(Settings::read(&text).unwrap(), home());
        assert_eq!(Settings::read(&Settings::default().write().unwrap()).unwrap(), Settings::default());
        let newer = text.replace("version = 1", "version = 2");
        assert!(Settings::read(&newer).unwrap_err().to_string().contains("needs a newer VODStudio"));
        let profile = crate::profile::Profile::default().to_toml().unwrap();
        assert!(Settings::read(&profile).unwrap_err().to_string().contains("not a VODStudio settings file"));
        // A file from before models said what they're set up as: each a language model.
        let before = "format = \"vodstudio-settings\"\nversion = 1\n[[models]]\nmodel = { provider = \"ollama\", \
                      model = \"qwen3.5:9b\" }\n";
        assert_eq!(Settings::read(before).unwrap().models[0].kinds, [Kind::Language]);
    }

    #[test]
    fn fill_in_a_request_as_its_built() {
        // The model's address, GPU use and the models folder come from the settings.
        let mut r = request("qwen3.5:9b");
        home().apply(&mut r);
        assert_eq!(r.profile.base_url.as_deref(), Some("http://studio:11434"));
        assert_eq!((r.profile.speech.use_gpu, r.models_dir), (false, Some("models".into())));
        // An address or folder the request has wins; a model not set up here gets no address.
        let mut r = request("qwen3.5:9b");
        (r.profile.base_url, r.models_dir) = (Some("http://other:11434".into()), Some("mine".into()));
        home().apply(&mut r);
        assert_eq!((r.profile.base_url.as_deref(), r.models_dir), (Some("http://other:11434"), Some("mine".into())));
        let mut r = request("llama4");
        home().apply(&mut r);
        assert_eq!(r.profile.base_url, None);
        // A vision model's address, where it is set up.
        let mut r = request("gemma4:e4b");
        r.profile.vision = Some(ModelRef { provider: "ollama".into(), model: "qwen3.5:9b".into() });
        home().apply(&mut r);
        assert_eq!((r.profile.base_url, r.profile.vision_base_url.as_deref()), (None, Some("http://studio:11434")));
    }

    #[test]
    fn speech_models_offered() {
        let dir = testutil::scratch_dir("settings_speech");
        let mut speech = SpeechSetup { models_dir: Some(dir.clone()), ..SpeechSetup::default() };
        // Nothing chosen or downloaded: the build's default.
        assert_eq!(speech.offered(), [TranscribeOptions::default().model]);
        // Then the ones downloaded.
        let tiny = models::whisper_model("tiny").unwrap();
        std::fs::File::create(dir.join(tiny.file)).unwrap().set_len(tiny.size).unwrap();
        assert_eq!(speech.offered(), ["tiny"]);
        // The ones chosen, in the catalogue's order; an unknown id doesn't count.
        speech.models = vec!["large-v3-turbo".into(), "small".into(), "nope".into()];
        assert_eq!(speech.offered(), ["small", "large-v3-turbo"]);
        let text = Settings { speech: speech.clone(), ..Settings::default() }.write().unwrap();
        assert_eq!(Settings::read(&text).unwrap().speech, speech);

        // A fine-tune in the folder: offered after the official files once chosen, gone when its file is.
        let fine_tune = models::FineTune::parse("hf.co/someone/whisper-x:ggml-x.bin").unwrap();
        let path = fine_tune.path(&dir);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"x").unwrap();
        speech.offer(&fine_tune.id(), true);
        speech.offer("tiny", true);
        assert_eq!(speech.offered(), ["tiny", "small", "large-v3-turbo", "hf.co/someone/whisper-x:ggml-x.bin"]);
        speech.offer("small", false);
        assert_eq!(speech.offered(), ["tiny", "large-v3-turbo", "hf.co/someone/whisper-x:ggml-x.bin"]);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(speech.offered(), ["tiny", "large-v3-turbo"]);
    }

    #[test]
    fn a_model_is_offered_at_its_address_as_each_kind() {
        let mut s = Settings::default();
        let at = |url: Option<&str>| Place::Runtime { provider: "ollama".into(), base_url: url.map(Into::into) };
        let (default_url, elsewhere) =
            (ProviderConfig::resolve("ollama", None).unwrap().base_url, "http://10.0.0.3:11434");
        let (tag, language, vision) = ("qwen3.5:9b", Kind::Language, Kind::Vision);
        assert!(s.offer(&at(None), &[language, vision], tag, Some(6_600_000_000), true));
        s.offer(&at(Some(elsewhere)), &[vision], tag, None, true);
        // The default address, said either way, is one place; elsewhere it is a vision model alone.
        assert!(s.offers(&at(None), language, tag) && s.offers(&at(Some(&default_url)), vision, tag));
        assert!(s.offers(&at(Some(elsewhere)), vision, tag) && !s.offers(&at(Some(elsewhere)), language, tag));
        // Offered again at an address: one entry still, its size updated.
        assert!(s.offer(&at(Some(&default_url)), &[language], tag, Some(1), true));
        assert_eq!((s.models.len(), s.models[0].size_bytes), (2, Some(1)));
        assert!(!s.offer(&at(None), &[language], tag, None, true), "nothing new");
        // Taken out of one list, it stays in the other; out of both, it is no longer set up.
        assert!(s.offer(&at(None), &[vision], tag, None, false));
        assert_eq!(s.models[0].kinds, [language]);
        s.offer(&at(Some(elsewhere)), &[vision], tag, None, false);
        assert_eq!(s.models.len(), 1);
        // Set up from the vision list first, then as a language model too: in that order either way.
        s.offer(&at(Some(elsewhere)), &[vision], tag, None, true);
        s.offer(&at(Some(elsewhere)), &[language], tag, None, true);
        assert_eq!(s.models[1].kinds, [language, vision]);
        // Deleted from one Ollama: forgotten there as every kind, still offered at the other.
        assert!(s.forget(&at(None), tag));
        assert!(!s.offers(&at(None), language, tag) && s.offers(&at(Some(elsewhere)), vision, tag));
        assert!(!s.forget(&at(None), tag));
    }

    #[test]
    fn kept_like_profiles_and_one_in_use() {
        let data = testutil::scratch_dir("settings");
        let dir = data.join(Settings::FOLDER);
        assert_eq!((active_id(&data), active(&data)), ("default".to_string(), Settings::default()));
        let id = store::save(&dir, None, &home()).unwrap();
        assert_eq!(id, "home");
        let ids: Vec<String> = store::list::<Settings>(&dir).profiles.into_iter().map(|e| e.id).collect();
        assert_eq!(ids, ["default", "home"]);
        set_active(&data, "home").unwrap();
        assert_eq!((active_id(&data), active(&data)), ("home".to_string(), home()));
        assert!(set_active(&data, "nope").is_err());
        // Gone: back to the default.
        store::delete::<Settings>(&dir, "home").unwrap();
        assert_eq!(active_id(&data), "default");
    }
}
