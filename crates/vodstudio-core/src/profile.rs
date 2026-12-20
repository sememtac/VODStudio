//! Profiles: saved settings applied to any VOD: what to find, with which model, how to transcribe, how moments are
//! ranked and cut, and what to write. TOML files: VODStudio ships some (`profiles/*.toml`); the user's are in
//! [`profiles_dir`], where a file with a shipped profile's id holds the user's changes to it (deleting it brings
//! the shipped one back). A run's settings are a profile plus what belongs to the VOD
//! ([`crate::pipeline::RunRequest`]).

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::criteria::{Criteria, slug};
use crate::llm::ModelRef;
use crate::output::{OutputRequest, TextFormat};
use crate::pipeline::SelectionStrategy;
use crate::select::{RankOptions, TrimRules};
use crate::timeline::{BumperSettings, BumperSource, TimelineFormat};
use crate::transcript::{TranscribeOptions, TranscriptFormat};
use crate::{Error, Result};

const FORMAT: &str = "vodstudio-profile";
/// The version this build writes; files of a newer one are refused.
const VERSION: i64 = 1;

/// The profiles VODStudio ships, by id.
const SHIPPED: &[(&str, &str)] = &[
    ("default", include_str!("../../../profiles/default.toml")),
    ("funny", include_str!("../../../profiles/funny.toml")),
    ("intense", include_str!("../../../profiles/intense.toml")),
];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct Profile {
    /// Shown in lists; each run keeps it with its settings.
    #[serde(default)]
    pub name: String,
    /// The provider's address, for a runtime elsewhere or an OpenAI-compatible server that isn't built in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(default = "default_temperature")]
    pub temperature: f64,
    /// The language model that finds the moments.
    #[serde(default)]
    pub model: ModelRef,
    pub criteria: Criteria,
    /// How to transcribe when there's no transcript yet.
    #[serde(default)]
    pub speech: TranscribeOptions,
    #[serde(default)]
    pub strategy: SelectionStrategy,
    #[serde(default)]
    pub rank: RankOptions,
    #[serde(default)]
    pub trim: TrimRules,
    #[serde(default = "default_outputs")]
    pub outputs: Vec<OutputRequest>,
}

fn default_temperature() -> f64 {
    0.2
}

/// What a profile writes unless it says otherwise: a 5-minute montage, the selects, a Markdown list of the moments
/// and SRT subtitles.
pub fn default_outputs() -> Vec<OutputRequest> {
    let bumper = BumperSettings { source: BumperSource::None, length_s: 0.0, at_ends: false };
    vec![
        OutputRequest::Montage { target_s: 300.0, format: TimelineFormat::Fcp7Xml, bumper },
        OutputRequest::Selects { format: TimelineFormat::Fcp7Xml, gap_s: 1.0 },
        OutputRequest::Text { format: TextFormat::Markdown },
        OutputRequest::Transcript { format: TranscriptFormat::Srt },
    ]
}

impl Default for Profile {
    /// The shipped `default` profile.
    fn default() -> Self {
        Self::from_toml(SHIPPED[0].1).expect("profiles/default.toml is valid")
    }
}

impl Profile {
    /// A profile file's text: `format` and `version` (checked), then the profile. A file of bare criteria (no
    /// `[criteria]` table: a criteria preset from before profiles) reads as the default profile with them.
    pub fn from_toml(text: &str) -> Result<Self> {
        let bad = |message: String| Error::Preset(message);
        let mut table: toml::Table = text.parse().map_err(|e: toml::de::Error| bad(e.to_string()))?;
        let (format, version) = (table.remove("format"), table.remove("version"));
        if !table.contains_key("criteria") {
            let name = table.get("name").and_then(|n| n.as_str()).unwrap_or_default().to_string();
            let criteria: Criteria = toml::Value::Table(table).try_into().map_err(|e| bad(e.to_string()))?;
            return Ok(Self { name, criteria, ..Self::default() });
        }
        if format.as_ref().and_then(|f| f.as_str()) != Some(FORMAT) {
            return Err(bad(format!("not a VODStudio profile (`format = \"{FORMAT}\"` missing)")));
        }
        match version.and_then(|v| v.as_integer()) {
            None => return Err(bad("no `version`".into())),
            Some(v) if v > VERSION => return Err(bad(format!("profile version {v} needs a newer VODStudio"))),
            Some(_) => {}
        }
        toml::Value::Table(table).try_into().map_err(|e| bad(e.to_string()))
    }

    pub fn to_toml(&self) -> Result<String> {
        let body = toml::to_string_pretty(self).map_err(|e| Error::Preset(e.to_string()))?;
        Ok(format!("format = \"{FORMAT}\"\nversion = {VERSION}\n{body}"))
    }

    /// The profile as a run uses it: criteria tidied ([`Criteria::tidy`]), blank names to expect dropped, and a
    /// blank address as none.
    pub fn tidy(&self) -> Self {
        let mut p = self.clone();
        p.criteria = self.criteria.tidy();
        p.speech.vocabulary =
            self.speech.vocabulary.iter().map(|w| w.trim().to_string()).filter(|w| !w.is_empty()).collect();
        p.base_url = self.base_url.as_deref().map(str::trim).filter(|u| !u.is_empty()).map(str::to_string);
        p
    }
}

/// A profile and where it's from.
#[derive(Debug, Clone, Serialize, ts_rs::TS)]
#[ts(export)]
pub struct ProfileEntry {
    /// Its file's name without `.toml`.
    pub id: String,
    /// VODStudio ships a profile with this id.
    pub shipped: bool,
    /// The user's file: their own profile, or (for a shipped id) their changes to it.
    pub saved: bool,
    pub profile: Profile,
}

/// Every profile, and the files that couldn't be read.
#[derive(Debug, Clone, Default, Serialize, ts_rs::TS)]
#[ts(export)]
pub struct ProfileList {
    /// The shipped ones (or the user's changes to them) first, in shipped order, then the user's own by name.
    pub profiles: Vec<ProfileEntry>,
    /// `file: why`, a line each.
    pub problems: Vec<String>,
}

/// The user's profiles: `<VODSTUDIO_DATA_DIR>/profiles`, else `<local data folder>/VODStudio/profiles`.
pub fn profiles_dir() -> PathBuf {
    let data = match std::env::var_os("VODSTUDIO_DATA_DIR") {
        Some(d) if !d.is_empty() => PathBuf::from(d),
        _ => dirs::data_local_dir().unwrap_or_else(|| PathBuf::from(".")).join("VODStudio"),
    };
    data.join("profiles")
}

fn shipped(id: &str) -> Option<Profile> {
    SHIPPED.iter().find(|(s, _)| *s == id).map(|(_, text)| Profile::from_toml(text).expect("shipped profile is valid"))
}

/// An id names a file in the profiles folder: letters, digits, `_` and `-` only.
fn checked_id(id: &str) -> Result<&str> {
    if !id.is_empty() && id.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '-') {
        Ok(id)
    } else {
        Err(Error::Preset(format!("profile id {id:?} must be letters, digits, _ or -")))
    }
}

fn read(path: &Path) -> Result<Profile> {
    let text = std::fs::read_to_string(path).map_err(|source| Error::Io { path: path.into(), source })?;
    Profile::from_toml(&text)
}

/// Every profile in `dir` and every shipped one.
pub fn list(dir: &Path) -> ProfileList {
    let mut list = ProfileList::default();
    let mut own = vec![];
    let files = std::fs::read_dir(dir).into_iter().flatten().filter_map(|e| e.ok().map(|e| e.path()));
    for path in files.filter(|p| p.extension().is_some_and(|e| e == "toml")) {
        let Some(id) = path.file_stem().and_then(|s| s.to_str()).map(str::to_string) else { continue };
        match read(&path) {
            Ok(profile) => own.push(ProfileEntry { shipped: shipped(&id).is_some(), saved: true, id, profile }),
            Err(e) => list.problems.push(format!("{}: {e}", path.display())),
        }
    }
    for (id, _) in SHIPPED {
        match own.iter().position(|e| e.id == *id) {
            Some(i) => list.profiles.push(own.remove(i)),
            None => list.profiles.push(ProfileEntry {
                id: (*id).into(),
                shipped: true,
                saved: false,
                profile: shipped(id).expect("listed"),
            }),
        }
    }
    own.sort_by_cached_key(|e| (e.profile.name.to_lowercase(), e.id.clone()));
    list.profiles.extend(own);
    list
}

/// A profile by id (the user's, else a shipped one), or a profile TOML file by path.
pub fn resolve(id_or_path: &str, dir: &Path) -> Result<Profile> {
    if checked_id(id_or_path).is_ok() {
        let path = dir.join(format!("{id_or_path}.toml"));
        if path.is_file() {
            return read(&path);
        }
        if let Some(p) = shipped(id_or_path) {
            return Ok(p);
        }
    }
    let path = Path::new(id_or_path);
    if path.is_file() {
        return read(path);
    }
    let ids: Vec<String> = list(dir).profiles.into_iter().map(|e| e.id).collect();
    Err(Error::Preset(format!("no profile {id_or_path:?}: use one of {} or a TOML file", ids.join(", "))))
}

/// Writes `profile` to `dir` as `<id>.toml`, whole, through a temporary file. Without an id, it gets one from its
/// name that no other profile (shipped or saved) has. Returns the id.
pub fn save(dir: &Path, id: Option<&str>, profile: &Profile) -> Result<String> {
    let id = match id {
        Some(id) => checked_id(id)?.to_string(),
        None => {
            let base = Some(slug(&profile.name)).filter(|s| !s.is_empty()).unwrap_or_else(|| "profile".into());
            let taken = |id: &str| shipped(id).is_some() || dir.join(format!("{id}.toml")).exists();
            let mut id = base.clone();
            for n in 2.. {
                if !taken(&id) {
                    break;
                }
                id = format!("{base}_{n}");
            }
            id
        }
    };
    std::fs::create_dir_all(dir).map_err(|source| Error::Io { path: dir.into(), source })?;
    let path = dir.join(format!("{id}.toml"));
    let part = dir.join(format!("{id}.toml.part"));
    let io = |source| Error::Io { path: path.clone(), source };
    std::fs::write(&part, profile.to_toml()?).map_err(io)?;
    std::fs::rename(&part, &path).map_err(io)?;
    Ok(id)
}

/// Deletes the user's profile `id`; for a shipped id, their changes to it (the shipped one is back).
pub fn delete(dir: &Path, id: &str) -> Result<()> {
    let path = dir.join(format!("{}.toml", checked_id(id)?));
    std::fs::remove_file(&path).map_err(|source| Error::Io { path, source })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil;

    #[test]
    fn shipped_profiles_read_and_check() {
        let list = list(&testutil::scratch_dir("profiles_none"));
        assert!(list.problems.is_empty(), "{:?}", list.problems);
        let ids: Vec<&str> = list.profiles.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids, ["default", "funny", "intense"]);
        for e in &list.profiles {
            assert!(e.shipped && !e.saved && !e.profile.name.is_empty(), "{}", e.id);
            assert!(e.profile.criteria.problems().is_empty(), "{}", e.id);
        }
        // What isn't in the file has the defaults.
        let p = Profile::default();
        assert_eq!((p.model.provider.as_str(), p.model.model.as_str(), p.temperature), ("ollama", "", 0.2));
        assert_eq!(p.outputs.len(), 4);
    }

    #[test]
    fn toml_round_trip_with_nothing_optional_set() {
        let mut p = Profile::default();
        (p.base_url, p.speech.language, p.criteria.custom_prompt) = (None, None, None);
        let text = p.to_toml().unwrap();
        assert!(text.starts_with("format = \"vodstudio-profile\"\nversion = 1\n"), "{text}");
        assert_eq!(Profile::from_toml(&text).unwrap(), p);
        p.base_url = Some("http://127.0.0.1:1234/v1".into());
        p.speech.language = Some("de".into());
        p.criteria.custom_prompt = Some("Only songs.".into());
        assert_eq!(Profile::from_toml(&p.to_toml().unwrap()).unwrap(), p);
    }

    #[test]
    fn tidies_for_a_run() {
        let mut p = Profile::default();
        p.speech.vocabulary = vec![" Sam ".into(), " ".into()];
        p.base_url = Some("  ".into());
        p.criteria.categories[0].id = String::new();
        let t = p.tidy();
        assert_eq!((t.speech.vocabulary, t.base_url), (vec!["Sam".to_string()], None));
        assert_eq!(t.criteria.categories[0].id, "funny");
    }

    #[test]
    fn refuses_what_isnt_a_profile() {
        let err = |text: &str| Profile::from_toml(text).unwrap_err().to_string();
        assert!(err("format = \"other\"\nversion = 1\n[criteria]\n").contains("not a VODStudio profile"));
        let newer = Profile::default().to_toml().unwrap().replace("version = 1", "version = 99");
        assert!(err(&newer).contains("needs a newer VODStudio"));
    }

    #[test]
    fn reads_bare_criteria_from_before_profiles() {
        let mut table: toml::Table = toml::to_string(&Profile::default().criteria).unwrap().parse().unwrap();
        table.insert("id".into(), "mine".into());
        table.insert("name".into(), "My stream".into());
        let p = Profile::from_toml(&toml::to_string(&table).unwrap()).unwrap();
        assert_eq!((p.name.as_str(), &p.criteria), ("My stream", &Profile::default().criteria));
    }

    #[test]
    fn saves_lists_resolves_and_deletes() {
        let dir = testutil::scratch_dir("profiles");
        let mut mine = Profile { name: "My stream!".into(), ..Profile::default() };
        mine.model.model = "qwen3.5:9b".into();
        let id = save(&dir, None, &mine).unwrap();
        assert_eq!(id, "my_stream");
        // The same name again gets a new id; a shipped one's name too.
        assert_eq!(save(&dir, None, &mine).unwrap(), "my_stream_2");
        let named_default = Profile { name: "Default".into(), ..Profile::default() };
        assert_eq!(save(&dir, None, &named_default).unwrap(), "default_2");
        // Changes to a shipped profile take its place.
        let changed = Profile { temperature: 0.5, ..Profile::default() };
        assert_eq!(save(&dir, Some("default"), &changed).unwrap(), "default");
        std::fs::write(dir.join("broken.toml"), "not = [toml").unwrap();

        let all = list(&dir);
        let ids: Vec<&str> = all.profiles.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids, ["default", "funny", "intense", "default_2", "my_stream", "my_stream_2"]);
        assert!(all.profiles[0].shipped && all.profiles[0].saved && all.profiles[0].profile.temperature == 0.5);
        assert_eq!(all.problems.len(), 1);
        assert!(all.problems[0].contains("broken.toml"), "{:?}", all.problems);

        assert_eq!(resolve("my_stream", &dir).unwrap(), mine);
        assert_eq!(resolve("default", &dir).unwrap(), changed);
        assert_eq!(resolve(dir.join("my_stream.toml").to_str().unwrap(), &dir).unwrap(), mine);
        assert!(resolve("nope", &dir).unwrap_err().to_string().contains("default, funny, intense"));
        assert!(save(&dir, Some("../escape"), &mine).is_err());

        delete(&dir, "default").unwrap();
        assert_eq!(resolve("default", &dir).unwrap(), Profile::default());
        delete(&dir, "my_stream").unwrap();
        assert!(resolve("my_stream", &dir).is_err());
    }
}
