//! Profiles: saved settings applied to any VOD: what to find, with which model, how to transcribe, how moments are
//! ranked and cut, and what to write. TOML files: VODStudio ships some (`profiles/*.toml`); the user's are kept in
//! the store ([`crate::store`]), where a file with a shipped profile's id holds the user's changes to it (deleting it
//! brings the shipped one back). A run's settings are a profile plus what belongs to the VOD
//! ([`crate::pipeline::RunRequest`]).

use serde::{Deserialize, Serialize};

use crate::criteria::Criteria;
use crate::llm::ModelRef;
use crate::output::{OutputRequest, TextFormat};
use crate::pipeline::SelectionStrategy;
use crate::select::{RankOptions, TrimRules};
use crate::store::{self, Stored};
use crate::timeline::{BumperSettings, BumperSource, TimelineFormat};
use crate::transcript::{TranscribeOptions, TranscriptFormat};
use crate::{Error, Result};

const FORMAT: &str = "vodstudio-profile";
/// The version this build writes; files of a newer one are refused. 2: criteria without an overall flavor (a
/// version-1 file's reads as the first good moment, [`Criteria`]).
const VERSION: i64 = 2;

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
    /// Which sense proposes the moments: what the first pass reads (what was said unless a profile says otherwise).
    #[serde(default)]
    pub lead: crate::senses::Lead,
    /// How the picture is watched and described, when it is.
    #[serde(default)]
    pub seeing: crate::select::Seeing,
    /// A second look at each candidate before it is kept (off unless a profile turns it on).
    #[serde(default)]
    pub check: crate::select::CheckOptions,
    /// The model that reads pictures (for a watch, and a second look that reads the screen); none: the language
    /// model itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision: Option<ModelRef>,
    /// The vision model's address, for a runtime elsewhere or a server that isn't built in; none: where the settings
    /// say it runs, else the language model's address when its provider is the language model's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_base_url: Option<String>,
    #[serde(default)]
    pub trim: TrimRules,
    #[serde(default = "default_outputs")]
    pub outputs: Vec<OutputRequest>,
}

/// What a run asks of its models before any second look ([`Profile::asks`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct Asks {
    /// Windows the first pass judges (0: read in long chunks, as many as the transcript needs).
    pub windows: usize,
    /// Requests to describe frames over the whole video (0: it isn't watched).
    pub watch: usize,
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
        let bad = |message: String| Error::Stored(message);
        let mut table: toml::Table = text.parse().map_err(|e: toml::de::Error| bad(e.to_string()))?;
        if !table.contains_key("criteria") {
            let name = table.get("name").and_then(|n| n.as_str()).unwrap_or_default().to_string();
            table.retain(|key, _| key != "format" && key != "version");
            let criteria: Criteria = toml::Value::Table(table).try_into().map_err(|e| bad(e.to_string()))?;
            return Ok(Self { name, criteria, ..Self::default() });
        }
        store::read_versioned(table, FORMAT, VERSION, "profile")
    }

    pub fn to_toml(&self) -> Result<String> {
        store::write_versioned(self, FORMAT, VERSION)
    }

    /// The model that describes frames in a run of this profile: its vision model, else its language model; none
    /// when nothing asks for the picture (what was said leads, and no second look reads the screen).
    pub fn vision_model(&self) -> Option<&ModelRef> {
        let asked = self.lead.watches() || (self.check.on && self.check.screen);
        asked.then(|| self.vision.as_ref().unwrap_or(&self.model))
    }

    /// What a run of this profile asks of its models over `seconds` of video before any second look: windows for
    /// the first pass, and sets of frames when the whole video is watched. A count, not a time: how long a request
    /// takes is the model's and the machine's.
    pub fn asks(&self, seconds: f64) -> Asks {
        let seconds = seconds.max(0.0);
        let windows = match self.strategy {
            crate::pipeline::SelectionStrategy::WindowJudge { hop_s, .. } if hop_s > 0.0 => (seconds / hop_s).ceil(),
            _ => 0.0,
        };
        let set = crate::select::FRAMES as f64 * self.seeing.every_s;
        let watch = if self.lead.watches() && set > 0.0 { (seconds / set).ceil() } else { 0.0 };
        Asks { windows: windows as usize, watch: watch as usize }
    }

    /// The profile as a run uses it: criteria tidied ([`Criteria::tidy`]), blank names to expect dropped, and a
    /// blank address, vision model or vision address as none.
    pub fn tidy(&self) -> Self {
        let mut p = self.clone();
        p.criteria = self.criteria.tidy();
        p.speech.vocabulary =
            self.speech.vocabulary.iter().map(|w| w.trim().to_string()).filter(|w| !w.is_empty()).collect();
        p.base_url = self.base_url.as_deref().map(str::trim).filter(|u| !u.is_empty()).map(str::to_string);
        p.vision = self.vision.clone().filter(|v| !v.model.trim().is_empty());
        p.vision_base_url =
            self.vision_base_url.as_deref().map(str::trim).filter(|u| !u.is_empty()).map(str::to_string);
        p
    }
}

impl Stored for Profile {
    const FOLDER: &'static str = "profiles";
    const NOUN: &'static str = "profile";

    fn shipped() -> Vec<(&'static str, Self)> {
        SHIPPED.iter().map(|(id, text)| (*id, Self::from_toml(text).expect("shipped profile is valid"))).collect()
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn read(text: &str) -> Result<Self> {
        Self::from_toml(text)
    }

    fn write(&self) -> Result<String> {
        self.to_toml()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{delete, list, resolve, save};
    use crate::testutil;

    #[test]
    fn shipped_profiles_read_and_check() {
        let list = list::<Profile>(&testutil::scratch_dir("profiles_none"));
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
        assert!(text.starts_with(&format!("format = \"vodstudio-profile\"\nversion = {VERSION}\n")), "{text}");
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
        let newer = Profile::default().to_toml().unwrap().replace(&format!("version = {VERSION}"), "version = 99");
        assert!(err(&newer).contains("needs a newer VODStudio"));
    }

    #[test]
    fn a_version_1_flavor_reads_as_the_first_good_moment() {
        let v1 = Profile::default()
            .to_toml()
            .unwrap()
            .replace(&format!("version = {VERSION}"), "version = 1")
            .replace("[criteria]\n", "[criteria]\ndescription = \"Short and self-contained.\"\n");
        let p = Profile::from_toml(&v1).unwrap();
        assert_eq!(p.criteria.include[0], "Short and self-contained");
        assert_eq!(p.criteria.include[1..], Profile::default().criteria.include[..]);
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

        let all = list::<Profile>(&dir);
        let ids: Vec<&str> = all.profiles.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids, ["default", "funny", "intense", "default_2", "my_stream", "my_stream_2"]);
        assert!(all.profiles[0].shipped && all.profiles[0].saved && all.profiles[0].profile.temperature == 0.5);
        assert_eq!(all.problems.len(), 1);
        assert!(all.problems[0].contains("broken.toml"), "{:?}", all.problems);

        assert_eq!(resolve::<Profile>("my_stream", &dir).unwrap(), mine);
        assert_eq!(resolve::<Profile>("default", &dir).unwrap(), changed);
        assert_eq!(resolve::<Profile>(dir.join("my_stream.toml").to_str().unwrap(), &dir).unwrap(), mine);
        let missing = resolve::<Profile>("nope", &dir).unwrap_err().to_string();
        assert!(missing.contains("default, funny, intense") && missing.ends_with("or a TOML file"), "{missing}");
        std::fs::write(dir.join("bad.toml"), "not = [toml").unwrap();
        assert!(!resolve::<Profile>("bad", &dir).unwrap_err().to_string().starts_with("no profile"));
        assert!(save(&dir, Some("../escape"), &mine).is_err());

        delete::<Profile>(&dir, "default").unwrap();
        assert_eq!(resolve::<Profile>("default", &dir).unwrap(), Profile::default());
        delete::<Profile>(&dir, "my_stream").unwrap();
        assert!(resolve::<Profile>("my_stream", &dir).is_err());
    }
}
