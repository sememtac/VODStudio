//! Selection criteria: what the user wants found. Presets are TOML files (presets/*.toml); the UI edits them
//! as forms, power users edit the generated prompt text directly (`custom_prompt`). The transcript format note
//! and the output contract are always added by the engine, so an edited prompt can't break parsing.

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct CategoryDef {
    pub id: String,
    pub label: String,
    pub description: String,
    /// Moments in it are highlights: ranked first and the only ones in a montage. The others are still found,
    /// for review (lists, selects). Not part of the prompt, so changing it reuses the model's verdicts.
    #[serde(default = "yes")]
    pub highlight: bool,
}

/// `serde(default)` for flags that are on unless said otherwise.
pub(crate) fn yes() -> bool {
    true
}

/// How much non-language signals count when ranking. 0 = ignored. Loudness helps for "intense shouting"
/// criteria; for conversational humour it barely correlates with what people pick.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct SignalWeights {
    #[serde(default)]
    pub loudness: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct Criteria {
    pub id: String,
    pub name: String,
    pub description: String,
    /// Free text from the user about the video: who's on it, what's going on, recurring jokes. Helps the model
    /// read misheard names and in-jokes.
    #[serde(default)]
    pub context: String,
    pub min_length_s: f32,
    pub max_length_s: f32,
    pub categories: Vec<CategoryDef>,
    #[serde(default)]
    pub include: Vec<String>,
    #[serde(default)]
    pub exclude: Vec<String>,
    /// The 1-5 scale in words. Strict wording matters: weak models rate almost everything 3+.
    pub scoring: String,
    #[serde(default)]
    pub signals: SignalWeights,
    /// Replaces the generated criteria text when set (the "edit prompt" escape hatch).
    #[serde(default)]
    pub custom_prompt: Option<String>,
}

const BUILTIN: &[&str] = &[
    include_str!("../../../presets/default.toml"),
    include_str!("../../../presets/funny.toml"),
    include_str!("../../../presets/intense.toml"),
];

const FORMAT_NOTE: &str = "You read a stretch of a transcript of a recorded video (often a live stream) to find \
moments worth cutting into a highlight edit. Format: `[h:mm:ss] line`; a leading `!` marks a loud line; `[laugh?]` marks loud \
audio with no words (often laughter). Speakers are unknown unless named. The transcript comes from speech \
recognition: words can be misheard, so judge by the sense, and short lines that only repeat names in quiet \
stretches are recognition errors.";

const OUTPUT_NOTE: &str = "For every moment you return: setup_time and payoff_time must be timestamps of lines \
in the text you were given (setup_time = where the moment starts, payoff_time = the line that lands it), \
payoff_line is copied exactly from the text, and category is one of the category ids above.";

impl Criteria {
    pub fn from_toml(text: &str) -> Result<Self> {
        toml::from_str(text).map_err(|e| Error::Preset(e.to_string()))
    }

    pub fn to_toml(&self) -> Result<String> {
        toml::to_string_pretty(self).map_err(|e| Error::Preset(e.to_string()))
    }

    /// The default preset: short, self-contained funny / wholesome / hype moments that end on a payoff.
    pub fn default_preset() -> Self {
        Self::from_toml(BUILTIN[0]).expect("presets/default.toml is valid")
    }

    pub fn builtin_presets() -> Vec<Self> {
        BUILTIN.iter().map(|t| Self::from_toml(t).expect("builtin preset is valid")).collect()
    }

    /// A built-in preset by id, or a preset TOML file by path.
    pub fn resolve(id_or_path: &str) -> Result<Self> {
        if let Some(c) = Self::builtin_presets().into_iter().find(|c| c.id == id_or_path) {
            return Ok(c);
        }
        let path = std::path::Path::new(id_or_path);
        if path.is_file() {
            let text = std::fs::read_to_string(path).map_err(|source| Error::Io { path: path.into(), source })?;
            return Self::from_toml(&text);
        }
        let ids: Vec<String> = Self::builtin_presets().into_iter().map(|c| c.id).collect();
        Err(Error::Preset(format!("no preset {id_or_path:?}: use one of {} or a TOML file", ids.join(", "))))
    }

    /// Whether moments in `category` are highlights (an id the criteria don't list counts as one).
    pub fn is_highlight(&self, category: &str) -> bool {
        self.categories.iter().find(|c| c.id == category).is_none_or(|c| c.highlight)
    }

    /// Checks what a model needs: at least one category, with ids that are unique, not `none` (the engine's
    /// "nothing here") and plain (letters, digits, `_` and `-`), and a length range that makes sense.
    pub fn validate(&self) -> Result<()> {
        let bad = |message: String| Err(Error::Preset(format!("{}: {message}", self.name)));
        if self.categories.is_empty() {
            return bad("add at least one category".into());
        }
        for (i, c) in self.categories.iter().enumerate() {
            if c.id.is_empty() || !c.id.chars().all(|ch| ch.is_alphanumeric() || ch == '_' || ch == '-') {
                return bad(format!("category id {:?} must be letters, digits, _ or -", c.id));
            }
            if c.id == "none" {
                return bad("\"none\" is reserved for stretches with nothing worth cutting".into());
            }
            if self.categories[..i].iter().any(|o| o.id == c.id) {
                return bad(format!("two categories are called {:?}", c.id));
            }
        }
        if !(self.min_length_s > 0.0 && self.min_length_s <= self.max_length_s) {
            return bad(format!("moment lengths {}-{} s don't make sense", self.min_length_s, self.max_length_s));
        }
        Ok(())
    }

    /// The editable part of the prompt, generated from the form fields unless `custom_prompt` is set.
    pub fn criteria_prompt(&self) -> String {
        if let Some(custom) = &self.custom_prompt {
            return custom.trim().to_string();
        }
        let mut p = format!(
            "Find self-contained moments of {}-{} seconds (longer only if it earns it).",
            self.min_length_s, self.max_length_s
        );
        if !self.description.trim().is_empty() {
            p += &format!(" {}", self.description.trim());
        }
        p += "\n\nCategories:\n";
        for c in &self.categories {
            p += &format!("- {} ({}): {}\n", c.id, c.label, c.description);
        }
        if !self.include.is_empty() {
            p += &format!("\nGood moments: {}.\n", self.include.join("; "));
        }
        if !self.exclude.is_empty() {
            p += &format!("Skip: {}.\n", self.exclude.join("; "));
        }
        p += &format!("\nScore: {}", self.scoring);
        if !self.context.trim().is_empty() {
            p += &format!("\n\nAbout this video: {}", self.context.trim());
        }
        p
    }

    /// The full system prompt sent to a model: format note + criteria + output contract.
    pub fn system_prompt(&self) -> String {
        format!("{FORMAT_NOTE}\n\n{}\n\n{OUTPUT_NOTE}", self.criteria_prompt())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtins_parse_and_have_unique_ids() {
        let all = Criteria::builtin_presets();
        assert_eq!(all.len(), BUILTIN.len());
        let mut ids: Vec<_> = all.iter().map(|c| c.id.as_str()).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), all.len());
        assert!(all.iter().all(|c| !c.categories.is_empty() && c.min_length_s < c.max_length_s));
    }

    #[test]
    fn default_prompt_carries_the_form_fields() {
        let c = Criteria::default_preset();
        let p = c.system_prompt();
        assert!(p.starts_with(FORMAT_NOTE) && p.ends_with(OUTPUT_NOTE));
        for cat in &c.categories {
            assert!(p.contains(&cat.label));
        }
        assert!(p.contains(&format!("{}-{} seconds", c.min_length_s, c.max_length_s)));
        assert!(p.contains(&c.exclude[0]));
    }

    #[test]
    fn custom_prompt_replaces_only_the_criteria_part() {
        let mut c = Criteria::default_preset();
        c.custom_prompt = Some("  Only moments where someone sings.  ".into());
        assert_eq!(c.system_prompt(), format!("{FORMAT_NOTE}\n\nOnly moments where someone sings.\n\n{OUTPUT_NOTE}"));
    }

    #[test]
    fn resolves_ids_and_files() {
        assert_eq!(Criteria::resolve("funny").unwrap().id, "funny");
        let path = crate::testutil::scratch_dir("criteria").join("mine.toml");
        let mut mine = Criteria::default_preset();
        mine.id = "mine".into();
        std::fs::write(&path, mine.to_toml().unwrap()).unwrap();
        assert_eq!(Criteria::resolve(path.to_str().unwrap()).unwrap(), mine);
        assert!(Criteria::resolve("nope").unwrap_err().to_string().contains("default, funny, intense"));
    }

    #[test]
    fn checks_categories_and_lengths() {
        let ok = Criteria::default_preset();
        ok.validate().unwrap();
        let broken = |change: &dyn Fn(&mut Criteria)| {
            let mut c = ok.clone();
            change(&mut c);
            c.validate().unwrap_err().to_string()
        };
        assert!(broken(&|c| c.categories.clear()).contains("at least one category"));
        assert!(broken(&|c| c.categories[0].id = "none".into()).contains("reserved"));
        assert!(broken(&|c| c.categories[1].id = c.categories[0].id.clone()).contains("two categories"));
        assert!(broken(&|c| c.categories[0].id = "two words".into()).contains("letters, digits"));
        assert!(broken(&|c| c.max_length_s = 1.0).contains("lengths"));
        // Letters of any language will do.
        let mut c = ok.clone();
        c.categories[0].id = "drôle".into();
        c.validate().unwrap();
    }

    #[test]
    fn toml_round_trip() {
        let c = Criteria::default_preset();
        assert_eq!(Criteria::from_toml(&c.to_toml().unwrap()).unwrap(), c);
    }
}
