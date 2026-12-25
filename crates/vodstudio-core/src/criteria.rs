//! Selection criteria: what the user wants found, part of a profile ([`crate::profile`]). The UI edits them as
//! forms, power users edit the generated prompt text directly (`custom_prompt`). The transcript format note and the
//! output contract are always added by the engine, so an edited prompt can't break parsing.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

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

#[derive(Debug, Clone, PartialEq, Serialize, ts_rs::TS)]
#[ts(export)]
pub struct Criteria {
    /// Free text from the user about the video: what it is, who's on it, what's going on, recurring jokes. Helps
    /// the model read misheard names and in-jokes.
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

/// Criteria as a file or request states them. Version-1 profiles and older requests also have an overall flavor
/// (`description`): it reads as the first good moment, where a rule every moment shares belongs.
#[derive(Deserialize)]
struct Stated {
    #[serde(default)]
    description: String,
    #[serde(default)]
    context: String,
    min_length_s: f32,
    max_length_s: f32,
    categories: Vec<CategoryDef>,
    #[serde(default)]
    include: Vec<String>,
    #[serde(default)]
    exclude: Vec<String>,
    scoring: String,
    #[serde(default)]
    signals: SignalWeights,
    #[serde(default)]
    custom_prompt: Option<String>,
}

impl<'de> Deserialize<'de> for Criteria {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        Stated::deserialize(d).map(Self::from)
    }
}

impl From<Stated> for Criteria {
    fn from(s: Stated) -> Self {
        let mut include = s.include;
        let flavor = s.description.trim().trim_end_matches('.');
        if !flavor.is_empty() {
            include.insert(0, flavor.to_string());
        }
        Self {
            context: s.context,
            min_length_s: s.min_length_s,
            max_length_s: s.max_length_s,
            categories: s.categories,
            include,
            exclude: s.exclude,
            scoring: s.scoring,
            signals: s.signals,
            custom_prompt: s.custom_prompt,
        }
    }
}

const FORMAT_NOTE: &str = "You read a stretch of a transcript of a recorded video (often a live stream) to find \
moments worth cutting into a highlight edit. Format: `[h:mm:ss] line`; a leading `!` marks a loud line; `[laugh?]` marks loud \
audio with no words (often laughter). Speakers are unknown unless named. The transcript comes from speech \
recognition: words can be misheard, so judge by the sense, and short lines that only repeat names in quiet \
stretches are recognition errors.";

const OUTPUT_NOTE: &str = "For every moment you return: setup_time and payoff_time must be timestamps of lines \
in the text you were given (setup_time = where the moment starts, payoff_time = the line that lands it), \
payoff_line is copied exactly from the text, and category is one of the category ids above.";

/// An id from a name: letters and digits (any language), lowercase, other characters between them as one `_`.
pub fn slug(name: &str) -> String {
    let mut id = String::new();
    let mut gap = false;
    for c in name.chars().flat_map(char::to_lowercase) {
        if c.is_alphanumeric() || c == '_' || c == '-' {
            if gap && !id.is_empty() {
                id.push('_');
            }
            id.push(c);
            gap = false;
        } else {
            gap = true;
        }
    }
    id.trim_matches(['_', '-']).to_string()
}

const CHECK_TASK: &str = "A first reader went through this video and picked the line marked >> as a moment. Check \
that pick against the criteria above. Read what is said before and after the marked line, then answer in this order: \
what_happens = one plain sentence saying what is going on in the video at the marked line; skip = the id of the Skip \
item that applies to it (\"none\" when none does); category = the category id that fits it (\"none\" when none \
does); score = 1-5 on the scale above. The moments picked earlier in the video are listed first: a line that only \
shows or tells one of them again is not a new moment.";

impl Criteria {
    /// The criteria as a run uses them: text trimmed, blank lines and empty categories dropped, and each category
    /// with a plain id no other one has (from its name when it has none; never the reserved `none`).
    pub fn tidy(&self) -> Self {
        let mut taken = HashSet::new();
        let categories = self
            .categories
            .iter()
            .map(|c| CategoryDef {
                label: c.label.trim().into(),
                description: c.description.trim().into(),
                ..c.clone()
            })
            .filter(|c| !c.label.is_empty() || !c.description.is_empty())
            .map(|c| {
                let wanted = Some(slug(&c.id)).filter(|s| !s.is_empty()).unwrap_or_else(|| slug(&c.label));
                let base = if wanted.is_empty() || wanted == "none" { "category".to_string() } else { wanted };
                let mut id = base.clone();
                for n in 2.. {
                    if taken.insert(id.clone()) {
                        break;
                    }
                    id = format!("{base}_{n}");
                }
                CategoryDef { id, ..c }
            })
            .collect();
        let lines = |xs: &[String]| xs.iter().map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect();
        Self {
            context: self.context.trim().into(),
            categories,
            include: lines(&self.include),
            exclude: lines(&self.exclude),
            scoring: self.scoring.trim().into(),
            custom_prompt: self.custom_prompt.clone().filter(|p| !p.trim().is_empty()),
            ..self.clone()
        }
    }

    /// Whether moments in `category` are highlights (an id the criteria don't list counts as one).
    pub fn is_highlight(&self, category: &str) -> bool {
        self.categories.iter().find(|c| c.id == category).is_none_or(|c| c.highlight)
    }

    /// What keeps a model from using these criteria, a sentence each (none: they're fine): at least one category,
    /// each named, with ids that are unique, not `none` (the engine's "nothing here") and plain (letters, digits,
    /// `_` and `-`; [`Criteria::tidy`] makes them so), and a length range that makes sense.
    pub fn problems(&self) -> Vec<String> {
        let mut out = vec![];
        if self.categories.is_empty() {
            out.push("Add at least one category.".into());
        }
        if self.categories.iter().any(|c| c.label.trim().is_empty()) {
            out.push("Give every category a name.".into());
        }
        for (i, c) in self.categories.iter().enumerate() {
            if c.id.is_empty() || !c.id.chars().all(|ch| ch.is_alphanumeric() || ch == '_' || ch == '-') {
                out.push(format!("Category id {:?} must be letters, digits, _ or -.", c.id));
            } else if c.id == "none" {
                out.push("Category id \"none\" is reserved for stretches with nothing worth cutting.".into());
            } else if self.categories[..i].iter().any(|o| o.id == c.id) {
                out.push(format!("Two categories have id {:?}.", c.id));
            }
        }
        if !(self.min_length_s > 0.0 && self.min_length_s <= self.max_length_s) {
            out.push("Shortest moment must be more than 0 s and no longer than longest.".into());
        }
        out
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

    /// The ids a second look names the Skip items by: `S1`, `S2`, ...
    pub fn skip_ids(&self) -> Vec<String> {
        (1..=self.exclude.len()).map(|i| format!("S{i}")).collect()
    }

    /// The system prompt for a second look at a candidate ([`crate::select::Check`]): the criteria with each Skip
    /// item under its id, so the reply can say which one applies, then the check's task.
    pub fn check_prompt(&self) -> String {
        let criteria = self.criteria_prompt();
        if self.exclude.is_empty() {
            return format!("{FORMAT_NOTE}\n\n{criteria}\n\n{CHECK_TASK}");
        }
        let listed: String =
            self.skip_ids().iter().zip(&self.exclude).map(|(id, item)| format!("- {id}: {item}\n")).collect();
        let joined = format!("Skip: {}.\n", self.exclude.join("; "));
        // A custom prompt has no Skip line of the engine's making: the list follows it.
        let criteria = if criteria.contains(&joined) {
            criteria.replace(&joined, &format!("Skip:\n{listed}"))
        } else {
            format!("{criteria}\n\nSkip:\n{}", listed.trim_end())
        };
        format!("{FORMAT_NOTE}\n\n{criteria}\n\n{CHECK_TASK}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_criteria() -> Criteria {
        crate::profile::Profile::default().criteria
    }

    #[test]
    fn default_prompt_carries_the_form_fields() {
        let c = default_criteria();
        let p = c.system_prompt();
        assert!(p.starts_with(FORMAT_NOTE) && p.ends_with(OUTPUT_NOTE));
        for cat in &c.categories {
            assert!(p.contains(&cat.label));
        }
        assert!(p.contains(&format!("{}-{} seconds", c.min_length_s, c.max_length_s)));
        assert!(p.contains(&c.exclude[0]));
    }

    #[test]
    fn an_overall_flavor_reads_as_the_first_good_moment() {
        // As a version-1 profile or an older request states it.
        let stated = serde_json::json!({
            "description": " Each moment ends on a payoff. ", "min_length_s": 3.0, "max_length_s": 20.0,
            "categories": [], "include": ["callbacks"], "scoring": "s",
        });
        let c: Criteria = serde_json::from_value(stated).unwrap();
        assert_eq!(c.include, ["Each moment ends on a payoff", "callbacks"]);
        assert!(serde_json::to_value(&c).unwrap().get("description").is_none(), "written without it");
        let blank: Criteria = serde_json::from_value(serde_json::json!({
            "description": " ", "min_length_s": 3.0, "max_length_s": 20.0, "categories": [], "scoring": "s",
        }))
        .unwrap();
        assert!(blank.include.is_empty());
    }

    #[test]
    fn a_second_look_names_skip_items_by_id() {
        let mut c = default_criteria();
        let p = c.check_prompt();
        assert!(p.starts_with(FORMAT_NOTE) && p.ends_with(CHECK_TASK));
        assert_eq!(c.skip_ids().len(), c.exclude.len());
        assert!(p.contains(&format!("Skip:\n- S1: {}\n- S2: {}\n", c.exclude[0], c.exclude[1])), "{p}");
        assert!(!p.contains("Skip: ") && p.contains("\nScore: "));
        // A custom prompt keeps its words; the Skip items follow it under their ids.
        c.custom_prompt = Some("Only moments where someone sings.".into());
        assert!(c.check_prompt().contains(&format!("someone sings.\n\nSkip:\n- S1: {}\n", c.exclude[0])));
        c.exclude.clear();
        assert!(c.skip_ids().is_empty() && !c.check_prompt().contains("Skip:"));
    }

    #[test]
    fn custom_prompt_replaces_only_the_criteria_part() {
        let mut c = default_criteria();
        c.custom_prompt = Some("  Only moments where someone sings.  ".into());
        assert_eq!(c.system_prompt(), format!("{FORMAT_NOTE}\n\nOnly moments where someone sings.\n\n{OUTPUT_NOTE}"));
    }

    #[test]
    fn tidies_what_the_form_left() {
        let mut c = default_criteria();
        let category = |id: &str, label: &str| CategoryDef {
            id: id.into(),
            label: label.into(),
            description: "d".into(),
            highlight: true,
        };
        c.categories = vec![
            category("funny", " Funny "),
            category("", "Big wins!"),
            category("", "Big wins"),
            category("", "None"),
            CategoryDef { description: " ".into(), ..category("", " ") },
            category("Two Words", ""),
        ];
        c.include = vec!["  a  ".into(), " ".into()];
        c.custom_prompt = Some("  ".into());
        let t = c.tidy();
        let ids: Vec<&str> = t.categories.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids, ["funny", "big_wins", "big_wins_2", "category", "two_words"]);
        // The last one has no name, which tidying can't make up.
        assert_eq!(t.problems(), ["Give every category a name."]);
        assert_eq!(
            (t.categories[0].label.as_str(), t.include.clone(), t.custom_prompt.clone()),
            ("Funny", vec!["a".into()], None)
        );
        assert_eq!(slug("  Sam's  Café: hype!! "), "sam_s_café_hype");
    }

    #[test]
    fn checks_categories_and_lengths() {
        let ok = default_criteria();
        assert!(ok.problems().is_empty());
        let broken = |change: &dyn Fn(&mut Criteria)| {
            let mut c = ok.clone();
            change(&mut c);
            c.problems().join(" ")
        };
        assert!(broken(&|c| c.categories.clear()).contains("at least one category"));
        assert!(broken(&|c| c.categories[0].id = "none".into()).contains("reserved"));
        assert!(broken(&|c| c.categories[1].id = c.categories[0].id.clone()).contains("Two categories"));
        assert!(broken(&|c| c.categories[0].id = "two words".into()).contains("letters, digits"));
        assert!(broken(&|c| c.categories[0].label = " ".into()).contains("name"));
        assert!(broken(&|c| c.max_length_s = 1.0).contains("Shortest moment"));
        // All of them at once, not just the first.
        assert_eq!(broken(&|c| (c.categories[0].label, c.max_length_s) = (String::new(), 1.0)).matches('.').count(), 2);
        // Letters of any language will do.
        let mut c = ok.clone();
        c.categories[0].id = "drôle".into();
        assert!(c.problems().is_empty());
    }
}
