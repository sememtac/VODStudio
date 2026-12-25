//! The perception layer: the senses that give the deciding model lines to read, and what a run says when one of
//! them fails (docs/ARCHITECTURE.md, fold 18). A sense that fails takes its lines with it and nothing else: the
//! run goes on with the lines it has. The deciding model has no such leave.

use serde::{Deserialize, Serialize};

/// A way the video reaches the deciding model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ts_rs::TS)]
#[serde(rename_all = "snake_case")]
#[ts(export)]
pub enum Sense {
    /// What was said: the transcript, and how loud the sound was.
    Hear,
    /// What was on screen: frames described by a model that reads pictures.
    See,
}

impl Sense {
    pub fn name(self) -> &'static str {
        match self {
            Self::Hear => "Hearing",
            Self::See => "Vision",
        }
    }

    /// What going without this sense, wholly or in part, does to a run's results: said to the user with why it
    /// was lost. Said as what to expect, so it reads right both while the run goes on and over its results.
    pub fn effect(self, whole: bool) -> &'static str {
        match (self, whole) {
            (Self::Hear, true) => {
                "Expect context solely from the vision model, strictly focused on what the video's frames describe. \
                 Audio commentary that would otherwise help the decision layer rank its results is not present."
            }
            (Self::Hear, false) => {
                "Loud lines aren't marked for the decision layer, and cuts aren't moved to quiet spots."
            }
            (Self::See, true) => {
                "Expect audio transcription to be the sole means of identifying the video's context. The decision \
                 layer may make errors where audio cues and what the frame presents don't match."
            }
            (Self::See, false) => "For those picks, audio transcription is the sole means of identifying context.",
        }
    }
}

/// Which sense proposes the moments: whose lines the first pass reads. A profile's choice, for its user knows what
/// carries the moments of a video (docs/ARCHITECTURE.md, fold 19). A second look reads all that was perceived
/// around a pick, whoever led.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, ts_rs::TS)]
#[serde(rename_all = "snake_case")]
#[ts(export)]
pub enum Lead {
    /// What was said: commentary, conversation, talk. The picture is looked at around a pick only, when a second
    /// look asks.
    #[default]
    Said,
    /// What was shown: action, scoring, what is done more than told. The whole video is watched.
    Shown,
    /// Both, read as one timeline: more is found, and more comes back to review.
    Both,
}

impl Lead {
    /// The lead a run can give: the one asked for when both senses are there, the remaining sense's when one is
    /// lost (it hands the lead over), none when nothing was perceived. `seen`: the picture can be watched.
    pub fn with(self, heard: bool, seen: bool) -> Option<Self> {
        match (heard, seen) {
            (true, true) => Some(self),
            (true, false) => Some(Self::Said),
            (false, true) => Some(Self::Shown),
            (false, false) => None,
        }
    }

    /// Whether the whole video is watched for it.
    pub fn watches(self) -> bool {
        self != Self::Said
    }

    /// What the first pass reads, in a sentence's words.
    pub fn reads(self) -> &'static str {
        match self {
            Self::Said => "what was said",
            Self::Shown => "what was shown",
            Self::Both => "what was said and what was shown",
        }
    }
}

impl std::str::FromStr for Lead {
    type Err = crate::Error;

    fn from_str(s: &str) -> crate::Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "said" => Ok(Self::Said),
            "shown" => Ok(Self::Shown),
            "both" => Ok(Self::Both),
            other => Err(crate::Error::Invalid(format!("unknown lead {other:?}: said, shown or both"))),
        }
    }
}

/// A sense a run went without, wholly or in part. The run went on with the lines it had; this is what its user is
/// told, so they know what the results stand on and can set it right and run again.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct Lost {
    pub sense: Sense,
    /// It gave nothing at all (else: less than it should have).
    pub whole: bool,
    /// What failed, as the layer said it.
    pub reason: String,
    /// What that does to the results ([`Sense::effect`], as the run that made them said it).
    pub effect: String,
}

impl Lost {
    /// The sense gave nothing.
    pub fn whole(sense: Sense, reason: impl std::fmt::Display) -> Self {
        Self::new(sense, true, reason)
    }

    /// The sense gave less than it should have.
    pub fn part(sense: Sense, reason: impl std::fmt::Display) -> Self {
        Self::new(sense, false, reason)
    }

    fn new(sense: Sense, whole: bool, reason: impl std::fmt::Display) -> Self {
        // One line, with no full stop of its own: errors come in all shapes.
        let reason = reason.to_string().split_whitespace().collect::<Vec<_>>().join(" ");
        let reason = reason.trim_end_matches('.').to_string();
        Self { sense, whole, reason, effect: sense.effect(whole).into() }
    }

    /// One line for the user: the sense, why it was lost, and what that does to the results.
    pub fn notice(&self) -> String {
        let extent = if self.whole { "lost" } else { "lost in part" };
        format!("{} {extent}: {}. {}", self.sense.name(), self.reason, self.effect)
    }
}

/// Whether the list says hearing gave nothing.
pub fn nothing_heard(lost: &[Lost]) -> bool {
    lost.iter().any(|l| l.sense == Sense::Hear && l.whole)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lost_sense_hands_the_lead_to_the_other() {
        for lead in [Lead::Said, Lead::Shown, Lead::Both] {
            assert_eq!(lead.with(true, true), Some(lead));
            assert_eq!((lead.with(true, false), lead.with(false, true)), (Some(Lead::Said), Some(Lead::Shown)));
            assert_eq!(lead.with(false, false), None);
        }
        assert!(!Lead::Said.watches() && Lead::Shown.watches() && Lead::Both.watches());
        assert_eq!("Both".parse::<Lead>().unwrap(), Lead::Both);
        assert!("loud".parse::<Lead>().is_err());
    }

    #[test]
    fn a_notice_says_which_sense_why_and_what_it_does() {
        let lost = Lost::whole(Sense::See, "eyes:8b can't read pictures.\n");
        assert_eq!(lost.reason, "eyes:8b can't read pictures");
        assert_eq!(lost.notice(), format!("Vision lost: eyes:8b can't read pictures. {}", Sense::See.effect(true)));
        let lost = Lost::part(Sense::Hear, "no loudness");
        assert!(lost.notice().starts_with("Hearing lost in part: no loudness. "));
        assert!(nothing_heard(&[Lost::whole(Sense::Hear, "no sound")]) && !nothing_heard(&[lost]));
    }
}
