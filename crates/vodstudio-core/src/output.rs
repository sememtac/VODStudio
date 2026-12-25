//! What the user asks for at the end of a run, from fully automatic to fully manual, and the text tier's
//! renderers.

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::media::FrameRate;
use crate::moments::Moment;
use crate::senses::Lost;
use crate::timeline::{BumperSettings, TimelineFormat};
use crate::transcript::TranscriptFormat;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
#[serde(rename_all = "snake_case")]
pub enum TextFormat {
    Markdown,
    Csv,
    Json,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
#[serde(rename_all = "snake_case", tag = "tier")]
pub enum OutputRequest {
    /// Automatic: the top moments until `target_s` of airtime, in stream order, with bumpers between them.
    Montage { target_s: f64, format: TimelineFormat, bumper: BumperSettings },
    /// Semi-automatic: every ranked moment on one timeline, rank order, a gap between moments.
    Selects { format: TimelineFormat, gap_s: f64 },
    /// Manual: a list of points of interest to read.
    Text { format: TextFormat },
    /// The full transcript.
    Transcript { format: TranscriptFormat },
}

/// `h:mm:ss:ff` file time, ff = the frame within the second (the timebase's frames, as editors count them).
pub fn timecode(seconds: f64, rate: FrameRate) -> String {
    let frame = rate.frame_at(seconds.max(0.0));
    let tb = i64::from(rate.timebase().max(1));
    let (s, ff) = (frame / tb, frame % tb);
    format!("{}:{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60, ff)
}

fn length_s(m: &Moment) -> f64 {
    m.pieces.iter().map(|p| p.len()).sum()
}

/// Text that stays on one line and inside its table cell.
fn cell(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ").replace('|', "\\|")
}

/// A Markdown table of the moments in rank order: rank, in and out, length, category, score, title, quote.
pub fn moments_markdown(title: &str, moments: &[Moment], rate: FrameRate, lost: &[Lost]) -> String {
    let mut ranked: Vec<&Moment> = moments.iter().collect();
    ranked.sort_by_key(|m| m.rank);
    let (highlights, review): (Vec<&Moment>, Vec<&Moment>) = ranked.iter().partition(|m| m.highlight);
    let split = if review.is_empty() {
        String::new()
    } else {
        let n = highlights.len();
        format!(" {n} highlight{}, {} for review.", if n == 1 { "" } else { "s" }, review.len())
    };
    let mut out = format!(
        "# {title}\n\n{} moments, best first.{split} Times are file time, `h:mm:ss:ff` (ff = frame at {} fps); in/out \
         include the lead-in and the beat after the payoff.\n\n",
        moments.len(),
        rate.timebase()
    );
    // What the run went without comes before what it found.
    for sense in lost {
        let _ = writeln!(out, "> {}\n", sense.notice());
    }
    if review.is_empty() {
        moments_table(&mut out, &ranked, rate);
    } else {
        for (heading, list) in [("Highlights", &highlights), ("For review", &review)] {
            if !list.is_empty() {
                let _ = writeln!(out, "## {heading}\n");
                moments_table(&mut out, list, rate);
                out.push('\n');
                // What a second look made of the ones it set aside.
                for m in list.iter().filter(|m| m.doubt.is_some()) {
                    let _ = writeln!(out, "- {}. {}: {}", m.rank, m.title, m.doubt.as_deref().unwrap_or_default());
                }
                if list.iter().any(|m| m.doubt.is_some()) {
                    out.push('\n');
                }
            }
        }
    }
    out
}

fn moments_table(out: &mut String, moments: &[&Moment], rate: FrameRate) {
    out.push_str("| # | In | Out | Length | Category | Score | Title | Quote |\n|---|---|---|---|---|---|---|---|\n");
    for m in moments {
        let (Some(first), Some(last)) = (m.pieces.first(), m.pieces.last()) else { continue };
        let pieces = if m.pieces.len() > 1 { format!(" ({} pieces)", m.pieces.len()) } else { String::new() };
        let _ = writeln!(
            out,
            "| {} | {} | {} | {:.1} s{pieces} | {} | {} | {} | \"{}\" |",
            m.rank,
            timecode(first.start, rate),
            timecode(last.end, rate),
            length_s(m),
            cell(&m.category),
            m.score,
            cell(&m.title),
            cell(&m.quote)
        );
    }
}

/// The same list as CSV (seconds as numbers, for spreadsheets and scripts).
pub fn moments_csv(moments: &[Moment], rate: FrameRate) -> String {
    let field = |s: &str| {
        if s.contains([',', '"', '\n', '\r']) { format!("\"{}\"", s.replace('"', "\"\"")) } else { s.to_string() }
    };
    let mut out = String::from("rank,in_s,out_s,in_tc,out_tc,length_s,category,score,title,quote,highlight\n");
    let mut ranked: Vec<&Moment> = moments.iter().collect();
    ranked.sort_by_key(|m| m.rank);
    for m in ranked {
        let (Some(first), Some(last)) = (m.pieces.first(), m.pieces.last()) else { continue };
        let _ = writeln!(
            out,
            "{},{:.3},{:.3},{},{},{:.3},{},{},{},{},{}",
            m.rank,
            first.start,
            last.end,
            timecode(first.start, rate),
            timecode(last.end, rate),
            length_s(m),
            field(&m.category),
            m.score,
            field(&m.title),
            field(&m.quote),
            m.highlight
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timeline::tests::moment;

    const SIXTY: FrameRate = FrameRate { num: 60, den: 1 };

    #[test]
    fn timecodes() {
        assert_eq!(timecode(9022.517, SIXTY), "2:30:22:31");
        assert_eq!(timecode(59.999, SIXTY), "0:01:00:00");
        // NTSC: frames counted at the 30 fps timebase, as editors display non-drop timecode.
        assert_eq!(timecode(1001.0, FrameRate { num: 30000, den: 1001 }), "0:16:40:00");
    }

    #[test]
    fn markdown_table() {
        let mut m = moment(1, &[(9022.517, 9038.017)]);
        m.title = "Jinx | backfires".into();
        let md = moments_markdown("Stream moments", &[moment(2, &[(10.0, 20.0), (30.0, 35.0)]), m], SIXTY, &[]);
        assert!(!md.contains("\n> "));
        assert!(md.starts_with("# Stream moments\n\n2 moments, best first."));
        let rows: Vec<&str> = md.lines().filter(|l| l.starts_with("| 1") || l.starts_with("| 2")).collect();
        assert_eq!(
            rows[0],
            "| 1 | 2:30:22:31 | 2:30:38:01 | 15.5 s | funny | 4 | Jinx \\| backfires | \"quote 1 & <more>\" |"
        );
        assert_eq!(
            rows[1],
            "| 2 | 0:00:10:00 | 0:00:35:00 | 15.0 s (2 pieces) | funny | 4 | Moment 2 | \"quote 2 & <more>\" |"
        );
    }

    #[test]
    fn markdown_puts_moments_for_review_apart() {
        let mut review = moment(2, &[(10.0, 20.0)]);
        review.highlight = false;
        let lost = [Lost::whole(crate::senses::Sense::See, "eyes:8b can't read pictures")];
        let md = moments_markdown("Moments", &[moment(1, &[(1.0, 7.5)]), review], SIXTY, &lost);
        assert!(md.contains("\n\n> Vision lost: eyes:8b can't read pictures. "), "{md}");
        assert!(md.contains("2 moments, best first. 1 highlight, 1 for review."), "{md}");
        let (h, r) = (md.find("## Highlights").unwrap(), md.find("## For review").unwrap());
        assert!(h < md.find("| 1 |").unwrap() && md.find("| 1 |").unwrap() < r && r < md.find("| 2 |").unwrap());
    }

    #[test]
    fn csv_quotes_fields() {
        let mut m = moment(1, &[(1.0, 7.5)]);
        m.quote = "she said \"no\", twice".into();
        let csv = moments_csv(&[m], SIXTY);
        assert_eq!(
            csv.lines().nth(1).unwrap(),
            "1,1.000,7.500,0:00:01:00,0:00:07:30,6.500,funny,4,Moment 1,\"she said \"\"no\"\", twice\",true"
        );
    }
}
