//! Final Cut Pro 7 XML (xmeml v4), the interchange DaVinci Resolve and Premiere Pro both import. One video
//! track and an audio track per source channel (up to two), linked clip items, each file described once and
//! referenced by id afterwards, markers on the sequence.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::io::Write;
use std::path::Path;

use super::{Timeline, TimelineExporter, TimelineFormat, TimelineItem};
use crate::media::{FrameRate, MediaInfo};
use crate::{Error, Result};

pub struct Fcp7Xml;

impl TimelineExporter for Fcp7Xml {
    fn format(&self) -> TimelineFormat {
        TimelineFormat::Fcp7Xml
    }

    fn file_extension(&self) -> &'static str {
        "xml"
    }

    fn export(&self, timeline: &Timeline, out: &mut dyn Write) -> Result<()> {
        let xml = render(timeline);
        out.write_all(xml.as_bytes()).map_err(|source| Error::Io { path: "<timeline>".into(), source })
    }
}

fn rate(r: FrameRate) -> String {
    format!(
        "<rate><timebase>{}</timebase><ntsc>{}</ntsc></rate>",
        r.timebase(),
        if r.ntsc() { "TRUE" } else { "FALSE" }
    )
}

fn timecode(r: FrameRate) -> String {
    format!(
        "<timecode>{}<string>00:00:00:00</string><frame>0</frame><displayformat>NDF</displayformat></timecode>",
        rate(r)
    )
}

fn channels(m: &MediaInfo) -> usize {
    m.audio.as_ref().map_or(0, |a| a.channels.clamp(1, 2) as usize)
}

fn render(t: &Timeline) -> String {
    let seq = t.frame_rate;
    let frames = |s: f64| seq.frame_at(s);
    let audio_tracks = t.sources.iter().map(channels).max().unwrap_or(0);
    let (mut video, mut audio, mut markers) = (String::new(), vec![String::new(); audio_tracks], String::new());
    let mut defined = HashSet::new();
    let (mut at, mut n) = (0i64, 0usize);
    for item in &t.items {
        let (source, in_s, out_s, name) = match item {
            TimelineItem::Gap { length_s } => {
                at += frames(*length_s);
                continue;
            }
            TimelineItem::Clip { source, in_s, out_s, name } => (*source, *in_s, *out_s, name),
        };
        let media = &t.sources[source];
        let (fin, fout) = (frames(in_s), frames(out_s));
        n += 1; // clip indexes count clip items, not gaps
        let has_video = media.video.is_some();
        let chans = channels(media);
        let mut links = String::new();
        if has_video {
            link(&mut links, &format!("clipitem-v-{n}"), "video", 1, n);
        }
        for ch in 1..=chans {
            link(&mut links, &format!("clipitem-a{ch}-{n}"), "audio", ch, n);
        }
        let common = format!(
            "<name>{}</name><enabled>TRUE</enabled><duration>{}</duration>{}<start>{at}</start><end>{}</end>\
             <in>{fin}</in><out>{fout}</out>",
            escape(name),
            frames(media.duration_s),
            rate(seq),
            at + fout - fin,
        );
        let file = |defined: &mut HashSet<usize>| file_xml(source, media, defined);
        if has_video {
            let _ = write!(video, r#"<clipitem id="clipitem-v-{n}">{common}{}{links}</clipitem>"#, file(&mut defined));
        }
        for ch in 1..=chans {
            let _ = write!(
                audio[ch - 1],
                r#"<clipitem id="clipitem-a{ch}-{n}">{common}{}<sourcetrack><mediatype>audio</mediatype><trackindex>{ch}</trackindex></sourcetrack>{links}</clipitem>"#,
                file(&mut defined),
            );
        }
        at += fout - fin;
    }
    for m in &t.markers {
        let _ = write!(
            markers,
            "<marker><comment>{}</comment><name>{}</name><in>{}</in><out>-1</out></marker>",
            escape(&m.comment),
            escape(&m.name),
            frames(m.at_s)
        );
    }
    let audio_tracks: String = audio.iter().map(|tr| format!("<track>{tr}</track>")).collect();
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE xmeml>\n<xmeml version=\"4\">\
         <sequence id=\"sequence-1\"><name>{name}</name><duration>{at}</duration>{rate}{timecode}\
         <media><video><format><samplecharacteristics>{rate}<width>{w}</width><height>{h}</height>\
         <anamorphic>FALSE</anamorphic><pixelaspectratio>square</pixelaspectratio><fielddominance>none</fielddominance>\
         </samplecharacteristics></format><track>{video}</track></video>\
         <audio><numOutputChannels>2</numOutputChannels><format><samplecharacteristics><depth>16</depth>\
         <samplerate>48000</samplerate></samplecharacteristics></format>{audio_tracks}</audio></media>\
         {markers}</sequence></xmeml>\n",
        name = escape(&t.name),
        rate = rate(seq),
        timecode = timecode(seq),
        w = t.width,
        h = t.height,
    )
}

fn link(out: &mut String, clip: &str, media_type: &str, track: usize, clip_index: usize) {
    let group = if media_type == "audio" { "<groupindex>1</groupindex>" } else { "" };
    let _ = write!(
        out,
        "<link><linkclipref>{clip}</linkclipref><mediatype>{media_type}</mediatype><trackindex>{track}</trackindex>\
         <clipindex>{clip_index}</clipindex>{group}</link>"
    );
}

/// The file element: described in full the first time, by id afterwards.
fn file_xml(source: usize, m: &MediaInfo, defined: &mut HashSet<usize>) -> String {
    let id = format!("file-{}", source + 1);
    if !defined.insert(source) {
        return format!(r#"<file id="{id}"/>"#);
    }
    let file_rate = m.video.as_ref().map_or(FrameRate { num: 30, den: 1 }, |v| v.frame_rate);
    let video = m.video.as_ref().map_or(String::new(), |v| {
        format!(
            "<video><samplecharacteristics>{}<width>{}</width><height>{}</height><anamorphic>FALSE</anamorphic>\
             <pixelaspectratio>square</pixelaspectratio><fielddominance>none</fielddominance></samplecharacteristics></video>",
            rate(file_rate),
            v.width,
            v.height
        )
    });
    let audio = m.audio.as_ref().map_or(String::new(), |a| {
        format!(
            "<audio><samplecharacteristics><depth>16</depth><samplerate>{}</samplerate></samplecharacteristics>\
             <channelcount>{}</channelcount></audio>",
            a.sample_rate,
            a.channels.clamp(1, 2)
        )
    });
    let name = m.path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    format!(
        r#"<file id="{id}"><name>{}</name><pathurl>{}</pathurl>{}<duration>{}</duration>{}<media>{video}{audio}</media></file>"#,
        escape(&name),
        escape(&path_url(&m.path)),
        rate(file_rate),
        file_rate.frame_at(m.duration_s),
        timecode(file_rate),
    )
}

/// `file://localhost/C%3A/Videos/My%20Stream.mp4` (Windows, drive colon encoded the way Premiere writes it) or
/// `file://localhost/home/me/My%20Stream.mp4`; UNC paths become `file://server/share/...`.
pub fn path_url(path: &Path) -> String {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let s = abs.to_string_lossy().replace('\\', "/");
    let s = s.strip_prefix("//?/").unwrap_or(&s);
    if let Some(unc) = s.strip_prefix("//") {
        return format!("file://{}", encode(unc));
    }
    format!("file://localhost/{}", encode(s.trim_start_matches('/')))
}

/// Percent-encodes everything but unreserved characters and `/`.
fn encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' | b'/' => out.push(b as char),
            _ => {
                let _ = write!(out, "%{b:02X}");
            }
        }
    }
    out
}

fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            // Control characters are not allowed in XML 1.0.
            c if (c as u32) < 0x20 && !matches!(c, '\t' | '\n' | '\r') => {}
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timeline::tests::{moment, vod};
    use crate::timeline::{Bumper, Timeline};

    fn export(t: &Timeline) -> String {
        let mut out = Vec::new();
        Fcp7Xml.export(t, &mut out).unwrap();
        String::from_utf8(out).unwrap()
    }

    /// Editors write `<!DOCTYPE xmeml>` and expect it; roxmltree needs to be told it's fine.
    fn parse(xml: &str) -> roxmltree::Document<'_> {
        let opts = roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() };
        roxmltree::Document::parse_with_options(xml, opts).unwrap()
    }

    fn texts<'a>(doc: &'a roxmltree::Document, path: &[&str]) -> Vec<&'a str> {
        doc.descendants()
            .filter(|n| {
                let mut cur = Some(*n);
                path.iter().rev().all(|name| {
                    let ok = cur.is_some_and(|c| c.has_tag_name(*name));
                    cur = cur.and_then(|c| c.parent_element());
                    ok
                })
            })
            .filter_map(|n| n.text())
            .collect()
    }

    #[test]
    fn selects_xml_is_well_formed_and_complete() {
        let moments = [moment(1, &[(100.0, 108.5)]), moment(2, &[(500.0, 510.0)])];
        let xml =
            export(&Timeline::selects("My VOD selects", &vod("/media/My VOD.mp4", 1000.0), &moments, 1.0).unwrap());
        let doc = parse(&xml);
        let root = doc.root_element();
        assert_eq!((root.tag_name().name(), root.attribute("version")), ("xmeml", Some("4")));
        assert_eq!(texts(&doc, &["sequence", "name"]), ["My VOD selects"]);
        // 8.5 s + 1 s gap + 10 s at 60 fps.
        assert_eq!(texts(&doc, &["sequence", "duration"]), ["1170"]);
        assert_eq!(texts(&doc, &["sequence", "rate", "timebase"]), ["60"]);
        let video_clips: Vec<_> = doc
            .descendants()
            .filter(|n| n.has_tag_name("clipitem") && n.attribute("id").unwrap().starts_with("clipitem-v"))
            .collect();
        assert_eq!(video_clips.len(), 2);
        assert_eq!(texts(&doc, &["video", "track", "clipitem", "in"]), ["6000", "30000"]);
        assert_eq!(texts(&doc, &["video", "track", "clipitem", "out"]), ["6510", "30600"]);
        assert_eq!(texts(&doc, &["video", "track", "clipitem", "start"]), ["0", "570"]);
        // Two audio tracks, one clip item per moment each.
        assert_eq!(
            doc.descendants()
                .filter(|n| n.has_tag_name("audio"))
                .flat_map(|a| a.children().filter(|c| c.has_tag_name("track")))
                .count(),
            2
        );
        assert_eq!(doc.descendants().filter(|n| n.has_tag_name("clipitem")).count(), 6);
        // The file is described once, referenced elsewhere.
        assert_eq!(texts(&doc, &["file", "pathurl"]), [path_url(Path::new("/media/My VOD.mp4"))]);
        assert_eq!(doc.descendants().filter(|n| n.has_tag_name("file")).count(), 6);
        // Markers: rank and title, the quote (escaped in the file) as the comment.
        assert_eq!(texts(&doc, &["marker", "name"]), ["#1 Moment 1", "#2 Moment 2"]);
        assert_eq!(texts(&doc, &["marker", "comment"]), ["quote 1 & <more>", "quote 2 & <more>"]);
        assert_eq!(texts(&doc, &["marker", "in"]), ["0", "570"]);
    }

    #[test]
    fn montage_xml_references_the_bumper_as_a_second_file() {
        let moments = [moment(1, &[(100.0, 110.0)]), moment(2, &[(50.0, 60.0)])];
        let mut bumper = vod("/media/bumper.mov", 0.75);
        bumper.audio.as_mut().unwrap().channels = 1;
        let b = Bumper { media: &bumper, length_s: 0.0, at_ends: false };
        let xml = export(&Timeline::montage("m", &vod("/media/v.mp4", 1000.0), &moments, 60.0, Some(b)).unwrap());
        let doc = parse(&xml);
        assert_eq!(texts(&doc, &["video", "track", "clipitem", "name"]), ["#2 Moment 2", "bumper", "#1 Moment 1"]);
        assert_eq!(texts(&doc, &["video", "track", "clipitem", "start"]), ["0", "600", "645"]);
        let urls = [path_url(Path::new("/media/v.mp4")), path_url(Path::new("/media/bumper.mov"))];
        assert_eq!(texts(&doc, &["file", "pathurl"]), urls);
        // The mono bumper sits on audio track 1 only.
        assert_eq!(
            doc.descendants()
                .filter(|n| n.has_tag_name("clipitem") && n.attribute("id").unwrap().starts_with("clipitem-a2"))
                .count(),
            2
        );
    }

    #[test]
    fn ntsc_rates() {
        let mut v = vod("/media/v.mp4", 100.0);
        v.video.as_mut().unwrap().frame_rate = FrameRate { num: 30000, den: 1001 };
        let xml = export(&Timeline::selects("s", &v, &[moment(1, &[(10.01, 20.02)])], 1.0).unwrap());
        assert!(xml.contains("<rate><timebase>30</timebase><ntsc>TRUE</ntsc></rate>"));
        assert!(xml.contains("<in>300</in><out>600</out>"));
    }

    #[test]
    #[cfg(windows)]
    fn path_urls() {
        assert_eq!(
            path_url(Path::new(r"C:\Videos\Ünïcode #1.mp4")),
            "file://localhost/C%3A/Videos/%C3%9Cn%C3%AFcode%20%231.mp4"
        );
        assert_eq!(path_url(Path::new(r"\\server\share\v.mp4")), "file://server/share/v.mp4");
    }

    #[test]
    #[cfg(not(windows))]
    fn path_urls() {
        assert_eq!(
            path_url(Path::new("/home/me/Ünïcode #1.mp4")),
            "file://localhost/home/me/%C3%9Cn%C3%AFcode%20%231.mp4"
        );
    }
}
