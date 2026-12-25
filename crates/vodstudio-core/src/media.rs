//! ffprobe and ffmpeg as external tools: probing a VOD and extracting the 16 kHz mono audio the recognizer and
//! the signals stage read. Times are file time: seconds from the start of the container, as ffmpeg decodes it.

use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde::{Deserialize, Serialize};

use crate::cancel::CancelToken;
use crate::moments::Span;
use crate::{Error, Result};

/// Sample rate of extracted audio (what whisper expects).
pub const AUDIO_RATE: u32 = 16_000;

/// Where to find ffmpeg and ffprobe: `VODSTUDIO_FFMPEG` / `VODSTUDIO_FFPROBE` if set, else the `PATH`.
#[derive(Debug, Clone)]
pub struct MediaTools {
    pub ffmpeg: PathBuf,
    pub ffprobe: PathBuf,
}

impl Default for MediaTools {
    fn default() -> Self {
        let pick = |var: &str, name: &str| std::env::var_os(var).map(PathBuf::from).unwrap_or_else(|| name.into());
        Self { ffmpeg: pick("VODSTUDIO_FFMPEG", "ffmpeg"), ffprobe: pick("VODSTUDIO_FFPROBE", "ffprobe") }
    }
}

/// A frame rate as the exact fraction the container declares (30000/1001, not 29.97).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct FrameRate {
    pub num: u32,
    pub den: u32,
}

impl FrameRate {
    /// Parses ffprobe's "num/den" form; `None` for "0/0" and other unusable values.
    pub fn parse(s: &str) -> Option<Self> {
        let (num, den) = s.split_once('/').unwrap_or((s, "1"));
        let rate = Self { num: num.trim().parse().ok()?, den: den.trim().parse().ok()? };
        (rate.num > 0 && rate.den > 0).then_some(rate)
    }

    pub fn fps(&self) -> f64 {
        f64::from(self.num) / f64::from(self.den)
    }

    /// The whole-number rate editors label the timeline with (30 for 30000/1001).
    pub fn timebase(&self) -> u32 {
        self.fps().round() as u32
    }

    /// NTSC-style rates (30000/1001 and friends) run 0.1% slow against their timebase.
    pub fn ntsc(&self) -> bool {
        self.den == 1001
    }

    /// The frame that starts nearest to `seconds`.
    pub fn frame_at(&self, seconds: f64) -> i64 {
        (seconds * self.fps()).round() as i64
    }

    pub fn seconds_at(&self, frame: i64) -> f64 {
        frame as f64 * f64::from(self.den) / f64::from(self.num)
    }

    /// `seconds` moved to the nearest frame boundary.
    pub fn quantise(&self, seconds: f64) -> f64 {
        self.seconds_at(self.frame_at(seconds))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct VideoInfo {
    pub codec: String,
    pub width: u32,
    pub height: u32,
    pub frame_rate: FrameRate,
    pub start_s: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct AudioInfo {
    pub codec: String,
    pub sample_rate: u32,
    pub channels: u32,
    pub start_s: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct MediaInfo {
    pub path: PathBuf,
    pub duration_s: f64,
    /// The first video stream, if any.
    pub video: Option<VideoInfo>,
    /// The first audio stream (the one extracted), if any.
    pub audio: Option<AudioInfo>,
    pub audio_streams: u32,
}

impl MediaInfo {
    /// Parses `ffprobe -show_format -show_streams -of json` output.
    pub fn from_ffprobe_json(path: &Path, json: &str) -> Result<Self> {
        #[derive(Deserialize)]
        struct Probe {
            #[serde(default)]
            streams: Vec<Stream>,
            format: Option<Format>,
        }
        #[derive(Deserialize)]
        struct Format {
            duration: Option<String>,
        }
        #[derive(Deserialize)]
        struct Stream {
            codec_type: Option<String>,
            #[serde(default)]
            codec_name: String,
            width: Option<u32>,
            height: Option<u32>,
            r_frame_rate: Option<String>,
            avg_frame_rate: Option<String>,
            sample_rate: Option<String>,
            channels: Option<u32>,
            start_time: Option<String>,
            #[serde(default)]
            disposition: Disposition,
        }
        #[derive(Default, Deserialize)]
        struct Disposition {
            #[serde(default)]
            attached_pic: u8,
        }
        let bad = |message: String| Error::Parse { path: path.into(), message };
        let probe: Probe = serde_json::from_str(json).map_err(|e| bad(format!("ffprobe output: {e}")))?;
        let secs = |s: &Option<String>| s.as_deref().and_then(|s| s.parse::<f64>().ok());
        let duration_s = probe.format.as_ref().and_then(|f| secs(&f.duration)).unwrap_or(0.0);
        let kind = |s: &Stream, k: &str| s.codec_type.as_deref() == Some(k);

        // Cover art in audio files shows up as a one-frame video stream.
        let video = probe.streams.iter().find(|s| kind(s, "video") && s.disposition.attached_pic == 0).and_then(|s| {
            let rate = choose_rate(s.r_frame_rate.as_deref(), s.avg_frame_rate.as_deref())?;
            Some(VideoInfo {
                codec: s.codec_name.clone(),
                width: s.width.unwrap_or(0),
                height: s.height.unwrap_or(0),
                frame_rate: rate,
                start_s: secs(&s.start_time).unwrap_or(0.0),
            })
        });
        let audio_streams: Vec<&Stream> = probe.streams.iter().filter(|s| kind(s, "audio")).collect();
        let audio = audio_streams.first().map(|s| AudioInfo {
            codec: s.codec_name.clone(),
            sample_rate: s.sample_rate.as_deref().and_then(|r| r.parse().ok()).unwrap_or(0),
            channels: s.channels.unwrap_or(0),
            start_s: secs(&s.start_time).unwrap_or(0.0),
        });
        Ok(Self { path: path.into(), duration_s, video, audio, audio_streams: audio_streams.len() as u32 })
    }
}

/// The declared rate (`r_frame_rate`) unless it's implausible (some variable-rate files declare 1000/1 or the
/// stream's time base); then the average rate, snapped to a standard rate when it's within 0.5% of one.
fn choose_rate(r_frame_rate: Option<&str>, avg_frame_rate: Option<&str>) -> Option<FrameRate> {
    const STANDARD: [(u32, u32); 10] =
        [(24000, 1001), (24, 1), (25, 1), (30000, 1001), (30, 1), (48, 1), (50, 1), (60000, 1001), (60, 1), (120, 1)];
    let declared = r_frame_rate.and_then(FrameRate::parse).filter(|r| (1.0..=240.0).contains(&r.fps()));
    declared.or_else(|| {
        let avg = avg_frame_rate.and_then(FrameRate::parse)?;
        let snapped = STANDARD
            .iter()
            .map(|&(num, den)| FrameRate { num, den })
            .find(|s| (s.fps() / avg.fps() - 1.0).abs() < 0.005);
        Some(snapped.unwrap_or(avg))
    })
}

impl MediaTools {
    pub fn probe(&self, path: &Path) -> Result<MediaInfo> {
        if !path.is_file() {
            let source = std::io::Error::new(std::io::ErrorKind::NotFound, "no such file");
            return Err(Error::Io { path: path.into(), source });
        }
        let out = self
            .command(&self.ffprobe)
            .args(["-v", "error", "-show_format", "-show_streams", "-of", "json"])
            .arg(path)
            .output()
            .map_err(|e| self.spawn_error(&self.ffprobe, e))?;
        if !out.status.success() {
            return Err(tool_error(&self.ffprobe, String::from_utf8_lossy(&out.stderr).trim()));
        }
        MediaInfo::from_ffprobe_json(path, &String::from_utf8_lossy(&out.stdout))
    }

    /// The video frame at `seconds` as a JPEG `height` pixels high (a smaller video's frame stays its size), for a
    /// model that reads pictures. Nothing is written to disk.
    pub fn frame(&self, path: &Path, seconds: f64, height: u32) -> Result<Vec<u8>> {
        let (at, scale) = (format!("{:.3}", seconds.max(0.0)), format!("scale=-2:'min({height},ih)'"));
        let out = self
            .command(&self.ffmpeg)
            .args(["-nostdin", "-v", "error", "-ss", &at, "-i"])
            .arg(path)
            .args(["-frames:v", "1", "-vf", &scale, "-q:v", "4", "-f", "image2pipe", "-c:v", "mjpeg", "-"])
            .output()
            .map_err(|e| self.spawn_error(&self.ffmpeg, e))?;
        if !out.status.success() || out.stdout.is_empty() {
            let said = String::from_utf8_lossy(&out.stderr);
            let why = if said.trim().is_empty() { "no frame at that time" } else { said.trim() };
            return Err(tool_error(&self.ffmpeg, why));
        }
        Ok(out.stdout)
    }

    /// Writes the first audio stream as 16 kHz mono 16-bit WAV, the whole file or `range` of it. The file
    /// appears only when complete (written under a temporary name, then renamed), so a resumed job never
    /// trusts a half-written artifact. `progress` gets 0-1; `cancel` stops ffmpeg and removes the partial file.
    pub fn extract_audio(
        &self,
        media: &MediaInfo,
        out: &Path,
        range: Option<Span>,
        progress: &dyn Fn(f32),
        cancel: &CancelToken,
    ) -> Result<()> {
        if media.audio.is_none() {
            return Err(tool_error(&self.ffmpeg, &format!("{} has no audio stream", media.path.display())));
        }
        let partial = out.with_extension("wav.part");
        let mut cmd = self.command(&self.ffmpeg);
        cmd.args(["-nostdin", "-hide_banner", "-loglevel", "error", "-nostats", "-progress", "pipe:1", "-y"]);
        if let Some(r) = range {
            // Before -i: a fast keyframe seek, then decoded exactly to the requested time.
            cmd.arg("-ss").arg(format!("{:.3}", r.start)).arg("-t").arg(format!("{:.3}", r.len()));
        }
        cmd.arg("-i").arg(&media.path);
        cmd.args([
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            &AUDIO_RATE.to_string(),
            "-c:a",
            "pcm_s16le",
            "-f",
            "wav",
        ]);
        cmd.arg(&partial).stdout(Stdio::piped()).stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|e| self.spawn_error(&self.ffmpeg, e))?;
        let mut stderr = child.stderr.take().expect("stderr is piped");
        let stderr_reader = std::thread::spawn(move || {
            let mut s = String::new();
            let _ = stderr.read_to_string(&mut s);
            s
        });
        let total = range.map_or(media.duration_s, |r| r.len()).max(1e-3);
        for line in BufReader::new(child.stdout.take().expect("stdout is piped")).lines().map_while(|l| l.ok()) {
            if cancel.is_cancelled() {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stderr_reader.join();
                let _ = std::fs::remove_file(&partial);
                return Err(Error::Cancelled);
            }
            if let Some(us) = line.strip_prefix("out_time_us=").and_then(|v| v.parse::<f64>().ok()) {
                progress((us / 1e6 / total).clamp(0.0, 1.0) as f32);
            }
        }
        let status = child.wait().map_err(|e| self.spawn_error(&self.ffmpeg, e))?;
        let stderr = stderr_reader.join().unwrap_or_default();
        if !status.success() {
            let _ = std::fs::remove_file(&partial);
            return Err(tool_error(&self.ffmpeg, stderr.trim()));
        }
        std::fs::rename(&partial, out).map_err(|source| Error::Io { path: out.into(), source })?;
        progress(1.0);
        Ok(())
    }

    fn command(&self, program: &Path) -> Command {
        let mut cmd = Command::new(program);
        #[cfg(windows)]
        {
            // No console window flashing up when the desktop app runs a tool.
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        cmd
    }

    fn spawn_error(&self, program: &Path, e: std::io::Error) -> Error {
        if e.kind() == std::io::ErrorKind::NotFound {
            let var = if program == self.ffmpeg { "VODSTUDIO_FFMPEG" } else { "VODSTUDIO_FFPROBE" };
            tool_error(program, &format!("not found: install ffmpeg (it includes ffprobe) or set {var}"))
        } else {
            tool_error(program, &e.to_string())
        }
    }
}

fn tool_error(program: &Path, message: &str) -> Error {
    let tool = program.file_stem().map_or_else(|| program.display().to_string(), |s| s.to_string_lossy().into());
    Error::Tool { tool, message: message.into() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil;

    const PROBE: &str = r#"{
        "streams": [
            {"index": 0, "codec_type": "video", "codec_name": "h264", "width": 1920, "height": 1080,
             "r_frame_rate": "60/1", "avg_frame_rate": "1632004151/27202293", "start_time": "0.016000"},
            {"index": 1, "codec_type": "audio", "codec_name": "aac", "sample_rate": "48000", "channels": 2,
             "start_time": "0.000000"},
            {"index": 2, "codec_type": "audio", "codec_name": "aac", "sample_rate": "48000", "channels": 2}
        ],
        "format": {"duration": "14682.799667", "start_time": "0.000000"}
    }"#;

    #[test]
    fn parses_ffprobe_json() {
        let m = MediaInfo::from_ffprobe_json(Path::new("a.mp4"), PROBE).unwrap();
        assert!((m.duration_s - 14682.799667).abs() < 1e-9);
        let v = m.video.unwrap();
        assert_eq!((v.width, v.height, v.frame_rate), (1920, 1080, FrameRate { num: 60, den: 1 }));
        assert_eq!(v.start_s, 0.016);
        assert_eq!(m.audio.unwrap().sample_rate, 48000);
        assert_eq!(m.audio_streams, 2);
    }

    #[test]
    fn cover_art_is_not_video() {
        let json = r#"{"streams": [
            {"codec_type": "audio", "codec_name": "mp3", "sample_rate": "44100", "channels": 2},
            {"codec_type": "video", "codec_name": "mjpeg", "r_frame_rate": "90000/1", "disposition": {"attached_pic": 1}}
        ], "format": {"duration": "60.0"}}"#;
        let m = MediaInfo::from_ffprobe_json(Path::new("a.mp3"), json).unwrap();
        assert!(m.video.is_none() && m.audio.is_some());
    }

    #[test]
    fn frame_rates() {
        assert_eq!(FrameRate::parse("0/0"), None);
        let ntsc = FrameRate::parse("30000/1001").unwrap();
        assert!(ntsc.ntsc() && ntsc.timebase() == 30);
        assert_eq!(ntsc.frame_at(1001.0), 30000);
        assert_eq!(ntsc.seconds_at(30000), 1001.0);
        let sixty = FrameRate { num: 60, den: 1 };
        assert_eq!(sixty.frame_at(9022.517), 541351);
        assert_eq!((sixty.quantise(10.007), sixty.quantise(10.009)), (10.0, 601.0 / 60.0));
        // Implausible declared rates fall back to the average, snapped to a standard rate.
        assert_eq!(choose_rate(Some("1000/1"), Some("2997/100")), Some(FrameRate { num: 30000, den: 1001 }));
        assert_eq!(choose_rate(Some("60/1"), Some("59/1")), Some(sixty));
    }

    #[test]
    fn missing_tool_names_the_override() {
        let tools = MediaTools { ffmpeg: "ffmpeg".into(), ffprobe: "no-such-ffprobe-here".into() };
        let err = tools.probe(&Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml")).unwrap_err();
        assert!(err.to_string().contains("VODSTUDIO_FFPROBE"), "{err}");
    }

    /// Reads `VODSTUDIO_TEST_MEDIA`; skipped when it's unset.
    #[test]
    fn probe_and_extract_test_media() {
        let Some(vod) = testutil::test_media() else { return };
        let tools = MediaTools::default();
        let info = tools.probe(&vod).unwrap();
        assert!(info.duration_s > 90.0 && info.audio.is_some(), "{info:?}");
        let dir = testutil::scratch_dir("extract_audio");
        let wav = dir.join("audio.wav");
        let calls = std::cell::Cell::new(0);
        tools
            .extract_audio(
                &info,
                &wav,
                Some(Span { start: 60.0, end: 90.0 }),
                &|_| calls.set(calls.get() + 1),
                &CancelToken::new(),
            )
            .unwrap();
        let reader = hound::WavReader::open(&wav).unwrap();
        let spec = reader.spec();
        assert_eq!((spec.sample_rate, spec.channels, spec.bits_per_sample), (AUDIO_RATE, 1, 16));
        let seconds = reader.duration() as f64 / f64::from(AUDIO_RATE);
        assert!((seconds - 30.0).abs() < 0.05, "{seconds}");
        assert!(calls.get() > 0 && !wav.with_extension("wav.part").exists());
    }
}
