//! Non-language signals: the voice-band level every 10 ms (cuts snap into the gaps between words) and loudness
//! against the stream's own rolling baseline (ranking uses it only as much as the criteria ask).

use std::f64::consts::PI;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::moments::Span;
use crate::{Error, Result};

/// Envelope resolution: one level per 10 ms.
pub const HOP_S: f64 = 0.01;

/// Voice-band (300-3400 Hz) level in dB every 10 ms from the start of the audio. Band-passing keeps game
/// sound effects and music bass from masking the gaps between words.
#[derive(Debug, Clone, PartialEq)]
pub struct Envelope {
    pub db: Vec<f32>,
    /// VOD time of the first value: where the audio it was made from starts (0, or a segment's start).
    pub start_s: f64,
}

impl Envelope {
    pub fn from_samples(samples: impl IntoIterator<Item = f32>, sample_rate: u32) -> Self {
        let fs = f64::from(sample_rate);
        // 4th-order Butterworth high-pass at 300 Hz and low-pass at 3400 Hz, two sections each.
        let mut band = [
            Biquad::new(Pass::High, 300.0, BUTTER4_Q[0], fs),
            Biquad::new(Pass::High, 300.0, BUTTER4_Q[1], fs),
            Biquad::new(Pass::Low, 3400.0, BUTTER4_Q[0], fs),
            Biquad::new(Pass::Low, 3400.0, BUTTER4_Q[1], fs),
        ];
        let hop = (sample_rate / 100).max(1) as usize;
        let mut db = Vec::new();
        let (mut sum, mut n) = (0.0f64, 0usize);
        for x in samples {
            let y = band.iter_mut().fold(f64::from(x), |v, f| f.process(v));
            sum += y * y;
            n += 1;
            if n == hop {
                db.push((20.0 * ((sum / hop as f64).sqrt() + 1e-7).log10()) as f32);
                (sum, n) = (0.0, 0);
            }
        }
        Self { db, start_s: 0.0 }
    }

    /// Reads a PCM WAV (any rate; channels are averaged).
    pub fn from_wav(path: &Path) -> Result<Self> {
        let bad = |e: hound::Error| Error::Parse { path: path.into(), message: e.to_string() };
        let reader = hound::WavReader::open(path).map_err(bad)?;
        let spec = reader.spec();
        let channels = usize::from(spec.channels.max(1));
        let samples: Box<dyn Iterator<Item = f32>> = match spec.sample_format {
            hound::SampleFormat::Float => Box::new(reader.into_samples::<f32>().map_while(|s| s.ok())),
            hound::SampleFormat::Int => {
                let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
                Box::new(reader.into_samples::<i32>().map_while(|s| s.ok()).map(move |s| s as f32 * scale))
            }
        };
        if channels == 1 {
            return Ok(Self::from_samples(samples, spec.sample_rate));
        }
        let mut samples = samples.peekable();
        let mono = std::iter::from_fn(move || {
            samples.peek()?;
            Some(samples.by_ref().take(channels).sum::<f32>() / channels as f32)
        });
        Ok(Self::from_samples(mono, spec.sample_rate))
    }

    /// Little-endian f32, one value per 10 ms.
    pub fn save(&self, path: &Path) -> Result<()> {
        let io = |source| Error::Io { path: path.into(), source };
        let mut w = BufWriter::new(std::fs::File::create(path).map_err(io)?);
        for v in &self.db {
            w.write_all(&v.to_le_bytes()).map_err(io)?;
        }
        w.flush().map_err(io)
    }

    pub fn load(path: &Path) -> Result<Self> {
        let io = |source| Error::Io { path: path.into(), source };
        let mut bytes = Vec::new();
        BufReader::new(std::fs::File::open(path).map_err(io)?).read_to_end(&mut bytes).map_err(io)?;
        let db = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Ok(Self { db, start_s: 0.0 })
    }

    pub fn duration_s(&self) -> f64 {
        self.db.len() as f64 * HOP_S
    }

    /// The start of the quietest 10 ms between `t - before_s` and `t + after_s`, so a cut lands between
    /// syllables; near-ties go to the point nearest `t` (0.02 dB per 10 ms of distance). An in point searches
    /// mostly before the first word and an out point mostly after the last, so neither clips speech.
    pub fn quietest(&self, t: f64, before_s: f64, after_s: f64) -> f64 {
        let local = t - self.start_s;
        // The epsilon keeps 0.75 / 0.01 = 74.999... on frame 75.
        let a = ((local - before_s) / HOP_S + 1e-6).floor().max(0.0) as usize;
        let b =
            (((local + after_s) / HOP_S + 1e-6).floor().max(-1.0) as i64 + 1).clamp(0, self.db.len() as i64) as usize;
        if b <= a {
            return t;
        }
        let cost = |i: usize| f64::from(self.db[i]) + 0.02 * ((i as f64 * HOP_S - local) / HOP_S).abs();
        let best = (a..b).min_by(|&x, &y| cost(x).total_cmp(&cost(y))).unwrap_or(a);
        self.start_s + best as f64 * HOP_S
    }

    /// Loudness every 0.5 s against a rolling one-minute baseline.
    pub fn loudness(&self) -> Loudness {
        Loudness::from_envelope(self)
    }
}

/// Voice-band loudness every 0.5 s as a robust z-score against the rolling one-minute median (so a quiet
/// stream and a loud one are judged against themselves), smoothed over 2 s so single clicks don't count.
/// Muted stretches (digital silence: muted VOD segments, stream audio off) score 0.
#[derive(Debug, Clone, PartialEq)]
pub struct Loudness {
    pub db: Vec<f32>,
    pub z: Vec<f32>,
    pub muted: Vec<bool>,
    /// VOD time of the first value (the envelope's).
    pub start_s: f64,
}

impl Loudness {
    pub const HOP_S: f64 = 0.5;
    const MUTED_DB: f64 = -85.0;

    fn from_envelope(env: &Envelope) -> Self {
        let per = (Self::HOP_S / HOP_S).round() as usize;
        let db: Vec<f64> = env
            .db
            .chunks_exact(per)
            .map(|c| {
                let power = c.iter().map(|&d| 10f64.powf(f64::from(d) / 10.0)).sum::<f64>() / per as f64;
                10.0 * (power + 1e-14).log10()
            })
            .collect();
        let muted: Vec<bool> = db.iter().map(|&d| d < Self::MUTED_DB).collect();
        let window = (60.0 / Self::HOP_S) as usize + 1;
        let median = rolling_median(&db, window);
        let deviation: Vec<f64> = db.iter().zip(&median).map(|(d, m)| (d - m).abs()).collect();
        let mad = rolling_median(&deviation, window);
        let z: Vec<f64> =
            (0..db.len()).map(|i| if muted[i] { 0.0 } else { (db[i] - median[i]) / (mad[i] * 1.4826 + 1.0) }).collect();
        // 2 s moving average.
        let mut smooth: Vec<f32> = (0..z.len())
            .map(|i| {
                let (a, b) = (i.saturating_sub(2), (i + 2).min(z.len()));
                (z[a..b].iter().sum::<f64>() / (b - a) as f64) as f32
            })
            .collect();
        // Next to a long mute (5 s or more) the rolling baseline is dragged down: no loudness within 30 s of one.
        let (min_run, margin) = ((5.0 / Self::HOP_S) as usize, (30.0 / Self::HOP_S) as usize);
        let mut i = 0;
        while i < muted.len() {
            let run = muted[i..].iter().take_while(|&&m| m).count();
            if run >= min_run {
                let end = (i + run + margin).min(smooth.len());
                smooth[i.saturating_sub(margin)..end].fill(0.0);
            }
            i += run.max(1);
        }
        Self { db: db.iter().map(|&d| d as f32).collect(), z: smooth, muted, start_s: env.start_s }
    }

    /// The highest z within `span`, or 0 when the span is outside the audio.
    pub fn peak_z(&self, span: Span) -> f32 {
        let a = ((span.start - self.start_s) / Self::HOP_S).floor().max(0.0) as usize;
        let b = (((span.end - self.start_s) / Self::HOP_S).ceil().max(0.0) as usize).min(self.z.len());
        self.z.get(a..b).and_then(|w| w.iter().copied().reduce(f32::max)).unwrap_or(0.0)
    }
}

/// Median over a centred window, edges padded with the edge value.
fn rolling_median(values: &[f64], window: usize) -> Vec<f64> {
    let half = window / 2;
    let n = values.len();
    let mut buf = Vec::with_capacity(window);
    (0..n)
        .map(|i| {
            buf.clear();
            buf.extend((0..window).map(|k| values[(i + k).saturating_sub(half).min(n - 1)]));
            let mid = buf.len() / 2;
            *buf.select_nth_unstable_by(mid, f64::total_cmp).1
        })
        .collect()
}

/// Section Qs of a 4th-order Butterworth filter: 1 / (2 cos(pi/8)) and 1 / (2 cos(3 pi/8)).
const BUTTER4_Q: [f64; 2] = [0.541_196_100_146_197, 1.306_562_964_876_376_6];

#[derive(Clone, Copy)]
enum Pass {
    Low,
    High,
}

/// A second-order section (RBJ audio EQ cookbook), direct form II transposed.
#[derive(Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    fn new(pass: Pass, f0: f64, q: f64, fs: f64) -> Self {
        let (sin, cos) = (2.0 * PI * f0 / fs).sin_cos();
        let alpha = sin / (2.0 * q);
        let a0 = 1.0 + alpha;
        let (b0, b1, b2) = match pass {
            Pass::Low => ((1.0 - cos) / 2.0, 1.0 - cos, (1.0 - cos) / 2.0),
            Pass::High => ((1.0 + cos) / 2.0, -(1.0 + cos), (1.0 + cos) / 2.0),
        };
        Self { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: -2.0 * cos / a0, a2: (1.0 - alpha) / a0, z1: 0.0, z2: 0.0 }
    }

    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil;

    fn tone(hz: f64, amp: f64, seconds: f64) -> impl Iterator<Item = f32> {
        let n = (seconds * 16_000.0) as usize;
        (0..n).map(move |i| (amp * (2.0 * PI * hz * i as f64 / 16_000.0).sin()) as f32)
    }

    #[test]
    fn passes_the_voice_band_only() {
        let samples = tone(1000.0, 0.5, 1.0).chain(std::iter::repeat_n(0.0, 16_000)).chain(tone(50.0, 0.5, 1.0));
        let env = Envelope::from_samples(samples.chain(tone(7000.0, 0.5, 1.0)), 16_000);
        assert_eq!(env.db.len(), 400);
        let mean = |a: usize, b: usize| env.db[a..b].iter().sum::<f32>() / (b - a) as f32;
        let sine_rms_db = 20.0 * (0.5f32 / 2f32.sqrt()).log10();
        assert!((mean(20, 90) - sine_rms_db).abs() < 0.5, "1 kHz: {}", mean(20, 90));
        assert!(mean(120, 190) < -100.0, "silence: {}", mean(120, 190));
        assert!(mean(220, 290) < sine_rms_db - 50.0, "50 Hz: {}", mean(220, 290));
        assert!(mean(320, 390) < sine_rms_db - 20.0, "7 kHz: {}", mean(320, 390));
    }

    #[test]
    fn snaps_to_the_quietest_point_nearest_the_cut() {
        let mut db = vec![-20.0f32; 300];
        db[95] = -60.0; // 0.95 s
        db[140] = -60.0; // 1.40 s: as quiet, but outside an in point's window
        let env = Envelope { db, start_s: 0.0 };
        assert!((env.quietest(1.0, 0.25, 0.05) - 0.95).abs() < 1e-9);
        assert!((env.quietest(1.2, 0.05, 0.25) - 1.40).abs() < 1e-9);
        // Equal levels everywhere: the cut stays put.
        assert!((Envelope { db: vec![-30.0; 300], start_s: 0.0 }.quietest(1.5, 0.25, 0.25) - 1.5).abs() < 1e-9);
        // Outside the audio: unchanged.
        assert_eq!(env.quietest(10.0, 0.25, 0.25), 10.0);
    }

    #[test]
    fn an_envelope_of_a_segment_answers_in_vod_time() {
        let mut db = vec![-30.0f32; 300];
        db[95] = -60.0; // 0.95 s into the audio
        let env = Envelope { db, start_s: 3600.0 };
        assert!((env.quietest(3601.0, 0.25, 0.05) - 3600.95).abs() < 1e-9);
        let mut db = vec![-40.0f32; 12_000];
        db[6000..6300].fill(-15.0); // loud 60-63 s into the audio
        let loud = Envelope { db, start_s: 3600.0 }.loudness();
        assert!(loud.peak_z(Span { start: 3660.0, end: 3663.0 }) > 5.0);
        assert_eq!(loud.peak_z(Span { start: 60.0, end: 63.0 }), 0.0, "before the segment");
    }

    #[test]
    fn save_load_round_trip() {
        let path = testutil::scratch_dir("envelope").join("env.f32");
        let env = Envelope { db: vec![-12.5, -80.0, 0.0], start_s: 0.0 };
        env.save(&path).unwrap();
        assert_eq!(Envelope::load(&path).unwrap(), env);
    }

    #[test]
    fn loudness_flags_a_shout_and_ignores_muted_audio() {
        // Two minutes of -40 dB talk with ±2 dB variation, a 3 s shout at 60 s, 10 s muted at 105 s.
        let mut db: Vec<f32> = (0..12_000).map(|i| -40.0 + 2.0 * ((i / 50) % 3) as f32 - 2.0).collect();
        db[6000..6300].fill(-15.0);
        db[10_500..11_500].fill(-140.0);
        let loud = Envelope { db, start_s: 0.0 }.loudness();
        assert_eq!(loud.z.len(), 240);
        assert!(loud.peak_z(Span { start: 60.0, end: 63.0 }) > 5.0);
        assert!(loud.peak_z(Span { start: 20.0, end: 40.0 }) < 1.5);
        assert!(loud.muted[220] && loud.z[220] == 0.0);
        // Within 30 s of the 10 s mute, nothing counts as loud.
        assert!(loud.z[150..240].iter().all(|&z| z == 0.0));
    }

    /// Reads `VODSTUDIO_TEST_MEDIA`; skipped when it's unset.
    #[test]
    fn envelope_of_test_media() {
        let Some(vod) = testutil::test_media() else { return };
        let tools = crate::media::MediaTools::default();
        let info = tools.probe(&vod).unwrap();
        let wav = testutil::scratch_dir("envelope_media").join("audio.wav");
        tools
            .extract_audio(&info, &wav, Some(Span { start: 600.0, end: 630.0 }), &|_| (), &Default::default())
            .unwrap();
        let env = Envelope::from_wav(&wav).unwrap();
        assert!((env.db.len() as i64 - 3000).abs() <= 1, "{}", env.db.len());
        let (lo, hi) = env.db.iter().fold((f32::MAX, f32::MIN), |(lo, hi), &d| (lo.min(d), hi.max(d)));
        assert!(hi - lo > 20.0, "flat envelope {lo}..{hi}: no speech in the test window?");
    }
}
