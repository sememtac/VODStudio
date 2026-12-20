//! The audio being transcribed, a piece at a time: one pass over the WAV plans the chunks (each cut at a quiet
//! point) and measures its loudness; then each chunk, or a 30-s stretch for language detection, is read on its own.
//! A long VOD never sits in memory whole (4 hours as f32 would be about 0.9 GB; a 10-minute chunk is 38 MB).

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use crate::media::AUDIO_RATE;
use crate::{Error, Result};

/// The WAV extracted for transcription: 16 kHz, mono, 16-bit.
pub struct Audio {
    path: PathBuf,
    reader: hound::WavReader<BufReader<File>>,
    /// How many samples its header says it has.
    pub samples: usize,
}

impl Audio {
    pub fn open(path: &Path) -> Result<Self> {
        let reader = hound::WavReader::open(path).map_err(|e| bad(path, e))?;
        let spec = reader.spec();
        if spec.sample_rate != AUDIO_RATE || spec.channels != 1 || spec.bits_per_sample != 16 {
            return Err(Error::Parse { path: path.into(), message: "not 16 kHz mono 16-bit audio".into() });
        }
        Ok(Self { path: path.into(), samples: reader.duration() as usize, reader })
    }

    /// Samples `a..b` (fewer when the file ends early), in -1..1.
    pub fn read(&mut self, a: usize, b: usize) -> Result<Vec<f32>> {
        self.reader.seek(a as u32).map_err(|source| Error::Io { path: self.path.clone(), source })?;
        Ok(self.reader.samples::<i16>().take(b.saturating_sub(a)).map_while(|s| s.ok()).map(sample).collect())
    }
}

fn bad(path: &Path, e: hound::Error) -> Error {
    Error::Parse { path: path.into(), message: e.to_string() }
}

fn sample(s: i16) -> f32 {
    f32::from(s) / 32768.0
}

/// What one pass over the audio finds.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// Sample ranges of about `chunk_s` each, every cut at the quietest 10 ms within `search_s` of its mark, so a
    /// cut rarely splits a word.
    pub chunks: Vec<(usize, usize)>,
    /// Mean power of each 10-s block (the last one may be shorter): where to listen for the language.
    pub power: Vec<f64>,
}

/// Plans `audio` in one pass, holding no more than a chunk of it.
pub fn plan(audio: &mut Audio, chunk_s: f64, search_s: f64) -> Result<Plan> {
    let rate = AUDIO_RATE as usize;
    let (chunk, search, frame, block) =
        ((chunk_s * rate as f64) as usize, (search_s * rate as f64) as usize, rate / 100, rate * 10);
    audio.reader.seek(0).map_err(|source| Error::Io { path: audio.path.clone(), source })?;
    let mut samples = audio.reader.samples::<i16>().map_while(|s| s.ok()).map(sample);
    let (mut power, mut sum, mut summed) = (vec![], 0.0f64, 0usize);
    // Reads the next sample, measuring it on the way; `None` at the end of the file.
    let mut next = || {
        let x = samples.next()?;
        sum += f64::from(x) * f64::from(x);
        summed += 1;
        if summed == block {
            power.push(sum / block as f64);
            (sum, summed) = (0.0, 0);
        }
        Some(x)
    };
    // The samples from the current chunk's start (`start`), as many as the next cut needs.
    let (mut chunks, mut window, mut start, mut n) = (vec![], Vec::<f32>::new(), 0usize, audio.samples);
    while n - start > chunk + search {
        let mark = start + chunk;
        let (lo, hi) = (mark - search, (mark + search).min(n - frame));
        while start + window.len() < hi + frame {
            match next() {
                Some(x) => window.push(x),
                None => break,
            }
        }
        if start + window.len() < hi + frame {
            // The file ended before its header said: plan what's there.
            n = start + window.len();
            continue;
        }
        let energy = |a: usize| window[a - start..a - start + frame].iter().map(|x| x * x).sum::<f32>();
        let cut = (lo..hi).step_by(frame.max(1)).min_by(|&a, &b| energy(a).total_cmp(&energy(b))).unwrap_or(mark);
        chunks.push((start, cut));
        window.drain(..cut - start);
        start = cut;
    }
    // The rest is measured, not kept.
    let mut rest = start + window.len();
    while next().is_some() {
        rest += 1;
    }
    let n = n.min(rest);
    if start < n {
        chunks.push((start, n));
    }
    if summed > 0 {
        power.push(sum / summed as f64);
    }
    Ok(Plan { chunks, power })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil;

    /// The cuts made on the whole audio at once, as transcription did before it streamed: the reference.
    fn chunk_bounds(samples: &[f32], rate: u32, chunk_s: f64, search_s: f64) -> Vec<(usize, usize)> {
        let (rate, n) = (rate as usize, samples.len());
        let (chunk, search, frame) = ((chunk_s * rate as f64) as usize, (search_s * rate as f64) as usize, rate / 100);
        let mut bounds = vec![];
        let mut start = 0;
        while n - start > chunk + search {
            let mark = start + chunk;
            let (lo, hi) = (mark - search, (mark + search).min(n - frame));
            let energy = |a: usize| samples[a..a + frame].iter().map(|x| x * x).sum::<f32>();
            let cut = (lo..hi).step_by(frame.max(1)).min_by(|&a, &b| energy(a).total_cmp(&energy(b))).unwrap_or(mark);
            bounds.push((start, cut));
            start = cut;
        }
        if start < n {
            bounds.push((start, n));
        }
        bounds
    }

    fn wav(name: &str, samples: &[i16]) -> PathBuf {
        // A folder per test: making one empties it, and tests run side by side.
        let path = testutil::scratch_dir(&format!("speech_audio_{}", name.trim_end_matches(".wav"))).join(name);
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: AUDIO_RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(&path, spec).unwrap();
        samples.iter().for_each(|s| w.write_sample(*s).unwrap());
        w.finalize().unwrap();
        path
    }

    #[test]
    fn plans_the_cuts_the_whole_audio_gets_holding_a_chunk() {
        // 75 s of noise with quiet spots near the 20-s marks; chunks of 20 s, cuts searched 2 s around each mark.
        let rate = AUDIO_RATE as usize;
        let mut samples: Vec<i16> = (0..75 * rate).map(|i| ((i * 7919 % 2000) as i16 - 1000) * 8).collect();
        samples[19 * rate..19 * rate + 200].fill(0);
        samples[41 * rate..41 * rate + 200].fill(3);
        let path = wav("noise.wav", &samples);
        let mut audio = Audio::open(&path).unwrap();
        let plan = plan(&mut audio, 20.0, 2.0).unwrap();
        let whole: Vec<f32> = samples.iter().map(|s| sample(*s)).collect();
        assert_eq!(plan.chunks, chunk_bounds(&whole, AUDIO_RATE, 20.0, 2.0));
        assert_eq!(plan.chunks[0], (0, 19 * rate));
        assert_eq!(plan.chunks.last().unwrap().1, 75 * rate);
        // Loudness per 10-s block, the same as measured on the whole audio.
        let power: Vec<f64> = whole
            .chunks(rate * 10)
            .map(|c| c.iter().map(|s| f64::from(*s) * f64::from(*s)).sum::<f64>() / c.len() as f64)
            .collect();
        assert_eq!(plan.power, power);
        // Any range reads back as it was written.
        let (a, b) = plan.chunks[1];
        assert_eq!(audio.read(a, b).unwrap(), whole[a..b]);
        assert_eq!(audio.read(74 * rate, 80 * rate).unwrap().len(), rate, "a range past the end stops there");
    }

    #[test]
    fn short_audio_is_one_chunk() {
        let path = wav("short.wav", &vec![100; AUDIO_RATE as usize * 5]);
        let plan = plan(&mut Audio::open(&path).unwrap(), 600.0, 10.0).unwrap();
        assert_eq!((plan.chunks, plan.power.len()), (vec![(0, AUDIO_RATE as usize * 5)], 1));
    }
}
