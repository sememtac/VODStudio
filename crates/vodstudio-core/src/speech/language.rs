//! The spoken language, detected once for the whole VOD from several stretches of it. Left to itself, whisper.cpp
//! detects it per chunk from the chunk's first 30 s, and music or silence there can turn a whole chunk into another
//! language.

use super::Engine;
use super::audio::{Audio, Plan};
use crate::cancel::CancelToken;
use crate::media::AUDIO_RATE;
use crate::{Error, Result};

/// Where to listen: up to `n` 30-second stretches, loudest first (talk, more often than not) and at least
/// `apart_s` apart, as sample offsets in time order, from the audio's power per 10-s block. Shorter audio gets one
/// stretch at 0.
pub fn probes(power: &[f64], n: usize, apart_s: f64) -> Vec<usize> {
    let block = AUDIO_RATE as usize * 10;
    if power.len() < 3 {
        return vec![0];
    }
    let mut windows: Vec<(f64, usize)> = (0..=power.len() - 3).map(|i| (power[i..i + 3].iter().sum(), i)).collect();
    windows.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let apart = (apart_s / 10.0).ceil().max(1.0) as usize;
    let mut picked: Vec<usize> = vec![];
    for (_, i) in windows {
        if picked.iter().all(|&p| p.abs_diff(i) >= apart) {
            picked.push(i);
            if picked.len() == n {
                break;
            }
        }
    }
    picked.sort_unstable();
    picked.into_iter().map(|i| i * block).collect()
}

/// The language heard most across up to five stretches of the audio, their probabilities summed: (code, mean
/// probability, stretches heard).
pub fn detect(
    engine: &mut dyn Engine,
    audio: &mut Audio,
    plan: &Plan,
    cancel: &CancelToken,
) -> Result<(String, f32, usize)> {
    let total_s = audio.samples as f64 / f64::from(AUDIO_RATE);
    let window = AUDIO_RATE as usize * 30;
    let at = probes(&plan.power, 5, (total_s / 5.0).min(300.0));
    let mut sums: Vec<(String, f32)> = vec![];
    for &a in &at {
        cancel.check()?;
        // Detection needs 30 s of audio: shorter files are padded with silence.
        let mut stretch = audio.read(a, (a + window).min(audio.samples))?;
        stretch.resize(window, 0.0);
        let heard = engine.languages(&stretch)?;
        if sums.is_empty() {
            sums = heard;
        } else {
            sums.iter_mut().zip(heard).for_each(|(sum, (_, p))| sum.1 += p);
        }
    }
    let (code, sum) = sums
        .into_iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .ok_or_else(|| Error::Tool { tool: "speech".into(), message: "no audio to detect the language in".into() })?;
    Ok((code, sum / at.len() as f32, at.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn takes_the_loudest_stretches_apart() {
        // 10 minutes, quiet, with loud stretches at 1:40-2:20 and 6:40-7:10: power per 10-s block.
        let mut power = vec![0.0001; 60];
        power[10..14].fill(0.25);
        power[40..43].fill(0.16);
        let block = AUDIO_RATE as usize * 10;
        assert_eq!(probes(&power, 2, 120.0), [10 * block, 40 * block]);
        assert_eq!(probes(&power[..2], 5, 60.0), [0], "under 30 s: one, padded");
    }
}
