//! Optional speech-focused cleanup with RNNoise (the `nnnoiseless` port).
//!
//! RNNoise only understands 48 kHz audio in 10 ms frames, so other rates are
//! resampled on the way in and out. Both the resampler and the RNNoise delay
//! are compensated exactly: blending two copies that are even a few samples
//! apart would give a hollow, comb-filtered sound.

use nnnoiseless::DenoiseState;
use std::f64::consts::PI;

const RATE: u32 = 48_000;
const FRAME: usize = DenoiseState::FRAME_SIZE;
/// RNNoise's output lags its input by one frame.
const DELAY: usize = FRAME;

/// Replace `x` with `amount` of the RNNoise result plus the rest of `x`.
pub fn blend(x: &mut [f32], rate: u32, amount: f32) {
    if amount <= 0.0 || x.is_empty() {
        return;
    }
    // Long tapes are hundreds of megabytes per copy, so keep only one extra.
    let mut voice: Vec<f32> =
        if rate == RATE { x.to_vec() } else { resample(x, rate, RATE).collect() };
    rnnoise(&mut voice);
    let mix = |(s, v): (&mut f32, f32)| *s += (v - *s) * amount;
    if rate == RATE {
        x.iter_mut().zip(voice).for_each(mix);
    } else {
        x.iter_mut().zip(resample(&voice, RATE, rate)).for_each(mix);
    }
}

/// Run RNNoise in place, shifting its output back by the model's delay.
fn rnnoise(x: &mut [f32]) {
    const SCALE: f32 = 32768.0; // the model expects 16-bit sample values
    let mut state = DenoiseState::new();
    let (mut input, mut output) = ([0.0f32; FRAME], [0.0f32; FRAME]);
    for at in (0..x.len() + DELAY).step_by(FRAME) {
        for (i, s) in input.iter_mut().enumerate() {
            *s = x.get(at + i).copied().unwrap_or(0.0) * SCALE;
        }
        state.process_frame(&mut output, &input);
        // Lands one frame behind what was just read, so nothing unread is lost.
        if let Some(to) = at.checked_sub(DELAY) {
            for (s, o) in x[to..].iter_mut().zip(&output) {
                *s = o / SCALE;
            }
        }
    }
}

/// Windowed-sinc resampler with no net delay.
fn resample(x: &[f32], from: u32, to: u32) -> impl Iterator<Item = f32> + '_ {
    const HALF: usize = 32; // zero crossings on each side
    let g = gcd(from, to);
    let (up, down) = ((to / g) as usize, (from / g) as usize);
    // When lowering the rate, cut off below the new Nyquist and widen to match.
    let cutoff = (to as f64 / from as f64).min(1.0) * 0.97;
    let reach = (HALF as f64 / cutoff).ceil() as usize;
    let taps = 2 * reach;
    // One filter per fractional position; the ratio is rational so they repeat.
    let mut table = vec![0.0f32; up * taps];
    for phase in 0..up {
        let row = &mut table[phase * taps..(phase + 1) * taps];
        for (j, h) in row.iter_mut().enumerate() {
            let d = (j as f64 - (reach as f64 - 1.0)) - phase as f64 / up as f64;
            let w = (PI * d / (2.0 * reach as f64)).cos().powi(2);
            let s = PI * d * cutoff;
            *h = (w * cutoff * if s.abs() < 1e-9 { 1.0 } else { s.sin() / s }) as f32;
        }
        let sum: f32 = row.iter().sum();
        row.iter_mut().for_each(|h| *h /= sum);
    }
    let len = (x.len() as u64 * up as u64).div_ceil(down as u64) as usize;
    (0..len)
        .map(move |i| {
            let pos = i as u64 * down as u64;
            let (whole, phase) = ((pos / up as u64) as usize, (pos % up as u64) as usize);
            let row = &table[phase * taps..(phase + 1) * taps];
            let first = whole as isize - (reach as isize - 1);
            if first >= 0 && first as usize + taps <= x.len() {
                let src = &x[first as usize..first as usize + taps];
                // Fixed-width lanes let the compiler vectorize the sum.
                let mut acc = [0.0f32; 8];
                let (a, b) = (src.chunks_exact(8), row.chunks_exact(8));
                let tail: f32 = a.remainder().iter().zip(b.remainder()).map(|(s, h)| s * h).sum();
                for (s, h) in a.zip(b) {
                    for k in 0..8 {
                        acc[k] += s[k] * h[k];
                    }
                }
                acc.iter().sum::<f32>() + tail
            } else {
                let at = |j: usize| usize::try_from(first + j as isize).ok().and_then(|k| x.get(k));
                row.iter().enumerate().filter_map(|(j, h)| Some(at(j)? * h)).sum()
            }
        })
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Voice-like signal: gliding harmonics with a syllable rhythm.
    fn voice(rate: u32, secs: usize) -> Vec<f32> {
        let mut phase = 0.0f64;
        (0..rate as usize * secs)
            .map(|i| {
                let t = i as f64 / rate as f64;
                phase += 2.0 * PI * (140.0 + 25.0 * (2.0 * PI * 0.7 * t).sin()) / rate as f64;
                let env = (PI * 3.0 * t).sin().powi(2);
                let s: f64 = (1..20).map(|h| (phase * h as f64).sin() / h as f64).sum();
                (0.1 * env * s) as f32
            })
            .collect()
    }

    #[test]
    fn resampling_round_trip_has_no_delay_or_loss() {
        for rate in [44_100, 22_050, 32_000] {
            let x = voice(rate, 2);
            let up: Vec<f32> = resample(&x, rate, RATE).collect();
            let y: Vec<f32> = resample(&up, RATE, rate).collect();
            assert!(y.len() >= x.len());
            let worst = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(worst < 2e-3, "{rate}: off by {worst}");
        }
    }

    #[test]
    fn rnnoise_output_lines_up_with_input() {
        for rate in [48_000, 44_100] {
            let x = voice(rate, 6);
            let mut y = x.clone();
            blend(&mut y, rate, 1.0);
            assert_eq!(x.len(), y.len());
            let score = |lag: isize| -> f64 {
                (rate as usize..x.len() - 2000)
                    .map(|i| x[i] as f64 * y[(i as isize + lag) as usize] as f64)
                    .sum()
            };
            let best = (-700..700).max_by(|&a, &b| score(a).total_cmp(&score(b))).unwrap();
            assert!(best.abs() <= 1, "{rate}: misaligned by {best} samples");
        }
    }

    #[test]
    fn zero_amount_and_tiny_inputs() {
        let x = voice(44_100, 1);
        let mut y = x.clone();
        blend(&mut y, 44_100, 0.0);
        assert_eq!(x, y);
        for len in [0, 1, 479, 481] {
            blend(&mut vec![0.1; len], 44_100, 0.7);
        }
    }
}
