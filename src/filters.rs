//! Rumble and mains-hum removal with ordinary IIR filters.

use realfft::RealFftPlanner;
use std::f64::consts::{PI, SQRT_2};

/// Second-order filter (RBJ cookbook). f64 state: these corner frequencies are
/// tiny relative to the sample rate, where f32 gets noisy.
struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
}

impl Biquad {
    fn highpass(rate: f64, freq: f64, q: f64) -> Self {
        let (s, c) = (2.0 * PI * freq / rate).sin_cos();
        let alpha = s / (2.0 * q);
        let a0 = 1.0 + alpha;
        let k = (1.0 + c) / 2.0 / a0;
        Biquad { b: [k, -2.0 * k, k], a: [-2.0 * c / a0, (1.0 - alpha) / a0] }
    }

    fn notch(rate: f64, freq: f64, q: f64) -> Self {
        let (s, c) = (2.0 * PI * freq / rate).sin_cos();
        let alpha = s / (2.0 * q);
        let a0 = 1.0 + alpha;
        let m = -2.0 * c / a0;
        Biquad { b: [1.0 / a0, m, 1.0 / a0], a: [m, (1.0 - alpha) / a0] }
    }

    fn run(&self, x: &mut [f32]) {
        let (mut z1, mut z2) = (0.0, 0.0);
        for s in x {
            let i = *s as f64;
            let o = self.b[0] * i + z1;
            z1 = self.b[1] * i - self.a[0] * o + z2;
            z2 = self.b[2] * i - self.a[1] * o;
            *s = o as f32;
        }
    }
}

/// 12 dB/octave Butterworth high-pass.
pub fn highpass(x: &mut [f32], rate: u32, freq: f64) {
    Biquad::highpass(rate as f64, freq, 1.0 / SQRT_2).run(x);
}

/// Narrow notches, about 4 Hz wide, at each frequency.
pub fn notch_all(x: &mut [f32], rate: u32, freqs: &[f64]) {
    for &f in freqs {
        Biquad::notch(rate as f64, f, f / 4.0).run(x);
    }
}

/// Find mains hum and whichever harmonics actually stand out.
///
/// The fundamental is searched over 46-64 Hz instead of assuming exactly 50/60,
/// because hum recorded *onto* a tape shifts with playback speed error. Each
/// bin uses its 25th-percentile level over time: hum is always there, voices
/// come and go, so speech does not trigger false notches.
pub fn find_hum(x: &[f32], rate: u32) -> Vec<f64> {
    let rate = rate as f64;
    let n = (rate * 2.0) as usize; // 2 s blocks give 0.5 Hz bins
    let bin_hz = rate / n as f64;
    let hi = (500.0 / bin_hz) as usize;
    if x.len() < n * 4 {
        return vec![];
    }
    // At most 300 blocks, spread across the file.
    let blocks = (x.len() / n).min(300);
    let step = (x.len() - n) / (blocks - 1);
    let fft = RealFftPlanner::<f32>::new().plan_fft_forward(n);
    let (mut buf, mut spec) = (fft.make_input_vec(), fft.make_output_vec());
    let mut levels = vec![Vec::with_capacity(blocks); hi];
    for b in 0..blocks {
        for (i, o) in buf.iter_mut().enumerate() {
            let w = 0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos();
            *o = x[b * step + i] * w as f32;
        }
        fft.process(&mut buf, &mut spec).expect("buffer sizes match");
        for (l, s) in levels.iter_mut().zip(&spec) {
            l.push(s.norm_sqr());
        }
    }
    let steady: Vec<f64> = levels
        .iter_mut()
        .map(|l| {
            l.sort_by(f32::total_cmp);
            l[l.len() / 4] as f64
        })
        .collect();

    // Strongest bin within +/- `range` Hz, if it is `min_db` above its surroundings.
    let peak = |center: f64, range: f64, min_db: f64| -> Option<f64> {
        let lo = ((center - range) / bin_hz).round() as usize;
        let up = (((center + range) / bin_hz).round() as usize).min(hi - 2);
        let k = (lo..=up).max_by(|&a, &b| steady[a].total_cmp(&steady[b]))?;
        let w = (15.0 / bin_hz) as usize;
        let mut around = steady[k.saturating_sub(w).max(1)..(k + w).min(hi)].to_vec();
        around.sort_by(f64::total_cmp);
        let floor = around[around.len() / 2];
        if steady[k] <= 1e-9 || 10.0 * (steady[k] / floor.max(1e-12)).log10() < min_db {
            return None;
        }
        // Parabolic interpolation between bins.
        let (a, b, c) = (steady[k - 1].ln(), steady[k].ln(), steady[k + 1].ln());
        let shift = (0.5 * (a - c) / (a - 2.0 * b + c)).clamp(-0.5, 0.5);
        Some((k as f64 + if shift.is_finite() { shift } else { 0.0 }) * bin_hz)
    };

    let Some(f0) = peak(55.0, 9.0, 12.0) else { return vec![] };
    let mut found = vec![f0];
    for h in 2..=8 {
        let want = f0 * h as f64;
        if want + 15.0 < 500.0 {
            found.extend(peak(want, 0.5 * h as f64, 12.0));
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|s| s * s).sum::<f32>() / x.len() as f32).sqrt()
    }
    fn tone(f: f64) -> Vec<f32> {
        (0..44100 * 12).map(|i| (0.1 * (2.0 * PI * f * i as f64 / 44100.0).sin()) as f32).collect()
    }

    #[test]
    fn finds_and_removes_off_speed_hum() {
        // Mains hum from a tape playing 1.5% fast.
        let mut x = tone(60.9);
        let mut seed = 1u32;
        for s in &mut x {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *s += (seed as f32 / u32::MAX as f32 - 0.5) * 0.01;
        }
        let hum = find_hum(&x, 44100);
        assert_eq!(hum.len(), 1, "{hum:?}");
        assert!((hum[0] - 60.9).abs() < 0.15, "{hum:?}");
        let before = rms(&x);
        notch_all(&mut x, 44100, &hum);
        assert!(rms(&x[88200..]) < before * 0.1);
    }

    #[test]
    fn highpass_cuts_rumble_and_keeps_voice() {
        let (mut low, mut voice) = (tone(15.0), tone(200.0));
        highpass(&mut low, 44100, 70.0);
        highpass(&mut voice, 44100, 70.0);
        assert!(rms(&low[44100..]) < 0.0071 * 1.0);
        assert!(rms(&voice[44100..]) > 0.069);
    }
}
