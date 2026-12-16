//! STFT hiss reduction.
//!
//! For each overlapping ~43 ms frame: FFT, compare every bin with the estimated
//! tape-hiss level, scale the bin down according to how likely it is to be just
//! hiss, inverse FFT, overlap-add. Phase is left alone.
//!
//! The gain rule is Ephraim & Malah's log-spectral amplitude estimator with
//! "decision-directed" SNR smoothing. Compared with plain spectral subtraction
//! or a hard gate, it avoids most of the chirpy "musical noise".

use realfft::{num_complex::Complex, ComplexToReal, RealFftPlanner, RealToComplex};
use std::{f32::consts::PI, sync::Arc};

#[derive(Clone, Debug)]
pub struct Settings {
    /// Most a bin may be turned down, in dB. Leaves a soft bed of natural hiss.
    pub reduction_db: f32,
    /// Multiplier on the hiss estimate. Above 1 removes more, at more risk to speech.
    pub strength: f32,
    /// FFT length; None picks the power of two nearest 43 ms.
    pub fft: Option<usize>,
    /// Hiss-only section in samples; None finds pauses automatically.
    pub noise_range: Option<(usize, usize)>,
}

/// Shared FFT plumbing: sqrt-Hann window on the way in and out, 75% overlap.
struct Stft {
    n: usize,
    hop: usize,
    window: Vec<f32>,
    fwd: Arc<dyn RealToComplex<f32>>,
    inv: Arc<dyn ComplexToReal<f32>>,
    time: Vec<f32>,
    spec: Vec<Complex<f32>>,
}

impl Stft {
    fn new(n: usize) -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let (fwd, inv) = (planner.plan_fft_forward(n), planner.plan_fft_inverse(n));
        Stft {
            n,
            hop: n / 4,
            window: (0..n).map(|i| (PI * i as f32 / n as f32).sin()).collect(),
            time: fwd.make_input_vec(),
            spec: fwd.make_output_vec(),
            fwd,
            inv,
        }
    }

    fn frames(&self, len: usize) -> usize {
        (len + self.n - self.hop).div_ceil(self.hop)
    }

    /// Frame 0 starts before the audio so every sample gets full overlap.
    fn start(&self, frame: usize) -> isize {
        (frame * self.hop) as isize - (self.n - self.hop) as isize
    }

    fn forward(&mut self, x: &[f32], frame: usize) {
        let start = self.start(frame);
        for i in 0..self.n {
            let at = start + i as isize;
            let s = if at < 0 { 0.0 } else { x.get(at as usize).copied().unwrap_or(0.0) };
            self.time[i] = s * self.window[i];
        }
        self.fwd.process(&mut self.time, &mut self.spec).expect("buffer sizes match");
    }

    /// Run `edit` on every spectrum and resynthesize in place. That is safe
    /// because the samples finished by one frame are never read by a later one.
    fn process(&mut self, x: &mut [f32], mut edit: impl FnMut(usize, &mut [Complex<f32>])) {
        let mut overlap = vec![0.0f32; self.n];
        let scale = 1.0 / (2.0 * self.n as f32); // Hann at 75% overlap sums to 2
        for frame in 0..self.frames(x.len()) {
            self.forward(x, frame);
            edit(frame, &mut self.spec);
            // The inverse real FFT requires purely real DC and Nyquist bins.
            self.spec[0].im = 0.0;
            self.spec[self.n / 2].im = 0.0;
            self.inv.process(&mut self.spec, &mut self.time).expect("buffer sizes match");
            for i in 0..self.n {
                overlap[i] += self.time[i] * self.window[i] * scale;
            }
            let start = self.start(frame);
            for i in 0..self.hop {
                let at = start + i as isize;
                if at >= 0 && (at as usize) < x.len() {
                    x[at as usize] = overlap[i];
                }
            }
            overlap.copy_within(self.hop.., 0);
            overlap[self.n - self.hop..].fill(0.0);
        }
    }
}

/// Hiss power per bin, as snapshots through the file.
struct NoiseProfile {
    /// (center frame, power per bin), in time order.
    points: Vec<(usize, Vec<f32>)>,
}

impl NoiseProfile {
    fn average(stft: &mut Stft, x: &[f32], frames: &[usize]) -> Vec<f32> {
        let mut sum = vec![0.0f64; stft.n / 2 + 1];
        for &f in frames {
            stft.forward(x, f);
            for (s, c) in sum.iter_mut().zip(&stft.spec) {
                *s += c.norm_sqr() as f64;
            }
        }
        sum.iter().map(|s| (s / frames.len() as f64) as f32).collect()
    }

    /// From a section the user says is pure hiss.
    fn from_range(stft: &mut Stft, x: &[f32], (from, to): (usize, usize)) -> Option<Self> {
        let frames: Vec<usize> = (0..stft.frames(x.len()))
            .filter(|&f| {
                let s = stft.start(f);
                s >= from as isize && s + stft.n as isize <= to.min(x.len()) as isize
            })
            .collect();
        (!frames.is_empty())
            .then(|| NoiseProfile { points: vec![(0, Self::average(stft, x, &frames))] })
    }

    /// Learn hiss from the pauses. In every 40 s stretch the quietest 10% of
    /// frames are taken as hiss-only, so the profile follows the tape as its
    /// level and tone drift.
    fn automatic(stft: &mut Stft, x: &[f32], rate: u32) -> Option<Self> {
        let total = stft.frames(x.len());
        let bin = |hz: f32| ((hz * stft.n as f32 / rate as f32) as usize).min(stft.n / 2);
        let (lo, hi) = (bin(300.0), bin(6000.0));
        let raw: Vec<f32> = (0..total)
            .map(|f| {
                stft.forward(x, f);
                stft.spec[lo..hi].iter().map(|c| c.norm_sqr()).sum::<f32>()
            })
            .collect();
        // Average over ~100 ms so real pauses win over brief dips inside words.
        let level: Vec<f32> = (0..total)
            .map(|f| {
                let r = f.saturating_sub(4)..(f + 5).min(total);
                let n = r.len() as f32;
                raw[r].iter().sum::<f32>() / n
            })
            .collect();
        // Digital silence (deck stopped, padding) says nothing about the tape.
        // This corresponds to hiss near -90 dBFS. The edge frames are half empty.
        let silent = 1e-9 * (stft.n as f32 / 2.0) * (hi - lo) as f32 / (stft.n / 2) as f32;
        let usable = |f: &usize| *f >= 8 && f + 8 < total && level[*f] > silent;

        let per_sec = rate as f32 / stft.hop as f32;
        let (block, step) = ((40.0 * per_sec) as usize, (20.0 * per_sec) as usize);
        let mut points = Vec::new();
        let mut at = 0;
        loop {
            let end = (at + block).min(total);
            let mut frames: Vec<usize> = (at..end).filter(usable).collect();
            if frames.len() as f32 > 2.0 * per_sec || (at == 0 && end == total && !frames.is_empty())
            {
                frames.sort_by(|a, b| level[*a].total_cmp(&level[*b]));
                frames.truncate((frames.len() / 10).max(1));
                points.push(((at + end) / 2, Self::average(stft, x, &frames)));
            }
            if end == total {
                break;
            }
            at += step;
        }
        // A stretch of nonstop talking has no pauses and would read as "loud
        // hiss". Hold every point to within 6 dB of the file's typical level.
        for k in 0..stft.n / 2 + 1 {
            let mut all: Vec<f32> = points.iter().map(|p| p.1[k]).collect();
            all.sort_by(f32::total_cmp);
            if let Some(&typical) = all.get(all.len() / 2) {
                for p in &mut points {
                    p.1[k] = p.1[k].min(typical * 4.0);
                }
            }
        }
        (!points.is_empty()).then_some(NoiseProfile { points })
    }

    /// Hiss power at a frame, interpolated between snapshots.
    fn at(&self, frame: usize, out: &mut [f32]) {
        let i = self.points.partition_point(|p| p.0 <= frame);
        let last = self.points.len() - 1;
        let (a, b) = (&self.points[i.saturating_sub(1)], &self.points[i.min(last)]);
        let t = if b.0 > a.0 { (frame - a.0) as f32 / (b.0 - a.0) as f32 } else { 0.0 };
        for (o, (p, q)) in out.iter_mut().zip(a.1.iter().zip(&b.1)) {
            *o = p + (q - p) * t;
        }
    }

    /// Typical hiss level in dBFS, for the report.
    fn dbfs(&self, n: usize) -> f32 {
        let mut db: Vec<f32> = self
            .points
            .iter()
            .map(|p| 10.0 * (2.0 * p.1.iter().sum::<f32>() / (n as f32 * n as f32 / 2.0)).log10())
            .collect();
        db.sort_by(f32::total_cmp);
        db[db.len() / 2]
    }
}

/// Exponential integral E1 (Abramowitz & Stegun 5.1.53 and 5.1.56).
fn e1(x: f32) -> f32 {
    if x <= 1.0 {
        let x = x.max(1e-10);
        -x.ln() - 0.577_215_7
            + x * (0.99999193 + x * (-0.24991055 + x * (0.05519968 + x * (-0.00976004 + x * 0.00107857))))
    } else {
        let p = x * (x + 2.334733) + 0.250621;
        let q = x * (x + 3.330657) + 1.681534;
        p / q * (-x).exp() / x
    }
}

/// Log-spectral amplitude gain from prior SNR `xi` and measured SNR `gamma`.
fn lsa_gain(xi: f32, gamma: f32) -> f32 {
    let wiener = xi / (1.0 + xi);
    (wiener * (0.5 * e1(wiener * gamma)).exp()).min(1.0)
}

pub fn fft_size(rate: u32, requested: Option<usize>) -> usize {
    requested.unwrap_or_else(|| 1 << (rate as f32 * 0.043).log2().round() as u32)
}

/// Reduce steady noise in place. Returns the estimated hiss level in dBFS, or
/// None (audio untouched) if there was nothing to learn a profile from.
pub fn denoise(x: &mut [f32], rate: u32, s: &Settings) -> Option<f32> {
    let n = fft_size(rate, s.fft);
    let mut stft = Stft::new(n);
    let profile = match s.noise_range {
        Some(r) => NoiseProfile::from_range(&mut stft, x, r),
        None => NoiseProfile::automatic(&mut stft, x, rate),
    }?;

    let bins = n / 2 + 1;
    let floor = 10f32.powf(-s.reduction_db / 20.0);
    const SMOOTH: f32 = 0.97; // how much the SNR estimate leans on the last frame
    const XI_MIN: f32 = 0.003; // -25 dB

    let mut noise = vec![0.0f32; bins];
    let mut previous = vec![0.0f32; bins]; // last frame's estimated speech SNR
    let mut gain = vec![0.0f32; bins];
    stft.process(x, |frame, spec| {
        profile.at(frame, &mut noise);
        for k in 0..bins {
            let gamma = (spec[k].norm_sqr() / (noise[k] * s.strength + 1e-12)).min(1e4);
            let xi = SMOOTH * previous[k] + (1.0 - SMOOTH) * (gamma - 1.0).max(0.0);
            let first = lsa_gain(xi.max(XI_MIN), gamma);
            let speech = first * first * gamma;
            previous[k] = speech;
            // Second look with the updated SNR. This undoes the one-frame lag
            // of the smoothing, which would otherwise soften word onsets.
            gain[k] = lsa_gain(speech.max(XI_MIN), gamma).max(floor);
        }
        for k in 0..bins {
            let (a, b) = (gain[k.saturating_sub(1)], gain[(k + 1).min(bins - 1)]);
            spec[k] *= 0.25 * a + 0.5 * gain[k] + 0.25 * b;
        }
    });
    Some(profile.dbfs(n))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hiss(len: usize, amp: f32) -> Vec<f32> {
        let mut s = 12345u32;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32 * 2.0 - 1.0) * amp
            })
            .collect()
    }
    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|s| s * s).sum::<f32>() / x.len() as f32).sqrt()
    }
    fn settings() -> Settings {
        Settings { reduction_db: 15.0, strength: 1.0, fft: None, noise_range: None }
    }

    #[test]
    fn stft_round_trip_is_transparent() {
        for len in [1, 500, 2048, 50_001] {
            let x = hiss(len, 0.5);
            let mut y = x.clone();
            Stft::new(2048).process(&mut y, |_, _| {});
            assert!(x.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-5), "len {len}");
        }
    }

    #[test]
    fn e1_matches_reference_values() {
        for (x, want) in [(0.01, 4.037930), (0.5, 0.559774), (1.0, 0.219384), (5.0, 0.001148)] {
            assert!((e1(x) - want).abs() < 1e-4 * want.max(1.0), "E1({x}) = {}", e1(x));
        }
    }

    #[test]
    fn lowers_hiss_but_keeps_a_tone() {
        let rate = 44100;
        let mut x = hiss(rate * 10, 0.01);
        // Tone during seconds 4-6 only.
        for i in rate * 4..rate * 6 {
            x[i] += 0.2 * (2.0 * PI * 1000.0 * (i % rate) as f32 / rate as f32).sin();
        }
        let before = x.clone();
        denoise(&mut x, rate as u32, &settings()).unwrap();
        let db = |r: std::ops::Range<usize>| 20.0 * (rms(&x[r.clone()]) / rms(&before[r])).log10();
        assert!(db(rate..rate * 3) < -12.0, "hiss only fell {} dB", db(rate..rate * 3));
        assert!(db(rate * 4 + 4410..rate * 6 - 4410).abs() < 0.3);
    }

    #[test]
    fn silence_and_tiny_inputs_do_not_break() {
        for len in [0, 1, 100, 100_000] {
            let mut x = vec![0.0; len];
            denoise(&mut x, 44100, &settings());
            assert!(x.iter().all(|s| *s == 0.0));
        }
    }
}
