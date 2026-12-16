//! tapeclean: gentle noise reduction for digitized cassette interviews.

mod audio;
mod denoise;
mod filters;
mod neural;

use anyhow::{bail, Context, Result};
use clap::{Parser, ValueEnum};
use std::{
    path::{Path, PathBuf},
    time::Instant,
};

const EXTENSIONS: [&str; 7] = ["m4a", "mp4", "aac", "mp3", "flac", "wav", "ogg"];

#[derive(Parser)]
#[command(version, about = "Gentle STFT noise reduction for digitized cassette interviews")]
struct Args {
    /// Audio files, or folders of them. Originals are never modified.
    #[arg(required = true)]
    inputs: Vec<PathBuf>,

    /// Output folder [default: a "cleaned" folder next to each input file]
    #[arg(short, long)]
    out: Option<PathBuf>,

    /// Most that hiss is turned down, in dB. Try 10 (subtle) to 25 (heavy)
    #[arg(short, long, default_value_t = 15.0)]
    reduction: f32,

    /// Hiss estimate multiplier. Raise toward 2 if hiss flutters, lower toward 0.7 if speech dulls
    #[arg(short, long, default_value_t = 1.0)]
    strength: f32,

    /// Blend in this percentage of RNNoise neural voice cleanup, after the STFT. Try 50 to 80
    #[arg(short = 'v', long, value_name = "PERCENT", default_value_t = 0.0)]
    neural: f32,

    /// Learn the hiss from this hiss-only section, in seconds, e.g. 1.5-4 [default: automatic]
    #[arg(short, long, value_name = "FROM-TO", value_parser = parse_range)]
    noise: Option<(f64, f64)>,

    /// Only process this section, in seconds, e.g. 60-90. Good for trying settings
    #[arg(short, long, value_name = "FROM-TO", value_parser = parse_range)]
    preview: Option<(f64, f64)>,

    /// Also save what was removed, so you can check it for lost speech
    #[arg(long)]
    save_removed: bool,

    /// What to do with stereo files
    #[arg(short, long, value_enum, default_value_t = Channels::Keep)]
    channels: Channels,

    /// High-pass corner in Hz for rumble (0 = off)
    #[arg(long, default_value_t = 70.0)]
    highpass: f64,

    /// Do not look for mains hum
    #[arg(long)]
    no_hum: bool,

    /// Keep the original level instead of raising the peak to -1 dBFS
    #[arg(long)]
    no_normalize: bool,

    /// FFT size, a power of two [default: about 43 ms, i.e. 2048 at 44.1/48 kHz]
    #[arg(long)]
    fft: Option<usize>,

    /// Decode with ffmpeg instead of the built-in decoder
    #[arg(long)]
    ffmpeg: bool,

    /// Replace cleaned files that already exist
    #[arg(short, long)]
    force: bool,
}

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Channels {
    /// Leave channels as they are
    Keep,
    /// Average to mono
    Mix,
    /// Use only the left channel
    Left,
    /// Use only the right channel
    Right,
}

fn parse_range(s: &str) -> Result<(f64, f64), String> {
    let parsed = s.split_once('-').and_then(|(a, b)| Some((a.trim().parse().ok()?, b.trim().parse().ok()?)));
    match parsed {
        Some((a, b)) if a >= 0.0 && b > a => Ok((a, b)),
        _ => Err("expected FROM-TO in seconds, like 1.5-4".into()),
    }
}

fn is_audio(p: &Path) -> bool {
    p.is_file()
        && p.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| EXTENSIONS.contains(&e.to_lowercase().as_str()))
        // macOS leaves "._name.m4a" sidecar files on external drives.
        && !p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("._"))
}

fn collect(inputs: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for p in inputs {
        if p.is_dir() {
            let mut found = Vec::new();
            for entry in std::fs::read_dir(p)? {
                let path = entry?.path();
                if is_audio(&path) {
                    found.push(path);
                }
            }
            if found.is_empty() {
                eprintln!("no audio files in {}", p.display());
            }
            found.sort();
            files.extend(found);
        } else if p.is_file() {
            files.push(p.clone());
        } else {
            bail!("not found: {}", p.display());
        }
    }
    Ok(files)
}

fn clean(path: &Path, args: &Args) -> Result<()> {
    let dir = match &args.out {
        Some(d) => d.clone(),
        None => path.parent().unwrap_or(Path::new("")).join("cleaned"),
    };
    let stem = path.file_stem().context("bad file name")?.to_string_lossy();
    let tag = if args.preview.is_some() { "preview" } else { "clean" };
    let out = dir.join(format!("{stem}_{tag}.wav"));
    // Previews are for repeated tries, so they always overwrite.
    if out.exists() && !args.force && args.preview.is_none() {
        println!("  skipped: {} already exists (use --force)", out.display());
        return Ok(());
    }

    let started = Instant::now();
    let mut a = audio::read(path, args.ffmpeg)?;
    println!("  {:.1} min, {} Hz, {} channel(s)", a.seconds() / 60.0, a.rate, a.channels.len());

    if a.channels.len() > 1 {
        match args.channels {
            Channels::Keep => {}
            Channels::Left => a.channels.truncate(1),
            Channels::Right => a.channels = vec![a.channels.swap_remove(1)],
            Channels::Mix => {
                let n = a.channels.len() as f32;
                let rest = a.channels.split_off(1);
                for (i, s) in a.channels[0].iter_mut().enumerate() {
                    *s = (*s + rest.iter().map(|c| c[i]).sum::<f32>()) / n;
                }
            }
        }
    }

    let rate = a.rate;
    let to_samples = |(f, t): (f64, f64)| ((f * rate as f64) as usize, (t * rate as f64) as usize);
    let len = a.channels[0].len();
    // For a preview, still learn hum and hiss from the surrounding tape: process
    // an extra minute on each side, then trim. Times stay relative to the file.
    let (keep, context) = match args.preview.map(to_samples) {
        Some((f, _)) if f >= len => bail!("--preview starts after the end of the file"),
        Some((f, t)) if args.noise.is_some() => (f..t.min(len), 0..len),
        Some((f, t)) => {
            let pad = 60 * rate as usize;
            (f..t.min(len), f.saturating_sub(pad)..(t + pad).min(len))
        }
        None => (0..len, 0..len),
    };
    let settings = denoise::Settings {
        reduction_db: args.reduction,
        strength: args.strength,
        fft: args.fft,
        noise_range: args.noise.map(to_samples),
    };

    // Channels are independent, so give each its own thread.
    let results: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = std::mem::take(&mut a.channels)
            .into_iter()
            .map(|mut x| {
                let (settings, keep, context) = (&settings, keep.clone(), context.clone());
                scope.spawn(move || {
                    x.truncate(context.end);
                    x.drain(..context.start);
                    let keep = keep.start - context.start..keep.end - context.start;
                    let original = args.save_removed.then(|| x[keep.clone()].to_vec());
                    let hum = if args.no_hum { vec![] } else { filters::find_hum(&x, rate) };
                    if args.highpass > 0.0 {
                        filters::highpass(&mut x, rate, args.highpass);
                    }
                    filters::notch_all(&mut x, rate, &hum);
                    let hiss = denoise::denoise(&mut x, rate, settings);
                    neural::blend(&mut x, rate, args.neural / 100.0);
                    x.truncate(keep.end);
                    x.drain(..keep.start);
                    let removed = original.map(|mut o| {
                        o.iter_mut().zip(&x).for_each(|(o, c)| *o -= c);
                        o
                    });
                    (x, removed, hum, hiss)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("processing thread panicked")).collect()
    });

    if args.neural > 0.0 {
        println!("  neural voice cleanup blended at {}%", args.neural);
    }
    let (mut cleaned, mut removed) = (Vec::new(), Vec::new());
    for (i, (x, r, hum, hiss)) in results.into_iter().enumerate() {
        let hum = match hum.as_slice() {
            [] => "no hum found".into(),
            h => format!("hum notched at {} Hz", h.iter().map(|f| format!("{f:.1}")).collect::<Vec<_>>().join(", ")),
        };
        let hiss = match hiss {
            Some(db) => format!("hiss about {db:.0} dBFS"),
            None if args.noise.is_some() => bail!("--noise section is too short or past the end of the file"),
            None => "no hiss found, STFT stage skipped".into(),
        };
        println!("  channel {}: {hiss}; {hum}", i + 1);
        cleaned.push(x);
        removed.extend(r);
    }

    let peak = cleaned.iter().flatten().fold(0.0f32, |m, s| m.max(s.abs()));
    // Cap the boost so a nearly blank recording is not blown up.
    let gain = if args.no_normalize || peak == 0.0 { 1.0 } else { (0.891 / peak).min(10.0) };
    std::fs::create_dir_all(&dir).with_context(|| format!("cannot create {}", dir.display()))?;
    audio::write_wav(&out, rate, &cleaned, gain)?;
    if !removed.is_empty() {
        audio::write_wav(&dir.join(format!("{stem}_{tag}_removed.wav")), rate, &removed, gain)?;
    }
    println!("  saved {} ({:.1} s)", out.display(), started.elapsed().as_secs_f32());
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.fft.is_some_and(|n| !n.is_power_of_two() || !(256..=16384).contains(&n)) {
        bail!("--fft must be a power of two from 256 to 16384");
    }
    if !(0.0..=60.0).contains(&args.reduction) || !(0.1..=5.0).contains(&args.strength) {
        bail!("--reduction must be 0 to 60 and --strength 0.1 to 5");
    }
    if !(0.0..=100.0).contains(&args.neural) {
        bail!("--neural must be 0 to 100");
    }
    if !(0.0..=1000.0).contains(&args.highpass) {
        bail!("--highpass must be 0 to 1000");
    }
    let files = collect(&args.inputs)?;
    let mut failed = 0;
    for (i, f) in files.iter().enumerate() {
        println!("[{}/{}] {}", i + 1, files.len(), f.display());
        // One bad tape should not stop the rest of the batch.
        if let Err(e) = clean(f, &args) {
            eprintln!("  FAILED: {e:#}");
            failed += 1;
        }
    }
    if failed > 0 {
        bail!("{failed} of {} file(s) failed", files.len());
    }
    Ok(())
}
