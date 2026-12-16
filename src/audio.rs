//! Reading compressed audio and writing WAV.

use anyhow::{bail, Context, Result};
use std::{fs::File, path::Path, process::Command};
use symphonia::core::{
    audio::SampleBuffer, codecs::DecoderOptions, errors::Error as SymError, formats::FormatOptions,
    io::MediaSourceStream, meta::MetadataOptions, probe::Hint,
};

/// Decoded audio: one Vec of samples per channel, nominally in -1.0..=1.0.
pub struct Audio {
    pub rate: u32,
    pub channels: Vec<Vec<f32>>,
}

impl Audio {
    pub fn seconds(&self) -> f64 {
        self.channels[0].len() as f64 / self.rate as f64
    }
}

/// Decode with the built-in decoder, falling back to ffmpeg (if installed)
/// for formats it cannot handle, such as HE-AAC.
pub fn read(path: &Path, force_ffmpeg: bool) -> Result<Audio> {
    if force_ffmpeg {
        return read_ffmpeg(path);
    }
    read_symphonia(path).or_else(|e| {
        eprintln!("  built-in decoder failed ({e:#}); trying ffmpeg");
        read_ffmpeg(path)
    })
}

fn read_symphonia(path: &Path) -> Result<Audio> {
    let stream = MediaSourceStream::new(Box::new(File::open(path)?), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let mut format = symphonia::default::get_probe()
        .format(
            &hint,
            stream,
            &FormatOptions { enable_gapless: true, ..Default::default() },
            &MetadataOptions::default(),
        )
        .context("unrecognized audio file")?
        .format;

    let track = format.default_track().context("no audio track")?;
    let id = track.id;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .context("unsupported codec")?;

    let mut rate = 0;
    let mut channels: Vec<Vec<f32>> = Vec::new();
    let mut bad_packets = 0;
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.into()),
        };
        if packet.track_id() != id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(buf) => {
                let spec = *buf.spec();
                let n = spec.channels.count();
                if channels.is_empty() {
                    rate = spec.rate;
                    channels = vec![Vec::new(); n];
                } else if n != channels.len() || spec.rate != rate {
                    bail!("audio format changes partway through the file");
                }
                let mut samples = SampleBuffer::<f32>::new(buf.capacity() as u64, spec);
                samples.copy_interleaved_ref(buf);
                for frame in samples.samples().chunks_exact(n) {
                    for (ch, s) in channels.iter_mut().zip(frame) {
                        ch.push(*s);
                    }
                }
            }
            // A damaged packet costs about 20 ms. Keep its time slot so nothing shifts.
            Err(SymError::DecodeError(_)) => {
                bad_packets += 1;
                for ch in &mut channels {
                    ch.resize(ch.len() + packet.dur() as usize, 0.0);
                }
            }
            Err(e) => return Err(e.into()),
        }
    }
    if channels.is_empty() || channels[0].is_empty() {
        bail!("no audio could be decoded");
    }
    if bad_packets > 0 {
        eprintln!("  warning: {bad_packets} damaged packet(s) replaced with silence");
    }
    Ok(Audio { rate, channels })
}

fn read_ffmpeg(path: &Path) -> Result<Audio> {
    let tmp = std::env::temp_dir().join(format!("tapeclean-{}.wav", std::process::id()));
    let result = (|| {
        let status = Command::new("ffmpeg")
            .args(["-v", "error", "-nostdin", "-y", "-i"])
            .arg(path)
            .args(["-map", "0:a:0", "-c:a", "pcm_f32le"])
            .arg(&tmp)
            .status()
            .context("could not run ffmpeg (is it installed?)")?;
        if !status.success() {
            bail!("ffmpeg could not decode this file");
        }
        let mut reader = hound::WavReader::open(&tmp)?;
        let spec = reader.spec();
        let n = spec.channels as usize;
        let mut channels = vec![Vec::with_capacity(reader.duration() as usize); n];
        for (i, s) in reader.samples::<f32>().enumerate() {
            channels[i % n].push(s?);
        }
        if channels[0].is_empty() {
            bail!("file contains no audio");
        }
        Ok(Audio { rate: spec.sample_rate, channels })
    })();
    let _ = std::fs::remove_file(&tmp);
    result
}

/// Write 24-bit WAV. Goes to a temporary name first so that an interrupted run
/// never leaves a half-written file that looks finished.
pub fn write_wav(path: &Path, rate: u32, channels: &[Vec<f32>], gain: f32) -> Result<()> {
    let spec = hound::WavSpec {
        channels: channels.len() as u16,
        sample_rate: rate,
        bits_per_sample: 24,
        sample_format: hound::SampleFormat::Int,
    };
    const MAX: f32 = 8_388_607.0;
    let partial = path.with_extension("wav.partial");
    let mut w = hound::WavWriter::create(&partial, spec)
        .with_context(|| format!("cannot write {}", partial.display()))?;
    for i in 0..channels[0].len() {
        for ch in channels {
            w.write_sample((ch[i] * gain * MAX).round().clamp(-MAX, MAX) as i32)?;
        }
    }
    w.finalize()?;
    std::fs::rename(&partial, path)?;
    Ok(())
}
