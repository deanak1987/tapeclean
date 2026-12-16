# tapeclean

Reduces hiss, hum and rumble in digitized cassette interviews. Reads m4a (also
mp3, flac, wav, ogg) and writes 24-bit WAV into a `cleaned` folder next to the
originals. Originals are never modified.

## Build

Install Rust from https://rustup.rs, then in this folder:

    cargo build --release

The program is `target/release/tapeclean` (`tapeclean.exe` on Windows).
ffmpeg is optional. It is used only when the built-in decoder can't read a file.

### GitHub Codespaces

Open the repo in a codespace. The first start installs Rust and ffmpeg and
builds `tapeclean`. Drag recordings into the `tapes` folder, run
`tapeclean tapes`, then right-click results in `tapes/cleaned` to download them.
Audio files are ignored by git, so recordings are never committed. After
changing the code, run `cargo install --path .` again.

## Use

    tapeclean path/to/interviews            # a whole folder
    tapeclean "Side A.m4a" --save-removed   # one file, plus what was taken out

    tapeclean path/to/interviews -v 70      # add neural voice cleanup

### Find good settings first

    tapeclean "Side A.m4a" --preview 60-90 --save-removed

This cleans 30 seconds and writes `_preview.wav` and `_preview_removed.wav`.
Listen to the removed file. It should be hiss and hum. If you can make out
words, the settings are too strong.

| What you hear | Try |
|---|---|
| Too much hiss left | `-r 20` |
| Voices dull, "s" and "f" missing | `-s 0.7`, or `-r 10` |
| Leftover hiss flutters or chirps | `-s 1.5` |
| Nonstop talking, hiss barely changes | `-n 1.5-4` (a hiss-only section, in seconds) |
| Voice on one side only | `-c left` or `-c right` |
| Same mono recording on both sides | `-c mix` (if it sounds hollow, use left or right) |
| Output sounds muffled even at `-r 0` | `--ffmpeg` (HE-AAC files can lose treble in the built-in decoder) |

`tapeclean --help` lists everything.

### Neural voice cleanup (`-v PERCENT`)

Off by default. `-v 70` mixes 70% RNNoise output with 30% of the STFT result, so
pauses get much quieter while some natural room sound stays. RNNoise is trained
to keep speech and drop everything else, so it can also thin out laughter, music
or a person far from the microphone. Compare previews with and without it, and
use `-v 50` or leave it off if anything sounds swallowed.

### Make small copies to share

    ffmpeg -i "Side A_clean.wav" -c:a aac -b:a 128k "Side A_clean.m4a"

## How it works

1. `audio.rs` decodes to f32 samples.
2. `filters.rs` applies a 70 Hz high-pass for rumble, then notches mains hum.
   It searches for the hum instead of assuming 60 Hz, since tape speed shifts it.
3. `denoise.rs` does the STFT: 2048-point FFT, sqrt-Hann windows, 75% overlap.
   - Hiss profile: the quietest 10% of frames in each 40 s stretch, so it
     follows drift along the tape.
   - Gain: Ephraim-Malah log-spectral amplitude with decision-directed
     smoothing, limited to `-r` dB of reduction, then smoothed across frequency.
4. `neural.rs` (only with `-v`) resamples to 48 kHz, runs RNNoise through the
   `nnnoiseless` crate, resamples back and blends. Delays are compensated so the
   two copies line up.
5. The peak is raised to -1 dBFS (at most 20 dB of boost) and saved.

It does not fix clicks, dropouts, wow and flutter, or background voices.

A 45-minute stereo side needs roughly 1 GB of memory, or 2 GB with `-v`.

## Tests

    cargo test
