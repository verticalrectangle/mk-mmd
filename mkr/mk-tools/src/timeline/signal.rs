//! Signal helpers and the beat tracker (grade B against `signal`: every time the same to well under a
//! millisecond; sums are taken in another order than numpy's).
//!
//! Every measure over a spectrum goes through [`spectra`]: windowed frames, transformed on all cores, each reduced to
//! what the measure needs before the next one is read, so no spectrogram is ever held.

use std::f64::consts::PI;
use std::ops::Range;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use mk_base::np::{self, Mode};
use mk_base::rng::Rng;
use rayon::prelude::*;
use realfft::num_complex::Complex;
use realfft::{RealFftPlanner, RealToComplex};

pub const SR: f64 = 44100.0;
/// Envelope hop (s).
pub const HOP: f64 = 0.01;

/// Two channels of equal length.
pub type Stereo = [Vec<f32>; 2];

/// Audio at `sr` through ffmpeg, interleaved; `duration` None: to the end.
fn decode(path: &Path, start: f64, duration: Option<f64>, sr: f64, channels: usize) -> Result<Vec<u8>> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-loglevel", "error", "-ss", &format!("{start:.6}"), "-i"]).arg(path);
    if let Some(d) = duration.filter(|d| *d != 0.0) {
        cmd.args(["-t", &format!("{d:.6}")]);
    }
    cmd.args(["-ac", &channels.to_string(), "-ar", &(sr as u32).to_string(), "-f", "f32le", "-"]);
    let out = cmd.output().context("ffmpeg did not start (is it installed?)")?;
    ensure!(out.status.success(), "ffmpeg cannot read {}: {}", path.display(), String::from_utf8_lossy(&out.stderr).trim());
    Ok(out.stdout)
}

/// Stereo audio at 44.1 kHz through ffmpeg.
pub fn load(path: &Path, start: f64, duration: Option<f64>) -> Result<Stereo> {
    let raw = decode(path, start, duration, SR, 2)?;
    let mut out = [Vec::with_capacity(raw.len() / 8), Vec::with_capacity(raw.len() / 8)];
    for pair in raw.as_chunks::<8>().0 {
        out[0].push(f32::from_le_bytes([pair[0], pair[1], pair[2], pair[3]]));
        out[1].push(f32::from_le_bytes([pair[4], pair[5], pair[6], pair[7]]));
    }
    Ok(out)
}

/// The mean of the two channels.
pub fn mono(x: &Stereo) -> Vec<f32> {
    x[0].iter().zip(&x[1]).map(|(a, b)| (a + b) / 2.0).collect()
}

/// `numpy.hanning(n)`.
pub fn hanning(n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![1.0];
    }
    (0..n).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / (n - 1) as f64).cos()).collect()
}

/// The hop of `hop_s` seconds in whole samples, cut as the Python cuts it.
fn hop_of(hop_s: f64, sr: f64) -> usize {
    (hop_s * sr) as usize
}

/// How many frames of `n` samples, `hop` apart, `len` samples padded by `n / 2` on both sides hold.
fn frame_count(len: usize, n: usize, hop: usize) -> usize {
    let padded = len + n / 2 * 2;
    if padded < n { 0 } else { (padded - n) / hop + 1 }
}

/// The spectrum bins whose frequency `keep` accepts (they are neighbours).
pub fn bins(n: usize, sr: f64, keep: impl Fn(f64) -> bool) -> Range<usize> {
    let step = 1.0 / (n as f64 * (1.0 / sr));
    let lo = (0..=n / 2).find(|&k| keep(k as f64 * step)).unwrap_or(n / 2 + 1);
    let hi = (lo..=n / 2).find(|&k| !keep(k as f64 * step)).unwrap_or(n / 2 + 1);
    lo..hi
}

fn power(c: &Complex<f64>) -> f64 {
    c.re * c.re + c.im * c.im
}

/// What lies outside a signal its frames reach over.
#[derive(Clone, Copy, PartialEq)]
pub enum Edge {
    Zero,
    Mirror,
}

/// A forward transform with its buffers, one per thread.
struct Fft {
    plan: Arc<dyn RealToComplex<f64>>,
    time: Vec<f64>,
    freq: Vec<Complex<f64>>,
    scratch: Vec<Complex<f64>>,
}

impl Fft {
    fn new(plan: &Arc<dyn RealToComplex<f64>>) -> Self {
        Fft {
            time: plan.make_input_vec(),
            freq: plan.make_output_vec(),
            scratch: plan.make_scratch_vec(),
            plan: plan.clone(),
        }
    }

    fn run(&mut self) -> &[Complex<f64>] {
        self.plan
            .process_with_scratch(&mut self.time, &mut self.freq, &mut self.scratch)
            .expect("the buffers are the plan's own");
        &self.freq
    }
}

/// `each` of the Hann-windowed spectrum of every frame: `n` samples centred on sample i * `hop`, transformed at length
/// `nfft` (zeros after the frame).
pub fn spectra<S, R>(x: &[S], n: usize, hop: usize, nfft: usize, edge: Edge, each: impl Fn(&[Complex<f64>]) -> R + Sync) -> Vec<R>
where
    S: Copy + Into<f64> + Sync,
    R: Send,
{
    let w = hanning(n);
    let plan = RealFftPlanner::<f64>::new().plan_fft_forward(nfft);
    let len = x.len() as isize;
    (0..frame_count(x.len(), n, hop))
        .into_par_iter()
        .with_min_len(32)
        .map_init(
            || Fft::new(&plan),
            |fft, i| {
                let at = (i * hop) as isize - (n / 2) as isize;
                for (k, (t, w)) in fft.time.iter_mut().zip(&w).enumerate() {
                    let mut p = at + k as isize;
                    if edge == Edge::Mirror {
                        p = if p < 0 { -p } else if p >= len { 2 * len - 2 - p } else { p };
                    }
                    *t = if (0..len).contains(&p) { x[p as usize].into() * w } else { 0.0 };
                }
                fft.time[n..].fill(0.0);
                each(fft.run())
            },
        )
        .collect()
}

/// Level in dB of every hop, over windows of `win_s`.
pub fn rms_db(x: &[f32], sr: f64, hop_s: f64) -> Vec<f64> {
    let (n, hop) = ((0.03 * sr) as usize, hop_of(hop_s, sr));
    (0..frame_count(x.len(), n, hop))
        .into_par_iter()
        .with_min_len(256)
        .map(|i| {
            let at = i * hop;
            let part = &x[at.saturating_sub(n / 2)..(at + n - n / 2).min(x.len())];
            let s: f64 = part.iter().map(|&v| v as f64 * v as f64).sum();
            20.0 * ((s / n as f64).sqrt() + 1e-9).log10()
        })
        .collect()
}

/// `v` less its largest value.
pub fn under_peak(mut v: Vec<f64>) -> Vec<f64> {
    let top = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    v.iter_mut().for_each(|x| *x -= top);
    v
}

pub fn band_db(x: &[f32], lo: f64, hi: f64, sr: f64, n: usize) -> Vec<f64> {
    let band = bins(n, sr, |f| f >= lo && f < hi);
    spectra(x, n, hop_of(HOP, sr), n, Edge::Zero, |s| 10.0 * (s[band.clone()].iter().map(power).sum::<f64>() + 1e-12).log10())
}

fn geomspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    let (la, lb) = (a.log10(), b.log10());
    let mut v: Vec<f64> = np::linspace(la, lb, n).into_iter().map(|e| 10f64.powf(e)).collect();
    v[0] = a;
    v[n - 1] = b;
    v
}

/// The sum over the columns of what each rises by from row to row (nothing for the first).
fn rises(rows: &[Vec<f64>]) -> Vec<f64> {
    (0..rows.len())
        .map(|i| {
            let before = &rows[i.saturating_sub(1)];
            rows[i].iter().zip(before).map(|(a, b)| (a - b).max(0.0)).sum()
        })
        .collect()
}

/// `v` smoothed by a Hann window of `n` points.
fn hann_smooth(v: &[f64], n: usize) -> Vec<f64> {
    let mut w = hanning(n);
    let total: f64 = w.iter().sum();
    w.iter_mut().for_each(|x| *x /= total);
    np::convolve(v, &w, Mode::Same)
}

/// Spectral flux on log band energies (half-wave rectified), smoothed and normalised to unit max.
pub fn onset_envelope(x: &[f32], lo: f64, hi: f64, bands: usize) -> Vec<f64> {
    let n = 2048;
    let edges = geomspace(lo, hi, bands + 1);
    let cuts: Vec<Range<usize>> = edges.windows(2).map(|e| bins(n, SR, |f| f >= e[0] && f < e[1])).collect();
    let mut rows = spectra(x, n, hop_of(HOP, SR), n, Edge::Zero, |s| {
        cuts.iter().map(|c| s[c.clone()].iter().map(power).sum::<f64>()).collect::<Vec<f64>>()
    });
    let top = rows.iter().flatten().copied().fold(0.0, f64::max) + 1e-12;
    rows.iter_mut().flatten().for_each(|b| *b = (1000.0 * *b / top).ln_1p());
    let flux = hann_smooth(&rises(&rows), 5);
    let trend = np::convolve(&flux, &[1.0 / 31.0; 31], Mode::Same);
    let mut flux: Vec<f64> = flux.iter().zip(&trend).map(|(f, t)| (f - t).max(0.0)).collect();
    let top = flux.iter().copied().fold(0.0, f64::max) + 1e-12;
    flux.iter_mut().for_each(|f| *f /= top);
    flux
}

/// Best-phase mean of the envelope sampled every `period` hops (the comb filter's response at that period).
pub fn comb_score(env: &[f64], period: f64) -> f64 {
    let end = env.len() as f64 - 1.0;
    let mut best = 0.0f64;
    for ph in 0..period.ceil() as usize {
        let ph = ph as f64;
        let delta = (ph + period) - ph;
        let n = ((end - ph) / period).ceil().max(0.0) as usize;
        if n >= 4 {
            let s: f64 = (0..n).map(|i| env[np::rint(ph + i as f64 * delta) as usize]).sum();
            best = best.max(s / n as f64);
        }
    }
    best
}

fn argmax(v: impl IntoIterator<Item = f64>) -> usize {
    let mut best = (0, f64::NEG_INFINITY);
    for (i, x) in v.into_iter().enumerate() {
        if x > best.1 {
            best = (i, x);
        }
    }
    best.0
}

/// Beat period (s): comb-filter response over candidate tempos weighted by a log-tempo prior, refined to 0.05 bpm. The
/// comb is robust where the autocorrelation is not (subdivisions and 2:3 patterns); the prior picks the octave.
pub fn tempo(env: &[f64]) -> f64 {
    let (lo, hi, prior, octaves) = (60.0, 200.0, 100.0, 0.8);
    let best = |bpms: Vec<f64>| {
        let s: Vec<f64> = bpms
            .par_iter()
            .map(|&b: &f64| comb_score(env, 60.0 / b / HOP) * (-0.5 * ((b / prior).log2() / octaves).powi(2)).exp())
            .collect();
        bpms[argmax(s)]
    };
    let b0 = best(np::arange(lo, hi + 1e-9, 0.5));
    60.0 / best(np::arange((b0 - 0.6f64).max(lo), (b0 + 0.6).min(hi) + 1e-9, 0.05))
}

/// Ellis-style dynamic programming: beats that land on strong onsets with spacing close to the period.
pub fn track_beats(env: &[f64], period_s: f64) -> Vec<f64> {
    let tightness = 100.0;
    let p = period_s / HOP;
    let n = env.len();
    let (lo, hi) = (np::rint(p / 2.0) as usize, np::rint(2.0 * p) as usize);
    // What a step of d hops costs, for d = lo + 1 ..= hi: the same at every hop.
    let cost: Vec<f64> = (0..=hi).map(|d| -tightness * (d as f64 / p).ln().powi(2)).collect();
    let mut score = env.to_vec();
    let mut back = vec![usize::MAX; n];
    for t in lo + 1..n {
        let a = t.saturating_sub(hi);
        let mut best = (a, f64::NEG_INFINITY);
        for tau in a..t - lo {
            let c = score[tau] + cost[t - tau];
            if c > best.1 {
                best = (tau, c);
            }
        }
        if best.1 > 0.0 {
            score[t] = env[t] + best.1;
            back[t] = best.0;
        }
    }
    let tail = n.saturating_sub(np::rint(p) as usize);
    let mut t = tail + argmax(score[tail..].iter().copied());
    let mut beats = Vec::new();
    while t != usize::MAX {
        beats.push(t as f64 * HOP);
        t = back[t];
    }
    beats.reverse();
    beats
}

/// A constant tempo through beats: beat k at `phase + k * period`, none farther from it than `resid_ms`.
#[derive(Clone, Copy, Debug)]
pub struct Grid {
    pub period: f64,
    pub phase: f64,
    pub resid_ms: f64,
}

/// A constant-tempo grid through the beats when they are that steady (least squares on beat index); else None.
pub fn fit_grid(beats: &[f64]) -> Option<Grid> {
    if beats.len() < 4 {
        return None;
    }
    let (period, phase) = line(beats);
    let worst = beats.iter().enumerate().map(|(k, b)| (b - (phase + period * k as f64)).abs()).fold(0.0, f64::max);
    (worst * 1000.0 <= 35.0).then_some(Grid { period, phase, resid_ms: worst * 1000.0 })
}

/// Slope and start of the least-squares line through `y` over 0, 1, 2, ...
pub fn line(y: &[f64]) -> (f64, f64) {
    let n = y.len() as f64;
    let (mx, my) = ((n - 1.0) / 2.0, y.iter().sum::<f64>() / n);
    let (mut sxy, mut sxx) = (0.0, 0.0);
    for (i, v) in y.iter().enumerate() {
        sxy += (i as f64 - mx) * (v - my);
        sxx += (i as f64 - mx).powi(2);
    }
    let slope = if sxx > 0.0 { sxy / sxx } else { 0.0 };
    (slope, my - slope * mx)
}

/// A pitch-class profile.
pub type Chroma = [f64; 12];

fn norm(c: &Chroma) -> f64 {
    c.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// Unit pitch-class profiles of the audio from each beat to the next (magnitude spectrum folded onto 12 semitone classes
/// between 55 and 2000 Hz; the last beat's is zero).
pub fn chroma_per_beat(x: &[f32], beats: &[f64]) -> Vec<Chroma> {
    let n = 16384;
    let sel = bins(n, SR, |f| (55.0..=2000.0).contains(&f));
    let step = 1.0 / (n as f64 * (1.0 / SR));
    let class: Vec<usize> =
        sel.clone().map(|k| np::rint(12.0 * (k as f64 * step / 440.0).log2()).rem_euclid(12.0) as usize).collect();
    let plan = RealFftPlanner::<f64>::new().plan_fft_forward(n);
    (0..beats.len())
        .into_par_iter()
        .map_init(
            || Fft::new(&plan),
            |fft, k| {
                let mut out = [0.0; 12];
                let Some(&next) = beats.get(k + 1) else { return out };
                let a = (beats[k] * SR).max(0.0) as usize;
                let b = ((next * SR).max(0.0) as usize).min(x.len()).min(a + n);
                if b < a + 512 {
                    return out;
                }
                fft.time.fill(0.0);
                for ((t, &v), w) in fft.time.iter_mut().zip(&x[a..b]).zip(hanning(b - a)) {
                    *t = v as f64 * w;
                }
                for (c, &k) in fft.run()[sel.clone()].iter().zip(&class) {
                    out[k] += power(c).sqrt();
                }
                let len = norm(&out) + 1e-12;
                out.map(|v| v / len)
            },
        )
        .collect()
}

/// Per beat: how much the pitch content changes as that beat starts (1 - cosine to the previous beat's profile).
pub fn harmonic_change(chroma: &[Chroma]) -> Vec<f64> {
    (0..chroma.len())
        .map(|i| match i.checked_sub(1).map(|p| (&chroma[p], &chroma[i])) {
            Some((a, b)) if norm(a) > 0.0 && norm(b) > 0.0 => 1.0 - a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>(),
            _ => 0.0,
        })
        .collect()
}

/// Which of the four beat phases starts the bar (0..3) and how clearly. Kick accents alone cannot tell beat 1 from beat 3
/// in a rock beat (both are kicked); chords change on beat 1, so `harm` (per-beat harmonic change, see
/// [`harmonic_change`]) breaks the tie. Each cue is scored relative to its own mean, then summed.
pub fn downbeat_phase(beats: &[f64], kick_env: &[f64], harm: Option<&[f64]>) -> (usize, f64) {
    const BAR: usize = 4;
    let last = kick_env.len().saturating_sub(1);
    let val: Vec<f64> = beats
        .iter()
        .map(|b| {
            let i = (np::rint(b / HOP).max(0.0) as usize).min(last);
            kick_env[i.saturating_sub(2)..(i + 3).min(kick_env.len())].iter().copied().fold(f64::NEG_INFINITY, f64::max)
        })
        .collect();
    let rel = |v: &[f64]| -> [f64; BAR] {
        let m: [f64; BAR] = std::array::from_fn(|p| {
            let (s, n) = v.iter().skip(p).step_by(BAR).fold((0.0, 0), |(s, n), x| (s + x, n + 1));
            if n > 0 { s / n as f64 } else { 0.0 }
        });
        let mean = m.iter().sum::<f64>() / BAR as f64 + 1e-9;
        m.map(|x| x / mean)
    };
    let mut score = rel(&val);
    if let Some(h) = harm.filter(|h| h.len() == val.len() && h.iter().any(|v| *v > 0.0)) {
        score.iter_mut().zip(rel(h)).for_each(|(s, h)| *s += h);
    }
    let best = argmax(score);
    let rest = (score.iter().sum::<f64>() - score[best]) / (BAR - 1) as f64;
    (best, score[best] / (rest + 1e-9))
}

/// Per hop, over 2048 samples: the highest normalised autocorrelation over the lags of a voice (90 to 1000 Hz), and its
/// lag in samples.
pub fn periodicity(voc: &[f32], sr: f64) -> Vec<(f64, usize)> {
    let n = 2048;
    let (lo, hi) = ((sr / 1000.0) as usize, (sr / 90.0) as usize);
    let inverse = RealFftPlanner::<f64>::new().plan_fft_inverse(2 * n);
    spectra(voc, n, hop_of(HOP, sr), 2 * n, Edge::Zero, |s| {
        let mut p: Vec<Complex<f64>> = s.iter().map(|c| Complex::new(power(c), 0.0)).collect();
        let mut ac = inverse.make_output_vec();
        inverse.process(&mut p, &mut ac).expect("a power spectrum is real at both ends");
        let zero = ac[0] / (2 * n) as f64 + 1e-12;
        let at = lo + argmax(ac[lo..hi].iter().copied());
        (ac[at] / (2 * n) as f64 / zero, at)
    })
}

/// Per hop: true where the vocal is pitched (normalised autocorrelation peak over 0.5) and louder than -42 dB under its
/// peak.
pub fn voicing(peaks: &[(f64, usize)], rel_db: &[f64]) -> Vec<bool> {
    peaks.iter().zip(rel_db).map(|((v, _), db)| *v > 0.5 && *db > -42.0).collect()
}

/// The flux of the vocal's syllables (150 to 5000 Hz, a frame every 5 ms), its median and its spread; and the hop in
/// samples.
pub fn syllable_flux(voc: &[f32], sr: f64) -> (Vec<f64>, f64, f64, usize) {
    let (n, hop) = (1024, hop_of(0.005, sr));
    let band = bins(n, sr, |f| (150.0..=5000.0).contains(&f));
    let rows = spectra(voc, n, hop, n, Edge::Zero, |s| {
        s[band.clone()].iter().map(|c| (100.0 * power(c).sqrt()).ln_1p()).collect::<Vec<f64>>()
    });
    let nov = hann_smooth(&rises(&rows), 7);
    let med = np::median(&nov);
    let mad = np::median(&nov.iter().map(|v| (v - med).abs()).collect::<Vec<_>>()) + 1e-9;
    (nov, med, mad, hop)
}

/// Whether `v[i]` is the highest of the `r` values on both sides of it.
pub fn is_top(v: &[f64], i: usize, r: usize) -> bool {
    v[i - r..=i + r].iter().all(|x| *x <= v[i])
}

/// Syllable onsets of the vocal: spectral flux peaks (150-5000 Hz) that are clearly above the median and loud. Each is its
/// time and its strength.
pub fn vocal_onsets(voc: &[f32], sr: f64) -> Vec<(f64, f64)> {
    let (nov, med, mad, hop) = syllable_flux(voc, sr);
    let level = under_peak(rms_db(voc, sr, 0.005));
    let last = level.len().min(nov.len()) - 1;
    (8..nov.len().saturating_sub(8))
        .filter(|&i| is_top(&nov, i, 8) && nov[i] > med + 2.0 * mad && level[last.min(i + 6)] > -35.0)
        .map(|i| ((i * hop) as f64 / sr, (nov[i] - med) / mad))
        .collect()
}

// ---------------------------------------------------------------------------------------------------- note onsets

/// Hz: pick noise and the upper harmonics of plucked or strummed strings.
pub const ONSET_LO: f64 = 800.0;
pub const ONSET_HI: f64 = 6000.0;

/// How [`band_onsets`] listens.
#[derive(Clone, Copy, Debug)]
pub struct Onsets {
    pub lo: f64,
    pub hi: f64,
    /// The strongest peak within this many seconds wins.
    pub min_sep: f64,
    /// How strong an earlier peak of a strum must be, against the winner, for the strum to start there (over 1: never).
    pub start_frac: f64,
}

impl Onsets {
    pub fn band(lo: f64, hi: f64) -> Self {
        Onsets { lo, hi, min_sep: 0.10, start_frac: 0.3 }
    }
}

const FRAME: usize = 1024;
const HOP_S: f64 = 0.0025;
const LAG_S: f64 = 0.010;
const FLOOR_DB: f64 = -60.0;

/// Rows of band powers, and what their total is divided by to give the variance of white noise of the same level.
struct Bands {
    rows: Vec<Vec<f64>>,
    scale: f64,
}

/// The power of the Hann-windowed spectrum of `x` summed over eight log-spaced slices of lo..hi. Frame i is centred on
/// sample i * hop; the signal is mirrored at both ends, so a loud start is no pluck.
fn band_energies<S: Copy + Into<f64> + Sync>(x: &[S], sr: f64, lo: f64, hi: f64, hop: usize) -> Bands {
    let n = FRAME;
    if x.len() <= n / 2 {
        return Bands { rows: Vec::new(), scale: 1.0 };
    }
    let k0 = ((lo * n as f64 / sr).ceil() as usize).max(1);
    let k1 = ((hi * n as f64 / sr).floor() as usize).min(n / 2).max(k0);
    let mut edges: Vec<usize> = geomspace(k0 as f64, (k1 + 1) as f64, 9).into_iter().map(|e| np::rint(e) as usize).collect();
    edges.dedup();
    let rows = spectra(x, n, hop, n, Edge::Mirror, |s| {
        edges.windows(2).map(|e| s[e[0]..e[1]].iter().map(power).sum()).collect::<Vec<f64>>()
    });
    let w2: f64 = hanning(n).iter().map(|w| w * w).sum();
    Bands { rows, scale: w2 * (edges[edges.len() - 1] - edges[0]) as f64 }
}

/// Per frame, in dB: the mean over the bands of the half-wave rectified rise of the log energy since `lag` frames ago.
/// Energies are relative to the 99.5th percentile of the total and floored (the same signal at any level gives the same
/// flux; noise far below the music rises by nothing); frames whose total is below `gate` (power) are silence and have no
/// flux.
fn flux(b: &Bands, lag: usize, gate: f64) -> Vec<f64> {
    if b.rows.is_empty() {
        return Vec::new();
    }
    let total: Vec<f64> = b.rows.iter().map(|r| r.iter().sum()).collect();
    let top = np::percentile(&total, 99.5).max(1e-30);
    let floor = 10f64.powf(FLOOR_DB / 10.0);
    let db: Vec<Vec<f64>> =
        b.rows.par_iter().map(|r| r.iter().map(|v| 10.0 * (v / top + floor).log10()).collect()).collect();
    (0..db.len())
        .map(|i| {
            if i < lag || total[i] < gate {
                return 0.0;
            }
            db[i].iter().zip(&db[i - lag]).map(|(a, b)| (a - b).max(0.0)).sum::<f64>() / db[i].len() as f64
        })
        .collect()
}

/// The median of `v`, which is left in another order.
fn median_of(v: &mut [f64]) -> f64 {
    let (m, odd) = (v.len() / 2, v.len() % 2 == 1);
    let (low, &mut mid, _) = v.select_nth_unstable_by(m, f64::total_cmp);
    if odd { mid } else { (low.iter().copied().fold(f64::NEG_INFINITY, f64::max) + mid) / 2.0 }
}

/// `v[i]` with the values outside mirrored (numpy's reflect), or the end value when `v` is too short for that.
fn mirrored(v: &[f64], i: isize, reflect: bool) -> f64 {
    let n = v.len() as isize;
    let i = if !reflect { i.clamp(0, n - 1) } else if i < 0 { -i } else if i >= n { 2 * n - 2 - i } else { i };
    v[i as usize]
}

/// The running median of `v` over `half` values on both sides, every `step`; the ends mirrored or held.
pub fn running_median(v: &[f64], half: usize, step: usize, reflect: bool) -> Vec<(f64, f64)> {
    (0..v.len().div_ceil(step))
        .into_par_iter()
        .map_init(Vec::new, |win, k| {
            let at = (k * step) as isize;
            let h = half as isize;
            win.clear();
            win.extend((at - h..=at + h).map(|i| mirrored(v, i, reflect)));
            let med = median_of(win);
            win.iter_mut().for_each(|x| *x = (*x - med).abs());
            (med, median_of(win))
        })
        .collect()
}

/// Rolling median + 2.5 robust deviations of the flux over +-hw frames, every `step` frames, interpolated.
fn local_threshold(fl: &[f64], hw: usize, step: usize) -> Vec<f64> {
    let at = running_median(fl, hw, step, fl.len() > hw);
    let level: Vec<f64> = at.iter().map(|(med, mad)| med + 2.5 * 1.4826 * mad).collect();
    let place: Vec<f64> = (0..level.len()).map(|i| (i * step) as f64).collect();
    let all: Vec<f64> = (0..fl.len()).map(|i| i as f64).collect();
    np::interp(&all, &place, &level)
}

/// Offset (-0.5..0.5 frames) of the vertex of the parabola through the flux at i - 1, i, i + 1.
fn subframe(fl: &[f64], i: usize) -> f64 {
    let den = fl[i - 1] - 2.0 * fl[i] + fl[i + 1];
    if den < 0.0 { (0.5 * (fl[i - 1] - fl[i + 1]) / den).clamp(-0.5, 0.5) } else { 0.0 }
}

/// The frame grid used: hop in samples, hop in s, lag in hops.
fn steps(sr: f64) -> (usize, f64, usize) {
    let hop = np::rint(HOP_S * sr).max(1.0);
    (hop as usize, hop / sr, np::rint(LAG_S * sr / hop).max(1.0) as usize)
}

/// `s` seconds in steps of `hs`, at least one.
fn at_least_one(s: f64, hs: f64) -> usize {
    np::rint(s / hs).max(1.0) as usize
}

/// When notes are plucked or strummed in a mono signal (a Demucs `other` stem): (times in s from the first sample,
/// strengths in dB), sorted by time.
///
/// The detector is the spectral flux of the band lo..hi: a Hann-windowed spectrum every 2.5 ms, the power summed into
/// log-spaced slices, and per frame the mean over the slices of the rise in dB since 10 ms ago (half-wave rectified: a
/// pluck lifts every slice by tens of dB, a decaying string by nothing). Levels are relative to the signal's loud parts
/// and floored 60 dB below them, and frames quieter than -70 dB (re full-scale white noise of the same level in the band)
/// are silence: quiet noise is no onset. A flux peak counts when it exceeds the local median + 2.5 deviations of the flux
/// (over 1 s, so dense and sparse passages each get their own noise floor) and 2 dB; the strongest peak within `min_sep` s
/// wins (0.1 s: a strum spreads over up to ~90 ms and is one onset, while 16th notes up to 150 bpm stay apart) and its
/// flux is the strength.
///
/// The time is where the pluck or strum STARTS. A strum is not one step: its notes arrive over 20-90 ms, the energy climbs
/// in steps and the biggest is often the last. From the winning peak the detector walks back through the flux peaks of its
/// cluster (not more than `min_sep` before it, nor past the midpoint to the previous onset) while each is at least
/// `start_frac` of the winner and within 40 ms of the one after it, and reports the earliest. Then the time is refined to a
/// fraction of a frame, and is shifted by the detector's latency ([`onset_latency`]): frames are centred, so the flux
/// peaks a few ms BEFORE the first sample of a pluck.
pub fn band_onsets(x: &[f32], sr: f64, how: Onsets, latency: f64) -> (Vec<f64>, Vec<f64>) {
    let (hop, hs, lag) = steps(sr);
    let b = band_energies(x, sr, how.lo, how.hi, hop);
    if b.rows.len() < 3 {
        return Default::default();
    }
    let fl = flux(&b, lag, 10f64.powf(-70.0 / 10.0) * b.scale);
    let thr = local_threshold(&fl, np::rint(1.0 / 2.0 / hs) as usize, at_least_one(0.05, hs));
    let cand: Vec<usize> = (1..fl.len() - 1)
        .filter(|&i| fl[i] > fl[i - 1] && fl[i] >= fl[i + 1] && fl[i] > thr[i].max(2.0))
        .collect();
    let (sep, gap) = (at_least_one(how.min_sep, hs), at_least_one(0.04, hs));
    // Strongest first: each claims `min_sep` on both sides of itself.
    let mut order = cand.clone();
    order.sort_by(|a, b| fl[*b].total_cmp(&fl[*a]));
    let mut taken = vec![false; fl.len()];
    let mut main = Vec::new();
    for i in order {
        if !taken[i] {
            main.push(i);
            taken[(i + 1).saturating_sub(sep)..(i + sep).min(fl.len())].fill(true);
        }
    }
    main.sort_unstable();
    let mut times = Vec::with_capacity(main.len());
    for (j, &p) in main.iter().enumerate() {
        let first = (p + 1).saturating_sub(sep).max(if j > 0 { (main[j - 1] + p) / 2 + 1 } else { 0 });
        let mut s = p;
        for &c in cand[cand.partition_point(|&c| c < first)..cand.partition_point(|&c| c < p)].iter().rev() {
            if s - c > gap {
                break;
            }
            if fl[c] >= how.start_frac * fl[p] {
                s = c;
            }
        }
        times.push((((s as f64 + subframe(&fl, s)) - lag as f64 / 2.0) * hs - latency).max(0.0));
    }
    (times, main.iter().map(|&p| fl[p]).collect())
}

/// Seconds from the first sample of a plucked note to the flux peak of [`band_onsets`] (negative: early). Measured, not
/// modelled: the detector's own flux is run on synthetic plucks (decaying white noise, 60 ms time constant, attacks of 0.5,
/// 2 and 5 ms, five start phases within one hop) and the mean of peak time minus start is returned. Frames are centred, so
/// the window's leading edge meets a pluck about half a frame before it, and the 10 ms difference and the log's steep rise
/// give back part of that: -6.3 ms for the default band at 44.1 kHz. The spread over other plucks is small (noise bursts
/// -7.0 ms for a 0.5 ms attack .. -4.1 ms for 40 ms; decaying harmonic plucks from 196 Hz to 1.5 kHz -5.4 .. -6.4 ms), so
/// the compensated time is within about 2 ms of the start whatever the attack.
pub fn onset_latency(sr: f64, lo: f64, hi: f64) -> f64 {
    let (hop, hs, lag) = steps(sr);
    let noise = Rng::new(0u64).standard_normals((0.4 * sr) as usize);
    let start = (0.3 * sr) as usize;
    let cases: Vec<(f64, usize)> = [0.0005, 0.002, 0.005].iter().flat_map(|&a| (0..5).map(move |p| (a, p))).collect();
    let late: Vec<f64> = cases
        .into_par_iter()
        .map(|(attack, phase)| {
            let i0 = start + phase * hop / 5;
            let mut x = vec![0.0; start + noise.len() + 4 * FRAME];
            for (i, (o, v)) in x[i0..].iter_mut().zip(&noise).enumerate() {
                let t = i as f64 / sr;
                *o = v * (-t / 0.06).exp() * (t / attack).min(1.0);
            }
            let fl = flux(&band_energies(&x, sr, lo, hi, hop), lag, 0.0);
            let i = argmax(fl.iter().copied());
            (i as f64 + subframe(&fl, i) - lag as f64 / 2.0) * hs - i0 as f64 / sr
        })
        .collect();
    late.iter().sum::<f64>() / late.len() as f64
}

/// `x` at 16 kHz, what the networks hear: torchaudio's `resample` with its defaults (a Hann-windowed sinc, six zero
/// crossings on each side, rolled off at 0.99 of the lower rate).
pub fn resample_16k(x: &[f32]) -> Vec<f32> {
    // 44100 : 16000 in lowest terms.
    const FROM: usize = 441;
    const TO: usize = 160;
    const ZEROS: f64 = 6.0;
    let base = TO as f64 * 0.99;
    let width = (ZEROS * FROM as f64 / base).ceil() as isize;
    let kernels: Vec<Vec<f32>> = (0..TO)
        .map(|j| {
            (-width..width + FROM as isize)
                .map(|i| {
                    let t = ((i as f64 / FROM as f64 - j as f64 / TO as f64) * base).clamp(-ZEROS, ZEROS);
                    let window = (t * PI / ZEROS / 2.0).cos().powi(2);
                    let sinc = if t == 0.0 { 1.0 } else { (t * PI).sin() / (t * PI) };
                    (sinc * window * base / FROM as f64) as f32
                })
                .collect()
        })
        .collect();
    let mut out = vec![0f32; (x.len() * TO).div_ceil(FROM)];
    out.par_chunks_mut(TO).enumerate().with_min_len(16).for_each(|(block, out)| {
        let at = (block * FROM) as isize - width;
        for (o, k) in out.iter_mut().zip(&kernels) {
            let skip = (-at).max(0) as usize;
            let from = (at.max(0) as usize).min(x.len());
            *o = k[skip..].iter().zip(&x[from..]).map(|(k, v)| k * v).sum();
        }
    });
    out
}
