//! Mastering a clip's audio for small speakers (`mk post`, `[audio.master]`; docs/design.md: Post). Grade B.
//!
//! A phone's speakers play little below about 250 Hz, so a mix whose kick or 808 lives at 50-150 Hz loses its booms there
//! while big speakers thump. The fix is a mastering engineer's: give the booms overtones a phone can play (the low band
//! saturated and band-passed above it: the ear hears the missing fundamental from its harmonics), lift their attack, duck the
//! rest of the mix under each of them, cut the sub a phone wastes its travel on, and bring the whole to a loudness under a
//! ceiling. The booms are a lane of the project's hits file (`[audio] hits`, clip seconds), so it all happens on them and
//! nowhere else. The filters are zero-phase masks in the frequency domain and the limiter looks ahead.
//!
//! Sound is a channel after another, each a `Vec<f64>`.

use anyhow::{Result, bail};
use mk_base::np;
use mk_base::pyjson::{Repr, sorted};
use rayon::prelude::*;
use realfft::RealFftPlanner;
use realfft::num_complex::Complex;
use serde::Serialize;
use serde_json::{Map, Value};

use crate::common::{number, round};

/// The rate everything is read and mastered at (BS.1770's K-weighting is given for it).
pub const SR: usize = 48_000;
const KEYS: [&str; 11] = [
    "lane", "split", "harmonics", "drive", "tail", "knock", "duck", "release", "highpass", "loudness", "ceiling",
];
/// The overtones kept: from 1.1 x `split` to this (Hz).
const OVERTONES: (f64, f64) = (1.1, 1500.0);
/// Hz: a boom's attack; s: its lift fades over this.
const KNOCK_BAND: (f64, f64) = (1500.0, 5000.0);
const KNOCK_S: f64 = 0.025;
/// s: the rest of the mix stays down this long on a boom before it comes back over `release`.
const DUCK_HOLD: f64 = 0.04;
/// s: the limiter turns down this far ahead of a peak, and comes back over this.
const LOOKAHEAD: f64 = 0.005;
const LIMIT_RELEASE: f64 = 0.08;
/// Hz: what a phone's speakers play.
const PHONE: (f64, f64) = (250.0, 14_000.0);
/// BS.1770's K-weighting at 48 kHz: a shelf and a cut, each its numerator and denominator.
type Biquad = [[f64; 3]; 2];
const K_SHELF: Biquad =
    [[1.53512485958697, -2.69169618940638, 1.19839281085285], [1.0, -1.69065929318241, 0.73248077421585]];
const K_RLB: Biquad = [[1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621]];

/// `[audio.master]` with its defaults filled in.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub lane: String,
    pub split: f64,
    pub harmonics: f64,
    pub drive: f64,
    pub tail: f64,
    pub knock: f64,
    pub duck: f64,
    pub release: f64,
    pub highpass: f64,
    pub loudness: f64,
    pub ceiling: f64,
}

/// `[audio.master]` (a table, or true for the defaults); an error names an unknown key or a bad value.
pub fn settings(cfg: &toml::Value) -> Result<Settings> {
    let none = toml::Table::new();
    let t = match cfg {
        toml::Value::Boolean(true) => &none,
        toml::Value::Table(t) => t,
        v => bail!("[audio] master = {}: a table of {} (or true for the defaults)", v.repr(), KEYS.join(", ")),
    };
    let mut bad: Vec<&str> = t.keys().map(String::as_str).filter(|k| !KEYS.contains(k)).collect();
    if !bad.is_empty() {
        bad.sort_unstable();
        let (s, named) = (if bad.len() > 1 { "s" } else { "" }, bad.iter().map(|b| b.repr()).collect::<Vec<_>>());
        bail!("[audio.master]: unknown key{s} {} (known: {})", named.join(", "), KEYS.join(", "));
    }
    let num = |k: &str, default: f64| match t.get(k) {
        None => Ok(default),
        Some(v) => number(Some(v)).ok_or_else(|| anyhow::anyhow!("[audio.master] {k} = {}: a number", v.repr())),
    };
    let c = Settings {
        lane: t.get("lane").map_or_else(|| "808".to_owned(), |v| v.as_str().map_or_else(|| v.repr(), str::to_owned)),
        split: num("split", 160.0)?,
        harmonics: num("harmonics", -3.0)?,
        drive: num("drive", 4.0)?,
        tail: num("tail", 0.4)?,
        knock: num("knock", 6.0)?,
        duck: num("duck", 4.0)?,
        release: num("release", 0.15)?,
        highpass: num("highpass", 35.0)?,
        loudness: num("loudness", -12.0)?,
        ceiling: num("ceiling", -1.0)?,
    };
    let above = c.drive > 0.0 && c.tail > 0.0 && c.release > 0.0;
    let whole = c.duck >= 0.0 && c.knock >= 0.0 && c.highpass >= 0.0 && c.ceiling <= 0.0;
    if !((20.0..=400.0).contains(&c.split) && above && whole) {
        bail!(
            "[audio.master]: split 20..400 Hz, drive, tail and release above 0, duck, knock and highpass not below 0, \
             ceiling at most 0 dBFS"
        );
    }
    Ok(c)
}

/// The time and weight of a hits file's lane (each entry a number or `{t, db}`: weight 10^(db/20), at most 1).
pub fn boom_times(hits: &Map<String, Value>, lane: &str) -> Result<Vec<(f64, f64)>> {
    let Some(all) = hits.get(lane).and_then(Value::as_array).filter(|a| !a.is_empty()) else {
        let mut have: Vec<&str> = hits.iter().filter(|(_, v)| v.is_array()).map(|(k, _)| k.as_str()).collect();
        have.sort_unstable();
        bail!("[audio.master] lane = {}: the hits file has no such lane (have {})", lane.repr(), have.join(", "));
    };
    let one = |h: &Value| {
        let (t, db) = match h.as_f64() {
            Some(t) => (t, 0.0),
            None => (h["t"].as_f64()?, h["db"].as_f64().unwrap_or(0.0)),
        };
        Some((t, 10f64.powf(db / 20.0).min(1.0)))
    };
    let Some(mut out) = all.iter().map(one).collect::<Option<Vec<_>>>() else {
        bail!("[audio.master] lane = {}: a hit is a number or {{t, db}} (keys {})", lane.repr(), sorted(hits.keys()))
    };
    out.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    Ok(out)
}

// ------------------------------------------------------------------------------------------------------- filters
/// Butterworth magnitude of a band at frequency `f`, either end open.
fn band_gain(f: f64, lo: Option<f64>, hi: Option<f64>, order: i32) -> f64 {
    let mut m = 1.0;
    if let Some(lo) = lo {
        let r = f.max(1e-9) / lo;
        m *= r.powi(order) / (1.0 + r.powi(2 * order)).sqrt();
    }
    if let Some(hi) = hi {
        m /= (1.0 + (f / hi).powi(2 * order)).sqrt();
    }
    m
}

/// The sound through the zero-phase response `gain(Hz)`, padded against wrap-around.
fn filtered(x: &[Vec<f64>], sr: usize, gain: impl Fn(f64) -> f64 + Sync) -> Vec<Vec<f64>> {
    let len = x.first().map_or(0, Vec::len);
    let pad = sr / 2;
    let n = (len + 2 * pad).next_power_of_two();
    let mut plans = RealFftPlanner::<f64>::new();
    let (there, back) = (plans.plan_fft_forward(n), plans.plan_fft_inverse(n));
    // the transforms leave the sound n times as loud
    let gains: Vec<f64> = (0..n / 2 + 1).into_par_iter().map(|i| gain(i as f64 * sr as f64 / n as f64) / n as f64).collect();
    let one = |x: &Vec<f64>| {
        let mut held = vec![0.0; n];
        held[pad..pad + len].copy_from_slice(x);
        let mut waves = vec![Complex::default(); n / 2 + 1];
        // both transforms are given buffers of their own plan's lengths, their only way to fail
        let done = there.process(&mut held, &mut waves).and_then(|()| {
            waves.iter_mut().zip(&gains).for_each(|(w, g)| *w *= *g);
            back.process(&mut waves, &mut held)
        });
        debug_assert!(done.is_ok());
        held[pad..pad + len].to_vec()
    };
    x.par_iter().map(one).collect()
}

fn band(x: &[Vec<f64>], sr: usize, lo: Option<f64>, hi: Option<f64>) -> Vec<Vec<f64>> {
    filtered(x, sr, |f| band_gain(f, lo, hi, 4))
}

/// The sound as a phone's speakers play it: a steep cut below [`PHONE`] and a soft one above it.
pub fn phone(x: &[Vec<f64>], sr: usize) -> Vec<Vec<f64>> {
    filtered(x, sr, |f| band_gain(f, Some(PHONE.0), None, 4) * band_gain(f, None, Some(PHONE.1), 2))
}

fn biquad(f: f64, sr: f64, [b, a]: &Biquad) -> f64 {
    let z = Complex::from_polar(1.0, -2.0 * std::f64::consts::PI * f / sr);
    let at = |c: &[f64; 3]| Complex::from(c[0]) + z * c[1] + z * z * c[2];
    (at(b) / at(a)).norm()
}

/// Integrated loudness in LUFS, ITU-R BS.1770-4: K-weighting, 400 ms blocks every 100 ms, the absolute gate at -70 LUFS and
/// the relative gate 10 LU under the absolute-gated loudness. `-inf` for silence.
pub fn loudness(x: &[Vec<f64>], sr: usize) -> Result<f64> {
    if sr != SR {
        bail!("loudness is measured at {SR} Hz, not {sr}");
    }
    let k = filtered(x, sr, |f| biquad(f, sr as f64, &K_SHELF) * biquad(f, sr as f64, &K_RLB));
    let len = k.first().map_or(0, Vec::len);
    let (block, hop) = (sr * 2 / 5, sr / 10);
    // the mean squares of each block, the channels added
    let blocks: Vec<f64> = if len < block {
        vec![k.iter().map(|c| c.iter().map(|v| v * v).sum::<f64>() / len.max(1) as f64).sum()]
    } else {
        let power = |c: &Vec<f64>| {
            let mut sum = 0.0;
            let sums: Vec<f64> = std::iter::once(0.0).chain(c.iter().map(|v| { sum += v * v; sum })).collect();
            (0..=len - block).step_by(hop).map(|i| (sums[i + block] - sums[i]) / block as f64).collect::<Vec<f64>>()
        };
        k.iter().map(power).reduce(|a, b| a.iter().zip(&b).map(|(a, b)| a + b).collect()).unwrap_or_default()
    };
    let level = |z: f64| -0.691 + 10.0 * z.max(1e-30).log10();
    let mean = |least: f64| {
        let kept: Vec<f64> = blocks.iter().copied().filter(|z| level(*z) > least).collect();
        (!kept.is_empty()).then(|| level(np::mean(&kept)))
    };
    let Some(whole) = mean(-70.0) else { return Ok(f64::NEG_INFINITY) };
    Ok(mean((whole - 10.0).max(-70.0)).unwrap_or(f64::NEG_INFINITY))
}

fn smooth(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// The largest of one pulse per boom at each sample: up over `rise` s to its weight at its time, held `hold` s, down over
/// `fall` s.
fn pulses(n: usize, sr: usize, times: &[(f64, f64)], rise: f64, hold: f64, fall: f64) -> Vec<f64> {
    let (mut out, rate) = (vec![0.0f64; n], sr as f64);
    for &(t, w) in times {
        let from = ((t - rise) * rate).max(0.0) as usize;
        let to = (((t + hold + fall) * rate + 1.0).max(0.0) as usize).min(n);
        for (i, o) in out.iter_mut().enumerate().take(to).skip(from) {
            let at = i as f64 / rate - t;
            *o = o.max(w * smooth((at + rise) / rise.max(1e-9)) * (1.0 - smooth((at - hold) / fall)));
        }
    }
    out
}

/// The sound under a look-ahead limiter: no sample above `ceiling` dBFS. The gain starts down [`LOOKAHEAD`] s before a peak
/// (the smallest gain any sample of the window ahead needs, averaged over the window, so it ramps and still gets there) and
/// comes back over [`LIMIT_RELEASE`] s. Gives the most it turned down in dB.
pub fn limit(x: &mut [Vec<f64>], sr: usize, ceiling: f64) -> f64 {
    let c = 10f64.powf(ceiling / 20.0);
    let n = x.first().map_or(0, Vec::len);
    let need: Vec<f64> =
        (0..n).map(|i| (c / x.iter().fold(1e-12, |a: f64, ch| a.max(ch[i].abs()))).min(1.0)).collect();
    if need.iter().all(|g| *g >= 1.0) {
        return 0.0;
    }
    let ahead_by = ((LOOKAHEAD * sr as f64) as usize).max(1);
    let at = |i: usize| if (ahead_by..ahead_by + n).contains(&i) { need[i - ahead_by] } else { 1.0 };
    // [j]: the least any of j .. j + ahead_by needs, from a queue of the smallest still in the window
    let mut queue = std::collections::VecDeque::new();
    let mut ahead = Vec::with_capacity(n + ahead_by);
    for i in 0..n + 2 * ahead_by {
        while queue.back().is_some_and(|b| at(*b) >= at(i)) {
            queue.pop_back();
        }
        queue.push_back(i);
        if i >= ahead_by {
            if queue.front().is_some_and(|f| *f < i - ahead_by) {
                queue.pop_front();
            }
            ahead.push(queue.front().map_or(1.0, |f| at(*f)));
        }
    }
    let mut sum = 0.0;
    let sums: Vec<f64> = std::iter::once(0.0).chain(ahead.iter().map(|v| { sum += v; sum })).collect();
    let mut gain: Vec<f64> =
        (0..n).map(|i| (sums[i + ahead_by + 1] - sums[i]) / (ahead_by + 1) as f64).collect();
    // the release, a millisecond at a time
    let block = (sr / 1000).max(1);
    let k = 1.0 - (-(block as f64) / (LIMIT_RELEASE * sr as f64)).exp();
    let mut r = 1.0f64;
    let released: Vec<f64> = gain
        .chunks(block)
        .map(|b| {
            r = b.iter().copied().fold(1.0, f64::min).min(r + (1.0 - r) * k);
            r
        })
        .collect();
    let middles: Vec<f64> = (0..released.len()).map(|i| (i * block + block / 2) as f64).collect();
    gain.par_iter_mut().enumerate().for_each(|(i, g)| *g = g.min(np::interp1(i as f64, &middles, &released)));
    x.par_iter_mut().for_each(|ch| ch.iter_mut().zip(&gain).for_each(|(v, g)| *v *= g));
    round(-20.0 * gain.iter().copied().fold(1.0, f64::min).max(1e-12).log10(), 2)
}

/// How far the booms stand out through a phone's speakers, dB: the median over the hits of the level just after each against
/// the level just before it.
pub fn boom_contrast(x: &[Vec<f64>], sr: usize, times: &[(f64, f64)]) -> Option<f64> {
    const WINDOW: f64 = 0.2;
    let p = phone(x, sr);
    let mono = |i: usize| p.iter().map(|c| c[i]).sum::<f64>() / p.len() as f64;
    let (n, w) = (p.first().map_or(0, Vec::len) as i64, (WINDOW * sr as f64) as i64);
    let level = |from: i64, to: i64| {
        ((from..to).map(|i| mono(i as usize).powi(2)).sum::<f64>() / w as f64).sqrt().max(1e-12)
    };
    let heard = times.iter().map(|(t, _)| (t * sr as f64) as i64).filter(|i| i - w >= 0 && i + w <= n);
    let out: Vec<f64> = heard.map(|i| 20.0 * (level(i, i + w) / level(i - w, i)).log10()).collect();
    (!out.is_empty()).then(|| round(np::median(&out), 2))
}

/// What the master did, for `mk post`'s report.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Report {
    pub lane: String,
    pub booms: usize,
    pub loudness_in: Option<f64>,
    pub loudness_out: Option<f64>,
    pub peak_in_dbfs: f64,
    pub peak_out_dbfs: f64,
    pub limiter_db: f64,
    pub boom_phone_db: Contrast,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Contrast {
    pub before: Option<f64>,
    pub after: Option<f64>,
}

fn peak_db(x: &[Vec<f64>]) -> f64 {
    round(20.0 * x.iter().flatten().fold(1e-12, |a: f64, v| a.max(v.abs())).log10(), 2)
}

fn rms(v: impl Iterator<Item = f64>) -> f64 {
    let (n, sum) = v.fold((0usize, 0.0), |(n, s), v| (n + 1, s + v * v));
    (sum / n.max(1) as f64).sqrt()
}

/// The sound mastered for small speakers on the booms of `hits` (the hits file): the low band under `split` Hz around each
/// boom saturated (`drive`) into overtones, mixed in `harmonics` dB against that band over `tail` s; the boom's attack lifted
/// `knock` dB; the rest of the mix (above `split`) ducked `duck` dB and back over `release` s; everything under `highpass` Hz
/// cut; then the whole brought to `loudness` LUFS under a `ceiling` dBFS limiter. Stronger hits get more of the attack and the
/// duck.
pub fn master(x: &[Vec<f64>], sr: usize, hits: &Map<String, Value>, cfg: &toml::Value) -> Result<(Vec<Vec<f64>>, Report)> {
    let c = settings(cfg)?;
    let times = boom_times(hits, &c.lane)?;
    let n = x.first().map_or(0, Vec::len);
    let gain = |db: f64| 10f64.powf(db / 20.0);
    let low = band(x, sr, None, Some(c.split));
    let all: Vec<(f64, f64)> = times.iter().map(|t| (t.0, 1.0)).collect();
    let gate = pulses(n, sr, &all, 0.003, 0.05, c.tail);
    let mono: Vec<f64> = (0..n).map(|i| low.iter().map(|ch| ch[i]).sum::<f64>() / low.len() as f64 * gate[i]).collect();
    let loud: Vec<f64> = mono.iter().zip(&gate).filter(|(_, g)| **g > 0.5).map(|(m, _)| m.abs()).collect();
    let peak = if loud.is_empty() { 0.0 } else { np::percentile(&loud, 99.5) };
    let mut over = vec![0.0; n];
    if peak > 1e-9 {
        let s = mono.iter().map(|m| (c.drive * m / peak).tanh()).map(|s| s + 0.35 * s * s).collect();
        over = band(&[s], sr, Some(OVERTONES.0 * c.split), Some(OVERTONES.1)).swap_remove(0);
        over.iter_mut().zip(&gate).for_each(|(o, g)| *o *= g);
        let on = |v: &[f64]| rms(v.iter().zip(&gate).filter(|(_, g)| **g > 0.5).map(|(v, _)| *v));
        let k = gain(c.harmonics) * on(&mono) / on(&over).max(1e-12);
        over.iter_mut().for_each(|o| *o *= k);
    }
    let attack = band(x, sr, Some(KNOCK_BAND.0), Some(KNOCK_BAND.1));
    let lift = pulses(n, sr, &times, 0.001, 0.0, KNOCK_S);
    let down = pulses(n, sr, &times, 0.004, DUCK_HOLD, c.release);
    let (up, off) = (gain(c.knock) - 1.0, 1.0 - gain(-c.duck));
    let mixed = |ch: usize| -> Vec<f64> {
        let (x, low, attack) = (&x[ch], &low[ch], &attack[ch]);
        (0..n).map(|i| low[i] + (x[i] - low[i]) * (1.0 - off * down[i]) + over[i] + attack[i] * (lift[i] * up)).collect()
    };
    let mut y: Vec<Vec<f64>> = (0..x.len()).into_par_iter().map(mixed).collect();
    if c.highpass > 0.0 {
        y = band(&y, sr, Some(c.highpass), None);
    }
    let level = |x: &[Vec<f64>]| if sr == SR { loudness(x, sr).map(Some) } else { Ok(None) };
    let before = level(x)?;
    if let Some(l) = level(&y)?.filter(|l| l.is_finite()) {
        let k = gain(c.loudness - l);
        y.iter_mut().flatten().for_each(|v| *v *= k);
    }
    let cut = limit(&mut y, sr, c.ceiling);
    let after = level(&y)?;
    let report = Report {
        lane: c.lane,
        booms: times.len(),
        loudness_in: before.map(|v| round(v, 2)),
        loudness_out: after.map(|v| round(v, 2)),
        peak_in_dbfs: peak_db(x),
        peak_out_dbfs: peak_db(&y),
        limiter_db: cut,
        boom_phone_db: Contrast { before: boom_contrast(x, sr, &times), after: boom_contrast(&y, sr, &times) },
    };
    Ok((y, report))
}
