//! Numbers on tracked series. A series is a list sampled at the clip's frame rate; NaN marks frames without a measurement
//! (face not found, hand out of frame, cut). Everything here tolerates NaN and never fills a gap silently: [`interp_gaps`]
//! bridges short ones explicitly, event finders never report an event that touches a gap or the ends of the series.
//! Grade B against `dsp`.

use std::ops::Range;

use mk_base::np;
use realfft::RealFftPlanner;
use realfft::num_complex::Complex;
use serde_json::{Map, Value, json};

use crate::timeline::signal::hanning;

/// A value rounded to `digits` significant ones; None when it is not finite.
pub fn sig_to(x: f64, digits: usize) -> Option<f64> {
    x.is_finite().then(|| format!("{x:.*e}", digits - 1).parse().expect("a number just written"))
}

/// A value for a report: four significant digits, null when there is none.
pub fn sig(x: f64) -> Value {
    json!(sig_to(x, 4))
}

/// [`sig`] of a value that may be missing.
pub fn maybe(x: Option<f64>) -> Value {
    x.map_or(Value::Null, sig)
}

/// `seconds` as a whole number of frames.
pub fn frames(seconds: f64, fps: f64) -> usize {
    np::rint(seconds * fps).max(0.0) as usize
}

/// The stretches where a mask holds.
pub fn runs(mask: &[bool]) -> Vec<Range<usize>> {
    let mut at = 0;
    mask.chunk_by(|a, b| a == b)
        .map(|c| {
            at += c.len();
            (c[0], at - c.len()..at)
        })
        .filter(|r| r.0)
        .map(|r| r.1)
        .collect()
}

/// The share of a mask that holds.
pub fn share(mask: &[bool]) -> f64 {
    count(mask) as f64 / mask.len() as f64
}

pub fn count(mask: &[bool]) -> usize {
    mask.iter().filter(|m| **m).count()
}

pub fn finite(x: &[f64]) -> Vec<bool> {
    x.iter().map(|v| v.is_finite()).collect()
}

/// `x` where `keep` holds, NaN elsewhere.
pub fn only(x: &[f64], keep: &[bool]) -> Vec<f64> {
    x.iter().zip(keep).map(|(v, k)| if *k { *v } else { f64::NAN }).collect()
}

/// The finite values of `x` where `keep` holds.
pub fn picked(x: &[f64], keep: &[bool]) -> Vec<f64> {
    x.iter().zip(keep).filter(|(v, k)| **k && v.is_finite()).map(|(v, _)| *v).collect()
}

/// Median; NaN of nothing.
pub fn median(v: &[f64]) -> f64 {
    if v.is_empty() { f64::NAN } else { np::median(v) }
}

pub fn percentile(v: &[f64], q: f64) -> f64 {
    if v.is_empty() { f64::NAN } else { np::percentile(v, q) }
}

pub fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// The deviation of a sample.
pub fn deviation(v: &[f64]) -> f64 {
    let m = mean(v);
    (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() as f64 - 1.0)).sqrt()
}

/// The largest value; NaN when there is one.
pub fn largest(v: impl IntoIterator<Item = f64>) -> f64 {
    v.into_iter().fold(f64::NEG_INFINITY, |a, b| if b.is_nan() || a.is_nan() { f64::NAN } else { a.max(b) })
}

/// Straight lines across gaps of at most `most` samples; longer ones and the series' ends stay NaN.
pub fn interp_gaps(x: &[f64], most: usize) -> Vec<f64> {
    let mut out = x.to_vec();
    if x.iter().filter(|v| v.is_finite()).count() < 2 {
        return out;
    }
    for gap in runs(&x.iter().map(|v| !v.is_finite()).collect::<Vec<_>>()) {
        if gap.len() > most || gap.start == 0 || gap.end == x.len() {
            out[gap].fill(f64::NAN);
            continue;
        }
        let (a, b) = (x[gap.start - 1], x[gap.end]);
        let steps = (gap.len() + 1) as f64;
        for i in gap.clone() {
            out[i] = a + (b - a) * (i - gap.start + 1) as f64 / steps;
        }
    }
    out
}

/// Smoothed by a bell `sigma` samples wide, over what is measured; NaN samples stay NaN.
pub fn gsmooth(x: &[f64], sigma: f64) -> Vec<f64> {
    let n = x.len();
    if n < 3 || sigma < 0.3 {
        return x.to_vec();
    }
    let k = ((4.0 * sigma).ceil() as usize).min((n - 1) / 2).max(1);
    let bell: Vec<f64> = (0..=2 * k).map(|i| (-0.5 * ((i as f64 - k as f64) / sigma).powi(2)).exp()).collect();
    (0..n)
        .map(|i| {
            if !x[i].is_finite() {
                return f64::NAN;
            }
            let (mut sum, mut all) = (0.0, 0.0);
            for j in i.saturating_sub(k)..(i + k + 1).min(n) {
                if x[j].is_finite() {
                    let w = bell[j + k - i];
                    sum += x[j] * w;
                    all += w;
                }
            }
            sum / all
        })
        .collect()
}

/// The best of `w` (odd) samples around each, by `pick`; the ends held.
fn sliding(x: &[f64], w: usize, pick: fn(f64, f64) -> f64) -> Vec<f64> {
    let (h, n) = (w / 2, x.len());
    (0..n).map(|i| x[i.saturating_sub(h)..(i + h + 1).min(n)].iter().copied().reduce(pick).expect("itself")).collect()
}

/// The highest less the lowest of `w` (odd) samples around each.
pub fn swing(x: &[f64], w: usize) -> Vec<f64> {
    sliding(x, w, f64::max).iter().zip(sliding(x, w, f64::min)).map(|(a, b)| a - b).collect()
}

/// Without the peaks narrower than `w` (odd) samples; slow structure stays.
pub fn opening(x: &[f64], w: usize) -> Vec<f64> {
    sliding(&sliding(x, w, f64::min), w, f64::max)
}

/// A mask grown by `k` samples on each side.
pub fn dilate(mask: &[bool], k: usize) -> Vec<bool> {
    (0..mask.len()).map(|i| mask[i.saturating_sub(k)..(i + k + 1).min(mask.len())].contains(&true)).collect()
}

/// `y` less the straight line through it over the places `at`.
pub fn without_line(at: &[f64], y: &[f64]) -> Vec<f64> {
    let (ma, my) = (mean(at), mean(y));
    let (mut both, mut own) = (0.0, 0.0);
    for (a, y) in at.iter().zip(y) {
        both += (a - ma) * (y - my);
        own += (a - ma).powi(2);
    }
    let slope = if own > 0.0 { both / own } else { 0.0 };
    at.iter().zip(y).map(|(a, y)| y - my - slope * (a - ma)).collect()
}

/// Only what of a series without gaps swings between `lo` and `hi` Hz, in place in time.
fn bandpass(x: &[f64], fps: f64, lo: f64, hi: f64) -> Vec<f64> {
    let n = x.len();
    let mut plans = RealFftPlanner::<f64>::new();
    let (there, back) = (plans.plan_fft_forward(n), plans.plan_fft_inverse(n));
    let m = mean(x);
    let mut time: Vec<f64> = x.iter().map(|v| v - m).collect();
    let mut freq = there.make_output_vec();
    there.process(&mut time, &mut freq).expect("the buffers are the plan's size");
    for (i, c) in freq.iter_mut().enumerate() {
        let f = i as f64 * fps / n as f64;
        if f < lo || f > hi {
            *c = Complex::ZERO;
        }
    }
    freq[0].im = 0.0;
    if n.is_multiple_of(2) {
        freq[n / 2].im = 0.0;
    }
    back.process(&mut freq, &mut time).expect("both ends are real");
    time.iter().map(|v| v / n as f64).collect()
}

/// Power per Hz of a series without gaps, its line taken out, at the places of `grid`: over frequency it adds up to the
/// variance (a sine of amplitude A: A^2 / 2).
fn periodogram(x: &[f64], fps: f64, grid: &[f64]) -> Vec<f64> {
    let places: Vec<f64> = (0..x.len()).map(|i| i as f64).collect();
    let w = hanning(x.len());
    let n = (x.len() * 16).next_power_of_two();
    let plan = RealFftPlanner::<f64>::new().plan_fft_forward(n);
    let (mut time, mut freq) = (plan.make_input_vec(), plan.make_output_vec());
    for ((t, v), w) in time.iter_mut().zip(without_line(&places, x)).zip(&w) {
        *t = v * w;
    }
    plan.process(&mut time, &mut freq).expect("the buffers are the plan's own");
    let by = 2.0 / (fps * w.iter().map(|w| w * w).sum::<f64>());
    let step = fps / n as f64;
    let inside = |f: f64| f >= grid[0] && f <= grid[grid.len() - 1];
    let (at, p): (Vec<f64>, Vec<f64>) = freq
        .iter()
        .enumerate()
        .map(|(i, c)| (i as f64 * step, c.norm_sqr() * by))
        .filter(|v| inside(v.0))
        .unzip();
    np::interp(grid, &at, &p)
}

/// Where between samples `y` crosses `level`, going from `i` forward or back until it leaves that side; in samples. None
/// when the series ends or a gap comes first.
pub fn crossing(y: &[f64], i: usize, level: f64, forward: bool) -> Option<f64> {
    let mut j = i;
    loop {
        let k = if forward { j + 1 } else { j.checked_sub(1)? };
        let (a, b) = (*y.get(j)?, *y.get(k)?);
        if a.is_finite() && b.is_finite() && (a - level) * (b - level) <= 0.0 && a != b {
            return Some(j as f64 + (k as f64 - j as f64) * (level - a) / (b - a));
        }
        if !b.is_finite() {
            return None;
        }
        j = k;
    }
}

/// What a list of values is like: how many, median and quartiles (the headline), 10th and 90th percentiles, mean,
/// deviation, lowest and highest.
pub fn describe(vals: &[f64], unit: &str) -> Value {
    let v: Vec<f64> = vals.iter().copied().filter(|x| x.is_finite()).collect();
    let mut out = Map::new();
    out.insert("n".into(), json!(v.len()));
    if !unit.is_empty() {
        out.insert("unit".into(), json!(unit));
    }
    if v.is_empty() {
        return out.into();
    }
    let p = |q: f64| sig(np::percentile(&v, q));
    let dev = if v.len() > 1 { deviation(&v) } else { 0.0 };
    out.insert("median".into(), p(50.0));
    out.insert("iqr".into(), json!([p(25.0), p(75.0)]));
    for (key, x) in [("p10", p(10.0)), ("p90", p(90.0)), ("mean", sig(mean(&v))), ("std", sig(dev))] {
        out.insert(key.into(), x);
    }
    out.insert("min".into(), sig(v.iter().copied().fold(f64::INFINITY, f64::min)));
    out.insert("max".into(), sig(largest(v)));
    out.into()
}

/// [`describe`] with the values themselves, when there are at most `most`: pooling over clips needs them.
pub fn with_values(vals: &[f64], unit: &str, most: usize) -> Value {
    let mut out = describe(vals, unit);
    let v: Vec<Option<f64>> = vals.iter().filter(|x| x.is_finite()).map(|x| sig_to(*x, 3)).collect();
    if (1..=most).contains(&v.len()) {
        out["values"] = json!(v);
    }
    out
}

/// One list of events of a clip.
pub fn events(vals: &[f64], unit: &str) -> Value {
    with_values(vals, unit, 400)
}

/// A measured number with how many samples it stands on and what was counted ("frames", "events", "clips").
pub fn scalar(x: f64, unit: &str, n: usize, basis: &str) -> Value {
    json!({"value": sig(x), "unit": unit, "n": n, "n_basis": basis})
}

/// [`scalar`] with one more field.
pub fn scalar_with(x: f64, unit: &str, n: usize, basis: &str, key: &str, more: Value) -> Value {
    let mut out = scalar(x, unit, n, basis);
    out[key] = more;
    out
}

/// What swings in a series.
pub struct Oscillation {
    /// The peak's period when the peak is distinct, else the spectrum's middle's.
    pub period_s: f64,
    pub distinct: bool,
    pub peak_period_s: Option<f64>,
    /// How far the peak stands over the band's median.
    pub prominence: f64,
    pub centroid_period_s: f64,
    /// The amplitude of a sine of the band's power, in the series' unit.
    pub amp: f64,
    pub std: f64,
    pub zero_cross_period_s: Option<f64>,
    pub segments: usize,
    pub seconds: f64,
    /// The amplitude that jitter alone, measured above `noise` Hz, would give in the band.
    pub noise_amp: Option<f64>,
}

/// The main swing of `x` between `lo` and `hi` Hz over its valid stretches of at least `least` s: the mean of their
/// spectra, weighted by length. A peak is distinct when the usual stretch resolves it (two of its frequency steps within a
/// quarter of the band), at least 30 % of the band's power lies within a step of it, and it stands 2.5 times over the
/// band's median: noise in a band is no rhythm. None when no stretch is long enough.
pub fn oscillation(x: &[f64], fps: f64, valid: &[bool], lo: f64, hi: f64, least: f64, noise: Option<f64>) -> Option<Oscillation> {
    let good: Vec<bool> = x.iter().zip(valid).map(|(v, k)| *k && v.is_finite()).collect();
    let parts: Vec<&[f64]> =
        runs(&good).into_iter().filter(|r| r.len() as f64 >= (least * fps).max(8.0)).map(|r| &x[r]).collect();
    if parts.is_empty() {
        return None;
    }
    let grid = np::linspace(lo, hi, 300);
    let mut p = vec![0.0; grid.len()];
    let total: f64 = parts.iter().map(|s| s.len() as f64).sum();
    let (mut turns, mut hiss, mut heard) = (0, 0.0, 0);
    let noise = noise.filter(|f| *f < fps / 2.0 - 0.5);
    for s in &parts {
        for (p, v) in p.iter_mut().zip(periodogram(s, fps, &grid)) {
            *p += v * s.len() as f64 / total;
        }
        let swing = bandpass(s, fps, lo, hi);
        turns += swing.windows(2).filter(|w| w[0].is_sign_negative() != w[1].is_sign_negative()).count();
        if let Some(from) = noise {
            hiss += bandpass(s, fps, from, fps / 2.0).iter().map(|v| v * v).sum::<f64>();
            heard += s.len();
        }
    }
    let var = np::trapezoid(&p, &grid);
    let last = grid.len() - 1;
    let smooth: Vec<f64> =
        (0..=last).map(|i| (0..5).map(|k| p[(i + k).saturating_sub(2).min(last)]).sum::<f64>() / 5.0).collect();
    let usual: Vec<f64> = parts.iter().map(|s| s.len() as f64 / fps).collect();
    let step = 1.0 / np::median(&usual);
    // A peak needs a whole swing in the stretch.
    let is_peak = |i: usize| {
        let s = &smooth;
        grid[i] >= lo.max(step) && s[i] >= s[i - 1] && s[i] > s[i + 1] && s[i] >= s[i - 2] && s[i] > s[i + 2]
    };
    let peak = (2..last - 1).filter(|i| is_peak(*i)).reduce(|a, b| if smooth[b] > smooth[a] { b } else { a });
    let prominence = peak.map_or(0.0, |i| smooth[i] / np::median(&smooth).max(1e-30));
    let sum: f64 = p.iter().sum();
    let centroid = if sum > 0.0 { grid.iter().zip(&p).map(|(f, p)| f * p).sum::<f64>() / sum } else { mean(&grid) };
    let near = peak.filter(|_| var > 0.0).map_or(0.0, |i| {
        let (f, p): (Vec<f64>, Vec<f64>) = grid.iter().zip(&p).filter(|(f, _)| (*f - grid[i]).abs() <= step).unzip();
        if f.len() > 1 { np::trapezoid(&p, &f) / var } else { 0.0 }
    });
    let distinct = peak.is_some() && 2.0 * step <= 0.25 * (hi - lo) && near >= 0.3 && prominence >= 2.5;
    let seconds: f64 = usual.iter().sum();
    Some(Oscillation {
        period_s: 1.0 / peak.filter(|_| distinct).map_or(centroid, |i| grid[i]),
        distinct,
        peak_period_s: peak.map(|i| 1.0 / grid[i]),
        prominence,
        centroid_period_s: 1.0 / centroid,
        amp: (2.0 * var).sqrt(),
        std: var.sqrt(),
        zero_cross_period_s: (turns > 0).then(|| 2.0 * seconds / turns as f64),
        segments: parts.len(),
        seconds,
        // White noise has the same power everywhere: the band's share is its width.
        noise_amp: noise.filter(|_| heard > 0).map(|from| (2.0 * hiss / heard as f64 * (hi - lo) / (fps / 2.0 - from)).sqrt()),
    })
}

impl Oscillation {
    pub fn report(&self, unit: &str, what: &str) -> Value {
        json!({
            "amp": sig(self.amp), "unit": unit, "period_s": sig(self.period_s), "peak_distinct": self.distinct,
            "peak_period_s": maybe(self.peak_period_s), "centroid_period_s": sig(self.centroid_period_s),
            "zero_cross_period_s": maybe(self.zero_cross_period_s), "std": sig(self.std),
            "noise_amp": maybe(self.noise_amp), "seconds": sig(self.seconds), "segments": self.segments,
            "definition": what,
        })
    }
}
