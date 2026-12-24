//! Wobbling letters (docs/design.md: Text, Lyrics, Wobble).
//!
//! While a word is sung its letters bob and sway on a wave that travels along the word, from its first letter to its last,
//! each tilting with the slope of the wave under it, like jelly letters on a ripple. Letter i (0 the first) of a word is at
//! phase theta_i = 2 pi (phase(t) - i / wave): it rises `amount` em x amp(t) x sin(theta_i), sways sideways `sway` times that
//! on cos(theta_i) and turns -`tilt` degrees x amp(t) x cos(theta_i) (counter-clockwise positive). `phase` runs at `rate`
//! cycles a second from a start of its own for every word (so neighbours never bob in step); `amp` is the voice: 0 before
//! the note, rising over `attack` s as it starts, following the smoothed level of the timeline's `vocal_db` while the note is
//! held (the level that `weight` uses, 0 at -34 dB and 1 at -5 dB re the vocal's peak, so a note that swells and fades wobbles
//! more and less with it) and dying away over `release` s after it. `follow` (0..1) is how much of the amplitude is the
//! level: 1 bobs as loud as she sings, 0 bobs fully whenever the voice sounds at all; either way a silent voice keeps the
//! letters still. The rate is chosen, not measured: the timeline's per-frame level is too coarse to read a vibrato from.
//!
//! The text's shader builds exactly [`letter`] from two keyed numbers per word and the constants.

use super::{Keys, number, sstep};
use crate::pyjson;
use anyhow::{Result, anyhow, bail};
use std::f64::consts::PI;
use toml::Value;

/// Level at which a voice counts as fully sounding when the amplitude does not follow it.
const SOUNDING: f64 = 0.15;

/// A checked `wobble`.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct Options {
    /// em
    pub amount: f64,
    /// share of the amount
    pub sway: f64,
    /// degrees
    pub tilt: f64,
    /// cycles a second
    pub rate: f64,
    /// letters a cycle
    pub wave: f64,
    pub follow: f64,
    pub attack: f64,
    pub release: f64,
    /// the shortest note that wobbles (s)
    pub min_hold: f64,
}

pub const DEFAULTS: Options = Options {
    amount: 0.08,
    sway: 0.35,
    tilt: 7.0,
    rate: 2.2,
    wave: 4.5,
    follow: 1.0,
    attack: 0.12,
    release: 0.35,
    min_hold: 0.0,
};

/// The checked `wobble` (`true` or an empty table: all defaults).
pub fn options(v: &Value) -> Result<Options> {
    let mut o = DEFAULTS;
    let tab = match v {
        Value::Boolean(true) => return Ok(o),
        Value::Table(t) => t,
        _ => bail!("wobble is true or a table {{amount, sway, tilt, rate, wave, follow, attack, release, min_hold}}"),
    };
    let mut fields = [
        ("amount", &mut o.amount),
        ("sway", &mut o.sway),
        ("tilt", &mut o.tilt),
        ("rate", &mut o.rate),
        ("wave", &mut o.wave),
        ("follow", &mut o.follow),
        ("attack", &mut o.attack),
        ("release", &mut o.release),
        ("min_hold", &mut o.min_hold),
    ];
    let known = fields.iter().map(|f| f.0).collect::<Vec<_>>();
    let odd: Vec<&String> = tab.keys().filter(|k| !known.contains(&k.as_str())).collect();
    if !odd.is_empty() {
        bail!("wobble keys {} are unknown (known: {})", pyjson::sorted(odd), pyjson::sorted(known));
    }
    for (key, x) in &mut fields {
        if let Some(v) = tab.get(*key) {
            **x = number(v).filter(|x| x.is_finite()).ok_or_else(|| anyhow!("wobble {key} must be a number"))?;
        }
    }
    if o.amount.min(o.sway).min(o.tilt).min(o.min_hold) < 0.0 {
        bail!("wobble amount, sway, tilt and min_hold are not negative");
    }
    if !(o.rate > 0.0 && o.wave > 0.0 && o.attack > 0.0 && o.release > 0.0) {
        bail!("wobble rate, wave, attack and release are positive");
    }
    if !(0.0..=1.0).contains(&o.follow) {
        bail!("wobble follow is a share, 0..1");
    }
    Ok(o)
}

/// Whether a note sung from `t0` to `t1` wobbles at all.
pub fn held(t0: f64, t1: f64, o: &Options) -> bool {
    t1 - t0 >= o.min_hold
}

/// The note's own envelope, 0..1, rising over `attack` s from `t0` and dying over `release` s after `t1`.
pub fn gate(t: f64, t0: f64, t1: f64, attack: f64, release: f64) -> f64 {
    sstep(0.0, attack, t - t0) * (1.0 - sstep(0.0, release, t - t1))
}

/// The share of the full wobble at clip time `t` of a note sung `t0..t1`, `level` the voice's 0..1 level at `t`.
pub fn amplitude(t: f64, t0: f64, t1: f64, level: f64, o: &Options) -> f64 {
    let g = gate(t, t0, t1, o.attack, o.release);
    if g <= 0.0 || level <= 0.0 {
        return 0.0;
    }
    g * (o.follow * level.min(1.0) + (1.0 - o.follow) * sstep(0.0, SOUNDING, level))
}

/// Letter `i`'s wobble at wave phase `phase` (cycles) and amplitude `amp`: right and up (em), degrees counter-clockwise.
pub fn letter(i: usize, phase: f64, amp: f64, o: &Options) -> [f64; 3] {
    let (s, c) = (2.0 * PI * (phase - i as f64 / o.wave)).sin_cos();
    [amp * o.sway * o.amount * c, amp * o.amount * s, -amp * o.tilt * c]
}

/// A word's `wobble`, keyed.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Wobble {
    /// 0..1, a key a frame
    pub amp: Keys,
    /// cycles, two linear keys
    pub phase: Keys,
    pub amount: f64,
    pub sway: f64,
    pub tilt: f64,
    pub wave: f64,
}

/// The wobble of a word sung `t0..t1` on screen over clip frames `land..=last`: a key a frame from the landing until the
/// release has died (or the word is gone), or `None` when the voice never moves it (silent, or gone first). `level_at` is
/// the voice's 0..1 level at a clip time; `phase0` the word's own start of the wave (cycles).
#[allow(clippy::too_many_arguments)]
pub fn keys(
    t0: f64,
    t1: f64,
    land: i64,
    last: i64,
    fps: f64,
    level_at: impl Fn(f64) -> f64,
    o: &Options,
    phase0: f64,
) -> Option<Wobble> {
    let end = last.min(((t1 + o.release) * fps).ceil() as i64);
    let amp: Keys = (land..=end)
        .map(|c| c as f64 / fps)
        .map(|t| (t, amplitude(t, t0, t1, level_at(t), o)))
        .collect();
    if !amp.iter().any(|a| a.1 > 1e-6) {
        return None;
    }
    let (ta, tb) = (land as f64 / fps, end.max(land + 1) as f64 / fps);
    let phase = vec![(ta, phase0), (tb, phase0 + o.rate * (tb - ta))];
    Some(Wobble { amp, phase, amount: o.amount, sway: o.sway, tilt: o.tilt, wave: o.wave })
}
