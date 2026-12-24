//! Cassette type (docs/design.md: Text, Lyrics): the tape look of lyric words.
//!
//! - slide: a strip fed into the deck: it comes in from one side, decelerating, tilted, and clunks home with a short squash
//!   of its length (`style = "slide"`)
//! - wow: tape wow and flutter while a note is held: a slow drift of the strip's speed (position and length) and a fast
//!   flutter, fading in and out with the note (`wow = {...}`)
//! - rewind: the line leaves like a tape being rewound: the words shoot back the way they came, smeared long, and fade
//!   (`leave = "rewind"`)
//! - rows: the words of a line broken into a given number of rows of nearly equal width (`layout = {kind = "flow", rows}`)
//!
//! Everything is a function of time (seconds after the landing, or the note's own clock) returning channel values for the
//! `kinetic` keys, one frame at a time.

use super::sstep;
use crate::pyjson::Repr;
use anyhow::{Result, bail};
use std::f64::consts::PI;

pub const REWIND_ORDERS: [&str; 3] = ["first_first", "last_first", "none"];
/// The time constant of the squash at the end of a slide (s).
const CLUNK_TAU: f64 = 0.05;

// ---------------------------------------------------------------------------------------------------------- slide
/// How a strip slides in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slide {
    /// shares of the panel
    pub dist: f64,
    pub dur: f64,
    /// degrees
    pub tilt: f64,
    pub clunk: f64,
}

impl Default for Slide {
    fn default() -> Self {
        Slide { dist: 0.5, dur: 0.16, tilt: 4.0, clunk: 0.07 }
    }
}

/// -1 (in from the left) or +1 (from the right) for word `k` of a selection: `left`, `right` or `alt` (alternating, the first
/// from the right).
pub fn slide_side(mode: &str, k: usize) -> Result<f64> {
    match mode {
        "alt" => Ok(if k % 2 == 0 { 1.0 } else { -1.0 }),
        "left" => Ok(-1.0),
        "right" => Ok(1.0),
        _ => bail!("slide from is 'left', 'right' or 'alt', not {}", mode.repr()),
    }
}

/// A strip on its way in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sliding {
    /// shares of the panel to the right
    pub dxp: f64,
    /// degrees
    pub rot: f64,
    /// length and height once it is home; it does not squash before
    pub squash: Option<[f64; 2]>,
}

/// A strip `tau` s after it lands: in from `side` by `dist` over `dur` s with an ease-out cubic, tilted by `tilt` degrees
/// that straighten as it arrives, and once home a damped squash of its length with the matching bulge in height.
pub fn slide_state(tau: f64, p: &Slide, side: f64) -> Sliding {
    let u = if p.dur > 0.0 { (tau / p.dur).clamp(0.0, 1.0) } else { 1.0 };
    let left = (1.0 - u) * (1.0 - u) * (1.0 - u);
    let e = 1.0 - left;
    let v = tau - p.dur;
    // home: the clunk begins on the frame it arrives
    let k = p.clunk * (-v / CLUNK_TAU).exp();
    Sliding {
        dxp: side * p.dist * (1.0 - e),
        rot: side * p.tilt * (1.0 - e),
        squash: (v >= 0.0).then_some([1.0 - k, 1.0 + 0.6 * k]),
    }
}

// ----------------------------------------------------------------------------------------------------- wow and flutter
/// A tape's wow and flutter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wow {
    /// em the slow drift moves a strip
    pub amount: f64,
    /// Hz
    pub rate: f64,
    /// em
    pub flutter: f64,
    /// Hz
    pub flutter_rate: f64,
    /// share of the strip's length
    pub pitch: f64,
    /// degrees
    pub tilt: f64,
    /// the shortest note that wows (s)
    pub min_hold: f64,
    pub attack: f64,
    pub tail: f64,
}

impl Default for Wow {
    fn default() -> Self {
        Wow {
            amount: 0.12,
            rate: 1.4,
            flutter: 0.03,
            flutter_rate: 9.0,
            pitch: 0.05,
            tilt: 2.5,
            min_hold: 0.30,
            attack: 0.12,
            tail: 0.15,
        }
    }
}

/// Whether a note held from `t0` to `t1` is long enough to wow.
pub fn wow_held(t0: f64, t1: f64, p: &Wow) -> bool {
    t1 - t0 >= p.min_hold
}

/// What a wow adds: right and up (em), degrees, and to the length's factor.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Drift {
    pub dx: f64,
    pub dy: f64,
    pub rot: f64,
    pub sx: f64,
}

/// The wow at time `t` of a note held from `t0` to `t1`: the slow drift and the flutter fade in over `attack` s after `t0` and
/// out over `tail` s after `t1`; `phase` (radians) keeps words apart.
pub fn wow_at(t: f64, t0: f64, t1: f64, p: &Wow, phase: f64) -> Drift {
    let env = sstep(0.0, p.attack, t - t0) * (1.0 - sstep(0.0, p.tail, t - t1));
    if env <= 0.0 {
        return Drift::default();
    }
    let u = t - t0;
    let wave = |hz: f64, shift: f64| (2.0 * PI * hz * u + shift).sin();
    let fr = p.flutter_rate;
    let slow = wave(p.rate, phase);
    let fast = wave(fr, 2.3 * phase) + 0.5 * (2.0 * PI * 1.7 * fr * u + phase).sin();
    Drift {
        dx: env * (p.amount * slow + p.flutter * fast),
        dy: env * 0.8 * p.flutter * (2.0 * PI * 1.3 * fr * u + 4.0 * phase).sin(),
        rot: env * p.tilt * slow,
        sx: env * p.pitch * slow,
    }
}

// --------------------------------------------------------------------------------------------------------- rewind
/// How a line is rewound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rewind {
    /// s
    pub life: f64,
    /// shares of the panel
    pub dist: f64,
    pub stretch: f64,
    /// s between words
    pub gap: f64,
    pub min_run: f64,
}

impl Default for Rewind {
    fn default() -> Self {
        Rewind { life: 0.2, dist: 0.6, stretch: 3.0, gap: 0.02, min_run: 0.4 }
    }
}

/// How many gaps after the first each word's rewind starts, by `order` ([`REWIND_ORDERS`]).
pub fn rewind_ranks(order: &str, n: usize) -> Result<Vec<usize>> {
    match order {
        "first_first" => Ok((0..n).collect()),
        "last_first" => Ok((0..n).rev().collect()),
        "none" => Ok(vec![0; n]),
        _ => bail!("rewind order is one of {}", REWIND_ORDERS.repr()),
    }
}

/// A word `u` (0..1) of the way through its rewind: it shoots back by `dist` with an ease-in, stretches to 1 + `stretch`
/// times its length (a smear) and fades out over the second half: right (shares of the panel), length, opacity.
pub fn rewind_state(u: f64, p: &Rewind) -> [f64; 3] {
    let u = u.clamp(0.0, 1.0);
    [-p.dist * u.powf(2.2), 1.0 + p.stretch * u * u, 1.0 - sstep(0.5, 1.0, u)]
}

// ----------------------------------------------------------------------------------------------------------- rows
/// The row (from 0) of every word when `widths` are set in order in `n_rows` rows, with `gap` between words: the breaks that
/// make the widest row as narrow as possible, then the rows as even as possible. Rows are never empty (at most one per word).
pub fn wrap_rows(widths: &[f64], n_rows: usize, gap: f64) -> Vec<usize> {
    let n = widths.len();
    if n == 0 {
        return Vec::new();
    }
    let rows = n_rows.clamp(1, n);
    // every way to break, in order: where each row but the first starts
    let mut cuts: Vec<usize> = (1..rows).collect();
    let mut best: Option<((f64, f64), Vec<usize>)> = None;
    loop {
        let row = |k: usize| {
            let a = if k == 0 { 0 } else { cuts[k - 1] };
            let b = cuts.get(k).copied().unwrap_or(n);
            widths[a..b].iter().sum::<f64>() + gap * (b - a - 1) as f64
        };
        let key = (0..rows).map(row).fold((f64::NEG_INFINITY, 0.0), |(m, s): (f64, f64), r| (m.max(r), s + r * r));
        if best.as_ref().is_none_or(|b| key < b.0) {
            best = Some((key, cuts.clone()));
        }
        // the last break that can still move on, those after it right behind it
        let Some(i) = (0..cuts.len()).rev().find(|&i| cuts[i] < n - (cuts.len() - i)) else { break };
        cuts[i] += 1;
        for j in i + 1..cuts.len() {
            cuts[j] = cuts[j - 1] + 1;
        }
    }
    let cuts = best.unwrap().1;
    (0..n).map(|k| cuts.partition_point(|c| *c <= k)).collect()
}
