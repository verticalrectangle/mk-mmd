//! The picture breathing, rippling, swirling, dripping, wobbling.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::{np, tween};
use mk_base::rng::Rng;
use mkr_post::fx::{Op, melt as post};

use super::chk::{Chk, Ge, In};
use super::{FrameFx, Fx, Plan, Spec, Point, f32s};
use super::masked::{self, Masked};
use super::parts::Center;
use super::remap::ATTACK;
use super::zoom::punch;

#[derive(Debug, Clone, Deserialize)]
pub struct Melt {
    pub mode: Mode,
    pub amount: f64,
    pub scale: f64,
    pub speed: f64,
    pub center: Center,
    pub decay: f64,
    pub seed: i64,
    #[serde(flatten)]
    pub masked: Masked,
}

impl Spec for Melt {
    const KEYS: &'static [&'static str] = &["amount", "back", "center", "decay", "edge", "every", "lane", "mask",
        "min_db", "mode", "objects", "scale", "seed", "shadow", "speed", "times"];

    fn defaults() -> Value {
        json!({"mask": null, "edge": null, "shadow": null, "back": null, "min_db": null, "every": 1, "mode": null,
              "amount": null, "scale": null, "speed": null, "center": [0.5, 0.5], "decay": 0.4, "seed": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        masked::check(c)?;
        c.hits(false)?;
        c.center("center")?;
        c.one_of("mode", MODES).map_err(|e| anyhow::anyhow!("{e} (`mode` is required)"))?;
        let (amount, lim, scale, speed) = match c.str("mode") {
            "breathe" => (0.08, In(-0.5, 2.0), 0.7, 1.0 / 3.0),
            "ripple" => (0.015, In(-0.25, 0.25), 0.12, 0.8),
            "swirl" => (90.0, In(-1080.0, 1080.0), 0.45, 0.0),
            "drip" => (0.25, In(0.0, 1.0), 0.1, 0.5),
            _ => (0.012, In(0.0, 0.5), 0.1, 1.0),
        };
        for (k, v) in [("amount", amount), ("scale", scale), ("speed", speed)] {
            if c.is_none(k) {
                c.set(k, v);
            }
        }
        c.nums(&[("amount", lim), ("scale", In(0.001, 8.0)), ("speed", In(-30.0, 30.0)), ("decay", Ge(1e-3))])?;
        c.seed()
    }
}

impl Plan for Melt {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let times = cx.times(fx);
        let fires = fx.map.get("times").and_then(Value::as_array).is_none_or(|t| !t.is_empty());
        let level = |age: f64| {
            let t = fx.from + age;
            let a = self.amount * fx.level(t);
            if !fires || a == 0.0 { a } else { a * punch(t, times, ATTACK, self.decay) }
        };
        let [w, h] = cx.size;
        let unit = f64::from(w.min(h));
        let age = cx.t(frame) - fx.from;
        let c = cx.at(fx, &self.center, frame)?.0;
        let reach = self.scale * unit;
        let mut op = post::Melt {
            mode: self.mode as u32,
            c: f32s(c),
            k0: 0.0,
            su: 0.0,
            tau: 0.0,
            phase: 0.0,
            step: 0.0,
            spread: 0.0,
            n: 0,
            table: Vec::new(),
            mask: None,
        };
        if self.mode == Mode::Ripple {
            if fires {
                // the ripple runs out from the centre: a pixel moves by the level its front was let go with
                let rs = np::linspace(0.0, f64::from(corner_reach(cx.size, c)) + 1.0, FRONTS);
                let front = FRONT * unit;
                let amp: Vec<f32> = rs.iter().map(|x| age - x / front).map(|a| if a >= 0.0 { level(a) as f32 } else { 0.0 }).collect();
                if amp.iter().all(|a| *a == 0.0) {
                    return Ok(true);
                }
                op.n = FRONTS as u32;
                op.step = (rs[1] - rs[0]) as f32;
                op.table = amp.into_iter().map(|a| a * unit as f32).collect();
            } else {
                op.k0 = (level(age) * unit) as f32;
                if op.k0 == 0.0 {
                    return Ok(true);
                }
            }
            (op.su, op.tau, op.phase) = (reach as f32, TAU as f32, (self.speed * age) as f32);
        } else {
            let a = level(age);
            if a == 0.0 {
                return Ok(true);
            }
            let waves = self.speed != 0.0 && matches!(self.mode, Mode::Breathe | Mode::Swirl);
            let wave = if waves { (TAU * self.speed * age).sin() } else { 1.0 };
            let seed = [self.seed, fx.index as i64];
            match self.mode {
                Mode::Breathe => {
                    let g = (a * wave).max(-0.9);
                    (op.k0, op.su) = ((g / (1.0 + g)) as f32, reach as f32);
                }
                Mode::Swirl => (op.k0, op.su) = ((a * wave).to_radians() as f32, reach as f32),
                Mode::Drip => {
                    (op.k0, op.tau, op.phase) = ((a * unit) as f32, TAU as f32, (self.speed * age) as f32);
                    op.table = drip_columns(w, reach, self.speed, age, seed);
                }
                _ => {
                    let cell = reach.max(2.0);
                    let (rows, my) = spread_taps(h, cell);
                    let (cols, mx) = spread_taps(w, cell);
                    (op.k0, op.spread, op.n) = ((a * unit) as f32, SPREAD as f32, mx as u32);
                    let taps = rows.iter().chain(&cols).flat_map(|(i, w)| [*i as f32, w[0], w[1], w[2], w[3]]);
                    let lattice = noise(&seed, my * mx * 2, self.speed * age);
                    op.table = taps.chain(lattice.into_iter().map(|v| v as f32)).collect();
                }
            }
        }
        op.mask = self.masked.at(cx, fx, frame)?;
        out.push(Op::Melt(op));
        Ok(true)
    }
    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(Point::of("", &self.center));
    }
}

const MODES: &[&str] = &["breathe", "ripple", "swirl", "drip", "noise"];
const TAU: f64 = 2.0 * std::f64::consts::PI;
/// How fast a ripple's front runs out, short sides a second, and the places its level is worked out at.
const FRONT: f64 = 1.2;
const FRONTS: usize = 256;
/// The spread of the smoothed noise, which it is scaled up by.
const SPREAD: f64 = 0.3;

/// In mkr-post's numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Breathe,
    Swirl,
    Ripple,
    Drip,
    Noise,
}

/// The weights of a cubic B-spline's four knots about `f`.
fn bspline(f: f64) -> [f64; 4] {
    let g = 1.0 - f;
    let (f2, f3) = (f * f, tween::pow(f, 3.0));
    [tween::pow(g, 3.0) / 6.0, (3.0 * f3 - 6.0 * f2 + 4.0) / 6.0, (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) / 6.0, f3 / 6.0]
}

/// For each of `n` pixels the first of its four knots of a lattice of `cell` px and their weights, and the knots there are.
fn spread_taps(n: u32, cell: f64) -> (Vec<(i64, [f32; 4])>, usize) {
    let at = |j: u32| (f64::from(j) + 0.5) / cell;
    let lo = at(0).floor() as i64 - 1;
    let m = at(n - 1).floor() as i64 + 3 - lo;
    let taps = (0..n).map(|j| {
        let u = at(j);
        let i = u.floor();
        (i as i64 - lo - 1, bspline(u - i).map(|w| w as f32))
    });
    (taps.collect(), m as usize)
}

/// `n` random numbers that move smoothly with `tau`.
fn noise(seed: &[i64], n: usize, tau: f64) -> Vec<f64> {
    let i = tau.floor();
    let w = bspline(tau - i);
    let mut out = vec![0.0; n];
    for (j, w) in w.iter().enumerate() {
        let mut key = seed.to_vec();
        key.push(i as i64 - 1 + j as i64 + (1 << 20));
        for (o, v) in out.iter_mut().zip(Rng::new(&key[..]).uniforms(-1.0, 1.0, n)) {
            *o += w * v;
        }
    }
    out
}

/// How far each column drips, and how thick its drip is: (drip, column) pairs.
fn drip_columns(w: u32, width: f64, speed: f64, age: f64, seed: [i64; 2]) -> Vec<f32> {
    let (taps, m) = spread_taps(w, width.max(2.0));
    let knots = noise(&[seed[0], seed[1], 1], m, 0.15 * speed * age);
    let mut out = Vec::with_capacity(taps.len() * 2);
    for (i, wt) in taps {
        let v = (0..4).fold(0.0, |s, j| s + f64::from(wt[j]) * knots[i as usize + j]) / SPREAD;
        let d = (v / (1.0 + v * v).sqrt()) as f32;
        let u = f64::from(((d - 0.15f32) / 0.55f32).clamp(0.0, 1.0)) as f32;
        out.push(d);
        out.push(0.2 + 0.8 * u * u * (3.0 - 2.0 * u));
    }
    out
}

/// How far the frame's farthest corner lies from `c`.
fn corner_reach([w, h]: [u32; 2], c: [f64; 2]) -> f32 {
    let far = |n: u32, c: f64| {
        let (a, b) = (0.0 - c as f32, (f64::from(n) - 1.0) as f32 - c as f32);
        (a * a).max(b * b)
    };
    (far(w, c[0]) + far(h, c[1])).sqrt()
}
