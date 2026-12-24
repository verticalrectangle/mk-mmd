//! Liquid light: inks in oil between two turning dishes, projected over the picture, swelling on the hits.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::np;
use mk_base::rng::Rng;
use mkr_post::fx::{Op, liquid as post};

use super::chk::{Chk, Ge, In};
use super::{FrameFx, Fx, Plan, Spec, Point, f32s};
use super::chk;
use super::fields::{self, Lay, call};
use super::parts::{Center, Rgb};
use super::run::{Film, Setup, round};

#[derive(Debug, Clone, Deserialize)]
pub struct Liquid {
    pub inks: Vec<Rgb>,
    pub light: Rgb,
    #[serde(flatten)]
    pub lay: Lay,
    pub scale: f64,
    pub speed: f64,
    pub pulse: f64,
    pub decay: f64,
    pub cells: f64,
    pub bubbles: f64,
    pub soft: f64,
    pub center: Center,
    pub seed: i64,
    /// Windows of clip seconds it holds still in.
    pub hang: Vec<[f64; 2]>,
}

impl Spec for Liquid {
    const KEYS: &'static [&'static str] = &["blend", "bubbles", "cells", "center", "decay", "every", "hang", "inks",
        "key", "lane", "light", "mask", "min_db", "objects", "opacity", "pulse", "scale", "seed", "soft", "speed",
        "times"];

    fn defaults() -> Value {
        json!({"inks": ["love", "gold", "foam", "iris"], "light": "base", "blend": "over", "opacity": 1.0, "scale":
              1.0, "speed": 1.0, "pulse": 0.15, "decay": 0.45, "cells": 0.35, "bubbles": 6, "soft": 0.0, "center":
              [0.5, 0.5], "seed": 1, "mask": null, "key": null, "min_db": null, "every": 1, "hang": []})
    }

    fn check(c: &mut Chk) -> Result<()> {
        let Some(inks) = c.get("inks").as_array().filter(|a| (1..=6).contains(&a.len())) else {
            return Err(c.fail(format_args!("inks = {}: expected a list of 1 to 6 colours (palette slots, #hex)", c.repr("inks"))));
        };
        let what = c.at("inks");
        let inks = inks.iter().map(|v| chk::colour(v, c.pal, &what)).collect::<Result<Vec<_>>>()?;
        c.set("inks", json!(inks));
        c.colour("light")?;
        fields::lay(c)?;
        c.nums(&[("scale", In(0.2, 5.0)), ("speed", In(0.0, 20.0)), ("pulse", In(0.0, 1.0)), ("decay", Ge(1e-3)), ("cells", In(0.0, 1.0))])?;
        c.int("bubbles", In(0.0, 40.0))?;
        c.num("soft", In(0.0, 1.0))?;
        c.center("center")?;
        c.seed()?;
        super::stack::hang(c)?;
        c.hits(false)
    }
}

impl Plan for Liquid {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t) * self.lay.opacity;
        if s <= 0.0 {
            return Ok(true);
        }
        let (blend, mask) = (self.lay.blend(), self.lay.region(cx, fx, frame)?);
        let Film::Any(kept) = cx.film(fx) else { return Ok(false) };
        let Some(dishes) = kept.downcast_ref::<Vec<Dish>>() else { return Ok(false) };
        let swell = swell(t, cx.on_frames(fx), self.decay);
        let centre = cx.at(fx, &self.center, frame)?.0;
        let t = t - self.hang.iter().map(|[a, b]| (t - a).max(0.0).min(b - a)).sum::<f64>();
        let [w, h] = cx.size;
        let unit = f64::from(w.min(h));
        let div = ((unit / RENDER - 1e-9).ceil() as u32).max(1);
        let d = f64::from(div);
        let render = [w.div_ceil(div), h.div_ceil(div)];
        let (runit, rc) = (unit / d, centre.map(|c| (c + 0.5) / d - 0.5));
        let rpx = runit / 1080.0;
        let f = round(runit / WORK).max(1) as u32;
        let (sp, sc) = (self.speed, self.scale);
        let lw = 0.6 * sc;
        let turned = |d: &Dish| {
            let a = d.speed * sp * t + d.turn;
            f32s([a.cos(), a.sin(), d.pivot[0], d.pivot[1]])
        };
        let (last, inked) = dishes.split_last().ok_or_else(|| anyhow::anyhow!("{}: no dish", fx.what()))?;
        let mut calls = Vec::with_capacity(2 + 6 * dishes.len());
        calls.push(call(0.08 * sp * t, self.seed * 7 + 3));
        let mut dyes = Vec::with_capacity(inked.len());
        for (i, dish) in inked.iter().enumerate() {
            dyes.push(post::Dye { turn: turned(dish), ink: f32s(dish.ink.unwrap_or_default()) });
            let k = i as i64;
            calls.extend((0..5).map(|q| call(0.06 * sp * t + 17.0 * i as f64, self.seed * 211 + 5 * k + q)));
        }
        let mut oils = Vec::with_capacity(dishes.len());
        for (i, dish) in std::iter::once(last).chain(inked).enumerate() {
            let a = dish.speed * sp * t + dish.turn;
            oils.push(post::Dish {
                turn: turned(dish),
                unink: dish.ink.map(|c| c.map(|v| (1.0 - v) as f32)),
                balls: dish.balls.iter().map(|b| b.at(a, dish.pivot, t, sp)).collect(),
            });
            calls.push(call(0.15 * sp * t + 31.0 * i as f64, self.seed * 101 + i as i64));
        }
        let cells = (self.cells > 0.0).then(|| {
            let u = 0.06 * sc;
            calls.push(call(0.05 * sp * t, self.seed * 13 + 6));
            let k = [u, 0.5 * u, 0.45 * sc, CELL_CUT[0] - CELL_CUT[1] * self.cells, 1.5 * rpx, u * runit * 0.22, 2.4 * rpx, 1.4 * rpx];
            post::Cells { seed: (self.seed * 13 + 5) as i32, k: f32s(k) }
        });
        let px = unit / 1080.0;
        let op = Op::Liquid(post::Liquid {
            work: [render[0].div_ceil(f), render[1].div_ceil(f)],
            render,
            f,
            div,
            rc: f32s(rc),
            runit: runit as f32,
            z: (1.0 + self.pulse * swell) as f32,
            lw: lw as f32,
            lc: (0.5 * sc) as f32,
            amp: (SWIRL * sc * lw) as f32,
            gdx: (f64::from(f) / runit) as f32,
            level: (LEVEL - SWELL * swell) as f32,
            flare: (0.55 * (1.0 + 0.7 * swell)) as f32,
            aa: ((1.1 * rpx).max(0.7) + self.soft * SOFT * runit) as f32,
            rpx: f32s([1.7 * rpx, 4.0 * rpx, 2.8 * rpx, 0.06 * runit]),
            rough: (0.25 * sc) as f32,
            marble: MARBLE as f32,
            light: f32s(self.light),
            dyes,
            dishes: oils,
            cells,
            bubbles: self.bubbles(t, centre, unit, &dishes[0], cx.size),
            bub: f32s([1.4 * px, 1.8 * px, 1.5 * px, 1.6 * px]),
            calls,
            blend,
            strength: s as f32,
            soft: self.soft as f32,
            mask,
        });
        fields::keyed(cx, fx, self.lay.key.as_ref(), out, |out| {
            out.push(op);
            Ok(())
        })?;
        Ok(true)
    }
    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(Point::of("", &self.center));
    }

    fn prepare(&self, _: &Setup, _: &Fx) -> Result<Film> {
        Ok(Film::Any(Box::new(self.dishes())))
    }
}

/// The most a render's short side takes, and the coarser grid its swirl is worked out on.
const RENDER: f64 = 720.0;
const WORK: f64 = 270.0;
/// Half the side of the square the balls and bubbles lie in, in short sides, and how many balls a dish holds there.
const BOX: f64 = 0.95;
const BALLS: f64 = 6.0;
/// A wholly soft oil's edge, a share of the short side.
const SOFT: f64 = 0.06;
const LEVEL: f64 = 0.42;
const SWIRL: f64 = 0.12;
const MARBLE: f64 = 2.2;
const SWELL: f64 = 0.12;
const CELL_CUT: [f64; 2] = [0.78, 0.36];
/// Seconds a swell takes to rise.
const ATTACK: f64 = 0.05;
/// A turn, as the reference rounds it.
#[allow(clippy::approx_constant)]
const TURN: f64 = 6.2832;

/// A ball of oil: where it lies in its dish, how large, and how it sways and breathes.
struct Ball {
    at: [f64; 2],
    r: f64,
    amp: [f64; 2],
    rate: [f64; 2],
    phase: [f64; 2],
    breath: [f64; 2],
}

/// A dish: its ink (None: clear oil), how it turns about its pivot, its balls.
struct Dish {
    ink: Option<Rgb>,
    speed: f64,
    turn: f64,
    pivot: [f64; 2],
    balls: Vec<Ball>,
}

impl Ball {
    /// Where it is (x, y, radius squared) when its dish has turned by `a`.
    fn at(&self, a: f64, pivot: [f64; 2], t: f64, sp: f64) -> [f32; 3] {
        let (s, c) = a.sin_cos();
        let (dx, dy) = (self.at[0] - pivot[0], self.at[1] - pivot[1]);
        let sway = |k: usize| self.amp[k] * (TURN * self.rate[k] * sp * t + self.phase[k]).sin();
        let x = pivot[0] + dx * c - dy * s + sway(0);
        let y = pivot[1] + dx * s + dy * c + sway(1);
        let r = self.r * (1.0 + 0.16 * (TURN * self.breath[0] * sp * t + self.breath[1]).sin());
        f32s([x, y, r * r])
    }
}

/// How far the light has swelled at `t`: each hit rises fast and dies away; the strongest counts.
fn swell(t: f64, times: &[f64], decay: f64) -> f64 {
    times.iter().map(|h| t - h).filter(|a| *a >= 0.0).fold(0.0, |best: f64, a| {
        let u = 1.0 - (a / ATTACK).min(1.0);
        best.max((1.0 - u * u) * (-(a - ATTACK).max(0.0) / decay).exp())
    })
}

impl Liquid {
    /// The dishes, one an ink and one of clear oil: the same on every frame.
    fn dishes(&self) -> Vec<Dish> {
        let sc = self.scale;
        let per = BALLS * (2.0 * BOX) * (2.0 * BOX) / ((self.inks.len() as f64 + 0.5) * sc * sc);
        let inks = self.inks.iter().copied().map(Some).chain([None]);
        inks.enumerate()
            .map(|(i, ink)| {
                let mut r = Rng::new([self.seed, 1013, i as i64]);
                let u: [f64; 4] = std::array::from_fn(|_| r.random());
                let n = round(per * if ink.is_none() { 0.5 } else { 1.0 }).max(2);
                let balls = (0..n)
                    .map(|_| {
                        let b: [f64; 10] = std::array::from_fn(|_| r.random());
                        Ball {
                            at: [BOX * (2.0 * b[0] - 1.0), BOX * (2.0 * b[1] - 1.0)],
                            r: sc * (0.07 + 0.16 * (b[2] * b[2])),
                            amp: [0.06 + 0.1 * b[3], 0.06 + 0.1 * b[4]],
                            rate: [0.015 + 0.04 * b[5], 0.015 + 0.04 * b[6]],
                            phase: [TURN * b[7], TURN * b[8]],
                            breath: [0.03 + 0.05 * b[9], TURN * (7.0 * b[9] % 1.0)],
                        }
                    })
                    .collect();
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                Dish {
                    ink,
                    speed: sign * (0.035 + 0.05 * u[0]),
                    turn: TURN * u[1],
                    pivot: [0.4 * (u[2] - 0.5), 0.4 * (u[3] - 0.5)],
                    balls,
                }
            })
            .collect()
    }

    /// The bubbles on the glass, each born, growing, drifting with the first dish and gone.
    fn bubbles(&self, t: f64, centre: [f64; 2], unit: f64, first: &Dish, size: [u32; 2]) -> Vec<post::BubbleSpec> {
        let px = unit / 1080.0;
        let n = round(self.bubbles * ((2.0 * BOX) * (2.0 * BOX)));
        let mut out = Vec::with_capacity(n.max(0) as usize);
        for j in 0..n {
            let mut r0 = Rng::new([self.seed, 2027, j]);
            let (a, b) = (r0.random(), r0.random());
            let age = self.speed * t / (3.0 + 4.0 * a) + b;
            let (u, gen_) = (np::py_mod(age, 1.0), age.floor() as i64);
            let mut r = Rng::new([self.seed, 2029, j, gen_]);
            let r: [f64; 5] = std::array::from_fn(|_| r.random());
            let rad = (0.006 + 0.02 * (r[0] * r[0])) * self.scale * (u / 0.12).min(1.0).min((1.0 - u) / 0.12) * unit;
            if rad < 1.5 * px {
                continue;
            }
            let a = first.speed * self.speed * t + first.turn;
            let (s, c) = a.sin_cos();
            let [ox, oy] = first.pivot;
            let (dx, dy) = (BOX * (2.0 * r[1] - 1.0) - ox, BOX * (2.0 * r[2] - 1.0) - oy);
            let x = ox + dx * c - dy * s + 0.02 * (TURN * (1.3 * u + r[3])).sin();
            let y = oy + dx * s + dy * c + 0.02 * (TURN * (1.1 * u + r[4])).cos();
            let (cx, cy) = (centre[0] + x * unit, centre[1] + y * unit);
            let reach = rad + 4.0 * px + 2.0;
            let lo = |c: f64| ((c - reach) as i64).max(0) as u32;
            let hi = |c: f64, n: u32| ((c + reach) as i64 + 2).clamp(0, i64::from(n)) as u32;
            let area = [lo(cx), lo(cy), hi(cx, size[0]), hi(cy, size[1])];
            if area[2] > area[0] && area[3] > area[1] {
                let c = f32s([cx, cy, rad, (0.2 * rad).max(1.2 * unit / 1080.0)]);
                out.push(post::BubbleSpec { c, g: f32s([cx - 0.38 * rad, cy - 0.38 * rad]), area });
            }
        }
        out
    }
}
