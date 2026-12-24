//! A slanted bar of colour slams in from one side, rests, and slides on out the far side.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::g;
use mk_base::tween;
use mkr_post::fx::{Op, slab as post};

use super::chk::{Any, Chk, Ge, In};
use super::{FrameFx, Fx, Plan, Spec, f32s};
use super::parts::Rgb;

#[derive(Debug, Clone, Deserialize)]
pub struct Slab {
    pub at: [f64; 2],
    pub size: [f64; 2],
    pub slant: f64,
    pub angle: f64,
    pub color: Rgb,
    pub alpha: f64,
    pub dir: Dir,
    #[serde(rename = "in")]
    pub enter: f64,
    #[serde(rename = "out")]
    pub leave: f64,
    pub shutter: f64,
}

impl Spec for Slab {
    const KEYS: &'static [&'static str] = &["alpha", "angle", "at", "color", "dir", "in", "out", "shutter", "size",
        "slant"];

    fn defaults() -> Value {
        json!({"at": [0.5, 0.5], "size": [1.2, 0.18], "slant": 18.0, "angle": -8.0, "color": "love", "alpha": 1.0,
              "dir": "right", "in": 0.1, "out": 0.12, "shutter": 1.0})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.pair("at")?;
        let size = c.pair("size")?;
        if size[0].min(size[1]) <= 0.0 {
            return Err(c.fail(format_args!("size = {}: [width, height] in frame heights, both positive", c.repr("size"))));
        }
        c.nums(&[("slant", In(-60.0, 60.0)), ("angle", Any), ("alpha", In(0.0, 1.0)), ("shutter", In(0.0, 4.0))])?;
        c.colour("color")?;
        c.one_of("dir", &["right", "left", "up", "down"]).map_err(|e| anyhow::anyhow!("{e} (the way it travels)"))?;
        let (a, b) = (c.num("in", Ge(0.0))?, c.num("out", Ge(0.0))?);
        let on = c.num("to", Any)? - c.num("from", Any)?;
        if a + b > on + 1e-9 {
            return Err(c.fail(format_args!("in + out ({} s) is longer than the slab is on ({} s)", g(a + b), g(on))));
        }
        Ok(())
    }
}

impl Plan for Slab {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let (w, h) = (f64::from(cx.size[0]), f64::from(cx.size[1]));
        let (sw, sh) = (self.size[0] * h, self.size[1] * h);
        let at = [self.at[0] * w - 0.5, self.at[1] * h - 0.5];
        let v: [f64; 2] = match self.dir {
            Dir::Right => [1.0, 0.0],
            Dir::Left => [-1.0, 0.0],
            Dir::Up => [0.0, -1.0],
            Dir::Down => [0.0, 1.0],
        };
        let tan = self.slant.to_radians().tan();
        let reach = 0.5 * (sw + (sh * tan).abs()).hypot(sh);
        let (ahead, across) = match self.dir {
            Dir::Right => (w - at[0], w),
            Dir::Left => (at[0], w),
            Dir::Down => (h - at[1], h),
            Dir::Up => (at[1], h),
        };
        let behind = across - ahead;
        let t = cx.t(frame);
        let alpha = self.alpha * fx.level(t);
        let n = if self.shutter > 0.0 { SAMPLES } else { 1 };
        let around = 0.5 * (sw + (sh * tan).abs()) + 0.5 * sh + 2.0;
        let places: Vec<([f32; 2], [i32; 4])> = (0..n)
            .map(|j| {
                let tj = if n > 1 { t + self.shutter / cx.fps * ((f64::from(j) + 0.5) / f64::from(n) - 0.5) } else { t };
                let u = self.offset(fx, tj);
                let d = u * if u < 0.0 { behind + reach } else { ahead + reach };
                let c = [at[0] + v[0] * d, at[1] + v[1] * d];
                let lo = |c: f64| ((c - around).floor() as i32).max(0);
                let hi = |c: f64, n: u32| ((c + around).ceil() as i32 + 1).min(n as i32);
                (c.map(|v| v as f32), [lo(c[0]), hi(c[0], cx.size[0]), lo(c[1]), hi(c[1], cx.size[1])])
            })
            .collect();
        if alpha == 0.0 || places.iter().all(|(_, b)| b[1] <= b[0] || b[3] <= b[2]) {
            return Ok(true);
        }
        let (a, lean) = (self.angle.to_radians(), self.slant.to_radians());
        out.push(Op::Slab(post::Slab {
            places,
            ca: a.cos() as f32,
            sa: a.sin() as f32,
            cs: lean.cos() as f32,
            t: tan as f32,
            hh: (sh / 2.0) as f32,
            hw: (sw / 2.0) as f32,
            n,
            alpha: alpha as f32,
            colour: f32s(self.color),
        }));
        Ok(true)
    }
}

/// Places a moving slab is drawn at over its shutter.
const SAMPLES: u32 = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Dir {
    Right,
    Left,
    Up,
    Down,
}

impl Slab {
    /// How far along its way it is at `t`: -1 off the side it came from, 0 at rest, 1 off the far side.
    fn offset(&self, fx: &Fx, t: f64) -> f64 {
        if self.enter > 0.0 && t < fx.from + self.enter {
            let u = ((t - fx.from) / self.enter).clamp(0.0, 1.0);
            return -tween::pow(1.0 - u, 3.0);
        }
        if self.leave > 0.0 && t > fx.to - self.leave {
            return tween::pow(((t - (fx.to - self.leave)) / self.leave).clamp(0.0, 1.0), 3.0);
        }
        0.0
    }
}
