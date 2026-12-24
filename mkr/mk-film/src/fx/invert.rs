//! The picture in its negative, its hue kept or turned: for a window, or a flash on each hit.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson;
use mkr_post::fx::{Op, invert as post};

use super::chk::{Chk, In, Map};
use super::{Body, Clock, FrameFx, Fx, Mask, Plan, Spec};
use super::fields::region;
use super::parts::smooth;
use super::run::{Film, Setup};

#[derive(Debug, Clone, Deserialize)]
pub struct Invert {
    pub hue: f64,
    #[serde(rename = "in")]
    pub rise: f64,
    pub hold: f64,
    pub out: f64,
    pub rate: f64,
    pub mask: Option<Mask>,
}

impl Spec for Invert {
    const KEYS: &'static [&'static str] = &["every", "hold", "hue", "in", "lane", "mask", "min_db", "objects", "out",
        "rate", "times"];

    fn defaults() -> Value {
        json!({"hue": 0.0, "in": 0.05, "hold": 0.12, "out": 0.18, "rate": 3.0, "mask": null, "min_db": null, "every":
              1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.nums(&[("hue", In(-360.0, 360.0)), ("in", In(0.0, 10.0)), ("hold", In(0.0, 10.0)), ("out", In(0.0, 10.0)), ("rate", In(0.1, FLASH_RATE))])?;
        c.mask(false)?;
        c.hits(false)?;
        let n = |k: &str| c.get(k).as_f64().unwrap_or(0.0);
        let (fade, span) = (n("in") + n("out"), n("to") - n("from"));
        if !flashing(&c.out) && fade > span + 1e-9 {
            return Err(c.fail(format_args!("in + out ({} s) is longer than the window ({} s)", pyjson::g(fade), pyjson::g(span))));
        }
        Ok(())
    }

    fn settled(fx: &Fx, clock: &Clock) -> Result<()> {
        let Body::Invert(v) = &*fx.body else { return Ok(()) };
        if flashing(&fx.map) {
            return Ok(());
        }
        let (mut on, mut low) = (Vec::new(), true);
        for g in fx.f0..fx.f1 {
            let t = (g - clock.frame0) as f64 / clock.fps;
            let level = v.window(fx, t) * fx.share(t);
            if low && level > FLASH_LEVEL {
                on.push(t);
            }
            low = level <= FLASH_LEVEL;
        }
        let mut worst = (0, 0.0);
        for (i, t) in on.iter().enumerate() {
            let n = on[i..].iter().filter(|u| **u - t < 1.0).count();
            if n > worst.0 {
                worst = (n, *t);
            }
        }
        if worst.0 as f64 > FLASH_RATE {
            anyhow::bail!("fx {} (invert): it flashes {} times in the second from {:.2} s: at most {FLASH_RATE} big flashes a second (key \
                           `strength` slower)", fx.index, worst.0, worst.1);
        }
        Ok(())
    }
}

impl Plan for Invert {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let v = fx.share(t) * match cx.film(fx) {
            Film::Hits(kept) => kept.iter().filter(|h| t >= **h).map(|h| self.pulse(t - h)).fold(0.0, f64::max),
            _ => self.window(fx, t),
        };
        if v <= 1e-4 {
            return Ok(true);
        }
        let hue = (self.hue.abs() % 360.0 > 1e-6).then_some(self.hue as f32);
        out.push(Op::Invert(post::Invert { hue, v: v as f32, mask: region(cx, fx, self.mask, frame)? }));
        Ok(true)
    }

    fn prepare(&self, cx: &Setup, fx: &Fx) -> Result<Film> {
        if !flashing(&fx.map) {
            return Ok(Film::None);
        }
        let mut on: Vec<f64> = cx.on.to_vec();
        on.sort_by(f64::total_cmp);
        let mut kept: Vec<f64> = Vec::new();
        for h in on {
            if (kept.iter().filter(|k| h - **k < 1.0).count() as f64) < self.rate {
                kept.push(h);
            }
        }
        Ok(Film::Hits(kept))
    }
}

/// Big flashes a second a picture may make, and the level that counts as one.
const FLASH_RATE: f64 = 3.0;
const FLASH_LEVEL: f64 = 0.5;

/// Whether it flashes on hits.
fn flashing(m: &Map) -> bool {
    m.get("times").and_then(Value::as_array).is_some_and(|t| !t.is_empty()) || m.get("lane").is_some_and(|l| !l.is_null())
}

impl Invert {
    fn pulse(&self, age: f64) -> f64 {
        let rise = if self.rise > 0.0 { smooth(age / self.rise) } else { 1.0 };
        let a = age - self.rise - self.hold;
        rise * if a <= 0.0 { 1.0 } else if self.out > 0.0 { 1.0 - smooth(a / self.out) } else { 0.0 }
    }

    fn window(&self, fx: &Fx, t: f64) -> f64 {
        let rise = if self.rise > 0.0 { smooth((t - fx.from) / self.rise) } else { f64::from(t >= fx.from) };
        rise * if self.out > 0.0 { smooth((fx.to - t) / self.out) } else { f64::from(t < fx.to) }
    }
}
