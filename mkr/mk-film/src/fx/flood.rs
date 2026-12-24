//! A colour blooming from a point on each hit until it fills the frame, and running back.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::tween::{Ease, clamp01};
use mkr_post::fx::{Op, flood as post};

use super::chk::{Chk, Ge, In};
use super::{FrameFx, Fx, Plan, Spec, Mask, Point, f32s};
use super::fields::{self, call};
use super::parts::{Center, Rgb, pick};

#[derive(Debug, Clone, Deserialize)]
pub struct Flood {
    pub color: Vec<Rgb>,
    pub center: Center,
    pub grow: f64,
    pub hold: f64,
    pub recede: f64,
    pub fade: f64,
    pub soft: f64,
    pub wobble: f64,
    pub seed: i64,
    pub mask: Option<Mask>,
    pub key: Option<fields::Key>,
}

impl Spec for Flood {
    const KEYS: &'static [&'static str] = &["center", "color", "every", "fade", "grow", "hold", "key", "lane", "mask",
        "min_db", "objects", "recede", "seed", "soft", "times", "wobble"];

    fn defaults() -> Value {
        json!({"color": "love", "center": [0.5, 0.5], "grow": 0.8, "hold": 0.4, "recede": 0.6, "fade": 0.0, "soft":
              24.0, "wobble": 0.5, "seed": 1, "mask": null, "key": null, "min_db": null, "every": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.colours("color")?;
        c.center("center")?;
        c.hits(true)?;
        c.nums(&[("grow", Ge(0.0)), ("hold", Ge(0.0)), ("recede", Ge(0.0)), ("fade", Ge(0.0))])?;
        if c.get("grow").as_f64() == Some(0.0) {
            return Err(c.fail("grow = 0: the seconds the colour takes to fill the frame, more than 0"));
        }
        c.nums(&[("soft", In(0.0, 400.0)), ("wobble", In(0.0, 1.0))])?;
        c.seed()?;
        c.mask(false)?;
        fields::key(c)
    }
}

impl Plan for Flood {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let drops: Vec<post::Drop> = cx.on_frames(fx).iter().enumerate().filter_map(|(k, h)| self.drop(k as i64, t - h)).collect();
        let s = fx.share(t);
        if drops.is_empty() || s <= 0.0 {
            return Ok(true);
        }
        let unit = f64::from(cx.size[0].min(cx.size[1]));
        let soft = (self.soft * unit / 1080.0).max(1.0);
        let op = Op::Flood(post::Flood {
            center: f32s(cx.at(fx, &self.center, frame)?.0),
            unit: unit as f32,
            wobble: self.wobble as f32,
            wob2: (2.0 * self.wobble) as f32,
            soft: f32s([soft, 3.0 * soft, 0.8 * soft, 1.4 * soft]),
            drops,
            strength: s as f32,
            mask: fields::region(cx, fx, self.mask, frame)?,
        });
        fields::keyed(cx, fx, self.key.as_ref(), out, |out| {
            out.push(op);
            Ok(())
        })?;
        Ok(true)
    }
    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(Point::of("", &self.center));
    }
}

/// How much slower a flood fills the frame's last part.
const FILL_EASE: f64 = 1.6;

impl Flood {
    /// The drop of hit `k`, `age` seconds after it: the share of the frame it covers and how opaque it is.
    fn drop(&self, k: i64, age: f64) -> Option<post::Drop> {
        if age < 0.0 {
            return None;
        }
        let mut share = 1.0 - (1.0 - (age / self.grow).min(1.0)).powf(FILL_EASE);
        let mut alpha = 1.0;
        let b = age - self.grow - self.hold;
        if b > 0.0 {
            if self.recede > 0.0 {
                share *= 1.0 - Ease::InOut.at(b / self.recede);
            }
            if self.fade > 0.0 {
                alpha = 1.0 - clamp01(b / self.fade);
            }
        }
        let seed = self.seed * 1009 + 31 * k + 17;
        let calls = [call(0.0, seed), call(0.0, seed + 1), call(0.0, seed + 2)];
        (share > 0.0 && alpha > 0.0).then(|| post::Drop { share: share as f32, alpha: alpha as f32, color: f32s(*pick(&self.color, k)), calls })
    }
}
