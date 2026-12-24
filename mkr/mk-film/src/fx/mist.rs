//! A bloom and a diffusion filter: the picture's highlights glow past their edges.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mkr_post::fx::{Op, mist as post};

use super::chk::{Chk, In};
use super::{FrameFx, Fx, Plan, Spec, Mask, f32s};
use super::fields::region;
use super::parts::Rgb;
use super::run::round;

#[derive(Debug, Clone, Deserialize)]
pub struct Mist {
    pub radius: f64,
    pub threshold: f64,
    pub knee: f64,
    pub tint: Option<Rgb>,
    pub diffuse: f64,
    pub blend: String,
    pub mask: Option<Mask>,
}

impl Spec for Mist {
    const KEYS: &'static [&'static str] = &["blend", "diffuse", "knee", "mask", "objects", "radius", "threshold",
        "tint"];

    fn defaults() -> Value {
        json!({"radius": 0.03, "threshold": 0.7, "knee": 0.15, "tint": null, "diffuse": 0.0, "blend": "screen",
              "mask": null})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.nums(&[("radius", In(0.002, 0.5)), ("threshold", In(0.0, 1.0)), ("knee", In(0.0, 1.0)), ("diffuse", In(0.0, 1.0))])?;
        c.colour_opt("tint")?;
        c.one_of("blend", &["screen", "add"])?;
        c.mask(false)
    }
}

impl Plan for Mist {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let s = fx.level(cx.t(frame)).max(0.0);
        if s <= 0.0 {
            return Ok(true);
        }
        let radius = self.radius * f64::from(cx.size[0].min(cx.size[1]));
        let [near, far, wide] = BLOOM;
        let diffuse = || post::Diffuse { blur: blurred(cx.size, 0.5 * radius), mix: (DIFFUSE * self.diffuse * s.min(1.0)) as f32 };
        out.push(Op::Mist(post::Mist {
            threshold: self.threshold as f32,
            knee: (self.knee > 0.0).then(|| f32s([self.knee, 4.0 * self.knee])),
            k: f32s([GLOW, 1e-4, near, far]),
            blurs: [blurred(cx.size, radius), blurred(cx.size, wide * radius)],
            s: s as f32,
            tint: self.tint.map(f32s),
            diffuse: (self.diffuse > 0.0).then(diffuse),
            screen: self.blend == "screen",
            mask: region(cx, fx, self.mask, frame)?,
        }));
        Ok(true)
    }
}

/// A blur is drawn on the picture shrunk to where its Gaussian is this many px wide.
const BLUR_PX: f64 = 4.0;
const GLOW: f64 = 2.0;
/// The near and the far light's shares, and how much wider the far one is.
const BLOOM: [f64; 3] = [0.6, 0.4, 2.5];
const DIFFUSE: f64 = 0.6;

/// How a picture of `size` is blurred by `sigma` px: shrunk by area first where the blur is wide.
fn blurred(size: [u32; 2], sigma: f64) -> post::Blur {
    let k = sigma / BLUR_PX;
    if k <= 1.0 {
        return post::Blur { sigma: sigma.max(0.3), small: None };
    }
    post::Blur { sigma: BLUR_PX, small: Some(size.map(|n| round(f64::from(n) / k).max(1) as u32)) }
}
