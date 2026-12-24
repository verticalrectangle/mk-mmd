//! Sheets of fog drifting over the picture, thicker toward the ground, thin before the figure.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::Repr;
use mkr_post::fx::{Op, fog as post};

use super::chk::{Chk, In};
use super::{FrameFx, Fx, Plan, Spec, Mask};
use super::fields::region;
use super::parts::Rgb;

#[derive(Debug, Clone, Deserialize)]
pub struct Fog {
    pub colors: Vec<Rgb>,
    pub density: f64,
    pub scale: f64,
    pub speed: f64,
    pub angle: f64,
    pub layers: u32,
    pub detail: u32,
    pub floor: f64,
    pub veil: f64,
    pub blend: String,
    pub seed: i64,
    pub mask: Option<Mask>,
}

impl Spec for Fog {
    const KEYS: &'static [&'static str] = &["angle", "blend", "colors", "density", "detail", "floor", "layers",
        "mask", "objects", "scale", "seed", "speed", "veil"];

    fn defaults() -> Value {
        json!({"colors": ["rose"], "density": 0.5, "scale": 0.6, "speed": 0.03, "angle": 0.0, "layers": 2, "detail":
              3, "floor": 0.0, "veil": 0.35, "blend": "over", "seed": 1, "mask": null})
    }

    fn check(c: &mut Chk) -> Result<()> {
        let v = c.get("colors");
        if !v.is_string() && !v.as_array().is_some_and(|a| (1..=4).contains(&a.len())) {
            return Err(c.fail(format_args!("colors = {}: one to four colours, the thin fog's first", v.repr())));
        }
        c.colours("colors")?;
        c.nums(&[("density", In(0.0, 1.0)), ("scale", In(0.05, 8.0)), ("speed", In(0.0, 4.0)), ("angle", In(-3600.0, 3600.0))])?;
        c.int("layers", In(1.0, 4.0))?;
        c.int("detail", In(1.0, 5.0))?;
        c.nums(&[("floor", In(0.0, 1.0)), ("veil", In(0.0, 1.0))])?;
        c.seed()?;
        c.one_of("blend", &["over", "screen"])?;
        c.mask(false)
    }
}

impl Plan for Fog {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        if s <= 0.0 || self.density <= 0.0 {
            return Ok(true);
        }
        out.push(Op::Fog(post::Fog {
            colors: self.colors.iter().map(|c| c.map(|v| v as f32)).collect(),
            density: self.density,
            scale: self.scale,
            speed: self.speed,
            angle: self.angle,
            layers: self.layers,
            detail: self.detail,
            floor: self.floor,
            veil: self.veil,
            blend: self.blend.clone(),
            seed: self.seed,
            t,
            s,
            mask: region(cx, fx, self.mask, frame)?,
        }));
        Ok(true)
    }
}
