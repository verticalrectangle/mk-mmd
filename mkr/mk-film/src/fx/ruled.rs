//! The paper of a drawing as a ruled notebook page.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mkr_post::fx::{Op, ruled as post};

use super::chk::{Chk, In};
use super::{FrameFx, Fx, Plan, Spec, f32s};
use super::parts::Rgb;

#[derive(Debug, Clone, Deserialize)]
pub struct Ruled {
    pub paper: Rgb,
    pub color: Rgb,
    pub rule: Rgb,
    pub margin: Rgb,
    pub spacing: f64,
    pub top: f64,
    pub left: f64,
    pub width: f64,
    pub seed: u32,
}

impl Spec for Ruled {
    const KEYS: &'static [&'static str] = &["color", "left", "margin", "paper", "rule", "seed", "spacing", "top",
        "width"];

    fn defaults() -> Value {
        json!({"paper": "#ffffff", "color": "#f3efe4", "rule": "#9fb9d8", "margin": "#d8726c", "spacing": 62.0, "top":
              0.09, "left": 0.13, "width": 2.4, "seed": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        for k in ["paper", "color", "rule", "margin"] {
            c.colour(k)?;
        }
        c.nums(&[("spacing", In(4.0, 1080.0)), ("top", In(0.0, 1.0)), ("left", In(-1.0, 1.0)), ("width", In(0.5, 32.0))])?;
        c.int("seed", In(0.0, f64::from(i32::MAX))).map(drop)
    }
}

impl Plan for Ruled {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let s = fx.share(cx.t(frame));
        if s > 0.0 {
            let [w, h] = cx.wh();
            out.push(Op::Ruled(post::Ruled {
                mix: s as f32,
                paper: f32s(self.paper),
                color: f32s(self.color),
                rule: f32s(self.rule),
                margin: f32s(self.margin),
                spacing: (self.spacing * cx.px) as f32,
                top: (self.top * h) as f32,
                left: (self.left * w) as f32,
                width: (self.width * cx.px) as f32,
                seed: self.seed,
            }));
        }
        Ok(true)
    }
}
