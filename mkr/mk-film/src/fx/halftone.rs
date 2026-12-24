//! Comic print: the shadows screened with Ben-Day dots, the colour plates printed out of register.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mkr_post::fx::{Op, halftone as post};

use super::chk::{Any, Chk, Ge, In};
use super::{FrameFx, Fx, Plan, Spec, f32s};
use super::parts::Rgb;

#[derive(Debug, Clone, Deserialize)]
pub struct Halftone {
    pub cell: f64,
    pub angle: f64,
    pub level: f64,
    pub ink: Rgb,
    pub lift: f64,
    pub offset: [f64; 2],
}

impl Spec for Halftone {
    const KEYS: &'static [&'static str] = &["angle", "cell", "ink", "level", "lift", "offset"];

    fn defaults() -> Value {
        json!({"cell": 9.0, "angle": 45.0, "level": 0.5, "ink": "#000000", "lift": 0.35, "offset": [3.0, 2.0]})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.nums(&[("cell", Ge(2.0)), ("angle", Any), ("level", In(0.01, 1.0)), ("lift", In(0.0, 1.0))])?;
        c.pair("offset")?;
        c.colour("ink")
    }
}

impl Plan for Halftone {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let s = fx.share(cx.t(frame));
        if s <= 0.0 {
            return Ok(true);
        }
        let (cell, a) = (self.cell * cx.px, self.angle.to_radians());
        let offset = self.offset.map(|v| v * cx.px);
        out.push(Op::Halftone(post::Halftone {
            k: [self.level, a.cos(), a.sin(), cell, DOT * cell, self.lift].map(|v| v as f32),
            ink: f32s(self.ink),
            offset: (offset != [0.0; 2]).then_some(offset),
            s: [s as f32, (1.0 - s) as f32],
        }));
        Ok(true)
    }
}

/// A dot's radius at full darkness, in cells: the dots merge into solid ink.
const DOT: f64 = 0.72;
