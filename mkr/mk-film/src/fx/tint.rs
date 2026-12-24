//! The picture mapped through a gradient by its brightness: dark, a colour, light.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mkr_post::fx::{Op, tint as post};

use super::chk::{Chk};
use super::{FrameFx, Fx, Plan, Spec, f32s};
use super::parts::Rgb;

#[derive(Debug, Clone, Deserialize)]
pub struct Tint {
    pub dark: Rgb,
    pub color: Rgb,
    pub light: Rgb,
}

impl Spec for Tint {
    const KEYS: &'static [&'static str] = &["color", "dark", "light"];

    fn defaults() -> Value {
        json!({"color": "#46E07A", "dark": "#000000", "light": "#FFFFFF"})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.colour("color")?;
        c.colour("dark")?;
        c.colour("light")
    }
}

impl Plan for Tint {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let s = fx.share(cx.t(frame));
        if s > 0.0 {
            let s = [s as f32, (1.0 - s) as f32];
            out.push(Op::Tint(post::Tint { dark: f32s(self.dark), color: f32s(self.color), light: f32s(self.light), s }));
        }
        Ok(true)
    }
}
