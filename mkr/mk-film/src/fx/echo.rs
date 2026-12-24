//! Copies of the frames before, fading: a figure leaves echoes.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::tween;
use mkr_post::fx::{Op, echo as post};

use super::chk::{Chk, Ge, In};
use super::{FrameFx, Fx, Plan, Spec, At, f32s};
use super::parts::Rgb;

#[derive(Debug, Clone, Deserialize)]
pub struct Echo {
    pub count: i64,
    pub every: i64,
    pub fade: f64,
    pub blend: String,
    pub tint: Option<Rgb>,
}

impl Spec for Echo {
    const KEYS: &'static [&'static str] = &["blend", "count", "every", "fade", "tint"];

    fn defaults() -> Value {
        json!({"count": 4, "every": 3, "fade": 0.55, "blend": "lighten", "tint": null})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.int("count", Ge(1.0))?;
        c.int("every", Ge(1.0))?;
        c.num("fade", In(0.0, 1.0))?;
        c.one_of("blend", &["lighten", "darken"])?;
        c.colour_opt("tint")
    }
}

impl Plan for Echo {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let mut a = self.fade * fx.level(cx.t(frame));
        let mut copies = Vec::with_capacity(self.count as usize);
        for j in 1..=self.count {
            let g = frame - j * self.every;
            if g < cx.frame0 {
                break;
            }
            if a > 0.0 && let Some(p) = cx.frame(g) {
                copies.push((p, a as f32));
            }
            a = self.fade * fx.level(cx.t(frame)) * tween::pow(self.fade, j as f64);
        }
        if !copies.is_empty() {
            out.push(Op::Echo(post::Echo { copies, lighten: self.blend == "lighten", tint: self.tint.map(f32s) }));
        }
        Ok(true)
    }

    fn sources(&self, _: &Fx, at: &At, out: &mut Vec<i64>) -> Result<()> {
        out.extend((1..=self.count).map(|j| at.frame - j * self.every));
        Ok(())
    }
}
