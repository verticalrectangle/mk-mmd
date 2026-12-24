//! On each hit a ring runs out from a point, bending the picture as a pressure wave would, its front lit.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mkr_post::fx::{Op, shock as post};

use super::chk::{Chk, Ge};
use super::{FrameFx, Fx, Plan, Spec, Point, f32s};
use super::parts::{Center, Rgb};

#[derive(Debug, Clone, Deserialize)]
pub struct Shock {
    pub center: Center,
    pub speed: f64,
    pub width: f64,
    pub amount: f64,
    pub life: f64,
    pub color: Rgb,
    pub glow: f64,
}

impl Spec for Shock {
    const KEYS: &'static [&'static str] = &["amount", "center", "color", "every", "glow", "lane", "life", "min_db",
        "speed", "times", "width"];

    fn defaults() -> Value {
        json!({"center": [0.5, 0.5], "speed": 1.6, "width": 0.035, "amount": 0.012, "life": 0.55, "color": "text",
              "glow": 0.6, "min_db": null, "every": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.hits(true)?;
        c.center("center")?;
        c.nums(&[("speed", Ge(1e-6)), ("width", Ge(1e-6)), ("amount", Ge(0.0)), ("life", Ge(1e-4)), ("glow", Ge(0.0))])?;
        c.colour("color")
    }
}

impl Plan for Shock {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let (t, h) = (cx.t(frame), f64::from(cx.size[1]));
        let s = fx.level(t);
        let amount = self.amount * h;
        let live = cx.times(fx).iter().map(|th| t - th).filter(|a| (0.0..self.life).contains(a));
        let waves: Vec<[f32; 3]> = live
            .map(|a| {
                let k = s * (1.0 - a / self.life).powi(2);
                [(self.speed * a * h) as f32, (amount * k * 2.33) as f32, k as f32]
            })
            .collect();
        let c = cx.at(fx, &self.center, frame)?.0;
        if !waves.is_empty() {
            out.push(Op::Shock(post::Shock {
                c: c.map(|v| v as f32),
                width: (self.width * h) as f32,
                rim: RIM,
                waves,
                glow: self.glow as f32,
                colour: f32s(self.color),
            }));
        }
        Ok(true)
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(Point::of("", &self.center));
    }
}

/// The lit front of a ring, as a share of its width.
const RIM: f32 = 0.6;
