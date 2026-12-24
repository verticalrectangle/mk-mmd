//! A punch: on each hit the picture jumps in about a point and eases back.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mkr_post::fx::{Op, warp as post};

use super::chk::{Chk, Ge, In};
use super::{FrameFx, Fx, Plan, Spec, Point};
use super::parts::Center;

#[derive(Debug, Clone, Deserialize)]
pub struct Zoom {
    pub center: Center,
    pub amount: f64,
    pub attack: f64,
    pub decay: f64,
}

impl Spec for Zoom {
    const KEYS: &'static [&'static str] = &["amount", "attack", "center", "decay", "every", "lane", "min_db", "times"
        ];

    fn defaults() -> Value {
        json!({"center": [0.5, 0.5], "amount": 0.06, "attack": 0.02, "decay": 0.16, "min_db": null, "every": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.hits(true)?;
        c.center("center")?;
        c.nums(&[("amount", In(-0.5, 1.0)), ("attack", Ge(0.0)), ("decay", Ge(1e-4))])
    }
}

impl Plan for Zoom {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let z = 1.0 + self.amount * (punch(t, cx.times(fx), self.attack, self.decay) * fx.level(t));
        let c = cx.at(fx, &self.center, frame)?.0;
        if (z - 1.0).abs() >= 1e-6 {
            let m = [1.0 / z, 0.0, c[0] * (1.0 - 1.0 / z), 0.0, 1.0 / z, c[1] * (1.0 - 1.0 / z)];
            out.push(Op::Warp(post::Warp { m: m.map(|v| v as f32), border: 2, cval: [0.0; 3] }));
        }
        Ok(true)
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(Point::of("", &self.center));
    }
}

/// 0..1 at clip second `t`: each hit rises over `attack` and dies away over `decay`; the strongest counts.
pub fn punch(t: f64, times: &[f64], attack: f64, decay: f64) -> f64 {
    times.iter().map(|h| t - h).filter(|a| *a >= 0.0).fold(0.0, |best: f64, a| {
        let rise = if attack > 0.0 { (a / attack).clamp(0.0, 1.0) } else { 1.0 };
        best.max((1.0 - (1.0 - rise) * (1.0 - rise)) * (-(a - attack).max(0.0) / decay).exp())
    })
}
