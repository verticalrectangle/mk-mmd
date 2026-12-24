//! The figure divides like a cell, and each half again, on the hits.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mkr_post::fx::{Op, mitosis as post};

use super::chk::{Chk, In};
use super::collage::cutout;
use super::parts::{self, Fill, Rgb, Stand};
use super::{At, FrameFx, Fx, Plan, Spec, f32s};

#[derive(Debug, Clone, Deserialize)]
pub struct Mitosis {
    pub split: f64,
    pub max: usize,
    pub gap: f64,
    pub tilt: f64,
    pub fit: f64,
    pub body: f64,
    pub alpha: f64,
    pub wobble: f64,
    pub seed: u64,
    pub cytoplasm: Rgb,
    pub membrane: Rgb,
    /// A colour behind it, or "picture".
    pub back: Fill,
    #[serde(flatten)]
    pub stand: Stand,
}

impl Spec for Mitosis {
    const KEYS: &'static [&'static str] = &["alpha", "at", "back", "body", "cytoplasm", "every", "fit", "gap",
        "height", "lane", "max", "membrane", "min_db", "objects", "seed", "shot", "split", "tilt", "times", "wobble"];

    fn defaults() -> Value {
        json!({"split": 0.6, "max": 4, "gap": 0.06, "tilt": 10.0, "fit": 0.92, "body": 0.03, "cytoplasm": "rose",
              "membrane": "love", "alpha": 0.5, "back": "picture", "wobble": 0.12, "seed": 1, "min_db": null, "every":
              1, "shot": null, "at": null, "height": null})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.objects("the figure that divides, as object patterns (`name*`, `@collection`, `prop:key`), a list or one")?;
        c.num("split", In(0.1, 10.0))?;
        c.int("max", In(0.0, 6.0))?;
        c.nums(&[("gap", In(0.0, 2.0)), ("tilt", In(0.0, 45.0)), ("fit", In(0.1, 1.0)), ("body", In(0.002, 0.2)), ("alpha", In(0.0, 1.0)),
                 ("wobble", In(0.0, 0.5))])?;
        c.seed()?;
        c.colour("cytoplasm")?;
        c.colour("membrane")?;
        if *c.get("back") != json!("picture") {
            c.colour("back")?;
        }
        parts::placed(c)?;
        c.set("keys", Value::Null);
        c.set("pivot", "base");
        c.hits(false)
    }
}

impl Plan for Mitosis {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        if s <= 0.0 {
            return Ok(true);
        }
        let ground = if let Fill::Flat(c) = &self.back { Some(f32s(*c)) } else { None };
        out.push(Op::Mitosis(post::Mitosis {
            figure: cutout(cx, fx, &self.stand, frame, true)?,
            first: cx.figure(fx, 0, fx.f0)?,
            heal: ground.is_none() && fx.shot.is_none(),
            split: self.split,
            max: self.max,
            gap: self.gap,
            tilt: self.tilt,
            fit: self.fit,
            body: self.body,
            alpha: self.alpha,
            wobble: self.wobble,
            seed: self.seed,
            cytoplasm: f32s(self.cytoplasm),
            membrane: f32s(self.membrane),
            ground,
            t,
            s,
            hits: cx.on_frames(fx).to_vec(),
        }));
        Ok(true)
    }

    fn sources(&self, fx: &Fx, at: &At, out: &mut Vec<i64>) -> Result<()> {
        if at.frame != fx.f0 {
            out.push(fx.f0);
        }
        Ok(())
    }

    fn uses_figure(&self, _: &Fx) -> bool {
        true
    }
}
