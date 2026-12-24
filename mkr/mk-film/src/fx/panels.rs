//! The frame cut into slanted panels, the figure in each a little later than in the one before.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mkr_post::fx::{Op, collage as post};

use super::chk::{Chk, Ge, In};
use super::collage::{back, cutout, dress, dyed};
use super::{At, FrameFx, Fx, Plan, Spec, parts};

#[derive(Debug, Clone, Deserialize)]
pub struct Panels {
    pub count: i64,
    pub slant: f64,
    pub size: f64,
    pub delay: i64,
    #[serde(flatten)]
    pub figure: parts::Figure,
}

impl Spec for Panels {
    const KEYS: &'static [&'static str] = &["at", "back", "count", "delay", "edge", "every", "fill", "height", "inks",
        "keys", "lane", "min_db", "objects", "offset", "pivot", "shadow", "shot", "size", "slant", "times"];

    fn defaults() -> Value {
        json!({"back": "base", "fill": "picture", "edge": null, "shadow": null, "keys": null, "pivot": "base", "inks":
              null, "offset": [4.0, -3.0], "min_db": null, "every": 1, "shot": null, "at": null, "height": null,
              "count": 3, "slant": 12.0, "size": 1.0, "delay": 0})
    }

    fn check(c: &mut Chk) -> Result<()> {
        parts::figure(c)?;
        c.int("count", In(2.0, 12.0))?;
        c.nums(&[("slant", In(-45.0, 45.0)), ("size", Ge(0.001))])?;
        c.int("delay", Ge(0.0)).map(drop)
    }
}

impl Plan for Panels {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let k = cx.step(fx, frame);
        let f = &self.figure;
        let s = fx.share(cx.t(frame));
        if s > 0.0 {
            let late = |j: i64| {
                let g = frame - j * self.delay;
                (g >= cx.frame0).then(|| cutout(cx, fx, &f.stand, g, true)).transpose()
            };
            out.push(Op::Panels(post::Panels {
                figures: (0..self.count).map(late).collect::<Result<_>>()?,
                slant: self.slant,
                size: self.size,
                backs: (0..self.count).map(|j| back(cx, fx, f, frame, k + j)).collect(),
                fills: (0..self.count).map(|j| dyed(cx, f, k + j)).collect(),
                dress: dress(cx, f),
                s,
            }));
        }
        Ok(true)
    }

    fn sources(&self, _: &Fx, at: &At, out: &mut Vec<i64>) -> Result<()> {
        if self.delay > 0 {
            out.extend((1..self.count).map(|j| at.frame - j * self.delay));
        }
        Ok(())
    }

    fn uses_figure(&self, _: &Fx) -> bool {
        true
    }

    fn found_pivot(&self) -> bool {
        self.figure.stand.found_pivot()
    }
}
