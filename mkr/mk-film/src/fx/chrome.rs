//! The figure as polished metal: bands of light along its shape, sparkles, bubbles.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mkr_post::fx::{Op, chrome as post};

use super::chk::{Any, Chk, In};
use super::fields::region;
use super::parts::Mask;
use super::{FrameFx, Fx, Plan, Spec, gradmap, of_entry};

#[derive(Debug, Clone, Deserialize)]
pub struct Chrome {
    pub mask: Option<Mask>,
}

impl Spec for Chrome {
    const KEYS: &'static [&'static str] = &["bands", "bloom", "bubbles", "colors", "every", "iris", "lane", "mask",
        "min_db", "objects", "seed", "sheen", "sparkles", "speed", "times"];

    fn defaults() -> Value {
        json!({"mask": null, "sheen": 1.0, "iris": 0.6, "bands": 2.5, "colors": ["rose", "foam", "iris", "gold"],
              "bloom": 0.5, "sparkles": 8, "bubbles": 5, "speed": 0.1, "seed": 1, "min_db": null, "every": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.mask(false)?;
        c.nums(&[("sheen", In(0.0, 1.0)), ("iris", In(0.0, 1.0)), ("bands", In(0.0, 12.0))])?;
        let cs = gradmap::ramp(c.get("colors"), c.pal, &c.at("colors"), 1)?;
        c.set("colors", cs);
        c.num("bloom", In(0.0, 2.0))?;
        c.int("sparkles", In(0.0, 64.0))?;
        c.int("bubbles", In(0.0, 32.0))?;
        c.num("speed", Any)?;
        c.seed()?;
        c.hits(false)
    }
}

impl Plan for Chrome {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        if s <= 0.0 {
            return Ok(true);
        }
        let more = json!({"t": t, "s": s, "hits": cx.on_frames(fx), "mask": null});
        let mut op: post::Chrome = of_entry(fx, more)?;
        op.mask = region(cx, fx, self.mask, frame)?;
        out.push(Op::Chrome(op));
        Ok(true)
    }

    fn uses_figure(&self, _: &Fx) -> bool {
        self.mask.is_some()
    }
}
