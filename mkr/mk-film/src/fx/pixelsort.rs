//! The runs of bright pixels sorted along the rows or the columns.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson;
use mkr_post::fx::{Op, pixelsort as post};

use super::chk::{Chk, Ge, In};
use super::zoom::punch;
use super::{FrameFx, Fx, Plan, Spec, Mask};

#[derive(Debug, Clone, Deserialize)]
pub struct Pixelsort {
    pub by: String,
    pub lo: f64,
    pub hi: f64,
    pub axis: String,
    pub reverse: bool,
    pub decay: f64,
    pub mask: Option<Mask>,
}

impl Spec for Pixelsort {
    const KEYS: &'static [&'static str] = &["axis", "by", "decay", "every", "hi", "lane", "lo", "mask", "min_db",
        "objects", "reverse", "times"];

    fn defaults() -> Value {
        json!({"by": "luma", "lo": 0.25, "hi": 0.8, "axis": "x", "reverse": false, "mask": null, "decay": 0.12,
              "min_db": null, "every": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.one_of("by", BY)?;
        let lo = c.num("lo", In(0.0, 1.0))?;
        let hi = c.num("hi", In(0.0, 1.0))?;
        if hi <= lo {
            return Err(c.fail(format_args!("lo ({}) .. hi ({}) holds nothing: hi must be above lo", pyjson::g(lo), pyjson::g(hi))));
        }
        if !matches!(c.str("axis"), "x" | "y") {
            return Err(c.fail(format_args!("axis {} is none of x, y (x sorts along the rows)", c.repr("axis"))));
        }
        c.flag("reverse", "")?;
        c.mask(false)?;
        c.num("decay", Ge(0.001))?;
        c.hits(false)
    }
}

/// What it sorts by, as mkr-post numbers them.
const BY: &[&str] = &["luma", "hue", "sat"];

impl Plan for Pixelsort {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let times = cx.on_frames(fx);
        let always = times.is_empty() && fx.map.get("lane").is_none_or(Value::is_null);
        let s = (fx.level(t) * if always { 1.0 } else { punch(t, times, 0.0, self.decay) }).clamp(0.0, 1.0);
        if s <= 0.001 {
            return Ok(true);
        }
        let [w, h] = cx.size;
        let along = usize::from(self.axis == "y");
        if cx.size[along] > LINE {
            return Ok(false);
        }
        // a key and a pixel's place share 62 bits, twice over
        let place = u64::BITS - (u64::from(w) * u64::from(h)).leading_zeros();
        let bits = (62 - 2 * place.max(1)).min(16);
        out.push(Op::Pixelsort(post::Pixelsort {
            axis: along as u32,
            by: BY.iter().position(|b| *b == self.by).unwrap_or(0) as u32,
            reverse: self.reverse,
            top: (1 << bits) - 1,
            tail: w - w % LANES,
            lo: self.lo as f32,
            hi: self.hi as f32,
            mask: match self.mask {
                None => None,
                Some(m) => Some(post::Mask { figure: cx.figure(fx, 0, frame)?, inside: m == Mask::Figure }),
            },
            mix: (s < 1.0).then_some(s),
        }));
        Ok(true)
    }


}

/// The longest line mkr-post sorts, px, and how many of a row's pixels it takes at once.
const LINE: u32 = 4096;
const LANES: u32 = 8;
