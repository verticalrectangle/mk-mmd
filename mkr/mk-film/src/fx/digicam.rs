//! A compact digital camera of the early 2000s: noise, sharpening, JPEG blocks, a date stamp.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::Repr;
use mkr_post::fx::Op;

use super::chk::{Chk, Ge, In};
use super::{FrameFx, Fx, Plan, Spec, of_entry};

#[derive(Debug, Clone, Deserialize)]
pub struct Digicam {

}

impl Spec for Digicam {
    const KEYS: &'static [&'static str] = &["barrel", "color", "contrast", "corner", "date", "fringe", "halo", "hunt",
        "jpeg", "noise", "pixel", "seed", "sharpen", "size", "wb"];

    fn defaults() -> Value {
        json!({"noise": 0.05, "sharpen": 1.2, "halo": 2.0, "jpeg": 45, "pixel": 2.0, "fringe": 0.6, "barrel": 0.04,
              "wb": -0.3, "hunt": 0.25, "contrast": 1.2, "date": "'05 10 28", "corner": "bottom-right", "color":
              "#ff7a1a", "size": 0.045, "seed": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.nums(&[("noise", In(0.0, 1.0)), ("sharpen", In(0.0, 5.0)), ("halo", Ge(0.1))])?;
        c.int("jpeg", In(1.0, 100.0))?;
        c.nums(&[("pixel", In(1.0, 16.0)), ("fringe", In(0.0, 1.0)), ("barrel", In(-0.3, 0.3)), ("wb", In(-1.0, 1.0)), ("hunt", In(0.0, 1.0)),
                 ("contrast", In(0.0, 3.0))])?;
        let d = c.get("date");
        if d.is_null() || *d == json!(false) {
            c.set("date", Value::Null);
        } else if !d.as_str().is_some_and(|d| !d.trim().is_empty() && d.len() <= 16 && d.chars().all(|ch| STAMP.contains(ch))) {
            return Err(c.fail(format_args!("date = {}: expected a short stamp of digits and \"-'/.: \" (\"'05 10 28\", \"2005/10/28\") or false", d.repr())));
        }
        c.one_of("corner", CORNERS)?;
        c.colour("color")?;
        c.num("size", In(0.005, 0.3))?;
        c.seed()
    }
}

impl Plan for Digicam {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        if s > 0.0 {
            out.push(Op::Digicam(of_entry(fx, json!({"frame": frame, "t": t, "px": cx.px, "s": s}))?));
        }
        Ok(true)
    }


}

/// The characters a date stamp's segments draw.
const STAMP: &str = "0123456789-'/.: ";
pub const CORNERS: &[&str] = &["bottom-right", "bottom-left", "top-left", "top-right"];
