//! Discs of light out of focus drifting over the picture, swelling on the hits.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::Repr;
use mkr_post::fx::{Op, bokeh as post};

use super::chk::{self, Chk, In, num};
use super::{FrameFx, Fx, Plan, Spec, Mask};
use super::fields::region;
use super::parts::Rgb;

#[derive(Debug, Clone, Deserialize)]
pub struct Bokeh {
    pub count: usize,
    /// The smallest and the largest radius, short sides.
    pub size: [f64; 2],
    pub colors: Vec<Rgb>,
    pub speed: f64,
    pub angle: f64,
    pub wander: f64,
    pub twinkle: f64,
    pub rate: f64,
    pub soft: f64,
    pub rim: f64,
    pub front: f64,
    pub pulse: f64,
    pub decay: f64,
    pub blend: String,
    pub seed: u64,
    pub mask: Option<Mask>,
}

impl Spec for Bokeh {
    const KEYS: &'static [&'static str] = &["angle", "blend", "colors", "count", "decay", "every", "front", "lane",
        "mask", "min_db", "objects", "pulse", "rate", "rim", "seed", "size", "soft", "speed", "times", "twinkle",
        "wander"];

    fn defaults() -> Value {
        json!({"count": 40, "size": [0.015, 0.07], "colors": ["gold", "rose", "foam"], "speed": 0.02, "angle": 90.0,
              "wander": 0.5, "twinkle": 0.5, "rate": 0.5, "soft": 0.25, "rim": 0.35, "front": 0.15, "pulse": 0.5,
              "decay": 0.3, "blend": "screen", "seed": 1, "mask": null, "min_db": null, "every": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.int("count", In(0.0, 400.0))?;
        let v = c.get("size").clone();
        let (what, lim) = (c.at("size"), In(0.002, 0.5));
        let [lo, hi] = match v.as_array().map(Vec::as_slice) {
            _ if chk::is_num(&v) => [num(&v, &what, lim)?; 2],
            Some([a, b]) => [num(a, &what, lim)?, num(b, &what, lim)?],
            _ => return Err(c.fail(format_args!("size = {}: a radius in short sides, or [smallest, largest]", v.repr()))),
        };
        if hi < lo {
            return Err(c.fail(format_args!("size = {}: the smallest radius first", v.repr())));
        }
        c.set("size", json!([lo, hi]));
        let v = c.get("colors");
        if !v.is_string() && !v.as_array().is_some_and(|a| !a.is_empty()) {
            return Err(c.fail(format_args!("colors = {}: a colour or a list of them", v.repr())));
        }
        c.colours("colors")?;
        c.nums(&[("speed", In(0.0, 4.0)), ("angle", In(-3600.0, 3600.0)), ("wander", In(0.0, 1.0)), ("twinkle", In(0.0, 1.0)), ("soft", In(0.0, 1.0)),
                 ("rim", In(0.0, 2.0)), ("front", In(0.0, 1.0)), ("pulse", In(0.0, 4.0)), ("rate", In(0.0, 12.0)), ("decay", In(0.01, 10.0))])?;
        c.seed()?;
        c.one_of("blend", &["screen", "add"])?;
        c.hits(false)?;
        c.mask(false)
    }
}

impl Plan for Bokeh {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.level(t).max(0.0);
        if s <= 0.0 || self.count == 0 {
            return Ok(true);
        }
        out.push(Op::Bokeh(post::Bokeh {
            index: fx.index as u64,
            count: self.count,
            size: self.size,
            colors: self.colors.iter().map(|c| c.map(|v| v as f32)).collect(),
            speed: self.speed,
            angle: self.angle,
            wander: self.wander,
            twinkle: self.twinkle,
            rate: self.rate,
            soft: self.soft,
            rim: self.rim,
            front: self.front,
            pulse: self.pulse,
            decay: self.decay,
            blend: self.blend.clone(),
            seed: self.seed,
            t,
            s,
            hits: cx.on_frames(fx).to_vec(),
            mask: region(cx, fx, self.mask, frame)?,
        }));
        Ok(true)
    }
}
