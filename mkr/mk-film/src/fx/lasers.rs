//! Fans of laser beams sweeping over the picture, opening on the hits.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::Repr;
use mkr_post::fx::{Op, lasers as post};

use super::chk::{self, Chk, Ge, In};
use super::{FrameFx, Fx, Plan, Spec, Center, Mask, Point};
use super::fields::region;
use super::lanes;
use super::parts::Rgb;

#[derive(Debug, Clone, Deserialize)]
pub struct Lasers {
    /// Where each fan starts.
    pub origin: Vec<Center>,
    pub count: usize,
    pub spread: f64,
    pub aim: f64,
    pub sweep: f64,
    pub fan: f64,
    pub rate: f64,
    pub colors: Vec<Rgb>,
    pub by: String,
    pub width: f64,
    pub glow: f64,
    pub haze: f64,
    pub length: f64,
    pub fade: f64,
    pub pulse: f64,
    pub snap: f64,
    pub decay: f64,
    pub mirror: bool,
    pub blend: String,
    pub seed: i64,
    pub mask: Option<Mask>,
}

impl Spec for Lasers {
    const KEYS: &'static [&'static str] = &["aim", "blend", "by", "colors", "count", "decay", "every", "fade", "fan",
        "glow", "haze", "lane", "length", "mask", "min_db", "mirror", "objects", "origin", "pulse", "rate", "seed",
        "snap", "spread", "sweep", "times", "width"];

    fn defaults() -> Value {
        json!({"origin": [0.5, 1.0], "count": 7, "spread": 50.0, "aim": 90.0, "sweep": 30.0, "fan": 0.5, "rate": 0.25,
              "colors": ["love", "foam"], "by": "fan", "width": 2.5, "glow": 0.6, "haze": 0.35, "length": 4.0, "fade":
              0.35, "pulse": 0.4, "snap": 0.18, "decay": 0.35, "mirror": true, "blend": "add", "mask": null, "seed":
              1, "min_db": null, "every": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        let v = c.get("origin");
        let one = std::slice::from_ref(v);
        let list = v.as_array().filter(|a| !a.is_empty() && a.iter().all(|o| o.is_object() || o.is_array())).map_or(one, Vec::as_slice);
        if list.len() > MAX_FANS {
            return Err(c.fail(format_args!("origin = {}: expected [x, y] of the frame, {{point = \"<expression>\"}}, or a list of 1 to {MAX_FANS} \
                                            of them", v.repr())));
        }
        let origin = list.iter().map(|o| chk::center(o, &c.at("origin"))).collect::<Result<Vec<_>>>()?;
        c.set("origin", origin);
        c.int("count", In(1.0, 64.0))?;
        c.nums(&[("spread", In(0.0, 360.0)), ("aim", In(-360.0, 360.0)), ("sweep", In(0.0, 180.0)), ("fan", In(0.0, 1.0)), ("rate", In(0.0, 20.0))])?;
        c.colours("colors")?;
        if !matches!(c.str("by"), "fan" | "beam") {
            return Err(c.fail(format_args!("by {} is none of fan, beam (a colour per fan or per beam)", c.repr("by"))));
        }
        c.nums(&[("width", In(0.2, 40.0)), ("glow", In(0.0, 4.0)), ("haze", In(0.0, 2.0)), ("length", In(0.01, 20.0)), ("fade", In(0.0, 1.0)),
                 ("pulse", In(0.0, 1.0)), ("snap", In(0.0, 2.0)), ("decay", Ge(0.001))])?;
        c.flag("mirror", "")?;
        c.one_of("blend", &["add", "screen"])?;
        c.seed()?;
        c.mask(false)?;
        c.hits(false)
    }
}

impl Plan for Lasers {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        if s <= 0.0 {
            return Ok(true);
        }
        let mut points = 0..;
        let at = self.origin.iter().map(|o| match o {
            Center::Frame { at } => Ok(cx.place(*at)),
            Center::Point { .. } => cx.point(fx, points.next().unwrap_or(0), frame).map(|p| p.0),
        });
        out.push(Op::Lasers(post::Lasers {
            from: fx.from,
            count: self.count,
            spread: self.spread,
            aim: self.aim,
            sweep: self.sweep,
            fan: self.fan,
            rate: self.rate,
            colors: self.colors.iter().map(|c| c.map(|v| v as f32)).collect(),
            by: self.by.clone(),
            width: self.width,
            glow: self.glow,
            haze: self.haze,
            length: self.length,
            fade: self.fade,
            pulse: self.pulse,
            snap: self.snap,
            decay: self.decay,
            mirror: self.mirror,
            blend: self.blend.clone(),
            seed: self.seed,
            at: at.collect::<Result<_>>()?,
            t,
            s,
            hits: lanes::pace(cx.on_frames(fx), PACE),
            mask: region(cx, fx, self.mask, frame)?,
        }));
        Ok(true)
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(self.origin.iter().enumerate().filter_map(|(j, o)| Point::of(&format!("o{j}"), o)));
    }
}

const MAX_FANS: usize = 16;
/// The fans turn at most this often, seconds.
const PACE: f64 = 1.0 / 3.0;
