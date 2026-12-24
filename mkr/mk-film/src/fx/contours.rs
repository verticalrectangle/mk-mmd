//! Bands of colour travelling out from a figure's outline, one on each hit.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::Repr;
use mk_base::rng::Rng;
use mkr_post::fx::{Op, contours as post};

use super::chk::{self, Chk, In};
use super::{FrameFx, Fx, Plan, Spec, f32s};
use super::parts::{Rgb, keyed};

#[derive(Debug, Clone, Deserialize)]
pub struct Contours {
    pub ink: Option<Ink>,
    pub colors: Vec<Rgb>,
    pub width: f64,
    pub accents: Vec<f64>,
    pub accent: f64,
    pub speed: Vec<[f64; 2]>,
    pub reach: f64,
    pub shiver: Vec<[f64; 2]>,
    pub rate: f64,
    pub seed: i64,
    pub close: f64,
    pub ground: bool,
}

impl Spec for Contours {
    const KEYS: &'static [&'static str] = &["accent", "accents", "close", "colors", "every", "ground", "ink", "lane",
        "min_db", "objects", "rate", "reach", "seed", "shiver", "speed", "times", "width"];

    fn defaults() -> Value {
        json!({"ink": null, "colors": ["#FFFFFF"], "width": 0.012, "accents": [], "accent": 2.0, "speed": 0.25,
              "reach": 0.6, "shiver": 0.0, "rate": 12.0, "seed": 1, "min_db": null, "every": 1, "close": 0.0,
              "ground": false})
    }

    fn check(c: &mut Chk) -> Result<()> {
        let ink = c.spec.get("ink").filter(|v| !v.is_null()).cloned();
        if c.given("objects") == ink.is_some() {
            return Err(c.fail("give the figure whose outline the bands leave: `objects` (object patterns) or `ink` (a colour of the \
                               picture), one of them"));
        }
        match &ink {
            None => c.objects("object patterns, a list or one")?,
            Some(v) => {
                let ink = toned(c, v, "ink", 0.12, 0.001)?;
                c.set("ink", ink);
            }
        }
        c.hits(true)?;
        let one = [c.get("colors").clone()];
        let cols = if one[0].is_string() { &one[..] } else { c.get("colors").as_array().map_or(&[][..], Vec::as_slice) };
        if !(1..=4).contains(&cols.len()) {
            return Err(c.fail(format_args!("colors = {}: 1 to 4 colours, a band's stripes from the outline out", c.repr("colors"))));
        }
        let what = c.at("colors");
        let cols = cols.iter().map(|v| chk::colour(v, c.pal, &what)).collect::<Result<Vec<_>>>()?;
        c.set("colors", json!(cols));
        c.num("width", In(1e-4, 1.0))?;
        let Some(acc) = c.get("accents").as_array() else {
            return Err(c.fail(format_args!("accents = {}: a list of clip seconds", c.repr("accents"))));
        };
        let what = c.at("accents");
        let mut acc = acc.iter().map(|t| chk::num(t, &what, chk::Any)).collect::<Result<Vec<_>>>()?;
        acc.sort_by(f64::total_cmp);
        c.set("accents", json!(acc));
        c.num("accent", In(0.0, 20.0))?;
        c.keys("speed")?;
        c.num("reach", In(0.0, 4.0))?;
        c.keys("shiver")?;
        c.num("rate", In(0.0, 120.0))?;
        c.seed()?;
        c.num("close", In(0.0, 0.2))?;
        c.yes("ground").map(drop)
    }
}

impl Plan for Contours {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        let h = cx.wh()[1];
        let mut bands = Vec::new();
        for (j, t0) in cx.times(fx).iter().enumerate().take_while(|(_, t0)| **t0 <= t + 1e-9) {
            let mut r = travelled(&self.speed, *t0, t);
            let amp = keyed(&self.shiver, t);
            if amp != 0.0 && self.rate > 0.0 {
                let step = (t * self.rate + 1e-9).floor() as i64;
                r += amp * Rng::new([self.seed, fx.index as i64, j as i64, step]).uniform(-1.0, 1.0);
            }
            if r <= self.reach {
                let w = self.width * if self.accents.iter().any(|a| (a - t0).abs() < 0.01) { self.accent } else { 1.0 };
                bands.push(post::Band { r: (r.max(0.0) * h) as f32, w: (w * h) as f32, a: s as f32 });
            }
        }
        if s <= 0.0 || bands.is_empty() {
            return Ok(true);
        }
        bands.drain(..bands.len().saturating_sub(BANDS));
        out.push(Op::Contours(post::Contours {
            figure: if self.ink.is_none() { Some(cx.figure(fx, 0, frame)?) } else { None },
            ink: self.ink.as_ref().map(|i| post::Ink { color: f32s(i.color), tol: i.tolerance as f32 }),
            bands,
            colors: self.colors.iter().map(|c| f32s(*c)).collect(),
            close: (self.close * h) as f32,
            ground: self.ground,
            gtol: GROUND,
        }));
        Ok(true)
    }

    fn uses_figure(&self, fx: &Fx) -> bool {
        !fx.objects.is_empty()
    }
}

/// The most bands mkr-post draws at once.
const BANDS: usize = 32;
/// How far from the ground's colour a pixel may be and still be ground.
const GROUND: f32 = 0.1;

/// A colour of the picture and how far from it a pixel may be.
#[derive(Debug, Clone, Deserialize)]
pub struct Ink {
    pub color: Rgb,
    pub tolerance: f64,
}

/// `key` as a colour of the picture: the colour alone, or `{color, tolerance}`.
pub fn toned(c: &Chk, v: &Value, key: &str, tolerance: f64, least: f64) -> Result<Value> {
    let alone = chk::over(json!({"color": v}), &chk::Map::new());
    let m = v.as_object().unwrap_or(&alone);
    if chk::extra(m, &["color", "tolerance"]).is_some() || !m.contains_key("color") {
        return Err(c.fail(format_args!("{key} = {}: a colour or {{color, tolerance}}", v.repr())));
    }
    let tol = m.get("tolerance").cloned().unwrap_or(json!(tolerance));
    Ok(json!({"color": chk::colour(&m["color"], c.pal, &c.at(key))?,
              "tolerance": chk::num(&tol, &format!("{} tolerance", c.at(key)), In(least, 1.0))?}))
}

/// The way gone from `a` to `b` at a speed keyed in time.
fn travelled(keys: &[[f64; 2]], a: f64, b: f64) -> f64 {
    let mut sum = 0.0;
    let mut t0 = a;
    for t1 in keys.iter().map(|k| k[0]).filter(|t| a < *t && *t < b).chain([b]) {
        sum += (keyed(keys, t0) + keyed(keys, t1)) * 0.5 * (t1 - t0);
        t0 = t1;
    }
    sum
}
