//! The figure as pixel art: her layer shrunk to a canvas, dithered through ramps of the palette, popping in with a spark.

use std::f64::consts::PI;

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::Repr;
use mkr_post::fx::figure::Cutout;
use mkr_post::fx::{Op, pixels as post};

use super::chk::{self, Any, Chk, In, num};
use super::collage::warp;
use super::grade::{self, Ramp};
use super::{FrameFx, Fx, Mask, Plan, Rgb, Spec, f32s, parts, sheet};

#[derive(Debug, Clone, Deserialize)]
pub struct Pixels {
    pub grid: i64,
    pub ground: String,
    pub shade: String,
    pub lines: bool,
    pub outline: Option<Rgb>,
    pub ink: Option<Rgb>,
    pub shadow: Option<Drop>,
    pub pop: Vec<f64>,
    pub press: f64,
    pub spring: f64,
    pub squash: [f64; 2],
    pub sparkles: i64,
    pub colors: Vec<Rgb>,
    pub back: Rgb,
    pub ramp: Ramps,
    pub warmth: f64,
    pub lean: f64,
    pub levels: [f64; 2],
    pub fps: f64,
    pub sheet: Option<String>,
    pub mask: Option<Mask>,
    /// The `mask` as it was given.
    pub part: Option<Mask>,
}

impl Spec for Pixels {
    const KEYS: &'static [&'static str] = &["colors", "fps", "grid", "ground", "ink", "lean", "levels", "lines",
        "mask", "objects", "outline", "pop", "press", "ramp", "shade", "shadow", "sheet", "sparkles", "spring",
        "squash", "warmth"];

    fn defaults() -> Value {
        json!({"grid": 4, "ground": "keep", "shade": "tone", "lines": false, "outline": "text", "ink": "text",
              "shadow": {"color": "text", "offset": [2, 2]}, "pop": [], "press": 0.05, "spring": 0.12, "squash": [1.4,
              0.55], "sparkles": 12, "colors": ["gold", "surface"], "sheet": null, "mask": null, "ramp": "warmth",
              "warmth": 2.2, "lean": 0.0, "levels": [0.04, 0.96], "fps": 12.0})
    }

    fn check(c: &mut Chk) -> Result<()> {
        dither(c)?;
        figure(c, super::MASKS)?;
        c.one_of("ground", &["keep", "dither"])?;
        c.one_of("shade", &["tone", "dither"])?;
        c.flag("lines", " (a canvas pixel of outline between her parts)")?;
        for k in ["outline", "ink"] {
            if *c.get(k) == json!(false) { c.set(k, Value::Null) } else { c.colour(k)? }
        }
        cast(c)?;
        rising(c, "pop")?;
        c.nums(&[("press", In(0.0, 2.0)), ("spring", In(1.0 / 240.0, 2.0))])?;
        let given = c.repr("squash");
        let [x, y] = c.pair("squash")?;
        if !(x > 0.0 && 0.0 < y && y <= 1.5) {
            return Err(c.fail(format_args!("squash = {given}: [wider, flatter] at the stamp's press, e.g. [1.4, 0.55]")));
        }
        c.int("sparkles", In(0.0, 64.0))?;
        some_colours(c, "colors", "the sparkles' colours")
    }
}

impl Plan for Pixels {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        if s <= 0.0 {
            return Ok(true);
        }
        out.push(Op::Pixels(post::Pixels {
            cell: cell(self.grid_at(s), cx.size),
            figure: drawn(cx, fx, self.sheet.as_deref(), frame)?,
            part: match self.part {
                None => 0,
                Some(Mask::Figure) => 1,
                Some(Mask::Ground) => 2,
            },
            dither: (self.ground == "dither").then(|| self.ramp.dither(self.warmth, self.lean, self.levels, Some(held(cx, fx, frame, self.fps)))),
            shade: self.shade == "dither",
            lines: self.lines,
            outline: self.outline.map(f32s),
            shadow: self.shadow.as_ref().map(Drop::drawn),
            back: f32s(self.back),
            ink: self.ink.map(f32s),
            squash: f32s(squashed(&self.pop, self.press, self.spring, self.squash, t)),
            sparks: self.sparks(t),
        }));
        Ok(true)
    }


}

/// Which ramps the dither runs through: `mode` 0 cool, 1 warm, 2 by the picture's warmth.
#[derive(Debug, Clone, Deserialize)]
pub struct Ramps {
    pub mode: u32,
    pub cool: Ramp,
    pub warm: Ramp,
}

/// A hard shadow, canvas pixels.
#[derive(Debug, Clone, Deserialize)]
pub struct Drop {
    pub color: Rgb,
    pub offset: [i64; 2],
}

/// The dither's keys: `ramp`, `warmth`, `lean`, `levels`, `fps`, and the canvas's `grid` and back.
pub fn dither(c: &mut Chk) -> Result<()> {
    c.int("grid", In(1.0, 64.0))?;
    let back = chk::colour(&json!("base"), c.pal, &c.at("back"))?;
    c.set("back", json!(back));
    let of = |name: &str| grade::ramp_by(&grade::ramp_of(name), c.pal, &c.what, name);
    let (cool, warm) = (of("cool")?, of("warm")?);
    let v = c.get("ramp");
    let ramps = match v.as_str() {
        Some(s) => {
            const NAMES: [&str; 3] = ["cool", "warm", "warmth"];
            let Some(mode) = NAMES.iter().position(|n| *n == s) else {
                return Err(c.fail(format_args!("ramp {} is none of {}, nor a ramp of colours", v.repr(), NAMES.join(", "))));
            };
            json!({"mode": mode, "cool": cool, "warm": warm})
        }
        None => json!({"mode": 0, "cool": grade::ramp_by(v, c.pal, &c.what, "ramp")?, "warm": warm}),
    };
    c.set("ramp", ramps);
    c.nums(&[("warmth", In(0.0, 20.0)), ("lean", In(-1.0, 1.0))])?;
    let given = c.repr("levels");
    let [lo, hi] = c.pair("levels")?;
    if !(0.0 <= lo && lo < hi && hi <= 1.0) {
        return Err(c.fail(format_args!("levels = {given}: [lo, hi] of the luma, 0 <= lo < hi <= 1")));
    }
    c.num("fps", In(1.0, 240.0)).map(drop)
}

/// The figure drawn as it: a sheet's live sticker, or the cut's own `objects`; `part` is the `mask` as given.
pub fn figure(c: &mut Chk, masks: &[&str]) -> Result<()> {
    let sheet = !c.is_none("sheet");
    let objects = c.spec.contains_key("objects");
    if sheet && objects {
        return Err(c.fail("the figure is a sheet's live sticker (`sheet`) or the cut's own (`objects`), not both"));
    }
    if sheet && c.str("sheet").trim().is_empty() {
        return Err(c.fail(format_args!("sheet = {}: the `name` of a sheet with a live sticker", c.repr("sheet"))));
    }
    let part = c.get("mask").clone();
    if !part.is_null() {
        c.one_of("mask", masks)?;
    }
    if objects {
        c.objects("expected object patterns, a list or one")?;
    } else if !part.is_null() && !sheet {
        return Err(c.fail("a `mask` needs the figure: a `sheet`'s live sticker or the cut's own `objects`"));
    }
    let mask = if !objects { Value::Null } else if part.is_null() { json!("figure") } else { part.clone() };
    c.set("part", part);
    c.set("mask", mask);
    Ok(())
}

/// `shadow`: false, or `{color, offset}`, canvas pixels.
pub fn cast(c: &mut Chk) -> Result<()> {
    let v = c.get("shadow");
    let m = match v {
        Value::Null | Value::Bool(false) => {
            c.set("shadow", Value::Null);
            return Ok(());
        }
        Value::Object(m) => m,
        v => return Err(c.fail(format_args!("shadow = {}: false, or {{color, offset = [dx, dy]}} (canvas pixels)", v.repr()))),
    };
    let d = chk::over(json!({"color": "text", "offset": [2, 2]}), m);
    let what = c.at("shadow offset");
    let [x, y] = chk::pair(&d["offset"], &c.at("shadow"))?;
    let off = [chk::whole(&json!(x), &what, In(-16.0, 16.0))?, chk::whole(&json!(y), &what, In(-16.0, 16.0))?];
    let v = json!({"color": chk::colour(&d["color"], c.pal, &c.at("shadow color"))?, "offset": off});
    c.set("shadow", v);
    Ok(())
}

/// Clip seconds, rising.
pub fn rising(c: &mut Chk, key: &str) -> Result<Vec<f64>> {
    let v = c.get(key);
    let Some(a) = v.as_array() else { return Err(c.fail(format_args!("{key} = {}: a list of clip seconds", v.repr()))) };
    let got = a.iter().map(|t| num(t, &c.at(key), Any)).collect::<Result<Vec<_>>>()?;
    if got.windows(2).any(|w| w[1] <= w[0]) {
        return Err(c.fail(format_args!("{key} = {}: rising", v.repr())));
    }
    c.set(key, json!(got));
    Ok(got)
}

/// `key`: a colour or a list of them, `what` they are when there are none.
pub fn some_colours(c: &mut Chk, key: &str, what: &str) -> Result<()> {
    let v = c.get(key).clone();
    let one = std::slice::from_ref(&v);
    let list = v.as_array().map_or(one, Vec::as_slice);
    if list.is_empty() {
        return Err(c.fail(format_args!("{key}: {what}, one or more")));
    }
    let cs = list.iter().map(|v| chk::colour(v, c.pal, &c.at(key))).collect::<Result<Vec<_>>>()?;
    c.set(key, json!(cs));
    Ok(())
}

/// Canvas px of the grids a strength under 1 goes through, the coarsest first.
const COARSE: [i64; 2] = [16, 8];
/// How long a spark lasts, seconds, and how far they fly: the canvas's figure is 1 across.
const SPARK_LIFE: f64 = 0.45;
const SPARK_REACH: [f64; 2] = [1.05, 1.7];

/// A canvas pixel of `grid` px at 1080, px.
pub fn cell(grid: i64, size: [u32; 2]) -> u32 {
    ((grid * i64::from(size[0].min(size[1]))) as f64 / 1080.0 + 0.5).floor().max(1.0) as u32
}

/// A stamp's squash at `t`: held through its press before each of `pop`, springing back after.
pub fn squashed(pop: &[f64], press: f64, spring: f64, squash: [f64; 2], t: f64) -> [f64; 2] {
    for p in pop {
        if p - press <= t && t < *p {
            return squash;
        }
        if *p <= t && t < p + spring {
            let u = (t - p) / spring;
            let k = (1.5 * PI * u).cos() * (1.0 - u).powi(2);
            return squash.map(|s| 1.0 + (s - 1.0) * k);
        }
    }
    [1.0; 2]
}

/// The entry and the frame a dither that holds is taken on.
fn held(cx: &FrameFx, fx: &Fx, frame: i64, fps: f64) -> (String, i64) {
    let step = cx.fps / fps;
    let k = ((frame - fx.f0) as f64 / step + 1e-9).floor();
    (fx.index.to_string(), fx.f0 + (k * step - 1e-9).ceil() as i64)
}

/// The figure's layer: a sheet's live sticker as it lies there, or the cut's own.
pub fn drawn(cx: &FrameFx, fx: &Fx, sheet: Option<&str>, frame: i64) -> Result<Option<Cutout>> {
    let Some(name) = sheet else {
        let own = (!fx.objects.is_empty()).then(|| cx.figure(fx, 0, frame)).transpose()?;
        return Ok(own.map(|layer| Cutout { layer, plate: None, warp: None }));
    };
    let Some((s, body)) = sheet::named(cx, name) else {
        anyhow::bail!("{}: no sheet is named {} (give that sheet `name = ...`)", fx.what(), name.repr());
    };
    if s.objects.is_empty() || body.clip.is_some() {
        anyhow::bail!("{}: sheet {} lays no live sticker of its own: take a sheet with `objects` and no `clip`", fx.what(), name.repr());
    }
    let map = body.carry(cx, s, frame as f64, cx.t(frame))?;
    Ok(Some(Cutout { layer: cx.figure(s, 0, frame)?, plate: None, warp: Some(warp(&map, cx.size)) }))
}

impl Ramps {
    pub fn dither(&self, warmth: f64, lean: f64, levels: [f64; 2], hold: Option<(String, i64)>) -> post::Dither {
        let stops = |r: &Ramp| r.colors.iter().zip(&r.at).map(|(c, a)| f32s([c[0], c[1], c[2], *a])).collect();
        let (cool, warm) = (stops(&self.cool), stops(&self.warm));
        post::Dither { cool, warm, mode: self.mode, warmth: warmth as f32, lean: lean as f32, levels: f32s(levels), hold }
    }
}

impl Drop {
    pub fn drawn(&self) -> ([f32; 3], [i32; 2]) {
        (f32s(self.color), self.offset.map(|v| v as i32))
    }
}

impl Pixels {
    fn grid_at(&self, s: f64) -> i64 {
        let steps: Vec<i64> = COARSE.into_iter().filter(|g| *g > self.grid).chain([self.grid]).collect();
        steps[if s < 1.0 { ((s * steps.len() as f64) as usize).min(steps.len() - 1) } else { steps.len() - 1 }]
    }

    /// The sparks that fly off each stamp as it lands.
    fn sparks(&self, t: f64) -> Vec<post::Spark> {
        let n = self.sparkles;
        let mut out = Vec::new();
        for (i, p) in self.pop.iter().enumerate() {
            let age = t - (p - self.press);
            let u = age / SPARK_LIFE;
            // they flicker out at the end
            if n == 0 || !(0.0..SPARK_LIFE).contains(&age) || u > 2.0 / 3.0 && (age * 30.0) as i64 % 2 == 1 {
                continue;
            }
            let r = SPARK_REACH[0] + (SPARK_REACH[1] - SPARK_REACH[0]) * (1.0 - (1.0 - u).powi(3));
            for k in 0..n {
                let (kf, i) = (k as f64, i as f64);
                let a = 2.0 * PI * (kf + 0.5 * (i % 2.0)) / n as f64 + 0.35 * (7.3 * kf + 1.7 * i).sin();
                let rk = r * (1.0 + 0.12 * (3.1 * kf + i).sin());
                let y = rk * a.sin();
                out.push(post::Spark {
                    at: f32s([rk * a.cos(), if k % 3 != 0 { -y.abs() } else { y }]),
                    arm: [3, 2, 0][(k % 3) as usize],
                    color: f32s(*parts::pick(&self.colors, k)),
                });
            }
        }
        out
    }
}
