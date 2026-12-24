//! A thread tied to a sheet's sticker, blowing from there to its far end.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use std::f64::consts::PI;

use mk_base::np;
use mk_base::pyjson::Repr;
use mkr_post::fx::lines::Segment;
use mkr_post::fx::{Op, thread as post};

use super::chk::{self, Chk, In, Map};
use super::parts::{Shadow, carried, keyed, smooth};
use super::run::{around, round};
use super::{FrameFx, Fx, Plan, Point, Rgb, Spec, f32s, sheet};

#[derive(Debug, Clone, Deserialize)]
pub struct Thread {
    /// The `name` of the sheet whose sticker it is tied to.
    pub sheet: String,
    pub at: Tie,
    pub end: [f64; 2],
    pub color: Rgb,
    pub width: f64,
    pub shadow: Option<Shadow>,
    pub wave: Wave,
    pub lag: f64,
}

impl Spec for Thread {
    const KEYS: &'static [&'static str] = &["at", "color", "end", "lag", "shadow", "sheet", "wave", "width"];

    fn defaults() -> Value {
        json!({"sheet": null, "at": null, "end": [0.5, -0.2], "color": "surface", "width": 2.5, "shadow": {}, "wave":
              {}, "lag": 0.25})
    }

    fn check(c: &mut Chk) -> Result<()> {
        for k in ["sheet", "at"] {
            if !c.given(k) {
                return Err(c.fail(format_args!("`{k}` is required: the `name` of the sheet whose live sticker it is tied to (`sheet`) and the point it \
                                                is tied at (`at`: [x, y] fractions of the figure's own frame, or {{point = \"<expression>\"}}, a \
                                                world point seen through the camera the figure is read through)")));
            }
        }
        if c.str("sheet").trim().is_empty() {
            return Err(c.fail(format_args!("sheet = {}: the `name` of a sheet with a live sticker (`objects`)", c.repr("sheet"))));
        }
        c.center("at")?;
        if c.get("at")["mode"] == "point" {
            let at = chk::joined(c.get("at").clone(), json!({"shot": null, "back": 0, "first": 0}));
            c.set("at", at);
        }
        c.pair("end")?;
        c.colour("color")?;
        c.nums(&[("width", In(0.2, 40.0)), ("lag", In(0.0, 2.0))])?;
        let none = Map::new();
        let s = c.get("shadow");
        let own = json!({"color": "text", "offset": [0.002, 0.004], "blur": 1.5, "alpha": 0.3});
        let s = match s {
            Value::Null | Value::Bool(false) => Value::Null,
            Value::Bool(true) => chk::over(own, &none).into(),
            Value::Object(m) if chk::extra(m, &["color", "offset", "blur", "alpha"]).is_none() => chk::over(own, m).into(),
            s => return Err(c.fail(format_args!("shadow = {}: expected {{color, offset, blur, alpha}} (offset [dx, dy] frame heights, blur px at 1080) \
                                                 or false", s.repr()))),
        };
        if let Value::Object(m) = &s {
            let mut t = c.sub("shadow", json!({}), m);
            t.colour("color")?;
            t.pair("offset")?;
            t.nums(&[("blur", In(0.0, 40.0)), ("alpha", In(0.0, 1.0))])?;
            c.set("shadow", t.out);
        } else {
            c.set("shadow", Value::Null);
        }
        let w = match c.get("wave") {
            Value::Null | Value::Bool(true) => &none,
            Value::Object(m) if chk::extra(m, &["amp", "length", "speed"]).is_none() => m,
            w => return Err(c.fail(format_args!("wave = {}: expected {{amp, length, speed}} (frame heights, frame heights, crests a second)", w.repr()))),
        };
        let mut t = c.sub("wave", json!({"amp": 0.02, "length": 0.32, "speed": 1.4}), w);
        let given = t.repr("amp");
        if t.keys("amp")?.iter().any(|k| k[1] < 0.0) {
            return Err(c.fail(format_args!("wave amp = {given}: frame heights, 0 or more (0: taut)")));
        }
        t.nums(&[("length", In(0.001, 10.0)), ("speed", In(-20.0, 20.0))])?;
        c.set("wave", t.out);
        Ok(())
    }
}

impl Plan for Thread {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        if s <= 0.0 {
            return Ok(true);
        }
        let points = self.shape(cx, fx, t)?;
        let width = self.width * cx.px;
        let mut lays = Vec::with_capacity(2);
        if let Some(sh) = self.shadow.as_ref().filter(|s| s.alpha > 0.0) {
            let (h, blur) = (cx.wh()[1], sh.blur * cx.px);
            let below: Vec<[f64; 2]> = points.iter().map(|p| [p[0] + sh.offset[0] * h, p[1] + sh.offset[1] * h]).collect();
            lays.extend(line(&below, cx.size, width, 3.0 * blur).map(|(area, segments)| {
                post::Lay { area, segments, blur: if blur > 0.3 { blur } else { 0.0 }, color: f32s(sh.color), alpha: sh.alpha as f32 }
            }));
        }
        let over = line(&points, cx.size, width, 0.0);
        lays.extend(over.map(|(area, segments)| post::Lay { area, segments, blur: 0.0, color: f32s(self.color), alpha: 1.0 }));
        out.push(Op::Thread(post::Thread { lays, strength: s }));
        Ok(true)
    }

    fn own_points(&self, _: &Fx, out: &mut Vec<(Point, Option<String>)>) {
        if let Tie::Point { expr, shot, .. } = &self.at {
            out.push((Point { tail: "a".into(), expr: expr.clone() }, shot.clone()));
        }
    }
}

/// Where a thread is tied on its sheet's figure. A scene point is seen through the figure's own `shot`, on `back` frames
/// before too (none before `first`), found by [`super::links`].
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(tag = "mode", rename_all = "lowercase")]
pub enum Tie {
    Frame { at: [f64; 2] },
    Point { expr: String, shot: Option<String>, back: i64, first: i64 },
}

#[derive(Debug, Clone, Deserialize)]
pub struct Wave {
    pub amp: Vec<[f64; 2]>,
    pub length: f64,
    pub speed: f64,
}

impl Thread {
    /// The frames before `frame` its scene point is looked up on.
    pub fn looks_back(&self, frame: i64) -> std::ops::Range<i64> {
        match self.at {
            Tie::Point { back, first, .. } => first.max(frame - back)..frame,
            Tie::Frame { .. } => frame..frame,
        }
    }
}

/// How many points a thread is drawn through, and at how many moments before its frame its tie is looked up.
const POINTS: usize = 160;
const LAGS: usize = 13;
/// A wave is whole this many wavelengths from the tie.
const RISE: f64 = 0.5;
/// A thread is drawn on a grid this many times finer, its points in 1/16 of that grid's px.
const SUPER: f64 = 2.0;
const SUB: f64 = 16.0;

impl Thread {
    /// Where it is tied at each moment `t - lag * k / (LAGS - 1)`.
    fn ties(&self, cx: &FrameFx, fx: &Fx, t: f64) -> Result<[[f64; 2]; LAGS]> {
        let Some((sheet, body)) = sheet::named(cx, &self.sheet) else {
            anyhow::bail!("{}: no sheet is named {} (give that sheet `name = ...`)", fx.what(), self.sheet.repr());
        };
        let mut ties = [[0.0; 2]; LAGS];
        for (k, tie) in ties.iter_mut().enumerate() {
            let tau = t - self.lag * k as f64 / (LAGS - 1) as f64;
            let g = cx.frame0 as f64 + tau * cx.fps;
            let own = match self.at {
                Tie::Frame { at } => cx.place(at),
                Tie::Point { first, .. } => self.seen(cx, fx, g.max(first as f64))?,
            };
            *tie = carried(&body.carry(cx, sheet, g, tau)?, own);
        }
        Ok(ties)
    }

    /// Its scene point at frame `g`, between two too, px of the figure's own frame.
    fn seen(&self, cx: &FrameFx, fx: &Fx, g: f64) -> Result<[f64; 2]> {
        let at = |g: i64| {
            let (p, m) = cx.point(fx, 0, g)?;
            if m <= 0.0 {
                anyhow::bail!("{}: at: its point has no size on frame {g}: it lies behind the camera its sheet's figure is seen through, or at \
                               it", fx.what());
            }
            Ok(p)
        };
        let g0 = (g + 1e-6).floor();
        let u = g - g0;
        let p = at(g0 as i64)?;
        if u <= 1e-6 {
            return Ok(p);
        }
        let q = at(g0 as i64 + 1)?;
        Ok([p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u])
    }

    /// The points it runs through at `t`: each nearer the tie as it was a little before, blown in waves toward its end.
    fn shape(&self, cx: &FrameFx, fx: &Fx, t: f64) -> Result<Vec<[f64; 2]>> {
        let ties = self.ties(cx, fx, t)?;
        let end = cx.place(self.end);
        let height = cx.wh()[1];
        let d = [end[0] - ties[0][0], end[1] - ties[0][1]];
        let length = d[0].hypot(d[1]).max(1e-6);
        let across = [-d[1] / length, d[0] / length];
        let amp = keyed(&self.wave.amp, t);
        let long = self.wave.length;
        let point = |u: f64| {
            let k = u * (LAGS - 1) as f64;
            let i = (k.floor() as usize).min(LAGS - 2);
            let f = k - i as f64;
            let s = u * length / height;
            let y = amp * smooth(s / (RISE * long)) * (2.0 * PI * (s / long - self.wave.speed * t)).sin() * height;
            std::array::from_fn(|c| {
                let late = ties[i][c] * (1.0 - f) + ties[i + 1][c] * f;
                late + (end[c] - late) * u + y * across[c]
            })
        };
        Ok(np::linspace(0.0, 1.0, POINTS).into_iter().map(point).collect())
    }
}

/// The lines through `points`, `width` px wide, on the finer grid of the box they and `reach` px round them take; None: out
/// of the frame.
fn line(points: &[[f64; 2]], size: [u32; 2], width: f64, reach: f64) -> Option<([u32; 4], Vec<Segment>)> {
    let r = width / 2.0 + 2.0 + reach;
    let area = around(points, size, r)?;
    let on = |p: &[f64; 2]| std::array::from_fn(|c| np::rint(((p[c] - f64::from(area[c])) * SUPER + (SUPER - 1.0) / 2.0) * SUB) as i64);
    let thick = round(width * SUPER).max(1);
    let q: Vec<[i64; 2]> = points.iter().map(on).collect();
    // round caps: at both ends of the first segment, at the far end of the others
    let segments = q.windows(2).enumerate().map(|(i, w)| [w[0][0], w[0][1], w[1][0], w[1][1], 255, thick, if i == 0 { 3 } else { 2 }]);
    Some((area, segments.collect()))
}
