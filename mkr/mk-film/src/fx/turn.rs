//! One look's lines turning into another look: wakes run out from their sources, the lines swelling where they pass.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::{self, Repr};
use mkr_post::fx::{Op, turn as post};

use super::chk::{self, Any, Chk, In, num};
use super::{FrameFx, Fx, Plan, Spec, Point, f32s};
use super::onquad::{self, On};
use super::parts::{Center, Rgb, keyed};
use super::run::round;
use super::tube::point;

#[derive(Debug, Clone, Deserialize)]
pub struct Turn {
    pub wake: Vec<Wake>,
    /// Luma: a pixel darker than the first is all line, one lighter than the second none.
    pub ink: [f64; 2],
    pub ease: f64,
    pub scale: Option<Center>,
    pub rate: f64,
    pub pushes: Option<Vec<f64>>,
    pub push: i64,
    pub edge: Edge,
    pub seed: u32,
    pub close: Option<f64>,
    pub slivers: bool,
    pub strokes: Option<Strokes>,
    pub show: Option<Vec<Show>>,
}

impl Spec for Turn {
    const KEYS: &'static [&'static str] = &["close", "ease", "edge", "fill", "ink", "push", "pushes", "rate", "scale",
        "seed", "show", "slivers", "strokes", "swell", "wake"];

    fn defaults() -> Value {
        json!({"ink": [0.3, 0.72], "swell": 0.08, "fill": 0.5, "ease": 2.0, "scale": null, "rate": 12.0, "pushes":
              null, "push": 2, "edge": null, "seed": 1, "close": null, "slivers": false, "strokes": null, "show":
              null})
    }

    fn check(c: &mut Chk) -> Result<()> {
        let Some([a, b]) = c.get("ink").as_array().map(Vec::as_slice) else {
            return Err(c.fail(format_args!("ink = {}: expected [dark, light] (luma: a pixel darker than `dark` is all line, one lighter \
                                            than `light` none)", c.repr("ink"))));
        };
        let what = c.at("ink");
        let ink = [num(a, &what, In(0.0, 1.0))?, num(b, &what, In(0.0, 1.0))?];
        c.set("ink", json!(ink));
        if ink[1] <= ink[0] {
            return Err(c.fail(format_args!("ink = {}: the light end must be above the dark one", c.repr("ink"))));
        }
        c.nums(&[("swell", In(0.0, 10.0)), ("fill", In(0.0, 4.0)), ("ease", In(0.1, 8.0))])?;
        if !c.is_none("scale") {
            let at = point(c.get("scale"), &c.at("scale"))?;
            if at["mode"] != "point" {
                return Err(c.fail(format_args!("scale = {}: a world point [x, y, z] or {{point = \"<mk q expression>\"}} (swell and fill \
                                                are metres at its depth)", c.repr("scale"))));
            }
            c.set("scale", at);
        }
        c.num("rate", In(1.0, 120.0))?;
        c.int("push", In(1.0, 60.0))?;
        c.int("seed", In(0.0, f64::from(i32::MAX)))?;
        c.num_opt("close", Any)?;
        if c.yes("slivers")? && c.is_none("close") {
            return Err(c.fail("slivers = true closes the page's gaps by the `close`: give the close"));
        }
        if !c.is_none("pushes") {
            let Some(p) = c.get("pushes").as_array().filter(|p| !p.is_empty()) else {
                return Err(c.fail(format_args!("pushes = {}: expected [t, ...] (clip seconds)", c.repr("pushes"))));
            };
            let what = c.at("pushes");
            let mut p = p.iter().map(|x| num(x, &what, Any)).collect::<Result<Vec<_>>>()?;
            p.sort_by(f64::total_cmp);
            c.set("pushes", json!(p));
        }
        let (e, none) = (c.get("edge").clone(), chk::Map::new());
        let Some(m) = (if e.is_null() { Some(&none) } else { e.as_object() }) else {
            return Err(c.fail(format_args!("edge = {}: expected {{color, width, grain, rag}}", e.repr())));
        };
        if let Some(e) = chk::extra(m, EDGE) {
            anyhow::bail!("{}: unknown {e} (known: {})", c.at("edge"), pyjson::sorted(EDGE));
        }
        let mut e = c.sub("edge", json!({"color": "#3a383d", "width": 4.0, "grain": 0.45, "rag": 4.0}), m);
        e.colour("color")?;
        e.nums(&[("width", In(0.0, 64.0)), ("grain", In(0.0, 1.0)), ("rag", In(0.0, 64.0))])?;
        c.set("edge", e.out);
        let wake = c.get("wake").as_array().cloned().unwrap_or_default();
        if wake.is_empty() {
            return Err(c.fail("give `wake`, the sources the lines wake from: [{at, t, speed, reach, dir, spread}, ...]"));
        }
        if wake.len() > SOURCES {
            return Err(c.fail(format_args!("{} wake sources (at most {SOURCES})", wake.len())));
        }
        strokes(c)?;
        show(c)?;
        let wake = wake.iter().enumerate().map(|(j, s)| source(c, j, s)).collect::<Result<Vec<_>>>()?;
        let (to, rate) = (c.num("to", Any)?, c.num("rate", Any)?);
        let sweeps = wake.iter().filter(|s| !s["dir"].is_null());
        let n: i64 = sweeps.map(|s| steps(to, s["t"].as_f64().unwrap_or(0.0), rate)).sum();
        if n > ANGLES {
            return Err(c.fail(format_args!("its sweeps take {n} steps of direction (at most {ANGLES}): fewer or shorter sweeps")));
        }
        c.set("wake", wake);
        Ok(())
    }
}

impl Plan for Turn {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        if s <= 0.0 {
            return Ok(true);
        }
        let other = cx.reads.bare(&fx.point_key(), frame)?;
        let [w, h] = cx.wh();
        let mut next = self.wake.iter().filter(|s| s.at.expr().is_some()).count();
        let first_face = next;
        next += onquad::POINTS * self.show.as_ref().map_or(0, Vec::len);
        let mut thick = h;
        if self.scale.is_some() {
            let m = cx.seen(fx, next, frame)?.m;
            if m.is_finite() && m > 0.0 {
                thick = m * h;
            }
        }
        let (mut sources, mut angles) = (Vec::with_capacity(self.wake.len()), Vec::new());
        let mut seen = 0;
        for src in &self.wake {
            let acts = src.during.as_ref().is_none_or(|d| d.iter().any(|[a, b]| *a <= t && t < *b));
            let (mut at, mut scale) = ([0.0; 2], 0.0);
            match &src.at {
                Center::Point { .. } => {
                    let (p, m) = cx.point(fx, seen, frame)?;
                    seen += 1;
                    if acts && m > 0.0 && m.is_finite() && p.iter().all(|v| v.is_finite()) {
                        (at, scale) = (p, m * h);
                    }
                }
                Center::Frame { at: p } => {
                    at = [p[0] * w, p[1] * h];
                    if acts {
                        scale = h;
                    }
                }
            }
            let (first, count) = match &src.dir {
                None => (0, 0),
                Some(dir) => {
                    let n = steps(fx.to, src.t, self.rate);
                    let first = angles.len() as u32;
                    angles.extend((0..n).map(|i| keyed(dir, src.t + i as f64 / self.rate).to_radians() as f32));
                    (first, n as u32)
                }
            };
            let reach = if scale > 0.0 { src.reach.map_or(1e9, |r| r * scale) } else { -1.0 };
            sources.push(post::Source {
                x: at[0] as f32,
                y: at[1] as f32,
                t: src.t as f32,
                speed: (src.speed * scale) as f32,
                reach: reach as f32,
                spread: (src.spread.to_radians() * 0.5) as f32,
                first,
                count,
                swell: (src.swell * thick) as f32,
                fill: (src.fill * thick) as f32,
                colour: src.colour as f32,
            });
        }
        let mut regions = Vec::new();
        for (j, r) in self.show.iter().flatten().enumerate() {
            if self.stepped(t) < self.stepped(r.from) {
                continue;
            }
            if let Some(m) = onquad::face_map(cx, fx, first_face + j * onquad::POINTS, frame, [1.0; 2], 0)? {
                regions.push(post::Region { map: f32s(m), grow: (r.grow * cx.px) as f32 });
            }
        }
        let cap = sources.iter().map(|s| f64::from(s.fill)).fold(1.0, f64::max).min(w.max(h));
        out.push(Op::Turn(post::Turn {
            other,
            mix: s as f32,
            clock: self.clock(fx, t) as f32,
            closed: self.close.is_some_and(|c| self.stepped(t) >= self.stepped(c)),
            rate: self.rate as f32,
            ink: f32s(self.ink),
            fin: self.close.map(|c| self.clock(fx, c) as f32),
            ease: self.ease as f32,
            sources,
            angles,
            step: (self.stepped(t) * self.rate + 0.5).floor() as u32,
            seed: self.seed,
            edge: post::Edge {
                color: f32s(self.edge.color),
                width: (self.edge.width * cx.px) as f32,
                grain: self.edge.grain as f32,
                rag: (self.edge.rag * cx.px) as f32,
            },
            slivers: self.slivers,
            cap: cap as f32,
            strokes: self.strokes.as_ref().map(|s| post::Strokes {
                pitch: (s.pitch * cx.px) as f32,
                length: (s.length * cx.px) as f32,
                far: (s.far * cx.px) as f32,
                grain: s.grain as f32,
            }),
            regions,
        }));
        Ok(true)
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(self.wake.iter().enumerate().filter_map(|(j, s)| Point::of(&format!("w{j}"), &s.at)));
        for (j, r) in self.show.iter().flatten().enumerate() {
            onquad::points(&r.on.object, &format!("r{j}q"), out);
        }
        out.extend(self.scale.as_ref().and_then(|s| Point::of("s", s)));
    }
}

const EDGE: &[&str] = &["color", "width", "grain", "rag"];
const STROKES: &[&str] = &["pitch", "length", "far", "time", "grain"];
const WAKE: &[&str] = &["speed", "reach", "dir", "spread", "swell", "fill", "colour", "during"];
const SOURCES: usize = 32;
/// The most steps of direction its sweeps take together.
const ANGLES: i64 = 4096;

/// A source the lines wake from: where and when, how fast and far its wake runs, which way it is aimed and how wide.
#[derive(Debug, Clone, Deserialize)]
pub struct Wake {
    pub at: Center,
    pub t: f64,
    pub speed: f64,
    pub reach: Option<f64>,
    pub dir: Option<Vec<[f64; 2]>>,
    pub spread: f64,
    pub swell: f64,
    pub fill: f64,
    pub colour: f64,
    pub during: Option<Vec<[f64; 2]>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Edge {
    pub color: Rgb,
    pub width: f64,
    pub grain: f64,
    pub rag: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Strokes {
    pub pitch: f64,
    pub length: f64,
    pub far: f64,
    pub grain: f64,
}

/// An object that shows the other look from a second on.
#[derive(Debug, Clone, Deserialize)]
pub struct Show {
    pub on: On,
    pub from: f64,
    pub grow: f64,
}

/// How many steps of direction a sweep from `t` takes to the span's end.
fn steps(to: f64, t: f64, rate: f64) -> i64 {
    (((to - t) * rate).ceil() as i64 + 1).max(1)
}

fn strokes(c: &mut Chk) -> Result<()> {
    let (st, none) = (c.get("strokes").clone(), chk::Map::new());
    let m = match &st {
        Value::Null | Value::Bool(false) => {
            c.set("strokes", Value::Null);
            return Ok(());
        }
        Value::Bool(true) => &none,
        Value::Object(m) => m,
        _ => return Err(c.fail(format_args!("strokes = {}: true or {{{}}}", st.repr(), STROKES.join(", ")))),
    };
    if let Some(e) = chk::extra(m, STROKES) {
        anyhow::bail!("{}: unknown {e} (known: {})", c.at("strokes"), STROKES.join(", "));
    }
    let mut s = c.sub("strokes", json!({"pitch": 9.0, "length": 140.0, "far": 24.0, "time": 1.0, "grain": 0.35}), m);
    s.nums(&[("pitch", In(2.0, 200.0)), ("length", In(4.0, 4000.0)), ("far", In(0.0, 2000.0)), ("time", In(0.0, 600.0)), ("grain", In(0.0, 1.0))])?;
    c.set("strokes", s.out);
    Ok(())
}

fn show(c: &mut Chk) -> Result<()> {
    let v = c.get("show").clone();
    if v.is_null() {
        return Ok(());
    }
    let Some(list) = v.as_array().filter(|a| !a.is_empty()) else {
        return Err(c.fail(format_args!("show = {}: expected [{{on = \"<object>\", from, grow}}, ...]", v.repr())));
    };
    let mut out = Vec::with_capacity(list.len());
    for (j, r) in list.iter().enumerate() {
        let w = format!("{} show {j}", c.what);
        let Some(m) = r.as_object().filter(|m| m.contains_key("on") && m.contains_key("from")) else {
            anyhow::bail!("{w} = {}: expected {{on = \"<object>\", from = <clip second>, grow = <px>}}", r.repr());
        };
        if let Some(e) = chk::extra(m, &["on", "from", "grow"]) {
            anyhow::bail!("{w}: unknown {e} (known: on, from, grow)");
        }
        let grow = m.get("grow").cloned().unwrap_or(json!(4.0));
        out.push(json!({"on": onquad::check(&m["on"], &w)?, "from": num(&m["from"], &format!("{w} from"), Any)?,
                        "grow": num(&grow, &format!("{w} grow"), In(0.0, 256.0))?}));
    }
    if out.len() > SOURCES {
        return Err(c.fail(format_args!("{} regions in `show` (at most {SOURCES})", out.len())));
    }
    c.set("show", out);
    Ok(())
}

fn source(c: &Chk, j: usize, s: &Value) -> Result<Value> {
    let what = format!("{} wake {j}", c.what);
    let Some(m) = s.as_object() else {
        anyhow::bail!("{what} = {}: expected {{at, t, speed, reach, dir, spread, swell, fill}}", s.repr());
    };
    let known: Vec<&str> = WAKE.iter().copied().chain(["at", "t"]).collect();
    if let Some(e) = chk::extra(m, &known) {
        anyhow::bail!("{what}: unknown {e} (known: at, t, {})", WAKE.join(", "));
    }
    for k in ["at", "t"] {
        if !m.contains_key(k) {
            anyhow::bail!("{what}: `{k}` is required");
        }
    }
    let defaults = json!({"speed": 0.5, "reach": null, "dir": null, "spread": 360.0, "swell": null, "fill": null, "colour": null,
                          "during": null});
    let mut o = c.sub(&format!("wake {j}"), defaults, m);
    let at = point(&m["at"], &o.at("at"))?;
    o.set("at", at);
    o.num("t", Any)?;
    o.num("speed", In(1e-4, 100.0))?;
    o.num_opt("reach", In(0.0, 100.0))?;
    o.num("spread", In(0.0, 360.0))?;
    for (k, lim) in [("swell", In(0.0, 10.0)), ("fill", In(0.0, 4.0))] {
        if o.is_none(k) {
            o.set(k, c.get(k).clone());
        } else {
            o.num(k, lim)?;
        }
    }
    let strokes = c.get("strokes");
    if o.is_none("colour") {
        o.set("colour", if strokes.is_null() { json!(0.0) } else { strokes["time"].clone() });
    } else if strokes.is_null() {
        return Err(o.fail(format_args!("colour = {} is the strokes' time: give the effect `strokes`", o.repr("colour"))));
    } else {
        o.num("colour", In(0.0, 600.0))?;
    }
    if !o.is_none("dir") {
        o.keys("dir")?;
    }
    if !o.is_none("during") {
        let d = o.get("during").as_array().filter(|d| !d.is_empty());
        let Some(d) = d.filter(|d| d.iter().all(|p| p.as_array().is_some_and(|p| p.len() == 2))) else {
            return Err(o.fail(format_args!("during = {}: expected [[from, to], ...] (clip seconds the source acts in)", o.repr("during"))));
        };
        let w = o.at("during");
        let d = d.iter().map(|p| Ok([num(&p[0], &w, Any)?, num(&p[1], &w, Any)?])).collect::<Result<Vec<_>>>()?;
        o.set("during", json!(d));
    }
    Ok(o.out.into())
}

impl Turn {
    /// The second of the step `t` falls in.
    fn stepped(&self, t: f64) -> f64 {
        (t * self.rate + 2e-3).floor() / self.rate
    }

    /// How far its time has gone: with `pushes`, it moves on only in the few steps after each.
    fn clock(&self, fx: &Fx, t: f64) -> f64 {
        let s = self.stepped(t);
        let Some(pushes) = &self.pushes else { return s };
        let mut prev = fx.from;
        for p in pushes {
            let q = self.stepped(*p);
            if s < q {
                return prev;
            }
            let n = round((s - q) * self.rate);
            if n + 1 < self.push {
                return prev + (q - prev) * (n + 1) as f64 / self.push as f64;
            }
            prev = q;
        }
        prev
    }
}
