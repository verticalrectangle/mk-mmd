//! The figure as a live sticker on a sheet of paper (or a table), with doodles, tapes and scribbles round it, slapped down,
//! peeled off, leaving the hollow it was cut from.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::{self, Repr};
use mk_base::rng::Rng;
use mkr_post::fx::figure::{Cutout, Edge as PostEdge, Shadow as PostShadow};
use mkr_post::fx::columns::Hold;
use mkr_post::fx::{Op, sheet as post};
use std::f64::consts::PI;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use super::chk::{self, Any, Chk, Ge, In, Map, Table, num};
use super::collage::warp;
use super::parts::{self, Affine, Edge, Rgb, Shadow, Stand, carried, compose, smooth};
use super::run::{Film, Setup, once};
use super::sheetdesk::{self, Desk, Doodles, Draw, Hollow, Paper, Scribbles, Tapes};
use super::{At, Body, Clock, FrameFx, Fx, Plan, Point, Spec, f32s, masked, sprites, table, tabledraw};

#[derive(Debug, Clone, Deserialize)]
pub struct Sheet {
    pub clip: Option<String>,
    #[serde(flatten)]
    pub figure: Sticker,
    pub drift: Option<Drift>,
    pub slap: Vec<Slap>,
    pub peel: Option<Peel>,
    pub hollows: Vec<Hollow>,
    pub paper: Option<Paper>,
    pub doodles: Option<Doodles>,
    #[serde(default)]
    pub tapes: Option<Tapes>,
    #[serde(default)]
    pub scribbles: Option<Scribbles>,
    pub inside: Option<World>,
    pub track: Option<World>,
    pub seed: i64,
    #[serde(default)]
    pub frame_rate: f64,
}

impl Spec for Sheet {
    const KEYS: &'static [&'static str] = &["at", "clip", "cup", "doodles", "drift", "drops", "edge", "grade",
        "height", "hollows", "in", "inside", "keys", "lift", "loop", "objects", "pads", "paper", "peel", "pin",
        "pivot", "punch", "rate", "rings", "scribbles", "seed", "shadow", "shot", "slap", "smear", "tapes", "touch",
        "track", "view"];

    fn defaults() -> Value {
        chk::joined(
            json!({"objects": null, "shot": null, "at": null, "height": null, "pivot": "base", "keys": null, "edge":
                  {}, "shadow": {}, "paper": {}, "drift": {}, "slap": null, "peel": null, "hollows": null, "doodles":
                  null, "tapes": null, "scribbles": null, "seed": 1}),
            json!({"clip": null, "in": null, "rate": null, "loop": null, "grade": null, "view": null, "cup": null,
                  "inside": null, "touch": null, "pads": null, "rings": null, "drops": null, "track": null, "punch":
                  null, "lift": null, "smear": null, "pin": null}),
        )
    }

    fn check(c: &mut Chk) -> Result<()> {
        let of_table = table::check(c)?;
        if !c.is_none("objects") {
            c.objects(chk::PATTERNS)?;
        } else {
            let mut lone: Vec<&str> = ["shot", "at", "height", "keys", "slap", "peel", "hollows", "track", "lift"].into_iter()
                .filter(|k| c.spec.get(*k).is_some_and(|v| !v.is_null())).collect();
            if !lone.is_empty() {
                lone.sort_unstable();
                return Err(c.fail(format_args!("{} belong to the figure sticker: give its `objects`", lone.join(", "))));
            }
        }
        if !c.is_none("shot") && c.str("shot").trim().is_empty() {
            return Err(c.fail(format_args!("shot = {}: expected the name of a [[shot]] (a plate) the figure is taken from", c.repr("shot"))));
        }
        if !c.is_none("at") {
            c.pair("at")?;
        }
        c.num_opt("height", In(0.01, 10.0))?;
        parts::pivot(c)?;
        parts::moves(c)?;
        let e = edge(c, json!({"color": "#ffffff", "width": 16.0, "thin": 0.0}))?;
        c.set("edge", e);
        let s = shadow(c)?;
        c.set("shadow", s);
        c.seed()?;
        let paper = if of_table { Value::Null } else { paper(c)? };
        c.set("paper", paper);
        if of_table && c.spec.get("drift").is_none_or(Value::is_null) {
            c.set("drift", Value::Null);
        }
        if chk::is_num(c.get("drift")) {
            let d = json!({"amount": c.get("drift")});
            c.set("drift", d);
        }
        let d = own(c, c.get("drift"), json!({"amount": 0.006, "speed": 0.05, "turn": 0.3}), "drift")?;
        let d = match d {
            Some(mut d) => {
                d.nums(&[("amount", Ge(0.0)), ("speed", Ge(0.0)), ("turn", Ge(0.0))])?;
                d.out.into()
            }
            None => Value::Null,
        };
        c.set("drift", d);
        let slaps = table::list(Some(c.get("slap"))).iter().map(|s| slap(c, s)).collect::<Result<Vec<_>>>()?;
        c.set("slap", slaps);
        if !of_table {
            let p = match own(c, c.get("peel"), chk::joined(peel_defaults(), json!({"t": null})), "peel")? {
                Some(p) if p.is_none("t") => return Err(c.fail("peel needs `t`, the clip second the corner starts to lift")),
                Some(p) => peel(p)?.out.into(),
                None => Value::Null,
            };
            c.set("peel", p);
            let hollows = table::list(Some(c.get("hollows"))).iter().map(|h| hollow(c, h)).collect::<Result<Vec<_>>>()?;
            c.set("hollows", hollows);
            let t = tapes(c)?;
            c.set("tapes", t);
            let s = scribbles(c)?;
            c.set("scribbles", s);
        }
        let d = doodles(c, c.get("doodles"), "doodles", 0.005)?;
        c.set("doodles", d);
        let d = drops(c)?;
        c.set("drops", d);
        Ok(())
    }

    fn timed(m: &mut Map, clock: &Clock) -> Result<()> {
        m.insert("frame_rate".into(), clock.fps.into());
        Ok(())
    }

    fn settled(fx: &Fx, clock: &Clock) -> Result<()> {
        let Body::Sheet(s) = &*fx.body else { return Ok(()) };
        if clock.last_frame.is_some_and(|l| s.frozen(clock.fps, clock.frame0).any(|g| g > l)) {
            anyhow::bail!("{}: a hollow's or the peel's `t` lies past the clip's end", fx.what());
        }
        Ok(())
    }
}

impl Plan for Sheet {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        if s <= 0.0 {
            return Ok(true);
        }
        let Film::Any(kept) = cx.film(fx) else { return Ok(false) };
        let Some(kept) = kept.downcast_ref::<Kept>() else { return Ok(false) };
        let on = Draw { cx, fx, sheet: self };
        if let Some(ground) = &kept.table {
            if ground.gone(t) {
                return Ok(true);
            }
            let key = format!("sheet{}", fx.index);
            let own = fx.shot.is_none() && !fx.objects.is_empty();
            let draw = |out: &mut Vec<Op>| -> Result<()> {
                if own {
                    out.push(Op::Hold(Hold { key: key.clone(), frame }));
                }
                let sticker = |out: &mut Vec<Op>| self.live(&on, frame, 1.0, own.then(|| (key.clone(), frame)), out).map(drop);
                if !tabledraw::draw(cx, fx, self, frame, out, sticker)? {
                    anyhow::bail!("{} on frame {frame}: not drawn by mkr-post", fx.what());
                }
                Ok(())
            };
            if s < 1.0 { cx.mixed(fx, s, out, draw)? } else { draw(out)? }
            return Ok(true);
        }
        if !self.furnished() {
            return self.live(&on, frame, s, None, out);
        }
        // the figure is cut from the picture as it came, whatever lies on the desk by then
        let key = format!("sheet{}", fx.index);
        let draw = |out: &mut Vec<Op>| -> Result<()> {
            let desk = once(&kept.desk, || on.lay_out())?;
            if fx.shot.is_none() && !fx.objects.is_empty() {
                out.push(Op::Hold(Hold { key: key.clone(), frame }));
            }
            on.draw(desk, frame, out)?;
            self.live(&on, frame, 1.0, fx.shot.is_none().then(|| (key.clone(), frame)), out).map(drop)
        };
        if s < 1.0 { cx.mixed(fx, s, out, draw)? } else { draw(out)? }
        Ok(true)
    }

    fn prepare(&self, s: &Setup, fx: &Fx) -> Result<Film> {
        let hops = if self.clip.is_some() { Vec::new() } else { sheetdesk::hops(self.doodles.as_ref(), fx.map.get("doodles"), fx, s.hits)? };
        Ok(Film::Any(Box::new(Kept { hops, table: tabledraw::kept(fx, s.hits)?, desk: OnceLock::new(), grips: Mutex::default() })))
    }

    fn sources(&self, fx: &Fx, at: &At, out: &mut Vec<i64>) -> Result<()> {
        if fx.objects.is_empty() {
            return Ok(());
        }
        if at.frame != fx.f0 {
            out.push(fx.f0);
        }
        for g in self.frozen(self.frame_rate, at.frame0) {
            if g != at.frame && !out.contains(&g) {
                out.push(g);
            }
        }
        Ok(())
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(self.inside.as_ref().map(|i| Point { tail: "i".into(), expr: i.point.clone() }));
    }

    fn own_points(&self, fx: &Fx, out: &mut Vec<(Point, Option<String>)>) {
        out.extend(self.track.as_ref().map(|t| (Point { tail: "t".into(), expr: t.point.clone() }, fx.shot.clone())));
    }

    fn uses_figure(&self, fx: &Fx) -> bool {
        !fx.objects.is_empty()
    }
}

const CORNERS: &[&str] = &["top-left", "top-right", "bottom-left", "bottom-right"];

/// The figure's sticker: where it is taken from, stands and moves, its rim and its shadow.
#[derive(Debug, Clone, Deserialize)]
pub struct Sticker {
    #[serde(flatten)]
    pub stand: Stand,
    pub edge: Option<Rim>,
    pub shadow: Option<Shadow>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Rim {
    #[serde(flatten)]
    pub edge: Edge,
    #[serde(default)]
    pub thin: f64,
}

/// How the paper drifts under the camera.
#[derive(Debug, Clone, Deserialize)]
pub struct Drift {
    pub amount: f64,
    pub speed: f64,
    pub turn: f64,
}

/// The sticker slapped down: larger and lifted over `drop` seconds before `t`, squashed and settling after.
#[derive(Debug, Clone, Deserialize)]
pub struct Slap {
    pub t: f64,
    pub size: f64,
    pub drop: f64,
    pub squash: f64,
    pub settle: f64,
    pub dust: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Peel {
    pub t: f64,
    pub dur: f64,
    pub corner: String,
    /// Short sides the roll is out.
    pub radius: f64,
    pub back: Rgb,
}

impl Peel {
    /// How far through it is at `t`; None: it has not begun.
    pub fn through(&self, t: f64) -> Option<f64> {
        (t >= self.t).then(|| ((t - self.t) / self.dur).min(1.0))
    }
}

/// What a sheet keeps for a film: the seconds its doodles hop on, and its desk.
pub struct Kept {
    pub hops: Vec<f64>,
    pub table: Option<tabledraw::Ground>,
    desk: OnceLock<Desk>,
    /// The point each sticker that comes off is gripped by, as it lies when it begins: a hollow's, or the figure's own.
    pub grips: Mutex<HashMap<Option<usize>, [f64; 2]>>,
}

/// A world point laid on the table.
#[derive(Debug, Clone, Deserialize)]
pub struct World {
    pub point: String,
    pub at: [f64; 2],
    pub metre: f64,
}

/// The table `v` over its `defaults` (true: those), named `name` in its messages; None: none.
pub fn own<'a>(c: &Table<'a>, v: &Value, defaults: Value, name: &str) -> Result<Option<Table<'a>>> {
    let none = Map::new();
    let mut known: Vec<&str> = defaults.as_object().into_iter().flatten().map(|(k, _)| k.as_str()).collect();
    known.sort_unstable();
    let m = match v {
        Value::Null | Value::Bool(false) => return Ok(None),
        Value::Bool(true) => &none,
        Value::Object(m) => m,
        _ => return Err(c.fail(format_args!("{name} = {}: expected a table ({{{}}}) or false", v.repr(), known.join(", ")))),
    };
    if let Some(e) = chk::extra(m, &known) {
        return Err(c.fail(format_args!("{name}: unknown keys {e} (known: {})", pyjson::sorted(&known))));
    }
    Ok(Some(c.sub(name, defaults.clone(), m)))
}

/// A sticker's rim: `edge` over `defaults`.
pub fn edge(c: &Table, defaults: Value) -> Result<Value> {
    let Some(mut e) = own(c, c.get("edge"), defaults, "edge")? else { return Ok(Value::Null) };
    let col = chk::colour(e.get("color"), c.pal, &e.what)?;
    e.set("color", json!(col));
    e.num("width", Ge(0.0))?;
    if e.out.contains_key("thin") {
        e.num("thin", Ge(0.0))?;
    }
    Ok(e.out.into())
}

pub fn shadow_defaults() -> Value {
    json!({"color": "text", "offset": [0.004, 0.007], "blur": 6.0, "alpha": 0.3})
}

pub fn shadow(c: &Table) -> Result<Value> {
    let Some(s) = own(c, c.get("shadow"), shadow_defaults(), "shadow")? else { return Ok(Value::Null) };
    let mut t = Table { out: Map::new(), pal: c.pal, what: c.what.clone() };
    t.set("shadow", s.out);
    parts::shadow(&mut t)?;
    Ok(t.get("shadow").clone())
}

fn names(v: &Value, known: &[&str]) -> Option<Vec<String>> {
    chk::names(v).filter(|n| n.iter().all(|n| known.contains(&n.as_str())))
}

fn paper(c: &Chk) -> Result<Value> {
    let d = json!({"color": "base", "shade": "overlay", "light": "surface", "mottle": 1.0, "fibres": 1.0, "tooth": 1.0, "grid": null,
                   "spacing": 0.04, "ink": "text", "scale": 1.0, "lamp": 0.025});
    let Some(mut p) = own(c, c.get("paper"), d, "paper")? else { return Ok(Value::Null) };
    for k in ["color", "shade", "light", "ink"] {
        p.colour(k)?;
    }
    p.nums(&[("mottle", In(0.0, 4.0)), ("fibres", In(0.0, 4.0)), ("tooth", In(0.0, 4.0)), ("lamp", In(0.0, 0.3)), ("scale", In(0.1, 10.0)),
             ("spacing", In(0.005, 0.5))])?;
    if matches!(p.get("grid"), Value::Null | Value::Bool(false)) {
        p.set("grid", Value::Null);
    } else if !matches!(p.str("grid"), "dots" | "lines" | "squares") {
        return Err(c.fail(format_args!("paper grid {} is none of dots, lines, squares (or false)", p.repr("grid"))));
    }
    Ok(p.out.into())
}

fn slap(c: &Chk, v: &Value) -> Result<Value> {
    let d = json!({"size": 1.3, "drop": 0.08, "squash": 0.15, "settle": 0.25, "dust": 80, "t": null});
    let Some(mut s) = own(c, v, d, "slap")?.filter(|s| !s.is_none("t")) else {
        return Err(c.fail("a slap is {t, size, drop, squash, settle, dust}, `t` the clip second it lands"));
    };
    s.nums(&[("t", Any), ("size", In(1.0, 4.0)), ("drop", In(0.0, 2.0)), ("squash", In(0.0, 0.6)), ("settle", In(0.05, 2.0))])?;
    s.int("dust", In(0.0, 400.0))?;
    Ok(s.out.into())
}

fn peel_defaults() -> Value {
    json!({"dur": 0.8, "corner": "top-right", "radius": 0.05, "back": "surface"})
}

fn peel(mut p: Table) -> Result<Table> {
    p.one_of("corner", CORNERS)?;
    p.nums(&[("t", Any), ("dur", In(0.05, 10.0)), ("radius", In(0.005, 0.5))])?;
    p.colour("back")?;
    Ok(p)
}

fn hollow(c: &Chk, v: &Value) -> Result<Value> {
    let d = json!({"at": null, "height": null, "turn": 0.0, "mirror": false, "sheen": 0.35, "dash": true, "peel": null, "t": null});
    let Some(mut h) = own(c, v, d, "hollows")?.filter(|h| !h.is_none("t")) else {
        return Err(c.fail("a hollow is {t, at, height, turn, mirror, sheen, dash, peel}, `t` the clip second whose figure it is the outline of"));
    };
    if !h.get("mirror").is_boolean() || !h.get("dash").is_boolean() {
        return Err(c.fail("a hollow's mirror and dash are true or false"));
    }
    h.what = format!("{} hollow", c.what);
    h.num("t", Ge(0.0))?;
    if !h.is_none("at") {
        h.pair("at")?;
    }
    h.num_opt("height", In(0.01, 10.0))?;
    h.nums(&[("turn", Any), ("sheen", In(0.0, 1.0))])?;
    let what = h.at("peel");
    let of = Table { out: Map::new(), pal: c.pal, what: what.clone() };
    let d = chk::joined(peel_defaults(), json!({"color": "muted", "fade": null, "t": null}));
    let p = match own(&of, h.get("peel"), d, "peel")? {
        None => Value::Null,
        Some(mut p) => {
            if p.is_none("t") {
                anyhow::bail!("{what}: needs `t`, the clip second the corner starts to lift");
            }
            p.what = what.clone();
            let mut p = peel(p)?;
            p.colour("color")?;
            if !p.is_none("fade") {
                let given = p.repr("fade");
                let [a, b] = p.pair("fade")?;
                if b <= a {
                    anyhow::bail!("{what}: fade = {given}: [from, to] clip seconds, `to` after `from`");
                }
            }
            p.out.into()
        }
    };
    h.set("peel", p);
    Ok(h.out.into())
}

fn pops() -> Value {
    json!(["love", "gold", "rose", "pine", "foam", "iris"])
}

fn tapes(c: &Chk) -> Result<Value> {
    let d = json!({"count": 6, "colors": null, "patterns": ["stripes", "dots", "gingham"], "width": 0.035, "length": 0.17, "alpha": 0.82,
                   "seed": 1});
    let Some(mut t) = own(c, c.get("tapes"), d, "tapes")? else { return Ok(Value::Null) };
    const PATTERNS: &[&str] = &["stripes", "dots", "gingham"];
    let Some(p) = names(t.get("patterns"), PATTERNS) else {
        return Err(t.fail(format_args!("patterns = {}: {}, one or a list", t.repr("patterns"), PATTERNS.join(", "))));
    };
    t.set("patterns", p);
    t.int("count", In(0.0, 24.0))?;
    if t.is_none("colors") {
        t.set("colors", pops());
    }
    t.colours("colors")?;
    t.nums(&[("width", In(0.005, 0.3)), ("length", In(0.02, 2.0)), ("alpha", In(0.0, 1.0))])?;
    t.seed()?;
    Ok(t.out.into())
}

fn scribbles(c: &Chk) -> Result<Value> {
    const SHAPES: &[&str] = &["heart", "star", "spiral", "underline", "arrow", "rabbit"];
    let d = json!({"count": 8, "shapes": SHAPES, "inks": ["text", "love"], "size": 0.05, "width": 3.5, "fps": 8.0, "wobble": 1.2, "seed": 1});
    let Some(mut s) = own(c, c.get("scribbles"), d, "scribbles")? else { return Ok(Value::Null) };
    let Some(n) = names(s.get("shapes"), SHAPES) else {
        return Err(s.fail(format_args!("shapes = {}: {}, one or a list", s.repr("shapes"), SHAPES.join(", "))));
    };
    s.set("shapes", n);
    s.int("count", In(0.0, 64.0))?;
    s.colours("inks")?;
    s.nums(&[("size", In(0.005, 1.0)), ("width", In(0.5, 40.0)), ("fps", In(0.0, 60.0)), ("wobble", In(0.0, 20.0))])?;
    s.seed()?;
    Ok(s.out.into())
}

/// Drawn shapes a sheet's doodles or a fling's take: their names, their own colours and the outline's ink.
pub fn shapes(t: &mut Table) -> Result<()> {
    let Some(n) = sprites::shapes(t.get("shapes")) else {
        return Err(t.fail(format_args!("shapes = {}: one of {}, or a list of them", t.repr("shapes"), sprites::listed())));
    };
    let own = sprites::own(&n, t, &t.what.clone())?;
    let ink = chk::colour(&json!("text"), t.pal, &t.what)?;
    t.set("shapes", n);
    t.set("own", own);
    t.set("ink", json!(ink));
    if !t.is_none("colors") {
        t.colours("colors")?;
    }
    Ok(())
}

fn times(v: &Value, what: &str) -> Result<Value> {
    let one = std::slice::from_ref(v);
    let list = if chk::is_num(v) { one } else { v.as_array().map_or(&[][..], Vec::as_slice) };
    if list.is_empty() {
        anyhow::bail!("{what}: expected clip seconds, one or a list");
    }
    let mut t = list.iter().map(|x| num(x, what, Any)).collect::<Result<Vec<_>>>()?;
    t.sort_by(f64::total_cmp);
    Ok(json!(t))
}

/// Doodles scattered round the figure (`least`: how small they may be): hopping, jumping out, peeling off, slapped on.
fn doodles(c: &Chk, v: &Value, name: &str, least: f64) -> Result<Value> {
    let all: Vec<&str> = vec!["star", "heart", "pick", "note", "sparkle", "cloud", "strawberry", "moon", "rabbit", "carrot"];
    let d = json!({"count": 10, "shapes": all, "colors": null, "size": 0.07, "vary": 0.25, "tilt": 25.0, "area": [0.03, 0.03, 0.97, 0.97],
                   "clear": [], "gap": 0.015, "hop": null, "jump": null, "peel": null, "slap": null, "seed": 1});
    // a table's drops are doodles by another name: both are said in the messages, as the drops are read
    let what = if name == "doodles" { c.what.clone() } else { format!("{} {name}", c.what) };
    let of = Table { out: Map::new(), pal: c.pal, what };
    let Some(mut d) = own(&of, v, d, "doodles")? else { return Ok(Value::Null) };
    let count = d.int("count", In(0.0, 64.0))?;
    shapes(&mut d)?;
    d.nums(&[("size", In(least, 1.0)), ("vary", In(0.0, 0.9)), ("tilt", In(0.0, 180.0))])?;
    let a = super::sky::area(d.get("area"), &d.at("area"))?;
    d.set("area", json!(a));
    let what = d.at("clear");
    let clear = d.get("clear").as_array().into_iter().flatten().map(|b| super::sky::area(b, &what)).collect::<Result<Vec<_>>>()?;
    d.set("clear", json!(clear));
    d.num("gap", Ge(0.0))?;
    d.seed()?;
    let h = hop(&d)?;
    d.set("hop", h);
    let j = jump(c, &d)?;
    d.set("jump", j);
    let p = own(&d, d.get("peel"), json!({"dur": 0.35, "radius": 0.1, "order": "shuffle", "times": null, "corner": null}), "peel")?;
    let p = match p {
        None => Value::Null,
        Some(mut p) => {
            if p.is_none("times") {
                return Err(d.fail("peel needs `times`, the clip seconds a doodle starts to come off, one each"));
            }
            p.one_of("order", &["shuffle", "given", "near", "far"])?;
            if !p.is_none("corner") {
                p.one_of("corner", CORNERS).map_err(|e| anyhow::anyhow!("{e} (default: seeded)"))?;
            }
            let t = times(p.get("times"), &p.at("times"))?;
            p.set("times", t);
            p.nums(&[("dur", In(0.05, 10.0)), ("radius", In(0.01, 1.0))])?;
            p.out.into()
        }
    };
    let s = own(&d, d.get("slap"), json!({"size": 1.3, "drop": 0.08, "squash": 0.15, "settle": 0.25, "times": null}), "slap")?;
    let s = match s {
        None => Value::Null,
        Some(mut s) => {
            if s.is_none("times") {
                return Err(d.fail("slap needs `times`, the clip seconds a doodle lands on, one each"));
            }
            let t = times(s.get("times"), &s.at("times"))?;
            s.set("times", t);
            s.nums(&[("size", In(1.0, 4.0)), ("drop", In(0.0, 2.0)), ("squash", In(0.0, 0.6)), ("settle", In(0.05, 2.0))])?;
            s.out.into()
        }
    };
    for (k, v) in [("peel", p), ("slap", s)] {
        let n = v["times"].as_array().map_or(0, Vec::len);
        if n as i64 > count {
            anyhow::bail!("{} {k}: {n} times for {count} doodles", d.what);
        }
        d.set(k, v);
    }
    Ok(d.out.into())
}

fn hop(d: &Table) -> Result<Value> {
    let defaults = json!({"height": 0.22, "dur": 0.2, "ripple": 0.03, "min_db": null, "every": 1, "times": null, "lane": null, "beats": null});
    let Some(mut h) = own(d, d.get("hop"), defaults, "hop")? else { return Ok(Value::Null) };
    h.nums(&[("height", Ge(0.0)), ("dur", Ge(0.0)), ("ripple", Ge(0.0))])?;
    if h.get("dur").as_f64() == Some(0.0) {
        return Err(h.fail("dur must be positive"));
    }
    let mut out = json!({"height": h.get("height"), "dur": h.get("dur"), "ripple": h.get("ripple")});
    if !h.is_none("beats") {
        if *h.get("beats") != json!(true) || !h.is_none("times") || !h.is_none("lane") {
            return Err(h.fail("beats = true (the timeline's beats) or `times` or a `lane`, one of them"));
        }
        (out["beats"], out["every"], out["times"]) = (true.into(), h.int("every", In(1.0, 64.0))?.into(), Value::Null);
        return Ok(out);
    }
    let one = |k: &str, v: &Value| k == "every" && v.as_f64() == Some(1.0);
    let given: Map = ["times", "lane", "min_db", "every"].iter().map(|k| (*k, h.get(k))).filter(|(k, v)| !v.is_null() && !one(k, v))
        .map(|(k, v)| (k.to_owned(), v.clone())).collect();
    let mut t = Table { out: Map::new(), pal: d.pal, what: h.what.clone() };
    t.out.extend(out.as_object().cloned().unwrap_or_default());
    t.out.extend(json!({"min_db": null, "every": 1}).as_object().cloned().unwrap_or_default());
    t.out.extend(given.iter().filter(|(k, _)| *k != "times").map(|(k, v)| (k.clone(), v.clone())));
    let mut k = Chk { t, spec: &given, kind: "hop" };
    k.hits(true)?;
    k.set("beats", false);
    Ok(k.t.out.into())
}

fn jump(c: &Chk, d: &Table) -> Result<Value> {
    let defaults = json!({"from": "figure", "dur": 0.5, "stagger": 0.06, "height": 0.8, "spin": 120.0, "t": null});
    let Some(mut j) = own(d, d.get("jump"), defaults, "jump")? else { return Ok(Value::Null) };
    if j.is_none("t") {
        return Err(d.fail("jump needs `t`, the clip second they leave from under the figure"));
    }
    if j.str("from") != "figure" {
        j.pair("from")?;
    } else if c.spec.get("objects").is_none_or(Value::is_null) {
        return Err(d.fail("jump from \"figure\" needs the sheet's `objects`: give `from = [x, y]`"));
    }
    j.nums(&[("t", Any), ("dur", In(0.05, 5.0)), ("stagger", In(0.0, 5.0)), ("height", In(0.0, 4.0)), ("spin", Any)])?;
    Ok(j.out.into())
}

/// The drops that jump from a table's touch: doodles of their own keys, and how far they `reach`.
fn drops(c: &Chk) -> Result<Value> {
    let none = Map::new();
    let given = c.spec.get("drops").unwrap_or(&Value::Null);
    let v = match given {
        Value::Null | Value::Bool(false) => return Ok(Value::Null),
        Value::Bool(true) => &none,
        Value::Object(m) => m,
        _ => return Err(c.fail(format_args!("drops = {}: expected a table (the doodles' keys and `reach`) or false", given.repr()))),
    };
    if c.spec.get("clip").is_none_or(Value::is_null) {
        return Err(c.fail("drops belong to a table: give its `clip`"));
    }
    let has = |k: &str| v.get(k).is_some_and(|v| !v.is_null());
    if table::list(c.spec.get("touch")).is_empty() && !(has("jump") && has("area")) {
        return Err(c.fail("drops jump from a touch and land round it: give `touch` (or their own `jump` and `area`)"));
    }
    let reach = num(v.get("reach").unwrap_or(&json!(0.07)), &c.at("drops reach"), In(0.001, 2.0))?;
    let mut own = chk::over(json!({"count": 8, "shapes": ["drop"], "size": 0.014, "vary": 0.3, "gap": 0.004}), v);
    own.shift_remove("reach");
    let mut d = doodles(c, &own.into(), "drops", 5e-4)?;
    (d["reach"], d["own_area"]) = (reach.into(), has("area").into());
    if d["jump"].is_null() {
        d["jump"] = json!({"from": null, "dur": 0.5, "stagger": 0.06, "height": 0.8, "spin": 120.0, "t": null});
    }
    Ok(d)
}

impl Sheet {
    /// The frames whose figure stays on the sheet: each hollow's, and the one it is peeled from.
    pub fn frozen(&self, fps: f64, frame0: i64) -> impl Iterator<Item = i64> {
        self.hollows.iter().map(|h| h.t).chain(self.peel.as_ref().map(|p| p.t)).map(move |t| super::frame_of(t, fps, frame0))
    }
}

/// A sticker as a slap has it: its size, how squashed it is across and down, how high it is lifted (0..1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Slapped {
    pub scale: f64,
    pub across: f64,
    pub down: f64,
    pub lift: f64,
}

pub fn lifted(s: PostShadow, lift: f64) -> PostShadow {
    let [far, soft, faint] = LIFTED;
    PostShadow { offset: s.offset.map(|v| v * (1.0 + far * lift)), blur: s.blur * (1.0 + soft * lift), alpha: s.alpha * (1.0 - faint * lift.min(1.0)), ..s }
}

/// The squash a doodle lands with off a jump or a hop, and how long it takes to settle.
pub const LAND: [f64; 2] = [0.16, 0.16];
/// How long a slap's dust flies, seconds.
pub const DUST_LIFE: f64 = 0.45;
/// How much farther, softer and fainter the shadow of a sticker lifted by 1 falls.
const LIFTED: [f64; 3] = [3.0, 1.5, 0.35];

/// How a slap at `t` has the sticker: it falls onto the table, is squashed, and springs back.
pub fn slapped(slaps: &[Slap], t: f64) -> Slapped {
    let rest = Slapped { scale: 1.0, across: 1.0, down: 1.0, lift: 0.0 };
    let Some(first) = slaps.first() else { return rest };
    let s = slaps.iter().rev().find(|s| t >= s.t - s.drop).unwrap_or(first);
    let u = t - s.t;
    if u < 0.0 {
        let e = if s.drop <= 0.0 || u < -s.drop { 0.0 } else { ((u + s.drop) / s.drop).powi(2) };
        return Slapped { scale: s.size + (1.0 - s.size) * e, lift: 1.0 - e, ..rest };
    }
    let q = spring(u, s.squash, s.settle);
    let q = if q >= 0.0 { q } else { 0.35 * q };
    let down = 1.0 - q;
    Slapped { scale: 1.0 + 0.15 * (-q).max(0.0), across: 1.0 / down, down, lift: 0.0 }
}

/// A squash `u` seconds on: it peaks at `squash`, swings back, and is still after `settle`.
pub fn spring(u: f64, squash: f64, settle: f64) -> f64 {
    if u <= 0.0 || u >= settle || squash <= 0.0 {
        return 0.0;
    }
    let w = 2.0 * PI / (0.52 * settle);
    let tau = settle / 4.5;
    let peak = (w * tau).atan() / w;
    let norm = (-peak / tau).exp() * (w * peak).sin();
    let fade = 1.0 - smooth((u / settle - 0.8) / (1.0 - 0.8));
    squash * (-u / tau).exp() * (w * u).sin() / norm * fade
}

/// The rim of a sticker `thin` px wide drawn from distances: the squares of px (from 0) inside it and by its edge.
fn bare(thin: f64) -> Option<post::Bare> {
    let r = (0.5 * thin) as f32;
    if 0.5 * thin < 1.0 {
        return None;
    }
    let n = (0.5 * thin + 0.5).ceil() as u32 + 2;
    let mut d = (0..n * n).map(|i| (i as f32).sqrt());
    let core = d.clone().position(|d| d > r).unwrap_or(0) as u32;
    let near = d.rposition(|d| d <= (0.5 * thin + 0.5) as f32).unwrap_or(0) as u32;
    Some(post::Bare { core, near })
}

impl Sheet {
    /// Whether anything lies on the desk but the figure's sticker.
    fn furnished(&self) -> bool {
        self.paper.is_some() || !self.hollows.is_empty() || self.doodles.as_ref().is_some_and(|d| d.count > 0) || self.tapes.as_ref().is_some_and(|t| t.count > 0)
            || self.scribbles.as_ref().is_some_and(|s| s.count > 0) || self.peel.is_some() || self.slap.iter().any(|s| s.dust > 0.0)
    }

    /// Its sticker as it lies on frame `g`, cut from files alone, without its shadow and its zaps. None: it lays none there.
    pub fn sticker(&self, cx: &FrameFx, fx: &Fx, g: i64) -> Result<Option<post::Sheet>> {
        if !(fx.f0..fx.f1).contains(&g) {
            return Ok(None);
        }
        let mut ops = Vec::new();
        self.live(&Draw { cx, fx, sheet: self }, g, 1.0, None, &mut ops)?;
        let Some(Op::Sheet(mut s)) = ops.pop() else { return Ok(None) };
        s.figure.plate = match s.figure.plate.take().or_else(|| cx.frame(g)) {
            None => return Ok(None),
            p => p,
        };
        Ok(Some(post::Sheet { zaps: None, shadow: None, ..s }))
    }

    /// The map that lays the figure's frame on `frame`, the desk's drift with it, and how far it is lifted.
    pub fn lies(&self, cx: &FrameFx, fx: &Fx, frame: i64) -> Result<(Affine, f64)> {
        if self.clip.is_some() {
            return tabledraw::figure(cx, fx, self, frame);
        }
        let t = cx.t(frame);
        let (map, slap) = self.figure_map(cx, fx, t)?;
        Ok((compose(&self.desk(cx, t), &map), slap.lift))
    }

    /// The figure's sticker on `frame`, cut from the picture `kept`, or coming off the desk.
    fn live(&self, on: &Draw, frame: i64, s: f64, kept: Option<(String, i64)>, out: &mut Vec<Op>) -> Result<bool> {
        let (cx, fx) = (on.cx, on.fx);
        let t = cx.t(frame);
        let peel = self.peel.as_ref();
        if fx.objects.is_empty() || frame < cx.frame0 || peel.is_some_and(|p| t >= p.t + p.dur) {
            return Ok(true);
        }
        let layer = cx.figure(fx, 0, frame)?;
        let plate = fx.shot.as_ref().map(|s| cx.reads.plate(s, frame)).transpose()?;
        let (map, lift) = self.lies(cx, fx, frame)?;
        let edge = self.figure.edge.as_ref();
        let pull = peel.and_then(|p| Some(on.pull(p, p.through(t)?)));
        let shadow = masked::shadow(cx, &self.figure.shadow).filter(|_| pull.is_none()).map(|s| lifted(s, lift));
        out.push(Op::Sheet(post::Sheet {
            figure: Cutout { layer, plate, warp: Some(warp(&map, cx.size)) },
            edge: edge.map(|e| PostEdge { color: f32s(e.edge.color), width: e.edge.width * cx.px }),
            bare: edge.and_then(|e| bare(e.thin * cx.px)),
            shadow,
            strength: s,
            zaps: super::zap::of(cx, fx.index, frame)?,
            kept,
            fill: None,
            pull,
        }));
        Ok(true)
    }

    /// How the table has drifted under the camera at `t`: the map of all that lies on it.
    pub fn desk(&self, cx: &FrameFx, t: f64) -> Affine {
        self.adrift(cx, t, 1.0)
    }

    /// The same, `share` of the way.
    pub fn adrift(&self, cx: &FrameFx, t: f64, share: f64) -> Affine {
        let [w, h] = cx.wh();
        let c = [(w - 1.0) / 2.0, (h - 1.0) / 2.0];
        let mut at = [0.0; 3];
        if let Some(d) = self.drift.as_ref().filter(|d| d.amount > 0.0 || d.turn > 0.0) {
            let p = Rng::new([self.seed, 5]).uniforms(0.0, 2.0 * PI, 3);
            let w = 2.0 * PI * d.speed;
            at = [d.amount * (w * t + p[0]).sin(), 0.8 * d.amount * (1.37 * w * t + p[1]).sin(), d.turn * (0.83 * w * t + p[2]).sin()].map(|v| v * share);
        }
        let (s, k) = at[2].to_radians().sin_cos();
        [[k, s, c[0] + at[0] * h - (k * c[0] + s * c[1])], [-s, k, c[1] + at[1] * h - (-s * c[0] + k * c[1])]]
    }

    /// Where the figure's sticker lies on the table at `t`, and how a slap has it.
    pub fn figure_map(&self, cx: &FrameFx, fx: &Fx, t: f64) -> Result<(Affine, Slapped)> {
        let f = &self.figure;
        let map = cx.pose_at(fx, &f.stand, t)?.unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let s = slapped(&self.slap, t);
        if (s.scale, s.across, s.down) == (1.0, 1.0, 1.0) {
            return Ok((map, s));
        }
        let c = carried(&map, cx.middle(fx)?);
        let (kx, ky) = (s.scale * s.across, s.scale * s.down);
        Ok((compose(&[[kx, 0.0, c[0] - kx * c[0]], [0.0, ky, c[1] - ky * c[1]]], &map), s))
    }

    /// Where a point of the figure's own frame is seen at frame `g` (between two too), the table as it lies at `t`.
    pub fn carry(&self, cx: &FrameFx, fx: &Fx, g: f64, t: f64) -> Result<Affine> {
        let (map, _) = self.figure_map(cx, fx, (g - cx.frame0 as f64) / cx.fps)?;
        Ok(compose(&self.desk(cx, t), &map))
    }
}

/// The sheet entry named `name` in this output.
pub fn named<'a>(cx: &FrameFx<'a>, name: &str) -> Option<(&'a Fx, &'a Sheet)> {
    cx.fxs.iter().find_map(|&s| match &*s.body {
        Body::Sheet(b) if s.name.as_deref() == Some(name) => Some((s, b)),
        _ => None,
    })
}
