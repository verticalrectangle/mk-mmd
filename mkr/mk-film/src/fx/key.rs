//! A colour of the picture keyed out and pushed too far: a video, a colour, a sky or the frame before burning through in
//! colour fringes and crushed steps, opening from a point, an edge or a figure's outline.

use std::sync::OnceLock;

use anyhow::{Context, Result};
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::np;
use mk_base::pyjson::{self, Repr};
use mk_base::rng::Rng;
use mkr_post::fx::mend::Mend;
use mkr_post::fx::footage::Clip as Fitted;
use mkr_post::fx::pixelsort::Mask as Inside;
use mkr_post::fx::{Op, key as post};

use super::chk::{self, Any, Chk, In, Map, Table, num};
use super::curve::{self, Curve};
use super::grade::{self, True, View};
use super::onquad::{self, On};
use super::parts::{self, Center, Rgb, keyed};
use super::run::{Film, Setup, Shot, Stem, missing, once, round};
use super::{At, Clock, Figure, FrameFx, Fx, Mask, Plan, Point, Spec, f32s, skydraw};

#[derive(Debug, Clone, Deserialize)]
pub struct Key {
    pub color: Option<Rgb>,
    /// The colours it keys in turn, picked from the picture or given.
    pub colors: Option<Vec<ColorKey>>,
    pub space: String,
    pub tolerance: Vec<[f64; 2]>,
    pub soft: f64,
    pub split: Rgb,
    pub bands: u32,
    pub burn: i64,
    pub fade: f64,
    /// What shows through: "clip", "back", "delay", "sky", "mend" or "plate".
    pub source: String,
    pub clip: Option<String>,
    #[serde(rename = "in")]
    pub start: f64,
    pub rate: f64,
    #[serde(rename = "loop")]
    pub looped: bool,
    pub focus: [f64; 2],
    pub mirror: bool,
    pub back: Option<Rgb>,
    pub delay: i64,
    pub gain: Rgb,
    pub spill: Option<Spill>,
    pub follow: Option<Follow>,
    pub pump: f64,
    pub decay: f64,
    pub mask: Option<Mask>,
    pub center: Option<Center>,
    pub spread: f64,
    pub edge: Option<String>,
    pub target: Option<Center>,
    pub angle: f64,
    pub reach: Option<Vec<[f64; 2]>>,
    pub block: f64,
    pub noise: Option<Noise>,
    pub ember: Option<Ember>,
    pub sky: Option<String>,
    pub view: Option<Vec<View>>,
    pub grade: Option<True>,
    pub plate: Option<String>,
    pub drift: Option<Drift>,
    /// True: the figure of `objects`; else patterns of its own.
    pub outline: Option<Outline>,
    pub sample: String,
    pub on: Option<On>,
    pub grow: f64,
}

impl Spec for Key {
    const KEYS: &'static [&'static str] = &["angle", "back", "bands", "block", "burn", "center", "clip", "color",
        "decay", "delay", "drift", "edge", "ember", "every", "fade", "focus", "follow", "gain", "grade", "grow", "in",
        "lane", "loop", "mask", "mend", "min_db", "mirror", "noise", "objects", "on", "outline", "plate", "pump",
        "rate", "reach", "sample", "sky", "soft", "space", "spill", "split", "spread", "target", "times", "tolerance",
        "view"];

    fn defaults() -> Value {
        chk::joined(
            json!({"color": "base", "space": "rgb", "tolerance": 0.15, "soft": 0.1, "split": 0.0, "bands": 0, "burn":
                  0, "fade": 0.7, "in": 0.0, "rate": 1.0, "loop": false, "focus": [0.5, 0.5], "mirror": false, "back":
                  null, "delay": 0, "gain": [1.0, 1.0, 1.0], "spill": null, "follow": null, "pump": 0.0, "decay":
                  0.25, "min_db": null}),
            json!({"every": 1, "mask": null, "center": null, "spread": 0.0, "edge": null, "target": null, "angle":
                  30.0, "reach": null, "block": 0.0, "noise": null, "ember": null, "sky": null, "view": null, "grade":
                  null, "mend": null, "plate": null, "drift": null, "outline": null, "sample": "smooth", "on": null,
                  "grow": 0.0}),
        )
    }

    fn check(c: &mut Chk) -> Result<()> {
        color(c)?;
        c.one_of("space", &["rgb", "chroma", "luma"])?;
        c.keys("tolerance")?;
        c.nums(&[("soft", In(0.0, 2.0)), ("spread", In(0.0, 200.0))])?;
        sample(c, "its clip is")?;
        front(c)?;
        let s = c.get("split").clone();
        let what = c.at("split");
        let lim = In(-1.0, 1.0);
        let split = match s.as_array().map(Vec::as_slice) {
            _ if chk::is_num(&s) => {
                let s = num(&s, &what, lim)?;
                [s, 0.0, -s]
            }
            Some([r, g, b]) => [num(r, &what, lim)?, num(g, &what, lim)?, num(b, &what, lim)?],
            _ => return Err(c.fail(format_args!("split = {}: expected a number or [red, green, blue] tolerance offsets", s.repr()))),
        };
        c.set("split", json!(split));
        c.int("bands", In(0.0, 64.0))?;
        c.int("burn", In(0.0, 60.0))?;
        c.num("fade", In(0.0, 1.0))?;
        source(c)?;
        let g = c.get("gain").clone();
        let Some([r, gr, b]) = g.as_array().map(Vec::as_slice) else {
            return Err(c.fail(format_args!("gain = {}: expected [red, green, blue] multipliers", g.repr())));
        };
        let (what, lim) = (c.at("gain"), In(0.0, 8.0));
        c.set("gain", json!([num(r, &what, lim)?, num(gr, &what, lim)?, num(b, &what, lim)?]));
        spill(c)?;
        follow(c)?;
        let pump = c.num("pump", In(-2.0, 2.0))?;
        c.num("decay", In(0.01, 10.0))?;
        c.hits(false)?;
        let hits = c.get("times").as_array().is_some_and(|t| !t.is_empty()) || !c.is_none("lane");
        if pump != 0.0 && !hits {
            return Err(c.fail("a pump widens the key on the hits: give `times` or a `lane`"));
        }
        if pump == 0.0 && hits {
            return Err(c.fail("hits (`times`, `lane`) pump the key: give the `pump` (tolerance added on a hit)"));
        }
        let own = *c.get("outline") == json!(true);
        c.mask(own)?;
        let mend = c.str("source") == "mend";
        if mend && (*c.get("mend") != json!(true) || c.str("mask") != "figure") {
            return Err(c.fail("mend = true fills the figure in from round it (a wire taken out): give mask = \"figure\" and its `objects`"));
        }
        c.num("block", In(0.0, 256.0))?;
        if let Some(mut n) = own_table(c, "noise", json!({"amount": 0.05, "size": 24.0, "rate": 6.0, "seed": 1}))? {
            n.nums(&[("amount", In(0.0, 2.0)), ("size", In(1.0, 2000.0)), ("rate", In(0.0, 60.0))])?;
            n.seed()?;
            c.set("noise", n.out);
        }
        if let Some(mut e) = own_table(c, "ember", json!({"colors": ["gold", "rose", "love"], "width": 0.012, "reach": 0.12, "glow": 0.6}))? {
            let cols = e.get("colors").as_array().filter(|a| (1..=4).contains(&a.len()));
            let Some(cols) = cols else {
                return Err(c.fail(format_args!("ember colors = {}: 1 to 4 colours, the one nearest the hole first", e.repr("colors"))));
            };
            let what = e.at("colors");
            let cols = cols.iter().map(|v| chk::colour(v, e.pal, &what)).collect::<Result<Vec<_>>>()?;
            e.set("colors", json!(cols));
            e.nums(&[("width", In(1e-4, 1.0)), ("reach", In(1e-3, 2.0)), ("glow", In(0.0, 4.0))])?;
            c.set("ember", e.out);
        }
        drift(c)?;
        let given = |k: &str| !c.is_none(k);
        if given("outline") && given("ember") {
            return Err(c.fail("an outline front opens round the figure, an ember burns round a hole: one or the other"));
        }
        if given("drift") && given("ember") {
            return Err(c.fail("a drift moves the planes apart and an ember burns round the hole: one or the other"));
        }
        if mend && (given("drift") || given("outline")) {
            return Err(c.fail("a mend is drawn on the CPU, a drift and an outline front by mkr-post alone: one or the other"));
        }
        Ok(())
    }

    fn timed(m: &mut Map, clock: &Clock) -> Result<()> {
        for k in m.get_mut("colors").and_then(Value::as_array_mut).into_iter().flatten() {
            let at = |k: &Value, key: &str| k[key].as_f64().unwrap_or(0.0);
            let (t, travel) = (at(k, "t"), at(k, "travel"));
            let frame = if k["pick"].is_null() { Value::Null } else { clock.frame(at(k, "at")).into() };
            (k["tf"], k["go"], k["frame"]) = (clock.frame(t).into(), clock.frame(t - travel).into(), frame);
        }
        Ok(())
    }
}

impl Plan for Key {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let grown = self.grown();
        if grown && self.grow > 0.0 {
            anyhow::bail!("fx {} (key): `grow` widens a plain key's matte; a grown key (edge, target, reach, noise, ember, sky, view, grade, mend, \
                           outline, a block, moving colours) has its own front", fx.index);
        }
        let cell = if grown { self.cell(cx.px) } else { 1 };
        let t = cx.t(frame);
        let s = fx.share(t);
        if s <= 0.0 {
            return Ok(true);
        }
        let mut trail = Vec::with_capacity(self.burn as usize);
        for j in 1..=self.burn {
            let g = frame - j;
            let Some(path) = cx.frame(g) else { continue };
            let (tol, centre) = self.reaches(cx, fx, g)?;
            let factor = (self.fade.powi(j as i32) / 255.0) as f32;
            // keyed in its own colour, where that changes
            let color = if self.colors.as_ref().is_some_and(|c| c.len() > 1) { Some(self.color_at(cx, fx, g)?.map(|v| v as f32)) } else { None };
            trail.push(post::Trail {
                path, tol, centre, factor,
                grid: if grown { Some(self.grid(cx, fx, g, cell)?) } else { None },
                color,
                refs: color.map(refs),
                figure: if self.rounds(cell) { Some(cx.figure(fx, 0, g)?) } else { None },
            });
        }
        let Some((back, clip)) = self.behind(cx, fx, frame)? else { return Ok(false) };
        let col = self.color_at(cx, fx, frame)?.map(|v| v as f32);
        let (tol, centre) = self.reaches(cx, fx, frame)?;
        let grown = if grown {
            let ember = match &self.ember {
                None => None,
                Some(e) => Some(self.burning(cx, fx, e, frame, cell)?),
            };
            let round = self.rounds(cell).then(|| rounded(cx, col));
            Some(post::Grown { cell, grid: self.grid(cx, fx, frame, cell)?, spread: self.spread as f32, ember, third: (1.0 / 3.0) as f32, luma: LUMA,
                               green: (1.0 / f64::from(LUMA[1])) as f32, round })
        } else {
            None
        };
        out.push(Op::Key(post::Key {
            space: SPACES.iter().position(|s| *s == self.space).unwrap_or(0) as u32,
            color: col,
            refs: refs(col),
            tol,
            centre,
            split: f32s(self.split),
            soft: self.soft as f32,
            spread: (self.spread / cx.wh()[1]) as f32,
            inv: (self.soft > 0.0).then(|| (1.0 / self.soft) as f32),
            bands: self.bands,
            bscale: if self.bands > 0 { (1.0 / f64::from(self.bands)) as f32 } else { 0.0 },
            gain: f32s(self.gain),
            back,
            clip,
            trail,
            spill: self.spill.as_ref().map(|s| post::Spill {
                color: f32s(s.color),
                amount: s.amount as f32,
                edge: (self.soft + s.reach) as f32,
                inv: (1.0 / s.reach) as f32,
            }),
            mask: match self.mask {
                None => None,
                Some(m) => Some(Inside { figure: cx.figure(fx, 0, frame)?, inside: m == Mask::Figure }),
            },
            s: f32s([s, 1.0 - s]),
            grown,
            drift: match &self.drift {
                None => None,
                Some(d) => Some(d.on(cx, &self.kept(cx, fx)?.drift, frame)),
            },
            grow: (self.grow * cx.px) as f32,
        }));
        Ok(true)
    }

    fn looked_at(&self) -> Vec<i64> {
        self.colors.iter().flatten().filter(|k| k.pick.is_some()).filter_map(|k| k.frame).collect()
    }

    fn prepare(&self, cx: &Setup, _: &Fx) -> Result<Film> {
        let picks = self.colors.iter().flatten().map(|_| OnceLock::new()).collect();
        let drift = self.drift.as_ref().and_then(|d| d.curve.as_ref()).map_or(Vec::new(), |c| c.levels(cx.out.fps));
        Ok(Film::Any(Box::new(Kept { levels: OnceLock::new(), picks, drift })))
    }

    fn sources(&self, _: &Fx, at: &At, out: &mut Vec<i64>) -> Result<()> {
        out.extend((1..=self.burn).map(|j| at.frame - j));
        let mut add = |g: i64| {
            if !out.contains(&g) {
                out.push(g);
            }
        };
        if self.source == "delay" {
            add(at.frame - self.delay);
        }
        self.picks(at.frame).into_iter().flatten().for_each(add);
        Ok(())
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(self.center.as_ref().and_then(|c| Point::of("", c)));
        if let Some(on) = &self.on {
            onquad::points(&on.object, "q", out);
        }
        out.extend(self.target.as_ref().and_then(|t| Point::of("a", t)));
        let picks = self.colors.iter().flatten().enumerate();
        out.extend(picks.filter_map(|(j, k)| Point::of(&format!("p{j}"), k.pick.as_ref()?)));
    }

    fn uses_figure(&self, _: &Fx) -> bool {
        self.mask.is_some() || self.outline == Some(Outline::Own(true))
    }

    fn figures(&self, out: &mut Vec<Figure>) {
        if let Some(Outline::Other(o)) = &self.outline {
            out.push(Figure { objects: o.clone(), shot: None });
        }
    }

    fn held(&self, _: &Fx, frame: i64) -> bool {
        self.colors.iter().flatten().any(|k| k.frame == Some(frame))
    }

    fn points_before(&self) -> bool {
        self.spread > 0.0 && self.burn > 0
    }
}

const SOURCES: &[&str] = &["clip", "back", "delay", "sky", "mend", "plate"];
pub const STEMS: &[&str] = &["drums", "bass", "other", "vocals", "mix"];

/// A colour keyed from a second on: given, or picked from the picture under a point.
#[derive(Debug, Clone, Deserialize)]
pub struct ColorKey {
    pub t: f64,
    pub color: Option<Rgb>,
    pub pick: Option<Center>,
    pub at: Option<f64>,
    pub size: Option<f64>,
    pub travel: f64,
    /// The frames of `t`, of the second it sets off, and of the pick.
    #[serde(default)]
    pub tf: i64,
    #[serde(default)]
    pub go: i64,
    #[serde(default)]
    pub frame: Option<i64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Spill {
    pub color: Rgb,
    pub amount: f64,
    pub reach: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Follow {
    pub stem: String,
    pub timeline: String,
    pub amount: f64,
    pub smooth: f64,
    pub range: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Noise {
    pub amount: f64,
    pub size: f64,
    pub rate: f64,
    pub seed: i64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Ember {
    pub colors: Vec<Rgb>,
    pub width: f64,
    pub reach: f64,
    pub glow: f64,
}

/// The colour planes drifting apart.
#[derive(Debug, Clone, Deserialize)]
pub struct Drift {
    pub distance: Vec<[f64; 2]>,
    pub turn: Vec<[f64; 2]>,
    pub angles: [f64; 3],
    pub curve: Option<Curve>,
    pub steps: Vec<f64>,
    pub step: f64,
    pub trail: Option<Trail>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Trail {
    pub count: i64,
    pub every: i64,
    pub fade: f64,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum Outline {
    Own(bool),
    Other(Vec<String>),
}

/// `sample`: how a clip is scaled.
pub fn sample(c: &Chk, which: &str) -> Result<()> {
    if matches!(c.str("sample"), "smooth" | "nearest") {
        return Ok(());
    }
    Err(c.fail(format_args!("sample = {}: one of 'smooth', 'nearest' (how {which} scaled: smooth, or each pixel the clip's nearest, a \
                             game's pixels kept hard)", c.repr("sample"))))
}

/// The table `key` over its defaults (true: those; false: none).
fn own_table<'a>(c: &mut Chk<'a>, key: &str, defaults: Value) -> Result<Option<Table<'a>>> {
    let none = Map::new();
    let known: Vec<&str> = defaults.as_object().into_iter().flatten().map(|(k, _)| k.as_str()).collect();
    let v = c.get(key).clone();
    let m = match &v {
        Value::Null | Value::Bool(false) => {
            c.set(key, Value::Null);
            return Ok(None);
        }
        Value::Bool(true) => Some(&none),
        v => v.as_object().filter(|m| chk::extra(m, &known).is_none()),
    };
    let Some(m) = m else {
        return Err(c.fail(format_args!("{key} = {}: expected true or {{{}}}", v.repr(), known.join(", "))));
    };
    Ok(Some(c.sub(key, defaults.clone(), m)))
}

fn color(c: &mut Chk) -> Result<()> {
    let v = c.get("color").clone();
    let from = c.num("from", Any)?;
    let to = c.num("to", Any)?;
    let one;
    let keys: Vec<&Map> = if let Some(m) = v.as_object() {
        one = chk::over(json!({"t": from}), m);
        vec![&one]
    } else {
        match v.as_array().filter(|a| !a.is_empty()).and_then(|a| a.iter().map(Value::as_object).collect()) {
            Some(keys) => keys,
            None => {
                c.colour("color")?;
                c.set("colors", Value::Null);
                return Ok(());
            }
        }
    };
    let what = c.at("color");
    let fail = |m: String| Err(c.fail(format_args!("color: {m}")));
    let mut out = Vec::with_capacity(keys.len());
    for k in keys {
        if let Some(e) = chk::extra(k, &["t", "color", "pick", "at", "size", "travel"]) {
            return fail(format!("unknown keys {e} (known: t, color, pick, at, size, travel)"));
        }
        let Some(t) = k.get("t") else { return fail(format!("{} has no `t` (clip seconds)", Value::Object(k.clone()).repr())) };
        if k.contains_key("color") == k.contains_key("pick") {
            return fail("a key is a `color` or a `pick` from the picture, one of them".into());
        }
        let t = num(t, &format!("{what} t"), Any)?;
        let or = |key: &str, d: f64| k.get(key).cloned().unwrap_or(json!(d));
        let mut key = json!({"t": t, "color": null, "pick": null, "at": null, "size": null,
                             "travel": num(&or("travel", 0.0), &format!("{what} travel"), In(0.0, 60.0))?});
        if let Some(v) = k.get("color") {
            let lone: Vec<&str> = ["at", "size"].into_iter().filter(|x| k.contains_key(*x)).collect();
            if !lone.is_empty() {
                return fail(format!("{} are a pick's", lone.join(", ")));
            }
            key["color"] = json!(chk::colour(v, c.pal, &what)?);
        } else {
            key["pick"] = chk::center(&k["pick"], &format!("{what} pick"))?;
            let at = num(&or("at", t.max(from)), &format!("{what} at"), Any)?;
            if !(from - 1e-9 <= at && at < to) {
                let g = pyjson::g;
                return fail(format!("a pick reads the cut's frame at {}, outside the key's span ({}..{}): give an `at` inside it", g(at), g(from), g(to)));
            }
            key["at"] = at.into();
            key["size"] = num(&or("size", 9.0), &format!("{what} size"), In(1.0, 200.0))?.into();
        }
        out.push((t, key));
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    if out.windows(2).any(|w| w[0].0 == w[1].0) {
        return fail("two keys at the same second".into());
    }
    let out: Vec<Value> = out.into_iter().map(|k| k.1).collect();
    c.set("color", Value::Null);
    c.set("colors", out);
    Ok(())
}

/// Where a key with a `spread` opens from.
fn front(c: &mut Chk) -> Result<()> {
    let given = |c: &Chk, keys: &[&'static str]| keys.iter().copied().find(|k| c.given(k));
    if c.get("spread").as_f64() == Some(0.0) {
        if let Some(k) = given(c, &["center", "edge", "target", "reach", "angle", "outline"]) {
            return Err(c.fail(format_args!("{k} is where a key with a `spread` opens from: give the spread (tolerance lost for every \
                                            frame height past its front)")));
        }
        return Ok(());
    }
    if !c.is_none("outline") {
        let o = c.get("outline").clone();
        if o != json!(true) {
            let Some(names) = chk::names(&o) else {
                return Err(c.fail(format_args!("outline = {}: true (the figure of `objects`) or object patterns of its own: the front \
                                                runs out from that figure's outline", o.repr())));
            };
            c.set("outline", names);
        }
        if let Some(k) = given(c, &["center", "edge", "target", "angle"]) {
            return Err(c.fail(format_args!("an outline front runs out from the figure: leave out {k}")));
        }
    } else {
        if !c.is_none("edge") {
            c.one_of("edge", &["top", "bottom", "left", "right"])?;
            if let Some(k) = given(c, &["center", "target"]) {
                return Err(c.fail(format_args!("a front runs in from an `edge` or opens from a `center`: leave out {k}")));
            }
        } else {
            if c.is_none("center") {
                c.set("center", json!([0.5, 0.5]));
            }
            c.center("center")?;
        }
        if !c.is_none("target") {
            c.center("target")?;
            c.num("angle", In(0.5, 179.0))?;
        } else if c.given("angle") {
            return Err(c.fail("angle is a wedge's, aimed at a `target`: give the target"));
        }
    }
    if !c.is_none("reach") {
        c.keys("reach")?;
    }
    Ok(())
}

fn source(c: &mut Chk) -> Result<()> {
    let zero = |v: &Value| v.is_null() || v.as_f64() == Some(0.0) || *v == json!(false);
    let given: Vec<&str> = SOURCES.iter().copied().filter(|k| c.spec.get(*k).is_some_and(|v| !zero(v))).collect();
    let [src] = given[..] else {
        let not = if given.is_empty() { String::new() } else { format!(", not {}", given.join(" and ")) };
        return Err(c.fail(format_args!("give one of `clip` (a video), `back` (a colour), `delay` (frames before), `sky` (a sky's name), \
                                        `mend` (true: the picture mended across the figure) or `plate` (a shot's name: its picture on \
                                        the same frame) for what shows through the key{not}")));
    };
    c.set("source", src);
    if src == "clip" {
        parts::clip_keys(c)?;
        seen(c)?;
    } else {
        let mut loose: Vec<&str> = ["in", "rate", "loop", "focus", "mirror", "view", "grade", "on"].into_iter().filter(|k| c.given(k)).collect();
        if !loose.is_empty() {
            loose.sort_unstable();
            return Err(c.fail(format_args!("{} are a clip's: give the `clip` or none of them", loose.join(", "))));
        }
    }
    let blank = |c: &Chk, k: &str| c.str(k).trim().is_empty();
    match src {
        "back" => c.colour("back"),
        "delay" => c.int("delay", In(1.0, 600.0)).map(drop),
        "sky" if blank(c, "sky") => Err(c.fail(format_args!("sky = {}: the `name` of a `kind = \"sky\"` entry", c.repr("sky")))),
        "plate" if blank(c, "plate") => {
            Err(c.fail(format_args!("plate = {}: the name of a [[shot]] (its picture on the same frame)", c.repr("plate"))))
        }
        _ => Ok(()),
    }
}

/// How a key's clip is seen: on an object, by a view, in its own colours.
fn seen(c: &mut Chk) -> Result<()> {
    let on = onquad::check(c.get("on"), &c.what)?;
    c.num("grow", In(0.0, 32.0))?;
    let both = |c: &Chk, keys: &[&'static str]| keys.iter().copied().filter(|k| c.given(k)).collect::<Vec<_>>().join(", ");
    if !on.is_null() {
        let b = both(c, &["focus", "mirror", "view"]);
        if !b.is_empty() {
            return Err(c.fail(format_args!("{b}: `on` lays the clip on its object in the frame: leave them out")));
        }
    }
    c.set("on", on);
    if !c.is_none("view") {
        let b = both(c, &["focus", "mirror"]);
        if !b.is_empty() {
            return Err(c.fail(format_args!("{b}: a `view` places the clip in the frame: leave them out")));
        }
        let v = grade::view(c.get("view"), &c.what)?;
        c.set("view", v);
    }
    if !c.is_none("grade") {
        if !c.get("grade").is_object() {
            return Err(c.fail(format_args!("grade = {}: a table of a true-colour grade's keys (floor, saturation, gamma, gain)", c.repr("grade"))));
        }
        let g = grade::true_grade(c.get("grade"), c.pal, &c.at("grade"))?;
        c.set("grade", g);
    }
    Ok(())
}

fn spill(c: &mut Chk) -> Result<()> {
    let v = c.get("spill").clone();
    if v.is_null() {
        return Ok(());
    }
    let alone = json!({"color": v}).as_object().cloned().unwrap_or_default();
    let m = v.as_object().unwrap_or(&alone);
    if chk::extra(m, &["color", "amount", "reach"]).is_some() || !m.contains_key("color") {
        return Err(c.fail(format_args!("spill = {}: expected a colour or {{color, amount, reach}}", v.repr())));
    }
    let mut s = c.sub("spill", json!({"amount": 0.5, "reach": 0.15}), m);
    let col = chk::colour(s.get("color"), s.pal, &s.what)?;
    s.set("color", json!(col));
    s.nums(&[("amount", In(0.0, 1.0)), ("reach", In(0.001, 2.0))])?;
    c.set("spill", s.out);
    Ok(())
}

fn follow(c: &mut Chk) -> Result<()> {
    let (v, none) = (c.get("follow").clone(), Map::new());
    let m = match &v {
        Value::Null => return Ok(()),
        Value::Bool(true) => &none,
        Value::Object(m) => m,
        _ => return Err(c.fail(format_args!("follow = {}: expected true or {{stem, amount, smooth, range, timeline}}", v.repr()))),
    };
    const KNOWN: &[&str] = &["stem", "amount", "smooth", "range", "timeline"];
    if let Some(e) = chk::extra(m, KNOWN) {
        return Err(c.fail(format_args!("follow: unknown keys {e} (known: {})", pyjson::sorted(KNOWN))));
    }
    let d = json!({"stem": "vocals", "amount": 0.2, "smooth": 0.12, "range": 24.0, "timeline": "audio/timeline.json"});
    let mut f = c.sub("follow", d, m);
    if !f.get("stem").as_str().is_some_and(|s| STEMS.contains(&s)) {
        return Err(c.fail(format_args!("follow stem {} is none of {}", f.repr("stem"), STEMS.join(", "))));
    }
    if f.str("timeline").trim().is_empty() {
        return Err(c.fail("follow timeline is the timeline file whose stems it reads"));
    }
    f.nums(&[("amount", In(-2.0, 2.0)), ("smooth", In(0.0, 5.0)), ("range", In(1.0, 80.0))])?;
    c.set("follow", f.out);
    Ok(())
}

fn drift(c: &mut Chk) -> Result<()> {
    let d = json!({"distance": 0.02, "turn": 0.0, "angles": [90.0, 210.0, 330.0], "curve": null, "steps": [], "step": 0.25, "trail": null});
    let Some(mut d) = own_table(c, "drift", d)? else { return Ok(()) };
    if d.keys("distance")?.iter().any(|k| !(0.0..=1.0).contains(&k[1])) {
        return Err(c.fail("drift distance: frame heights, 0..1"));
    }
    let a = d.get("angles").as_array().filter(|a| a.len() == 3).cloned();
    let Some(a) = a else {
        return Err(c.fail(format_args!("drift angles = {}: expected [red, green, blue] degrees", d.repr("angles"))));
    };
    let Some(st) = d.get("steps").as_array().cloned() else {
        return Err(c.fail(format_args!("drift steps = {}: a list of clip seconds", d.repr("steps"))));
    };
    let v = d.get("curve").clone();
    if let Some(s) = v.get("smooth") {
        num(s, &d.at("curve smooth"), In(0.0, 10.0))?;
    }
    let form = "{file, path, smooth} (a project JSON file and the dotted path of its list of one number a clip frame) or {values, smooth}";
    let v = curve::check(&v, &format!("{}: drift curve", c.what), 0.1, form)?;
    d.set("curve", v);
    let (tr, none) = (d.get("trail").clone(), Map::new());
    let m = match &tr {
        Value::Null | Value::Bool(false) => None,
        Value::Bool(true) => Some(Some(&none)),
        v => Some(v.as_object().filter(|m| chk::extra(m, &["count", "every", "fade"]).is_none())),
    };
    let trail = match m {
        None => Value::Null,
        Some(None) => return Err(c.fail(format_args!("drift trail = {}: expected true or {{count, every, fade}}", tr.repr()))),
        Some(Some(m)) => {
            let mut t = d.sub("trail", json!({"count": 6, "every": 2, "fade": 0.8}), m);
            t.int("count", In(1.0, 16.0))?;
            t.int("every", In(1.0, 30.0))?;
            t.num("fade", In(0.0, 1.0))?;
            t.out.into()
        }
    };
    d.set("trail", trail);
    d.keys("turn")?;
    let nums = |a: &[Value], what: String| a.iter().map(|x| num(x, &what, Any)).collect::<Result<Vec<_>>>();
    let a = nums(&a, d.at("angles"))?;
    let mut st = nums(&st, d.at("steps"))?;
    st.sort_by(f64::total_cmp);
    d.set("angles", json!(a));
    d.set("steps", json!(st));
    d.num("step", In(-10.0, 10.0))?;
    c.set("drift", d.out);
    Ok(())
}

impl Key {
    /// The frames the colours in use on `frame` are picked from: the one keyed, and the one it travels to.
    fn picks(&self, frame: i64) -> [Option<i64>; 2] {
        let keys = self.colors.as_deref().unwrap_or_default();
        let Some(last) = keys.len().checked_sub(1) else { return [None; 2] };
        let j = keys.iter().rposition(|k| k.tf <= frame).unwrap_or(0);
        let next = (j < last).then(|| &keys[j + 1]).filter(|n| n.travel > 0.0 && n.go < frame);
        [keys[j].frame, next.and_then(|n| n.frame)]
    }

    /// The figure its front runs out from.
    pub fn outline_figure(&self, fx: &Fx) -> Option<Figure> {
        match self.outline.as_ref()? {
            Outline::Own(_) => Some(Figure { objects: fx.objects.clone(), shot: None }),
            Outline::Other(o) => Some(Figure { objects: o.clone(), shot: None }),
        }
    }
}

const SPACES: [&str; 3] = ["rgb", "chroma", "luma"];
const EDGES: [&str; 4] = ["top", "bottom", "left", "right"];
const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];
/// What blue and red less luma are divided by for chroma.
const CB: f64 = 1.8556;
const CR: f64 = 1.5748;
/// A pump comes in over this many seconds.
const ATTACK: f64 = 0.02;
/// How far an ember's glow reaches, its widths; a hole smaller than the first share of a block lights none, than the
/// second not all.
const GLOW: f64 = 0.35;
const SPECK: f64 = 0.08;
const WHOLE: f64 = 0.25;
/// A figure cut out of paper, as the shots that draw one so cut it: how far its rim lies out and how rough it is, px at
/// 1080, and its drop shadow: its offset, frame heights, its blur, px at 1080, and how dark it is.
const LIFT: f64 = 3.0;
const ROUGH: f64 = 1.6;
const SHADOW: ([f64; 2], f64, f64) = ([0.005, 0.008], 5.0, 0.35);
/// What is mended round such a figure, px at 1080.
const MEND: f64 = 2.0;

/// What a key keeps for a film.
struct Kept {
    /// How loud the stem it follows is on each frame of its span, 0..1.
    levels: OnceLock<Vec<f64>>,
    /// The colours picked from the picture.
    picks: Vec<OnceLock<Rgb>>,
    drift: Vec<f64>,
}

impl Key {
    fn kept<'c>(&self, cx: &'c FrameFx, fx: &Fx) -> Result<&'c Kept> {
        let any = if let Film::Any(k) = cx.film(fx) { k.downcast_ref() } else { None };
        any.ok_or_else(|| anyhow::anyhow!("{}: nothing kept", fx.what()))
    }

    /// Whether its hole opens by a front of its own, in blocks, or in colours that change.
    fn grown(&self) -> bool {
        self.edge.is_some() || self.target.is_some() || self.reach.is_some() || self.noise.is_some() || self.ember.is_some()
            || self.sky.is_some() || self.view.is_some() || self.grade.is_some() || self.source == "mend" || self.outline.is_some()
            || self.block > 0.0 || self.colors.is_some()
    }

    /// Whether the blocks (`cell` px) round a figure it keeps off are read pixel by pixel.
    fn rounds(&self, cell: u32) -> bool {
        cell > 1 && self.mask == Some(Mask::Ground) && self.space != "luma"
    }

    fn cell(&self, px: f64) -> u32 {
        if self.block > 0.0 { round(self.block * px).max(1) as u32 } else { 1 }
    }

    /// The colour keyed on `frame`: on its way from one key's to the next.
    fn color_at(&self, cx: &FrameFx, fx: &Fx, frame: i64) -> Result<Rgb> {
        let Some(keys) = &self.colors else { return Ok(self.color.unwrap_or_default()) };
        let t = cx.t(frame);
        let j = keys.iter().rposition(|k| k.t <= t + 1e-9).unwrap_or(0);
        let c = self.picked(cx, fx, keys, j)?;
        let Some(n) = keys.get(j + 1).filter(|n| n.travel > 0.0 && t >= keys[0].t - 1e-9) else { return Ok(c) };
        let start = (n.t - n.travel).max(keys[j].t);
        if t <= start || n.t <= start {
            return Ok(c);
        }
        let u = ((t - start) / (n.t - start)).min(1.0);
        let d = self.picked(cx, fx, keys, j + 1)?;
        Ok(std::array::from_fn(|i| c[i] + (d[i] - c[i]) * u))
    }

    /// Key `j`'s colour: given, or the median round its point of the picture as it reaches the entry.
    fn picked(&self, cx: &FrameFx, fx: &Fx, keys: &[ColorKey], j: usize) -> Result<Rgb> {
        let k = &keys[j];
        let (Some(pick), Some(g)) = (&k.pick, k.frame) else { return Ok(k.color.unwrap_or_default()) };
        let make = || {
            let points = |c: &Option<Center>| usize::from(matches!(c, Some(Center::Point { .. })));
            let before = points(&self.center) + if self.on.is_some() { onquad::POINTS } else { 0 } + points(&self.target);
            let nth = before + keys[..j].iter().map(|k| points(&k.pick)).sum::<usize>();
            let p = match pick {
                Center::Frame { at } => cx.place(*at),
                Center::Point { .. } => cx.point(fx, nth, g)?.0,
            };
            let r = round(k.size.unwrap_or(0.0) * cx.px / 2.0).max(0);
            let span = |v: f64, n: u32| {
                let n = i64::from(n);
                let i = round(v).clamp(0, n - 1);
                [(i - r).max(0) as u32, (i + r + 1).min(n) as u32]
            };
            let ([x0, x1], [y0, y1]) = (span(p[0], cx.size[0]), span(p[1], cx.size[1]));
            let what = || format!("fx {} (key): the cut's frame {g} (clip second {}) a colour is picked from", fx.index, pyjson::g(k.at.unwrap_or(0.0)));
            let (of, ops) = cx.reached(fx, g).with_context(what)?;
            let picture = cx.frame(of).ok_or_else(|| missing(format!("{} is missing", what())))?;
            let patch = cx.reads.drawn(&picture, ops, [x0, y0, x1, y1]).with_context(what)?;
            Ok(std::array::from_fn(|c| {
                let mut v: Vec<f32> = patch.iter().map(|p| p[c]).collect();
                v.sort_by(f32::total_cmp);
                let n = v.len();
                f64::from(if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 })
            }))
        };
        once(&self.kept(cx, fx)?.picks[j], make).copied()
    }

    /// How far from its colour it keys on frame `g`, and the point it opens from.
    fn reaches(&self, cx: &FrameFx, fx: &Fx, g: i64) -> Result<(f32, [f32; 2])> {
        let mut centre = [0.0; 2];
        if self.spread != 0.0 && !self.grown() {
            centre = f32s(self.at(cx, fx, g)?);
        }
        Ok((self.tolerance_at(cx, fx, g)? as f32, centre))
    }

    /// Where it opens from on frame `g`, px.
    fn at(&self, cx: &FrameFx, fx: &Fx, g: i64) -> Result<[f64; 2]> {
        match &self.center {
            Some(c) => Ok(cx.at(fx, c, g.max(fx.f0))?.0),
            None => Ok(cx.place([0.5; 2])),
        }
    }

    fn tolerance_at(&self, cx: &FrameFx, fx: &Fx, g: i64) -> Result<f64> {
        let t = cx.t(g);
        let mut v = keyed(&self.tolerance, t);
        if let Some(f) = &self.follow {
            let levels = once(&self.kept(cx, fx)?.levels, || f.levels(&cx.reads.stem(&f.timeline, &f.stem)?, cx.t(fx.f0), cx.t(fx.f1), cx.fps))?;
            v += f.amount * curve::at(levels, g - fx.f0);
        }
        if self.pump != 0.0 {
            v += self.pump * cx.times(fx).iter().map(|h| punch(t - h, ATTACK, self.decay)).fold(0.0, f64::max);
        }
        Ok(v)
    }

    /// The front its hole opens along on frame `g`; `lead`: an ember's, ahead of it.
    fn front(&self, cx: &FrameFx, fx: &Fx, g: i64) -> Result<post::Front> {
        let [w, h] = cx.wh();
        let t = cx.t(g);
        let mut reach = self.reach.as_ref().map_or(0.0, |k| keyed(k, t));
        let inv = (1.0 / h) as f32;
        if self.outline.is_some() {
            if let Some(d) = &self.drift {
                reach *= d.level(&self.kept(cx, fx)?.drift, t, g - cx.frame0);
            }
            return Ok(post::Front::Outline { figure: cx.figure(fx, self.outlined(fx), g)?, inv, reach: reach as f32 });
        }
        if let Some(e) = &self.edge {
            let edge = EDGES.iter().position(|n| n == e).unwrap_or(0);
            let base = [0.5, h - 0.5, 0.5, w - 0.5][edge];
            return Ok(post::Front::Edge { edge: edge as u32, base: base as f32, inv, reach: reach as f32 });
        }
        let c = self.at(cx, fx, g)?;
        let to = match &self.target {
            None => return Ok(post::Front::Ring { centre: f32s(c), inv, reach: reach as f32 }),
            Some(Center::Frame { at }) => cx.place(*at),
            Some(Center::Point { .. }) => {
                let own = usize::from(matches!(self.center, Some(Center::Point { .. })));
                cx.point(fx, own + if self.on.is_some() { onquad::POINTS } else { 0 }, g.max(fx.f0))?.0
            }
        };
        let v = [to[0] - c[0], to[1] - c[1]];
        let long = v[0].hypot(v[1]).max(1.0);
        let half = (self.angle / 2.0).to_radians();
        Ok(post::Front::Wedge { centre: f32s(c), inv, tip: (reach * long) as f32, u: f32s([v[0] / long, v[1] / long]), cs: f32s([half.cos(), half.sin()]) })
    }

    /// Which of the entry's figures its outline is.
    fn outlined(&self, fx: &Fx) -> usize {
        usize::from(matches!(self.outline, Some(Outline::Other(_))) && !fx.objects.is_empty())
    }

    /// What its hole is worked out from on frame `g`, in blocks of `b` px.
    fn grid(&self, cx: &FrameFx, fx: &Fx, g: i64, b: u32) -> Result<post::Grid> {
        let front = if self.spread > 0.0 { Some(self.front(cx, fx, g)?) } else { None };
        let noise = match &self.noise {
            None => None,
            Some(n) => {
                let cell = (n.size * cx.px / f64::from(b)).max(1.0);
                let size = cx.size.map(|s| (f64::from(s.div_ceil(b)) / cell) as u32 + 3);
                let step = if n.rate <= 0.0 { 0 } else { (cx.t(g) * n.rate + 1e-9).floor() as i64 };
                let tag = format_args!("keynoise-{}-{step}-{}-{}x{}", n.seed, fx.index, size[0], size[1]).to_string();
                let made = Rng::new([n.seed, step, fx.index as i64]).uniforms(-1.0, 1.0, (size[0] * size[1]) as usize);
                Some(post::Noise {
                    lattice: cx.put(format_args!("{tag}"), made.into_iter().map(|v| v as f32).collect())?,
                    size,
                    big: size.map(|s| (f64::from(s) * cell).ceil() as u32),
                    amount: n.amount as f32,
                })
            }
        };
        Ok(post::Grid { tol: self.tolerance_at(cx, fx, g)? as f32, front, noise })
    }

    /// The ember that burns round its hole.
    fn burning(&self, cx: &FrameFx, fx: &Fx, e: &Ember, frame: i64, b: u32) -> Result<post::Ember> {
        let (h, b) = (cx.wh()[1], f64::from(b));
        let reach = h * e.width / b;
        let r = round(reach).max(1);
        let sigma = GLOW * e.width * h / b;
        Ok(post::Ember {
            reach,
            inv: (1.0 / reach) as f32,
            short: (1.0 / e.reach) as f32,
            width: (1.0 / e.width) as f32,
            boxed: 2 * r as u32 + 1,
            sigma: (sigma > 0.3).then_some(sigma),
            colors: e.colors.iter().map(|c| f32s(*c)).collect(),
            glow: e.glow as f32,
            speck: SPECK as f32,
            whole: (1.0 / (WHOLE - SPECK)) as f32,
            lead: if self.spread > 0.0 { Some(self.front(cx, fx, frame)?) } else { None },
        })
    }

    /// What shows through it; None: mkr-post does not draw that.
    fn behind(&self, cx: &FrameFx, fx: &Fx, frame: i64) -> Result<Option<(post::Back, Option<Fitted>)>> {
        let back = match self.source.as_str() {
            "back" => post::Back::Colour { color: f32s(self.back.unwrap_or_default()) },
            "mend" => {
                // px at 1080 past a figure as the cut-out look draws it: its rim, its rough edge and a little more; its shadow
                const AROUND: f64 = 2.0;
                const RIM: f64 = 2.0 * 3.0 + 1.6 + AROUND;
                const FALLS: [f64; 2] = [0.005, 0.008];
                let [dx, dy] = FALLS.map(|v| v * cx.wh()[1]);
                let n = dx.abs().max(dy.abs()).ceil();
                let sweep = std::iter::once([0, 0]).chain((1..=n as i32).map(|j| [dx, dy].map(|v| super::run::round(v * f64::from(j) / n) as i32)));
                post::Back::Mend(Mend {
                    frame: cx.frame(frame).ok_or_else(|| missing(format!("frame {frame}: not rendered")))?,
                    bare: cx.reads.bare(&mend_key(&fx.figure()), frame)?,
                    sweep: sweep.collect(),
                    reach: super::run::round(RIM * cx.px).max(1) as u32,
                    radius: 3.0 * (AROUND * cx.px).max(1.0),
                })
            }
            "delay" => cx.frame((frame - self.delay).max(cx.frame0)).map_or(post::Back::Picture, |path| post::Back::Png { path }),
            "plate" => post::Back::Png { path: cx.reads.plate(self.plate.as_deref().unwrap_or_default(), frame)? },
            "sky" => {
                let e = skydraw::named(cx, self.sky.as_deref().unwrap_or_default());
                let Some(picture) = e.map(|e| skydraw::picture(cx, e, frame)).transpose()?.flatten() else { return Ok(None) };
                post::Back::Sky { picture }
            }
            _ => {
                let name = self.clip.as_deref().unwrap_or_default();
                let clip = cx.reads.clip(name).map_err(|e| anyhow::anyhow!("{}: {e}", fx.what()))?;
                let index = clip.index((frame - fx.f0) as f64 / cx.fps, self.start, self.rate, self.looped)
                    .map_err(|e| anyhow::anyhow!("{}: {e}", fx.what()))?;
                let nearest = self.sample == "nearest";
                let shown = skydraw::Shown { clip: &clip, index, view: self.view.as_deref(), grade: self.grade.as_ref(), soften: 0.0, ramps: None, nearest, opencv: false };
                if let Some(on) = &self.on {
                    let first = usize::from(matches!(self.center, Some(Center::Point { .. })));
                    let quad = onquad::on_map(cx, fx, first, frame, clip.size().map(f64::from), on.turn)?;
                    post::Back::Layer { layer: shown.on(quad) }
                } else if self.view.is_some() {
                    post::Back::Layer { layer: shown.layer(cx, cx.t(frame)) }
                } else if self.grade.is_some() {
                    // graded, not under a view: filling the frame as a plain key's clip does
                    let part = super::laid::part(&clip, index, None, cx.size, self.focus, self.mirror);
                    let part = mkr_post::fx::vsticker::Part { source: clip.source.clone(), ..part };
                    post::Back::Graded { part, nearest, grade: self.grade.as_ref().map(skydraw::graded) }
                } else {
                    let shot = Shot { name, index, entry: fx.index, cover: true, focus: self.focus, mirror: self.mirror, nearest };
                    return Ok(Some((post::Back::Clip, Some(cx.reads.shot(&shot)?.0))));
                }
            }
        };
        Ok(Some((back, None)))
    }
}

impl Drift {
    /// How far each colour plane has drifted on `frame`, and the copies it drags.
    fn on(&self, cx: &FrameFx, levels: &[f64], frame: i64) -> post::Drift {
        let trail = self.trail.iter().flat_map(|t| (1..=t.count).map(move |j| (frame - j * t.every, t.fade.powi(j as i32) as f32)));
        post::Drift {
            offsets: self.offsets(cx, levels, frame),
            trail: trail.map(|(g, weight)| post::DriftCopy { offsets: self.offsets(cx, levels, g), weight }).collect(),
        }
    }

    /// How strong it is at `t`, frame `k` of the clip: its curve's level there, a step more on each of its steps.
    fn level(&self, levels: &[f64], t: f64, k: i64) -> f64 {
        let v = if levels.is_empty() { 1.0 } else { curve::at(levels, k) };
        v + self.step * self.steps.iter().filter(|s| **s <= t + 1e-9).count() as f64
    }

    fn offsets(&self, cx: &FrameFx, levels: &[f64], g: i64) -> [[f32; 2]; 3] {
        let t = cx.t(g);
        let r = keyed(&self.distance, t) * self.level(levels, t, g - cx.frame0) * cx.wh()[1];
        let turn = keyed(&self.turn, t);
        self.angles.map(|a| {
            let a = (a + turn).to_radians();
            f32s([r * a.cos(), -r * a.sin()])
        })
    }
}

impl Follow {
    /// How loud a track is on each frame of `t0`..`t1`: 0 at `range` dB under its loudest, 1 there.
    fn levels(&self, s: &Stem, t0: f64, t1: f64, fps: f64) -> Result<Vec<f64>> {
        let n = round((t1 - t0) * fps).max(1);
        let half = 0.5 / fps;
        let mut sums = Vec::with_capacity(s.samples.len() + 1);
        let mut sum = 0.0;
        sums.push(sum);
        for x in s.samples.iter().map(|x| f64::from(*x)) {
            sum += x * x;
            sums.push(sum);
        }
        let last = s.samples.len() as f64;
        let at = |t: f64| np::rint(t * s.rate).clamp(0.0, last) as usize;
        let db = (0..n).map(|i| {
            let t = t0 + i as f64 / fps;
            let (a, b) = (at(s.before + t - half), at(s.before + t + half));
            10.0 * ((sums[b] - sums[a]) / b.saturating_sub(a).max(1) as f64 + 1e-12).log10()
        });
        let db = curve::smoothed(db.collect(), self.smooth * fps);
        let hi = np::percentile(&db, 95.0);
        Ok(db.into_iter().map(|v| ((v - (hi - self.range)) / self.range).clamp(0.0, 1.0)).collect())
    }
}

/// A hit `a` seconds on: up over `attack`, then dying away.
fn punch(a: f64, attack: f64, decay: f64) -> f64 {
    if a < 0.0 {
        return 0.0;
    }
    let rise = 1.0 - (1.0 - (a / attack).clamp(0.0, 1.0)).powi(2);
    rise * (-(a - attack).max(0.0) / decay).exp()
}

/// A key colour's luma and chroma as the distance is measured from it, and the chroma's scales.
fn refs(col: [f32; 3]) -> [f32; 5] {
    let y = col.iter().zip(LUMA).map(|(c, k)| f64::from(c * k)).sum::<f64>() as f32;
    [y, (col[2] - y) / CB as f32, (col[0] - y) / CR as f32, (1.0 / CB) as f32, (1.0 / CR) as f32]
}

/// How a key in blocks keeps off a figure cut out of paper: its rim, and its shadow on a ground of the key's colour `col`.
fn rounded(cx: &FrameFx, col: [f32; 3]) -> post::Round {
    let ([w, h], px) = (cx.wh(), cx.px);
    let (offset, blur, alpha) = SHADOW;
    let d = offset.map(|o| o * h);
    let n = d[0].abs().max(d[1].abs()).ceil() as i64;
    let at = |j: i64| d.map(|d| round(d * j as f64 / n as f64));
    let kept = |s: &[i64; 2]| (s[0].abs() as f64) < w && (s[1].abs() as f64) < h;
    let r = round((2.0 * LIFT + ROUGH) * px).max(1) + 1;
    post::Round {
        body: r as u32,
        guard: (2.0 * r as f64 + MEND * px) as f32,
        sweep: (1..=n).map(at).filter(kept).map(|s| s.map(|v| v as i32)).collect(),
        drawn: round((2.0 * LIFT + ROUGH + MEND) * px).max(1) as u32,
        paper: ((offset[0].abs() + offset[1].abs()) * h + 3.0 * blur * px).ceil() as u32,
        lo: (1.0 - alpha) as f32,
        cc: (1.0 / col.iter().map(|c| f64::from(c * c)).sum::<f64>().max(1e-6)) as f32,
        cut: 0.02,
        half: 0.5,
    }
}

/// The bare layer a `mend` reads: the shot without the figure `f`. Keys that mend the same objects share it.
pub fn mend_key(f: &super::Figure) -> String {
    format!("m{}", &super::run::figure_key(f)[1..])
}
