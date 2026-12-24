//! Real footage clip after clip through cameras of its own and a grade by warmth, each smeared into the next on its time,
//! melting.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::{self, Repr};
use mkr_post::fx::{Op, sky as post};

use super::chk::{self, Any, Chk, Ge, In, Map, Table, num};
use super::flow::Flow;
use super::grade::{self, Grade, True, View};
use super::mosh::flow;
use super::onquad::{self, On};
use super::parts::Rgb;
use super::run::{Film, Setup};
use super::{Body, FrameFx, Fx, Plan, Point, Spec, skydraw};

#[derive(Debug, Clone, Deserialize)]
pub struct Sky {
    pub grade: Grade,
    pub clips: Vec<Segment>,
    pub melt: Vec<Melt>,
    pub seed: i64,
    pub sample: String,
    pub on: Option<On>,
}

impl Spec for Sky {
    const KEYS: &'static [&'static str] = &["clips", "grade", "melt", "on", "sample", "seed"];

    fn defaults() -> Value {
        json!({"grade": null, "melt": null, "seed": 1, "sample": "smooth", "on": null})
    }

    fn check(c: &mut Chk) -> Result<()> {
        super::key::sample(c, "its clips are")?;
        let g = c.spec.get("grade").filter(|g| !g.is_null());
        let none = Map::new();
        let Some(m) = g.map_or(Some(&none), Value::as_object) else {
            return Err(c.fail(format_args!("grade = {}: a table of a grade by warmth's keys (cool, warm, lean, warmth, stretch, at, soften) or a \
                                            true-colour grade's (floor, saturation, gamma, gain, soften)", c.repr("grade"))));
        };
        let own = grade::TRUE.iter().any(|k| m.get(*k).is_some_and(|v| !v.is_null()));
        let m = if own { m.clone() } else { chk::over(json!({"lean": 0.0}), m) };
        let g = grade::check(&m, c.pal, &c.what)?;
        c.set("grade", g);
        let segs = c.spec.get("clips").and_then(Value::as_array).filter(|a| !a.is_empty() && a.iter().all(Value::is_object));
        let Some(segs) = segs else {
            return Err(c.fail("`clips` is required: the segments, [{t, clip, in, rate, view, lean, smear}, ...] (or {t, paper}, {t, layers}, \
                               {t, table})"));
        };
        let mut rows = segs.iter().enumerate().map(|(i, s)| segment(c, s, &format!("{} clips[{i}]", c.what))).collect::<Result<Vec<_>>>()?;
        let at = |s: &Value| s["t"].as_f64().unwrap_or(0.0);
        rows.sort_by(|a, b| at(a).total_cmp(&at(b)));
        if rows.windows(2).any(|w| at(&w[0]) == at(&w[1])) {
            return Err(c.fail("clips: two segments start on the same second"));
        }
        let on = onquad::check(c.get("on"), &c.what)?;
        if !on.is_null() && let Some(i) = segs.iter().position(|s| s.get("view").is_some_and(|v| !v.is_null())) {
            return Err(c.fail(format_args!("clips[{i}] view: `on` lays every clip on its object: leave the views out")));
        }
        c.set("on", on);
        let (from, to) = (c.num("from", Any)?, c.num("to", Any)?);
        let gg = pyjson::g;
        if at(&rows[0]) > from + 1e-9 {
            return Err(c.fail(format_args!("clips: the first segment starts at {}, after the sky's `from` ({}): give one from its start", gg(at(&rows[0])), gg(from))));
        }
        let last = at(&rows[rows.len() - 1]);
        if last >= to {
            return Err(c.fail(format_args!("clips: a segment starts at {}, at or after the sky's `to`", gg(last))));
        }
        for i in 0..rows.len() {
            let end = rows.get(i + 1).map_or(to, at);
            rows[i]["t1"] = end.into();
        }
        for (i, s) in rows.iter().enumerate() {
            let (sm, t, t1) = (&s["smear"], at(s), s["t1"].as_f64().unwrap_or(0.0));
            if sm.is_null() {
                continue;
            }
            let dur = sm["dur"].as_f64().unwrap_or(0.0);
            if i == 0 && sm["from"].is_null() {
                return Err(c.fail("clips: the first segment's smear has nothing before it in the sky: give its `from` (a table's or a sky's name)"));
            }
            if t + dur > t1 + 1e-9 {
                return Err(c.fail(format_args!("clips: the smear at {} lasts {} s, past the segment's end ({})", gg(t), gg(dur), gg(t1))));
            }
            if !s["table"].is_null() {
                return Err(c.fail(format_args!("clips: the segment at {} is the table {}'s: give the smear into it to that table (its own `smear`)", gg(t), s["table"].repr())));
            }
        }
        c.set("clips", rows);
        let melt = melts(c, c.spec.get("melt"), &c.what)?;
        c.set("melt", melt);
        c.seed()
    }
}

impl Plan for Sky {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        // a key's sky is seen through the key alone, a table's segment is the table's to draw
        let keyed = cx.fxs.iter().any(|e| matches!(&*e.body, Body::Key(k) if k.sky.is_some() && k.sky == fx.name));
        if s <= 0.0 || keyed || self.clips[self.segment_at(t)].table.is_some() {
            return Ok(true);
        }
        let Some(picture) = skydraw::picture(cx, fx, frame)? else { return Ok(false) };
        out.push(Op::Sky(post::Sky { picture, s }));
        Ok(true)
    }

    fn prepare(&self, _: &Setup, _: &Fx) -> Result<Film> {
        Ok(skydraw::kept(self))
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        if let Some(on) = &self.on {
            onquad::points(&on.object, "q", out);
        }
    }
}

/// A run of the sky: its layers (or a table's picture), from `t` to `t1`, and how it smears in.
#[derive(Debug, Clone, Deserialize)]
pub struct Segment {
    pub t: f64,
    pub t1: f64,
    pub smear: Option<Smear>,
    pub table: Option<String>,
    pub layers: Option<Vec<Layer>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Layer {
    pub clip: Option<String>,
    #[serde(rename = "in", default)]
    pub start: f64,
    #[serde(default)]
    pub rate: f64,
    #[serde(rename = "loop", default)]
    pub looped: bool,
    #[serde(default)]
    pub view: Option<Vec<View>>,
    #[serde(default)]
    pub lean: Option<f64>,
    #[serde(default)]
    pub at: Option<f64>,
    #[serde(default)]
    pub stretch: Option<[f64; 2]>,
    pub keep: Option<String>,
    pub paper: Option<Paper>,
    pub area: Option<[f64; 4]>,
    pub feather: f64,
    pub trails: Option<Vec<[f64; 2]>>,
    pub melt: Vec<Melt>,
    #[serde(rename = "true")]
    pub own: Option<True>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Paper {
    pub top: Rgb,
    pub bottom: Rgb,
    pub mottle: f64,
    pub tooth: f64,
    pub seed: i64,
}

/// How a segment smears in from what was before it: carried in blocks along its own motion, or a made-up one.
#[derive(Debug, Clone, Deserialize)]
pub struct Smear {
    pub dur: f64,
    pub block: f64,
    pub gain: f64,
    pub bleed: f64,
    pub flow: Option<Flow>,
    pub from: Option<String>,
    pub ease: String,
    pub jump: Option<[f64; 2]>,
    pub patch: f64,
    pub seed: i64,
}

/// The picture running up or down in streaks for a while.
#[derive(Debug, Clone, Deserialize)]
pub struct Melt {
    pub from: f64,
    pub to: f64,
    pub dir: String,
    pub run: String,
    pub length: f64,
    pub level: f64,
    pub area: Option<[f64; 4]>,
    pub feather: f64,
    pub strength: Vec<[f64; 2]>,
    pub seed: i64,
}

/// A layer's keys: those it has only as one of several come last.
const LAYER: &[&str] = &["clip", "in", "rate", "loop", "view", "lean", "at", "stretch", "melt", "paper", "trails", "floor", "saturation",
                         "gamma", "gain", "keep", "area", "feather"];
const ALONE: usize = LAYER.len() - 3;

/// `v` over its `defaults`.
fn table<'a>(t: &Table<'a>, v: &Value, defaults: Value, what: &str, name: &str) -> Result<Table<'a>> {
    let mut known: Vec<&str> = defaults.as_object().into_iter().flatten().map(|(k, _)| k.as_str()).collect();
    known.sort_unstable();
    let Some(m) = v.as_object() else {
        anyhow::bail!("{what}: {name} = {}: expected a table ({})", v.repr(), known.join(", "));
    };
    if let Some(e) = chk::extra(m, &known) {
        anyhow::bail!("{what}: {name}: unknown keys {e} (known: {})", pyjson::sorted(&known));
    }
    Ok(Table { out: chk::over(defaults.clone(), m), pal: t.pal, what: what.to_owned() })
}

fn list(v: Option<&Value>) -> Vec<Value> {
    match v {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(a)) => a.clone(),
        Some(v) => vec![v.clone()],
    }
}

/// `[x0, y0, x1, y1]` of the frame.
pub fn area(v: &Value, what: &str) -> Result<Vec<f64>> {
    let Some(a) = v.as_array().filter(|a| a.len() == 4) else {
        anyhow::bail!("{what} = {}: expected [x0, y0, x1, y1] (frame fractions, 0, 0 the top left)", v.repr());
    };
    let b = a.iter().map(|x| num(x, what, Any)).collect::<Result<Vec<_>>>()?;
    if b[2] <= b[0] || b[3] <= b[1] {
        anyhow::bail!("{what} = {}: x1 must be right of x0 and y1 below y0", json!(b).repr());
    }
    Ok(b)
}

fn blank(t: &Table, k: &str) -> bool {
    t.str(k).trim().is_empty()
}

fn segment(c: &Chk, v: &Value, what: &str) -> Result<Value> {
    let mut defaults: Map = LAYER[..ALONE].iter().map(|k| ((*k).to_owned(), Value::Null)).collect();
    defaults.extend(["t", "layers", "table", "smear"].map(|k| (k.to_owned(), Value::Null)));
    let mut s = table(c, v, defaults.into(), what, "segment")?;
    if s.is_none("t") {
        anyhow::bail!("{what}: `t` (the clip second it starts) is required");
    }
    let t = s.num("t", Any)?;
    let given: Vec<&str> = ["clip", "paper", "layers", "table"].into_iter().filter(|k| !s.is_none(k)).collect();
    if given.len() != 1 {
        let g = if given.is_empty() { "none".to_owned() } else { given.join(", ") };
        anyhow::bail!("{what}: a segment is one of `clip`, `paper`, `layers` or `table` (given: {g})");
    }
    let smear = if s.is_none("smear") { Value::Null } else { smear(&s, s.get("smear"), &format!("{what} smear"), false)? };
    let mut out = json!({"t": t, "smear": smear, "table": null, "layers": null});
    let lone = || {
        let mut l: Vec<&str> = LAYER[..ALONE].iter().copied().filter(|k| v.get(*k).is_some_and(|v| !v.is_null())).collect();
        l.sort_unstable();
        l.join(", ")
    };
    match given[0] {
        "table" => {
            if blank(&s, "table") {
                anyhow::bail!("{what}: table = {}: the `name` of a sheet with a `clip`", s.repr("table"));
            }
            let l = lone();
            if !l.is_empty() {
                anyhow::bail!("{what}: {l}: a table's segment is drawn by the table");
            }
            out["table"] = s.get("table").clone();
        }
        "layers" => {
            let ls = s.get("layers");
            let Some(ls) = ls.as_array().filter(|a| !a.is_empty() && a.iter().all(Value::is_object)) else {
                anyhow::bail!("{what}: layers = {}: a list of layers ({{clip, ...}} or {{paper}}, with `area`)", ls.repr());
            };
            let l = lone();
            if !l.is_empty() {
                anyhow::bail!("{what}: {l} belong to its layers");
            }
            let ls = ls.iter().enumerate().map(|(i, x)| layer(c, x, &format!("{what} layers[{i}]"))).collect::<Result<Vec<_>>>()?;
            let first: Vec<&str> = ["area", "keep"].into_iter().filter(|k| !ls[0][*k].is_null()).collect();
            if !first.is_empty() {
                anyhow::bail!("{what}: layers[0]: the first layer is the ground under the others: it covers the frame (leave out its {})", first.join(", "));
            }
            out["layers"] = ls.into();
        }
        _ => {
            let own: Map = v.as_object().into_iter().flatten().filter(|(k, _)| LAYER.contains(&k.as_str())).map(|(k, v)| (k.clone(), v.clone())).collect();
            out["layers"] = json!([layer(c, &own.into(), what)?]);
        }
    }
    Ok(out)
}

fn layer(c: &Chk, v: &Value, what: &str) -> Result<Value> {
    let mut defaults: Map = LAYER.iter().map(|k| ((*k).to_owned(), Value::Null)).collect();
    defaults.extend(json!({"in": 0.0, "rate": 1.0, "loop": false, "feather": 0.0}).as_object().cloned().unwrap_or_default());
    let mut s = table(c, v, defaults.into(), what, "layer")?;
    if s.is_none("clip") == s.is_none("paper") {
        anyhow::bail!("{what}: a layer is a `clip` or the `paper`, one of the two");
    }
    let area = if s.is_none("area") { Value::Null } else { json!(area(s.get("area"), &s.at("area"))?) };
    let mut out = json!({"clip": null, "paper": null, "keep": null, "melt": [], "true": null, "trails": null, "area": area,
                         "feather": s.num("feather", In(0.0, 1.0))?});
    let given = |k: &&str| v.get(*k).is_some_and(|v| !v.is_null());
    if !s.is_none("paper") {
        let mut lone: Vec<&str> = ["in", "rate", "loop", "view", "lean", "at", "stretch", "keep", "melt", "trails"].iter().chain(grade::TRUE).copied().filter(|k| given(k)).collect();
        if !lone.is_empty() {
            lone.sort_unstable();
            anyhow::bail!("{what}: {} belong to a clip, not the paper", lone.join(", "));
        }
        let own = if *s.get("paper") == json!(true) { json!({}) } else { s.get("paper").clone() };
        let d = json!({"top": "pine:foam:0.4", "bottom": "foam:surface:0.45", "mottle": 0.5, "tooth": 1.0, "seed": 1});
        let mut p = table(c, &own, d, what, "paper")?;
        p.what.push_str(" paper");
        p.colour("top")?;
        p.colour("bottom")?;
        p.nums(&[("mottle", In(0.0, 4.0)), ("tooth", In(0.0, 4.0))])?;
        p.seed()?;
        out["paper"] = p.out.into();
        return Ok(out);
    }
    if blank(&s, "clip") {
        anyhow::bail!("{what}: clip = {}: a video file (project-relative or absolute) or an asset slug", s.repr("clip"));
    }
    s.flag("loop", "")?;
    if !s.is_none("keep") {
        s.one_of("keep", &["dark"])?;
    }
    let sky = &c.get("grade")["true"];
    let mine: Map = grade::TRUE.iter().filter(|k| !s.is_none(k)).map(|k| ((*k).to_owned(), s.get(k).clone())).collect();
    if sky.is_null() && !mine.is_empty() {
        let names: Vec<&str> = mine.keys().map(String::as_str).collect();
        anyhow::bail!("{what}: {}: a layer's own true-colour keys go over its sky's true-colour grade: give the sky's `grade` one of {} (the \
                       clips in their own colours)", names.join(", "), grade::TRUE.join(", "));
    }
    let ramped: Vec<&str> = ["at", "lean", "stretch"].into_iter().filter(|k| !s.is_none(k)).collect();
    if !sky.is_null() && !ramped.is_empty() {
        anyhow::bail!("{what}: {}: the sky's grade is true colour (the clips' own colours, no ramps to lean or stretch over): leave them out", ramped.join(", "));
    }
    if let Some(base) = sky.as_object() {
        let own = grade::true_grade(&mine.clone().into(), c.pal, what)?;
        let mut t = base.clone();
        t.extend(mine.keys().map(|k| (k.clone(), own[k].clone())));
        out["true"] = t.into();
    }
    if !s.is_none("stretch") {
        let [a, b] = s.pair("stretch")?;
        if !(0.0 <= a && a < b && b <= 100.0) {
            anyhow::bail!("{what}: stretch = {}: [low, high] percentiles of the luma, 0 <= low < high <= 100", v["stretch"].repr());
        }
    }
    s.nums(&[("in", Ge(0.0)), ("rate", In(0.0, 16.0))])?;
    let view = grade::view(s.get("view"), what)?;
    s.set("view", view);
    s.num_opt("lean", In(-1.0, 1.0))?;
    s.num_opt("at", Ge(0.0))?;
    out["melt"] = melts(c, v.get("melt"), what)?.into();
    if !s.is_none("trails") && s.keys("trails")?.iter().any(|k| k[1] < 0.0) {
        anyhow::bail!("{what}: trails = {}: lengths in the clip's own seconds, 0 or more", v["trails"].repr());
    }
    for k in ["clip", "loop", "in", "rate", "view", "lean", "at", "stretch", "keep", "trails"] {
        out[k] = s.get(k).clone();
    }
    Ok(out)
}

/// A segment's or a table's smear.
pub fn smear(t: &Table, v: &Value, what: &str, of_table: bool) -> Result<Value> {
    let d = json!({"dur": 0.5, "block": 16.0, "gain": 2.0, "bleed": 0.5, "flow": null, "jump": null, "from": null, "ease": "in", "patch": 0.6,
                   "seed": 1});
    let mut s = table(t, v, d, what, "smear")?;
    if !s.is_none("from") && blank(&s, "from") {
        anyhow::bail!("{what}: from = {}: the `name` of a sky or a table (a sheet with a `clip`)", s.repr("from"));
    }
    if of_table && s.is_none("from") {
        anyhow::bail!("{what}: a table smears in from a sky's or another table's picture: give its `from` (their `name`)");
    }
    s.one_of("ease", &["in", "out", "inout", "linear"])?;
    if !s.is_none("flow") && !s.is_none("jump") {
        anyhow::bail!("{what}: `jump` makes the smear's motion (a drift her way): give it or a `flow`, not both");
    }
    s.nums(&[("dur", In(0.001, 30.0)), ("block", In(2.0, 256.0)), ("gain", In(0.0, 64.0)), ("bleed", In(0.0, 1.0))])?;
    let f = flow(s.get("flow"), what)?;
    s.set("flow", f);
    if !s.is_none("jump") {
        s.pair("jump")?;
    }
    s.num("patch", In(0.0, 1.0))?;
    s.seed()?;
    Ok(s.out.into())
}

fn melts(c: &Chk, v: Option<&Value>, what: &str) -> Result<Vec<Value>> {
    let one = |(i, v): (usize, &Value)| {
        let what = format!("{what} melt[{i}]");
        let d = json!({"dir": "up", "run": "light", "length": 0.3, "level": 0.78, "area": null, "feather": 0.0, "strength": 1.0, "seed": 1,
                       "from": null, "to": null});
        let mut m = table(c, v, d, &what, "melt")?;
        for k in ["from", "to"] {
            if m.is_none(k) {
                anyhow::bail!("{what}: `{k}` (clip seconds) is required");
            }
        }
        let (a, b) = (m.num("from", Any)?, m.num("to", Any)?);
        if b <= a {
            anyhow::bail!("{what}: `to` ({}) must come after `from` ({})", pyjson::g(b), pyjson::g(a));
        }
        m.one_of("dir", &["up", "down"])?;
        m.one_of("run", &["light", "all"])?;
        m.nums(&[("length", In(0.0, 4.0)), ("level", In(0.0, 1.0))])?;
        if !m.is_none("area") {
            let a = area(m.get("area"), &m.at("area"))?;
            m.set("area", json!(a));
        }
        m.num("feather", In(0.0, 1.0))?;
        m.keys("strength")?;
        m.seed()?;
        Ok(Value::Object(m.out))
    };
    list(v).iter().enumerate().map(one).collect()
}
