//! The picture inside a children's paint program: its toolbar and cursor, stamps, fills, erasers and an undo, or the whole in 
//! pixels.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::{self, Repr};
use mkr_post::fx::Op;

use super::chk::{self, Any, Chk, Ge, In, Map, Table, num};
use super::paintgrid::{self, Hand};
use super::paintpen::Inks;
use super::painttoy::{self, Clicks, Kept, Window};
use super::paintplan::{self, Doubling, Item, Layout, Made, Times};
use super::parts::Rgb;
use super::run::{Film, Setup, once};
use super::{At, Center, Clock, FrameFx, Fx, Plan, Point, Spec, eyes, lanes, parts, sprites, table::list, tiles};
use crate::cut::portal::Face;

#[derive(Debug, Clone, Deserialize)]
pub struct Paintapp {
    pub grid: Option<i64>,
    pub toolbar: String,
    pub swatches: Vec<Rgb>,
    pub seed: i64,
    pub eraser: Vec<Eraser>,
    pub bucket: Option<Bucket>,
    pub stamps: Option<Stamps>,
    pub undo: Option<Undo>,
    pub cursor: Option<Cursor>,
    pub chrome: Option<Chrome>,
    pub chart: Option<Chart>,
    #[serde(default, deserialize_with = "parts::or_none")]
    pub pencil: Vec<Pencil>,
    /// How large the picture is drawn, keyed.
    pub picture: Option<Vec<[f64; 2]>>,
    #[serde(default)]
    pub pix: Option<Inks>,
    #[serde(default, deserialize_with = "parts::or_none")]
    pub brush: Vec<Brush>,
    pub scale: f64,
    pub border: Rgb,
    pub panel: Rgb,
    pub ink: Rgb,
    /// The palette's slots its art is drawn in.
    pub art: HashMap<String, Rgb>,
    pub ui: bool,
}

impl Spec for Paintapp {
    const KEYS: &'static [&'static str] = &["border", "brush", "bucket", "chart", "chrome", "cursor", "eraser",
        "grid", "ink", "panel", "pencil", "picture", "scale", "seed", "stamps", "swatches", "toolbar", "ui", "undo",
        "van"];

    fn defaults() -> Value {
        json!({"toolbar": "auto", "scale": 1.0, "border": "gold:base:0.45", "panel": "surface", "ink": "text",
              "swatches": ["love", "rose", "gold", "pine", "foam", "iris", "text", "base"], "ui": true, "cursor": {},
              "stamps": null, "bucket": null, "eraser": null, "undo": null, "seed": 1, "grid": null, "chrome": null,
              "chart": null, "pencil": null, "brush": null, "van": null, "picture": null})
    }

    fn check(c: &mut Chk) -> Result<()> {
        let side = c.get("toolbar").as_str().unwrap_or_default().to_owned();
        if !matches!(side.as_str(), "auto" | "left" | "right" | "top" | "bottom") {
            return Err(c.fail(format_args!("toolbar {} is none of auto, left, right, top, bottom (the side it stands on)", c.repr("toolbar"))));
        }
        c.num("scale", In(0.25, 4.0))?;
        for k in ["border", "panel", "ink"] {
            c.colour(k)?;
        }
        if c.colours("swatches")? > 12 {
            return Err(c.fail("swatches: at most 12 colours on the strip"));
        }
        let ui = c.flag("ui", " (false: the cursor and the paint without the app's chrome)")?;
        c.seed()?;
        let art = palette_of(c, &["base", "surface", "text", "subtle", "hl_high"])?;
        c.set("art", art);
        let cursor = cursor(c)?;
        c.set("cursor", cursor);
        let grid = !c.is_none("grid");
        if grid {
            c.int("grid", In(1.0, 32.0))?;
        } else {
            let mut given: Vec<String> = ["brush", "chart", "chrome", "pencil", "picture", "van"].iter().filter(|k| !c.is_none(k)).map(|k| k.to_string()).collect();
            for (t, keys) in [("stamps", STAMP_GRID), ("bucket", BUCKET_GRID)] {
                given.extend(keys.iter().filter(|k| c.get(t).get(**k).is_some()).map(|k| format!("{t} {k}")));
            }
            if !given.is_empty() {
                return Err(c.fail(format_args!("{} belong to the pixel style: give `grid` (a canvas pixel's size, px at 1080 on the short side)", given.join(", "))));
            }
        }
        let split = |v: &Value, own: &[&str]| -> (Map, Map) {
            v.as_object().into_iter().flatten().map(|(k, v)| (k.clone(), v.clone())).partition(|(k, _)| !own.contains(&k.as_str()))
        };
        let (st, st_grid) = split(c.get("stamps"), STAMP_GRID);
        let (bu, bu_grid) = split(c.get("bucket"), BUCKET_GRID);
        if !c.is_none("stamps") {
            let s = stamps(c, &st, st_grid.contains_key("shape"))?;
            c.set("stamps", s);
        }
        if !c.is_none("bucket") {
            let b = bucket(c, &bu)?;
            c.set("bucket", b);
        }
        if grid && !c.is_none("van") {
            let mut all = list(Some(c.get("eraser")));
            for v in list(Some(c.get("van"))) {
                let van = json!({"at": null, "dur": 0.6, "dir": "left", "chrome": false});
                let known = known(&van);
                let mut van = chk::over(van.clone(), tabled(&v, &known, &c.at("van"))?);
                van.insert("mode".into(), "van".into());
                all.push(van.into());
            }
            c.set("eraser", all);
        }
        let e = erasers(c)?;
        if !c.is_none("undo") {
            let m = tabled(c.get("undo"), &["back", "every", "lane", "min_db", "times"], &c.at("undo"))?.clone();
            let mut t = c.sub("undo", json!({"back": 0.3}), &m);
            t.num("back", In(0.05, 5.0))?;
            when(&mut t, &m)?;
            if c.is_none("stamps") && c.is_none("bucket") {
                return Err(c.fail("undo takes back stamps and fills: give `stamps` or `bucket`"));
            }
            c.set("undo", t.out);
        }
        if !grid && e.iter().any(|e| GRID_MODES.iter().any(|m| e["mode"] == *m)) {
            return Err(c.fail(format_args!("eraser modes {} belong to the pixel style: give `grid`", GRID_MODES.join(", "))));
        }
        c.set("eraser", e);
        if grid { pixel_style(c, ui, &side, &st_grid, &bu_grid) } else { Ok(()) }
    }

    fn timed(m: &mut Map, clock: &Clock) -> Result<()> {
        let what = format!("fx {} (paintapp)", m["index"]);
        let n = |m: &Map, k: &str| m.get(k).and_then(Value::as_f64).unwrap_or(0.0);
        let (f0, f1) = (n(m, "f0") as i64, n(m, "f1") as i64);
        for e in m.get_mut("eraser").and_then(Value::as_array_mut).into_iter().flatten().filter_map(Value::as_object_mut) {
            let mode = e["mode"].as_str().unwrap_or_default().to_owned();
            let mut at = n(e, "at");
            let frame = if GRID_MODES.contains(&mode.as_str()) {
                let g = on_frame(at, clock.fps, clock.frame0);
                at = (g - clock.frame0) as f64 / clock.fps;
                g
            } else {
                clock.frame(at)
            };
            let frames = super::run::round(n(e, "dur") * clock.fps).max(2);
            e.extend([("at", json!(at)), ("frame", json!(frame)), ("frames", json!(frames))].map(|(k, v)| (k.to_owned(), v)));
            let g = pyjson::g(at);
            if frame - 1 < clock.frame0 {
                anyhow::bail!("{what}: the eraser at {g} s has no frame before it to hold");
            }
            let last = frame + frames - 1;
            if frame < f0 || last >= f1 {
                anyhow::bail!("{what}: the eraser's frames {frame}..{last} run outside the span ({f0}..{})", f1 - 1);
            }
            if matches!(mode.as_str(), "boom" | "van" | "mixer") && frame - 1 < f0 {
                anyhow::bail!("{what}: the {mode} at {g} s holds the frame before it as the app drew it: begin the span a frame earlier at least");
            }
        }
        Ok(())
    }
}

impl Plan for Paintapp {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let Film::Any(kept) = cx.film(fx) else { return Ok(false) };
        match kept.downcast_ref::<State>() {
            Some(st) if self.grid.is_some() => paintgrid::draw(cx, fx, self, st, frame, out),
            Some(st) => painttoy::draw(cx, fx, self, st, frame, out),
            None => Ok(false),
        }
    }

    fn prepare(&self, cx: &Setup, fx: &Fx) -> Result<Film> {
        let of = |name: &str| self.times(fx, name, cx.hits);
        let times = Times { stamps: of("stamps")?, bucket: of("bucket")?, undo: of("undo")? };
        let items = paintplan::history(self, &times);
        if let Some((n, t)) = paintplan::flashes(self, &items) {
            anyhow::bail!("{}: {n} fills and erasers within a second from {} s: at most 3 big changes of the picture a second (flash-safe)",
                          fx.what(), pyjson::g(t));
        }
        let (mut files, mut face, mut kicks) = (Vec::new(), None, Vec::new());
        if let Some((st, refs)) = self.stamps.as_ref().and_then(|s| s.refs.as_ref().filter(|r| !r.is_null()).map(|r| (s, r))) {
            files = cx.reads.sprites(&refs.as_array().into_iter().flatten().map(sprites::named).collect::<Vec<_>>())?;
            face = st.face.as_ref().and_then(eyes::worn);
            if let Some(v) = &st.face {
                kicks = eyes::kicks(v, &times.stamps, cx.hits)?;
            }
        }
        Ok(Film::Any(Box::new(State {
            clicks: Clicks::new(self, fx.from, &times),
            times,
            items,
            files,
            face,
            kicks,
            kept: Kept::default(),
            grid: OnceLock::new(),
            window: OnceLock::new(),
        })))
    }

    fn sources(&self, _: &Fx, at: &At, out: &mut Vec<i64>) -> Result<()> {
        if self.grid.is_none() {
            out.extend(self.eraser.iter().find(|e| (e.frame..e.frame + e.frames).contains(&at.frame)).map(|e| e.frame - 1));
        }
        Ok(())
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        let fills = self.bucket.iter().flat_map(|b| b.at.iter().enumerate()).filter_map(|(j, c)| Point::of(&format!("b{j}"), c));
        let seams = self.eraser.iter().enumerate().filter_map(|(j, e)| Point::of(&format!("e{j}"), &e.seam));
        let clear = |(j, e): (usize, &Eraser)| e.clear.as_ref().map(|c| Point { tail: format!("c{j}"), expr: c.expr.clone() });
        out.extend(fills.chain(seams).chain(self.eraser.iter().enumerate().filter_map(clear)));
        out.extend(self.brush.iter().enumerate().filter(|(_, b)| b.sheet.is_none()).filter_map(|(j, b)| Point::of(&format!("w{j}"), &b.at)));
    }

    fn own_points(&self, _: &Fx, out: &mut Vec<(Point, Option<String>)>) {
        let own = self.brush.iter().enumerate().filter(|(_, b)| b.sheet.is_some());
        out.extend(own.filter_map(|(j, b)| Some((Point::of(&format!("w{j}"), &b.at)?, b.through.clone()))));
    }

    fn holds(&self) -> bool {
        !self.eraser.is_empty() && self.grid.is_none()
    }
}

/// What a paint program keeps for a film: its tools' seconds, all they made, its stamps' pictures and their face, and on
/// a grid where its window's parts lie and what the glove does.
pub struct State {
    pub times: Times,
    pub items: Vec<Item>,
    pub files: Vec<Arc<tiles::Sprite>>,
    pub face: Option<Face>,
    /// The seconds its pupils are kicked on.
    pub kicks: Vec<f64>,
    pub clicks: Clicks,
    pub kept: Kept,
    window: OnceLock<Window>,
    grid: OnceLock<(Layout, Hand)>,
}

impl State {
    /// Where the window's parts lie off a grid.
    pub fn window(&self, cx: &FrameFx, app: &Paintapp) -> &Window {
        self.window.get_or_init(|| Window::new(app, cx.wh()))
    }

    pub fn grid(&self, cx: &FrameFx, fx: &Fx, app: &Paintapp) -> Result<Option<&(Layout, Hand)>> {
        let Some(grid) = app.grid else { return Ok(None) };
        once(&self.grid, || {
            let lay = Layout::new(app, cx.wh(), f64::from(super::pixels::cell(grid, cx.size)));
            let hand = Hand::new(cx, fx, app, self, &lay)?;
            Ok((lay, hand))
        }).map(Some)
    }

    /// The stamp whose copies double, on which seconds, and how they lie.
    pub fn double<'a>(&self, app: &'a Paintapp, lay: &Layout) -> Option<(usize, &'a [f64], Doubling)> {
        let times = &app.stamps.as_ref()?.double.as_ref()?.times;
        let last = self.items.iter().rfind(|i| i.kind == Made::Stamp && i.t <= times[0])?;
        Some((last.j, times, Doubling::new(times.len(), lay.canvas, app.spot(lay, last.j))))
    }

    /// The swatch in use at `t`.
    pub fn picked(&self, app: &Paintapp, t: f64) -> usize {
        let ink = |i: &Item| match i.kind {
            Made::Fill => Some(app.fill_colour(i.j)),
            Made::Stamp => app.stamps.as_ref()?.color.as_ref().map(|c| c[i.j % c.len()]),
        };
        let swatch = |c: Rgb| app.swatches.iter().position(|s| (0..3).all(|k| (s[k] - c[k]).abs() < 1e-4));
        self.items.iter().take_while(|i| i.t <= t).filter_map(|i| swatch(ink(i)?)).last().unwrap_or(0)
    }
}

impl Paintapp {
    /// The names of its scene points, as they are kept.
    pub fn tails(&self, fx: &Fx) -> Vec<String> {
        let (mut points, mut own) = (Vec::new(), Vec::new());
        self.points(fx, &mut points);
        self.own_points(fx, &mut own);
        points.into_iter().chain(own.into_iter().map(|(p, _)| p)).map(|p| p.tail).collect()
    }

    /// The clip seconds of the span the tool `name` acts on.
    fn times(&self, fx: &Fx, name: &str, hits: Option<&Map>) -> Result<Vec<f64>> {
        let Some(tool) = fx.map.get(name).and_then(Value::as_object) else { return Ok(Vec::new()) };
        if let Some(t) = tool.get("times").and_then(Value::as_array) {
            return Ok(t.iter().filter_map(Value::as_f64).filter(|t| (fx.from..fx.to).contains(t)).collect());
        }
        let what = format!("{} {name}", fx.what());
        let Some(hits) = hits else {
            anyhow::bail!("{what}: lane {} needs the [audio] hits file (`mk timeline hits` writes it)", tool.get("lane").unwrap_or(&Value::Null).repr());
        };
        lanes::pick(hits, &lanes::choice(tool, &what)?, fx.from, fx.to).map_err(|e| anyhow::anyhow!("{what}: {e}"))
    }
}

const STAMP_GRID: &[&str] = &["color", "double", "lit", "shape", "turn"];
const BUCKET_GRID: &[&str] = &["cells", "ground", "pattern"];
const GRID_MODES: &[&str] = &["boom", "sweep", "van", "mixer"];
pub const ACCENTS: [&str; 6] = ["love", "gold", "rose", "pine", "foam", "iris"];
const SHAPES: &[&str] = &["star", "hanamaru", "heart", "check", "footprint", "arrow"];

/// A clearing of the canvas from second `at`: on `frames` frames from `frame` on.
#[derive(Debug, Clone, Deserialize)]
pub struct Eraser {
    pub at: f64,
    pub dur: f64,
    pub mode: String,
    pub center: [f64; 2],
    /// Of confetti, along the short side.
    pub pieces: i64,
    /// Short sides an eraser that rubs is wide.
    pub width: f64,
    pub fuse: f64,
    /// Whether it takes the window along.
    pub chrome: bool,
    /// Canvas pixels a block.
    pub blocks: i64,
    pub dir: String,
    /// Stickers it leaves.
    pub stays: usize,
    #[serde(default)]
    pub grow: Option<f64>,
    pub seam: Center,
    pub clear: Option<Clear>,
    #[serde(default)]
    pub frame: i64,
    #[serde(default)]
    pub frames: i64,
}

/// A scene point it is kept off.
#[derive(Debug, Clone, Deserialize)]
pub struct Clear {
    pub expr: String,
    pub radius: f64,
    pub soft: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Bucket {
    pub at: Vec<Center>,
    pub color: Vec<Rgb>,
    pub tolerance: f64,
    pub grow: f64,
    pub opacity: f64,
    #[serde(flatten)]
    pub tool: Tool,
    #[serde(default)]
    pub pattern: String,
    #[serde(default)]
    pub ground: Option<Rgb>,
    #[serde(default)]
    pub cells: u32,
}

/// How long what a tool makes stays, and the seconds it fades out over.
#[derive(Debug, Clone, Deserialize)]
pub struct Tool {
    pub life: Option<f64>,
    pub fade: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Stamps {
    pub refs: Option<Value>,
    pub face: Option<Value>,
    /// Short sides, and a second.
    pub size: f64,
    pub scroll: [f64; 2],
    pub at: Option<Vec<[f64; 2]>>,
    pub angle: f64,
    pub pop: f64,
    pub sparkle: bool,
    pub edge: Option<parts::Edge>,
    pub shadow: Option<parts::Shadow>,
    #[serde(flatten)]
    pub tool: Tool,
    #[serde(default)]
    pub shape: Option<Vec<String>>,
    #[serde(default)]
    pub color: Option<Vec<Rgb>>,
    #[serde(default)]
    pub turn: Option<Vec<f64>>,
    /// Seconds an arrow is filled for.
    #[serde(default)]
    pub lit: Option<f64>,
    #[serde(default)]
    pub double: Option<Double>,
}

/// The seconds a stamp's copies double on.
#[derive(Debug, Clone, Deserialize)]
pub struct Double {
    pub times: Vec<f64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Undo {
    pub back: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Cursor {
    pub kind: String,
    pub size: f64,
    pub travel: f64,
    #[serde(default, deserialize_with = "parts::or_none")]
    pub keys: Vec<CursorKey>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CursorKey {
    pub t: f64,
    pub at: [f64; 2],
    pub click: bool,
    #[serde(default)]
    pub tool: Option<String>,
}

/// The app's window: when and how it comes and goes, and the seconds that takes.
#[derive(Debug, Clone, Deserialize)]
pub struct Chrome {
    #[serde(rename = "in")]
    pub comes: Option<f64>,
    #[serde(rename = "out")]
    pub goes: Option<f64>,
    pub enter: String,
    pub leave: String,
    #[serde(rename = "move")]
    pub moves: f64,
}

/// The sticker chart in its tray.
#[derive(Debug, Clone, Deserialize)]
pub struct Chart {
    pub slots: usize,
    pub times: Vec<f64>,
    pub shape: String,
    pub color: Rgb,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Pencil {
    pub shape: Option<String>,
    pub points: Option<Vec<[f64; 2]>>,
    pub at: [f64; 2],
    pub size: f64,
    pub t: f64,
    pub dur: f64,
    pub color: Rgb,
    /// Canvas pixels.
    pub width: f64,
    pub wobble: f64,
    pub seed: i64,
    pub angle: f64,
}

/// A brush that follows a point from second `from` to `to`, seen through the shot of its `sheet`'s figure
/// ([`super::links`]).
#[derive(Debug, Clone, Deserialize)]
pub struct Brush {
    pub at: Center,
    pub kind: String,
    pub life: f64,
    pub color: Vec<Rgb>,
    pub from: f64,
    pub to: f64,
    pub sheet: Option<String>,
    pub through: Option<String>,
}

impl Paintapp {
    /// The frames its brush `j` needs its point on.
    pub fn own_frames(&self, fx: &Fx, j: usize, fps: f64, frame0: i64) -> std::ops::Range<i64> {
        let b = &self.brush[j];
        let a = on_frame(b.from, fps, frame0).max(fx.f0);
        a..(on_frame(b.to, fps, frame0) + 1).min(fx.f1).max(a)
    }
}

fn on_frame(t: f64, fps: f64, frame0: i64) -> i64 {
    (t * fps + 0.01).floor() as i64 + frame0
}

fn known(defaults: &Value) -> Vec<&str> {
    defaults.as_object().into_iter().flatten().map(|(k, _)| k.as_str()).collect()
}

fn tabled<'v>(v: &'v Value, known: &[&str], what: &str) -> Result<&'v Map> {
    let Some(m) = v.as_object() else { anyhow::bail!("{what} = {}: expected a table of {}", v.repr(), pyjson::sorted(known)) };
    if let Some(e) = chk::extra(m, known) {
        anyhow::bail!("{what}: unknown keys {e} (known: {})", pyjson::sorted(known));
    }
    Ok(m)
}

/// Palette slots by name, the accents after `slots`.
fn palette_of(c: &Chk, slots: &[&str]) -> Result<Map> {
    let what = c.at("art");
    slots.iter().chain(&ACCENTS).map(|s| Ok(((*s).to_owned(), json!(chk::colour(&json!(s), c.pal, &what)?)))).collect()
}

/// A tool's own `times` or `lane`.
fn when(t: &mut Table, spec: &Map) -> Result<()> {
    for (k, v) in [("times", Value::Null), ("lane", Value::Null), ("min_db", Value::Null), ("every", json!(1))] {
        t.set(k, spec.get(k).cloned().unwrap_or(v));
    }
    let mut k = Chk { t: Table { out: std::mem::take(&mut t.out), pal: t.pal, what: t.what.clone() }, spec, kind: "" };
    k.hits(true)?;
    t.out = k.t.out;
    Ok(())
}

fn spots(v: &Value, what: &str, points: bool) -> Result<Vec<Value>> {
    let one = std::slice::from_ref(v);
    let lone = v.is_object() || v.as_array().is_some_and(|a| a.len() == 2 && a.iter().all(chk::is_num));
    let list = if lone { one } else { v.as_array().map_or(&[][..], Vec::as_slice) };
    if list.is_empty() {
        let kinds = if points { "[x, y] or {point = \"<expression>\"}" } else { "[x, y]" };
        anyhow::bail!("{what} = {}: expected {kinds} (frame fractions), or a list of them", v.repr());
    }
    list.iter().map(|p| if points { chk::center(p, what) } else { chk::pair(p, what).map(|p| json!(p)) }).collect()
}

fn cursor(c: &Chk) -> Result<Value> {
    const TOOLS: &[&str] = &["pencil", "brush", "bucket", "stamp", "eraser", "firecracker", "van", "mixer", "undo"];
    let v = c.get("cursor");
    if v.is_null() || *v == json!(false) {
        return Ok(Value::Null);
    }
    let all = json!({});
    let v = if *v == json!(true) { &all } else { v };
    let m = tabled(v, &["keys", "kind", "size", "travel"], &c.at("cursor"))?;
    let mut t = c.sub("cursor", json!({"kind": "hand", "size": 0.1, "keys": null, "travel": 0.3}), m);
    t.one_of("kind", &["hand", "pencil"])?;
    t.nums(&[("size", In(0.02, 0.5)), ("travel", In(0.05, 2.0))])?;
    let none = json!([]);
    let v = if chk::truthy(t.get("keys")) { t.get("keys") } else { &none };
    let Some(keys) = v.as_array().filter(|a| a.iter().all(Value::is_object)) else {
        return Err(t.fail(format_args!("keys = {}: expected [{{t, at, click}}, ...]", v.repr())));
    };
    let w = t.at("keys");
    let mut got = Vec::with_capacity(keys.len());
    for k in keys {
        let m = tabled(k, &["at", "click", "t", "tool"], &w)?;
        let tool = m.get("tool").unwrap_or(&Value::Null);
        if !tool.is_null() && !tool.as_str().is_some_and(|t| TOOLS.contains(&t)) {
            anyhow::bail!("{w}: tool {} is none of {} (the pixel style's)", tool.repr(), TOOLS.join(", "));
        }
        let (Some(at_t), Some(at)) = (m.get("t"), m.get("at")) else {
            anyhow::bail!("{w}: {}: `t` (clip seconds) and `at` ([x, y] frame fractions) are required", k.repr());
        };
        let s = num(at_t, &format!("{w} t"), Any)?;
        let at = chk::pair(at, &format!("{w} at"))?;
        let click = m.get("click").unwrap_or(&Value::Bool(false));
        if !click.is_boolean() {
            anyhow::bail!("{w} click is true or false");
        }
        got.push((s, json!({"t": s, "at": at, "click": click, "tool": tool})));
    }
    got.sort_by(|a, b| a.0.total_cmp(&b.0));
    if got.windows(2).any(|k| k[0].0 == k[1].0) {
        anyhow::bail!("{w}: two keys at the same second");
    }
    t.set("keys", got.into_iter().map(|k| k.1).collect::<Vec<_>>());
    Ok(t.out.into())
}

fn yes(t: &Table, key: &str) -> Result<()> {
    if t.get(key).is_boolean() { Ok(()) } else { anyhow::bail!("{} is true or false", t.at(key)) }
}

fn life(t: &mut Table) -> Result<()> {
    t.num_opt("life", Ge(0.001))
}

fn stamps(c: &Chk, v: &Map, shapes: bool) -> Result<Value> {
    let d = json!({"sprites": null, "size": 0.16, "at": null, "angle": 12.0, "life": null, "fade": 0.25, "scroll": [0.0, 0.0], "pop": 0.3,
                   "sparkle": true, "edge": {"color": "#ffffff", "width": 8.0},
                   "shadow": {"color": "text", "offset": [0.004, 0.008], "blur": 6.0, "alpha": 0.3}});
    let mut names = known(&d);
    names.extend(["times", "lane", "min_db", "every"]);
    names.extend(eyes::KEYS);
    let v: Value = v.clone().into();
    let m = tabled(&v, &names, &c.at("stamps"))?;
    let own: Map = m.iter().filter(|(k, _)| d.get(k.as_str()).is_some()).map(|(k, v)| (k.clone(), v.clone())).collect();
    let mut t = c.sub("stamps", d.clone(), &own);
    let sprites = t.out.shift_remove("sprites").unwrap_or_default();
    if sprites.is_null() && !shapes {
        return Err(t.fail("`sprites` is required: registry slugs, files, globs or {tag = ...}, one or a list"));
    }
    let refs = if sprites.is_null() { Value::Null } else { sprites::refs(&sprites, &t.what, "sprites")?.into() };
    t.set("refs", refs);
    t.num("size", In(0.01, 1.0))?;
    if !t.is_none("at") {
        let at = spots(t.get("at"), &t.at("at"), false)?;
        t.set("at", at);
    }
    t.num("angle", In(0.0, 180.0))?;
    life(&mut t)?;
    t.num("fade", Ge(0.0))?;
    t.pair("scroll")?;
    t.num("pop", In(0.0, 2.0))?;
    yes(&t, "sparkle")?;
    for k in ["edge", "shadow"] {
        if *t.get(k) == json!(false) {
            t.set(k, Value::Null);
        }
    }
    parts::edge(&mut t)?;
    parts::shadow(&mut t)?;
    let face = eyes::face(m, &t, &t.what.clone())?;
    t.set("face", face);
    when(&mut t, m)?;
    Ok(t.out.into())
}

fn bucket(c: &Chk, v: &Map) -> Result<Value> {
    let d = json!({"at": null, "color": ["gold", "love", "foam", "iris", "rose", "pine"], "tolerance": 0.1, "grow": 0.3, "life": null, "fade": 0.3,
                   "opacity": 1.0});
    let mut names = known(&d);
    names.extend(["times", "lane", "min_db", "every"]);
    let v: Value = v.clone().into();
    let m = tabled(&v, &names, &c.at("bucket"))?;
    let mut t = c.sub("bucket", d.clone(), m);
    if t.is_none("at") {
        return Err(t.fail("`at` is required: the point a fill floods round, [x, y] of the frame or {point = \"<expression>\"}, or a list of them \
                           used in turn"));
    }
    let at = spots(t.get("at"), &t.at("at"), true)?;
    t.set("at", at);
    t.colours("color")?;
    t.nums(&[("tolerance", In(0.005, 1.0)), ("grow", In(0.1, 10.0))])?;
    life(&mut t)?;
    t.nums(&[("fade", Ge(0.0)), ("opacity", In(0.0, 1.0))])?;
    when(&mut t, m)?;
    Ok(t.out.into())
}

fn erasers(c: &Chk) -> Result<Vec<Value>> {
    let v = c.get("eraser");
    if v.is_null() {
        return Ok(Vec::new());
    }
    let list = list(Some(v));
    if list.is_empty() || !list.iter().all(Value::is_object) {
        return Err(c.fail(format_args!("eraser = {}: expected {{at, dur, mode, ...}} or a list of them", v.repr())));
    }
    let g = pyjson::g;
    let of = |k: &str| c.get(k).as_f64().unwrap_or(0.0);
    let (from, to) = (of("from"), of("to"));
    let d = json!({"at": null, "dur": 0.5, "mode": "confetti", "center": [0.5, 0.5], "pieces": 14, "width": 0.3, "fuse": 0.32, "chrome": false,
                   "to": null, "blocks": 14, "dir": "left", "stays": 0, "clear": null, "grow": null});
    let known = known(&d);
    let mut out: Vec<(f64, f64, Value)> = Vec::with_capacity(list.len());
    for e in &list {
        let mut t = c.sub("eraser", d.clone(), tabled(e, &known, &c.at("eraser"))?);
        if t.is_none("at") {
            return Err(t.fail("`at` is required: the clip second of the cut it reveals"));
        }
        t.one_of("mode", &["confetti", "wipe", "boom", "sweep", "van", "mixer"])?;
        let mode = t.str("mode").to_owned();
        if !t.is_none("to") {
            let dur = t.num("to", Any)? - t.num("at", Any)?;
            t.set("dur", dur);
        }
        t.out.shift_remove("to");
        t.one_of("dir", &["left", "right"])?;
        if t.get("center").is_object() && mode != "mixer" {
            return Err(t.fail(format_args!("center = {}: a scene point is the mixer's seam alone; give [x, y]", t.repr("center"))));
        }
        let seam = chk::center(t.get("center"), &t.at("center"))?;
        t.set("center", seam.get("at").cloned().unwrap_or(json!([0.5, 0.5])));
        t.set("seam", seam);
        let at = t.num("at", Any)?;
        let dur = t.num("dur", In(0.2, 10.0))?;
        t.int("pieces", In(3.0, 40.0))?;
        t.nums(&[("width", In(0.05, 1.0)), ("fuse", In(0.0, 5.0))])?;
        yes(&t, "chrome")?;
        t.int("blocks", In(2.0, 64.0))?;
        let stays = t.int("stays", In(0.0, 40.0))?;
        let v = t.get("clear");
        let clear = if v.is_null() { Value::Null } else { clear(v, &t)? };
        t.set("clear", clear);
        t.num_opt("grow", In(0.02, 10.0))?;
        let m = mode.repr();
        if stays != 0 && mode != "boom" {
            return Err(t.fail(format_args!("stays: the stamps a firecracker leaves; mode {m} has none")));
        }
        if !t.is_none("clear") && mode != "boom" && mode != "mixer" {
            return Err(t.fail(format_args!("clear keeps a firecracker's blocks and stays or a mixer's last blocks off a point; mode {m} has none")));
        }
        if !t.is_none("grow") && mode != "mixer" {
            return Err(t.fail(format_args!("grow: the time a mixer takes to reach the frame's far corner; mode {m}")));
        }
        if !(from <= at && at + dur <= to + 1e-9) {
            return Err(t.fail(format_args!("{} .. {} s runs outside the span ({} .. {})", g(at), g(at + dur), g(from), g(to))));
        }
        out.push((at, dur, t.out.into()));
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    if let Some(w) = out.windows(2).find(|w| w[0].0 + w[0].1 > w[1].0 + 1e-9) {
        return Err(c.fail(format_args!("the erasers at {} and {} s overlap", g(w[0].0), g(w[1].0))));
    }
    Ok(out.into_iter().map(|e| e.2).collect())
}

fn clear(v: &Value, t: &Table) -> Result<Value> {
    let m = v.as_object().filter(|m| chk::extra(m, &["point", "radius", "soft"]).is_none());
    let Some((m, p)) = m.and_then(|m| m.get("point").filter(|p| p.is_string()).map(|p| (m, p))) else {
        return Err(t.fail(format_args!("clear = {}: expected {{point = \"<expression>\", radius, soft}}", v.repr())));
    };
    Ok(json!({"expr": p, "radius": num(m.get("radius").unwrap_or(&json!(0.14)), &t.at("clear radius"), In(0.01, 0.5))?,
              "soft": num(m.get("soft").unwrap_or(&json!(2.0)), &t.at("clear soft"), In(1.0, 4.0))?}))
}

fn seconds(v: &Value, what: &str) -> Result<Vec<f64>> {
    let Some(a) = v.as_array() else { anyhow::bail!("{what} = {}: expected a list of clip seconds", v.repr()) };
    let mut t = a.iter().map(|t| num(t, what, Any)).collect::<Result<Vec<_>>>()?;
    t.sort_by(f64::total_cmp);
    Ok(t)
}

/// The keys of the pixel style.
fn pixel_style(c: &mut Chk, ui: bool, side: &str, st: &Map, bu: &Map) -> Result<()> {
    let pix = palette_of(c, &["base", "surface", "overlay", "muted", "subtle", "text"])?;
    c.set("pix", pix);
    let v = c.get("chrome");
    if *v == json!(false) || !ui {
        c.set("chrome", Value::Null);
    } else {
        let all = json!({});
        let v = if v.is_null() || *v == json!(true) { &all } else { v };
        let m = tabled(v, &["enter", "in", "leave", "move", "out"], &c.at("chrome"))?;
        let mut t = c.sub("chrome", json!({"in": null, "out": null, "enter": "pop", "leave": "cut", "move": 0.3}), m);
        t.one_of("enter", &["pop", "slide", "cut"])?;
        t.one_of("leave", &["pop", "slide", "cut"])?;
        t.num_opt("in", Any)?;
        t.num_opt("out", Any)?;
        t.num("move", In(0.05, 2.0))?;
        c.set("chrome", t.out);
    }
    if !matches!(side, "auto" | "left" | "bottom") {
        return Err(c.fail(format_args!("toolbar {}: the pixel style stands its tools on the left or along the bottom (auto: the left)", side.repr())));
    }
    if !c.is_none("chart") {
        let m = tabled(c.get("chart"), &["color", "shape", "slots", "times"], &c.at("chart"))?;
        let mut t = c.sub("chart", json!({"slots": 12, "times": [], "shape": "star", "color": "gold"}), m);
        t.one_of("shape", SHAPES)?;
        let n = t.int("slots", In(1.0, 24.0))?;
        let ts = seconds(t.get("times"), &t.at("times"))?;
        if ts.len() as i64 > n {
            return Err(t.fail(format_args!("{} times for {n} slots", ts.len())));
        }
        t.set("times", json!(ts));
        let col = chk::colour(t.get("color"), t.pal, &t.what)?;
        t.set("color", json!(col));
        c.set("chart", t.out);
    }
    if let Value::Object(own) = c.get("stamps").clone() {
        let mut t = Table { out: own, pal: c.pal, what: c.at("stamps") };
        let shapes = match st.get("shape") {
            None => Value::Null,
            Some(sh) => {
                let Some(n) = chk::names(sh).filter(|n| n.iter().all(|s| SHAPES.contains(&s.as_str()))) else {
                    return Err(t.fail(format_args!("shape = {}: one of {}, or a list of them", sh.repr(), SHAPES.join(", "))));
                };
                if !t.is_none("refs") {
                    return Err(t.fail("give `sprites` or `shape`, not both"));
                }
                json!(n)
            }
        };
        t.set("shape", shapes);
        let double = match st.get("double") {
            None => Value::Null,
            Some(d) => {
                let m = tabled(d, &["times"], &t.at("double"))?;
                let ts = seconds(m.get("times").unwrap_or(&json!([])), &t.at("double times"))?;
                if !(1..=8).contains(&ts.len()) {
                    return Err(t.fail("double: 1 to 8 `times` (the copies double ON each)"));
                }
                json!({"times": ts})
            }
        };
        t.set("double", double);
        let zero = json!(0.0);
        let given = st.get("turn").unwrap_or(&zero);
        let turn = |v: &Value| match v.as_str() {
            Some("right") => Some(0.0),
            Some("up") => Some(90.0),
            Some("left") => Some(180.0),
            Some("down") => Some(270.0),
            _ => v.as_f64(),
        };
        let turns: Option<Vec<f64>> = list(Some(given)).iter().map(turn).collect();
        let Some(turns) = turns.filter(|t| !t.is_empty()) else {
            return Err(t.fail(format_args!("turn = {}: degrees counter-clockwise or one of right, up, left, down, or a list of them (stamp by \
                                            stamp, in turn)", given.repr())));
        };
        t.set("turn", json!(turns));
        t.set("color", st.get("color").cloned().unwrap_or(json!("gold")));
        t.colours("color")?;
        t.set("lit", st.get("lit").cloned().unwrap_or_default());
        t.num_opt("lit", In(0.02, 30.0))?;
        c.set("stamps", t.out);
    }
    if let Value::Object(own) = c.get("bucket").clone() {
        let mut t = Table { out: own, pal: c.pal, what: c.at("bucket") };
        for (k, v) in [("pattern", json!("flat")), ("ground", json!("base")), ("cells", json!(2))] {
            t.set(k, bu.get(k).cloned().unwrap_or(v));
        }
        t.one_of("pattern", &["flat", "checks", "stripes", "dots", "bricks", "stars"])?;
        t.colour("ground")?;
        t.int("cells", In(1.0, 16.0))?;
        c.set("bucket", t.out);
    }
    for k in ["pencil", "brush"] {
        let v = c.get(k);
        let items = list(Some(v));
        if !items.iter().all(Value::is_object) {
            return Err(c.fail(format_args!("{k} = {}: expected a table or a list of them", v.repr())));
        }
        let got = items.iter().map(|v| if k == "pencil" { pencil(c, v) } else { brush(c, v) }).collect::<Result<Vec<_>>>()?;
        c.set(k, got);
    }
    c.set("van", Value::Null);
    let v = c.get("picture");
    if !v.is_null() {
        let what = c.at("picture");
        let rows: Option<Vec<&[Value]>> = v.as_array().filter(|a| !a.is_empty())
            .and_then(|a| a.iter().map(|k| k.as_array().filter(|k| k.len() == 2).map(Vec::as_slice)).collect());
        let Some(rows) = rows else { anyhow::bail!("{what} = {}: expected [[t, scale], ...]", v.repr()) };
        let of = |k: &[Value]| Ok([num(&k[0], &what, Any)?, num(&k[1], &format!("{what} scale"), In(0.1, 1.0))?]);
        let mut keys = rows.into_iter().map(of).collect::<Result<Vec<[f64; 2]>>>()?;
        keys.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
        c.set("picture", json!(keys));
    }
    Ok(())
}

fn pencil(c: &Chk, v: &Value) -> Result<Value> {
    const STROKES: &[&str] = &["star", "spiral", "heart", "circle", "check", "hanamaru"];
    let d = json!({"shape": null, "points": null, "at": [0.5, 0.5], "size": 0.3, "t": null, "dur": 0.8, "color": "text", "width": 1.5,
                   "wobble": 0.04, "seed": 0, "angle": 0.0});
    let mut t = c.sub("pencil", d.clone(), tabled(v, &known(&d), &c.at("pencil"))?);
    if t.is_none("shape") == t.is_none("points") {
        return Err(t.fail(format_args!("give a `shape` ({}) or `points` ([[x, y], ...] frame fractions)", STROKES.join(", "))));
    }
    if !t.is_none("shape") {
        t.one_of("shape", STROKES)?;
    }
    if t.is_none("t") {
        return Err(t.fail("`t` (the clip second the line starts) is required"));
    }
    if !t.is_none("points") {
        let what = t.at("points");
        let p = t.get("points").as_array().into_iter().flatten().map(|q| chk::pair(q, &what)).collect::<Result<Vec<_>>>()?;
        if p.len() < 2 {
            anyhow::bail!("{}: points: at least two", t.what);
        }
        t.set("points", json!(p));
    }
    t.pair("at")?;
    t.nums(&[("size", In(0.02, 1.5)), ("t", Any), ("dur", In(0.05, 20.0))])?;
    let col = chk::colour(t.get("color"), t.pal, &t.what)?;
    t.set("color", json!(col));
    t.nums(&[("width", In(0.5, 12.0)), ("wobble", In(0.0, 0.3))])?;
    t.seed()?;
    t.num("angle", Any)?;
    Ok(t.out.into())
}

fn brush(c: &Chk, v: &Value) -> Result<Value> {
    let d = json!({"at": null, "kind": "stars", "from": null, "to": null, "life": 0.6, "color": ACCENTS, "sheet": null});
    let mut t = c.sub("brush", d.clone(), tabled(v, &known(&d), &c.at("brush"))?);
    if t.is_none("at") {
        return Err(t.fail("`at` is required: {point = \"<expression>\"} (a scene point) or [x, y]"));
    }
    t.one_of("kind", &["stars", "bubbles", "drip"])?;
    for k in ["from", "to"] {
        if t.is_none(k) {
            t.set(k, c.get(k).clone());
        }
        t.num(k, Any)?;
    }
    if !t.is_none("sheet") && !(t.get("sheet").is_string() && t.get("at").is_object()) {
        return Err(t.fail(format_args!("sheet = {}: the name of the sheet whose live sticker the point rides (with at = {{point = ...}})",
                                       t.repr("sheet"))));
    }
    t.center("at")?;
    t.num("life", In(0.05, 5.0))?;
    let cs = chk::colours(t.get("color"), t.pal, &t.what)?;
    t.set("color", cs);
    Ok(t.out.into())
}
