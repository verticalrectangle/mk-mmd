//! The `[[fx]]` entries of a project: checked and timed once a film, and what mkr-post draws of each on every frame
//! (docs/design.md: Frame effects).
//!
//! An entry works on the finished pictures of a span of the cut, `from`..`to` (clip seconds), after the transitions,
//! inserts and glitches and before the screen type and the grade; entries may overlap, and apply in the order of the
//! table. One module a kind: its keys and their defaults, its check ([`Spec`]), its typed entry, and its ops on a frame
//! ([`Plan`]).
//!
//! [`plan`] makes the entries ([`Fx`]); [`FrameFx`] holds those of one output and what their planning keeps for a whole
//! film (hits picked, places found on a figure), so a frame's ops are arithmetic and frames are planned in any order, on
//! any thread. Grade A: the numbers are those of the reference.

use std::sync::Arc;

use anyhow::{Result, anyhow, bail};
use mk_base::np;
use mk_base::palette::Palette;
use mk_base::pyjson::{self, Repr};
use mkr_post::fx::Op;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use chk::{Any, Chk, Ge, In, Map, Table, num};
use parts::keyed;
pub use parts::{Center, Mask, Rgb};
pub use run::{FrameFx, Missing, Outputs, Reads, missing};

pub mod breathe;
pub mod chk;
pub mod laid;
pub mod lettering;
pub mod hand;
pub mod lanes;
pub mod links;
pub mod paintgrid;
pub mod paintpen;
pub mod paintplan;
mod sheetdesk;
mod boothdraw;
mod cup;
mod printsdraw;
mod rewinddraw;
pub mod painttoy;
pub mod parts;
pub mod run;
pub mod skydraw;
pub mod strokes;
pub mod tiles;

/// The frame of clip second `t`, rounded as the build rounds.
pub fn frame_of(t: f64, fps: f64, frame0: i64) -> i64 {
    np::rint(frame0 as f64 + t * fps) as i64
}

pub(crate) const MASKS: &[&str] = &["figure", "ground"];

/// The keys any entry may give, besides its kind's own and `strength`.
const COMMON: &[&str] = &["kind", "from", "to", "aspect", "rect", "feather", "shots"];
/// What an `aspect.<output>` table may not set: every output draws one span of one figure.
const FIXED: &[&str] = &["kind", "from", "to", "objects", "shot", "aspect"];

/// What a kind takes and how it is checked.
pub trait Spec: DeserializeOwned {
    /// Its keys beside every entry's own.
    const KEYS: &'static [&'static str];
    const STRENGTH: bool = true;
    /// The keys an `era` fills in.
    fn era(_spec: &Map, _what: &str) -> Result<Option<Map>> {
        Ok(None)
    }
    fn defaults() -> Value;
    fn check(c: &mut Chk) -> Result<()>;
    /// The frames of the entry's own seconds, once `index`, `f0` and `f1` are on it.
    fn timed(_m: &mut Map, _clock: &Clock) -> Result<()> {
        Ok(())
    }
    /// What only the timed entry shows: a frame it reads past the clip's end.
    fn settled(_fx: &Fx, _clock: &Clock) -> Result<()> {
        Ok(())
    }
}

/// A frame and what it is counted against.
#[derive(Clone, Copy)]
pub struct At<'a> {
    pub frame: i64,
    pub frame0: i64,
    pub fps: f64,
    /// The [audio] hits file.
    pub hits: Option<&'a Map>,
}

/// A point of the scene an effect needs projected on the frames of its span: `key` is the entry's own (`x3`) and the tail
/// named here.
#[derive(Debug, Clone, PartialEq)]
pub struct Point {
    pub tail: String,
    pub expr: String,
}

impl Point {
    pub fn of(tail: &str, c: &Center) -> Option<Point> {
        c.expr().map(|e| Point { tail: tail.to_owned(), expr: e.to_owned() })
    }
}

/// What a figure's layer is named by: its object patterns, and the shot it is seen through when that is not the cut's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Figure {
    pub objects: Vec<String>,
    pub shot: Option<String>,
}

/// What a frame of an entry takes, once it is typed.
pub trait Plan {
    /// The ops of the entry on `frame`, added to `out` (none where it leaves the picture as it is); false when mkr-post
    /// does not draw it there.
    fn ops(&self, _cx: &FrameFx, _fx: &Fx, _frame: i64, _out: &mut Vec<Op>) -> Result<bool> {
        Ok(false)
    }

    /// The other frames of the cut it reads on a frame, before those outside the clip are left out.
    fn sources(&self, _fx: &Fx, _at: &At, _out: &mut Vec<i64>) -> Result<()> {
        Ok(())
    }

    /// The points of the scene it needs through the camera of the shot in the cut.
    fn points(&self, _fx: &Fx, _out: &mut Vec<Point>) {}

    /// The points it needs through a shot of its own (None: the shot in the cut on the frames it reads).
    fn own_points(&self, _fx: &Fx, _out: &mut Vec<(Point, Option<String>)>) {}

    /// Whether it reads the layer of its `objects`.
    fn uses_figure(&self, fx: &Fx) -> bool {
        fx.masked()
    }

    /// Figures it reads beside its `objects`.
    fn figures(&self, _out: &mut Vec<Figure>) {}

    /// Whether it shows frames of the cut from before as they reached it.
    fn holds(&self) -> bool {
        false
    }

    /// Whether `frame`, one it reads, is shown as it reached the effect.
    fn held(&self, _fx: &Fx, _frame: i64) -> bool {
        self.holds()
    }

    /// Whether it reads its own scene points on the frames before that it reads, besides its own frame.
    fn points_before(&self) -> bool {
        self.holds()
    }

    /// Whether its figure is set or moved about a pivot found on it on the span's first frame.
    fn found_pivot(&self) -> bool {
        false
    }

    /// Whether planning measures its figure on every frame it is on and on those it reads, not on the span's first alone.
    fn measures(&self) -> bool {
        false
    }

    /// The name of the sheet whose sticker planning measures wherever that lies.
    fn follows(&self) -> Option<&str> {
        None
    }

    /// The frames whose picture planning draws itself, to read a colour off it.
    fn looked_at(&self) -> Vec<i64> {
        Vec::new()
    }

    /// Whether it draws its `rect` itself.
    fn draws_rect(&self) -> bool {
        false
    }

    /// What a frame needs of the whole span (`run::Film`), worked out when an output's entries are taken up.
    fn prepare(&self, _cx: &run::Setup, _fx: &Fx) -> Result<run::Film> {
        Ok(run::Film::None)
    }
}

/// Whether an entry is the cut's own picture's (drawn before the transitions), the incoming shot's in its transition's
/// window, or neither.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Under {
    #[default]
    No,
    Cut,
    Incoming,
}

/// One entry, checked and timed: on the frames `f0`..`f1`.
#[derive(Debug, Clone)]
pub struct Fx {
    pub index: usize,
    pub kind: Kind,
    pub f0: i64,
    pub f1: i64,
    pub from: f64,
    pub to: f64,
    /// `[t, v]` clip seconds.
    pub strength: Vec<[f64; 2]>,
    /// Fractions of the frame.
    pub rect: Option<[f64; 4]>,
    /// px at 1080 on the short side.
    pub feather: f64,
    pub name: Option<String>,
    pub under: Under,
    pub objects: Vec<String>,
    pub shot: Option<String>,
    /// The shots it is kept to (`fx_shots` narrows `f0`..`f1` to theirs; `plate_f0`..`plate_f1` stays the span's).
    pub shots: Option<Vec<String>>,
    pub plate_f0: i64,
    pub plate_f1: i64,
    /// Its `aspect.<output>` tables, each as an entry of its own.
    pub aspect: Vec<(String, Fx)>,
    /// The entry as it was checked: every key with its default filled in.
    pub map: Arc<Map>,
    pub body: Arc<Body>,
}

/// `strength`, whose scalar form is a lone key.
#[derive(Deserialize)]
struct Common {
    index: usize,
    f0: i64,
    f1: i64,
    from: f64,
    to: f64,
    strength: Vec<[f64; 2]>,
    rect: Option<[f64; 4]>,
    feather: f64,
    name: Option<String>,
    #[serde(default)]
    under: Value,
    #[serde(default)]
    objects: Option<Vec<String>>,
    #[serde(default)]
    shot: Option<String>,
}

impl Fx {
    /// The typed entry of a checked and timed map.
    fn typed(kind: Kind, map: Map, shots: Option<Vec<String>>, aspect: Vec<(String, Fx)>) -> Result<Fx> {
        let map = Value::Object(map);
        let c = Common::deserialize(&map)?;
        let body = Arc::new(Body::of(kind, &map).map_err(|e| anyhow!("fx {} ({}): {e}", c.index, kind.name()))?);
        let Value::Object(map) = map else { unreachable!("made of a map above") };
        Ok(Fx {
            index: c.index,
            kind,
            f0: c.f0,
            f1: c.f1,
            from: c.from,
            to: c.to,
            strength: c.strength,
            rect: c.rect,
            feather: c.feather,
            name: c.name,
            under: match c.under {
                Value::Bool(true) => Under::Cut,
                Value::String(_) => Under::Incoming,
                _ => Under::No,
            },
            objects: c.objects.unwrap_or_default(),
            shot: c.shot,
            shots,
            plate_f0: c.f0,
            plate_f1: c.f1,
            aspect,
            map: Arc::new(map),
            body,
        })
    }

    /// The entry with some of its checked keys changed (a link found, a palette's colours mixed).
    pub fn with(&self, change: impl FnOnce(&mut Map)) -> Result<Fx> {
        let mut map = (*self.map).clone();
        change(&mut map);
        let fx = Fx::typed(self.kind, map, self.shots.clone(), self.aspect.clone())?;
        Ok(Fx { f0: self.f0, f1: self.f1, ..fx })
    }

    /// `change` made to it and to each of its `aspect` entries.
    pub fn change(&mut self, change: impl Fn(&mut Map)) -> Result<()> {
        for (_, e) in &mut self.aspect {
            *e = e.with(&change)?;
        }
        *self = self.with(&change)?;
        Ok(())
    }

    /// `change` made to it and to each of its `aspect` entries, where it says there is one.
    pub fn revise(&mut self, mut change: impl FnMut(&Fx, &mut Map) -> Result<bool>) -> Result<()> {
        let mut own = self.aspect.clone();
        for e in std::iter::once(&mut *self).chain(own.iter_mut().map(|(_, e)| e)) {
            let mut map = (*e.map).clone();
            if change(e, &mut map)? {
                *e = e.with(|m| *m = map)?;
            }
        }
        self.aspect = own;
        Ok(())
    }

    pub fn plan(&self) -> &dyn Plan {
        self.body.plan()
    }

    /// The entry as the output named `output` draws it.
    pub fn for_output(&self, output: Option<&str>) -> &Fx {
        output.and_then(|o| self.aspect.iter().find(|(n, _)| n == o)).map_or(self, |(_, e)| e)
    }

    /// The entry and its `aspect` entries.
    pub fn all(&self) -> impl Iterator<Item = &Fx> {
        std::iter::once(self).chain(self.aspect.iter().map(|(_, e)| e))
    }

    pub fn on(&self, frame: i64) -> bool {
        (self.f0..self.f1).contains(&frame)
    }

    /// Its strength at clip second `t`.
    pub fn level(&self, t: f64) -> f64 {
        keyed(&self.strength, t)
    }

    /// Its strength at `t`, kept to 0..1.
    pub fn share(&self, t: f64) -> f64 {
        self.level(t).clamp(0.0, 1.0)
    }

    /// 0..1 through the span: 0 on its first frame, 1 on its last.
    pub fn progress(&self, frame: i64) -> f64 {
        let n = self.f1 - 1 - self.f0;
        if n <= 0 { 1.0 } else { (frame - self.f0) as f64 / n as f64 }
    }

    fn masked(&self) -> bool {
        self.map.get("mask").is_some_and(|m| !m.is_null())
    }

    /// `fx 3 (lens)`.
    pub fn what(&self) -> String {
        format!("fx {} ({})", self.index, self.kind.name())
    }

    /// The key of its scene points: `x3`, before the tail that names one of several.
    pub fn point_key(&self) -> String {
        format!("x{}", self.index)
    }

    /// The scene points it needs projected through the camera of the shot in the cut: (key, expression).
    pub fn points(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        self.plan().points(self, &mut out);
        out.into_iter().map(|p| (format!("x{}{}", self.index, p.tail), p.expr)).collect()
    }

    /// The scene points it needs through a shot of its own: (key, expression, shot).
    pub fn own_points(&self) -> Vec<(String, String, Option<String>)> {
        let mut out = Vec::new();
        self.plan().own_points(self, &mut out);
        out.into_iter().map(|(p, s)| (format!("x{}{}", self.index, p.tail), p.expr, s)).collect()
    }

    /// Whether it reads the layer of its figure (`objects`).
    pub fn uses_figure(&self) -> bool {
        self.plan().uses_figure(self)
    }

    /// Its figure.
    pub fn figure(&self) -> Figure {
        Figure { objects: self.objects.clone(), shot: self.shot.clone() }
    }

    /// The figures it reads beside its own.
    pub fn figures(&self) -> Vec<Figure> {
        let mut out = Vec::new();
        self.plan().figures(&mut out);
        out
    }

    pub fn holds(&self) -> bool {
        self.plan().holds()
    }

    pub fn held(&self, frame: i64) -> bool {
        self.plan().held(self, frame)
    }

    pub fn points_before(&self) -> bool {
        self.plan().points_before()
    }

    /// The other frames of the cut it reads on `at.frame`, the clip's own only.
    pub fn sources(&self, at: &At) -> Result<Vec<i64>> {
        let mut out = Vec::new();
        self.plan().sources(self, at, &mut out)?;
        if at.frame != self.f0 && !out.contains(&self.f0) && self.all().any(|e| e.plan().found_pivot()) {
            out.push(self.f0);
        }
        out.retain(|f| *f >= at.frame0);
        Ok(out)
    }

    /// The clip seconds it fires or steps on: its `times`, or those it picks from its lane of the hits file.
    pub fn hit_times(&self, hits: Option<&Map>) -> Result<Vec<f64>> {
        if let Some(t) = self.map.get("times").and_then(Value::as_array) {
            return Ok(t.iter().filter_map(Value::as_f64).collect());
        }
        picked(&self.map, self, hits)
    }
}

/// The hits `spec` (a table with a `lane`) of entry `fx` picks in its span.
pub(crate) fn picked(spec: &Map, fx: &Fx, hits: Option<&Map>) -> Result<Vec<f64>> {
    if let Some(t) = spec.get("times").and_then(Value::as_array) {
        return Ok(t.iter().filter_map(Value::as_f64).collect());
    }
    let what = fx.what();
    let lane = spec.get("lane").unwrap_or(&Value::Null);
    let Some(hits) = hits else {
        bail!("{what}: lane {} needs the [audio] hits file (`mk timeline hits` writes it)", lane.repr());
    };
    lanes::pick(hits, &lanes::choice(spec, &what)?, fx.from, fx.to).map_err(|e| anyhow!("{what}: {e}"))
}

/// `rect` (frame fractions; false or none: the whole frame) and its `feather`.
fn rect(spec: &Map, what: &str) -> Result<(Value, f64)> {
    let r = spec.get("rect").filter(|r| !r.is_null() && **r != json!(false));
    let Some(r) = r else {
        if spec.get("feather").is_some_and(chk::truthy) {
            bail!("{what}: feather softens the edge of a `rect`: give the rect");
        }
        return Ok((Value::Null, 0.0));
    };
    let Some(list) = r.as_array().filter(|a| a.len() == 4) else {
        bail!("{what}: rect = {}: expected [x0, y0, x1, y1] (frame fractions, 0, 0 the top left)", r.repr());
    };
    let v = list.iter().map(|v| num(v, &format!("{what} rect"), In(0.0, 1.0))).collect::<Result<Vec<_>>>()?;
    if v[2] <= v[0] || v[3] <= v[1] {
        bail!("{what}: rect = {}: x1 must be right of x0 and y1 below y0", json!(v).repr());
    }
    let feather = num(spec.get("feather").unwrap_or(&json!(0.0)), &format!("{what} feather"), Ge(0.0))?;
    Ok((json!(v), feather))
}

/// One entry with its kind's defaults, every key checked and its colours resolved; `aspect` holds its `aspect.<output>`
/// tables, each an entry of its own.
pub fn normalize(spec: &Value, pal: &Palette, label: &str) -> Result<Map> {
    let Some(spec) = spec.as_object() else { bail!("{label} {}: expected a table", spec.repr()) };
    let Some(kind) = spec.get("kind").and_then(Value::as_str).and_then(Kind::named) else {
        let names: Vec<&str> = KINDS.iter().map(|k| k.name()).collect();
        bail!("{label}: kind {} is none of {}", spec.get("kind").unwrap_or(&Value::Null).repr(), names.join(", "));
    };
    let what = format!("{label} ({})", kind.name());
    let r = kind.rules();
    let mut known: Vec<&str> = COMMON.iter().chain(r.keys).copied().chain(["name", "under"]).collect();
    if r.strength {
        known.push("strength");
    }
    if let Some(e) = chk::extra(spec, &known) {
        bail!("{what}: unknown keys {e} (known: {})", pyjson::sorted(&known));
    }
    if let Some(n) = spec.get("name").filter(|n| n.as_str().is_none_or(|n| n.trim().is_empty())) {
        bail!("{what}: name = {}: a non-empty string", n.repr());
    }
    if let Some(u) = spec.get("under").filter(|u| !u.is_boolean() && u.as_str() != Some("incoming")) {
        bail!("{what}: under = {}: true (the effect belongs to the cut's own picture: drawn before the transitions, inserts and \
               glitches), \"incoming\" (the next shot's picture: in the window of the transition its span starts in, drawn on \
               the incoming plate before it composes) or false", u.repr());
    }
    for k in ["from", "to"] {
        if !spec.contains_key(k) {
            bail!("{what}: `{k}` (clip seconds) is required");
        }
    }
    let mut out = chk::over((r.defaults)(), &(r.era)(spec, &what)?.unwrap_or_default());
    out.extend(spec.iter().map(|(k, v)| (k.clone(), v.clone())));
    let mut c = Chk { t: Table { out, pal, what }, spec, kind: kind.name() };
    let (from, to) = (c.num("from", Any)?, c.num("to", Any)?);
    if to <= from {
        return Err(c.fail(format_args!("`to` ({}) must come after `from` ({})", pyjson::g(to), pyjson::g(from))));
    }
    if !c.given("strength") {
        c.set("strength", 1.0);
    }
    c.keys("strength")?;
    let (r4, feather) = rect(spec, &c.what)?;
    c.set("rect", r4);
    c.set("feather", feather);
    (r.check)(&mut c)?;
    let aspect = aspects(&c, label)?;
    c.set("aspect", aspect);
    Ok(c.t.out)
}

fn aspects(c: &Chk, label: &str) -> Result<Map> {
    let mut out = Map::new();
    let Some(v) = c.spec.get("aspect") else { return Ok(out) };
    let Some(tables) = v.as_object() else {
        return Err(c.fail(format_args!("aspect = {}: expected tables of the entry's keys by output ([fx.aspect.<output>])", v.repr())));
    };
    for (name, over) in tables {
        let Some(over) = over.as_object() else {
            return Err(c.fail(format_args!("aspect.{name} = {}: expected a table of the entry's keys", over.repr())));
        };
        let fixed: Vec<&str> = FIXED.iter().copied().filter(|k| over.contains_key(*k)).collect();
        if !fixed.is_empty() {
            return Err(c.fail(format_args!("aspect.{name} may not set {}: every output has the same span and figure", pyjson::sorted(fixed))));
        }
        let mut base = c.spec.clone();
        base.shift_remove("aspect");
        base.extend(over.iter().map(|(k, v)| (k.clone(), v.clone())));
        out.insert(name.clone(), normalize(&Value::Object(base), c.pal, &format!("{label} aspect.{name}"))?.into());
    }
    Ok(out)
}

/// What the timing of an entry stands on.
pub struct Clock<'a> {
    pub data: &'a toml::Table,
    pub fps: f64,
    pub frame0: i64,
    pub last_frame: Option<i64>,
}

impl Clock<'_> {
    pub fn frame(&self, t: f64) -> i64 {
        frame_of(t, self.fps, self.frame0)
    }
}

/// The project's `[[fx]]` entries (mk.toml `data`), checked and timed: each span lies in the clip.
pub fn plan(data: &toml::Table, fps: f64, frame0: i64, pal: &Palette, last_frame: Option<i64>) -> Result<Vec<Fx>> {
    let clock = Clock { data, fps, frame0, last_frame };
    let one;
    let specs = match data.get("fx") {
        Some(toml::Value::Array(a)) => a.as_slice(),
        Some(t @ toml::Value::Table(_)) => {
            one = [t.clone()];
            &one
        }
        _ => &[],
    };
    specs.iter().enumerate().map(|(i, raw)| entry(i, &pyjson::from_toml(raw), &clock, pal)).collect()
}

/// Entry `i` of the table, checked and timed.
pub fn entry(i: usize, raw: &Value, clock: &Clock, pal: &Palette) -> Result<Fx> {
    let mut map = normalize(raw, pal, &format!("fx {i}"))?;
    let secs = |k: &str| map[k].as_f64().unwrap_or(0.0);
    let (from, to) = (secs("from"), secs("to"));
    let kind = map["kind"].as_str().and_then(Kind::named).ok_or_else(|| anyhow!("fx {i}: no kind"))?;
    let (f0, f1) = (clock.frame(from), clock.frame(to));
    let name = kind.name();
    if f1 - f0 < 1 {
        bail!("fx {i} ({name}): {}..{} s is under a frame", pyjson::g(from), pyjson::g(to));
    }
    if f0 < clock.frame0 || clock.last_frame.is_some_and(|l| f1 - 1 > l) {
        let last = clock.last_frame.map_or("None".into(), |l| l.to_string());
        bail!("fx {i} ({name}): frames {f0}..{} reach outside the clip ({}..{last})", f1 - 1, clock.frame0);
    }
    let shots = map.get("shots").and_then(chk::names);
    let Some(Value::Object(aspect)) = map.insert("aspect".into(), Value::Null) else { bail!("fx {i}: no aspect") };
    let time = |mut m: Map| -> Result<Map> {
        m.insert("index".into(), i.into());
        m.insert("f0".into(), f0.into());
        m.insert("f1".into(), f1.into());
        (kind.rules().timed)(&mut m, clock)?;
        Ok(m)
    };
    let mut others = Vec::with_capacity(aspect.len());
    let main = time(map)?;
    for (n, e) in aspect {
        let Value::Object(mut e) = e else { bail!("fx {i}: aspect.{n} is no entry") };
        e.shift_remove("aspect");
        others.push((n, Fx::typed(kind, time(e)?, shots.clone(), Vec::new())?));
    }
    let fx = Fx::typed(kind, main, shots, others)?;
    (kind.rules().settled)(&fx, clock)?;
    for (n, e) in &fx.aspect {
        same_reads(&fx, e, n, clock)?;
    }
    Ok(fx)
}

/// An `aspect.<output>` entry reads no frame its entry does not on any frame of the span: the layers a render draws are
/// planned from the entry.
fn same_reads(fx: &Fx, over: &Fx, name: &str, clock: &Clock) -> Result<()> {
    for frame in fx.f0..fx.f1 {
        let at = At { frame, frame0: clock.frame0, fps: clock.fps, hits: None };
        let mine = fx.sources(&at)?;
        let mut extra: Vec<i64> = over.sources(&at)?.into_iter().filter(|g| !mine.contains(g)).collect();
        extra.sort_unstable();
        extra.dedup();
        if !extra.is_empty() {
            extra.truncate(4);
            bail!("{}: aspect.{name} reads frames the entry does not ({extra:?} on frame {frame}): give the keys that choose them \
                   to the entry itself", fx.what());
        }
    }
    let (points, own) = (fx.points(), fx.own_points());
    if over.points().iter().any(|p| !points.contains(p))
        || (over.uses_figure() && !fx.uses_figure())
        || over.own_points().iter().any(|p| !own.contains(p))
    {
        bail!("{}: aspect.{name} reads scene points or a figure the entry does not: give the `center`, the marks' {{point}}, the \
               `mask` and a table's `track` to the entry itself", fx.what());
    }
    Ok(())
}

/// A kind's keys, defaults and check.
pub(crate) struct Rules {
    keys: &'static [&'static str],
    strength: bool,
    defaults: fn() -> Value,
    era: fn(&Map, &str) -> Result<Option<Map>>,
    check: fn(&mut Chk) -> Result<()>,
    timed: fn(&mut Map, &Clock) -> Result<()>,
    settled: fn(&Fx, &Clock) -> Result<()>,
}

macro_rules! kinds {
    ($($name:literal $variant:ident $module:ident,)*) => {
        $(pub mod $module;)*

        /// Every kind of entry, in the order an error lists them.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum Kind { $($variant,)* }

        pub const KINDS: &[Kind] = &[$(Kind::$variant,)*];

        /// An entry's typed keys.
        #[derive(Debug, Clone)]
        pub enum Body { $($variant($module::$variant),)* }

        impl Kind {
            pub const fn name(self) -> &'static str {
                match self { $(Kind::$variant => $name,)* }
            }

            pub fn named(name: &str) -> Option<Kind> {
                match name { $($name => Some(Kind::$variant),)* _ => None }
            }

            fn rules(self) -> Rules {
                match self { $(Kind::$variant => rules::<$module::$variant>(),)* }
            }
        }

        impl Body {
            fn of(kind: Kind, map: &Value) -> serde_json::Result<Body> {
                Ok(match kind { $(Kind::$variant => Body::$variant(Deserialize::deserialize(map)?),)* })
            }

            pub fn plan(&self) -> &dyn Plan {
                match self { $(Body::$variant(b) => b,)* }
            }
        }
    };
}

fn rules<T: Spec>() -> Rules {
    Rules {
        keys: T::KEYS,
        strength: T::STRENGTH,
        defaults: T::defaults,
        era: T::era,
        check: T::check,
        timed: T::timed,
        settled: T::settled,
    }
}

/// A colour as mkr-post keeps it.
/// An op that takes the entry's own checked numbers by their names, and `more` beside them.
pub(crate) fn of_entry<T: DeserializeOwned>(fx: &Fx, more: Value) -> Result<T> {
    let own = fx.map.iter().filter(|(k, _)| more.get(k.as_str()).is_none()).map(|(k, v)| (k.clone(), v.clone()));
    let all: Map = own.chain(more.as_object().cloned().unwrap_or_default()).collect();
    T::deserialize(Value::Object(all)).map_err(|e| anyhow!("{}: {e}", fx.what()))
}

pub(crate) fn f32s<const N: usize>(v: [f64; N]) -> [f32; N] {
    v.map(|v| v as f32)
}

//KINDS
pub mod fields;
pub mod masked;
pub mod remap;
pub mod curve;
pub mod onquad;
pub mod grade;
pub mod flow;
pub mod collage;
pub mod echoes;
pub mod eyes;
pub mod sprites;
pub mod table;
pub mod tabledraw;

kinds! {
    "lens" Lens lens,
    "echo" Echo echo,
    "slitscan" Slitscan slitscan,
    "push" Push push,
    "scope" Scope scope,
    "zoom" Zoom zoom,
    "shock" Shock shock,
    "slab" Slab slab,
    "tint" Tint tint,
    "halftone" Halftone halftone,
    "split" Split split,
    "mosh" Mosh mosh,
    "grid" Grid grid,
    "orbit" Orbit orbit,
    "mirror" Mirror mirror,
    "panels" Panels panels,
    "stack" Stack stack,
    "footage" Footage footage,
    "pixelsort" Pixelsort pixelsort,
    "film" Film film,
    "camcorder" Camcorder camcorder,
    "doodle" Doodle doodle,
    "booth" Booth booth,
    "liquid" Liquid liquid,
    "spiral" Spiral spiral,
    "flood" Flood flood,
    "mandala" Mandala mandala,
    "trails" Trails trails,
    "kaleido" Kaleido kaleido,
    "tunnel" Tunnel tunnel,
    "melt" Melt melt,
    "activity" Activity activity,
    "label" Label label,
    "digicam" Digicam digicam,
    "chrome" Chrome chrome,
    "gradmap" Gradmap gradmap,
    "invert" Invert invert,
    "testcard" Testcard testcard,
    "cards" Cards cards,
    "paintapp" Paintapp paintapp,
    "lasers" Lasers lasers,
    "clip" Clip clip,
    "cutout" Cutout cutout,
    "prints" Prints prints,
    "key" Key key,
    "shapes" Shapes shapes,
    "mist" Mist mist,
    "fog" Fog fog,
    "bokeh" Bokeh bokeh,
    "mitosis" Mitosis mitosis,
    "inset" Inset inset,
    "sheet" Sheet sheet,
    "fling" Fling fling,
    "thread" Thread thread,
    "rewind" Rewind rewind,
    "zap" Zap zap,
    "sky" Sky sky,
    "fuse" Fuse fuse,
    "star" Star star,
    "pixels" Pixels pixels,
    "screens" Screens screens,
    "sleeve" Sleeve sleeve,
    "dust" Dust dust,
    "contours" Contours contours,
    "stitch" Stitch stitch,
    "turn" Turn turn,
    "ruled" Ruled ruled,
    "tube" Tube tube,
    "formula" Formula formula,
}
