//! What several kinds of entry share, checked and typed: places, moves, colours a figure is drawn in, edges, shadows.

use anyhow::{Result, bail};
use mk_base::palette::Palette;
use mk_base::pyjson::{self, Repr};
use mk_base::tween::{self, clamp01};
use serde::Deserialize;
use serde_json::{Value, json};

use super::chk::{self, Any, Chk, Ge, In, Map, Table, num};

pub type Rgb = [f64; 3];
/// A 2 x 3 affine map, pixels to pixels.
pub type Affine = [[f64; 3]; 2];

/// Where an effect is centred: a place of the frame (fractions, 0, 0 its top left) or a point of the scene.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(tag = "mode", rename_all = "lowercase")]
pub enum Center {
    Frame { at: [f64; 2] },
    Point { expr: String },
}

impl Center {
    pub fn expr(&self) -> Option<&str> {
        match self {
            Center::Point { expr } => Some(expr),
            Center::Frame { .. } => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mask {
    Figure,
    Ground,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Edge {
    pub color: Rgb,
    /// px at 1080 on the short side.
    pub width: f64,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Shadow {
    pub color: Rgb,
    /// Frame heights.
    pub offset: [f64; 2],
    pub blur: f64,
    pub alpha: f64,
}

/// What a figure is drawn in, where it is not its picture (None).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum Fill {
    Flat(Rgb),
    /// "silkscreen": flat inks by its luma.
    Silk(String),
}

/// How a move arrives at a key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MoveEase {
    Inout,
    In,
    Out,
    Linear,
    Back,
    Step,
}

pub const MOVE_EASES: &[&str] = &["inout", "in", "out", "linear", "back", "step"];
/// `back_coeff(0.1)`: a `back` ease overshoots its key by 10 % of the way.
pub static BACK: std::sync::LazyLock<f64> = std::sync::LazyLock::new(|| tween::back_coeff(0.1).unwrap_or(0.0));

impl MoveEase {
    pub fn at(self, u: f64) -> f64 {
        match self {
            MoveEase::Linear => clamp01(u),
            MoveEase::Back => tween::pop(u, *BACK),
            MoveEase::Step => f64::from(u >= 1.0),
            MoveEase::In => tween::Ease::In.at(u),
            MoveEase::Out => tween::Ease::Out.at(u),
            MoveEase::Inout => tween::Ease::InOut.at(u),
        }
    }
}

/// How far a figure is moved from its rest: degrees counter-clockwise, frame heights, times.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct Move {
    pub turn: f64,
    pub dx: f64,
    pub dy: f64,
    pub scale: f64,
}

impl Move {
    pub const REST: Move = Move { turn: 0.0, dx: 0.0, dy: 0.0, scale: 1.0 };
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct MoveKey {
    pub t: f64,
    #[serde(flatten)]
    pub to: Move,
    pub ease: MoveEase,
}

/// A move at clip second `t`: from key to key by the ease of the key it arrives at, held outside them. A `step` is there
/// from the frame of its second on (`half`: half a frame's seconds, the rounding of a second to its frame).
pub fn move_at(keys: &[MoveKey], t: f64, half: f64) -> Move {
    let (Some(first), Some(last)) = (keys.first(), keys.last()) else { return Move::REST };
    if t <= first.t {
        return first.to;
    }
    for w in keys.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        if b.ease == MoveEase::Step && b.t - half <= t && t < b.t {
            return b.to;
        }
        if t < b.t {
            let e = b.ease.at((t - a.t) / (b.t - a.t));
            let go = |p: f64, q: f64| p + (q - p) * e;
            return Move {
                turn: go(a.to.turn, b.to.turn),
                dx: go(a.to.dx, b.to.dx),
                dy: go(a.to.dy, b.to.dy),
                scale: go(a.to.scale, b.to.scale),
            };
        }
    }
    last.to
}

/// The map of a move: turned and scaled about the pixel `pivot`, then shifted (`height`: a frame height in px).
pub fn move_matrix(m: Move, pivot: [f64; 2], height: f64) -> Affine {
    let a = m.turn.to_radians();
    let (c, s) = (m.scale * a.cos(), m.scale * a.sin());
    let [px, py] = pivot;
    [[c, s, px + m.dx * height - (c * px + s * py)], [-s, c, py + m.dy * height - (-s * px + c * py)]]
}

/// The map that scales a figure `s` times about its pixel `anchor` and puts that at pixel `to`.
pub fn placement(anchor: [f64; 2], to: [f64; 2], s: f64) -> Affine {
    [[s, 0.0, to[0] - s * anchor[0]], [0.0, s, to[1] - s * anchor[1]]]
}

/// Where `m` takes a point.
pub fn carried(m: &Affine, [x, y]: [f64; 2]) -> [f64; 2] {
    m.map(|r| r[0] * x + r[1] * y + r[2])
}

/// The map `a` after `b`.
pub fn compose(a: &Affine, b: &Affine) -> Affine {
    a.map(|r| [r[0] * b[0][0] + r[1] * b[1][0], r[0] * b[0][1] + r[1] * b[1][1], r[0] * b[0][2] + r[1] * b[1][2] + r[2]])
}

/// 0 to 1 with a soft start and a soft end.
pub fn smooth(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// Linear between `[t, v]` keys, held outside them.
pub fn keyed(keys: &[[f64; 2]], t: f64) -> f64 {
    if t <= keys[0][0] {
        return keys[0][1];
    }
    for w in keys.windows(2) {
        let ([t0, v0], [t1, v1]) = (w[0], w[1]);
        if t <= t1 {
            return v0 + (v1 - v0) * (t - t0) / (t1 - t0);
        }
    }
    keys[keys.len() - 1][1]
}

/// Entry `i` of a list, round and round.
pub fn pick<T>(values: &[T], i: i64) -> &T {
    &values[i.rem_euclid(values.len() as i64) as usize]
}

/// `{color, width}`, px at 1080 on the short side.
pub fn edge(t: &mut Table) -> Result<()> {
    let e = t.get("edge");
    if e.is_null() {
        return Ok(());
    }
    let ok = e.as_object().filter(|m| m.contains_key("color") && chk::extra(m, &["color", "width"]).is_none());
    let Some(m) = ok else {
        return Err(t.fail(format_args!("edge = {}: expected {{color, width}} (width in px at 1080 on the short side)", e.repr())));
    };
    let v = json!({"color": chk::colour(&m["color"], t.pal, &t.at("edge"))?,
                   "width": num(m.get("width").unwrap_or(&json!(3.0)), &t.at("edge width"), Ge(0.0))?});
    t.set("edge", v);
    Ok(())
}

pub fn shadow_defaults() -> Value {
    json!({"color": "#000000", "offset": [0.008, 0.012], "blur": 10.0, "alpha": 0.4})
}

/// `{color, offset, blur, alpha}`, the offset in frame heights, the blur px at 1080.
pub fn shadow(t: &mut Table) -> Result<()> {
    let s = t.get("shadow");
    if s.is_null() {
        return Ok(());
    }
    let Some(m) = s.as_object().filter(|m| chk::extra(m, &["color", "offset", "blur", "alpha"]).is_none()) else {
        return Err(t.fail(format_args!(
            "shadow = {}: expected {{color, offset, blur, alpha}} (offset [dx, dy] in frame heights, blur px at 1080)",
            s.repr()
        )));
    };
    let mut s = t.sub("shadow", shadow_defaults(), m);
    s.colour("color")?;
    s.pair("offset")?;
    s.nums(&[("blur", Ge(0.0)), ("alpha", In(0.0, 1.0))])?;
    t.set("shadow", s.out);
    Ok(())
}

/// `keys`: `[{t, turn, dx, dy, scale, ease}, ...]` in order of `t`; what a key leaves out stays as the key before it.
pub fn moves(t: &mut Table) -> Result<()> {
    let v = t.get("keys");
    if v.is_null() {
        t.set("keys", json!([]));
        return Ok(());
    }
    let list: Option<Vec<&Map>> = v.as_array().filter(|a| !a.is_empty()).and_then(|a| a.iter().map(Value::as_object).collect());
    let Some(list) = list else {
        return Err(t.fail(format_args!("keys = {}: expected [{{t, turn, dx, dy, scale, ease}}, ...]", v.repr())));
    };
    const KNOWN: &[&str] = &["t", "ease", "turn", "dx", "dy", "scale"];
    let what = t.at("keys");
    let mut raw = Vec::with_capacity(list.len());
    for k in list {
        if let Some(e) = chk::extra(k, KNOWN) {
            bail!("{what}: unknown keys {e} (known: {})", pyjson::sorted(KNOWN));
        }
        let Some(at) = k.get("t") else { bail!("{what}: {} has no `t` (clip seconds)", Value::Object(k.clone()).repr()) };
        if let Some(e) = k.get("ease").filter(|e| !e.as_str().is_some_and(|e| MOVE_EASES.contains(&e))) {
            bail!("{what}: ease {} is none of {}", e.repr(), MOVE_EASES.join(", "));
        }
        raw.push((num(at, &format!("{what} t"), Any)?, k));
    }
    raw.sort_by(|a, b| a.0.total_cmp(&b.0));
    if raw.windows(2).any(|w| w[0].0 == w[1].0) {
        bail!("{what}: two keys at the same second");
    }
    let mut last = json!({"turn": 0.0, "dx": 0.0, "dy": 0.0, "scale": 1.0});
    let mut out = Vec::with_capacity(raw.len());
    for (at, k) in raw {
        for c in ["turn", "dx", "dy", "scale"] {
            if let Some(v) = k.get(c) {
                last[c] = num(v, &format!("{what} {c}"), Any)?.into();
            }
        }
        let s = last["scale"].as_f64().unwrap_or(1.0);
        if s <= 0.0 {
            bail!("{what}: scale = {}: expected a positive number (times)", pyjson::g(s));
        }
        let mut key = last.clone();
        key["t"] = at.into();
        key["ease"] = k.get("ease").cloned().unwrap_or(json!("inout"));
        out.push(key);
    }
    t.set("keys", out);
    Ok(())
}

/// A silkscreen's `inks`: sets of 2 to 4 colours, the darkest band's first; by default the palette's darker of `base` and
/// `text`, then two of its accents, four sets.
pub fn inks(t: &mut Table) -> Result<()> {
    let v = match t.get("inks") {
        Value::Null => {
            let key = darker(t.pal, &t.what)?;
            json!([[key, "love", "gold"], [key, "pine", "rose"], [key, "iris", "foam"], [key, "gold", "love"]])
        }
        v => v.clone(),
    };
    let strings = v.as_array().is_some_and(|a| !a.is_empty() && a.iter().all(Value::is_string));
    let sets = if strings { json!([v]) } else { v };
    let ok = sets.as_array().filter(|a| !a.is_empty() && a.iter().all(|s| s.as_array().is_some_and(|s| (2..=4).contains(&s.len()))));
    let Some(list) = ok else {
        return Err(t.fail(format_args!("inks = {}: expected ink sets of 2 to 4 colours, the darkest band's first", sets.repr())));
    };
    let what = t.at("inks");
    let mut out = Vec::with_capacity(list.len());
    for s in list {
        let s: Result<Vec<Rgb>> = s.as_array().into_iter().flatten().map(|c| chk::colour(c, t.pal, &what)).collect();
        out.push(json!(s?));
    }
    t.set("inks", out);
    Ok(())
}

pub fn luma(c: Rgb) -> f64 {
    c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722
}

/// The darker of the palette's `base` and `text`.
fn darker(pal: &Palette, what: &str) -> Result<&'static str> {
    let of = |s: &str| chk::colour(&json!(s), pal, what).map(luma);
    Ok(if of("text")? < of("base")? { "text" } else { "base" })
}

/// `pivot`: "base", "center" or `[x, y]` of the figure's own frame.
pub fn pivot(t: &mut Table) -> Result<()> {
    match t.get("pivot").as_str() {
        Some("base" | "center") => Ok(()),
        Some(p) => Err(t.fail(format_args!("pivot {}: \"base\", \"center\" or [x, y] (frame fractions)", p.repr()))),
        None => t.pair("pivot").map(drop),
    }
}

/// What a figure turns and scales about: a place of its frame, or one found on it on the span's first frame.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum Pivot {
    At([f64; 2]),
    /// "base": the middle of its box's bottom edge; "center": its centroid.
    Found(String),
}

/// A collage's figure: where it comes from, stands and moves, and what it is drawn in.
#[derive(Debug, Clone, Deserialize)]
pub struct Figure {
    #[serde(default)]
    pub back: Vec<Option<super::fields::Back>>,
    pub fill: Vec<Option<Fill>>,
    pub edge: Option<Edge>,
    pub shadow: Option<Shadow>,
    pub inks: Vec<Vec<Rgb>>,
    pub offset: [f64; 2],
    #[serde(flatten)]
    pub stand: Stand,
}

/// Where a figure stands in the frame, and how its keys move it.
#[derive(Debug, Clone, Deserialize)]
pub struct Stand {
    #[serde(default)]
    pub at: Option<[f64; 2]>,
    #[serde(default)]
    pub height: Option<f64>,
    #[serde(deserialize_with = "or_none")]
    pub keys: Vec<MoveKey>,
    pub pivot: Pivot,
}

/// A list that may be null: none.
pub fn or_none<'de, T: Deserialize<'de>, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<T>, D::Error> {
    Ok(Option::deserialize(d)?.unwrap_or_default())
}

impl Stand {
    /// Whether `at` or `height` set it into the frame.
    pub fn placed(&self) -> bool {
        self.at.is_some() || self.height.is_some()
    }

    /// Whether it moves or is set about a pivot found on the figure on the span's first frame.
    pub fn found_pivot(&self) -> bool {
        (!self.keys.is_empty() || self.placed()) && matches!(self.pivot, Pivot::Found(_))
    }
}

pub const FIGURE_KEYS: &[&str] = &["objects", "back", "fill", "edge", "shadow", "keys", "pivot", "inks", "offset", "shot", "at",
                                   "height", "times", "lane", "min_db", "every"];

/// Where a figure is taken from and set: a `shot` of its own, a place, a height.
pub fn placed(c: &mut Table) -> Result<()> {
    if !c.is_none("shot") && c.str("shot").trim().is_empty() {
        return Err(c.fail(format_args!(
            "shot = {}: expected the name of a [[shot]] (typically one with plate = true) whose own render the figure is \
             taken from",
            c.repr("shot")
        )));
    }
    if !c.is_none("at") {
        c.pair("at")?;
    }
    c.num_opt("height", In(0.01, 10.0))
}

/// A collage's keys.
pub fn figure(c: &mut Chk) -> Result<()> {
    if !c.given("objects") {
        return Err(c.fail("`objects` is required: the figure, object patterns (`name*`, `@collection`, `prop:key`)"));
    }
    c.objects(chk::PATTERNS)?;
    super::fields::backs(c)?;
    let fill = chk::fills(c.get("fill"), c.pal, &c.at("fill"))?;
    c.set("fill", fill);
    edge(c)?;
    shadow(c)?;
    moves(c)?;
    pivot(c)?;
    placed(c)?;
    inks(c)?;
    c.pair("offset")?;
    c.hits(false)
}

/// A video's own keys: the `clip` (a file or an asset slug), its second `in` on the span's first frame, its `rate`,
/// `loop`, `mirror` and `focus`.
pub fn clip_keys(c: &mut Chk) -> Result<()> {
    if c.str("clip").trim().is_empty() {
        return Err(c.fail("`clip` is required: a video file (project-relative or absolute) or an asset slug"));
    }
    c.nums(&[("in", Ge(0.0)), ("rate", In(0.0, 16.0))])?;
    c.flag("loop", "")?;
    c.flag("mirror", "")?;
    let f = c.pair("focus")?;
    if !f.iter().all(|x| (0.0..=1.0).contains(x)) {
        return Err(c.fail(format_args!("focus = {}: [x, y] in 0..1 of the video", c.repr("focus"))));
    }
    Ok(())
}
