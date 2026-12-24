//! The figure printed as a hard copy, two inks on a page: masses of shadow, blocks and rules laid by keys, a reflection.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::{self, Repr};
use mkr_post::fx::{Op, sleeve as post};

use super::chk::{self, Any, Chk, In, Map, num};
use super::parts::{MOVE_EASES, keyed};
use super::run::round;
use super::{Center, Figure, FrameFx, Fx, Plan, Point, Rgb, Spec, f32s};

#[derive(Debug, Clone, Deserialize)]
pub struct Sleeve {
    pub paper: Rgb,
    pub ink: Rgb,
    pub ground: String,
    pub solid: bool,
    pub level: f64,
    pub adapt: f64,
    pub radius: f64,
    pub grain: f64,
    pub outline: f64,
    pub rim: f64,
    pub light: Option<Light>,
    pub spot: Option<Spot>,
    pub reflection: Option<Reflection>,
    pub blocks: Vec<Piece<Block>>,
    pub rules: Vec<Piece<Rule>>,
    pub step: f64,
    pub boil: f64,
    pub rough: f64,
    pub shadow: Cast,
    pub seed: i64,
}

impl Spec for Sleeve {
    const KEYS: &'static [&'static str] = &["adapt", "blocks", "boil", "grain", "ground", "ink", "level", "light",
        "objects", "outline", "paper", "radius", "reflection", "rim", "rough", "rules", "seed", "shadow", "solid",
        "spot", "step"];

    fn defaults() -> Value {
        json!({"paper": "surface", "ink": "text", "ground": "page", "solid": false, "level": 0.58, "adapt": 0.5,
              "radius": 24.0, "grain": 1.4, "outline": 2.0, "rim": 0.0, "light": {}, "spot": null, "reflection": null,
              "blocks": [], "rules": [], "step": 12.0, "boil": 8.0, "rough": 1.6, "shadow": {"color": "text", "alpha":
              0.3}, "seed": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        if !c.spec.contains_key("objects") {
            return Err(c.fail("`objects` is required: the figure printed as a hard copy (object patterns)"));
        }
        c.objects(chk::PATTERNS)?;
        c.colour("paper")?;
        c.colour("ink")?;
        if !matches!(c.str("ground"), "page" | "picture") {
            return Err(c.fail(format_args!("ground {} is none of page, picture (the page, or the picture behind her as it reached the effect)",
                                           c.repr("ground"))));
        }
        c.flag("solid", "").map_err(|_| c.fail("solid is true (one flat silhouette of ink) or false (a hard copy of her picture)"))?;
        c.nums(&[("level", In(0.02, 0.98)), ("adapt", In(0.0, 0.95)), ("radius", In(2.0, 120.0)), ("grain", In(0.0, 8.0)), ("outline", In(0.0, 12.0)),
                 ("rim", In(0.0, 40.0)), ("step", In(0.0, 240.0)), ("boil", In(0.0, 120.0)), ("rough", In(0.0, 40.0))])?;
        c.int("seed", In(0.0, f64::from(1 << 30)))?;
        let s = own(c.get("shadow"), &c.at("shadow"), &["alpha", "color"])?.clone();
        let mut t = c.sub("shadow", json!({"color": "text", "alpha": 0.3}), &s);
        t.colour("color")?;
        t.num("alpha", In(0.0, 1.0))?;
        c.set("shadow", t.out);
        let l = light(c)?;
        c.set("light", l);
        let s = spot(c)?;
        c.set("spot", s);
        let r = reflection(c)?;
        c.set("reflection", r);
        for (k, block) in [("blocks", true), ("rules", false)] {
            let v = c.get(k);
            let Some(list) = v.as_array().filter(|a| a.len() <= MOST) else {
                return Err(c.fail(format_args!("{k} = {}: a list of tables, at most {MOST}", v.repr())));
            };
            let got = list.iter().enumerate().map(|(i, v)| piece(c, v, &c.at(&format!("{k}[{i}]")), block)).collect::<Result<Vec<_>>>()?;
            c.set(k, got);
        }
        Ok(())
    }
}

impl Plan for Sleeve {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        if s <= 0.0 {
            return Ok(true);
        }
        let px = cx.px;
        // the blocks and rules move in steps
        let on = if self.step <= 0.0 { t } else { (t * self.step + 1e-6).floor() / self.step };
        let spot = match &self.spot {
            None => None,
            Some(p) => Some(post::Spot {
                layer: if p.objects.is_some() { Some(cx.figure(fx, 1, frame)?) } else { None },
                near: p.near.iter().flatten().map(|c| f32s(*c)).collect(),
                color: f32s(p.color),
                offset: f32s(p.offset.map(|v| v * px)),
                tolerance: p.tolerance as f32,
                level: p.level as f32,
            }),
        };
        let boil = if self.boil <= 0.0 { 0 } else { (t * self.boil + 1e-6).floor() as i64 };
        let mut pins = Pins { cx, fx, frame, next: usize::from(matches!(&self.reflection, Some(Reflection { line: Line::Point { .. }, .. }))) };
        out.push(Op::Sleeve(post::Sleeve {
            layer: cx.figure(fx, 0, frame)?,
            paper: f32s(self.paper),
            ink: f32s(self.ink),
            picture: self.ground == "picture",
            solid: self.solid,
            level: self.level as f32,
            adapt: self.adapt as f32,
            radius: round(self.radius * px).max(1) as u32,
            grain: self.grain as f32,
            outline: (self.outline * px) as f32,
            rim: (self.rim * px) as f32,
            rim_shadow: f32s(cast(RIM_LIFT, px)),
            rough: (self.rough * px) as f32,
            cut: (boil * 7919 + self.seed * 104729 + fx.index as i64 * 31) as u32,
            shade: f32s(self.shadow.color),
            shade_alpha: self.shadow.alpha as f32,
            px: px as f32,
            light: self.light.as_ref().and_then(|l| l.at(t, self.level)),
            spot,
            reflection: self.reflection.as_ref().map(|r| r.on(cx, fx, frame)).transpose()?,
            blocks: self.blocks.iter().enumerate().map(|(j, b)| pins.block(b, j, on)).filter_map(Result::transpose).collect::<Result<_>>()?,
            rules: self.rules.iter().map(|r| pins.rule(r, on)).filter_map(Result::transpose).collect::<Result<_>>()?,
            s: s as f32,
        }));
        Ok(true)
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        if let Some(Reflection { line: Line::Point { expr }, .. }) = &self.reflection {
            out.push(Point { tail: "r".into(), expr: expr.clone() });
        }
        let pin = |tag: char, j: usize, c: &Option<Center>| c.as_ref().and_then(|c| Point::of(&format!("{tag}{j}"), c));
        out.extend(self.blocks.iter().enumerate().filter_map(|(j, p)| pin('b', j, &p.pin)));
        out.extend(self.rules.iter().enumerate().filter_map(|(j, p)| pin('u', j, &p.pin)));
    }

    fn uses_figure(&self, _: &Fx) -> bool {
        true
    }

    fn figures(&self, out: &mut Vec<Figure>) {
        let objects = self.spot.as_ref().and_then(|s| s.objects.clone());
        out.extend(objects.map(|objects| Figure { objects, shot: None }));
    }
}

/// The light that puts part of her in shadow: from `from` degrees, `height` up, over `amount` of her; `body`: how soft she
/// turns from it.
#[derive(Debug, Clone, Deserialize)]
pub struct Light {
    pub from: Vec<[f64; 2]>,
    pub height: f64,
    pub amount: Vec<[f64; 2]>,
    pub body: f64,
}

/// A part of her in a second colour, printed a little off: objects of its own, or what is near some colours.
#[derive(Debug, Clone, Deserialize)]
pub struct Spot {
    pub color: Rgb,
    pub offset: [f64; 2],
    pub tolerance: f64,
    pub level: f64,
    pub objects: Option<Vec<String>>,
    #[serde(rename = "match")]
    pub near: Option<Vec<Rgb>>,
}

/// The line she is mirrored below: a height of the frame, keyed, or a scene point's.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "mode", rename_all = "lowercase")]
pub enum Line {
    Frame { keys: Vec<[f64; 2]> },
    Point { expr: String },
}

#[derive(Debug, Clone, Deserialize)]
pub struct Reflection {
    pub line: Line,
    pub gap: f64,
    pub shift: f64,
    pub color: Rgb,
    pub lie: Vec<[f64; 2]>,
    pub flat: f64,
    pub strips: Vec<[f64; 3]>,
    pub rough: f64,
}

/// A flat of colour, frame fractions; `lift`: how high its paper stands, px at 1080.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct Block {
    pub at: [f64; 2],
    pub size: [f64; 2],
    pub angle: f64,
    pub lift: f64,
    pub alpha: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct Rule {
    pub from: [f64; 2],
    pub to: [f64; 2],
    pub width: f64,
    pub alpha: f64,
}

/// A block or a rule: where it is, over the figure or under her, about a scene point, moved by keys.
#[derive(Debug, Clone, Deserialize)]
pub struct Piece<T> {
    pub values: T,
    pub color: Rgb,
    pub over: bool,
    pub pin: Option<Center>,
    pub keys: Vec<PieceKey<T>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PieceKey<T> {
    pub t: f64,
    pub ease: super::parts::MoveEase,
    pub values: T,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Cast {
    pub color: Rgb,
    pub alpha: f64,
}

const MOST: usize = 24;

fn own<'v>(v: &'v Value, what: &str, known: &[&str]) -> Result<&'v Map> {
    let Some(m) = v.as_object() else {
        let mut names = known.to_vec();
        names.sort_unstable();
        anyhow::bail!("{what} = {}: expected a table of {}", v.repr(), names.join(", "));
    };
    if let Some(e) = chk::extra(m, known) {
        anyhow::bail!("{what}: unknown keys {e} (known: {})", pyjson::sorted(known));
    }
    Ok(m)
}

fn off(v: &Value) -> bool {
    v.is_null() || *v == json!(false)
}

fn light(c: &Chk) -> Result<Value> {
    let v = c.get("light");
    if off(v) {
        return Ok(Value::Null);
    }
    let m = own(v, &c.at("light"), &["from", "height", "amount", "body"])?;
    let mut t = c.sub("light", json!({"from": 180.0, "height": 0.45, "amount": 0.75, "body": 0.08}), m);
    let given = t.repr("amount");
    t.keys("from")?;
    let amount = t.keys("amount")?;
    t.nums(&[("height", In(0.0, 4.0)), ("body", In(0.01, 1.0))])?;
    if !amount.iter().all(|k| (0.0..=1.0).contains(&k[1])) {
        return Err(t.fail(format_args!("amount = {given}: 0 (no mass) .. 1 (all but her lightest paper in shadow)")));
    }
    Ok(t.out.into())
}

fn spot(c: &Chk) -> Result<Value> {
    let v = c.get("spot");
    if off(v) {
        return Ok(Value::Null);
    }
    let what = c.at("spot");
    let m = own(v, &what, &["objects", "match", "color", "offset", "tolerance", "level"])?;
    if m.contains_key("objects") == m.contains_key("match") {
        anyhow::bail!("{what}: the part is its own `objects` (a layer mk render draws) or the picture's colours near `match` (a colour or a \
                       list), one of them");
    }
    let mut t = c.sub("spot", json!({"color": "love", "offset": [3.0, -2.0], "tolerance": 0.14, "level": 0.42, "objects": null, "match": null}), m);
    t.colour("color")?;
    t.pair("offset")?;
    t.nums(&[("tolerance", In(0.01, 1.0)), ("level", In(0.0, 1.0))])?;
    let v = t.get("objects").clone();
    if m.contains_key("objects") {
        let Some(names) = chk::names(&v) else { anyhow::bail!("{what}: objects = {}: {}", v.repr(), chk::PATTERNS) };
        t.set("objects", names);
    } else {
        let v = t.get("match").clone();
        let one = std::slice::from_ref(&v);
        let list = if v.is_string() { one } else { v.as_array().map_or(&[][..], Vec::as_slice) };
        if !(1..=8).contains(&list.len()) {
            anyhow::bail!("{what}: match = {}: a colour or a list of up to 8", v.repr());
        }
        let cs = list.iter().map(|v| chk::colour(v, c.pal, &t.at("match"))).collect::<Result<Vec<_>>>()?;
        t.set("match", json!(cs));
    }
    Ok(t.out.into())
}

fn reflection(c: &Chk) -> Result<Value> {
    let v = c.get("reflection");
    if off(v) {
        return Ok(Value::Null);
    }
    let all = json!({});
    let what = c.at("reflection");
    let v = if *v == json!(true) { &all } else { v };
    let m = own(v, &what, &["line", "gap", "shift", "color", "lie", "flat", "strips", "rough"])?;
    let mut t = c.sub("reflection", json!({"line": 0.62, "gap": 0.012, "shift": 0.03, "color": "text:surface:0.4", "lie": 0.0, "flat": 0.3,
                                           "strips": [[0.05, 0.012, 0.014], [0.13, 0.02, -0.02]], "rough": 3.0}), m);
    if t.get("line").is_object() {
        t.center("line")?;
    } else {
        let given = t.repr("line");
        let keys = t.keys("line")?;
        if !keys.iter().all(|k| (0.0..=1.0).contains(&k[1])) {
            return Err(t.fail(format_args!("line = {given}: a frame fraction (0 the top), keys of them, or {{point = \"<expression>\"}}")));
        }
        t.set("line", json!({"mode": "frame", "keys": keys}));
    }
    let v = t.get("strips");
    let rows: Option<Vec<&Vec<Value>>> = v.as_array().filter(|a| a.len() <= MOST)
        .and_then(|a| a.iter().map(|s| s.as_array().filter(|s| s.len() == 3)).collect());
    let Some(rows) = rows else {
        return Err(t.fail(format_args!("strips = {}: [[below, height, shift], ...] (frame heights below the line, its height, its shift in frame \
                                        widths)", v.repr())));
    };
    let mut strips = Vec::with_capacity(rows.len());
    for s in rows {
        let n = s.iter().map(|x| num(x, &t.at("strips"), Any)).collect::<Result<Vec<_>>>()?;
        if n[0] < 0.0 || n[1] <= 0.0 {
            return Err(t.fail(format_args!("strips: {}: below at least 0, height more than 0 (frame heights)", Value::Array(s.clone()).repr())));
        }
        strips.push(json!(n));
    }
    t.set("strips", strips);
    t.nums(&[("gap", In(0.0, 0.5)), ("shift", In(-0.5, 0.5)), ("flat", In(0.02, 1.0)), ("rough", In(0.0, 40.0))])?;
    t.colour("color")?;
    t.keys("lie")?;
    Ok(t.out.into())
}

/// What a block (else a rule) or one of its keys gives of its place.
fn values(d: &Map, what: &str, block: bool, need: bool) -> Result<Map> {
    let mut out = Map::new();
    let n = |k: &str, lim| d.get(k).map(|v| num(v, &format!("{what} {k}"), lim)).transpose();
    let two = |k: &str| d.get(k).map(|v| chk::pair(v, &format!("{what} {k}"))).transpose();
    if block {
        if let Some(r) = d.get("rect") {
            if d.contains_key("at") || d.contains_key("size") {
                anyhow::bail!("{what}: give `rect`, or `at` and `size`, not both");
            }
            let Some(r4) = r.as_array().filter(|a| a.len() == 4) else {
                anyhow::bail!("{what}: rect = {}: expected [x0, y0, x1, y1] (frame fractions, 0, 0 the top left)", r.repr());
            };
            let q = r4.iter().map(|x| num(x, &format!("{what} rect"), Any)).collect::<Result<Vec<_>>>()?;
            if q[2] <= q[0] || q[3] <= q[1] {
                anyhow::bail!("{what}: rect = {}: x1 must be right of x0 and y1 below y0", r.repr());
            }
            out.insert("at".into(), json!([0.5 * (q[0] + q[2]), 0.5 * (q[1] + q[3])]));
            out.insert("size".into(), json!([q[2] - q[0], q[3] - q[1]]));
        } else {
            if let Some(at) = two("at")? {
                out.insert("at".into(), json!(at));
            }
            if let Some(s) = two("size")? {
                if s[0].min(s[1]) <= 0.0 {
                    anyhow::bail!("{what}: size = {}: [width, height] in frame fractions, both positive", d["size"].repr());
                }
                out.insert("size".into(), json!(s));
            }
        }
        if need && out.len() < 2 {
            anyhow::bail!("{what}: a block needs `rect` [x0, y0, x1, y1], or `at` [x, y] and `size` [w, h] (frame fractions)");
        }
        for (k, lim) in [("angle", In(-180.0, 180.0)), ("lift", In(0.0, 400.0))] {
            out.extend(n(k, lim)?.map(|v| (k.to_owned(), v.into())));
        }
    } else {
        for k in ["from", "to"] {
            match two(k)? {
                Some(p) => drop(out.insert(k.into(), json!(p))),
                None if need => anyhow::bail!("{what}: a rule needs `from` and `to` ([x, y] frame fractions)"),
                None => {}
            }
        }
        out.extend(n("width", In(0.25, 60.0))?.map(|v| ("width".to_owned(), v.into())));
    }
    out.extend(n("alpha", In(0.0, 1.0))?.map(|v| ("alpha".to_owned(), v.into())));
    Ok(out)
}

fn piece(c: &Chk, v: &Value, what: &str, block: bool) -> Result<Value> {
    let place: &[&str] = if block { &["rect", "at", "size", "angle", "lift", "alpha"] } else { &["from", "to", "width", "alpha"] };
    let d = own(v, what, &[place, &["color", "over", "pin", "keys"]].concat())?;
    let base = if block { json!({"angle": 0.0, "lift": 3.0, "alpha": 1.0}) } else { json!({"width": 3.0, "alpha": 1.0}) };
    let mut last = chk::over(base, &values(d, what, block, true)?);
    let color = chk::colour(d.get("color").unwrap_or(&json!("text")), c.pal, &format!("{what} color"))?;
    let over = d.get("over").unwrap_or(&Value::Bool(false));
    if !over.is_boolean() {
        anyhow::bail!("{what}: over is true (laid over the figure) or false (on the page under her)");
    }
    let pin = match d.get("pin") {
        None => Value::Null,
        Some(p) if p.is_object() => chk::center(p, &format!("{what} pin"))?,
        Some(p) => anyhow::bail!("{what}: pin = {}: {{point = \"<expression>\"}}, a scene point the place is about", p.repr()),
    };
    let first = last.clone();
    let list = d.get("keys").filter(|k| chk::truthy(k));
    let tables: Option<Vec<&Value>> = list.map_or(Some(Vec::new()), |k| k.as_array().filter(|a| a.iter().all(Value::is_object)).map(|a| a.iter().collect()));
    let Some(tables) = tables else {
        anyhow::bail!("{what}: keys = {}: expected [{{t, ...}}, ...]", d["keys"].repr());
    };
    let kw = format!("{what} keys");
    let mut got = Vec::with_capacity(tables.len());
    for k in tables {
        let m = own(k, &kw, &[place, &["t", "ease"]].concat())?;
        let Some(t) = m.get("t") else { anyhow::bail!("{kw}: {} has no `t` (clip seconds)", k.repr()) };
        let inout = json!("inout");
        let ease = m.get("ease").unwrap_or(&inout);
        if !ease.as_str().is_some_and(|e| MOVE_EASES.contains(&e)) {
            anyhow::bail!("{kw}: ease {} is none of {}", ease.repr(), MOVE_EASES.join(", "));
        }
        got.push((num(t, &format!("{kw} t"), Any)?, ease.clone(), values(m, &kw, block, false)?));
    }
    got.sort_by(|a, b| a.0.total_cmp(&b.0));
    if got.windows(2).any(|w| w[0].0 == w[1].0) {
        anyhow::bail!("{kw}: two keys at the same second");
    }
    let mut keys = Vec::with_capacity(got.len());
    for (t, ease, v) in got {
        last.extend(v);
        keys.push(json!({"t": t, "ease": ease, "values": last}));
    }
    Ok(json!({"values": first, "color": color, "over": over, "pin": pin, "keys": keys}))
}

/// How high the rim round her stands, as a block's `lift`.
const RIM_LIFT: f64 = 3.0;
/// The most of her that a light leaves in shadow.
const MASS_TOP: f64 = 0.92;
/// A block grows by this share for each px it is lifted.
const LIFT_GROW: f64 = 0.004;

/// The shadow of paper lifted `lift`: its offset and its blur, px.
fn cast(lift: f64, px: f64) -> [f64; 3] {
    let k = lift / 3.0;
    [3.0 * 0.45 * k * px, 3.0 * 0.72 * k * px, 0.75f64.max(0.75 * lift) * px]
}

/// The last key on at `t`.
fn held(keys: &[[f64; 2]], t: f64) -> f64 {
    keys.iter().rev().find(|k| k[0] <= t + 1e-9).unwrap_or(&keys[0])[1]
}

impl Light {
    fn at(&self, t: f64, level: f64) -> Option<post::Light> {
        let amount = held(&self.amount, t).clamp(0.0, 1.0);
        if amount <= 0.0 {
            return None;
        }
        let a = held(&self.from, t).to_radians();
        let d = [a.cos(), -a.sin(), self.height];
        let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        Some(post::Light { dir: f32s(d.map(|v| v / n)), mass: (level + amount * (MASS_TOP - level)) as f32, body: self.body as f32 })
    }
}

impl Reflection {
    fn on(&self, cx: &FrameFx, fx: &Fx, frame: i64) -> Result<post::Reflection> {
        let ([w, h], t) = (cx.wh(), cx.t(frame));
        let line = match &self.line {
            Line::Point { .. } => cx.point(fx, 0, frame)?.0[1],
            Line::Frame { keys } => keyed(keys, t) * h - 0.5,
        };
        Ok(post::Reflection {
            line: line as f32,
            gap: (self.gap * h) as f32,
            shift: (self.shift * w) as f32,
            scale: (1.0 + (self.flat - 1.0) * keyed(&self.lie, t).clamp(0.0, 1.0)) as f32,
            color: f32s(self.color),
            rough: (self.rough * cx.px) as f32,
            strips: self.strips.iter().map(|[a, b, s]| f32s([a * h, b * h, s * w])).collect(),
        })
    }
}

/// What a block or a rule is between two of its keys.
pub trait Between: Copy {
    fn between(self, to: Self, u: f64) -> Self;
}

fn go<const N: usize>(a: [f64; N], b: [f64; N], u: f64) -> [f64; N] {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * u)
}

impl Between for Block {
    fn between(self, to: Block, u: f64) -> Block {
        let [angle, lift, alpha] = go([self.angle, self.lift, self.alpha], [to.angle, to.lift, to.alpha], u);
        Block { at: go(self.at, to.at, u), size: go(self.size, to.size, u), angle, lift, alpha }
    }
}

impl Between for Rule {
    fn between(self, to: Rule, u: f64) -> Rule {
        let [width, alpha] = go([self.width, self.alpha], [to.width, to.alpha], u);
        Rule { from: go(self.from, to.from, u), to: go(self.to, to.to, u), width, alpha }
    }
}

impl<T: Between> Piece<T> {
    fn at(&self, t: f64) -> T {
        let (Some(first), Some(last)) = (self.keys.first(), self.keys.last()) else { return self.values };
        if t <= first.t {
            return first.values;
        }
        let on = self.keys.windows(2).find(|w| t < w[1].t);
        on.map_or(last.values, |w| w[0].values.between(w[1].values, w[1].ease.at((t - w[0].t) / (w[1].t - w[0].t))))
    }
}

/// The places blocks and rules are about on a frame: the scene points they are pinned to, in their order.
struct Pins<'a> {
    cx: &'a FrameFx<'a>,
    fx: &'a Fx,
    frame: i64,
    next: usize,
}

impl Pins<'_> {
    fn origin(&mut self, pinned: bool, shown: bool) -> Result<[f64; 2]> {
        let i = self.next;
        self.next += usize::from(pinned);
        if pinned && shown { Ok(self.cx.point(self.fx, i, self.frame)?.0) } else { Ok([-0.5; 2]) }
    }

    fn block(&mut self, b: &Piece<Block>, j: usize, t: f64) -> Result<Option<post::Block>> {
        let v = b.at(t);
        let o = self.origin(b.pin.is_some(), v.alpha > 0.0)?;
        if v.alpha <= 0.0 {
            return Ok(None);
        }
        let [w, h] = self.cx.wh();
        let grow = 1.0 + LIFT_GROW * v.lift;
        let a = v.angle.to_radians();
        Ok(Some(post::Block {
            at: f32s([o[0] + v.at[0] * w, o[1] + v.at[1] * h]),
            half: f32s([0.5 * v.size[0] * w * grow, 0.5 * v.size[1] * h * grow]),
            turn: f32s([a.cos(), a.sin()]),
            shadow: f32s(cast(v.lift, self.cx.px)),
            color: f32s(b.color),
            alpha: v.alpha as f32,
            over: b.over,
            seed: j as u32,
        }))
    }

    fn rule(&mut self, r: &Piece<Rule>, t: f64) -> Result<Option<post::Rule>> {
        let v = r.at(t);
        let o = self.origin(r.pin.is_some(), v.alpha > 0.0)?;
        if v.alpha <= 0.0 {
            return Ok(None);
        }
        let [w, h] = self.cx.wh();
        Ok(Some(post::Rule {
            a: f32s([o[0] + v.from[0] * w, o[1] + v.from[1] * h]),
            b: f32s([o[0] + v.to[0] * w, o[1] + v.to[1] * h]),
            half: (0.5 * v.width * self.cx.px) as f32,
            color: f32s(r.color),
            alpha: v.alpha as f32,
            over: r.over,
        }))
    }
}
