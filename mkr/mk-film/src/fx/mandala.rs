//! Rings of copies of the figure, of sprites or of drawn shapes round a point, turning, blooming on the hits.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::np::{py_mod, py_round, rint};
use mk_base::pyjson::{self, Repr};
use mk_base::rng::Rng;
use mkr_post::fx::silk::Silk;
use mkr_post::fx::{Op, mandala as post};

use super::chk::{self, Any, Chk, Ge, In, Map, Table};
use super::collage::{back, covered, printed, warp};
use super::masked::{edge, shadow};
use super::parts::{self, Affine, Center, Fill, Rgb, pick};
use super::run::{Cover, Film, Setup, bounds, centroid, once};
use super::zoom::punch;
use super::{At, FrameFx, Fx, Plan, Point, Spec, eyes, f32s, lettering, sprites, strokes, tiles, trails};
use crate::cut::portal::{Face, Sprite};

#[derive(Debug, Clone, Deserialize)]
pub struct Mandala {
    pub rings: Vec<Ring>,
    pub center: Center,
    #[serde(flatten)]
    pub figure: parts::Figure,
    pub bloom: Option<Bloom>,
    pub grow: Option<Grow>,
    pub center_figure: bool,
    pub alternate: bool,
    pub seed: i64,
    /// Seconds a step takes.
    pub snap: f64,
}

/// How the rings swell on the hits, each ring `lag` seconds after the one inside it.
#[derive(Debug, Clone, Deserialize)]
pub struct Bloom {
    pub amount: f64,
    pub grow: f64,
    pub attack: f64,
    pub decay: f64,
    pub lag: f64,
}

/// How the copies pop in: `per` of them a hit (None: all by the last), `gap` seconds apart.
#[derive(Debug, Clone, Deserialize)]
pub struct Grow {
    pub dur: f64,
    pub gap: f64,
    pub order: String,
    pub per: Option<usize>,
}

impl Spec for Mandala {
    const KEYS: &'static [&'static str] = &["alternate", "back", "bloom", "center", "center_figure", "edge", "every",
        "fill", "grow", "inks", "keys", "lane", "min_db", "objects", "offset", "pivot", "rings", "seed", "shadow",
        "snap", "times"];

    fn defaults() -> Value {
        json!({"back": "base", "fill": "picture", "edge": null, "shadow": null, "keys": null, "pivot": "base", "inks":
              null, "offset": [4.0, -3.0], "min_db": null, "every": 1, "center": [0.5, 0.5], "bloom": null, "grow":
              null, "center_figure": false, "alternate": true, "seed": 1, "snap": 0.2})
    }

    fn check(c: &mut Chk) -> Result<()> {
        let rings = c.spec.get("rings").and_then(Value::as_array).filter(|r| !r.is_empty());
        let Some(rings) = rings else {
            return Err(c.fail("`rings` is required: a list of tables {count, radius, scale, turn, step, phase, mirror, spin, orient, angle, \
                               source, fill}"));
        };
        if rings.len() > MAX_RINGS {
            return Err(c.fail(format_args!("{} rings: at most {MAX_RINGS}", rings.len())));
        }
        let rings = rings.iter().enumerate().map(|(i, r)| ring(c, i, r)).collect::<Result<Vec<_>>>()?;
        let of_figure = rings.iter().any(|r| r["source"]["kind"] == "figure");
        c.set("rings", rings);
        let figure = c.flag("center_figure", "")? || of_figure;
        c.flag("alternate", "")?;
        if figure != c.given("objects") {
            return Err(c.fail("a ring of the figure (source = \"figure\", the default) or `center_figure` needs the figure's `objects`, and \
                               `objects` is only the figure of those: give both or neither"));
        }
        if figure {
            c.objects(chk::PATTERNS)?;
        } else {
            c.set("objects", Value::Null);
        }
        super::fields::backs(c)?;
        let fill = chk::fills(c.get("fill"), c.pal, &c.at("fill"))?;
        c.set("fill", fill);
        parts::edge(c)?;
        parts::shadow(c)?;
        parts::moves(c)?;
        parts::pivot(c)?;
        parts::inks(c)?;
        c.pair("offset")?;
        c.hits(false)?;
        c.center("center")?;
        bloom(c)?;
        if !c.is_none("bloom") && c.get("times").as_array().is_some_and(Vec::is_empty) {
            return Err(c.fail("bloom fires on the mandala's hits: give `times` or `lane`"));
        }
        grow(c)?;
        c.seed()?;
        c.num("snap", Ge(0.0)).map(drop)
    }
}

impl Plan for Mandala {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let Film::Any(kept) = cx.film(fx) else { return Ok(false) };
        let Some(kept) = kept.downcast_ref::<Kept>() else { return Ok(false) };
        let t = cx.t(frame);
        let s = fx.share(t);
        if s <= 0.0 {
            return Ok(true);
        }
        let k = cx.step(fx, frame);
        let f = &self.figure;
        let own = !fx.objects.is_empty();
        let pose = if own { cx.pose(fx, &f.stand, frame)? } else { None };
        let cover = if own { Some(covered(cx, fx, &f.stand, frame)?) } else { None };
        let centre = cx.at(fx, &self.center, frame)?.0;
        let unit = f64::from(cx.size[0].min(cx.size[1]));
        let (edge, shadow) = (edge(cx, &f.edge), shadow(cx, &f.shadow));
        let mut on = Laying {
            cx,
            tag: format!("mandala-{}-{frame}", fx.index),
            rim: edge.as_ref().map_or(0.0, |e| e.width),
            thrown: shadow.as_ref().filter(|s| s.alpha > 0.0).map(|s| (s.offset, s.blur)),
            tiles: Vec::new(),
            stickers: Vec::new(),
        };
        let copies = self.copies(cx, fx, kept, t);
        for c in copies {
            let r = &self.rings[c.ring];
            let grow = c.scale / r.scale * c.pop;
            if grow < LEAST {
                continue;
            }
            let at = [centre[0] + c.at[0] * unit, centre[1] + c.at[1] * unit];
            let size = r.scale * unit;
            let turn = k + c.j;
            let mut swung = None;
            let tile = match &r.source {
                Source::Figure => {
                    let Some(cover) = &cover else { continue };
                    let fill = Skin::of(cx, f, r.fill.as_ref().unwrap_or(&f.fill), turn);
                    let tall = *once(&kept.tall, || self.tall(cx, fx))?;
                    on.tile(format!("figure {} {fill:?}", r.scale), |rim, _| Ok(cut_out(cover, size / tall, &fill, rim, None)))?
                }
                Source::Sprites { .. } => {
                    let Some((files, face, hits)) = &kept.sprites[c.ring] else { continue };
                    let file = &files[kept.order[c.ring][c.j as usize % files.len()]];
                    let made = on.tile(format!("sprite {} {size:.2} {}", file.path, c.ring), |rim, cx| {
                        tiles::sprite(cx, file, size, rim, face.as_ref()).map(|t| Some(Made::of(t)))
                    })?;
                    if let (Some((_, m)), Some(face)) = (&made, face.as_ref().filter(|f| f.eyes)) {
                        let look = eyes::looked_at(face, cx.wh(), Some(centre));
                        let laid = |s: f64| {
                            let c = self.copy(cx, fx, kept, s, c.ring, c.j);
                            let at = [centre[0] + c.at[0] * unit, centre[1] + c.at[1] * unit];
                            tiles::placed(m.anchor, at, c.angle, c.scale / r.scale * c.pop, c.mirror)
                        };
                        let key = [fx.index as i64, c.ring as i64, c.j];
                        swung = m.face.as_ref().and_then(|on| eyes::pupils(face, on, t, hits, &key, Some(0.3), laid, look));
                    }
                    made
                }
                Source::Shape { shapes, pen, colors, accent, ink, own } => {
                    let name = &shapes[c.j as usize % shapes.len()];
                    let own = &own[name];
                    let inks = [*pick(colors.as_ref().unwrap_or(&own.colors), turn), accent.unwrap_or(own.accent), *ink];
                    on.tile(format!("shape {name} {inks:?} {size:.2} {pen}"), |rim, cx| {
                        tiles::sticker(cx, name, inks, size, rim, *pen).map(|t| Some(Made::of(t)))
                    })?
                }
            };
            if let Some((i, made)) = tile {
                on.lay(i, &made, tiles::placed(made.anchor, at, c.angle, grow, c.mirror), swung)?;
            }
        }
        if let Some(cover) = cover.as_ref().filter(|_| self.center_figure)
            && let Some(c) = centroid(cover)
        {
            let fill = Skin::of(cx, f, &f.fill, k);
            if let Some((i, made)) = on.tile(format!("centre {fill:?}"), |rim, _| Ok(cut_out(cover, 1.0, &fill, rim, Some(c))))? {
                on.lay(i, &made, tiles::placed(made.anchor, c, 0.0, 1.0, false), None)?;
            }
        }
        let back = back(cx, fx, f, frame, k);
        out.push(Op::Mandala(post::Mandala {
            back,
            figure: if own { Some(cx.figure(fx, 0, frame)?) } else { None },
            pose: pose.map(|m| warp(&m, cx.size)),
            tiles: on.tiles.into_iter().filter_map(|(_, m)| m.map(|m| m.file)).collect(),
            stickers: on.stickers,
            edge: edge.map(|e| e.color),
            shadow,
            strength: s,
        }));
        Ok(true)
    }

    fn prepare(&self, cx: &Setup, fx: &Fx) -> Result<Film> {
        let sprites = self.rings.iter().map(|r| match &r.source {
            Source::Sprites { refs, face } => {
                let refs: Vec<Sprite> = refs.as_array().into_iter().flatten().map(sprites::named).collect();
                Ok(Some((cx.reads.sprites(&refs)?, eyes::worn(face), eyes::kicks(face, cx.times, cx.hits)?)))
            }
            _ => Ok(None),
        }).collect::<Result<Vec<_>>>()?;
        let order = sprites.iter().enumerate().map(|(i, s)| match s {
            Some((files, ..)) => Rng::new([self.seed, fx.index as i64, i as i64]).permutation(files.len()),
            None => Vec::new(),
        }).collect();
        let pops = match (&self.grow, fx.map.get("grow").and_then(Value::as_object)) {
            (Some(g), Some(m)) => {
                let named = |e: anyhow::Error| anyhow::anyhow!("{}", e.to_string().replacen("(mandala)", "(mandala grow)", 1));
                Some(self.schedule(fx, g, super::picked(m, fx, cx.hits).map_err(named)?))
            }
            _ => None,
        };
        Ok(Film::Any(Box::new(Kept { sprites, order, pops, tall: OnceLock::new() })))
    }

    fn measures(&self) -> bool {
        true
    }

    fn sources(&self, fx: &Fx, at: &At, out: &mut Vec<i64>) -> Result<()> {
        let found = !self.figure.stand.keys.is_empty() && matches!(self.figure.stand.pivot, parts::Pivot::Found(_));
        if !fx.objects.is_empty() && at.frame != fx.f0 && (found || self.rings.iter().any(|r| matches!(r.source, Source::Figure))) {
            out.push(fx.f0);
        }
        Ok(())
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(Point::of("", &self.center));
    }

    fn uses_figure(&self, fx: &Fx) -> bool {
        !fx.objects.is_empty()
    }
}

const MAX_RINGS: usize = 12;
const MAX_COPIES: f64 = 64.0;

#[derive(Debug, Clone, Deserialize)]
pub struct Ring {
    pub count: i64,
    /// Short sides.
    pub radius: f64,
    pub scale: f64,
    /// Degrees: a second, a step, and at the start.
    pub turn: f64,
    pub step: f64,
    pub phase: f64,
    /// Whether every other copy is a mirror image.
    pub mirror: bool,
    /// Degrees a second a copy turns about itself, and how it stands.
    pub spin: f64,
    pub orient: String,
    pub angle: f64,
    pub source: Source,
    pub fill: Option<Vec<Option<parts::Fill>>>,
}

/// What a ring's copies are of.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Source {
    Figure,
    Sprites {
        refs: Value,
        face: Value,
    },
    Shape {
        shapes: Vec<String>,
        pen: bool,
        colors: Option<Vec<Rgb>>,
        accent: Option<Rgb>,
        ink: Rgb,
        own: HashMap<String, Own>,
    },
}

/// A drawn shape's own colours.
#[derive(Debug, Clone, Deserialize)]
pub struct Own {
    pub colors: Vec<Rgb>,
    pub accent: Rgb,
}

fn source(t: &Table, v: &Value) -> Result<Value> {
    let what = &t.what;
    if v.as_str() == Some("figure") {
        return Ok(json!({"kind": "figure"}));
    }
    let m = v.as_object().filter(|m| m.contains_key("sprites") != m.contains_key("shape"));
    let Some(m) = m else {
        anyhow::bail!("{what}: source = {}: \"figure\", {{sprites = [...]}} (slugs, files, globs or {{tag = ...}}) or {{shape = ...}} (one \
                       of {})", v.repr(), sprites::listed());
    };
    if let Some(s) = m.get("sprites") {
        const KNOWN: &[&str] = &["sprites", "eyes", "mouth"];
        if let Some(e) = chk::extra(m, KNOWN) {
            anyhow::bail!("{what}: source: unknown keys {e} of a sprite source (known: {})", pyjson::sorted(KNOWN));
        }
        let refs = sprites::refs(s, what, "sprites")?;
        return Ok(json!({"kind": "sprites", "refs": refs, "face": super::eyes::face(m, t, &format!("{what} source"))?}));
    }
    if let Some(e) = chk::extra(m, &["shape", "colors", "accent", "ink", "pen"]) {
        anyhow::bail!("{what}: source: unknown keys {e} of a shape (known: accent, colors, ink, pen, shape)");
    }
    let pen = m.get("pen").cloned().unwrap_or(json!(false));
    if !pen.is_boolean() {
        anyhow::bail!("{what}: source: pen is true or false, not {}", pen.repr());
    }
    let Some(names) = sprites::shapes(&m["shape"]) else {
        anyhow::bail!("{what}: shape = {}: one of {}, or a list of them", m["shape"].repr(), sprites::listed());
    };
    let mut own = Map::new();
    for n in &names {
        let mut o = sprites::own(std::slice::from_ref(n), t, &format!("{what} {n}"))?;
        let o = o.remove(n).unwrap_or_default();
        own.insert(n.clone(), json!({"colors": o[2], "accent": o[0]}));
    }
    let some = |k: &str| m.get(k).filter(|v| !v.is_null());
    let colors = some("colors").map(|v| chk::colours(v, t.pal, &t.at("colors"))).transpose()?;
    let accent = some("accent").map(|v| chk::colour(v, t.pal, &t.at("accent"))).transpose()?;
    let ink = chk::colour(m.get("ink").unwrap_or(&json!("text")), t.pal, &t.at("ink"))?;
    Ok(json!({"kind": "shape", "shapes": names, "pen": pen, "colors": colors, "accent": accent, "ink": ink, "own": own}))
}

fn ring(c: &Chk, i: usize, v: &Value) -> Result<Value> {
    let what = format!("{} rings[{i}]", c.what);
    let Some(m) = v.as_object() else {
        anyhow::bail!("{what} = {}: expected a table {{count, radius, scale, turn, step, phase, mirror, spin, orient, angle, source, \
                       fill}}", v.repr());
    };
    let defaults = json!({"count": null, "radius": null, "scale": null, "turn": 12.0, "step": 0.0, "phase": 0.0, "mirror": false,
                          "spin": 0.0, "orient": "radial", "angle": 0.0, "source": "figure", "fill": null});
    let known: Vec<&str> = defaults.as_object().into_iter().flatten().map(|(k, _)| k.as_str()).collect();
    if let Some(e) = chk::extra(m, &known) {
        anyhow::bail!("{what}: unknown keys {e} (known: {})", pyjson::sorted(&known));
    }
    let mut r = c.sub(&format!("rings[{i}]"), defaults.clone(), m);
    let src = source(&r, r.get("source"))?;
    let kind = src["kind"].as_str().unwrap_or_default().to_owned();
    r.set("source", src);
    let k = i as f64;
    let scale = if kind == "figure" { 0.25 } else { 0.12 };
    for (key, v) in [("count", json!(6 + 4 * i)), ("radius", json!(0.15 * (k + 1.0))), ("scale", json!(scale))] {
        if r.is_none(key) {
            r.set(key, v);
        }
    }
    r.int("count", In(1.0, MAX_COPIES))?;
    r.nums(&[("radius", Ge(0.0)), ("scale", In(1e-3, 8.0)), ("turn", Any), ("step", Any), ("phase", Any), ("spin", Any), ("angle", Any)])?;
    r.flag("mirror", "")?;
    r.one_of("orient", &["radial", "upright"])?;
    if !r.is_none("fill") {
        if kind != "figure" {
            return Err(r.fail(format_args!("`fill` draws the figure: a ring of {kind} takes its colours from its source")));
        }
        let f = chk::fills(r.get("fill"), r.pal, &r.at("fill"))?;
        r.set("fill", f);
    }
    Ok(r.out.into())
}

fn bloom(c: &mut Chk) -> Result<()> {
    let v = c.get("bloom").clone();
    if v.is_null() {
        return Ok(());
    }
    let alone = json!({"amount": v}).as_object().cloned().unwrap_or_default();
    let m = v.as_object().unwrap_or(&alone);
    const KNOWN: &[&str] = &["amount", "grow", "attack", "decay", "lag"];
    if let Some(e) = chk::extra(m, KNOWN) {
        return Err(c.fail(format_args!("bloom: unknown keys {e} (known: {})", pyjson::sorted(KNOWN))));
    }
    let mut b = c.sub("bloom", json!({"amount": 0.15, "grow": 0.1, "attack": 0.05, "decay": 0.3, "lag": 0.04}), m);
    b.nums(&[("amount", In(-0.9, 4.0)), ("grow", In(-0.9, 4.0)), ("attack", Ge(0.0)), ("decay", Ge(1e-3)), ("lag", Ge(0.0))])?;
    c.set("bloom", b.out);
    Ok(())
}

fn grow(c: &mut Chk) -> Result<()> {
    let v = c.get("grow").clone();
    if v.is_null() {
        return Ok(());
    }
    let Some(m) = v.as_object() else {
        return Err(c.fail(format_args!("grow = {}: expected {{times or lane, dur, gap, order, per}}", v.repr())));
    };
    const KNOWN: &[&str] = &["dur", "gap", "order", "per", "times", "lane", "min_db", "every"];
    if let Some(e) = chk::extra(m, KNOWN) {
        return Err(c.fail(format_args!("grow: unknown keys {e} (known: {})", pyjson::sorted(KNOWN))));
    }
    let defaults = json!({"dur": 0.35, "gap": 0.06, "order": "rings", "per": null, "min_db": null, "every": 1});
    let mut g = Chk { t: c.sub("grow", defaults, m), spec: m, kind: "grow" };
    g.hits(true)?;
    g.nums(&[("dur", Ge(1e-3)), ("gap", Ge(0.0))])?;
    const ORDERS: &[&str] = &["rings", "inward", "around", "random"];
    if !g.get("order").as_str().is_some_and(|o| ORDERS.contains(&o)) {
        return Err(c.fail(format_args!("grow order {} is none of {}", g.repr("order"), ORDERS.join(", "))));
    }
    if !g.is_none("per") {
        g.int("per", Ge(1.0))?;
    }
    let out = g.t.out;
    c.set("grow", out);
    Ok(())
}

/// A copy smaller than this share of its size is not laid.
const LEAST: f64 = 0.01;

/// A ring's pictures, the face they wear and what kicks its pupils.
type Worn = (Vec<Arc<tiles::Sprite>>, Option<Face>, Vec<f64>);

/// What a mandala keeps for a film: each ring's pictures and the order it takes them in, when each copy pops in, and how
/// tall the figure is on the span's first frame.
struct Kept {
    sprites: Vec<Option<Worn>>,
    order: Vec<Vec<usize>>,
    pops: Option<HashMap<(usize, i64), f64>>,
    tall: OnceLock<f64>,
}

/// A copy as it stands: from the centre, short sides; degrees; short sides; how far it has popped in.
struct Stood {
    ring: usize,
    j: i64,
    at: [f64; 2],
    angle: f64,
    scale: f64,
    pop: f64,
    mirror: bool,
}

impl Mandala {
    /// Every copy at clip second `t`, the widest ring's first.
    fn copies(&self, cx: &FrameFx, fx: &Fx, kept: &Kept, t: f64) -> Vec<Stood> {
        let mut rings: Vec<usize> = (0..self.rings.len()).collect();
        rings.sort_by(|a, b| self.rings[*b].radius.total_cmp(&self.rings[*a].radius));
        rings.into_iter().flat_map(|i| (0..self.rings[i].count).map(move |j| (i, j))).map(|(i, j)| self.copy(cx, fx, kept, t, i, j)).collect()
    }

    fn copy(&self, cx: &FrameFx, fx: &Fx, kept: &Kept, t: f64, i: usize, j: i64) -> Stood {
        let r = &self.rings[i];
        let sign = if self.alternate && i % 2 == 1 { -1.0 } else { 1.0 };
        let steps = trails::stepped(cx.on_frames(fx), cx.t(fx.f0), self.snap, t);
        let turned = sign * (r.turn * (t - fx.from) + r.step * steps);
        let (wide, large) = self.bloom.as_ref().map_or((1.0, 1.0), |b| {
            let p = punch(t - b.lag * i as f64, cx.times(fx), b.attack, b.decay);
            (1.0 + b.amount * p, 1.0 + b.grow * p)
        });
        let a = rest(r, j) + turned;
        let (sin, cos) = a.to_radians().sin_cos();
        let radius = r.radius * wide;
        let pop = match (&kept.pops, &self.grow) {
            (Some(p), Some(g)) => p.get(&(i, j)).map_or(0.0, |at| strokes::pop(t - at, g.dur)),
            _ => 1.0,
        };
        Stood {
            ring: i,
            j,
            at: [-radius * sin, -radius * cos],
            angle: if r.orient == "radial" { a } else { 0.0 } + r.angle + r.spin * (t - fx.from),
            scale: r.scale * large,
            pop,
            mirror: r.mirror && j % 2 == 1,
        }
    }

    /// When each copy pops in.
    fn schedule(&self, fx: &Fx, g: &Grow, mut times: Vec<f64>) -> HashMap<(usize, i64), f64> {
        times.sort_by(f64::total_cmp);
        if times.is_empty() {
            return HashMap::new();
        }
        let mut all: Vec<(usize, i64)> = self.rings.iter().enumerate().flat_map(|(i, r)| (0..r.count).map(move |j| (i, j))).collect();
        let radius = |c: &(usize, i64)| self.rings[c.0].radius;
        match g.order.as_str() {
            "rings" => all.sort_by(|a, b| radius(a).total_cmp(&radius(b))),
            "inward" => all.sort_by(|a, b| radius(b).total_cmp(&radius(a))),
            "around" => {
                let round = |c: &(usize, i64)| py_round(py_mod(rest(&self.rings[c.0], c.1), 360.0), 6);
                all.sort_by(|a, b| round(a).total_cmp(&round(b)).then(radius(a).total_cmp(&radius(b))));
            }
            _ => all = Rng::new([self.seed, fx.index as i64, 7]).permutation(all.len()).into_iter().map(|i| all[i]).collect(),
        }
        let per = g.per.unwrap_or(all.len().div_ceil(times.len()));
        all.into_iter().enumerate().map(|(n, c)| {
            let hit = (n / per).min(times.len() - 1);
            (c, times[hit] + (n - hit * per) as f64 * g.gap)
        }).collect()
    }

    fn tall(&self, cx: &FrameFx, fx: &Fx) -> Result<f64> {
        let c = cx.reads.cover(cx.figure_name(fx, 0)?, fx.f0)?;
        bounds(&c, 1).map(|b| b[3] - b[1]).ok_or_else(|| {
            anyhow::anyhow!("{}: the figure is not in the frame on the span's first frame ({}): a ring of it sizes its copies by its \
                             height there", fx.what(), fx.f0)
        })
    }
}

/// Where a copy stands on its ring before it turns, degrees.
fn rest(r: &Ring, j: i64) -> f64 {
    r.phase + 360.0 * j as f64 / r.count as f64
}

/// What the figure is drawn in: its picture, a colour, a print.
#[derive(Debug)]
enum Skin {
    Picture,
    Flat(Rgb),
    Print(Silk),
}

impl Skin {
    /// Entry `k` of `fills`.
    fn of(cx: &FrameFx, f: &parts::Figure, fills: &[Option<Fill>], k: i64) -> Skin {
        match pick(fills, k) {
            None => Skin::Picture,
            Some(Fill::Flat(c)) => Skin::Flat(*c),
            Some(Fill::Silk(_)) => Skin::Print(printed(cx, f, k)),
        }
    }
}

/// A tile made: what mkr-post takes it by, its size, the pixel its middle lies on and its face.
#[derive(Clone)]
struct Made {
    file: post::Tile,
    size: [u32; 2],
    anchor: [f64; 2],
    face: Option<eyes::Drawn>,
}

impl Made {
    fn of(t: tiles::Tile) -> Made {
        Made { file: t.file(), size: t.size, anchor: t.anchor, face: t.face }
    }
}

/// The figure as a tile, `s` times its size, its rim `rim` px, its middle its centroid (or `middle`); None: none of it is
/// in the frame.
fn cut_out(c: &Cover, s: f64, fill: &Skin, rim: f64, middle: Option<[f64; 2]>) -> Option<Made> {
    let [x, y] = middle.or_else(|| centroid(c))?;
    // a print's blurs reach past the figure, and its key off it
    let (reach, off) = match fill {
        Skin::Print(p) => ((3.0 * (p.bands.soft + p.bands.line)).ceil() + 1.0, p.bands.offset[0].hypot(p.bands.offset[1]).ceil() + 1.0),
        _ => (0.0, 0.0),
    };
    let [w, h] = c.size.map(f64::from);
    let [x0, y0, x1, y1] = bounds(c, 1)?;
    let crop = [(x0 - reach).max(0.0), (y0 - reach).max(0.0), (x1 + reach).min(w), (y1 + reach).min(h)];
    let whole = [crop[2] - crop[0], crop[3] - crop[1]];
    let size = whole.map(|v| rint(v * s).max(1.0));
    let k = [size[0] / whole[0], size[1] / whole[1]];
    let pad = rim.ceil() + 2.0 + off;
    Some(Made {
        file: post::Tile::Figure {
            crop: crop.map(|v| v as u32),
            size: size.map(|v| v as u32),
            shrink: s < 1.0,
            fill: if let Skin::Flat(c) = fill { Some(f32s(*c)) } else { None },
            pad: pad as u32,
            edge: rim,
            silk: if let Skin::Print(p) = fill { Some(p.clone()) } else { None },
        },
        size: size.map(|v| (v + 2.0 * pad) as u32),
        anchor: [(x - crop[0] + 0.5) * k[0] - 0.5 + pad, (y - crop[1] + 0.5) * k[1] - 0.5 + pad],
        face: None,
    })
}

/// The stickers of a frame as they are laid, each tile made once.
struct Laying<'c, 'a> {
    cx: &'c FrameFx<'a>,
    tag: String,
    rim: f64,
    thrown: Option<([f64; 2], f64)>,
    tiles: Vec<(String, Option<Made>)>,
    stickers: Vec<post::Sticker>,
}

impl<'a> Laying<'_, 'a> {
    /// The tile known by `key` and its place in the op's list.
    fn tile(&mut self, key: String, make: impl FnOnce(f64, &FrameFx<'a>) -> Result<Option<Made>>) -> Result<Option<(usize, Made)>> {
        let at = match self.tiles.iter().position(|(k, _)| *k == key) {
            Some(i) => i,
            None => {
                self.tiles.push((key, make(self.rim, self.cx)?));
                self.tiles.len() - 1
            }
        };
        let place = self.tiles[..at].iter().filter(|(_, m)| m.is_some()).count();
        Ok(self.tiles[at].1.clone().map(|m| (place, m)))
    }

    fn lay(&mut self, tile: usize, made: &Made, m: Affine, pupils: Option<[[f64; 2]; 2]>) -> Result<()> {
        let Some((area, warp)) = tiles::laid(self.cx, made.size, &m, self.thrown) else { return Ok(()) };
        let inks = made.face.as_ref().map_or_else(Vec::new, |f| eyes::pupil_inks(f, &m, pupils, self.cx.size));
        let inks = lettering::inks(self.cx, format_args!("{}-{}", self.tag, self.stickers.len()), inks)?;
        self.stickers.push(post::Sticker { tile: Some(tile), area, warp: Some(warp), opacity: 1.0, inks });
        Ok(())
    }
}
