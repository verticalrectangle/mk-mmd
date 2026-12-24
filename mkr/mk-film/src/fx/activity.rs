//! A page of a children's activity book over the picture: tracing, dot to dot, colouring by number.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use std::sync::Arc;

use mk_base::pyjson::{self, Repr};
use mk_base::stickers::aa::Plane;
use mkr_post::fx::mandala::{Back, Mandala, Sticker};
use mkr_post::fx::{Op, activity as post};

use super::chk::{self, Any, Chk, In, Map, Table, num};
use super::parts::Rgb;
use super::run::{Film, Setup};
use super::tiles::{self, Sprite, Tile};
use super::{FrameFx, Fx, Plan, Spec, eyes, f32s, label::part, lettering, of_entry, sprites};
use crate::cut::portal::Face;

#[derive(Debug, Clone, Deserialize)]
pub struct Activity {
    pub items: Vec<Item>,
    pub picture: String,
    pub key: Rgb,
    pub font: Option<String>,
}

/// What an exercise is made from.
#[derive(Debug, Clone, Deserialize)]
pub struct Item {
    pub kind: String,
    pub index: i64,
    pub at: [f64; 2],
    /// Frame heights.
    pub size: f64,
    pub angle: f64,
    pub color: Rgb,
    pub shape: Option<String>,
    pub sprites: Option<Value>,
    pub face: Option<Value>,
    pub pick: usize,
    /// A shape's crayons, or into how many colours a sprite is parted.
    #[serde(default)]
    pub colors: Value,
}

/// The sprite of each exercise that shows one, the face it wears and the seconds its pupils are kicked on.
type Shown = Vec<Option<(Arc<Sprite>, Option<Face>, Vec<f64>)>>;

impl Spec for Activity {
    const KEYS: &'static [&'static str] = &["boil", "crayon", "every", "font", "fps", "grain", "ink", "items", "key",
        "lane", "margin", "min_db", "objects", "paper", "picture", "rule", "seed", "snap", "times"];

    fn defaults() -> Value {
        json!({"paper": "#F6EEDC", "grain": 0.6, "rule": true, "margin": true, "picture": "multiply", "key": null,
              "ink": "text", "crayon": "love", "font": null, "objects": null, "snap": 0.22, "fps": 12.0, "boil": 1.2,
              "seed": 1, "min_db": null, "every": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.hits(false)?;
        c.nums(&[("grain", In(0.0, 1.0)), ("snap", In(0.0, 2.0)), ("fps", In(0.1, 120.0)), ("boil", In(0.0, 20.0))])?;
        c.seed()?;
        for k in ["paper", "ink", "crayon"] {
            c.colour(k)?;
        }
        if c.is_none("key") {
            let paper = c.get("paper").clone();
            c.set("key", paper);
        } else {
            c.colour("key")?;
        }
        c.one_of("picture", &["multiply", "none"])?;
        line(c, "rule", json!({"color": "#9DB6D6", "pitch": 0.075, "alpha": 0.35, "width": 1.6}))?;
        line(c, "margin", json!({"color": "#E68A8A", "at": 0.09, "alpha": 0.5, "width": 2.0}))?;
        if !c.is_none("font") && !c.get("font").is_string() {
            return Err(c.fail(format_args!("font = {}: a font slug of the asset registry or a font file", c.repr("font"))));
        }
        let Some(list) = c.spec.get("items").and_then(Value::as_array).filter(|a| !a.is_empty()) else {
            return Err(c.fail("`items` is required: a list of tables {kind = \"trace\" | \"dots\" | \"paint\", shape or sprites or points, at, size, \
                               ...}"));
        };
        let items = list.iter().enumerate().map(|(i, v)| item(c, i, v, &c.at(&format!("items[{i}]")))).collect::<Result<Vec<_>>>()?;
        let figure = items.iter().any(|it| it["shape"] == "figure");
        if figure && !c.given("objects") {
            return Err(c.fail("an item traces her silhouette (shape = \"figure\"): give the entry its `objects`"));
        }
        c.set("items", items);
        if c.given("objects") {
            if !figure {
                return Err(c.fail("`objects` is the figure a trace follows (shape = \"figure\"); no item does"));
            }
            c.objects(chk::PATTERNS)?;
        }
        Ok(())
    }
}

impl Plan for Activity {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        if s <= 0.0 {
            return Ok(true);
        }
        let Film::Any(kept) = cx.film(fx) else { return Ok(false) };
        let Some(shown) = kept.downcast_ref::<Shown>() else { return Ok(false) };
        let mut op: post::Activity = of_entry(fx, json!({
            "t": t,
            "s": s,
            "times": cx.times(fx),
            "items": [],
            "font": null,
            "key": if self.picture == "multiply" { json!(self.key) } else { Value::Null },
        }))?;
        if self.lettered() {
            op.font = Some(cx.reads.font_file(self.font.as_deref())?);
        }
        if !fx.objects.is_empty() {
            op.figure = Some(cx.figure(fx, 0, frame)?);
        }
        let given = fx.map.get("items").and_then(Value::as_array).into_iter().flatten();
        for ((it, shown), given) in self.items.iter().zip(shown).zip(given) {
            let mut given = given.clone();
            if it.kind == "paint" {
                let own = shown.is_some();
                given["clusters"] = if own { it.colors.clone() } else { 0.into() };
                if own {
                    given["colors"] = json!([]);
                }
            }
            let mut item: post::Item = serde_json::from_value(given).map_err(|e| anyhow::anyhow!("{} items[{}]: {e}", fx.what(), it.index))?;
            item.tile = self.tile(cx, it, shown.as_ref().map(|s| (&*s.0, s.1.as_ref())))?.map(|t| post::Tile { rgba: t.rgba.clone(), size: t.size, anchor: t.anchor });
            if let (post::What::Dots { shown: over, .. }, Some((file, face, kicks))) = (&mut item.what, shown) {
                let tile = tiles::sprite(cx, file, it.size * cx.wh()[1], 0.0, face.as_ref())?;
                let m = tiles::placed(tile.anchor, cx.place(it.at), it.angle, 1.0, false);
                if let Some((area, warp)) = tiles::laid(cx, tile.size, &m, None) {
                    let mut covers = Vec::new();
                    if let Some(on) = &tile.face {
                        let key = [fx.index as i64, it.index];
                        let swung = face.as_ref().filter(|f| f.eyes).and_then(|f| eyes::pupils(f, on, t, kicks, &key, None, |_| m, None));
                        covers = eyes::pupil_inks(on, &m, swung, cx.size);
                    }
                    let inks = lettering::inks(cx, format_args!("activity-{}-{}-{frame}", fx.index, it.index), covers)?;
                    let sticker = Sticker { tile: Some(0), area, warp: Some(warp), opacity: 1.0, inks };
                    over.push(Op::Mandala(Mandala { back: Back::Picture, figure: None, pose: None, tiles: vec![tile.file()], stickers: vec![sticker],
                                                    edge: None, shadow: None, strength: 1.0 }));
                }
            }
            op.items.push(item);
        }
        out.push(Op::Activity(op));
        Ok(true)
    }

    fn prepare(&self, cx: &Setup, _: &Fx) -> Result<Film> {
        if self.lettered() {
            cx.reads.font_file(self.font.as_deref())?;
        }
        let of = |it: &Item| {
            let Some(refs) = it.sprites.as_ref().and_then(Value::as_array) else { return Ok(None) };
            let files = cx.reads.sprites(&refs.iter().map(sprites::named).collect::<Vec<_>>())?;
            let face = it.face.as_ref();
            let kicks = face.map_or(Ok(Vec::new()), |f| eyes::kicks(f, cx.times, cx.hits))?;
            Ok(Some((files[it.pick % files.len()].clone(), face.and_then(eyes::worn), kicks)))
        };
        Ok(Film::Any(Box::new(self.items.iter().map(of).collect::<Result<Shown>>()?)))
    }

    fn uses_figure(&self, fx: &Fx) -> bool {
        !fx.objects.is_empty()
    }
}

impl Activity {
    /// Whether any number is printed.
    fn lettered(&self) -> bool {
        self.items.iter().any(|i| i.kind != "trace")
    }

    /// The picture an exercise shows or takes its outline from; None: points, or the figure.
    fn tile(&self, cx: &FrameFx, it: &Item, sprite: Option<(&Sprite, Option<&Face>)>) -> Result<Option<Tile>> {
        let size = it.size * cx.wh()[1];
        if let Some((file, face)) = sprite {
            return tiles::sprite(cx, file, size, 0.0, face).map(Some);
        }
        let main = if it.kind == "paint" { [1.0; 3] } else { it.color };
        match it.shape.as_deref() {
            None | Some("figure") => Ok(None),
            Some("circle") => cx.tile(&format!("tile-circle-{size:.2}-{main:?}"), || {
                const PAD: usize = 2;
                let n = size.ceil() as usize + 6;
                let mid = (n as f64 - 1.0) / 2.0;
                let mut disc = Plane::new(n, n);
                disc.circle([lettering::q16(mid); 2], lettering::q16(size / 2.0).max(1));
                let wide = n + 2 * PAD;
                let mut px = vec![[0.0f32; 4]; wide * wide];
                let c = f32s(main);
                for (i, v) in disc.data.iter().enumerate() {
                    let a = f32::from(*v) / 255.0;
                    px[(i / n + PAD) * wide + i % n + PAD] = [c[0] * a, c[1] * a, c[2] * a, a];
                }
                let rgba = cx.put(format_args!("tile-circle-{size:.2}-{main:?}"), px.into_flattened())?;
                Ok(Tile { rgba, ring: None, size: [wide as u32; 2], anchor: [mid + PAD as f64; 2], face: None })
            }).map(Some),
            Some(name) => tiles::sticker(cx, name, [main, main, [0.15, 0.13, 0.2]], size, 0.0, false).map(Some),
        }
    }
}

/// A ruled line of the page: `name` over its `base`.
fn line(c: &mut Chk, name: &str, base: Value) -> Result<()> {
    let own = if name == "rule" { "pitch" } else { "at" };
    let v = match part(c.get(name), base, &c.at(name))? {
        None => Value::Null,
        Some(m) => {
            let mut t = Table { out: m, pal: c.pal, what: c.at(name) };
            t.colour("color")?;
            t.nums(&[("alpha", In(0.0, 1.0)), ("width", In(0.1, 40.0)), (own, In(0.005, 1.0))])?;
            t.out.into()
        }
    };
    c.set(name, v);
    Ok(())
}

fn item(c: &Chk, i: usize, v: &Value, what: &str) -> Result<Value> {
    const COMMON: [&str; 14] = ["kind", "at", "size", "angle", "t", "steps", "shape", "sprites", "pick", "points", "closed", "color", "eyes",
                                "mouth"];
    const SHAPES: &str = "star, heart, circle, clover, flower, butterfly";
    let m = v.as_object();
    let kind = m.and_then(|m| m.get("kind")).and_then(Value::as_str).unwrap_or_default();
    let (Some(m), Some(base)) = (m, match kind {
        "trace" => Some(json!({"dash": 14.0, "width": 10.0, "offset": 26.0, "tip": true})),
        "dots" => Some(json!({"count": 16, "per": null, "dot": 5.0, "reveal": true, "numbers": true, "width": 8.0})),
        "paint" => Some(json!({"colors": null, "per": null, "legend": true, "count": 6})),
        _ => None,
    }) else {
        anyhow::bail!("{what} = {}: a table with kind = trace | dots | paint", v.repr());
    };
    let base = chk::over(base, &Map::new());
    let known: Vec<&str> = COMMON.into_iter().chain(base.keys().map(String::as_str)).collect();
    if let Some(e) = chk::extra(m, &known) {
        anyhow::bail!("{what} ({kind}): unknown keys {e} (known: {})", pyjson::sorted(&known));
    }
    let given = |k: &str, d: Value| m.get(k).cloned().unwrap_or(d);
    let mut t = Table { out: base.clone(), pal: c.pal, what: what.to_owned() };
    for (k, v) in m.iter().filter(|(k, _)| base.contains_key(*k)) {
        t.set(k, v.clone());
    }
    t.set("kind", kind);
    t.set("index", i);
    for (k, d) in [("at", json!([0.5, 0.5])), ("size", json!(0.3)), ("angle", json!(0.0)), ("t", c.get("from").clone()), ("steps", Value::Null),
                   ("color", c.get("crayon").clone()), ("pick", json!(0))] {
        t.set(k, given(k, d));
    }
    t.pair("at")?;
    t.nums(&[("size", In(0.01, 4.0)), ("angle", Any)])?;
    let at = t.num("t", Any)?;
    let of = |k: &str| c.get(k).as_f64().unwrap_or(0.0);
    let (from, to) = (of("from"), of("to"));
    if !(from <= at && at < to) {
        anyhow::bail!("{what}: t = {} is outside the page's span ({} .. {})", pyjson::g(at), pyjson::g(from), pyjson::g(to));
    }
    let int_opt = |t: &mut Table, k: &str, hi: f64| if t.is_none(k) { Ok(()) } else { t.int(k, In(1.0, hi)).map(drop) };
    int_opt(&mut t, "steps", 10000.0)?;
    t.colour("color")?;
    let more = if kind == "trace" { ", figure" } else { "" };
    let sources: Vec<&str> = ["shape", "sprites", "points"].into_iter().filter(|k| m.contains_key(*k)).collect();
    let &[source] = &sources[..] else {
        anyhow::bail!("{what}: give one of `shape` ({SHAPES}{more}), `sprites` (a slug, a file or {{tag}}) or `points` ([[x, y], ...] of the \
                       frame)");
    };
    for k in ["shape", "sprites", "points", "face"] {
        t.set(k, Value::Null);
    }
    let v = &m[source];
    match source {
        "shape" => {
            if !v.as_str().is_some_and(|s| SHAPES.split(", ").any(|k| k == s) || !more.is_empty() && s == "figure") {
                anyhow::bail!("{what}: shape {} is none of {SHAPES}{more}", v.repr());
            }
            t.set("shape", v.clone());
        }
        "sprites" => {
            t.set("sprites", sprites::refs(v, &t.at("sprites"), "sprites")?);
            t.set("face", eyes::face(m, &t, &t.at("sprites"))?);
        }
        _ => {
            if kind == "paint" {
                anyhow::bail!("{what}: colour by number needs regions: a `shape` or `sprites`, not points");
            }
            let Some(p) = v.as_array().filter(|a| a.len() >= 2) else {
                anyhow::bail!("{what}: points = {}: at least two [x, y] of the frame (0, 0 the top left)", v.repr());
            };
            t.set("points", json!(p.iter().map(|p| chk::pair(p, &t.at("points"))).collect::<Result<Vec<_>>>()?));
        }
    }
    if source != "sprites" && eyes::KEYS.iter().any(|k| m.contains_key(*k)) {
        anyhow::bail!("{what}: eyes and mouth are a sprite's (`sprites`)");
    }
    t.int("pick", In(0.0, 10000.0))?;
    t.set("closed", given("closed", json!(source != "points")));
    t.flag("closed", "")?;
    match kind {
        "trace" => {
            t.nums(&[("dash", In(2.0, 400.0)), ("width", In(1.0, 400.0)), ("offset", In(0.0, 400.0))])?;
            t.flag("tip", " (the crayon drawn at the tracing's tip)")?;
        }
        "dots" => {
            t.int("count", In(3.0, 60.0))?;
            int_opt(&mut t, "per", 60.0)?;
            t.nums(&[("dot", In(0.5, 40.0)), ("width", In(1.0, 400.0))])?;
            t.flag("reveal", "")?;
            t.flag("numbers", "")?;
        }
        _ => {
            int_opt(&mut t, "per", 24.0)?;
            t.int("count", In(2.0, 24.0))?;
            t.flag("legend", " (the key of colours under the picture)")?;
            let v = t.get("colors").clone();
            if source == "sprites" {
                let n = if v.is_null() { 5.0 } else { num(&v, &t.at("colors"), In(2.0, 12.0))? };
                t.set("colors", n);
                t.int("colors", In(2.0, 12.0))?;
            } else {
                let v = if v.is_null() { json!(["love", "gold", "pine", "iris", "rose", "foam"]) } else { v };
                let Some(a) = v.as_array().filter(|a| !a.is_empty()) else {
                    anyhow::bail!("{what}: colors = {}: a shape's crayons, a list of colours (a sprite's: how many)", v.repr());
                };
                t.set("colors", json!(a.iter().map(|x| chk::colour(x, c.pal, &t.at("colors"))).collect::<Result<Vec<_>>>()?));
            }
        }
    }
    Ok(t.out.into())
}
