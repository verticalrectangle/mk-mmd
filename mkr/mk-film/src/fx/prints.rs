//! Photographs as prints on the picture: scattered, laid in a ring, or pinned over one large print.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::Repr;
use mkr_post::fx::Op;
use super::chk::{self, Any, Chk, Ge, In, Map, Table, num};
use super::run::{Film, FrameFx, Setup};
use super::{Center, Fx, Plan, Point, Rgb, Spec, parts, sprites};

#[derive(Debug, Clone, Deserialize)]
pub struct Prints {
    pub mode: Mode,
    pub photos: Vec<Value>,
    pub order: Order,
    /// Places, and a print's longer side in short sides of the frame.
    pub count: usize,
    pub size: f64,
    pub style: Style,
    pub card: Card,
    pub fix: Fix,
    pub tape: Tape,
    pub pins: Pins,
    pub shadow: Option<parts::Shadow>,
    pub tilt: f64,
    pub drop: f64,
    pub settle: f64,
    pub lift: f64,
    pub spin: f64,
    /// Colours the photographs' light goes through, dark to light, and how far.
    pub tone: Option<Vec<Rgb>>,
    pub toning: f64,
    /// A ring's: short sides of the frame, degrees a second, degrees.
    pub center: Option<Center>,
    pub radius: f64,
    pub turn: f64,
    pub phase: f64,
    region: Option<[f64; 4]>,
    pub base: Option<Base>,
    pub seed: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Scatter,
    Ring,
    Pin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Order {
    Given,
    Shuffle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Style {
    Print,
    Stereo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fix {
    Tape,
    Pins,
    None,
}

/// A card: its border in the photograph's shorter sides, its foot in borders, a stereocard's arch in its windows' widths.
#[derive(Debug, Clone, Deserialize)]
pub struct Card {
    pub arch: f64,
    pub border: f64,
    pub color: Rgb,
    pub foot: f64,
}

/// Its strips' width and length are shares of the card's shorter side.
#[derive(Debug, Clone, Deserialize)]
pub struct Tape {
    pub alpha: f64,
    pub colors: Vec<Rgb>,
    pub length: f64,
    pub width: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Pins {
    pub colors: Vec<Rgb>,
    pub size: f64,
}

/// The large print the others are pinned over; `t`: the clip second it lands (None: it lies there).
#[derive(Debug, Clone, Deserialize)]
pub struct Base {
    pub photo: String,
    pub at: [f64; 2],
    pub size: f64,
    pub angle: f64,
    pub t: Option<f64>,
    pub tone: Option<Vec<Rgb>>,
}

impl Prints {
    /// Where the prints lie, fractions of the frame or of the base photograph.
    pub fn region(&self) -> [f64; 4] {
        self.region.unwrap_or([0.0, 0.0, 1.0, 1.0])
    }
}

impl Spec for Prints {
    const KEYS: &'static [&'static str] = &["base", "card", "center", "count", "drop", "every", "fix", "lane", "lift",
        "min_db", "mode", "order", "phase", "photos", "pins", "radius", "region", "seed", "settle", "shadow", "size",
        "spin", "style", "tape", "tilt", "times", "tone", "toning", "turn"];

    fn defaults() -> Value {
        chk::joined(
            json!({"mode": "scatter", "order": "given", "count": null, "size": null, "style": "print", "card": null,
                  "fix": null, "tape": null, "pins": null, "shadow": {}, "tilt": 7.0, "drop": 0.16, "settle": 0.3}),
            json!({"lift": 0.4, "spin": 14.0, "tone": "own", "toning": 1.0, "center": [0.5, 0.5], "radius": 0.32,
                  "turn": 6.0, "phase": 0.0, "region": null, "base": null, "seed": 1, "min_db": null, "every": 1}),
        )
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.one_of("mode", &["scatter", "ring", "pin"])?;
        let mode = c.str("mode").to_owned();
        for (m, keys) in [("ring", &["center", "phase", "radius", "turn"][..]), ("pin", &["base"])] {
            let stray: Vec<String> = keys.iter().filter(|k| c.spec.contains_key(**k) && m != mode).map(|k| format!("`{k}`")).collect();
            if !stray.is_empty() {
                let s = if stray.len() == 1 { "s" } else { "" };
                return Err(c.fail(format_args!("{} belong{s} to mode = \"{m}\", not \"{mode}\"", stray.join(", "))));
            }
        }
        let Some(photos) = c.spec.get("photos") else {
            return Err(c.fail("`photos` is required: registry slugs, files, globs or {tag = ...}, one or a list"));
        };
        let photos = sprites::refs(photos, &c.what, "photos")?;
        c.set("photos", photos);
        c.one_of("order", &["given", "shuffle"])?;
        let (count, size, fix, region) = match mode.as_str() {
            "scatter" => (6, 0.3, "tape", json!([0.03, 0.04, 0.97, 0.96])),
            "ring" => (8, 0.24, "tape", Value::Null),
            _ => (5, 0.16, "pins", json!([0.04, 0.66, 0.96, 0.99])),
        };
        for (k, v) in [("count", json!(count)), ("size", json!(size)), ("fix", json!(fix))] {
            if c.is_none(k) {
                c.set(k, v);
            }
        }
        c.int("count", In(1.0, 24.0))?;
        c.num("size", In(0.001, 4.0))?;
        c.one_of("style", &["print", "stereo"])?;
        let mut card = keys(c, "card", json!({"arch": 0.3, "border": 0.06, "color": "gold:#f8f2e4:0.85", "foot": 1.8}))?;
        card.colour("color")?;
        card.nums(&[("border", In(0.0, 0.5)), ("foot", In(0.0, 6.0)), ("arch", In(0.0, 0.5))])?;
        c.set("card", card.out);
        c.one_of("fix", &["tape", "pins", "none"])?;
        let mut tape = keys(c, "tape", json!({"alpha": 0.5, "colors": ["gold:#fffdf6:0.82"], "length": 0.34, "width": 0.14}))?;
        tape.colours("colors")?;
        tape.nums(&[("alpha", In(0.0, 1.0)), ("length", In(1e-4, 4.0)), ("width", In(1e-4, 4.0))])?;
        c.set("tape", tape.out);
        let mut pins = keys(c, "pins", json!({"colors": ["love", "pine", "gold", "iris", "foam"], "size": 0.018}))?;
        pins.colours("colors")?;
        pins.num("size", In(1e-4, 4.0))?;
        c.set("pins", pins.out);
        if *c.get("shadow") == json!(false) {
            c.set("shadow", Value::Null);
        }
        parts::shadow(c)?;
        c.nums(&[("tilt", Ge(0.0)), ("drop", Ge(0.0)), ("settle", Ge(0.0)), ("lift", Ge(0.0)), ("spin", Ge(0.0))])?;
        let own = tone(c, c.get("tone"), &c.what)?;
        c.set("tone", own.clone());
        c.num("toning", In(0.0, 1.0))?;
        c.seed()?;
        c.hits(false)?;
        if mode == "ring" {
            c.center("center")?;
            c.nums(&[("radius", Ge(0.0)), ("turn", Any), ("phase", Any)])?;
            if c.spec.contains_key("region") {
                return Err(c.fail("`region` is a scatter's or a pin's: a ring lays its prints round its `center`"));
            }
        } else {
            c.set("center", Value::Null);
            if c.is_none("region") {
                c.set("region", region);
            }
            let v = c.get("region");
            let Some(r) = v.as_array().filter(|a| a.len() == 4) else {
                return Err(c.fail(format_args!("region = {}: expected [x0, y0, x1, y1] in 0..1", v.repr())));
            };
            let r = r.iter().map(|x| num(x, &c.at("region"), In(0.0, 1.0))).collect::<Result<Vec<_>>>()?;
            if !(r[0] <= r[2] && r[1] <= r[3]) {
                return Err(c.fail(format_args!("region = {}: x0 <= x1 and y0 <= y1 (a point puts every print there)", v.repr())));
            }
            c.set("region", r);
        }
        if mode == "pin" {
            if !c.given("base") {
                return Err(c.fail("mode = \"pin\" needs a `base`: {photo = \"<slug or file>\", at, size, angle, t}, the photograph the prints are \
                                   pinned over"));
            }
            let mut b = keys(c, "base", json!({"angle": -1.2, "at": [0.5, 0.5], "photo": null, "size": 0.95, "t": null, "tone": null}))?;
            let Some(photo) = b.get("photo").as_str().map(str::trim).filter(|p| !p.is_empty()).map(str::to_owned) else {
                return Err(c.fail(format_args!("base photo = {}: a registry slug or a file", b.repr("photo"))));
            };
            b.set("photo", photo);
            b.pair("at")?;
            b.nums(&[("size", In(0.001, 4.0)), ("angle", Any)])?;
            b.num_opt("t", Any)?;
            let t = if b.is_none("tone") { own } else { tone(&b, b.get("tone"), &b.what)? };
            b.set("tone", t);
            c.set("base", b.out);
        }
        Ok(())
    }
}

impl Plan for Prints {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        self.lay(cx, fx, frame, out)?;
        Ok(true)
    }

    fn prepare(&self, cx: &Setup, fx: &Fx) -> Result<Film> {
        self.found(cx, fx)
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(self.center.as_ref().and_then(|c| Point::of("", c)));
    }
}

/// The table `name` over its `base`.
fn keys<'a>(c: &Table<'a>, name: &str, base: Value) -> Result<Table<'a>> {
    let none = Map::new();
    let known: Vec<&str> = base.as_object().into_iter().flatten().map(|(k, _)| k.as_str()).collect();
    let m = match c.get(name) {
        Value::Null => &none,
        Value::Object(m) if chk::extra(m, &known).is_none() => m,
        v => return Err(c.fail(format_args!("{name} = {}: expected a table of {}", v.repr(), known.join(", ")))),
    };
    Ok(c.sub(name, base.clone(), m))
}

/// The colours a print is toned in, dark to light; none: its own.
fn tone(c: &Table, v: &Value, what: &str) -> Result<Value> {
    const ALBUMEN: [&str; 9] = ["#231b1b", "#3c302a", "#57493f", "#6e6254", "#847c6c", "#999485", "#adb09e", "#c1cabd", "#cfdfd4"];
    let what_tone = format!("{what} tone");
    let of = |s: &str| chk::colour(&json!(s), c.pal, &what_tone);
    match v {
        Value::String(s) if s == "own" => Ok(Value::Null),
        Value::String(s) if s == "albumen" => Ok(json!(ALBUMEN.iter().map(|c| of(c)).collect::<Result<Vec<_>>>()?)),
        Value::String(s) if s == "palette" => {
            let (a, b) = (of("base")?, of("text")?);
            let (dark, light) = if parts::luma(b) < parts::luma(a) { (b, a) } else { (a, b) };
            Ok(json!([dark, of("gold")?, light]))
        }
        Value::Array(a) if a.len() >= 2 && !a.iter().all(|x| x.is_number() || x.is_boolean()) => Ok(chk::colours(v, c.pal, &what_tone)?.into()),
        v => anyhow::bail!("{what}: tone = {}: one of own, albumen, palette, or a list of colours, dark to light", v.repr()),
    }
}
