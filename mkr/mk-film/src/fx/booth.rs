//! A photo booth: the picture caught on each hit, the prints dropped on a sheet, decorated and written on.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::colour;
use mk_base::np::py_round;
use mk_base::palette::Palette;
use mk_base::pyjson::{self, Repr};
use mkr_post::fx::Op;
use super::chk::{self, Any, Chk, Ge, In, Map, Table, num};
use super::run::{Film, FrameFx, Setup};
use super::{At, Clock, Fx, Plan, Spec, doodle::shaped, parts::{Rgb, luma}};

#[derive(Debug, Clone, Deserialize)]
pub struct Booth {
    pub count: usize,
    #[serde(default)]
    pub frame_rate: f64,
    /// Seconds a capture's flash and its print's fall take.
    pub flash: f64,
    pub drop: f64,
    /// px at 1080.
    pub border: f64,
    pub paper: Rgb,
    pub back: Rgb,
    pub tilt: f64,
    pub layout: Option<[usize; 2]>,
    /// A print's width over its height.
    pub ratio: f64,
    pub focus: [f64; 2],
    pub size: f64,
    pub doodles: usize,
    pub caption: Option<String>,
    pub font: Option<String>,
    pub color: Rgb,
    pub seed: i64,
    pub stickers: Vec<Rgb>,
    pub purikura: Option<Purikura>,
}

/// The look with dotted paper, softened prints, stamps and a pen's writing.
#[derive(Debug, Clone, Deserialize)]
pub struct Purikura {
    pub frames: Vec<Rgb>,
    pub light: Rgb,
    pub glow: Rgb,
    pub inks: Vec<Rgb>,
    pub frame: f64,
    pub dots: f64,
    pub stamps: Vec<String>,
    pub marks: Vec<Stamped>,
    pub write: Vec<String>,
    /// How tall the writing's capitals are, print heights, and how many of them the pen goes a second.
    pub letters: f64,
    pub speed: f64,
    pub lift: f64,
    pub soft: f64,
    pub bloom: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Stamped {
    pub shape: String,
    pub at: [f64; 2],
    pub size: f64,
    pub color: Rgb,
    pub angle: f64,
}

impl Spec for Booth {
    const KEYS: &'static [&'static str] = &["back", "border", "caption", "color", "count", "doodles", "drop", "every",
        "flash", "focus", "font", "lane", "layout", "look", "min_db", "paper", "purikura", "ratio", "seed", "size",
        "tilt", "times"];

    fn defaults() -> Value {
        json!({"count": 4, "flash": 0.15, "drop": 0.3, "border": 16.0, "paper": "#FFFFFF", "back": "rose", "tilt":
              -4.0, "layout": null, "ratio": 0.8, "focus": [0.5, 0.42], "size": 0.86, "doodles": 2, "caption": null,
              "font": null, "color": "text", "seed": 1, "min_db": null, "every": 1, "look": "plain", "purikura":
              null})
    }

    fn check(c: &mut Chk) -> Result<()> {
        if c.str("look") == "purikura" {
            for (k, v) in [("paper", json!("rose")), ("back", json!("love")), ("doodles", json!(3)), ("border", json!(24.0)), ("color", json!("love"))] {
                if !c.spec.contains_key(k) {
                    c.set(k, v);
                }
            }
        }
        let count = c.int("count", In(1.0, 12.0))?;
        c.hits(true)?;
        c.nums(&[("flash", Ge(0.0)), ("border", Ge(0.0)), ("drop", Ge(0.001)), ("tilt", In(-45.0, 45.0))])?;
        for k in ["paper", "back", "color"] {
            c.colour(k)?;
        }
        if !c.is_none("layout") {
            let given = c.repr("layout");
            let l = c.pair("layout")?;
            if l.iter().any(|v| v.fract() != 0.0 || *v < 1.0) || l[0] * l[1] < count as f64 {
                return Err(c.fail(format_args!("layout = {given}: [columns, rows], whole numbers with room for {count} photos")));
            }
            c.set("layout", json!(l.map(|v| v as i64)));
        }
        c.num("ratio", In(0.2, 5.0))?;
        c.pair("focus")?;
        c.num("size", In(0.1, 1.0))?;
        c.int("doodles", In(0.0, 8.0))?;
        short(c, "caption", 40)?;
        font(c)?;
        c.seed()?;
        let what = c.at("doodle colour");
        let accents = ["love", "gold", "rose", "pine", "foam", "iris"].map(|a| chk::colour(&json!(a), c.pal, &what));
        c.set("stickers", accents.into_iter().map(|a| Ok(json!(a?))).collect::<Result<Vec<Value>>>()?);
        purikura(c)?;
        let [light, dark] = ends(c.pal, &c.at("caption (base, text)"))?;
        let of = |k: &str| Rgb::deserialize(c.get(k));
        let color = readable(of("color")?, of("paper")?, dark, light);
        c.set("color", json!(color));
        Ok(())
    }

    fn timed(m: &mut Map, clock: &Clock) -> Result<()> {
        m.insert("frame_rate".into(), clock.fps.into());
        Ok(())
    }
}

impl Plan for Booth {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        self.strip(cx, fx, frame, out)?;
        Ok(true)
    }

    fn prepare(&self, cx: &Setup, _: &Fx) -> Result<Film> {
        Ok(if self.caption.is_some() { Film::Any(Box::new(cx.reads.font(self.font.as_deref())?)) } else { Film::None })
    }

    fn sources(&self, fx: &Fx, at: &At, out: &mut Vec<i64>) -> Result<()> {
        let times = if at.hits.is_none() && fx.map.get("times").is_none_or(Value::is_null) { Vec::new() } else { fx.hit_times(at.hits)? };
        out.extend(self.caught(fx, &times, at.frame0).into_iter().filter(|g| *g <= at.frame));
        Ok(())
    }

    fn holds(&self) -> bool {
        true
    }
}

impl Booth {
    /// The frames it catches: those of its first hits in the span, `times` in clip seconds.
    pub fn caught(&self, fx: &Fx, times: &[f64], frame0: i64) -> Vec<i64> {
        let mut times = times.to_vec();
        times.sort_by(f64::total_cmp);
        let mut seen = Vec::with_capacity(self.count);
        for t in times.into_iter().filter(|t| fx.from <= *t && *t < fx.to) {
            let g = super::frame_of(t, self.frame_rate, frame0);
            if fx.on(g) && !seen.contains(&g) && seen.len() < self.count {
                seen.push(g);
            }
        }
        seen
    }
}

/// A short text of the entry's own, or none.
pub fn short(c: &Table, key: &str, longest: usize) -> Result<()> {
    let v = c.get(key);
    if v.is_null() || v.as_str().is_some_and(|s| !s.trim().is_empty() && s.chars().count() <= longest) {
        return Ok(());
    }
    anyhow::bail!("{} = {}: expected a short text (1..{longest} characters)", c.at(key), v.repr())
}

/// `font`: a slug of the asset registry, or a file.
pub fn font(c: &Table) -> Result<()> {
    let v = c.get("font");
    if v.is_null() || v.as_str().is_some_and(|s| !s.trim().is_empty()) {
        return Ok(());
    }
    anyhow::bail!("{} = {}: expected a font slug of the asset registry or a font file", c.at("font"), v.repr())
}


/// The palette's lightest and darkest of `base` and `text`.
fn ends(pal: &Palette, what: &str) -> Result<[Rgb; 2]> {
    let [a, b] = [chk::colour(&json!("base"), pal, what)?, chk::colour(&json!("text"), pal, what)?];
    Ok([if luma(b) > luma(a) { b } else { a }, if luma(b) < luma(a) { b } else { a }])
}

fn mix(a: Rgb, b: Rgb, t: f64) -> Rgb {
    std::array::from_fn(|i| py_round(a[i] * (1.0 - t) + b[i] * t, 6))
}

fn contrast(a: Rgb, b: Rgb) -> f64 {
    let [a, b] = [a, b].map(|c| {
        let [r, g, b] = c.map(colour::srgb_to_linear);
        0.2126 * r + 0.7152 * g + 0.0722 * b + 0.05
    });
    a.max(b) / a.min(b)
}

/// How far two colours lie apart in CIELAB.
fn apart(a: Rgb, b: Rgb) -> f64 {
    let lab = |c: Rgb| {
        let [r, g, b] = c.map(colour::srgb_to_linear);
        let [x, y, z] = [(0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047, 0.2126 * r + 0.7152 * g + 0.0722 * b,
                         (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883]
            .map(|v| if v > 216.0 / 24389.0 { v.powf(1.0 / 3.0) } else { (24389.0 / 27.0 * v + 16.0) / 116.0 });
        [116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)]
    };
    let (a, b) = (lab(a), lab(b));
    (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>().sqrt()
}

const STEPS: i32 = 100;

/// A frame's colour: `c` let toward `light` by `t`, less so (then toward the dark) until it stands off the paper.
fn framing(c: Rgb, light: Rgb, t: f64, paper: Rgb, dark: Rgb) -> Rgb {
    let lighter = (0..=STEPS).map(|k| mix(c, light, t * (1.0 - f64::from(k) / f64::from(STEPS))));
    let darker = (1..=STEPS).map(|k| mix(c, dark, f64::from(k) / f64::from(STEPS)));
    lighter.chain(darker).find(|f| apart(*f, paper) >= 15.0).unwrap_or_else(|| mix(c, dark, 1.0))
}

/// `c` let toward an end of the palette until it reads on `ground`.
fn readable(c: Rgb, ground: Rgb, dark: Rgb, light: Rgb) -> Rgb {
    let reads = |c: &Rgb| contrast(*c, ground) >= 3.0;
    if reads(&c) {
        return c;
    }
    let end = if contrast(dark, ground) >= contrast(light, ground) { dark } else { light };
    (1..=STEPS).map(|k| mix(c, end, f64::from(k) / f64::from(STEPS))).find(reads).unwrap_or_else(|| mix(c, end, 1.0))
}

/// What the purikura pen writes.
fn written(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || PEN.contains(ch)
}
const PEN: &str = " !'+,-./:?~★☆♡♥♪♫❤";

fn few(v: &Value, pal: &Palette, what: &str) -> Result<Vec<Rgb>> {
    let one = std::slice::from_ref(v);
    let list = if v.is_string() { one } else { v.as_array().map_or(&[][..], Vec::as_slice) };
    if !(1..=8).contains(&list.len()) {
        anyhow::bail!("{what} = {}: expected a colour or a list of 1 to 8 (palette slots, mixes \"a:b:t\")", v.repr());
    }
    list.iter().map(|c| chk::colour(c, pal, what)).collect()
}

fn purikura(c: &mut Chk) -> Result<()> {
    c.one_of("look", &["plain", "purikura"])?;
    let v = c.get("purikura").clone();
    if c.str("look") != "purikura" {
        if !v.is_null() {
            return Err(c.fail("`purikura` holds the purikura look's keys: give look = \"purikura\" with it"));
        }
        c.set("purikura", Value::Null);
        return Ok(());
    }
    let defaults = json!({"frames": ["rose", "iris", "foam", "gold"], "pastel": 0.5, "frame": 16.0, "dots": 8.0,
                          "stamps": ["heart", "sparkle", "twinkle", "bow", "star", "flower"], "inks": ["love", "iris", "foam", "gold"],
                          "marks": [], "write": [], "letters": 0.13, "speed": 14.0, "lift": 0.45, "soft": 0.5, "bloom": 0.7, "glow": "rose"});
    let none = Map::new();
    let mut known: Vec<&str> = defaults.as_object().into_iter().flatten().map(|(k, _)| k.as_str()).collect();
    known.sort_unstable();
    let m = match &v {
        Value::Null => &none,
        Value::Object(m) => m,
        v => return Err(c.fail(format_args!("purikura = {}: expected a table of the look's keys ({})", v.repr(), known.join(", ")))),
    };
    let w = c.at("purikura");
    if let Some(e) = chk::extra(m, &known) {
        anyhow::bail!("{w}: unknown keys {e} (known: {})", pyjson::sorted(&known));
    }
    let mut p = c.sub("purikura", defaults.clone(), m);
    let [light, dark] = ends(p.pal, &p.at("(base, text)"))?;
    let t = p.num("pastel", In(0.0, 1.0))?;
    let paper = mix(Rgb::deserialize(c.get("paper"))?, light, t + (1.0 - t) * 0.3);
    c.set("paper", json!(paper));
    let frames: Vec<Rgb> = few(p.get("frames"), p.pal, &p.at("frames"))?.into_iter().map(|c| framing(c, light, t, paper, dark)).collect();
    p.set("frames", json!(frames));
    p.set("light", json!(light));
    let glow = mix(chk::colour(p.get("glow"), p.pal, &p.at("glow"))?, light, t);
    p.set("glow", json!(glow));
    let inks = few(p.get("inks"), p.pal, &p.at("inks"))?;
    p.set("inks", json!(inks));
    p.nums(&[("frame", In(0.0, 200.0)), ("dots", In(0.0, 200.0))])?;
    let v = p.get("stamps").clone();
    let one = std::slice::from_ref(&v);
    let stamps = if v.is_string() { one } else { v.as_array().map_or(&[][..], Vec::as_slice) };
    if stamps.is_empty() {
        return Err(p.fail(format_args!("stamps = {}: expected a doodle shape or a list of them", v.repr())));
    }
    stamps.iter().try_for_each(|s| shaped(s, &p.at("stamps")))?;
    p.set("stamps", stamps.to_vec());
    let marks = marks(&p, inks[0])?;
    p.set("marks", marks);
    let v = p.get("write").clone();
    let one = std::slice::from_ref(&v);
    let texts = if v.is_string() { one } else { v.as_array().map_or(&[][..], Vec::as_slice) };
    if !(v.is_string() || v.is_array()) || !texts.iter().all(Value::is_string) {
        anyhow::bail!("{} = {}: expected a short text or a list of them, one a photo (\"\" for none)", p.at("write"), v.repr());
    }
    for s in texts.iter().filter_map(Value::as_str) {
        if s.chars().count() > 24 || !s.is_empty() && s.trim().is_empty() {
            anyhow::bail!("{}: {}: expected a short text (1..24 characters, or \"\" for none)", p.at("write"), s.repr());
        }
        let mut odd: Vec<char> = s.chars().filter(|c| !written(*c)).collect();
        if !odd.is_empty() {
            odd.sort_unstable();
            odd.dedup();
            anyhow::bail!("{}: the pen does not write {} (it writes A-Z, a-z, 0-9, space and {})", p.at("write"),
                          odd.into_iter().collect::<String>().repr(), PEN[1..].repr());
        }
    }
    p.set("write", texts.to_vec());
    p.nums(&[("letters", In(0.03, 0.5)), ("speed", Ge(0.5)), ("lift", In(0.0, 1.0)), ("soft", In(0.0, 1.0)), ("bloom", In(0.0, 2.0))])?;
    c.set("purikura", p.out);
    Ok(())
}

fn marks(p: &Table, ink: Rgb) -> Result<Vec<Value>> {
    const KNOWN: &[&str] = &["angle", "at", "color", "shape", "size"];
    let v = p.get("marks");
    let list: Option<Vec<&Map>> = v.as_array().and_then(|a| a.iter().map(Value::as_object).collect());
    let Some(list) = list else {
        return Err(p.fail(format_args!("marks = {}: expected a list of {{shape, at, size, color, angle}}", v.repr())));
    };
    let mark = |(j, m): (usize, &&Map)| {
        let w = format!("{} mark {j}", p.what);
        if let Some(e) = chk::extra(m, KNOWN) {
            anyhow::bail!("{w}: unknown keys {e} (known: {})", pyjson::sorted(KNOWN));
        }
        let Some(at) = m.get("at") else { anyhow::bail!("{w}: `at` is required: [x, y], fractions of the photo") };
        let at = chk::pair(at, &format!("{w} at"))?;
        if !at.iter().all(|x| (0.0..=1.0).contains(x)) {
            anyhow::bail!("{w}: at = {}: [x, y] in 0..1 of the photo", json!(at).repr());
        }
        let shape = m.get("shape").unwrap_or(&Value::Null);
        shaped(shape, &w)?;
        let size = num(m.get("size").unwrap_or(&json!(0.2)), &format!("{w} size"), In(0.01, 2.0))?;
        let color = m.get("color").map_or(Ok(ink), |c| chk::colour(c, p.pal, &format!("{w} color")))?;
        let angle = num(m.get("angle").unwrap_or(&json!(0.0)), &format!("{w} angle"), Any)?;
        Ok(json!({"shape": shape, "at": at, "size": size, "color": color, "angle": angle}))
    };
    list.iter().enumerate().map(mark).collect()
}
