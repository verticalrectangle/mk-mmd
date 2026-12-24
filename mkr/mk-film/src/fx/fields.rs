//! What the colour fields share: patterns (also a collage's `back`), the lay of a field on the picture, the noise calls
//! mkr-post makes (`fields.wgsl`), every constant float32 as mkr-post keeps it.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::{self, Repr};
use mk_base::tween::Ease;
use mkr_post::fx::Op;
use mkr_post::fx::fields::{NoiseCall, PatternSpec, Region};

use super::chk::{self, Chk, In, Map, Table, num};
use super::parts::Rgb;
use super::{FrameFx, Fx, Mask, lanes};

pub const PATTERNS: &[&str] = &["spiral", "rings", "moire", "sunburst", "checker", "drift"];
const MOIRES: &[&str] = &["rings", "lines"];
pub const BLENDS: &[&str] = &["over", "screen", "multiply", "soft-light", "color"];
/// Keys that shape one pattern or another.
pub const OWN: &[&str] = &["angle", "arms", "layout", "moire", "motif", "offset", "size", "twist", "warp"];
const PATTERN: &[&str] = &["pattern", "colors", "speed", "step", "center"];
/// Seconds a pattern's step takes.
const STEP: f64 = 0.12;
/// The least seconds between two steps of a drift.
const DRIFT_PACE: f64 = 1.0 / 3.0;

/// The keys that shape a pattern, with their defaults (its colours, speed and step where they are its own too).
fn own(p: &str) -> Value {
    match p {
        "spiral" => json!({"arms": 5, "twist": 1.0}),
        "rings" => json!({"size": 0.05}),
        "moire" => json!({"size": 0.018, "moire": "rings", "offset": 4.0, "angle": 6.0}),
        "sunburst" => json!({"arms": 12}),
        "checker" => json!({"size": 0.1, "warp": 0.6, "angle": 0.0}),
        _ => json!({"layout": "rings", "motif": "tie", "size": 0.07, "angle": 0.0}),
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Pattern {
    pub pattern: String,
    pub colors: Vec<Rgb>,
    pub speed: f64,
    pub step: f64,
    #[serde(default)]
    pub arms: f64,
    #[serde(default)]
    pub twist: f64,
    #[serde(default)]
    pub size: f64,
    #[serde(default)]
    pub moire: Option<String>,
    #[serde(default)]
    pub offset: f64,
    #[serde(default)]
    pub angle: f64,
    #[serde(default)]
    pub warp: f64,
    /// A drift's: "rings" or "rows" of "tie"s or "wheel"s.
    #[serde(default)]
    pub layout: Option<String>,
    #[serde(default)]
    pub motif: Option<String>,
}

/// A collage's back where it is not the picture (None).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum Back {
    Flat(Rgb),
    Pattern {
        #[serde(flatten)]
        spec: Pattern,
        center: [f64; 2],
    },
}

/// The pattern a table describes: its kind's own keys, checked.
pub fn pattern(v: &Map, t: &Table, what: &str) -> Result<Map> {
    let fail = |m: String| Err(anyhow::anyhow!("{what}: {m}"));
    let p = match v.get("pattern").and_then(Value::as_str) {
        Some(p) if PATTERNS.contains(&p) => p,
        _ => return fail(format!("pattern {} is none of {}", v.get("pattern").unwrap_or(&Value::Null).repr(), PATTERNS.join(", "))),
    };
    let shape = own(p);
    let has = |k: &str| shape.get(k).is_some();
    let whose: Vec<String> = OWN
        .iter()
        .filter(|k| v.contains_key(**k) && !has(k))
        .map(|k| {
            let of: Vec<&str> = PATTERNS.iter().copied().filter(|q| own(q).get(k).is_some()).collect();
            format!("{k} (a key of {})", of.join(" or "))
        })
        .collect();
    if !whose.is_empty() {
        let mut takes: Vec<&str> = shape.as_object().into_iter().flatten().map(|(k, _)| k.as_str()).collect();
        takes.sort_unstable();
        return fail(format!("{} does not shape a {p}: it takes {}", whose.join(", "), takes.join(", ")));
    }
    let mut f = json!({"pattern": "spiral", "colors": ["rose", "base"], "speed": 0.5, "step": 1.0});
    if p == "drift" {
        f = json!({"colors": ["base", "pine", "gold", "text"], "speed": 0.0, "step": 0.25});
    }
    let mut f = chk::over(f, shape.as_object().unwrap_or(&Map::new()));
    f.extend(v.iter().filter(|(_, x)| !x.is_null()).map(|(k, x)| (k.clone(), x.clone())));
    let mut f = Table { out: f, pal: t.pal, what: what.to_owned() };
    let mut out = Map::new();
    let cs = f.get("colors");
    let Some(cs) = cs.as_array().filter(|a| (2..=4).contains(&a.len())) else {
        return fail(format!("colors = {}: expected a list of 2 to 4 colours", cs.repr()));
    };
    let cs = cs.iter().map(|c| chk::colour(c, t.pal, &format!("{what} colors"))).collect::<Result<Vec<_>>>()?;
    out.insert("pattern".into(), p.into());
    out.insert("colors".into(), json!(cs));
    let mut take = |f: &mut Table, k: &str, v: Value| {
        f.set(k, v.clone());
        out.insert(k.into(), v);
    };
    for (k, lim) in [("speed", In(-60.0, 60.0)), ("step", In(-16.0, 16.0))] {
        let v = f.num(k, lim)?;
        take(&mut f, k, v.into());
    }
    if has("arms") {
        let v = f.int("arms", In(1.0, 64.0))?;
        take(&mut f, "arms", v.into());
    }
    for (k, lim) in [("twist", In(-20.0, 20.0)), ("size", In(0.002, 2.0))] {
        if has(k) {
            let v = f.num(k, lim)?;
            take(&mut f, k, v.into());
        }
    }
    if p == "moire" {
        if !f.get("moire").as_str().is_some_and(|m| MOIRES.contains(&m)) {
            return fail(format!("moire {} is none of {} (two ring sets or two of lines)", f.repr("moire"), MOIRES.join(", ")));
        }
        let m = f.get("moire").clone();
        take(&mut f, "moire", m);
        let v = f.num("offset", In(0.0, 100.0))?;
        take(&mut f, "offset", v.into());
    }
    for (k, lim) in [("angle", In(-180.0, 180.0)), ("warp", In(0.0, 1.0))] {
        if has(k) {
            let v = f.num(k, lim)?;
            take(&mut f, k, v.into());
        }
    }
    if p == "drift" {
        for (k, known) in [("layout", ["rings", "rows"]), ("motif", ["tie", "wheel"])] {
            f.one_of(k, &known)?;
            let v = f.get(k).clone();
            take(&mut f, k, v);
        }
    }
    Ok(out)
}

/// A collage's `back`: a colour, a pattern, "picture" (None: the frame as it reached the effect) or a list of them.
pub fn backs(c: &mut Table) -> Result<()> {
    let (v, what) = (c.get("back"), c.at("back"));
    let one = v.is_object() || chk::one_colour(v);
    let items = if one { std::slice::from_ref(v) } else { v.as_array().map_or(&[][..], Vec::as_slice) };
    if items.is_empty() {
        anyhow::bail!("{what} = {}: expected a colour, a pattern ({{pattern = \"spiral\", colors = [...]}}), \"picture\" or a list of \
                       them", v.repr());
    }
    let mut out = Vec::with_capacity(items.len());
    for (j, b) in items.iter().enumerate() {
        let Some(m) = b.as_object() else {
            out.push(if b.as_str() == Some("picture") { Value::Null } else { json!(chk::colour(b, c.pal, &what)?) });
            continue;
        };
        let w = if items.len() > 1 { format!("{what} {j}") } else { what.clone() };
        let known: Vec<&str> = PATTERN.iter().chain(OWN).copied().collect();
        if let Some(e) = chk::extra(m, &known) {
            anyhow::bail!("{w}: unknown keys {e} in a pattern back (known: {})", pyjson::sorted(&known));
        }
        if !m.contains_key("pattern") {
            anyhow::bail!("{w}: a pattern back names its `pattern` ({})", PATTERNS.join(", "));
        }
        let mut p = pattern(m, c, &w)?;
        p.insert("center".into(), json!(chk::pair(m.get("center").unwrap_or(&json!([0.5, 0.5])), &format!("{w} center"))?));
        out.push(p.into());
    }
    c.set("back", out);
    Ok(())
}

/// How a field lies on the picture.
#[derive(Debug, Clone, Deserialize)]
pub struct Lay {
    #[serde(default = "over")]
    pub blend: String,
    #[serde(default = "one")]
    pub opacity: f64,
    pub mask: Option<Mask>,
    /// The picture's colour it is kept to.
    pub key: Option<Key>,
}

/// The picture's colour a field is laid on: whole within `tolerance` of it, gone `soft` past that.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Key {
    pub color: Rgb,
    pub tolerance: f64,
    pub soft: f64,
}

impl Key {
    /// What `draw` adds to `out`, laid where the picture as it was is near the colour.
    pub fn keep(&self, cx: &FrameFx, fx: &Fx, out: &mut Vec<Op>, draw: impl FnOnce(&mut Vec<Op>) -> Result<()>) -> Result<()> {
        let values = [("r", self.color[0]), ("g", self.color[1]), ("b", self.color[2]), ("reach", self.tolerance + self.soft), ("soft", self.soft)];
        cx.over_itself(fx, out, draw, &values, "let c = was(p);
                                                let d = c.rgb - vec3<f32>(r, g, b);
                                                return mix(c, in_(p), clamp((reach - sqrt(dot(d, d) / 3.0)) / soft, 0.0, 1.0));")
    }
}

/// What `draw` adds to `out`, kept to the colour of `key`, if there is one.
pub fn keyed(cx: &FrameFx, fx: &Fx, key: Option<&Key>, out: &mut Vec<Op>, draw: impl FnOnce(&mut Vec<Op>) -> Result<()>) -> Result<()> {
    match key {
        Some(k) => k.keep(cx, fx, out, draw),
        None => draw(out),
    }
}

fn over() -> String {
    "over".into()
}

fn one() -> f64 {
    1.0
}

pub fn lay(c: &mut Chk) -> Result<()> {
    c.one_of("blend", BLENDS)?;
    c.num("opacity", In(0.0, 1.0))?;
    c.mask(false)?;
    key(c)
}

/// `key`: the picture's colour a field is laid on.
pub fn key(c: &mut Chk) -> Result<()> {
    let k = c.get("key");
    if k.is_null() {
        return Ok(());
    }
    let ok = k.as_object().filter(|m| m.contains_key("color") && chk::extra(m, &["color", "tolerance", "soft"]).is_none());
    let Some(m) = ok else {
        return Err(c.fail(format_args!("key = {}: expected {{color, tolerance, soft}} (the picture's colour it is laid on)", k.repr())));
    };
    let v = json!({"color": chk::colour(&m["color"], c.pal, &c.at("key color"))?,
                   "tolerance": num(m.get("tolerance").unwrap_or(&json!(0.1)), &c.at("key tolerance"), In(0.0, 1.0))?,
                   "soft": num(m.get("soft").unwrap_or(&json!(0.08)), &c.at("key soft"), In(0.001, 1.0))?});
    c.set("key", v);
    Ok(())
}

impl Lay {
    /// mkr-post's number of the blend.
    pub fn blend(&self) -> u32 {
        BLENDS.iter().position(|b| *b == self.blend).unwrap_or(0) as u32
    }

    /// The part of the picture a masked entry works on.
    pub fn region(&self, cx: &FrameFx, fx: &Fx, frame: i64) -> Result<Option<Region>> {
        region(cx, fx, self.mask, frame)
    }
}

/// Where a masked entry works: its figure's layer, inside or outside it.
pub fn region(cx: &FrameFx, fx: &Fx, mask: Option<Mask>, frame: i64) -> Result<Option<Region>> {
    let Some(m) = mask else { return Ok(None) };
    Ok(Some(Region { layer: cx.figure(fx, 0, frame)?, ground: m == Mask::Ground }))
}

/// One call of the noise at time `tau` (lattice slices): its slice and the Catmull-Rom weights of the four about it.
pub fn call(tau: f64, seed: i64) -> NoiseCall {
    let k = tau.floor();
    let f = tau - k;
    let (f2, f3) = (f * f, f * f * f);
    let w = [(-f3 + 2.0 * f2 - f) / 2.0, (3.0 * f3 - 5.0 * f2 + 2.0) / 2.0, (-3.0 * f3 + 4.0 * f2 + f) / 2.0, (f3 - f2) / 2.0];
    NoiseCall { k: k as i32, seed: seed as i32, pad: [0; 2], w: w.map(|x| x as f32) }
}

/// How far a pattern has moved at `t`: its speed since `t0` and a step on each hit.
pub fn phase(p: &Pattern, t: f64, t0: f64, steps: &[f64]) -> f64 {
    let paced = if p.pattern == "drift" { lanes::pace(steps, DRIFT_PACE) } else { Vec::new() };
    let steps = if p.pattern == "drift" { &paced } else { steps };
    let mut q = p.speed * (t - t0);
    for h in steps.iter().filter(|h| t > **h) {
        q += p.step * Ease::Out.at((t - h) / STEP);
    }
    q
}

/// How far a warped checker bulges, and how wide, in short sides.
const BULGE: [f64; 2] = [0.55, 0.42];

/// A pattern as mkr-post draws it, at phase `q`, about `centre` px on a short side of `unit` px.
pub fn spec(p: &Pattern, q: f64, centre: [f64; 2], unit: f64) -> PatternSpec {
    let kind = PATTERNS_DRAWN.iter().position(|k| *k == p.pattern).unwrap_or(DRIFT) as u32;
    let mut colors: Vec<[f32; 3]> = p.colors.iter().map(|c| c.map(|v| v as f32)).collect();
    let m = colors.len();
    let mut mean = std::array::from_fn(|k| colors.iter().fold(0f32, |s, c| s + c[k]) / m as f32);
    if kind as usize == DRIFT {
        colors = tones(&colors).to_vec();
        mean = std::array::from_fn(|k| DRIFT_AREA.iter().zip(&colors).map(|(a, c)| a * c[k]).sum());
    }
    let mut out = PatternSpec {
        kind,
        colors,
        mean,
        moire: 0,
        n: 0.0,
        tw: 0.0,
        size: 0.0,
        q0: q as f32,
        ca: 0.0,
        sa: 0.0,
        o: 0.0,
        warp: 0.0,
        g: 0.0,
        c2k: 0.0,
        center: centre.map(|v| v as f32),
        unit: unit as f32,
    };
    let a = p.angle.to_radians();
    match kind {
        0 | 2 => {
            out.n = (m as f64 * p.arms) as f32;
            if kind == 0 {
                out.tw = (p.twist / 0.5) as f32;
            }
        }
        1 | 3 => {
            out.size = p.size as f32;
            out.g = (1.0 / (p.size * unit)) as f32;
            if kind == 3 {
                if p.moire.as_deref() == Some("lines") {
                    (out.moire, out.ca, out.sa) = (1, a.cos() as f32, a.sin() as f32);
                } else {
                    out.o = (p.offset * p.size / 2.0) as f32;
                }
            }
        }
        5 => {
            (out.ca, out.sa, out.size) = (a.cos() as f32, a.sin() as f32, p.size as f32);
            out.moire = u32::from(p.motif.as_deref() == Some("wheel")) + 2 * u32::from(p.layout.as_deref() == Some("rows"));
        }
        _ => {
            (out.ca, out.sa, out.size) = (a.cos() as f32, a.sin() as f32, p.size as f32);
            out.warp = (BULGE[0] * p.warp) as f32;
            out.c2k = (2.0 / (BULGE[1] * BULGE[1])) as f32;
        }
    }
    out
}

/// A drift's four tones, darkest to lightest, from its colours by their light: of two the ends, of three the middle one the
/// tone it lies nearer to. Sorted on each frame, so a palette whose light and dark trade places keeps it turning one way.
fn tones(colors: &[[f32; 3]]) -> [[f32; 3]; 4] {
    let luma = |c: &[f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let between = |a: [f32; 3], b: [f32; 3], u: f32| -> [f32; 3] { std::array::from_fn(|k| a[k] + (b[k] - a[k]) * u) };
    let mut c = colors.to_vec();
    c.sort_by(|a, b| luma(a).total_cmp(&luma(b)));
    match c[..] {
        [a, b, c, d, ..] => [a, b, c, d],
        [a, m, w] if luma(&m) - luma(&a) <= luma(&w) - luma(&m) => [a, m, between(m, w, 0.5), w],
        [a, m, w] => [a, between(a, m, 0.5), m, w],
        [a, w] => [a, between(a, w, 0.3), between(a, w, 0.7), w],
        _ => [c.first().copied().unwrap_or_default(); 4],
    }
}

/// In mkr-post's order (`fields.wgsl`).
const PATTERNS_DRAWN: [&str; 6] = ["spiral", "rings", "sunburst", "moire", "checker", "drift"];
const DRIFT: usize = 5;
/// About how much of a drift each of its tones covers.
const DRIFT_AREA: [f32; 4] = [0.1, 0.3, 0.5, 0.1];
