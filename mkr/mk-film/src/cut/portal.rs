//! What rings an iris: a record, a plate with a painted rim, or chrome rings of a lens. Grade A.

use super::spec::*;
use anyhow::{Result, anyhow, bail};
use mk_base::np;
use mk_base::palette::{self, Palette};
use mk_base::pyjson::{Repr, float};
use mk_base::rng::PyRandom;
use mk_base::table::{self, Table};
use serde::Serialize;
use toml::Value;

const KINDS: [&str; 3] = ["vinyl", "plate", "lens"];
const LABEL: [&str; 3] = ["gold", "love", "text"];

/// A ring `size` times the iris's radius.
#[derive(Clone, Debug, Serialize)]
pub struct Portal {
    pub size: f64,
    pub light: Rgb,
    pub shade: Rgb,
    #[serde(flatten)]
    pub kind: PortalKind,
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum PortalKind {
    Vinyl {
        rpm: f64,
        color: Rgb,
        label: [Rgb; 3],
        sheen: f64,
    },
    Plate {
        color: Rgb,
        band: Option<Rgb>,
        count: i64,
        scale: f64,
        orient: &'static str,
        turn: f64,
        seed: i64,
        sprites: Option<Vec<Sprite>>,
        face: Option<Face>,
    },
    Lens {
        count: i64,
        chroma: f64,
        turn: f64,
        tint: Rgb,
        seed: i64,
        bands: Vec<LensBand>,
    },
}

/// The eyes and the smile drawn on a thing: how big, how the pupils swing, where they look, the hits that jolt them.
#[derive(Clone, Debug, Serialize)]
pub struct Face {
    pub eyes: bool,
    pub mouth: bool,
    pub size: f64,
    pub seed: i64,
    pub amount: f64,
    pub hz: f64,
    pub damping: f64,
    pub look: Gaze,
    pub times: Option<Vec<f64>>,
    pub lane: Option<String>,
    pub min_db: Option<f64>,
    pub every: i64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Gaze {
    /// "down", "viewer" or "center".
    Way(&'static str),
    At([f64; 2]),
}

/// Pictures round a rim: a slug, a file or a glob, or every asset with a tag.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Sprite {
    Name(String),
    Tag { tag: Vec<String> },
}

/// One chrome ring of a lens: from `a` to `b` (times the iris's radius), the degrees a second it turns and those it
/// starts at, its gaps (degrees from, across), and how it shows the picture it mirrors.
#[derive(Clone, Debug, Serialize)]
pub struct LensBand {
    pub a: f64,
    pub b: f64,
    pub turn: f64,
    pub phase: f64,
    pub breaks: Vec<[f64; 2]>,
    pub zoom: f64,
    pub flip: f64,
}

/// Where a plate's slope up from its well ends and its rim, of the way across it.
const SLOPE: f64 = 0.22;
const FLANGE: f64 = 0.88;

impl Portal {
    /// How far out a plate's sprites stand, the middle of its rim, times the iris's radius.
    pub fn seat(&self) -> f64 {
        let s = self.size - 1.0;
        ((1.0 + SLOPE * s) + (1.0 + FLANGE * s)) / 2.0
    }

    /// Which of `n` sprites each copy round the rim shows, in turn: every one before any comes again.
    pub fn shown(&self, seed: i64, n: usize) -> Vec<usize> {
        let mut all: Vec<usize> = (0..n).collect();
        PyRandom::new(seed * 104_729 + n as i64).shuffle(&mut all);
        all
    }

    /// The glass of an iris with this ring, before its own `rim`: width, dark, glint, fringe.
    pub(crate) fn rim(&self) -> [f64; 4] {
        match self.kind {
            PortalKind::Vinyl { .. } => [0.12, 0.6, 0.0, 0.0],
            PortalKind::Plate { .. } => [0.16, 0.3, 0.0, 0.0],
            PortalKind::Lens { .. } => [0.25, 0.6, 0.85, 3.0],
        }
    }
}

fn num(t: &Table, key: &str, default: f64, ok: impl Fn(f64) -> bool, range: &str) -> Result<f64> {
    let x = t.get(key).map_or(Ok(default), |v| table::number(v, format_args!("{}: {key}", t.what())))?;
    if ok(x) { Ok(x) } else { bail!("{}: {key} = {}: expected a number {range}", t.what(), float(x)) }
}

fn int(t: &Table, key: &str, default: i64, lo: i64, hi: i64) -> Result<i64> {
    match t.get(key) {
        None => Ok(default),
        Some(Value::Integer(n)) if (lo..=hi).contains(n) => Ok(*n),
        Some(v) => bail!("{}: {key} = {}: expected a whole number in {lo} .. {hi}", t.what(), v.repr()),
    }
}

/// `[[insert]] ring`: a kind, a table of one, or none.
pub(crate) fn read(v: &Value, pal: &Palette, what: &str) -> Result<Option<Portal>> {
    let none = toml::Table::new();
    let (tab, kind) = match v {
        Value::Boolean(false) => return Ok(None),
        Value::String(_) => (&none, Some(v)),
        Value::Table(t) => (t, t.get("kind")),
        v => bail!("{what}: ring = {}: expected one of {} or {{kind = ..., ...}}", v.repr(), one_of(&KINDS)),
    };
    let kind = kind.and_then(Value::as_str).and_then(|k| KINDS.into_iter().find(|x| *x == k)).ok_or_else(|| {
        anyhow!("{what}: ring.kind = {}: expected one of {}", kind.repr(), one_of(&KINDS))
    })?;
    let t = Table::new(tab, format!("{what}: ring ({kind})"));
    let here = t.what().to_owned();
    let (keys, size): (&[&str], f64) = match kind {
        "vinyl" => (&["kind", "size", "rpm", "color", "label", "sheen"], 2.8),
        "plate" => {
            (&["kind", "size", "color", "band", "sprites", "count", "scale", "orient", "turn", "seed", "eyes", "mouth"], 1.46)
        }
        _ => (&["kind", "size", "count", "chroma", "turn", "tint", "seed"], 2.1),
    };
    t.only_sorted(keys)?;
    let any = |_: f64| true;
    let size = num(&t, "size", size, |x| (1.05..=8.0).contains(&x), "in 1.05 .. 8.0")?;
    let (lightest, darkest) = (lightest(pal)?, palette::darkest(pal)?);
    let of = |key: &str, default: &str| rgb_or(&t, key, default, pal, format_args!("{here}: {key}"));
    let max = i64::from(i32::MAX);
    let kind = match kind {
        "vinyl" => {
            let rpm = num(&t, "rpm", 100.0 / 3.0, |x| (-300.0..=300.0).contains(&x), "in -300.0 .. 300.0")?;
            // the record is the palette's darkest colour, deeper still
            let hex = |c: f64| format!("{:02x}", np::rint(c * 0.22 * 255.0) as u8);
            let deep = format!("#{}", palette::srgb(darkest)?.map(hex).concat());
            let color = of("color", &deep)?;
            let mut label = [Rgb::default(); 3];
            let given: Vec<&Value> = match t.get("label") {
                None => Vec::new(),
                Some(v @ Value::String(_)) => vec![v],
                Some(Value::Array(a)) if (1..=3).contains(&a.len()) => a.iter().collect(),
                Some(v) => {
                    bail!("{here}: label = {}: expected [ground, band, print]: one to three colours", v.repr())
                }
            };
            for (i, out) in label.iter_mut().enumerate() {
                let what = format!("{here}: label[{i}]");
                *out = given.get(i).map_or_else(|| named(LABEL[i], pal, &what), |v| rgb(v, pal, &what))?;
            }
            PortalKind::Vinyl { rpm, color, label, sheen: num(&t, "sheen", 0.8, |x| (0.0..=1.0).contains(&x), "in 0.0 .. 1.0")? }
        }
        "plate" => {
            let color = of("color", lightest)?;
            let band = match t.get("band") {
                Some(Value::Boolean(false)) => None,
                _ => Some(of("band", "pine")?),
            };
            let count = int(&t, "count", 8, 1, 64)?;
            let scale = num(&t, "scale", 0.3, |x| x > 0.0 && x <= 2.0, "positive")?;
            let orient = match t.get("orient") {
                None => "upright",
                Some(v) => v.as_str().and_then(|s| ["upright", "radial"].into_iter().find(|o| *o == s)).ok_or_else(|| {
                    anyhow!("{here}: orient = {}: expected one of ('upright', 'radial')", v.repr())
                })?,
            };
            let turn = num(&t, "turn", 0.0, any, "")?;
            let seed = int(&t, "seed", 1, 0, max)?;
            let sprites = t.get("sprites").map(|v| sprites(v, &here)).transpose()?;
            if sprites.is_none() {
                let extra: Vec<&str> = ["eyes", "mouth", "count", "scale", "orient", "turn", "seed"]
                    .into_iter()
                    .filter(|k| t.has(k))
                    .collect();
                if !extra.is_empty() {
                    bail!(
                        "{here}: {} are about the sprites round the rim: give `sprites` too",
                        mk_base::pyjson::sorted(extra)
                    );
                }
            }
            let face = if sprites.is_some() { face(&t)? } else { None };
            PortalKind::Plate { color, band, count, scale, orient, turn, seed, sprites, face }
        }
        _ => {
            let count = int(&t, "count", 4, 1, 8)?;
            let chroma = num(&t, "chroma", 5.0, |x| (0.0..=64.0).contains(&x), "in 0.0 .. 64.0")?;
            let turn = num(&t, "turn", 30.0, any, "")?;
            let tint = of("tint", "iris")?;
            let seed = int(&t, "seed", 1, 0, max)?;
            PortalKind::Lens { count, chroma, turn, tint, seed, bands: lens_bands(size, count, seed, turn) }
        }
    };
    let light = named(lightest, pal, &here)?;
    let shade = named(darkest, pal, &here)?;
    Ok(Some(Portal { size, light, shade, kind }))
}

fn face(t: &Table) -> Result<Option<Face>> {
    let what = t.what();
    let mouth = match t.get("mouth") {
        None => false,
        Some(Value::Boolean(b)) => *b,
        Some(v) => bail!("{what}: mouth = {}: true (a small doodled smile under the eyes) or false", v.repr()),
    };
    let none = toml::Table::new();
    let own = match t.get("eyes") {
        None | Some(Value::Boolean(false)) => None,
        Some(Value::Boolean(true)) => Some(&none),
        Some(Value::Table(e)) => Some(e),
        Some(v) => bail!("{what}: eyes = {}: true or a table {{size, wobble, look, seed, lane, times}}", v.repr()),
    };
    if own.is_none() && !mouth {
        return Ok(None);
    }
    let e = Table::new(own.unwrap_or(&none), format!("{what}: eyes"));
    e.only_sorted(&["size", "wobble", "look", "seed", "times", "lane", "min_db", "every"])?;
    let part = |v: Option<&Value>, name: &str, default: f64, lo: f64, hi: f64| {
        v.map_or(Ok(default), |v| table::number_in(v, format_args!("{what} eyes {name}"), lo, hi))
    };
    let seed = e.get("seed").map_or(Ok(1), |v| table::whole_in(v, format_args!("{what} eyes seed"), 0, i64::MAX))?;
    let wobble = match e.get("wobble") {
        Some(Value::Table(w)) => Some(w),
        _ => None,
    };
    if let Some(w) = wobble {
        Table::new(w, format!("{what}: eyes wobble")).only_sorted(&["amount", "hz", "damping"])?;
    }
    let of = |k: &str| wobble.and_then(|w| w.get(k));
    let amount = if wobble.is_some() { of("amount") } else { e.get("wobble") };
    let look = match e.get("look") {
        None => Gaze::Way("down"),
        Some(Value::String(s)) => match ["down", "viewer", "center"].into_iter().find(|w| w == s) {
            Some(w) => Gaze::Way(w),
            None => bail!(
                "{what}: eyes look {}: one of down, viewer, center, or [x, y] (frame fractions)",
                e.get("look").repr()
            ),
        },
        Some(v) => Gaze::At(table::vector::<2>(v, format_args!("{what} eyes look"))?),
    };
    let here = Table::new(e.tab(), format!("{what} eyes"));
    let (mut times, mut lane, mut min_db, mut every) = (None, None, None, 1);
    if ["times", "lane", "min_db", "every"].iter().any(|k| e.has(k)) {
        if e.has("times") == e.has("lane") {
            return Err(here.fail("give `times` (clip seconds) or `lane` (one of the [audio] hits file), one of them"));
        }
        if e.has("times") {
            let mut at = here.floats("times")?;
            if at.is_empty() {
                return Err(here.fail("times is a list of clip seconds"));
            }
            if e.has("min_db") || e.has("every") {
                return Err(here.fail("min_db and every pick from a lane; give the times you want"));
            }
            at.sort_by(f64::total_cmp);
            times = Some(at);
        } else {
            lane = here.str_opt("lane")?.filter(|l| !l.is_empty()).map(str::to_owned);
            if lane.is_none() {
                return Err(here.fail("`lane` names a lane of the [audio] hits file"));
            }
            min_db = here.f64_opt("min_db")?;
            every = here.int_in("every", 1, 1, i64::MAX)?;
        }
    }
    Ok(Some(Face {
        eyes: own.is_some(),
        mouth,
        size: part(e.get("size"), "size", 1.0, 0.1, 4.0)?,
        seed,
        amount: part(amount, "wobble amount", 1.0, 0.0, 10.0)?,
        hz: part(of("hz"), "wobble hz", 3.0, 0.3, 12.0)?,
        damping: part(of("damping"), "wobble damping", 0.15, 0.02, 0.9)?,
        look,
        times,
        lane,
        min_db,
        every,
    }))
}

fn sprites(v: &Value, what: &str) -> Result<Vec<Sprite>> {
    let one = std::slice::from_ref(v);
    let items = match v {
        Value::String(_) | Value::Table(_) => one,
        Value::Array(a) if !a.is_empty() => a,
        v => bail!("{what}: sprites = {}: expected slugs, files, globs or {{tag = ...}}, one or a list", v.repr()),
    };
    let sprite = |r: &Value| -> Option<Sprite> {
        if let Some(s) = r.as_str() {
            return (!s.trim().is_empty()).then(|| Sprite::Name(s.trim().to_owned()));
        }
        let t = r.as_table().filter(|t| t.len() == 1)?.get("tag")?;
        let tags = match t {
            Value::String(_) => std::slice::from_ref(t),
            t => t.as_array().filter(|a| !a.is_empty())?,
        };
        let tag: Option<Vec<String>> =
            tags.iter().map(|x| x.as_str().map(str::trim).filter(|x| !x.is_empty()).map(str::to_owned)).collect();
        Some(Sprite::Tag { tag: tag? })
    };
    items
        .iter()
        .map(|r| {
            sprite(r).ok_or_else(|| {
                anyhow!(
                    "{what}: sprite {}: a slug, a file, a glob or {{tag = \"...\"}} (or a list of tags)",
                    r.repr()
                )
            })
        })
        .collect()
}

/// Rings of uneven widths and gaps, some broken, each turning its own way.
fn lens_bands(size: f64, count: i64, seed: i64, turn: f64) -> Vec<LensBand> {
    let mut rnd = PyRandom::new(seed * 7919 + count);
    let n = count as usize;
    let widths: Vec<f64> = (0..n).map(|_| rnd.uniform(0.35, 1.6)).collect();
    let gaps: Vec<f64> = (1..n).map(|_| rnd.uniform(0.2, 0.45)).collect();
    let (all, between): (f64, f64) = (widths.iter().sum(), gaps.iter().sum());
    let unit = (size - 1.0) / (all + between * (all / n as f64));
    let mut out = Vec::with_capacity(n);
    let mut at = 1.0;
    for i in 0..n {
        let (a, b) = (at, at + widths[i] * unit);
        let k = rnd.weighted(&[0.3, 0.3, 0.25, 0.15]);
        let mut breaks: Vec<[f64; 2]> = (0..k).map(|_| [rnd.uniform(0.0, 360.0), rnd.uniform(12.0, 50.0)]).collect();
        breaks.sort_by(|a, b| a[0].total_cmp(&b[0]));
        out.push(LensBand {
            a,
            b,
            turn: turn * (1.0 + 0.35 * i as f64) * if i % 2 == 0 { 1.0 } else { -1.0 },
            phase: rnd.uniform(0.0, 360.0),
            breaks,
            zoom: rnd.uniform(0.45, 0.85),
            flip: rnd.choice(&[-1.0, 1.0]) * rnd.uniform(0.6, 1.4),
        });
        at = b + if i < n - 1 { gaps[i] * all / n as f64 * unit } else { 0.0 };
    }
    out[n - 1].b = size;
    out
}
