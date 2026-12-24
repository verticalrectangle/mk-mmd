//! A palette that breathes (docs/design.md: Lights and the look; Post): `[look] breathe` mixes the project's palette (mix
//! 0) with another one (mix 1) over clip seconds, so the world turns from one to the other and back.
//!
//! ```toml
//! [look.breathe]
//! palette = "rose-pine-dawn"          # the other palette (its slot names are the project's)
//! slots = { gold = "#e8a33a" }        # overrides of the other palette's slots (the project's [look.slots] are its own)
//! keys = [[0, 0], [12, 1], [24, 1], [29.6, 0]]   # [t, mix] or [t, mix, ease]: clip seconds, 0..1
//! ease = "smooth"                     # between keys: "smooth" (default), "linear" or "hold"
//! lights = { "*" = 0.6, sun = 3.0 }   # light strengths at mix 1, times their own (a number: every light)
//! ```
//!
//! The mix is held before the first key and after the last; a key's own ease (its third item) shapes the way from it to
//! the next. Slots the project's `[look.slots]` adds under names no palette has carry over to the other palette unchanged.
//!
//! The build drives every value it took from the palette between its two builds (colours mixed in a display-like space,
//! [`GAMMA`], numbers linearly); post resolves every colour with both palettes and mixes the two by the frame's mix
//! ([`Pair`]: colours as display-space floats mix in sRGB, as `"a:b:t"` mixes do). Grade A.

use crate::maths::fnmatch;
use anyhow::{Result, bail};
use mk_base::np;
use mk_base::palette::{self, PALETTES, Palette};
use mk_base::pyjson::{self, Repr};
use mk_base::table::{Table, number};
use serde::{Serialize, Serializer};
use std::borrow::Cow;
use toml::Value;

pub const KEYS: [&str; 5] = ["palette", "slots", "keys", "ease", "lights"];
pub const EASES: [&str; 3] = ["smooth", "linear", "hold"];
/// The build mixes colours as c ** (1 / GAMMA), close to sRGB's curve.
pub const GAMMA: f64 = 2.2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Ease {
    Smooth,
    Linear,
    /// its own value until the next key
    Hold,
}

fn ease_of(v: &Value) -> Option<Ease> {
    match v.as_str()? {
        "smooth" => Some(Ease::Smooth),
        "linear" => Some(Ease::Linear),
        "hold" => Some(Ease::Hold),
        _ => None,
    }
}

fn as_map<S: Serializer>(rows: &[(String, String)], s: S) -> Result<S::Ok, S::Error> {
    s.collect_map(rows.iter().map(|(k, v)| (k, v)))
}

/// `[look] breathe`, checked and filled in.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Spec {
    pub palette: String,
    #[serde(serialize_with = "as_map")]
    pub slots: Vec<(String, String)>,
    /// clip second, mix, the ease to the next key
    pub keys: Vec<(f64, f64, Ease)>,
    pub ease: Ease,
    /// name pattern, factor at mix 1
    pub lights: Vec<(String, f64)>,
}

fn is_hex(s: &str) -> bool {
    s.strip_prefix('#').is_some_and(|h| h.len() == 6 && h.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// The table of `[look] breathe`, or `None` when the project does not breathe. `what` names it in messages.
pub fn spec(look: Option<&toml::Table>, what: &str) -> Result<Option<Spec>> {
    let v = match look.and_then(|l| l.get("breathe")) {
        None | Some(Value::Boolean(false)) => return Ok(None),
        Some(Value::Table(t)) => t,
        Some(_) => bail!("{what} is a table {{palette, keys, ease, slots, lights}}"),
    };
    let mut bad: Vec<&str> = v.keys().map(String::as_str).filter(|k| !KEYS.contains(k)).collect();
    if !bad.is_empty() {
        bad.sort_unstable();
        let many = if bad.len() > 1 { "s" } else { "" };
        bail!("{what}: unknown key{many} {} (known: {})", bad.join(", "), KEYS.join(", "));
    }
    let name = match v.get("palette").and_then(Value::as_str) {
        Some(n) if PALETTES.iter().any(|p| p.0 == n) => n.to_string(),
        _ => {
            let mut all: Vec<&str> = PALETTES.iter().map(|p| p.0).collect();
            all.sort_unstable();
            bail!("{what}: palette = {}: one of {}", v.get("palette").repr(), all.join(", "));
        }
    };
    let slots = match v.get("slots") {
        None => Vec::new(),
        Some(Value::Table(t)) => t
            .iter()
            .map(|(k, c)| match c.as_str() {
                Some(c) if is_hex(c) => Ok((k.clone(), c.to_string())),
                _ => bail!("{what}: slots.{k} = {}: expected \"#rrggbb\"", c.repr()),
            })
            .collect::<Result<_>>()?,
        Some(_) => bail!("{what}: slots is a table {{slot = \"#rrggbb\"}}"),
    };
    let one_of = || EASES.join(", ");
    let ease = match v.get("ease") {
        None => Ease::Smooth,
        Some(e) => match ease_of(e) {
            Some(e) => e,
            None => bail!("{what}: ease = {}: one of {}", e.repr(), one_of()),
        },
    };
    let rows = match v.get("keys") {
        Some(Value::Array(a)) if !a.is_empty() => a,
        _ => bail!("{what}: keys = [[t, mix], ...] (clip seconds, mix 0..1) is required"),
    };
    let mut keys: Vec<(f64, f64, Ease)> = Vec::with_capacity(rows.len());
    for (i, row) in rows.iter().enumerate() {
        let kw = format!("{what}: keys[{i}]");
        let k = match row.as_array() {
            Some(k) if k.len() == 2 || k.len() == 3 => k,
            _ => bail!("{kw} = {}: expected [t, mix] or [t, mix, ease]", row.repr()),
        };
        let (t, m) = (number(&k[0], format_args!("{kw} t"))?, number(&k[1], format_args!("{kw} mix"))?);
        if !(0.0..=1.0).contains(&m) {
            bail!("{kw}: mix = {}: expected 0..1 (0 the project's palette, 1 {name})", m.repr());
        }
        let e = match k.get(2) {
            None => ease,
            Some(e) => match ease_of(e) {
                Some(e) => e,
                None => bail!("{kw}: ease = {}: one of {}", e.repr(), one_of()),
            },
        };
        if let Some(last) = keys.last().filter(|l| t < l.0) {
            bail!(
                "{kw}: t = {} comes before the key before it ({}): keys are in time order",
                t.repr(),
                last.0.repr()
            );
        }
        keys.push((t, m, e));
    }
    let lights = match v.get("lights") {
        None => vec![("*".to_string(), 1.0)],
        Some(Value::Table(t)) => {
            let one = |(p, f): (&String, &Value)| Ok((p.clone(), number(f, format_args!("{what}: lights.{p}"))?));
            t.iter().map(one).collect::<Result<_>>()?
        }
        Some(v) => vec![("*".to_string(), number(v, format_args!("{what}: lights"))?)],
    };
    if let Some((p, f)) = lights.iter().find(|l| l.1 < 0.0) {
        bail!("{what}: lights.{p} = {}: a factor is 0 or more", f.repr());
    }
    Ok(Some(Spec { palette: name, slots, keys, ease, lights }))
}

fn slots_of(look: Option<&toml::Table>) -> Vec<(&str, &str)> {
    let slots = look.and_then(|l| l.get("slots")).and_then(Value::as_table);
    slots.into_iter().flatten().filter_map(|(k, v)| Some((k.as_str(), v.as_str()?))).collect()
}

/// The project's palette, and the other one when it breathes. The project's `[look.slots]` that name a slot of the other
/// palette are the project's palette's own; those under names no palette has carry over.
pub fn palettes(look: Option<&toml::Table>, what: &str) -> Result<(Palette, Option<Palette>)> {
    let name = look.map_or(Ok(palette::DEFAULT), |l| Table::new(l, "[look]").str("palette", palette::DEFAULT))?;
    let own = slots_of(look);
    let a = palette::get(name, own.iter().copied())?;
    let Some(sp) = spec(look, what)? else { return Ok((a, None)) };
    let base = palette::get(&sp.palette, [])?;
    let own: Vec<(&str, &str)> = own.into_iter().filter(|(k, _)| base.get(k).is_none()).collect();
    let known = |k: &str| base.get(k).is_some() || own.iter().any(|o| o.0 == k);
    let mut missing: Vec<&str> = sp.slots.iter().map(|s| s.0.as_str()).filter(|k| !known(k)).collect();
    if !missing.is_empty() {
        missing.sort_unstable();
        let mut have: Vec<&str> = base.slots().map(|s| s.0).collect();
        have.sort_unstable();
        bail!("{what}: slots {}: not slots of {} ({})", missing.join(", "), sp.palette, have.join(", "));
    }
    let mut b = base.clone();
    own.into_iter().for_each(|(k, c)| b.set(k, c));
    sp.slots.iter().for_each(|(k, c)| b.set(k, c));
    Ok((a, Some(b)))
}

/// The mix (0: the project's palette, 1 the other) at clip second `t`: held outside the keys, each key's ease from it to
/// the next. Two keys at one time are a jump: from that time on the later one counts.
pub fn mix_at(sp: &Spec, t: f64) -> f64 {
    let keys = &sp.keys;
    match keys.partition_point(|k| k.0 <= t) {
        0 => keys[0].1,
        i if i == keys.len() => keys[i - 1].1,
        i => {
            let ((t0, m0, ease), (t1, m1, _)) = (keys[i - 1], keys[i]);
            let u = (t - t0) / (t1 - t0);
            let w = match ease {
                Ease::Hold => 0.0,
                Ease::Linear => u,
                Ease::Smooth => u * u * (3.0 - 2.0 * u),
            };
            m0 + (m1 - m0) * w
        }
    }
}

/// The mix on frame `frame` (clip second (frame - frame0) / fps).
pub fn frame_mix(sp: &Spec, fps: f64, frame0: f64, frame: f64) -> f64 {
    mix_at(sp, (frame - frame0) / fps)
}

/// The palette `m` of the way from `a` to `b`, each slot mixed in sRGB as `"a:b:t"` mixes are.
pub fn mixed(a: &Palette, b: &Palette, m: f64) -> Result<Palette> {
    let mut out = a.clone();
    for (k, x) in a.slots() {
        if let Some(y) = b.get(k) {
            out.set(k, &palette::mix(x, y, m)?);
        }
    }
    Ok(out)
}

/// A light's strength factor at mix 1: the first pattern that matches its object's name, else 1.
pub fn light_factor(sp: &Spec, name: &str) -> f64 {
    sp.lights.iter().find(|(p, _)| fnmatch(name, p)).map_or(1.0, |l| l.1)
}

// ------------------------------------------------------------------------------------------- the build's driver maths
/// Python's `f"{v:.9g}"`.
fn g9(v: f64) -> String {
    let e = format!("{v:.8e}");
    let Some((digits, exp)) = e.split_once('e') else { return pyjson::g(v) };
    let trim = |s: &str| if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s.into() };
    match exp.parse::<i32>().unwrap() {
        x if (-4..9).contains(&x) => trim(&format!("{v:.*}", (8 - x) as usize)),
        x => format!("{}e{}{:02}", trim(digits), if x < 0 { '-' } else { '+' }, x.abs()),
    }
}

fn lifted(c: f64) -> f64 {
    c.max(0.0).powf(1.0 / GAMMA)
}

/// A driver expression for one linear colour channel that is `a` at mix 0 and `b` at mix 1, mixed as c ** (1 / GAMMA):
/// close to how `"a:b:t"` mixes in sRGB. `var` is the mix's name in it.
pub fn colour_expr(a: f64, b: f64, var: &str) -> String {
    format!("pow(lerp({}, {}, {var}), {})", g9(lifted(a)), g9(lifted(b)), g9(GAMMA))
}

/// A driver expression for a number that is `a` at mix 0 and `b` at mix 1, mixed linearly.
pub fn number_expr(a: f64, b: f64, var: &str) -> String {
    format!("lerp({}, {}, {var})", g9(a), g9(b))
}

/// A driver expression for a light's strength that is `a` at mix 0, `b` at mix 1, times its `lights` factor `k` by the mix;
/// none when it stays as it is.
pub fn light_expr(a: f64, b: f64, k: f64, var: &str) -> Option<String> {
    let moves = (a - b).abs() > 1e-7;
    let own = if moves { number_expr(a, b, var) } else { g9(a) };
    if k == 1.0 { moves.then_some(own) } else { Some(format!("{own} * lerp(1, {}, {var})", g9(k))) }
}

/// The expression of a light's strength that already has a driver (`expr`), times its factor by the mix.
pub fn light_driven(expr: &str, k: f64, var: &str) -> String {
    format!("({expr}) * lerp(1, {}, {var})", g9(k))
}

/// The strengths to key, frame by frame, of a light whose strength is keyed in both looks: `a` and `b` its values in each,
/// `mixes` the mix; none when it stays as it is.
pub fn light_keys(a: &[f64], b: &[f64], k: f64, mixes: &[f64]) -> Option<Vec<f64>> {
    if k == 1.0 && a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 1e-6 + 1e-5 * b.abs()) {
        return None;
    }
    let at = |((a, b), m): ((&f64, &f64), &f64)| (a + (b - a) * m) * (1.0 + (k - 1.0) * m);
    Some(a.iter().zip(b).zip(mixes).map(at).collect())
}

/// What [`colour_expr`] evaluates to at mix `m`.
pub fn colour_at(a: f64, b: f64, m: f64) -> f64 {
    let (a, b) = (lifted(a), lifted(b));
    (a + (b - a) * m).powf(GAMMA)
}

// ---------------------------------------------------------------------------------------------- post: two resolutions
type Json = serde_json::Value;

/// A step into a thing: a table's key or a list's place.
#[derive(Clone, Debug)]
enum Step {
    Key(String),
    At(usize),
}

enum Diff {
    Number(f64, f64),
    Colour(String, String),
}

/// The same thing resolved with each palette (`a` with the project's, `b` with the other: a checked `[[fx]]` entry, a plan,
/// a list of colours): [`Pair::at`] is `a` with every number that differs mixed toward `b`'s, and every `"#rrggbb"` that
/// differs mixed in sRGB. Colours as display-space floats so mix in sRGB, as `"a:b:t"` mixes do. Two that differ otherwise
/// (a string, a flag, a key, a length, a whole number) are an error naming the place: the thing is not the same thing in
/// both.
pub struct Pair {
    pub a: Json,
    pub b: Json,
    diffs: Vec<(Vec<Step>, Diff)>,
}

impl Pair {
    pub fn new(a: Json, b: Json, what: &str) -> Result<Self> {
        let mut diffs = Vec::new();
        walk(&a, &b, &mut Vec::new(), what, &mut diffs)?;
        Ok(Pair { a, b, diffs })
    }

    /// Whether the two are the same.
    pub fn is_static(&self) -> bool {
        self.diffs.is_empty()
    }

    /// `a` at mix `m` (0: `a` itself, 1: `b` itself).
    pub fn at(&self, m: f64) -> Result<Cow<'_, Json>> {
        if self.is_static() || m <= 0.0 {
            return Ok(Cow::Borrowed(&self.a));
        }
        if m >= 1.0 {
            return Ok(Cow::Borrowed(&self.b));
        }
        let mut out = self.a.clone();
        for (path, d) in &self.diffs {
            let place = path.iter().fold(&mut out, |v, s| match s {
                Step::Key(k) => &mut v[k.as_str()],
                Step::At(i) => &mut v[*i],
            });
            *place = match d {
                Diff::Number(a, b) => (a + (b - a) * m).into(),
                Diff::Colour(a, b) => palette::mix(a, b, m)?.into(),
            };
        }
        Ok(Cow::Owned(out))
    }
}

fn place(what: &str, path: &[Step]) -> String {
    path.iter().fold(what.to_string(), |s, p| match p {
        Step::Key(k) => format!("{s}[{}]", k.repr()),
        Step::At(i) => format!("{s}[{i}]"),
    })
}

fn walk(a: &Json, b: &Json, path: &mut Vec<Step>, what: &str, diffs: &mut Vec<(Vec<Step>, Diff)>) -> Result<()> {
    match (a, b) {
        (Json::Object(x), Json::Object(y)) => {
            if x.len() != y.len() || x.keys().any(|k| !y.contains_key(k)) {
                let odd = x.keys().filter(|k| !y.contains_key(*k)).chain(y.keys().filter(|k| !x.contains_key(*k)));
                bail!("{}: keys {} only in one palette's", place(what, path), pyjson::sorted(odd));
            }
            for (k, v) in x {
                path.push(Step::Key(k.clone()));
                walk(v, &y[k], path, what, diffs)?;
                path.pop();
            }
        }
        (Json::Array(x), Json::Array(y)) => {
            if x.len() != y.len() {
                bail!("{}: {} items with one palette, {} with the other", place(what, path), x.len(), y.len());
            }
            for (i, (v, w)) in x.iter().zip(y).enumerate() {
                path.push(Step::At(i));
                walk(v, w, path, what, diffs)?;
                path.pop();
            }
        }
        (Json::Number(x), Json::Number(y)) => {
            let (u, v) = (x.as_f64().unwrap_or(f64::NAN), y.as_f64().unwrap_or(f64::NAN));
            if u == v {
                return Ok(());
            }
            if !x.is_f64() && !y.is_f64() {
                bail!(
                    "{}: {x} with one palette, {y} with the other: a whole number cannot be mixed",
                    place(what, path)
                );
            }
            diffs.push((path.clone(), Diff::Number(u, v)));
        }
        (Json::String(x), Json::String(y)) if x != y && is_hex(x) && is_hex(y) => {
            diffs.push((path.clone(), Diff::Colour(x.clone(), y.clone())));
        }
        (a, b) if a == b => {}
        (a, b) => bail!(
            "{}: {} with one palette, {} with the other: only numbers and colours can breathe",
            place(what, path),
            a.repr(),
            b.repr()
        ),
    }
    Ok(())
}

/// The mix as it is said in a report: three decimals.
pub fn shown(m: f64) -> f64 {
    np::py_round(m, 3)
}
