//! Checking a `[[fx]]` table: the readers every kind's check is written with, their errors in the words a person reads
//! (mk.toml's own values as they were written there).
//!
//! An entry is checked as a map of JSON values: the kind's defaults under what the entry says, each key replaced by its
//! checked value. The typed entry a frame is planned from is read off that map once (`Fx`), a breathing palette mixes
//! two such maps, and mkr-post's own effects take theirs from it.

use std::ops::{Deref, DerefMut};

use anyhow::{Result, anyhow, bail};
use mk_base::colour;
use mk_base::np::py_round;
use mk_base::palette::Palette;
use mk_base::pyjson::{self, Repr};
use serde_json::{Map as JsonMap, Value, json};

pub type Map = JsonMap<String, Value>;

/// What a number may be.
#[derive(Clone, Copy, Debug)]
pub enum Lim {
    Any,
    Ge(f64),
    In(f64, f64),
}
pub use Lim::{Any, Ge, In};

impl Lim {
    fn holds(self, v: f64) -> bool {
        match self {
            Any => true,
            Ge(lo) => v >= lo,
            In(lo, hi) => v >= lo && v <= hi,
        }
    }

    fn words(self) -> String {
        match self {
            Any => String::new(),
            Ge(lo) => format!("at least {}", pyjson::g(lo)),
            In(lo, hi) => format!("{}..{}", pyjson::g(lo), pyjson::g(hi)),
        }
    }
}

/// A number and not a truth value.
pub fn is_num(v: &Value) -> bool {
    v.is_number()
}

pub fn num(v: &Value, what: &str, lim: Lim) -> Result<f64> {
    let x = v.as_f64().ok_or_else(|| anyhow!("{what} = {}: expected a number", v.repr()))?;
    if !lim.holds(x) {
        bail!("{what} = {}: expected {}", v.repr(), lim.words());
    }
    Ok(x)
}

pub fn whole(v: &Value, what: &str, lim: Lim) -> Result<i64> {
    let x = v.as_f64().filter(|x| x.trunc() == *x);
    let x = x.ok_or_else(|| anyhow!("{what} = {}: expected a whole number", v.repr()))?;
    if !lim.holds(x) {
        bail!("{what} = {}: expected {}", v.repr(), lim.words());
    }
    Ok(v.as_i64().unwrap_or(x as i64))
}

/// `[x, y]`.
pub fn pair(v: &Value, what: &str) -> Result<[f64; 2]> {
    match v.as_array().map(Vec::as_slice) {
        Some([x, y]) => Ok([num(x, what, Any)?, num(y, what, Any)?]),
        _ => bail!("{what} = {}: expected [x, y]", v.repr()),
    }
}

/// A number (held) or `[[t, v], ...]` clip seconds, linear between the keys and held outside them.
pub fn keys(v: &Value, what: &str) -> Result<Vec<[f64; 2]>> {
    let Some(list) = v.as_array() else {
        return Ok(vec![[0.0, num(v, what, Any)?]]);
    };
    if list.is_empty() || !list.iter().all(|k| k.as_array().is_some_and(|k| k.len() == 2)) {
        bail!("{what}: expected a number or [[t, value], ...]");
    }
    let mut out = list.iter().map(|k| Ok([num(&k[0], what, Any)?, num(&k[1], what, Any)?])).collect::<Result<Vec<_>>>()?;
    out.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if out.windows(2).any(|w| w[0][0] == w[1][0]) {
        bail!("{what}: two keys at the same second");
    }
    Ok(out)
}

/// `[x, y]` of the frame (0, 0 its top left), or `{point = expr}`, a point of the scene seen through the cut's camera.
pub fn center(v: &Value, what: &str) -> Result<Value> {
    let Some(d) = v.as_object() else {
        return Ok(json!({"mode": "frame", "at": pair(v, what)?}));
    };
    match d.get("point").and_then(Value::as_str) {
        Some(e) if d.len() == 1 && !e.trim().is_empty() => Ok(json!({"mode": "point", "expr": e})),
        _ => bail!("{what} = {}: expected {{point = \"<expression>\"}} or [x, y]", v.repr()),
    }
}

/// `[x0, y0, x1, y1]`, a part of a clip's frame in fractions of it.
pub fn part(v: &Value, what: &str) -> Result<[f64; 4]> {
    let Some([a, b, c, d]) = v.as_array().map(Vec::as_slice) else {
        bail!("{what} = {}: expected [x0, y0, x1, y1] (fractions of the clip's frame, 0, 0 its top left)", v.repr());
    };
    let lim = In(0.0, 1.0);
    let r = [num(a, what, lim)?, num(b, what, lim)?, num(c, what, lim)?, num(d, what, lim)?];
    if r[2] <= r[0] || r[3] <= r[1] {
        bail!("{what} = {}: x1 must be right of x0 and y1 below y0", json!(r).repr());
    }
    Ok(r)
}

pub fn colour(v: &Value, pal: &Palette, what: &str) -> Result<[f64; 3]> {
    let got = match (v, pyjson::to_toml(v)) {
        (Value::String(s), _) => colour::resolve_name(s, pal),
        (_, Some(t)) => colour::resolve_colour(&t, pal),
        _ => Err(anyhow!("colour {}: expected a palette slot, '#hex', 'a:b:t' or [r, g, b]", v.repr())),
    };
    Ok(got.map_err(|e| anyhow!("{what}: {e}"))?.map(|c| py_round(c, 6)))
}

/// Whether `v` is one colour (a name or three numbers), not a list of them.
pub fn one_colour(v: &Value) -> bool {
    v.is_string() || v.as_array().is_some_and(|a| a.len() == 3 && a.iter().all(is_num))
}

/// A colour or a list of them.
pub fn colours(v: &Value, pal: &Palette, what: &str) -> Result<Vec<Value>> {
    listed(v, "a colour", what)?.into_iter().map(|c| Ok(json!(colour(c, pal, what)?))).collect()
}

/// A collage's fills: a colour, "picture" (None: the figure as the frame shows it) or "silkscreen", or a list of them.
pub fn fills(v: &Value, pal: &Palette, what: &str) -> Result<Vec<Value>> {
    listed(v, "a colour, \"picture\" or \"silkscreen\"", what)?
        .into_iter()
        .map(|c| match c.as_str() {
            Some("picture") => Ok(Value::Null),
            Some("silkscreen") => Ok(c.clone()),
            _ => Ok(json!(colour(c, pal, what)?)),
        })
        .collect()
}

fn listed<'v>(v: &'v Value, kinds: &str, what: &str) -> Result<Vec<&'v Value>> {
    match v.as_array() {
        _ if one_colour(v) => Ok(vec![v]),
        Some(a) if !a.is_empty() => Ok(a.iter().collect()),
        _ => bail!("{what} = {}: expected {kinds}, or a list of them", v.repr()),
    }
}

/// A list of names, or one: every one of them more than blank.
pub fn names(v: &Value) -> Option<Vec<String>> {
    let one = std::slice::from_ref(v);
    let list = if v.is_string() { one } else { v.as_array()? };
    let out = list.iter().map(|p| p.as_str().filter(|p| !p.trim().is_empty()).map(str::to_owned)).collect::<Option<Vec<_>>>()?;
    (!out.is_empty()).then_some(out)
}

/// The keys of `m` that `known` lacks, sorted, as Python writes the list; None when there are none.
pub fn extra(m: &Map, known: &[&str]) -> Option<String> {
    let bad: Vec<&str> = m.keys().map(String::as_str).filter(|k| !known.contains(k)).collect();
    (!bad.is_empty()).then(|| pyjson::sorted(bad))
}

/// `defaults` under `over`.
pub fn over(defaults: Value, over: &Map) -> Map {
    let Value::Object(mut out) = defaults else { return over.clone() };
    out.extend(over.iter().map(|(k, v)| (k.clone(), v.clone())));
    out
}

/// Two tables of defaults as one.
pub fn joined(a: Value, b: Value) -> Value {
    b.as_object().map_or(a.clone(), |b| over(a, b).into())
}

pub fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// A table being checked: each reader replaces a key by its checked value.
pub struct Table<'a> {
    pub out: Map,
    pub pal: &'a Palette,
    /// The words that name it in a message: `fx 3 (lens)`.
    pub what: String,
}

impl<'a> Table<'a> {
    /// A table within this one: `v` over its `defaults`.
    pub fn sub(&self, name: &str, defaults: Value, v: &Map) -> Table<'a> {
        Table { out: over(defaults, v), pal: self.pal, what: format!("{} {name}", self.what) }
    }

    pub fn fail(&self, msg: impl std::fmt::Display) -> anyhow::Error {
        anyhow!("{}: {msg}", self.what)
    }

    pub fn at(&self, key: &str) -> String {
        format!("{} {key}", self.what)
    }

    pub fn get(&self, key: &str) -> &Value {
        self.out.get(key).unwrap_or(&Value::Null)
    }

    pub fn is_none(&self, key: &str) -> bool {
        self.get(key).is_null()
    }

    pub fn repr(&self, key: &str) -> String {
        self.get(key).repr()
    }

    pub fn str(&self, key: &str) -> &str {
        self.get(key).as_str().unwrap_or_default()
    }

    pub fn set(&mut self, key: &str, v: impl Into<Value>) {
        self.out.insert(key.to_owned(), v.into());
    }

    pub fn num(&mut self, key: &str, lim: Lim) -> Result<f64> {
        let v = num(self.get(key), &self.at(key), lim)?;
        self.set(key, v);
        Ok(v)
    }

    pub fn nums(&mut self, keys: &[(&str, Lim)]) -> Result<()> {
        keys.iter().try_for_each(|&(k, lim)| self.num(k, lim).map(drop))
    }

    /// A number, or none.
    pub fn num_opt(&mut self, key: &str, lim: Lim) -> Result<()> {
        if self.is_none(key) { self.set(key, Value::Null); Ok(()) } else { self.num(key, lim).map(drop) }
    }

    pub fn int(&mut self, key: &str, lim: Lim) -> Result<i64> {
        let v = whole(self.get(key), &self.at(key), lim)?;
        self.set(key, v);
        Ok(v)
    }

    pub fn seed(&mut self) -> Result<()> {
        self.int("seed", Ge(0.0)).map(drop)
    }

    pub fn pair(&mut self, key: &str) -> Result<[f64; 2]> {
        let v = pair(self.get(key), &self.at(key))?;
        self.set(key, json!(v));
        Ok(v)
    }

    pub fn keys(&mut self, key: &str) -> Result<Vec<[f64; 2]>> {
        let v = keys(self.get(key), &self.at(key))?;
        self.set(key, json!(v));
        Ok(v)
    }

    pub fn center(&mut self, key: &str) -> Result<()> {
        let v = center(self.get(key), &self.at(key))?;
        self.set(key, v);
        Ok(())
    }

    pub fn colour(&mut self, key: &str) -> Result<()> {
        let v = colour(self.get(key), self.pal, &self.at(key))?;
        self.set(key, json!(v));
        Ok(())
    }

    pub fn colour_opt(&mut self, key: &str) -> Result<()> {
        if self.is_none(key) { self.set(key, Value::Null); Ok(()) } else { self.colour(key) }
    }

    pub fn colours(&mut self, key: &str) -> Result<usize> {
        let v = colours(self.get(key), self.pal, &self.at(key))?;
        let n = v.len();
        self.set(key, v);
        Ok(n)
    }

    pub fn one_of(&self, key: &str, known: &[&str]) -> Result<()> {
        if self.get(key).as_str().is_some_and(|v| known.contains(&v)) {
            return Ok(());
        }
        Err(self.fail(format_args!("{key} {} is none of {}", self.repr(key), known.join(", "))))
    }

    /// `key`, true or false; `tail` follows the error's "is true or false".
    pub fn flag(&self, key: &str, tail: &str) -> Result<bool> {
        self.get(key).as_bool().ok_or_else(|| self.fail(format_args!("{key} is true or false{tail}")))
    }

    /// `key`, true or false, the error naming what it is.
    pub fn yes(&self, key: &str) -> Result<bool> {
        self.get(key).as_bool().ok_or_else(|| self.fail(format_args!("{key} = {}: true or false", self.repr(key))))
    }
}

/// An entry being checked: `out` begins as the kind's defaults under the entry (`spec`).
pub struct Chk<'a> {
    pub t: Table<'a>,
    pub spec: &'a Map,
    pub kind: &'static str,
}

impl<'a> Deref for Chk<'a> {
    type Target = Table<'a>;
    fn deref(&self) -> &Table<'a> {
        &self.t
    }
}

impl DerefMut for Chk<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.t
    }
}

impl Chk<'_> {
    pub fn given(&self, key: &str) -> bool {
        self.spec.contains_key(key)
    }

    /// The figure's `objects`: patterns, a list or one.
    pub fn objects(&mut self, expected: &str) -> Result<()> {
        let v = self.spec.get("objects").unwrap_or(&Value::Null);
        let got = names(v).ok_or_else(|| self.fail(format_args!("objects = {}: {expected}", v.repr())))?;
        self.set("objects", got);
        Ok(())
    }

    /// The hits an effect fires or steps on: `times` (clip seconds) or a `lane` of the [audio] hits file, picked when the
    /// frames are planned. Where they are not `required` an entry may give neither: `times` is then empty.
    pub fn hits(&mut self, required: bool) -> Result<()> {
        let (times, lane) = (self.given("times"), self.given("lane"));
        let picks = self.given("min_db") || self.given("every");
        if !required && !times && !lane {
            if picks {
                return Err(self.fail("min_db and every pick from a lane: give the `lane`"));
            }
            self.set("times", json!([]));
            return Ok(());
        }
        if times == lane {
            return Err(self.fail("give `times` (clip seconds) or `lane` (one of the [audio] hits file), one of them"));
        }
        if times {
            let Some(t) = self.spec["times"].as_array().filter(|t| !t.is_empty()) else {
                return Err(self.fail("times is a list of clip seconds"));
            };
            if picks {
                return Err(self.fail("min_db and every pick from a lane; give the times you want"));
            }
            let what = self.at("times");
            let mut t = t.iter().map(|x| num(x, &what, Any)).collect::<Result<Vec<_>>>()?;
            t.sort_by(f64::total_cmp);
            self.set("times", json!(t));
            return Ok(());
        }
        let c = super::lanes::choice(&self.out, &self.what)?;
        self.set("lane", c.lane);
        self.set("min_db", c.min_db.map_or(Value::Null, Value::from));
        self.set("every", c.every);
        Ok(())
    }

    /// `mask` (inside the figure or outside it) and the `objects` of its figure: both or neither. `also`: another key
    /// reads the figure.
    pub fn mask(&mut self, also: bool) -> Result<()> {
        if !self.is_none("mask") {
            self.one_of("mask", super::MASKS)?;
        }
        let need = !self.is_none("mask") || also;
        if need != self.given("objects") {
            return Err(self.fail("a `mask` (figure: inside the figure, ground: outside it) needs the figure's `objects`, \
                                  and `objects` is only the figure of a mask (or of a mosh's `clear = \"figure\"`): give \
                                  both or neither"));
        }
        if need { self.objects(PATTERNS) } else { Ok(()) }
    }
}

/// What `objects` are, in most messages.
pub const PATTERNS: &str = "expected object patterns (`name*`, `@collection`, `prop:key`), a list or one";
