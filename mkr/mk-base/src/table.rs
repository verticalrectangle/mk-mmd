//! Reading the tables of `mk.toml`: typed values with defaults, checked, and errors that say where and what.
//!
//! A [`Table`] is a `toml` table and the words that name it in a message (`fx 3 (lens)`, `[[text]] title`). Every reader
//! takes a key, and its error reads as the frame effects' and most other modules' did:
//!
//! ```text
//! fx 3 (lens) shadow = 'x': expected a number          f64, vec3, floats
//! fx 3 (lens) shadow = 2: expected 0..1                f64_in (also "at least 0", "at most 1")
//! fx 3 (lens): blend 'x' is none of over, screen       choice
//! fx 3 (lens): needs `center`                          need, f64_req, str_req
//! fx 3 (lens): unknown keys ['colr'] (known: a, b)     only
//! ```
//!
//! A module whose message was worded differently writes it with [`Table::fail`] or [`Table::bad`].

use crate::pyjson::{self, Repr};
use anyhow::{Result, anyhow, bail};
use glam::{DVec2, DVec3};
use std::borrow::Cow;
use toml::Value;

/// A table and its name in messages.
#[derive(Clone, Debug)]
pub struct Table<'a> {
    tab: &'a toml::Table,
    what: Cow<'a, str>,
}

impl<'a> Table<'a> {
    pub fn new(tab: &'a toml::Table, what: impl Into<Cow<'a, str>>) -> Self {
        Table { tab, what: what.into() }
    }

    /// `v` as a table: `{what} = {v}: expected a table` when it is not one.
    pub fn of(v: &'a Value, what: impl Into<Cow<'a, str>>) -> Result<Self> {
        let what = what.into();
        match v {
            Value::Table(tab) => Ok(Table { tab, what }),
            v => bail!("{what} = {}: expected a table", v.repr()),
        }
    }

    /// The same table under another name in messages.
    pub fn named(&self, what: impl Into<Cow<'a, str>>) -> Self {
        Table { tab: self.tab, what: what.into() }
    }

    pub fn tab(&self) -> &'a toml::Table {
        self.tab
    }

    pub fn what(&self) -> &str {
        &self.what
    }

    // ------------------------------------------------------------------------------------------------ errors
    /// `{what}: {msg}`
    pub fn fail(&self, msg: impl std::fmt::Display) -> anyhow::Error {
        anyhow!("{}: {msg}", self.what)
    }

    /// `{what} {key} = {value}: {msg}` (`None` for a key that is not there)
    pub fn bad(&self, key: &str, msg: impl std::fmt::Display) -> anyhow::Error {
        anyhow!("{} {key} = {}: {msg}", self.what, self.tab.get(key).repr())
    }

    fn at<'b>(&'b self, key: &'b str) -> Name<'b> {
        Name { what: &self.what, key }
    }

    // ------------------------------------------------------------------------------------------------ keys
    /// Refuses a key that is not in `known` (the message lists them in the order given).
    pub fn only(&self, known: &[&str]) -> Result<()> {
        self.unknown(known, || known.join(", "))
    }

    /// As [`Table::only`], the known keys printed as Python prints a sorted list.
    pub fn only_sorted(&self, known: &[&str]) -> Result<()> {
        self.unknown(known, || pyjson::sorted(known))
    }

    fn unknown(&self, known: &[&str], list: impl FnOnce() -> String) -> Result<()> {
        if self.tab.keys().all(|k| known.contains(&k.as_str())) {
            return Ok(());
        }
        let extra = pyjson::sorted(self.tab.keys().filter(|k| !known.contains(&k.as_str())));
        Err(self.fail(format_args!("unknown keys {extra} (known: {})", list())))
    }

    pub fn has(&self, key: &str) -> bool {
        self.tab.contains_key(key)
    }

    pub fn get(&self, key: &str) -> Option<&'a Value> {
        self.tab.get(key)
    }

    /// The value of a key that has to be there.
    pub fn need(&self, key: &str) -> Result<&'a Value> {
        self.tab.get(key).ok_or_else(|| self.fail(format_args!("needs `{key}`")))
    }

    // ------------------------------------------------------------------------------------------------ numbers
    pub fn f64(&self, key: &str, default: f64) -> Result<f64> {
        Ok(self.f64_opt(key)?.unwrap_or(default))
    }

    pub fn f64_opt(&self, key: &str) -> Result<Option<f64>> {
        self.tab.get(key).map(|v| number(v, self.at(key))).transpose()
    }

    pub fn f64_req(&self, key: &str) -> Result<f64> {
        number(self.need(key)?, self.at(key))
    }

    /// A number in `lo..=hi`; an infinite bound is no bound. The default is not checked.
    pub fn f64_in(&self, key: &str, default: f64, lo: f64, hi: f64) -> Result<f64> {
        self.tab.get(key).map_or(Ok(default), |v| number_in(v, self.at(key), lo, hi))
    }

    /// A whole number (`3` or `3.0`).
    pub fn int(&self, key: &str, default: i64) -> Result<i64> {
        self.tab.get(key).map_or(Ok(default), |v| whole(v, self.at(key)))
    }

    /// A whole number in `lo..=hi`; `i64::MIN` and `i64::MAX` are no bounds.
    pub fn int_in(&self, key: &str, default: i64, lo: i64, hi: i64) -> Result<i64> {
        self.tab.get(key).map_or(Ok(default), |v| whole_in(v, self.at(key), lo, hi))
    }

    pub fn bool(&self, key: &str, default: bool) -> Result<bool> {
        match self.tab.get(key) {
            None => Ok(default),
            Some(Value::Boolean(b)) => Ok(*b),
            Some(_) => Err(self.bad(key, "expected true or false")),
        }
    }

    /// Whether Python would take the value for true: there, and not `false`, 0, `""`, `[]` or `{}`.
    pub fn truthy(&self, key: &str) -> bool {
        self.tab.get(key).is_some_and(truthy)
    }

    // ------------------------------------------------------------------------------------------------ vectors
    /// `N` numbers: `{what} {key} = {v}: expected [x, y]` when it is not that.
    pub fn vec<const N: usize>(&self, key: &str, default: [f64; N]) -> Result<[f64; N]> {
        self.tab.get(key).map_or(Ok(default), |v| vector(v, self.at(key)))
    }

    pub fn vec_opt<const N: usize>(&self, key: &str) -> Result<Option<[f64; N]>> {
        self.tab.get(key).map(|v| vector(v, self.at(key))).transpose()
    }

    pub fn vec_req<const N: usize>(&self, key: &str) -> Result<[f64; N]> {
        vector(self.need(key)?, self.at(key))
    }

    pub fn vec2(&self, key: &str, default: DVec2) -> Result<DVec2> {
        Ok(self.vec(key, default.to_array())?.into())
    }

    pub fn vec3(&self, key: &str, default: DVec3) -> Result<DVec3> {
        Ok(self.vec(key, default.to_array())?.into())
    }

    /// A list of numbers of any length; empty when the key is not there.
    pub fn floats(&self, key: &str) -> Result<Vec<f64>> {
        match self.tab.get(key) {
            None => Ok(Vec::new()),
            Some(Value::Array(a)) => a.iter().map(|v| number(v, self.at(key))).collect(),
            Some(_) => Err(self.bad(key, "expected a list of numbers")),
        }
    }

    /// Keys over time: a number (constant) or `[[t, value], ...]`, sorted by time.
    pub fn keys(&self, key: &str, default: f64) -> Result<Vec<[f64; 2]>> {
        self.tab.get(key).map_or_else(|| Ok(vec![[0.0, default]]), |v| time_keys(v, self.at(key)))
    }

    // ------------------------------------------------------------------------------------------------ words
    pub fn str(&self, key: &str, default: &'a str) -> Result<&'a str> {
        Ok(self.str_opt(key)?.unwrap_or(default))
    }

    pub fn str_opt(&self, key: &str) -> Result<Option<&'a str>> {
        match self.tab.get(key) {
            None => Ok(None),
            Some(Value::String(s)) => Ok(Some(s)),
            Some(_) => Err(self.bad(key, "expected a string")),
        }
    }

    pub fn str_req(&self, key: &str) -> Result<&'a str> {
        self.need(key)?.as_str().ok_or_else(|| self.bad(key, "expected a string"))
    }

    /// One string or a list of them; empty when the key is not there.
    pub fn strs(&self, key: &str) -> Result<Vec<&'a str>> {
        let bad = || self.bad(key, "expected a string or a list of strings");
        match self.tab.get(key) {
            None => Ok(Vec::new()),
            Some(Value::String(s)) => Ok(vec![s]),
            Some(Value::Array(a)) => a.iter().map(|v| v.as_str().ok_or_else(bad)).collect(),
            Some(_) => Err(bad()),
        }
    }

    /// One of `choices`: `{what}: {key} {v} is none of a, b, c`. The default need not be one of them (`""`).
    pub fn choice<'c>(&self, key: &str, default: &'c str, choices: &[&'c str]) -> Result<&'c str> {
        let Some(v) = self.tab.get(key) else { return Ok(default) };
        match v.as_str().and_then(|s| choices.iter().find(|c| **c == s)) {
            Some(c) => Ok(c),
            None => Err(self.fail(format_args!("{key} {} is none of {}", v.repr(), choices.join(", ")))),
        }
    }

    // ------------------------------------------------------------------------------------------------ tables
    /// A table inside this one, named `{what} {key}`.
    pub fn table(&self, key: &str) -> Result<Option<Table<'a>>> {
        self.tab.get(key).map(|v| Table::of(v, format!("{} {key}", self.what))).transpose()
    }

    /// The tables of a list (`[[key]]`), named `{what} {key} {i}` from 0; empty when the key is not there.
    pub fn tables(&self, key: &str) -> Result<Vec<Table<'a>>> {
        match self.tab.get(key) {
            None => Ok(Vec::new()),
            Some(Value::Array(a)) => {
                a.iter().enumerate().map(|(i, v)| Table::of(v, format!("{} {key} {i}", self.what))).collect()
            }
            Some(_) => Err(self.bad(key, "expected a list of tables")),
        }
    }
}

/// The name of a value in a message, put together only when there is one: `{what} {key}`.
#[derive(Clone, Copy)]
struct Name<'a> {
    what: &'a str,
    key: &'a str,
}

impl std::fmt::Display for Name<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.what, self.key)
    }
}

// ---------------------------------------------------------------------------------------------------- single values
/// A number (`{what} = {v}: expected a number`); `true` is not one.
pub fn number(v: &Value, what: impl std::fmt::Display) -> Result<f64> {
    match v {
        Value::Float(x) => Ok(*x),
        Value::Integer(n) => Ok(*n as f64),
        v => bail!("{what} = {}: expected a number", v.repr()),
    }
}

/// A number in `lo..=hi`; an infinite bound is no bound.
pub fn number_in(v: &Value, what: impl std::fmt::Display, lo: f64, hi: f64) -> Result<f64> {
    let x = number(v, &what)?;
    if x < lo || x > hi {
        bail!("{what} = {}: expected {}", v.repr(), bounds(lo, hi));
    }
    Ok(x)
}

fn bounds(lo: f64, hi: f64) -> String {
    use pyjson::g;
    match (lo.is_finite(), hi.is_finite()) {
        (true, false) => format!("at least {}", g(lo)),
        (false, _) => format!("at most {}", g(hi)),
        _ => format!("{}..{}", g(lo), g(hi)),
    }
}

/// A whole number (`3` or `3.0`): `{what} = {v}: expected a whole number`.
pub fn whole(v: &Value, what: impl std::fmt::Display) -> Result<i64> {
    match v {
        Value::Integer(n) => Ok(*n),
        Value::Float(x) if x.fract() == 0.0 && x.abs() < 9.0e18 => Ok(*x as i64),
        v => bail!("{what} = {}: expected a whole number", v.repr()),
    }
}

/// A whole number in `lo..=hi`; `i64::MIN` and `i64::MAX` are no bounds.
pub fn whole_in(v: &Value, what: impl std::fmt::Display, lo: i64, hi: i64) -> Result<i64> {
    let n = whole(v, &what)?;
    if n < lo || n > hi {
        let lo = if lo == i64::MIN { f64::NEG_INFINITY } else { lo as f64 };
        let hi = if hi == i64::MAX { f64::INFINITY } else { hi as f64 };
        bail!("{what} = {}: expected {}", v.repr(), bounds(lo, hi));
    }
    Ok(n)
}

/// `N` numbers: `{what} = {v}: expected [x, y]`.
pub fn vector<const N: usize>(v: &Value, what: impl std::fmt::Display) -> Result<[f64; N]> {
    let Some(a) = v.as_array().filter(|a| a.len() == N) else {
        let form = match N {
            2 => "[x, y]".to_owned(),
            3 => "[x, y, z]".to_owned(),
            4 => "[x0, y0, x1, y1]".to_owned(),
            n => format!("a list of {n} numbers"),
        };
        bail!("{what} = {}: expected {form}", v.repr());
    };
    let mut out = [0.0; N];
    for (o, x) in out.iter_mut().zip(a) {
        *o = number(x, &what)?;
    }
    Ok(out)
}

/// Keys over time: a number (constant) or `[[t, value], ...]`, sorted by time, no two at the same second.
pub fn time_keys(v: &Value, what: impl std::fmt::Display) -> Result<Vec<[f64; 2]>> {
    let Some(a) = v.as_array() else { return Ok(vec![[0.0, number(v, what)?]]) };
    if a.is_empty() || !a.iter().all(|k| k.as_array().is_some_and(|k| k.len() == 2)) {
        bail!("{what}: expected a number or [[t, value], ...]");
    }
    let mut keys = a.iter().map(|k| vector::<2>(k, &what).or_else(|_| Ok([number(&k[0], &what)?, number(&k[1], &what)?])))
        .collect::<Result<Vec<_>>>()?;
    keys.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    if keys.windows(2).any(|w| w[0][0] == w[1][0]) {
        bail!("{what}: two keys at the same second");
    }
    Ok(keys)
}

/// Whether Python takes the value for true: not `false`, 0, `""`, `[]` or `{}`.
pub fn truthy(v: &Value) -> bool {
    match v {
        Value::Boolean(b) => *b,
        Value::Integer(n) => *n != 0,
        Value::Float(x) => *x != 0.0,
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Table(t) => !t.is_empty(),
        Value::Datetime(_) => true,
    }
}

/// `base` with `over` laid over it: tables merge key by key, all the way in; anything else is replaced.
pub fn deep_merge(base: &toml::Table, over: Option<&toml::Table>) -> toml::Table {
    let mut out = base.clone();
    for (k, v) in over.into_iter().flatten() {
        match (out.get_mut(k), v) {
            (Some(Value::Table(was)), Value::Table(v)) => *was = deep_merge(was, Some(v)),
            _ => {
                out.insert(k.clone(), v.clone());
            }
        }
    }
    out
}
