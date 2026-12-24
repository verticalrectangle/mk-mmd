//! A grip's spec as JSON: the prop, the parameters, and the texts a wrong one is refused with.

use std::fmt;

use anyhow::{Result, bail, ensure};
use glam::DVec3;
use mk_base::pyjson::Repr;
use serde_json::{Map, Value};

/// A refusal that is not a `ValueError` to the Python that asked: its class there, and the text.
#[derive(Debug)]
pub struct Refusal(pub &'static str, pub String);

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.1)
    }
}
impl std::error::Error for Refusal {}

const NAN: &str = "\u{1}nan";
const INF: &str = "\u{1}inf";
const NEG: &str = "\u{1}-inf";

/// Reads JSON text as Python writes it: NaN and the infinities too, kept as marked strings [`number`] knows.
pub fn parse(text: &str) -> Result<Value> {
    if let Ok(v) = serde_json::from_str(text) {
        return Ok(v);
    }
    let mut out = String::with_capacity(text.len() + 64);
    let (mut rest, mut quoted) = (text, false);
    while let Some(c) = rest.chars().next() {
        let word = [("NaN", NAN), ("-Infinity", NEG), ("Infinity", INF)].into_iter().find(|w| rest.starts_with(w.0));
        if let (false, Some((w, mark))) = (quoted, word) {
            out.push_str(&format!("\"\\u0001{}\"", &mark[1..]));
            rest = &rest[w.len()..];
            continue;
        }
        if c == '\\' {
            let n = 1 + rest[1..].chars().next().map_or(0, char::len_utf8);
            out.push_str(&rest[..n]);
            rest = &rest[n..];
            continue;
        }
        quoted ^= c == '"';
        out.push(c);
        rest = &rest[c.len_utf8()..];
    }
    Ok(serde_json::from_str(&out)?)
}

/// `float(v)`
pub fn number(v: &Value) -> Result<f64> {
    match v {
        Value::Number(n) => Ok(n.as_f64().unwrap_or(f64::NAN)),
        Value::Bool(b) => Ok(*b as i32 as f64),
        Value::String(s) => match s.as_str() {
            NAN => Ok(f64::NAN),
            INF => Ok(f64::INFINITY),
            NEG => Ok(f64::NEG_INFINITY),
            s => match s.trim().parse() {
                Ok(v) => Ok(v),
                Err(_) => bail!("could not convert string to float: {}", repr(v)),
            },
        },
        _ => Err(Refusal(
            "TypeError",
            format!("float() argument must be a string or a real number, not '{}'", kind(v)),
        )
        .into()),
    }
}

/// A count: `int(v)`.
pub fn count(v: &Value) -> Result<i64> {
    let n = number(v)?;
    ensure!(n.is_finite(), "cannot convert float {} to integer", if n.is_nan() { "NaN" } else { "infinity" });
    Ok(n.trunc() as i64)
}

/// The numbers of a list, of its lists and theirs, in order; a number alone is a list of one.
pub fn floats(v: &Value) -> Result<Vec<f64>> {
    fn put(v: &Value, out: &mut Vec<f64>) -> Result<()> {
        match v {
            Value::Array(a) => a.iter().try_for_each(|v| put(v, out)),
            v => Ok(out.push(number(v)?)),
        }
    }
    let mut out = Vec::new();
    put(v, &mut out)?;
    Ok(out)
}

pub fn vec3(v: &Value) -> Result<DVec3> {
    let a = floats(v)?;
    ensure!(a.len() == 3, "expected [x, y, z], got {}", repr(v));
    Ok(DVec3::from_slice(&a))
}

/// A point, or the mean of a list of them.
pub fn mean_point(v: &Value) -> Result<DVec3> {
    let a = floats(v)?;
    ensure!(!a.is_empty() && a.len() % 3 == 0, "expected [x, y, z], got {}", repr(v));
    Ok(a.chunks(3).map(DVec3::from_slice).sum::<DVec3>() / (a.len() / 3) as f64)
}

/// Python's `repr`.
pub fn repr(v: &Value) -> String {
    let s = v.repr();
    if !s.contains("x01") {
        return s;
    }
    s.replace("'\\x01nan'", "nan").replace("'\\x01inf'", "inf").replace("'\\x01-inf'", "-inf")
}

fn kind(v: &Value) -> &'static str {
    match v {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

pub trait Fields {
    /// The value under `key`, None for a null too.
    fn field(&self, key: &str) -> Option<&Value>;
}

impl Fields for Map<String, Value> {
    fn field(&self, key: &str) -> Option<&Value> {
        self.get(key).filter(|v| !v.is_null())
    }
}

/// The parameters given that are none of `known`.
pub fn unknown<'a>(m: &'a Map<String, Value>, known: &[&str]) -> Vec<&'a str> {
    let mut v: Vec<&str> = m.keys().map(|k| k.as_str()).filter(|k| !known.contains(k)).collect();
    v.sort_unstable();
    v
}

/// Python's text for a keyword no parameter has.
pub fn keywords(m: &Map<String, Value>, of: &str, known: &[&str]) -> Result<()> {
    match m.keys().find(|k| !known.contains(&k.as_str())) {
        None => Ok(()),
        Some(k) => {
            Err(Refusal("TypeError", format!("{of}() got an unexpected keyword argument '{k}'")).into())
        }
    }
}

/// Evaluation limits: `n` whole numbers.
pub fn limits<const N: usize>(v: Option<&Value>, default: [usize; N]) -> Result<[usize; N]> {
    let Some(v) = v else { return Ok(default) };
    let a = floats(v)?;
    ensure!(a.len() >= N, "nfev has {N} limits, got {}", repr(v));
    Ok(std::array::from_fn(|i| a[i].max(1.0) as usize))
}
