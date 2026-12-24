//! Tables of asks: what a user may write, and what should come of it. A file has one ask a line, `{test, call, args,
//! named}` with `refused` (the words it is refused with) or `gives`; `test` says the mistake it stands for.
//! Taken into a crate's test with `#[path]`, each using its own part.
#![allow(dead_code)]

use std::io::Read;

use anyhow::Result;
use serde_json::{Map, Value};

/// Equal, a whole number being the same written `1` or `1.0`, a key left out the same as one that is null.
pub fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            let (x, y) = (x.as_f64().unwrap(), y.as_f64().unwrap());
            (x - y).abs() <= 1e-9 * x.abs().max(1.0)
        }
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(x, y)| same(x, y)),
        (Value::Object(x), Value::Object(y)) => {
            let at = |o: &Map<String, Value>, k: &str| o.get(k).cloned().unwrap_or_default();
            x.keys().chain(y.keys()).all(|k| same(&at(x, k), &at(y, k)))
        }
        _ => a == b,
    }
}

/// One ask's arguments.
pub struct Ask {
    pub args: Vec<Value>,
    pub named: Map<String, Value>,
}

impl Ask {
    /// The argument at `i`, null when it was left out.
    pub fn at(&self, i: usize) -> &Value {
        self.args.get(i).unwrap_or(&Value::Null)
    }

    /// The argument at `i` or under `name`.
    pub fn get(&self, i: usize, name: &str) -> &Value {
        self.args.get(i).or_else(|| self.named.get(name)).unwrap_or(&Value::Null)
    }
}

/// Puts the asks of `call` to `run` (`gz`: the file) and says at once all that went another way than they should. At least
/// `least` of them, so that an ask lost with its name is noticed.
pub fn hold(gz: &[u8], call: &str, least: usize, run: impl Fn(&Ask) -> Result<Value>) {
    let mut text = String::new();
    flate2::read::GzDecoder::new(gz).read_to_string(&mut text).unwrap();
    let mut n = 0;
    let mut wrong = Vec::new();
    for line in text.lines() {
        let mut c: Value = serde_json::from_str(line).unwrap();
        if c["call"] != call {
            continue;
        }
        n += 1;
        let Value::Array(args) = c["args"].take() else { panic!("{line}") };
        let named = c["named"].as_object().cloned().unwrap_or_default();
        let ask = Ask { args, named };
        let what = match (run(&ask), c["refused"].as_str()) {
            (Err(e), Some(want)) if format!("{e:#}").contains(want) => continue,
            (Err(e), Some(want)) => format!("refused with\n    {e:#}\n  not\n    {want}"),
            (Err(e), None) => format!("refused: {e:#}"),
            (Ok(_), Some(want)) => format!("taken, not refused: {want}"),
            (Ok(got), None) => match c.get("gives") {
                Some(want) if !same(&got, want) => format!("gives\n    {got}\n  not\n    {want}"),
                _ => continue,
            },
        };
        wrong.push(format!("{}: {what}\n  asked\n    {}", c["test"], Value::from(ask.args)));
    }
    assert!(n >= least, "{call}: {n} asks, not {least}");
    assert!(wrong.is_empty(), "{call}: {} of {n} asks\n{}", wrong.len(), wrong.join("\n"));
}
