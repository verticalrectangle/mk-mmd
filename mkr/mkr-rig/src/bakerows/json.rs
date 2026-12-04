//! bake.json as an ordered tree: read, patched and written back with every object's keys in the order Blender's
//! bake wrote them (bakediff numbers mmd_tools' `mmd_bind` node names in the order they come in the file) and every
//! number as its text (a float read into an `f64` and printed again need not be the same float: serde_json's
//! default parser is off by an ulp at times). Python's `NaN`, `Infinity` and `-Infinity` are numbers here too.

use std::fmt::Write as _;

use anyhow::{anyhow, bail, Result};

/// A JSON value whose objects keep their keys' order and whose numbers keep their text.
#[derive(Debug, Clone, PartialEq)]
pub enum J {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

impl J {
    pub fn int(v: u64) -> J {
        J::Num(v.to_string())
    }

    pub fn i64(v: i64) -> J {
        J::Num(v.to_string())
    }

    pub fn str(s: &str) -> J {
        J::Str(s.to_string())
    }
    /// Reads a JSON file.
    pub fn read(path: &std::path::Path) -> Result<J> {
        let text = std::fs::read_to_string(path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        J::parse(&text).map_err(|e| anyhow!("{}: {e}", path.display()))
    }


    /// Reads a JSON text.
    pub fn parse(text: &str) -> Result<J> {
        let mut p = Parser { s: text.as_bytes(), i: 0 };
        let v = p.value()?;
        p.ws();
        if p.i != p.s.len() {
            bail!("JSON: text after the value at byte {}", p.i);
        }
        Ok(v)
    }

    /// The JSON text.
    pub fn text(&self) -> String {
        let mut out = String::new();
        self.write(&mut out);
        out
    }

    fn write(&self, out: &mut String) {
        match self {
            J::Null => out.push_str("null"),
            J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            J::Num(n) => out.push_str(n),
            J::Str(s) => quote(s, out),
            J::Arr(a) => {
                out.push('[');
                for (i, v) in a.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    v.write(out);
                }
                out.push(']');
            }
            J::Obj(m) => {
                out.push('{');
                for (i, (k, v)) in m.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    quote(k, out);
                    out.push_str(": ");
                    v.write(out);
                }
                out.push('}');
            }
        }
    }

    /// A member of an object (`None`: not an object, or no such key).
    pub fn get(&self, key: &str) -> Option<&J> {
        match self {
            J::Obj(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut J> {
        match self {
            J::Obj(m) => m.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// A member that must be there; the `Err` names `what` and the key.
    pub fn at(&self, key: &str, what: &str) -> Result<&J> {
        self.get(key).ok_or_else(|| anyhow!("bake.json: {what} has no '{key}'"))
    }

    pub fn at_mut(&mut self, key: &str, what: &str) -> Result<&mut J> {
        self.get_mut(key).ok_or_else(|| anyhow!("bake.json: {what} has no '{key}'"))
    }

    /// Sets a member of an object, in place when it is there, else appended. A no-op on anything but an object.
    pub fn set(&mut self, key: &str, v: J) {
        if let J::Obj(m) = self {
            match m.iter_mut().find(|(k, _)| k == key) {
                Some((_, old)) => *old = v,
                None => m.push((key.to_string(), v)),
            }
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            J::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            J::Num(n) => match n.as_str() {
                "NaN" => Some(f64::NAN),
                "Infinity" => Some(f64::INFINITY),
                "-Infinity" => Some(f64::NEG_INFINITY),
                _ => n.parse().ok(),
            },
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            J::Num(n) => n.parse().ok(),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            J::Num(n) => n.parse().ok(),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&Vec<J>> {
        match self {
            J::Arr(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_arr_mut(&mut self) -> Option<&mut Vec<J>> {
        match self {
            J::Arr(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_obj(&self) -> Option<&Vec<(String, J)>> {
        match self {
            J::Obj(m) => Some(m),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, J::Null)
    }

    /// Typed members, the `Err` naming what is missing or of another type.
    pub fn str_at(&self, key: &str, what: &str) -> Result<&str> {
        let v = self.at(key, what)?;
        v.as_str().ok_or_else(|| anyhow!("bake.json: {what}: '{key}' is not a string"))
    }

    pub fn u64_at(&self, key: &str, what: &str) -> Result<u64> {
        let v = self.at(key, what)?;
        v.as_u64().ok_or_else(|| anyhow!("bake.json: {what}: '{key}' is not a whole number"))
    }

    pub fn arr_at(&self, key: &str, what: &str) -> Result<&Vec<J>> {
        let v = self.at(key, what)?;
        v.as_arr().ok_or_else(|| anyhow!("bake.json: {what}: '{key}' is not a list"))
    }

    pub fn obj_at(&self, key: &str, what: &str) -> Result<&Vec<(String, J)>> {
        let v = self.at(key, what)?;
        v.as_obj().ok_or_else(|| anyhow!("bake.json: {what}: '{key}' is not an object"))
    }
}

fn quote(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }

    fn eat(&mut self, word: &str) -> bool {
        if self.s[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            true
        } else {
            false
        }
    }

    fn value(&mut self) -> Result<J> {
        self.ws();
        let Some(&c) = self.s.get(self.i) else { bail!("JSON: the text ends where a value should be") };
        match c {
            b'{' => {
                self.i += 1;
                let mut m = Vec::new();
                self.ws();
                if self.eat("}") {
                    return Ok(J::Obj(m));
                }
                loop {
                    self.ws();
                    if self.s.get(self.i) != Some(&b'"') {
                        bail!("JSON: a key is not a string at byte {}", self.i);
                    }
                    let k = self.string()?;
                    self.ws();
                    if !self.eat(":") {
                        bail!("JSON: no ':' at byte {}", self.i);
                    }
                    let v = self.value()?;
                    m.push((k, v));
                    self.ws();
                    if self.eat(",") {
                        continue;
                    }
                    if self.eat("}") {
                        return Ok(J::Obj(m));
                    }
                    bail!("JSON: no ',' or '}}' at byte {}", self.i);
                }
            }
            b'[' => {
                self.i += 1;
                let mut a = Vec::new();
                self.ws();
                if self.eat("]") {
                    return Ok(J::Arr(a));
                }
                loop {
                    a.push(self.value()?);
                    self.ws();
                    if self.eat(",") {
                        continue;
                    }
                    if self.eat("]") {
                        return Ok(J::Arr(a));
                    }
                    bail!("JSON: no ',' or ']' at byte {}", self.i);
                }
            }
            b'"' => Ok(J::Str(self.string()?)),
            _ if self.eat("null") => Ok(J::Null),
            _ if self.eat("true") => Ok(J::Bool(true)),
            _ if self.eat("false") => Ok(J::Bool(false)),
            _ if self.eat("NaN") => Ok(J::Num("NaN".into())),
            _ if self.eat("Infinity") => Ok(J::Num("Infinity".into())),
            _ if self.eat("-Infinity") => Ok(J::Num("-Infinity".into())),
            b'-' | b'0'..=b'9' => {
                let start = self.i;
                while self.i < self.s.len() && matches!(self.s[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                    self.i += 1;
                }
                let t = std::str::from_utf8(&self.s[start..self.i]).expect("ASCII");
                if t.parse::<f64>().is_err() {
                    bail!("JSON: '{t}' is not a number at byte {start}");
                }
                Ok(J::Num(t.to_string()))
            }
            _ => bail!("JSON: unexpected '{}' at byte {}", c as char, self.i),
        }
    }

    fn hex4(&mut self) -> Result<u32> {
        let h = self.s.get(self.i..self.i + 4).ok_or_else(|| anyhow!("JSON: a cut \\u escape"))?;
        self.i += 4;
        u32::from_str_radix(std::str::from_utf8(h)?, 16).map_err(|_| anyhow!("JSON: a bad \\u escape"))
    }

    fn string(&mut self) -> Result<String> {
        self.i += 1;
        let mut out = String::new();
        loop {
            let start = self.i;
            while self.i < self.s.len() && self.s[self.i] != b'"' && self.s[self.i] != b'\\' {
                self.i += 1;
            }
            out.push_str(std::str::from_utf8(&self.s[start..self.i])?);
            match self.s.get(self.i) {
                Some(b'"') => {
                    self.i += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    let e = *self.s.get(self.i + 1).ok_or_else(|| anyhow!("JSON: a cut escape"))?;
                    self.i += 2;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let mut c = self.hex4()?;
                            if (0xD800..0xDC00).contains(&c) && self.eat("\\u") {
                                let lo = self.hex4()?;
                                c = 0x10000 + ((c - 0xD800) << 10) + (lo - 0xDC00);
                            }
                            out.push(char::from_u32(c).ok_or_else(|| anyhow!("JSON: a bad \\u escape"))?);
                        }
                        _ => bail!("JSON: a bad escape at byte {}", self.i),
                    }
                }
                _ => bail!("JSON: a string runs to the end of the text"),
            }
        }
    }
}
