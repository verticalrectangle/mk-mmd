//! JSON written as Python's `json.dumps` writes it, and Python's `repr` of a value (grade A: the same bytes).
//!
//! Files other tools and older builds compare keep their bytes, and messages that quote a value of `mk.toml` read as they
//! always did (`'cover'`, `[0.5, True]`).

use serde::Serialize;
use serde_json::ser::Formatter;
use std::io::{self, Write};

/// How `json.dumps` was asked to write: its `indent`, `ensure_ascii` and `separators`.
#[derive(Clone, Copy, Debug)]
pub struct Style {
    pub indent: Option<usize>,
    pub ensure_ascii: bool,
    pub item: &'static str,
    pub key: &'static str,
}

impl Style {
    /// `json.dumps(x)`
    pub const PLAIN: Style = Style { indent: None, ensure_ascii: true, item: ", ", key: ": " };
    /// `json.dumps(x, ensure_ascii=False)`
    pub const UTF8: Style = Style { ensure_ascii: false, ..Style::PLAIN };
    /// `json.dumps(x, separators=(",", ":"))`
    pub const COMPACT: Style = Style { item: ",", key: ":", ..Style::PLAIN };

    /// `json.dumps(x, indent=n, ensure_ascii=False)`
    pub const fn indented(n: usize) -> Style {
        Style { indent: Some(n), ensure_ascii: false, item: ",", key: ": " }
    }

    pub const fn ascii(self) -> Style {
        Style { ensure_ascii: true, ..self }
    }

    pub const fn utf8(self) -> Style {
        Style { ensure_ascii: false, ..self }
    }
}

/// `json.dumps(value)` in `style`. A number that is not finite is written `null` (Python writes `NaN`, which nothing but
/// Python reads).
pub fn dumps<T: Serialize + ?Sized>(value: &T, style: Style) -> anyhow::Result<String> {
    let mut out = Vec::with_capacity(256);
    dump(value, style, &mut out)?;
    // SAFETY: the serializer writes only `str` fragments and ASCII.
    Ok(unsafe { String::from_utf8_unchecked(out) })
}

/// `json.dump(value, out)` in `style`.
pub fn dump<T: Serialize + ?Sized, W: Write>(value: &T, style: Style, out: W) -> anyhow::Result<()> {
    let mut ser = serde_json::Serializer::with_formatter(out, Py { style, level: 0, any: false });
    value.serialize(&mut ser)?;
    Ok(())
}

/// `json.loads`: objects keep their order, numbers with a point or an exponent are floats, the others integers.
pub fn loads(text: &[u8]) -> anyhow::Result<serde_json::Value> {
    Ok(serde_json::from_slice(text)?)
}

/// `json.loads` of a file; the error names it.
pub fn read(path: &std::path::Path) -> anyhow::Result<serde_json::Value> {
    use anyhow::Context;
    let text = crate::reads::read(path).with_context(|| path.display().to_string())?;
    loads(&text).with_context(|| path.display().to_string())
}

struct Py {
    style: Style,
    level: usize,
    any: bool,
}

impl Py {
    fn line<W: ?Sized + Write>(&self, w: &mut W) -> io::Result<()> {
        if let Some(n) = self.style.indent {
            w.write_all(b"\n")?;
            for _ in 0..self.level * n {
                w.write_all(b" ")?;
            }
        }
        Ok(())
    }

    fn open<W: ?Sized + Write>(&mut self, w: &mut W, c: &[u8]) -> io::Result<()> {
        self.level += 1;
        self.any = false;
        w.write_all(c)
    }

    fn close<W: ?Sized + Write>(&mut self, w: &mut W, c: &[u8]) -> io::Result<()> {
        self.level -= 1;
        if self.any {
            self.line(w)?;
        }
        self.any = true;
        w.write_all(c)
    }

    fn item<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        if !first {
            w.write_all(self.style.item.as_bytes())?;
        }
        self.line(w)
    }
}

impl Formatter for Py {
    fn write_f64<W: ?Sized + Write>(&mut self, w: &mut W, v: f64) -> io::Result<()> {
        let mut b = Digits::default();
        w.write_all(b.repr(v).as_bytes())
    }

    fn write_f32<W: ?Sized + Write>(&mut self, w: &mut W, v: f32) -> io::Result<()> {
        self.write_f64(w, v as f64)
    }

    fn begin_array<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.open(w, b"[")
    }

    fn end_array<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.close(w, b"]")
    }

    fn begin_array_value<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        self.item(w, first)
    }

    fn end_array_value<W: ?Sized + Write>(&mut self, _: &mut W) -> io::Result<()> {
        self.any = true;
        Ok(())
    }

    fn begin_object<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.open(w, b"{")
    }

    fn end_object<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.close(w, b"}")
    }

    fn begin_object_key<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        self.item(w, first)
    }

    fn begin_object_value<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        w.write_all(self.style.key.as_bytes())
    }

    fn end_object_value<W: ?Sized + Write>(&mut self, _: &mut W) -> io::Result<()> {
        self.any = true;
        Ok(())
    }

    fn write_string_fragment<W: ?Sized + Write>(&mut self, w: &mut W, s: &str) -> io::Result<()> {
        if !self.style.ensure_ascii || s.bytes().all(|b| b < 0x7f) {
            return w.write_all(s.as_bytes());
        }
        let mut units = [0u16; 2];
        for c in s.chars() {
            if (c as u32) < 0x7f {
                w.write_all(&[c as u8])?;
            } else {
                for u in c.encode_utf16(&mut units) {
                    write!(w, "\\u{u:04x}")?;
                }
            }
        }
        Ok(())
    }
}

/// A buffer a float's `repr` is written in.
#[derive(Default)]
pub struct Digits {
    buf: Tiny,
}

/// Up to 40 bytes of ASCII on the stack.
struct Tiny {
    b: [u8; 40],
    n: usize,
}

impl Default for Tiny {
    fn default() -> Self {
        Tiny { b: [0; 40], n: 0 }
    }
}

impl Tiny {
    fn put(&mut self, s: &[u8]) {
        self.b[self.n..self.n + s.len()].copy_from_slice(s);
        self.n += s.len();
    }

    fn str(&self) -> &str {
        // everything put in is ASCII
        std::str::from_utf8(&self.b[..self.n]).unwrap_or("")
    }
}

impl io::Write for Tiny {
    fn write(&mut self, s: &[u8]) -> io::Result<usize> {
        self.put(s);
        Ok(s.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Digits {
    /// Python's `repr(v)`: the shortest digits that read back as `v`, with an exponent below 1e-4 and from 1e16.
    pub fn repr(&mut self, v: f64) -> &str {
        self.buf.n = 0;
        if !v.is_finite() {
            return if v.is_nan() { "nan" } else if v > 0.0 { "inf" } else { "-inf" };
        }
        let a = v.abs();
        if a < 1e15 && a.fract() == 0.0 {
            // whole numbers are most of what is written
            let mut n = a as u64;
            let mut d = [0u8; 20];
            let mut i = d.len();
            loop {
                i -= 1;
                d[i] = b'0' + (n % 10) as u8;
                n /= 10;
                if n == 0 {
                    break;
                }
            }
            if v.is_sign_negative() {
                self.buf.put(b"-");
            }
            self.buf.put(&d[i..]);
            self.buf.put(b".0");
            return self.buf.str();
        }
        // serde_json writes the same shortest digits, laid out its own way
        let mut raw = Tiny::default();
        if serde_json::to_writer(&mut raw, &v).is_err() {
            return "nan";
        }
        let s = &raw.b[..raw.n];
        let (neg, s) = if s[0] == b'-' { (true, &s[1..]) } else { (false, s) };
        let (mant, exp) = match s.iter().position(|&c| c == b'e' || c == b'E') {
            Some(i) => (&s[..i], std::str::from_utf8(&s[i + 1..]).ok().and_then(|e| e.parse::<i32>().ok()).unwrap_or(0)),
            None => (s, 0),
        };
        // digits d1d2d3... and the place of the point: v = 0.d1d2d3 * 10^point
        let mut d = [0u8; 40];
        let (mut n, mut point, mut seen) = (0usize, exp, false);
        for &c in mant {
            if c == b'.' {
                seen = true;
                continue;
            }
            if n == 0 && c == b'0' {
                point -= seen as i32;
                continue;
            }
            d[n] = c;
            n += 1;
            point += !seen as i32;
        }
        while n > 1 && d[n - 1] == b'0' {
            n -= 1;
        }
        let d = &d[..n];
        if neg {
            self.buf.put(b"-");
        }
        if point > -4 && point <= 16 {
            if point <= 0 {
                self.buf.put(b"0.");
                self.buf.put(&b"0000"[..(-point) as usize]);
                self.buf.put(d);
            } else if n as i32 <= point {
                self.buf.put(d);
                self.buf.put(&b"0000000000000000"[..point as usize - n]);
                self.buf.put(b".0");
            } else {
                self.buf.put(&d[..point as usize]);
                self.buf.put(b".");
                self.buf.put(&d[point as usize..]);
            }
        } else {
            self.buf.put(&d[..1]);
            if n > 1 {
                self.buf.put(b".");
                self.buf.put(&d[1..]);
            }
            let e = point - 1;
            let _ = write!(self.buf, "e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs());
        }
        self.buf.str()
    }
}

/// Python's `repr` of a float: `0.1`, `1.0`, `1e-05`.
pub fn float(v: f64) -> String {
    Digits::default().repr(v).to_owned()
}

/// Python's `f"{v:g}"`: six significant digits, no trailing zeros.
pub fn g(v: f64) -> String {
    if !v.is_finite() {
        return float(v);
    }
    let s = format!("{v:.5e}");
    let (mant, exp) = s.split_once('e').unwrap_or((&s, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let trim = |s: &str| if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_owned() } else { s.to_owned() };
    if (-4..6).contains(&exp) {
        trim(&format!("{v:.*}", (5 - exp) as usize))
    } else {
        format!("{}e{}{:02}", trim(mant), if exp < 0 { '-' } else { '+' }, exp.abs())
    }
}

/// Python's `repr` of a string.
pub fn string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    put_string(&mut out, s);
    out
}

fn put_string(out: &mut String, s: &str) {
    use std::fmt::Write;
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    out.push(q);
    let mut tmp = [0u8; 4];
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c);
            }
            ' '..='~' => out.push(c),
            c => {
                // Rust escapes what Python calls unprintable; a combining mark only at the start of a string
                let hidden = c.is_control() || {
                    let mut e = c.escape_debug();
                    e.next() == Some('\\') && !str::escape_debug(c.encode_utf8(&mut tmp)).skip(1).eq(None)
                        && !combining(c)
                };
                let n = c as u32;
                let _ = match (hidden, n) {
                    (false, _) => {
                        out.push(c);
                        Ok(())
                    }
                    (_, ..=0xff) => write!(out, "\\x{n:02x}"),
                    (_, ..=0xffff) => write!(out, "\\u{n:04x}"),
                    _ => write!(out, "\\U{n:08x}"),
                };
            }
        }
    }
    out.push(q);
}

/// Whether `c` is escaped only for joining the character before it.
fn combining(c: char) -> bool {
    let mut s = String::with_capacity(8);
    s.push('a');
    s.push(c);
    s.escape_debug().count() == 2
}

/// A value Python has a `repr` for.
pub trait Repr {
    fn put(&self, out: &mut String);

    fn repr(&self) -> String {
        let mut out = String::new();
        self.put(&mut out);
        out
    }
}

fn put_list<T: Repr>(out: &mut String, items: impl IntoIterator<Item = T>) {
    out.push('[');
    for (i, x) in items.into_iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        x.put(out);
    }
    out.push(']');
}

fn put_dict<K: AsRef<str>, V: Repr>(out: &mut String, items: impl IntoIterator<Item = (K, V)>) {
    out.push('{');
    for (i, (k, v)) in items.into_iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        put_string(out, k.as_ref());
        out.push_str(": ");
        v.put(out);
    }
    out.push('}');
}

fn put_bool(out: &mut String, b: bool) {
    out.push_str(if b { "True" } else { "False" });
}

impl<T: Repr + ?Sized> Repr for &T {
    fn put(&self, out: &mut String) {
        (**self).put(out)
    }
}

impl Repr for str {
    fn put(&self, out: &mut String) {
        put_string(out, self)
    }
}

impl Repr for String {
    fn put(&self, out: &mut String) {
        put_string(out, self)
    }
}

impl Repr for bool {
    fn put(&self, out: &mut String) {
        put_bool(out, *self)
    }
}

impl Repr for f64 {
    fn put(&self, out: &mut String) {
        out.push_str(Digits::default().repr(*self))
    }
}

impl Repr for i64 {
    fn put(&self, out: &mut String) {
        out.push_str(&self.to_string())
    }
}

impl<T: Repr> Repr for Option<T> {
    fn put(&self, out: &mut String) {
        match self {
            Some(v) => v.put(out),
            None => out.push_str("None"),
        }
    }
}

impl<T: Repr> Repr for [T] {
    fn put(&self, out: &mut String) {
        put_list(out, self)
    }
}

impl<T: Repr> Repr for Vec<T> {
    fn put(&self, out: &mut String) {
        put_list(out, self)
    }
}

impl<T: Repr, const N: usize> Repr for [T; N] {
    fn put(&self, out: &mut String) {
        put_list(out, self)
    }
}

impl Repr for toml::Value {
    fn put(&self, out: &mut String) {
        match self {
            toml::Value::String(s) => put_string(out, s),
            toml::Value::Integer(n) => n.put(out),
            toml::Value::Float(v) => v.put(out),
            toml::Value::Boolean(b) => put_bool(out, *b),
            toml::Value::Datetime(d) => put_string(out, &d.to_string()),
            toml::Value::Array(a) => put_list(out, a),
            toml::Value::Table(t) => put_dict(out, t),
        }
    }
}

impl Repr for toml::Table {
    fn put(&self, out: &mut String) {
        put_dict(out, self)
    }
}

impl Repr for serde_json::Value {
    fn put(&self, out: &mut String) {
        match self {
            serde_json::Value::Null => out.push_str("None"),
            serde_json::Value::Bool(b) => put_bool(out, *b),
            serde_json::Value::Number(n) => match n.as_f64() {
                Some(v) if n.is_f64() => v.put(out),
                _ => out.push_str(&n.to_string()),
            },
            serde_json::Value::String(s) => put_string(out, s),
            serde_json::Value::Array(a) => put_list(out, a),
            serde_json::Value::Object(o) => put_dict(out, o),
        }
    }
}

/// Every float of a value to `places` decimals, as Python's `round` has it: what a report prints.
pub fn rounded(v: &mut serde_json::Value, places: usize) {
    match v {
        serde_json::Value::Number(n) if n.is_f64() => {
            if let Some(x) = n.as_f64().and_then(|x| format!("{x:.places$}").parse::<f64>().ok()) {
                *v = x.into();
            }
        }
        serde_json::Value::Array(a) => a.iter_mut().for_each(|v| rounded(v, places)),
        serde_json::Value::Object(o) => o.values_mut().for_each(|v| rounded(v, places)),
        _ => {}
    }
}

/// A list's names as Python prints them sorted: `['a', 'b']`.
pub fn sorted<S: AsRef<str>>(names: impl IntoIterator<Item = S>) -> String {
    let mut v: Vec<String> = names.into_iter().map(|s| s.as_ref().to_owned()).collect();
    v.sort_unstable();
    v.repr()
}

/// `mk.toml` data as JSON data (a date as its text).
pub fn from_toml(v: &toml::Value) -> serde_json::Value {
    match v {
        toml::Value::String(s) => s.as_str().into(),
        toml::Value::Integer(n) => (*n).into(),
        toml::Value::Float(v) => (*v).into(),
        toml::Value::Boolean(b) => (*b).into(),
        toml::Value::Datetime(d) => d.to_string().into(),
        toml::Value::Array(a) => a.iter().map(from_toml).collect(),
        toml::Value::Table(t) => serde_json::Value::Object(t.iter().map(|(k, v)| (k.clone(), from_toml(v))).collect()),
    }
}

/// JSON data as `mk.toml` data: a table has no `null`, so a key whose value is one is left out.
pub fn to_toml(v: &serde_json::Value) -> Option<toml::Value> {
    Some(match v {
        serde_json::Value::Null => return None,
        serde_json::Value::Bool(b) => toml::Value::Boolean(*b),
        serde_json::Value::Number(n) => match n.as_i64() {
            Some(i) => toml::Value::Integer(i),
            None => toml::Value::Float(n.as_f64()?),
        },
        serde_json::Value::String(s) => toml::Value::String(s.clone()),
        serde_json::Value::Array(a) => toml::Value::Array(a.iter().filter_map(to_toml).collect()),
        serde_json::Value::Object(o) => {
            toml::Value::Table(o.iter().filter_map(|(k, v)| Some((k.clone(), to_toml(v)?))).collect())
        }
    })
}
