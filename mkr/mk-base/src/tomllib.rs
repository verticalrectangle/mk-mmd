//! Reading TOML text: the same tables in the same order, and the same words for a mistake, as Python's `tomllib`.
//!
//! The `toml` crate's own reader takes 50 ms for a project of 3,000 lines and names mistakes otherwise; this one fills the
//! same `toml::Table` in one pass. A table is filled on its own and put back in its place at the next header, so a key
//! costs one insertion however deep its table lies.

use crate::pyjson::{self, Repr};
use anyhow::{Result, anyhow};
use std::borrow::Cow;
use std::collections::HashMap;
use toml::map::Entry;
use toml::{Table, Value};

/// The tables of a TOML text; a mistake reads `Invalid value (at line 3, column 5)`.
pub fn loads(text: &str) -> Result<Table> {
    let text = if text.contains('\r') { Cow::Owned(text.replace("\r\n", "\n")) } else { Cow::Borrowed(text) };
    let mut r = Reader { src: &text, b: text.as_bytes(), i: 0, marks: Marks::new() };
    r.document().map_err(|e| anyhow!("{} (at {})", e.msg, place(&text, e.at)))
}

/// A mistake and the byte it is at.
struct Bad {
    msg: String,
    at: usize,
}

type Read<T> = std::result::Result<T, Bad>;

fn place(src: &str, at: usize) -> String {
    if at >= src.len() {
        return "end of document".into();
    }
    let before = &src.as_bytes()[..at];
    let line = before.iter().filter(|c| **c == b'\n').count() + 1;
    let start = before.iter().rposition(|c| *c == b'\n').map_or(0, |i| i + 1);
    // characters, not bytes: count what is no continuation of one
    let column = before[start..].iter().filter(|c| **c & 0xc0 != 0x80).count() + 1;
    format!("line {line}, column {column}")
}

/// A dotted key; most have one part.
struct Key<'s> {
    first: Cow<'s, str>,
    rest: Vec<Cow<'s, str>>,
}

impl<'s> Key<'s> {
    fn parts(&self) -> impl DoubleEndedIterator<Item = &Cow<'s, str>> {
        std::iter::once(&self.first).chain(&self.rest)
    }
}

/// A key as Python prints a tuple.
fn tuple<'a, 's: 'a>(parts: impl Iterator<Item = &'a Cow<'s, str>>) -> String {
    let list: Vec<String> = parts.map(|p| pyjson::string(p)).collect();
    if list.len() == 1 { format!("({},)", list[0]) } else { format!("({})", list.join(", ")) }
}

/// Declared by a header or a dotted key: may not be declared again.
const DECLARED: u8 = 1;
/// Written as a value: nothing in it may change.
const FROZEN: u8 = 2;

/// What is known of the names of the document: a tree, its nodes in a list, their children in one map.
struct Marks<'s> {
    child: HashMap<(u32, Cow<'s, str>), u32>,
    flags: Vec<u8>,
}

impl<'s> Marks<'s> {
    fn new() -> Self {
        Marks { child: HashMap::new(), flags: vec![0] }
    }

    fn node(&mut self, at: u32, name: &Cow<'s, str>) -> u32 {
        let next = self.flags.len() as u32;
        let id = *self.child.entry((at, name.clone())).or_insert(next);
        if id == next {
            self.flags.push(0);
        }
        id
    }

    /// The node of `parts` from `at`, made when it is not there.
    fn walk<'a>(&mut self, at: u32, parts: impl Iterator<Item = &'a Cow<'s, str>>) -> u32
    where
        's: 'a,
    {
        parts.fold(at, |at, p| self.node(at, p))
    }

    /// Whether the name is marked so, or lies in something frozen.
    fn is<'a>(&self, mut at: u32, parts: impl Iterator<Item = &'a Cow<'s, str>>, flag: u8) -> bool
    where
        's: 'a,
    {
        for p in parts {
            if flag == FROZEN && self.flags[at as usize] & FROZEN != 0 {
                return true;
            }
            match self.child.get(&(at, p.clone())) {
                Some(id) => at = *id,
                None => return false,
            }
        }
        self.flags[at as usize] & flag != 0
    }

    /// Forgets a name and all that lies in it.
    fn forget<'a>(&mut self, parts: impl DoubleEndedIterator<Item = &'a Cow<'s, str>>)
    where
        's: 'a,
    {
        let mut parts = parts;
        let Some(last) = parts.next_back() else { return };
        let at = self.walk(0, parts);
        self.child.remove(&(at, last.clone()));
    }
}

/// The table `parts` name from `t`, made when it is not there; of a list of tables its last (`lists`). `None` when a value
/// is in the way.
fn nest<'a, 't, 's: 'a>(
    mut t: &'t mut Table,
    parts: impl Iterator<Item = &'a Cow<'s, str>>,
    lists: bool,
) -> Option<&'t mut Table> {
    for p in parts {
        let v = t.entry(p.as_ref()).or_insert_with(|| Value::Table(Table::new()));
        t = match v {
            Value::Table(t) => t,
            Value::Array(a) if lists => a.last_mut()?.as_table_mut()?,
            _ => return None,
        };
    }
    Some(t)
}

struct Reader<'s> {
    src: &'s str,
    b: &'s [u8],
    i: usize,
    marks: Marks<'s>,
}

impl<'s> Reader<'s> {
    fn bad<T>(&self, msg: impl Into<String>) -> Read<T> {
        Err(Bad { msg: msg.into(), at: self.i })
    }

    fn peek(&self) -> u8 {
        self.b.get(self.i).copied().unwrap_or(0)
    }

    fn at(&self, s: &str) -> bool {
        self.b[self.i.min(self.b.len())..].starts_with(s.as_bytes())
    }

    fn end(&self) -> bool {
        self.i >= self.b.len()
    }

    fn blank(&mut self) {
        while matches!(self.peek(), b' ' | b'\t') {
            self.i += 1;
        }
    }

    fn comment(&mut self) -> Read<()> {
        if self.peek() == b'#' {
            while let Some(&c) = self.b.get(self.i).filter(|c| **c != b'\n') {
                if (c < 0x20 && c != b'\t') || c == 0x7f {
                    return self.bad(format!("Found invalid character {}", pyjson::string(&(c as char).to_string())));
                }
                self.i += 1;
            }
        }
        Ok(())
    }

    fn blank_lines(&mut self) -> Read<()> {
        loop {
            while matches!(self.peek(), b' ' | b'\t' | b'\n') {
                self.i += 1;
            }
            if self.peek() != b'#' {
                return Ok(());
            }
            self.comment()?;
        }
    }

    // ------------------------------------------------------------------------------------------------ statements
    fn document(&mut self) -> Read<Table> {
        let mut root = Table::new();
        // the table being filled, out of its place in `root`; the header that names it; its mark
        let (mut here, mut header, mut mark) = (Table::new(), None::<Key>, 0u32);
        // names a dotted key opened: declared once the next header comes
        let mut opened: Vec<u32> = Vec::new();
        loop {
            self.blank();
            if self.end() {
                break;
            }
            match self.peek() {
                b'\n' => {
                    self.i += 1;
                    continue;
                }
                b'[' => {
                    for id in opened.drain(..) {
                        self.marks.flags[id as usize] |= DECLARED;
                    }
                    put_back(&mut root, header.as_ref(), here);
                    let key;
                    (key, here) = if self.b.get(self.i + 1) == Some(&b'[') { self.list(&mut root)? } else { self.table(&mut root)? };
                    mark = self.marks.walk(0, key.parts());
                    self.marks.flags[mark as usize] |= DECLARED;
                    header = Some(key);
                    self.blank();
                }
                b'#' => {}
                c if bare(c) || c == b'"' || c == b'\'' => {
                    self.pair(&mut here, header.as_ref(), mark, &mut opened)?;
                    self.blank();
                }
                _ => return self.bad("Invalid statement"),
            }
            self.comment()?;
            if !self.end() && self.peek() != b'\n' {
                return self.bad("Expected newline or end of document after a statement");
            }
            self.i += 1;
        }
        if header.is_none() {
            return Ok(here);
        }
        put_back(&mut root, header.as_ref(), here);
        Ok(root)
    }

    /// `[a.b]`: its key, and its table out of its place.
    fn table(&mut self, root: &mut Table) -> Read<(Key<'s>, Table)> {
        self.i += 1;
        self.blank();
        let key = self.key()?;
        if self.marks.is(0, key.parts(), DECLARED) || self.marks.is(0, key.parts(), FROZEN) {
            return self.bad(format!("Cannot declare {} twice", tuple(key.parts())));
        }
        let Some(t) = nest(root, key.parts(), true) else { return self.bad("Cannot overwrite a value") };
        if self.peek() != b']' {
            return self.bad("Expected ']' at the end of a table declaration");
        }
        self.i += 1;
        Ok((key, std::mem::take(t)))
    }

    /// `[[a.b]]`: its key; the new table is in its place, empty.
    fn list(&mut self, root: &mut Table) -> Read<(Key<'s>, Table)> {
        self.i += 2;
        self.blank();
        let key = self.key()?;
        if self.marks.is(0, key.parts(), FROZEN) {
            return self.bad(format!("Cannot mutate immutable namespace {}", tuple(key.parts())));
        }
        self.marks.forget(key.parts());
        let mut parents = key.parts();
        let last = parents.next_back().unwrap_or(&key.first);
        let list = nest(root, parents, true).map(|t| t.entry(last.as_ref()).or_insert_with(|| Value::Array(Vec::new())));
        let Some(Value::Array(list)) = list else { return self.bad("Cannot overwrite a value") };
        list.push(Value::Table(Table::new()));
        if !self.at("]]") {
            return self.bad("Expected ']]' at the end of an array declaration");
        }
        self.i += 2;
        Ok((key, Table::new()))
    }

    /// `key = value` in the table `here` of `header`.
    fn pair(&mut self, here: &mut Table, header: Option<&Key<'s>>, mark: u32, opened: &mut Vec<u32>) -> Read<()> {
        let (key, value) = self.key_value()?;
        let mut t = here;
        if !key.rest.is_empty() {
            let full = |n: usize| tuple(header.into_iter().flat_map(|h| h.parts()).chain(key.parts().take(n)));
            for n in 1..=key.rest.len() {
                if self.marks.is(mark, key.parts().take(n), DECLARED) {
                    return self.bad(format!("Cannot redefine namespace {}", full(n)));
                }
                opened.push(self.marks.walk(mark, key.parts().take(n)));
            }
            if self.marks.is(mark, key.parts().take(key.rest.len()), FROZEN) {
                return self.bad(format!("Cannot mutate immutable namespace {}", full(key.rest.len())));
            }
            t = match nest(t, key.parts().take(key.rest.len()), true) {
                Some(t) => t,
                None => return self.bad("Cannot overwrite a value"),
            };
        }
        if matches!(value, Value::Table(_) | Value::Array(_)) {
            let id = self.marks.walk(mark, key.parts());
            self.marks.flags[id as usize] |= FROZEN;
        }
        match t.entry(key.rest.last().unwrap_or(&key.first).as_ref()) {
            Entry::Vacant(e) => {
                e.insert(value);
                Ok(())
            }
            Entry::Occupied(_) => self.bad("Cannot overwrite a value"),
        }
    }

    fn key_value(&mut self) -> Read<(Key<'s>, Value)> {
        let key = self.key()?;
        if self.peek() != b'=' {
            return self.bad("Expected '=' after a key in a key/value pair");
        }
        self.i += 1;
        self.blank();
        Ok((key, self.value()?))
    }

    fn key(&mut self) -> Read<Key<'s>> {
        let first = self.key_part()?;
        let mut rest = Vec::new();
        self.blank();
        while self.peek() == b'.' {
            self.i += 1;
            self.blank();
            rest.push(self.key_part()?);
            self.blank();
        }
        Ok(Key { first, rest })
    }

    fn key_part(&mut self) -> Read<Cow<'s, str>> {
        match self.peek() {
            b'"' => self.basic(false),
            b'\'' => self.literal(),
            c if bare(c) => {
                let from = self.i;
                while bare(self.peek()) {
                    self.i += 1;
                }
                Ok(Cow::Borrowed(&self.src[from..self.i]))
            }
            _ => self.bad("Invalid initial character for a key part"),
        }
    }

    // ------------------------------------------------------------------------------------------------ values
    fn value(&mut self) -> Read<Value> {
        match self.peek() {
            b'"' if self.at("\"\"\"") => {
                self.i += 3;
                self.i += self.at("\n") as usize;
                let s = self.basic(true)?.into_owned();
                Ok(Value::String(self.quotes(s, b'"')))
            }
            b'"' => Ok(Value::String(self.basic(false)?.into_owned())),
            b'\'' if self.at("'''") => {
                self.i += 3;
                self.i += self.at("\n") as usize;
                let s = self.until("'''")?.to_owned();
                Ok(Value::String(self.quotes(s, b'\'')))
            }
            b'\'' => Ok(Value::String(self.literal()?.into_owned())),
            b't' if self.at("true") => {
                self.i += 4;
                Ok(Value::Boolean(true))
            }
            b'f' if self.at("false") => {
                self.i += 5;
                Ok(Value::Boolean(false))
            }
            b'[' => self.array(),
            b'{' => self.inline_table(),
            _ => self.scalar(),
        }
    }

    fn array(&mut self) -> Read<Value> {
        self.i += 1;
        let mut out = Vec::new();
        self.blank_lines()?;
        while self.peek() != b']' {
            out.push(self.value()?);
            self.blank_lines()?;
            match self.peek() {
                b']' => break,
                b',' => self.i += 1,
                _ => return self.bad("Unclosed array"),
            }
            self.blank_lines()?;
        }
        self.i += 1;
        Ok(Value::Array(out))
    }

    fn inline_table(&mut self) -> Read<Value> {
        self.i += 1;
        let mut out = Table::new();
        // only a table with a dotted key can reach into a value of its own
        let mut frozen: Vec<Vec<Cow<'s, str>>> = Vec::new();
        self.blank();
        if self.peek() == b'}' {
            self.i += 1;
            return Ok(Value::Table(out));
        }
        loop {
            let (key, value) = self.key_value()?;
            if key.parts().next().is_some() && frozen.iter().any(|f| f.iter().zip(key.parts()).filter(|(a, b)| a == b).count() == f.len()) {
                return self.bad(format!("Cannot mutate immutable namespace {}", tuple(key.parts())));
            }
            let holds = matches!(value, Value::Table(_) | Value::Array(_));
            let Some(t) = nest(&mut out, key.parts().take(key.rest.len()), false) else {
                return self.bad("Cannot overwrite a value");
            };
            let name = key.rest.last().unwrap_or(&key.first);
            match t.entry(name.as_ref()) {
                Entry::Vacant(e) => {
                    e.insert(value);
                }
                Entry::Occupied(_) => return self.bad(format!("Duplicate inline table key {}", name.repr())),
            }
            self.blank();
            match self.peek() {
                b'}' => break,
                b',' => self.i += 1,
                _ => return self.bad("Unclosed inline table"),
            }
            if holds {
                frozen.push(key.parts().cloned().collect());
            }
            self.blank();
        }
        self.i += 1;
        Ok(Value::Table(out))
    }

    /// A string in double quotes, from its opening one (one line) or from its text (`"""`).
    fn basic(&mut self, lines: bool) -> Read<Cow<'s, str>> {
        self.i += !lines as usize;
        let mut out = String::new();
        let mut from = self.i;
        loop {
            let Some(&c) = self.b.get(self.i) else { return self.bad("Unterminated string") };
            match c {
                b'"' if !lines || self.at("\"\"\"") => {
                    let tail = &self.src[from..self.i];
                    self.i += if lines { 3 } else { 1 };
                    if out.is_empty() {
                        return Ok(Cow::Borrowed(tail));
                    }
                    out.push_str(tail);
                    return Ok(Cow::Owned(out));
                }
                b'\\' => {
                    out.push_str(&self.src[from..self.i]);
                    self.escape(lines, &mut out)?;
                    from = self.i;
                }
                b'\t' => self.i += 1,
                b'\n' if lines => self.i += 1,
                0..0x20 | 0x7f => {
                    return self.bad(format!("Illegal character {}", pyjson::string(&(c as char).to_string())));
                }
                _ => self.i += 1,
            }
        }
    }

    fn escape(&mut self, lines: bool, out: &mut String) -> Read<()> {
        let c = self.b.get(self.i + 1).copied().unwrap_or(0);
        // a whole character, so the place named after it is one
        self.i += 1 + self.src[self.i + 1..].chars().next().map_or(0, char::len_utf8);
        if lines && matches!(c, b' ' | b'\t' | b'\n') {
            if c != b'\n' {
                self.blank();
                if self.end() {
                    return Ok(());
                }
                if self.peek() != b'\n' {
                    return self.bad("Unescaped '\\' in a string");
                }
                self.i += 1;
            }
            while matches!(self.peek(), b' ' | b'\t' | b'\n') {
                self.i += 1;
            }
            return Ok(());
        }
        out.push(match c {
            b'b' => '\u{8}',
            b't' => '\t',
            b'n' => '\n',
            b'f' => '\u{c}',
            b'r' => '\r',
            b'"' => '"',
            b'\\' => '\\',
            b'u' | b'U' => {
                let n = if c == b'u' { 4 } else { 8 };
                let hex = self.b.get(self.i..self.i + n).filter(|h| h.iter().all(u8::is_ascii_hexdigit));
                let Some(hex) = hex else { return self.bad("Invalid hex value") };
                let code = hex.iter().fold(0u32, |v, h| v << 4 | (*h as char).to_digit(16).unwrap_or(0));
                self.i += n;
                match char::from_u32(code) {
                    Some(c) => c,
                    None => return self.bad("Escaped character is not a Unicode scalar value"),
                }
            }
            _ => return self.bad("Unescaped '\\' in a string"),
        });
        Ok(())
    }

    fn literal(&mut self) -> Read<Cow<'s, str>> {
        self.i += 1;
        self.until("'").map(Cow::Borrowed)
    }

    /// The text up to `mark` and past it.
    fn until(&mut self, mark: &str) -> Read<&'s str> {
        let from = self.i;
        let Some(n) = self.src[from..].find(mark) else {
            self.i = self.b.len();
            return self.bad(format!("Expected {}", pyjson::string(mark)));
        };
        let text = &self.src[from..from + n];
        let ill = |c: u8| (c < 0x20 && c != b'\t' && !(c == b'\n' && mark.len() == 3)) || c == 0x7f;
        if let Some(k) = text.bytes().position(ill) {
            self.i += k;
            let c = (text.as_bytes()[k] as char).to_string();
            return self.bad(format!("Found invalid character {}", pyjson::string(&c)));
        }
        self.i += n + mark.len();
        Ok(text)
    }

    /// A text of several lines may end in one or two quotes of its own before the three that close it.
    fn quotes(&mut self, mut s: String, q: u8) -> String {
        for _ in 0..2 {
            if self.peek() == q {
                s.push(q as char);
                self.i += 1;
            }
        }
        s
    }

    /// A number, a date or a time.
    fn scalar(&mut self) -> Read<Value> {
        let b = &self.b[self.i.min(self.b.len())..];
        if let Some(n) = date(b).or_else(|| time(b)) {
            let Ok(d) = self.src[self.i..self.i + n].parse() else { return self.bad("Invalid date or datetime") };
            self.i += n;
            return Ok(Value::Datetime(d));
        }
        let radix = match b {
            [b'0', b'x', c, ..] if c.is_ascii_hexdigit() => 16,
            [b'0', b'o', b'0'..=b'7', ..] => 8,
            [b'0', b'b', b'0' | b'1', ..] => 2,
            _ => 10,
        };
        if radix != 10 {
            let n = 2 + digits(&b[2..], radix);
            let v = i64::from_str_radix(&self.src[self.i + 2..self.i + n].replace('_', ""), radix);
            let Ok(v) = v else { return self.bad("Invalid value") };
            self.i += n;
            return Ok(Value::Integer(v));
        }
        let sign = matches!(b.first(), Some(b'+' | b'-')) as usize;
        let mut n = sign
            + match b.get(sign) {
                Some(b'0') => 1,
                Some(b'1'..=b'9') => digits(&b[sign..], 10),
                _ => {
                    let word = b.get(sign..sign + 3).unwrap_or_default();
                    let v = match word {
                        b"inf" => f64::INFINITY,
                        b"nan" => f64::NAN,
                        _ => return self.bad("Invalid value"),
                    };
                    self.i += sign + 3;
                    return Ok(Value::Float(if b[0] == b'-' { -v } else { v }));
                }
            };
        let whole = n;
        if b.get(n) == Some(&b'.') && b.get(n + 1).is_some_and(u8::is_ascii_digit) {
            n += 1 + digits(&b[n + 1..], 10);
        }
        if matches!(b.get(n), Some(b'e' | b'E')) {
            let s = n + 1 + matches!(b.get(n + 1), Some(b'+' | b'-')) as usize;
            if b.get(s).is_some_and(u8::is_ascii_digit) {
                n = s + digits(&b[s..], 10);
            }
        }
        let text = &self.src[self.i..self.i + n];
        let text = if text.contains('_') { Cow::Owned(text.replace('_', "")) } else { Cow::Borrowed(text) };
        let v = if n == whole { text.parse().map(Value::Integer).ok() } else { text.parse().map(Value::Float).ok() };
        let Some(v) = v else { return self.bad("Invalid value") };
        self.i += n;
        Ok(v)
    }
}

/// Puts a filled table where its header says.
fn put_back(root: &mut Table, header: Option<&Key>, here: Table) {
    match header {
        None => *root = here,
        Some(h) => {
            if let Some(t) = nest(root, h.parts(), true) {
                *t = here;
            }
        }
    }
}

fn bare(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'-' || c == b'_'
}

/// How many bytes of `b` are digits, one `_` allowed between two.
fn digits(b: &[u8], radix: u32) -> usize {
    let digit = |c: Option<&u8>| c.is_some_and(|c| (*c as char).is_digit(radix));
    let mut n = 0;
    loop {
        if digit(b.get(n)) {
            n += 1;
        } else if n > 0 && b.get(n) == Some(&b'_') && digit(b.get(n + 1)) {
            n += 2;
        } else {
            return n;
        }
    }
}

/// Two digits in `lo..=hi`.
fn two(b: &[u8], lo: u8, hi: u8) -> bool {
    matches!(b, [a @ b'0'..=b'9', c @ b'0'..=b'9', ..] if (lo..=hi).contains(&((a - b'0') * 10 + c - b'0')))
}

/// The length of a time (`00:32:00.999`) at the start of `b`.
fn time(b: &[u8]) -> Option<usize> {
    let ok = b.len() >= 8 && two(b, 0, 23) && b[2] == b':' && two(&b[3..], 0, 59) && b[5] == b':' && two(&b[6..], 0, 59);
    let frac = |b: &[u8]| b.iter().take_while(|c| c.is_ascii_digit()).count();
    ok.then(|| match b.get(8) {
        Some(b'.') if frac(&b[9..]) > 0 => 9 + frac(&b[9..]),
        _ => 8,
    })
}

/// The length of a date, with its time and offset when it has them.
fn date(b: &[u8]) -> Option<usize> {
    let ok = b.len() >= 10 && b[..4].iter().all(u8::is_ascii_digit) && b[4] == b'-' && two(&b[5..], 1, 12) && b[7] == b'-'
        && two(&b[8..], 1, 31);
    if !ok {
        return None;
    }
    let Some(t) = b.get(10).filter(|c| matches!(c, b'T' | b't' | b' ')).and_then(|_| time(&b[11..])) else { return Some(10) };
    let n = 11 + t;
    let zone = match b.get(n) {
        Some(b'Z' | b'z') => 1,
        Some(b'+' | b'-') if two(&b[n + 1..], 0, 23) && b.get(n + 3) == Some(&b':') && two(&b[n + 4..], 0, 59) => 6,
        _ => 0,
    };
    Some(n + zone)
}
