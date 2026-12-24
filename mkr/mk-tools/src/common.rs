//! What the commands share: how a report is printed, how a command ends, the project it works on, and the small pieces of
//! Python's text and file functions their outputs are made with.
//!
//! A command is `run(args) -> Result<()>`. `Ok` ends the process with 0; [`Failed`] is an error whose report is printed
//! already (a check that failed: 1; a step that broke: 3); [`Usage`] is a mistake of the caller (2), printed as
//! `{"error": ...}`; any other error is a runtime error (3). [`finish`] turns a command's result into the exit code.

use std::fmt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow};
use mk_base::project::Project;
use mk_base::pyjson::{self, Style};
use serde::Serialize;
use serde_json::Value;

/// What `mk --version` says, and what the site's server signs with.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub const CHECK_FAILED: i32 = 1;
pub const USAGE: i32 = 2;
pub const RUNTIME: i32 = 3;

/// JSON files as mk keeps them on the disk.
pub const KEPT: Style = Style::indented(1).utf8();

/// The command's report is printed; the process ends with this code.
#[derive(Debug)]
pub struct Failed(pub i32);

impl fmt::Display for Failed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "the command ended with exit code {}", self.0)
    }
}

impl std::error::Error for Failed {}

/// A mistake in how the command was called, or in the project's files.
#[derive(Debug)]
pub struct Usage(pub String);

impl fmt::Display for Usage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Usage {}

pub fn usage(said: impl fmt::Display) -> anyhow::Error {
    Usage(said.to_string()).into()
}

/// Any error of a step, as a mistake of the caller.
pub trait OrUsage<T> {
    fn or_usage(self) -> Result<T>;
}

impl<T> OrUsage<T> for Result<T> {
    fn or_usage(self) -> Result<T> {
        self.map_err(|e| usage(format_args!("{e:#}")))
    }
}

/// `Ok` for 0, else the error that ends the process with `code`.
pub fn ended(code: i32) -> Result<()> {
    if code == 0 { Ok(()) } else { Err(Failed(code).into()) }
}

/// The exit code of a command's result, its error printed when it is not printed yet.
pub fn finish(result: Result<()>) -> i32 {
    let Err(e) = result else { return 0 };
    if let Some(f) = e.downcast_ref::<Failed>() {
        return f.0;
    }
    let code = if e.is::<Usage>() { USAGE } else { RUNTIME };
    match emit(&serde_json::json!({"error": format!("{e:#}")})) {
        Ok(()) => code,
        Err(_) => RUNTIME,
    }
}

/// Prints a report: JSON, its numbers to six decimals.
pub fn emit<T: Serialize + ?Sized>(report: &T) -> Result<()> {
    use std::io::Write;
    let mut v = serde_json::to_value(report)?;
    pyjson::rounded(&mut v, 6);
    let mut out = std::io::stdout().lock();
    writeln!(out, "{}", pyjson::dumps(&v, KEPT)?)?;
    out.flush()?;
    Ok(())
}

#[derive(clap::Args, Clone, Debug, Default)]
pub struct ProjectArg {
    /// project folder (default: nearest mk.toml above the cwd)
    #[arg(long, value_name = "DIR")]
    pub project: Option<PathBuf>,
}

impl ProjectArg {
    pub fn find(&self) -> Result<Option<Project>> {
        match &self.project {
            Some(p) => Project::load(p).map(Some),
            None => Project::find(None),
        }
        .or_usage()
    }

    pub fn need(&self) -> Result<Project> {
        self.find()?.ok_or_else(|| usage("no mk.toml found here or above (pass --project DIR)"))
    }
}

// ---------------------------------------------------------------------------------------------------------- values
/// Python's `bool(value)`.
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

/// The items of a value that is a list, none of any other.
pub fn items(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], Vec::as_slice)
}

/// A table of a project's data as a list of tables: `[[key]]`, or a single `[key]`.
pub fn tables<'a>(data: &'a toml::Table, key: &str) -> impl Iterator<Item = &'a toml::Table> {
    let v = data.get(key);
    let one = v.and_then(toml::Value::as_table);
    let many = v.and_then(toml::Value::as_array).into_iter().flatten().filter_map(toml::Value::as_table);
    one.into_iter().chain(many)
}

/// A number of a table, whole or not.
pub fn number(v: Option<&toml::Value>) -> Option<f64> {
    v.and_then(|v| v.as_float().or_else(|| v.as_integer().map(|n| n as f64)))
}

/// Python's `round(value, places)`.
pub fn round(v: f64, places: usize) -> f64 {
    mk_base::np::py_round(v, places)
}

// ------------------------------------------------------------------------------------------------------------ text
/// The characters Python's `str.splitlines` ends a line at.
fn ends_line(c: char) -> bool {
    matches!(c, '\n' | '\r' | '\x0b' | '\x0c' | '\x1c'..='\x1e' | '\u{85}' | '\u{2028}' | '\u{2029}')
}

/// `str.splitlines()`: every line without its end, no empty one after the last end.
pub fn splitlines(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(at) = rest.find(ends_line) {
        out.push(&rest[..at]);
        let end = if rest[at..].starts_with("\r\n") { 2 } else { rest[at..].chars().next().map_or(1, char::len_utf8) };
        rest = &rest[at + end..];
    }
    if !rest.is_empty() {
        out.push(rest);
    }
    out
}

/// The first `n` characters of a text.
pub fn head(text: &str, n: usize) -> &str {
    text.char_indices().nth(n).map_or(text, |(at, _)| &text[..at])
}

/// The last `n` characters of a text.
pub fn tail(text: &str, n: usize) -> &str {
    let skip = text.chars().count().saturating_sub(n);
    text.char_indices().nth(skip).map_or("", |(at, _)| &text[at..])
}

/// `re.sub(r"[^\w\-]+", "_", text).strip("_")`
pub fn words(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if c.is_alphanumeric() || c == '-' {
            out.push(c);
        } else if c == '_' || !out.ends_with('_') {
            out.push('_');
        }
    }
    out.trim_matches('_').to_owned()
}

/// `urllib.parse.quote`: a path as part of a URL.
pub fn quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for b in text.bytes() {
        if b.is_ascii_alphanumeric() || b"_.-~/".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// `urllib.parse.unquote`, and with `plus` a query's `+` as a space.
pub fn unquote(text: &str, plus: bool) -> String {
    let b = text.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let hex = |at: usize| b.get(at).and_then(|c| (*c as char).to_digit(16));
        match (b[i], hex(i + 1), hex(i + 2)) {
            (b'%', Some(h), Some(l)) => {
                out.push((h * 16 + l) as u8);
                i += 3;
                continue;
            }
            (b'+', ..) if plus => out.push(b' '),
            (c, ..) => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// `shlex.split`: a command line as a shell takes it apart.
pub fn shell_words(line: &str) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let mut word: Option<String> = None;
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        match c {
            ' ' | '\t' | '\r' | '\n' => out.extend(word.take()),
            '\'' => {
                let w = word.get_or_insert_default();
                loop {
                    match chars.next() {
                        Some('\'') => break,
                        Some(c) => w.push(c),
                        None => return Err(anyhow!("No closing quotation")),
                    }
                }
            }
            '"' => {
                let w = word.get_or_insert_default();
                loop {
                    match chars.next() {
                        Some('"') => break,
                        Some('\\') => match chars.next() {
                            Some(c @ ('"' | '\\')) => w.push(c),
                            Some(c) => w.extend(['\\', c]),
                            None => return Err(anyhow!("No escaped character")),
                        },
                        Some(c) => w.push(c),
                        None => return Err(anyhow!("No closing quotation")),
                    }
                }
            }
            '\\' => word.get_or_insert_default().push(chars.next().ok_or_else(|| anyhow!("No escaped character"))?),
            c => word.get_or_insert_default().push(c),
        }
    }
    out.extend(word);
    Ok(out)
}

// ----------------------------------------------------------------------------------------------------------- files
/// The path's name without its last ending, `""` for none.
pub fn stem(p: &Path) -> String {
    p.file_stem().unwrap_or_default().to_string_lossy().into_owned()
}

pub fn name(p: &Path) -> String {
    p.file_name().unwrap_or_default().to_string_lossy().into_owned()
}

/// The path's ending in small letters, without its dot.
pub fn ending(p: &Path) -> String {
    p.extension().unwrap_or_default().to_string_lossy().to_lowercase()
}

pub fn text(p: &Path) -> String {
    p.display().to_string()
}

pub fn write(p: &Path, data: impl AsRef<[u8]>) -> Result<()> {
    std::fs::write(p, data).with_context(|| p.display().to_string())
}

pub fn read(p: &Path) -> Result<Vec<u8>> {
    std::fs::read(p).with_context(|| p.display().to_string())
}

pub fn make_dir(p: &Path) -> Result<()> {
    std::fs::create_dir_all(p).with_context(|| p.display().to_string())
}

/// Makes the folder a file goes into.
pub fn make_room(p: &Path) -> Result<()> {
    p.parent().map_or(Ok(()), make_dir)
}

/// A JSON file, `None` when it is not there or is not JSON.
pub fn read_json(p: &Path) -> Option<Value> {
    pyjson::loads(&std::fs::read(p).ok()?).ok()
}

/// A file's size and its time in nanoseconds: what cached pieces are named by.
pub fn stamp(p: &Path) -> Result<(u64, u128)> {
    let m = std::fs::metadata(p).with_context(|| p.display().to_string())?;
    let t = m.modified()?.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    Ok((m.len(), t))
}

/// Every file under `root` (links to folders are not followed), sorted; `enter` says which folders are looked into.
pub fn walk(root: &Path, enter: &dyn Fn(&Path) -> bool) -> Vec<PathBuf> {
    fn into(d: &Path, enter: &dyn Fn(&Path) -> bool, out: &mut Vec<PathBuf>) {
        for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
            let p = e.path();
            match e.file_type() {
                Ok(t) if t.is_dir() => {
                    if enter(&p) {
                        into(&p, enter, out);
                    }
                }
                Ok(t) if t.is_file() || p.is_file() => out.push(p),
                _ => {}
            }
        }
    }
    let mut out = Vec::new();
    into(root, enter, &mut out);
    out.sort_unstable();
    out
}

/// `fnmatch.fnmatchcase`
pub fn matches(name: &str, pattern: &str) -> bool {
    fn at(n: &[char], p: &[char]) -> bool {
        let Some(&c) = p.first() else { return n.is_empty() };
        match c {
            '*' => (0..=n.len()).any(|i| at(&n[i..], &p[1..])),
            '?' => !n.is_empty() && at(&n[1..], &p[1..]),
            '[' => {
                let not = p.get(1) == Some(&'!');
                let from = 1 + not as usize;
                // a ] first in the set is one of its characters
                let Some(end) = (from + 1..p.len()).find(|i| p[*i] == ']') else {
                    return n.first() == Some(&'[') && at(&n[1..], &p[1..]);
                };
                let Some(&x) = n.first() else { return false };
                let set = &p[from..end];
                let (mut i, mut held) = (0, false);
                while i < set.len() {
                    if i + 2 < set.len() && set[i + 1] == '-' {
                        held |= set[i] <= x && x <= set[i + 2];
                        i += 3;
                    } else {
                        held |= set[i] == x;
                        i += 1;
                    }
                }
                held != not && at(&n[1..], &p[end + 1..])
            }
            c => n.first() == Some(&c) && at(&n[1..], &p[1..]),
        }
    }
    at(&name.chars().collect::<Vec<_>>(), &pattern.chars().collect::<Vec<_>>())
}

/// `glob.glob`: the paths a pattern of `*`, `?` and `[...]` names, sorted.
pub fn glob(pattern: &Path) -> Vec<PathBuf> {
    let mut found = vec![PathBuf::new()];
    for part in pattern.components() {
        let part = part.as_os_str().to_string_lossy();
        if !part.contains(['*', '?', '[']) {
            found.iter_mut().for_each(|p| p.push(part.as_ref()));
            continue;
        }
        let mut next = Vec::new();
        for d in &found {
            let d = if d.as_os_str().is_empty() { Path::new(".") } else { d };
            for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
                let n = e.file_name().to_string_lossy().into_owned();
                if (part.starts_with('.') || !n.starts_with('.')) && matches(&n, &part) {
                    next.push(e.path());
                }
            }
        }
        found = next;
    }
    found.retain(|p| p.exists());
    found.sort_unstable();
    found
}

// -------------------------------------------------------------------------------------------------------- programs
/// `shutil.which`
pub fn which(program: &str) -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    let runs = |p: &PathBuf| p.metadata().is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0);
    if program.contains('/') {
        return Some(PathBuf::from(program)).filter(runs);
    }
    std::env::split_paths(&std::env::var_os("PATH")?).map(|d| d.join(program)).find(runs)
}

/// Runs a program to its end with nothing on its stdin.
pub fn output(c: &mut Command) -> Result<Output> {
    c.stdin(Stdio::null()).output().with_context(|| c.get_program().to_string_lossy().into_owned())
}

/// This program, to run another of its commands in a process of its own.
pub fn mk() -> Result<Command> {
    Ok(Command::new(std::env::current_exe()?))
}

/// The exit code of a process, a signal as its negative as Python has it.
pub fn code(s: std::process::ExitStatus) -> i32 {
    use std::os::unix::process::ExitStatusExt;
    s.code().unwrap_or_else(|| -s.signal().unwrap_or(1))
}

// ----------------------------------------------------------------------------------------------------------- times
/// Days since 1970 as (year, month, day).
fn civil(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + (m <= 2) as i64, m, doy - (153 * mp + 2) / 5 + 1)
}

fn seconds(t: SystemTime) -> i64 {
    t.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64)
}

/// Now, in UTC: `2026-01-31T12:00:00Z`.
pub fn now() -> String {
    let s = seconds(SystemTime::now());
    let ((y, m, d), t) = (civil(s.div_euclid(86_400)), s.rem_euclid(86_400));
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", t / 3600, t / 60 % 60, t % 60)
}

/// A time as HTTP headers have it: `Sat, 31 Jan 2026 12:00:00 GMT`.
pub fn http_date(t: SystemTime) -> String {
    const DAYS: [&str; 7] = ["Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"];
    const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    let s = seconds(t);
    let (days, t) = (s.div_euclid(86_400), s.rem_euclid(86_400));
    let (y, m, d) = civil(days);
    let (day, month) = (DAYS[days.rem_euclid(7) as usize], MONTHS[m as usize - 1]);
    format!("{day}, {d:02} {month} {y:04} {:02}:{:02}:{:02} GMT", t / 3600, t / 60 % 60, t % 60)
}

/// Now on the clock of this place, as `date` writes `format`.
pub fn local_time(format: &str) -> Result<String> {
    let said = output(Command::new("date").arg(format!("+{format}")))?;
    Ok(String::from_utf8_lossy(&said.stdout).trim().to_owned())
}

// ----------------------------------------------------------------------------------------------------- hash, base64
/// SHA-1 in hex: the names the site's cache and a brief's pictures have always had.
pub fn sha1(data: &[u8]) -> String {
    let mut h: [u32; 5] = [0x6745_2301, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476, 0xC3D2_E1F0];
    let mut block = |b: &[u8]| {
        let mut w = [0u32; 80];
        for (w, c) in w.iter_mut().zip(b.chunks_exact(4)) {
            *w = u32::from_be_bytes([c[0], c[1], c[2], c[3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, w) in w.iter().enumerate() {
            let (f, k) = match i {
                0..20 => ((b & c) | (!b & d), 0x5A82_7999),
                20..40 => (b ^ c ^ d, 0x6ED9_EBA1),
                40..60 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6u32),
            };
            let t = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(*w);
            (e, d, c, b, a) = (d, c, b.rotate_left(30), a, t);
        }
        for (h, v) in h.iter_mut().zip([a, b, c, d, e]) {
            *h = h.wrapping_add(v);
        }
    };
    let whole = data.chunks_exact(64);
    let mut last = whole.remainder().to_vec();
    whole.for_each(&mut block);
    last.push(0x80);
    // the length takes the last eight bytes of a block
    last.resize((last.len() + 8).next_multiple_of(64), 0);
    let end = last.len();
    last[end - 8..].copy_from_slice(&(data.len() as u64 * 8).to_be_bytes());
    last.chunks_exact(64).for_each(&mut block);
    h.iter().map(|v| format!("{v:08x}")).collect()
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn base64(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let v = c.iter().enumerate().fold(0u32, |v, (i, b)| v | (*b as u32) << (16 - 8 * i));
        for i in 0..4 {
            out.push(if i <= c.len() { B64[(v >> (18 - 6 * i) & 63) as usize] as char } else { '=' });
        }
    }
    out
}

/// The bytes of a base64 text, `None` when it is not one.
pub fn unbase64(text: &str) -> Option<Vec<u8>> {
    let b = text.as_bytes();
    if b.len() % 4 != 0 {
        return None;
    }
    let body = text.trim_end_matches('=').as_bytes();
    if b.len() - body.len() > 2 {
        return None;
    }
    let mut out = Vec::with_capacity(body.len() * 3 / 4);
    for c in body.chunks(4) {
        let mut v = 0u32;
        for (i, x) in c.iter().enumerate() {
            v |= (B64.iter().position(|y| y == x)? as u32) << (18 - 6 * i);
        }
        out.extend(&v.to_be_bytes()[1..c.len()]);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The names of cached files and kept pictures come from these: another hash would lose what is on the disk.
    #[test]
    fn hashes_and_base64_are_the_standard_ones() {
        assert_eq!(sha1(b""), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
        assert_eq!(sha1(&[b'a'; 55]), "c1c8bbdc22796e28c0e15163d20899b65621d65a");
        assert_eq!(sha1(&[b'a'; 56]), "c2db330f6083854c99d4b5bfb6e8f29f201be699");
        assert_eq!(sha1(&[b'a'; 64]), "0098ba824b5c16427bd7a1122a5a442a25ec644d");
        for n in 0..5 {
            let data = &[250u8, 3, 99, 0, 7][..n];
            assert_eq!(unbase64(&base64(data)).as_deref(), Some(data));
        }
        assert_eq!(base64(b"ab"), "YWI=");
        assert_eq!(unbase64("YW!="), None);
    }

    #[test]
    fn times_are_the_calendar_s() {
        let t = UNIX_EPOCH + std::time::Duration::from_secs(1_709_210_096);
        assert_eq!(http_date(t), "Thu, 29 Feb 2024 12:34:56 GMT");
    }

    #[test]
    fn patterns_and_shell_words() {
        assert!(matches("lit.meshes/a/matrix", "lit.*[!y]") && matches("b]", "?[]]") && !matches("abc", "a[0-9]c"));
        assert_eq!(shell_words(r#"a 'b c' "d\"e" f\ g """#).unwrap(), ["a", "b c", "d\"e", "f g", ""]);
        assert!(shell_words("a 'b").is_err());
        assert_eq!(splitlines("a\r\nb\n\nc"), ["a", "b", "", "c"]);
    }
}
