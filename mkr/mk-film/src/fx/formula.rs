//! A frame effect written as a file of the project: WGSL, a colour for every pixel, with `//@` lines that say what it
//! takes and how it is put together:
//!
//! ```text
//! //@ value amp = 6.0                 a value with its default: a number, [x, y] (to 4 numbers) or a "#colour"
//! //@ read next                       a picture the entry must give (`read next = ...`: its default; false: none)
//! //@ plane edge /2 from in, next     a plane of its own at half the size; the code under it is `fn pixel(p, old)`
//! //@ blur edge 3.0                   that plane blurred, px at 1080 on the short side
//! //@ out from in, edge               the picture it leaves, drawn last
//! ```
//!
//! What stands before the first plane is shared by all of them.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::OnceLock;

use anyhow::{Result, anyhow, bail};
use mk_base::palette::Palette;
use mk_base::pyjson::{self, Repr};
use mk_base::tomllib;
use mkr_post::fx::Op;
use mkr_post::fx::recipe::{File, Past, Recipe, Step as Drawn};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::chk::{self, Any, Chk, Ge, In, Map, num, whole};
use super::run::{Film, Setup, once};
use super::{At, Clock, FrameFx, Fx, Plan, Point, Spec};

#[derive(Debug, Clone, Deserialize)]
pub struct Formula {
    pub file: String,
    #[serde(with = "listed")]
    pub values: Vec<(String, Given)>,
    #[serde(with = "listed")]
    pub reads: Vec<(String, Read)>,
    pub shared: String,
    pub steps: Vec<Step>,
    /// The clip's last frame.
    #[serde(default)]
    pub last: Option<i64>,
}

/// A table as a list, in its own order.
mod listed {
    use serde::Deserialize;
    use serde::de::{DeserializeOwned, Deserializer, Error};

    pub fn deserialize<'de, T: DeserializeOwned, D: Deserializer<'de>>(d: D) -> Result<Vec<(String, T)>, D::Error> {
        let m = serde_json::Map::deserialize(d)?;
        m.into_iter().map(|(k, v)| Ok((k, T::deserialize(v).map_err(D::Error::custom)?))).collect()
    }
}

/// A value: how many numbers, and what they are: a scene point's place, or keyed over clip seconds.
#[derive(Debug, Clone, Deserialize)]
pub struct Given {
    pub width: usize,
    #[serde(default)]
    pub point: Option<String>,
    #[serde(default)]
    pub keys: Vec<(f64, Vec<f64>)>,
}

/// What a plane shows: nothing, a picture file, a value's last frames, or a frame of the cut (or the figure there).
#[derive(Debug, Clone, Deserialize)]
pub struct Read {
    #[serde(default)]
    pub none: bool,
    #[serde(default)]
    pub picture: Option<String>,
    #[serde(default)]
    pub value: Option<String>,
    #[serde(default)]
    pub frames: u32,
    #[serde(default)]
    pub figure: bool,
    /// Frames before the one drawn.
    #[serde(default)]
    pub back: Option<i64>,
    /// The frame it begins on, and how many it runs on a frame.
    #[serde(default)]
    pub frame: Option<i64>,
    #[serde(default)]
    pub play: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Step {
    Blur { blur: String, sigma: f64 },
    Plane { plane: String, size: u32, reads: Vec<String>, code: String },
}

/// What every formula is given besides its own values.
const BUILTIN: [&str; 9] = ["t", "u", "n", "left", "w", "h", "px", "since", "count"];
/// `since` before the first hit, seconds.
const NEVER: f64 = 1e6;
/// Words of the language and of mkr-post's helpers that a value or a plane may not be called.
const TAKEN: &str = "p old pixel in out alias break case const continue default discard else enable false fn for if let loop override return \
struct switch true var while from cast on of get set target final active as auto await common do enum export extern filter \
handle import macro match mod move mut new null pass private pub ref self shared sizeof static super this type union \
unless use using virtual where with yield bool f32 i32 u32 f16 vec2 vec3 vec4 abs acos all any asin atan atan2 ceil \
clamp cos cross degrees distance dot exp exp2 floor fma fract length log log2 max min mix modf normalize pow radians \
reflect round select sign sin smoothstep sqrt step tan trunc unit3 luma_of to_hsv from_hsv mirrored wrapped bell \
within between arc_of rounded cubic_weights shaded over body formula tail";
const WORDS: [&str; 3] = ["figure", "before", "after"];
const MIX: &str = "return vec4<f32>(in_(p).xyz * (1.0 - s) + old.xyz * s, old.w);";

impl Spec for Formula {
    const KEYS: &'static [&'static str] = &["every", "file", "lane", "min_db", "objects", "reads", "times", "values"];

    fn defaults() -> Value {
        json!({"values": {}, "reads": {}, "objects": null, "times": null, "lane": null, "min_db": null, "every": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        let f = c.spec.get("file").cloned().unwrap_or(Value::Null);
        let (name, text) = (f.get("name").and_then(Value::as_str), f.get("text").and_then(Value::as_str));
        let (Some(name), Some(text)) = (name, text) else {
            let why = f.get("error").and_then(Value::as_str).map_or(String::new(), |e| format!(": {e}"));
            let shown = if f.is_object() { name.unwrap_or("None").to_owned() } else { f.repr() };
            return Err(c.fail(format_args!("file = {shown}{why}: a formula file (WGSL)")));
        };
        let what = format!("{} {name}", c.what);
        let got = parse(text, &what)?;
        for (key, word, takes) in [("values", "value", &got.values), ("reads", "read", &got.reads)] {
            let Some(given) = c.get(key).as_object() else { bail!("{what}: {key} = {}: a table", c.repr(key)) };
            if let Some(n) = given.keys().find(|n| !takes.contains_key(*n)) {
                let have: Vec<&str> = takes.keys().map(String::as_str).collect();
                let have = if have.is_empty() { "none".to_owned() } else { have.join(", ") };
                bail!("{what}: no {word} {} (it takes {have})", n.repr());
            }
        }
        let mut values = Map::new();
        for (n, d) in &got.values {
            let width = flat(d, None, c.pal, &format!("{what} value {n}"))?.len();
            let given = value(c.get("values").get(n).unwrap_or(d), width, c.pal, &format!("{what} values.{n}"))?;
            let mut v = Map::new();
            v.insert("width".into(), width.into());
            v.extend(given);
            values.insert(n.clone(), v.into());
        }
        let mut reads = Map::new();
        for (n, d) in &got.reads {
            let v = c.get("reads").get(n).unwrap_or(d);
            if v.is_null() {
                bail!("{what}: reads.{n} is not given");
            }
            let r = read(v, &values, &format!("{what} reads.{n}"))?;
            if r.get("figure") == Some(&json!(true)) && !truthy(c.get("objects")) {
                bail!("{what}: reads.{n} is a figure's coverage: give its `objects`");
            }
            reads.insert(n.clone(), r);
        }
        let objects = c.get("objects").clone();
        if !objects.is_null() {
            let Some(names) = chk::names(&objects).filter(|n| !n.is_empty() && n.iter().all(|o| !o.is_empty())) else {
                bail!("{what}: objects = {}: object patterns, a list or one", objects.repr());
            };
            c.set("objects", names);
        }
        if !c.is_none("times") {
            let Some(times) = c.get("times").as_array().filter(|_| c.is_none("lane")) else {
                bail!("{what}: `times` is a list of clip seconds, instead of a `lane`");
            };
            let mut t = times.iter().map(|t| num(t, &format!("{what} times"), Any)).collect::<Result<Vec<_>>>()?;
            t.sort_by(f64::total_cmp);
            c.set("times", t);
        }
        if !c.is_none("min_db") {
            let v = num(c.get("min_db"), &format!("{what} min_db"), Any)?;
            c.set("min_db", v);
        }
        let every = whole(c.get("every"), &format!("{what} every"), Ge(1.0))?;
        c.set("every", every);
        c.set("file", name);
        c.set("values", values);
        c.set("reads", reads);
        c.set("shared", got.shared);
        c.set("steps", serde_json::to_value(got.steps)?);
        Ok(())
    }

    fn timed(m: &mut Map, clock: &Clock) -> Result<()> {
        let what = format!("fx {} (formula {})", m["index"], m["file"].as_str().unwrap_or_default());
        let of = |k: &str| m[k].as_i64().unwrap_or(0);
        let (f0, f1) = (of("f0"), of("f1"));
        for (n, r) in m.get_mut("reads").and_then(Value::as_object_mut).into_iter().flatten() {
            let Some(r) = r.as_object_mut() else { continue };
            let from = r.get("start").map(|s| f0 + s.as_i64().unwrap_or(0)).or_else(|| r.get("end").map(|e| f1 + e.as_i64().unwrap_or(0)));
            if let Some(g) = from {
                // past an end of the clip it is the loop's other end
                let g = clock.last_frame.map_or(g, |last| clock.frame0 + (g - clock.frame0).rem_euclid(last + 1 - clock.frame0));
                r.insert("frame".into(), g.into());
            }
            if let Some(at) = r.get("at").and_then(Value::as_f64) {
                let g = clock.frame(at);
                if clock.last_frame.is_some_and(|last| g > last) {
                    bail!("{what}: reads.{n} = {} s lies past the clip", pyjson::g(at));
                }
                r.insert("frame".into(), g.into());
            }
        }
        m.insert("last".into(), clock.last_frame.into());
        Ok(())
    }
}

impl Plan for Formula {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        if s <= 0.0 {
            return Ok(true);
        }
        let (mut files, mut steps) = (Vec::new(), Vec::new());
        for (name, r) in &self.reads {
            let to = Cow::Owned(name.clone());
            if let Some(v) = &r.value {
                steps.push(Drawn::Put { to, size: [r.frames, 1], data: self.past(cx, fx, v, r.frames, frame)? });
                continue;
            }
            if r.none {
                steps.push(Drawn::Put { to, size: [1, 1], data: vec![[0.0; 4]] });
                continue;
            }
            let mut before = Vec::new();
            files.push(if let Some(p) = &r.picture {
                let Film::Any(kept) = cx.film(fx) else { return Ok(false) };
                let Some(kept) = kept.downcast_ref::<Pictures>().and_then(|k| k.get(p)) else { return Ok(false) };
                let (path, size) = once(kept, || picture(cx, p))?;
                File::Floats(path.clone(), *size)
            } else {
                let g = self.shown(fx, r, frame, cx.frame0).unwrap_or(frame);
                if r.figure {
                    File::Cover(cx.figure(fx, 0, g)?)
                } else {
                    let (of, ops) = cx.reached(fx, g)?;
                    before = ops;
                    File::Picture(cx.frame(of).ok_or_else(|| {
                        super::missing(format!("fx {} (formula {}): frame {of} is not rendered", fx.index, self.file))
                    })?)
                }
            });
            steps.push(Drawn::Read { file: files.len() - 1, to: to.clone() });
            if !before.is_empty() {
                steps.push(Drawn::Ops { on: to, ops: before, first: None });
            }
        }
        let mut hit = cx.times(fx).iter().filter(|h| **h <= t + 1e-4);
        let count = hit.clone().count();
        let since = hit.next_back().map_or(NEVER, |h| (t - h).max(0.0));
        let [w, h] = cx.wh();
        let given = [t, fx.progress(frame), (frame - fx.f0) as f64, (fx.f1 - 1 - frame) as f64, w, h, cx.px, since, count as f64];
        let mut values: Vec<(Cow<str>, f32)> = BUILTIN.iter().zip(given).map(|(n, v)| (format!("v_{n}").into(), v as f32)).collect();
        for (n, v) in &self.values {
            values.extend(names(n, v.width).into_iter().zip(self.value(cx, fx, n, frame)?).map(|(k, x)| (k.into(), x as f32)));
        }
        for st in &self.steps {
            match st {
                Step::Blur { blur, sigma } => {
                    let size = self.steps.iter().find_map(|q| match q {
                        Step::Plane { plane, size, .. } if plane == blur => Some(f64::from(*size)),
                        _ => None,
                    });
                    steps.push(Drawn::Blur { plane: blur.clone().into(), sigma: [sigma * cx.px / size.unwrap_or(1.0); 2], past: Past::Edge });
                }
                Step::Plane { plane, size, reads, code } => steps.push(Drawn::Formula {
                    to: plane.clone().into(),
                    size: Some(cx.size.map(|v| v.div_ceil(*size))),
                    area: None,
                    reads: reads.iter().map(|r| r.clone().into()).collect(),
                    values: values.clone(),
                    code: self.code(code).into(),
                }),
            }
        }
        if s < 1.0 {
            steps.push(Drawn::Formula {
                to: "out".into(),
                size: None,
                area: None,
                reads: vec!["in".into()],
                values: vec![("s".into(), s as f32)],
                code: MIX.into(),
            });
        }
        out.push(Op::Recipe(Recipe { files, steps, of: Some(format!("fx {} (formula {})", fx.index, self.file)) }));
        Ok(true)
    }

    fn prepare(&self, _: &Setup, _: &Fx) -> Result<Film> {
        let pictures: Pictures = self.reads.iter().filter_map(|(_, r)| Some((r.picture.clone()?, OnceLock::new()))).collect();
        Ok(Film::Any(Box::new(pictures)))
    }

    fn sources(&self, fx: &Fx, at: &At, out: &mut Vec<i64>) -> Result<()> {
        for g in self.reads.iter().filter_map(|(_, r)| self.shown(fx, r, at.frame, at.frame0)) {
            if g != at.frame && !out.contains(&g) {
                out.push(g);
            }
        }
        Ok(())
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        let point = |(i, (_, v)): (usize, &(String, Given))| v.point.as_ref().map(|e| Point { tail: format!("v{i}"), expr: e.clone() });
        out.extend(self.values.iter().enumerate().filter_map(point));
    }

    fn uses_figure(&self, _: &Fx) -> bool {
        self.reads.iter().any(|(_, r)| r.figure)
    }

    fn holds(&self) -> bool {
        self.reads.iter().any(|(_, r)| !r.figure && (r.back.is_some() || r.frame.is_some()))
    }

    fn points_before(&self) -> bool {
        false
    }
}

impl Formula {
    /// The cut's frame a read shows on `frame`, kept inside the clip.
    fn shown(&self, fx: &Fx, r: &Read, frame: i64, frame0: i64) -> Option<i64> {
        let run = |g: i64| g + (r.play * (frame - fx.f0) as f64 + 1e-6).floor() as i64;
        let g = r.back.map(|b| frame - b).or_else(|| r.frame.map(run))?;
        Some(self.last.map_or(g, |last| g.min(last)).max(frame0))
    }

    /// A value's numbers on `frame`; a scene point's as fractions of the frame.
    fn value(&self, cx: &FrameFx, fx: &Fx, name: &str, frame: i64) -> Result<Vec<f64>> {
        let Some(i) = self.values.iter().position(|(n, _)| n == name) else { return Ok(Vec::new()) };
        let v = &self.values[i].1;
        if v.point.is_none() {
            return Ok(keyed(&v.keys, cx.t(frame)));
        }
        let nth = self.values[..i].iter().filter(|(_, v)| v.point.is_some()).count();
        let ([x, y], _) = cx.point(fx, nth, frame)?;
        let [w, h] = cx.wh();
        Ok(vec![(x + 0.5) / w, (y + 0.5) / h])
    }

    /// A value's last `n` frames as pixels, the newest first; a scene point's stop at the span's first frame.
    fn past(&self, cx: &FrameFx, fx: &Fx, name: &str, n: u32, frame: i64) -> Result<Vec<[f32; 4]>> {
        let point = self.values.iter().any(|(k, v)| k == name && v.point.is_some());
        let first = if point { fx.f0 } else { cx.frame0 };
        (0..i64::from(n)).map(|j| {
            let v = self.value(cx, fx, name, (frame - j).max(first))?;
            Ok(std::array::from_fn(|i| v.get(i).map_or(0.0, |x| *x as f32)))
        }).collect()
    }

    /// A plane's formula for mkr-post: what it is given put where the file's own functions see it, the same text on every
    /// frame.
    fn code(&self, own: &str) -> String {
        const KIND: [&str; 4] = ["f32", "vec2<f32>", "vec3<f32>", "vec4<f32>"];
        let all = || BUILTIN.iter().map(|n| (*n, 1)).chain(self.values.iter().map(|(n, v)| (n.as_str(), v.width)));
        let mut rows: Vec<String> = all().map(|(n, k)| format!("{n} = {}({});", KIND[k - 1], names(n, k).join(", "))).collect();
        rows.extend(["return pixel(p, old);".to_owned(), "}".to_owned()]);
        rows.extend(all().map(|(n, k)| format!("var<private> {n}: {};", KIND[k - 1])));
        rows.extend([self.shared.clone(), own.to_owned(), "fn tail() {".to_owned()]);
        rows.join("\n")
    }
}

/// The pictures a formula reads, each as numbers mkr-post keeps, made on the first frame that shows it.
type Pictures = HashMap<String, OnceLock<(String, [u32; 2])>>;

/// What a value's numbers are handed over as.
fn names(name: &str, width: usize) -> Vec<String> {
    if width == 1 { vec![format!("v_{name}")] } else { (0..width).map(|i| format!("v_{name}_{i}")).collect() }
}

/// Keyed numbers at `t`: linear between their keys, held outside them.
fn keyed(keys: &[(f64, Vec<f64>)], t: f64) -> Vec<f64> {
    if t <= keys[0].0 {
        return keys[0].1.clone();
    }
    for w in keys.windows(2) {
        let ((t0, a), (t1, b)) = (&w[0], &w[1]);
        if t < *t1 {
            let k = (t - t0) / (t1 - t0);
            return a.iter().zip(b).map(|(x, y)| x + (y - x) * k).collect();
        }
    }
    keys[keys.len() - 1].1.clone()
}

/// The picture file `path`, of any size, as numbers mkr-post keeps.
fn picture(cx: &FrameFx, path: &str) -> Result<(String, [u32; 2])> {
    let im = mk_base::picture::open(path)?.into_rgba8();
    let size = [im.width(), im.height()];
    Ok((cx.put(format_args!("formula-{path}"), im.into_raw().into_iter().map(|v| f32::from(v) / 255.0).collect())?, size))
}

fn truthy(v: &Value) -> bool {
    !(v.is_null() || v.as_str() == Some("") || v.as_array().is_some_and(Vec::is_empty) || *v == json!(false))
}

/// What a formula file says it takes and how it is put together.
struct Parsed {
    values: Map,
    reads: Map,
    shared: String,
    steps: Vec<Step>,
}

fn word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// The words of a text that are followed by an opening bracket, each with where it begins and ends.
fn calls(code: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut from = None;
    for (i, c) in code.char_indices().chain([(code.len(), ' ')]) {
        match (from, word(c)) {
            (None, true) => from = Some(i),
            (Some(a), false) => {
                from = None;
                if code[i..].trim_start().starts_with('(') {
                    out.push((a, i));
                }
            }
            _ => {}
        }
    }
    out
}

fn parse(text: &str, what: &str) -> Result<Parsed> {
    let mut got = Parsed { values: Map::new(), reads: Map::new(), shared: String::new(), steps: Vec::new() };
    let mut planes = vec!["in".to_owned()];
    let mut code: Vec<&str> = Vec::new();
    let free = |n: &str, line: usize, got: &Parsed, planes: &[String]| {
        let plain = n.starts_with(|c: char| c.is_ascii_lowercase()) && n.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_');
        let taken = BUILTIN.contains(&n) || TAKEN.split_whitespace().any(|w| w == n) || got.values.contains_key(n) || got.reads.contains_key(n)
            || planes.iter().any(|p| p == n);
        if plain && !taken {
            return Ok(());
        }
        bail!("{what} line {line}: {} is no name for a value or a plane (small letters, digits and _, given once, no word of WGSL's)", n.repr())
    };
    let close = |got: &mut Parsed, code: &mut Vec<&str>| {
        let text = code.join("\n");
        code.clear();
        match got.steps.last_mut() {
            Some(Step::Plane { code, .. }) => *code = text,
            None => got.shared = text,
            Some(Step::Blur { .. }) if text.trim().is_empty() => {}
            Some(Step::Blur { .. }) => bail!("{what}: code after a blur belongs to no plane"),
        }
        Ok(())
    };
    let bare = |s: &str| s.split('#').next().unwrap_or_default().trim().to_owned();
    for (i, row) in text.lines().enumerate().map(|(i, r)| (i + 1, r)) {
        let Some(said) = row.trim_start().strip_prefix("//@") else {
            code.push(row);
            continue;
        };
        let (key, rest) = said.trim().split_once(' ').unwrap_or((said.trim(), ""));
        let rest = rest.trim();
        match key {
            "value" | "read" => {
                let (n, v) = rest.split_once('=').map_or((bare(rest), None), |(n, v)| (n.trim().to_owned(), Some(v.trim())));
                free(&n, i, &got, &planes)?;
                if key == "value" && v.is_none() {
                    bail!("{what} line {i}: value {n} has no default");
                }
                let v = match v {
                    None => Value::Null,
                    Some(v) => {
                        let t = tomllib::loads(&format!("v = {v}")).map_err(|e| anyhow!("{what} line {i}: {}: {e}", v.repr()))?;
                        t.get("v").map_or(Value::Null, pyjson::from_toml)
                    }
                };
                (if key == "value" { &mut got.values } else { &mut got.reads }).insert(n, v);
            }
            "plane" | "out" => {
                close(&mut got, &mut code)?;
                let said = if key == "plane" { bare(rest) } else { format!("out {}", bare(rest)) };
                let Some((name, size, reads)) = plane(said.trim()) else {
                    bail!("{what} line {i}: expected `plane NAME [/K] from A, B` or `out from A, B`");
                };
                if let Some(r) = reads.iter().find(|r| !planes.contains(r) && !got.reads.contains_key(*r)) {
                    bail!("{what} line {i}: reads {}: no picture or plane of that name above it", r.repr());
                }
                if key == "plane" {
                    free(&name, i, &got, &planes)?;
                    planes.push(name.clone());
                }
                got.steps.push(Step::Plane { plane: name, size, reads, code: String::new() });
            }
            "blur" => {
                close(&mut got, &mut code)?;
                let rest = bare(rest);
                let mut parts = rest.split_whitespace();
                let px = |s: &str| s.parse::<f64>().ok().filter(|_| s.bytes().all(|b| b.is_ascii_digit() || b == b'.'));
                let of = (parts.next(), parts.next().and_then(px), parts.next());
                let (Some(name), Some(sigma), None) = of else { bail!("{what} line {i}: expected `blur PLANE px` of a plane above it") };
                if !planes[1..].iter().any(|p| p == name) {
                    bail!("{what} line {i}: expected `blur PLANE px` of a plane above it");
                }
                got.steps.push(Step::Blur { blur: name.to_owned(), sigma });
            }
            w => bail!("{what} line {i}: {} is none of value, read, plane, blur, out", w.repr()),
        }
    }
    close(&mut got, &mut code)?;
    let outs = got.steps.iter().filter(|s| matches!(s, Step::Plane { plane, .. } if plane == "out")).count();
    if outs != 1 || !matches!(got.steps.last(), Some(Step::Plane { plane, .. }) if plane == "out") {
        bail!("{what}: a formula ends with its one `//@ out from ...`");
    }
    for s in &mut got.steps {
        let Step::Plane { plane, reads, code, .. } = s else { continue };
        let found = calls(code);
        let draws = found.iter().any(|(a, b)| &code[*a..*b] == "pixel" && code[..*a].trim_end().strip_suffix("fn").is_some_and(|h| !h.ends_with(word)) && !code[..*a].ends_with("fn"));
        if !draws {
            bail!("{what}: {plane} has no `fn pixel(p: vec2<i32>, old: vec4<f32>) -> vec4<f32>`");
        }
        // mkr-post binds what a formula reads, no more
        let used = |r: &str| {
            let (stem, ends): (&str, &[&str]) = if r == "in" { ("in_", &["", "at", "in", "or", "cubic", "size"]) } else { (r, &["", "_at", "_in", "_or", "_cubic", "_size"]) };
            found.iter().any(|(a, b)| code[*a..*b].strip_prefix(stem).is_some_and(|e| ends.contains(&e)))
        };
        let mut kept: Vec<String> = Vec::new();
        for r in reads.iter().filter(|r| used(r)) {
            if !kept.contains(r) {
                kept.push(r.clone());
            }
        }
        *reads = kept;
        // as mkr-post calls them
        for (a, b) in found.into_iter().rev() {
            if let Some(end) = code[a..b].strip_prefix("in_").filter(|e| ["at", "in", "or", "cubic", "size"].contains(e)).map(str::to_owned) {
                code.replace_range(a..b, &format!("in__{end}"));
            }
        }
    }
    Ok(got)
}

/// `NAME [/K] [from A, B]`.
fn plane(said: &str) -> Option<(String, u32, Vec<String>)> {
    let end = said.find(|c| !word(c)).unwrap_or(said.len());
    let (name, mut rest) = (&said[..end], said[end..].trim_start());
    if name.is_empty() || name == "from" && !rest.is_empty() && !rest.starts_with(['/']) && !rest.starts_with("from") {
        return None;
    }
    let mut size = 1;
    if let Some(r) = rest.strip_prefix('/') {
        let r = r.trim_start();
        let end = r.find(|c: char| !c.is_ascii_digit()).unwrap_or(r.len());
        size = r[..end].parse().ok()?;
        rest = r[end..].trim_start();
    }
    if rest.is_empty() {
        return Some((name.to_owned(), size, Vec::new()));
    }
    let list = rest.strip_prefix("from").filter(|r| r.starts_with(char::is_whitespace))?;
    Some((name.to_owned(), size, list.split(',').map(str::trim).filter(|r| !r.is_empty()).map(str::to_owned).collect()))
}

/// One value as a list of numbers, as many as its default has (`like`; None: any).
fn flat(v: &Value, like: Option<usize>, pal: &Palette, what: &str) -> Result<Vec<f64>> {
    let out = match v {
        Value::Bool(b) => vec![f64::from(u8::from(*b))],
        Value::String(_) => chk::colour(v, pal, what)?.to_vec(),
        Value::Array(a) => {
            if !(2..=4).contains(&a.len()) {
                bail!("{what} = {}: 2 to 4 numbers", v.repr());
            }
            a.iter().map(|x| num(x, what, Any)).collect::<Result<_>>()?
        }
        v => vec![num(v, what, Any)?],
    };
    match like {
        Some(n) if n != out.len() => {
            let wants = match n {
                1 => "a number".to_owned(),
                3 => "3 numbers (or a colour)".to_owned(),
                n => format!("{n} numbers"),
            };
            bail!("{what} = {}: expected {wants}", v.repr())
        }
        _ => Ok(out),
    }
}

/// An entry's value: `{point}`, or `{keys: [[t, [numbers]], ...]}`, held or keyed over clip seconds.
fn value(v: &Value, like: usize, pal: &Palette, what: &str) -> Result<Map> {
    let one = |k: &str, v: Value| Map::from_iter([(k.to_owned(), v)]);
    if v.is_object() {
        if like != 2 {
            bail!("{what} = {}: a scene point is for a value of 2 numbers", v.repr());
        }
        return Ok(one("point", chk::center(v, what)?["expr"].clone()));
    }
    let rows: Option<Vec<&Vec<Value>>> = v.as_array().filter(|a| !a.is_empty()).and_then(|a| a.iter().map(Value::as_array).collect());
    let Some(rows) = rows else { return Ok(one("keys", json!([[0.0, flat(v, Some(like), pal, what)?]]))) };
    if rows.iter().any(|k| k.len() != 2) {
        bail!("{what}: keys are [[t, value], ...]");
    }
    let mut keys = rows.iter().map(|k| Ok((num(&k[0], what, Any)?, flat(&k[1], Some(like), pal, what)?))).collect::<Result<Vec<_>>>()?;
    keys.sort_by(|a, b| a.0.total_cmp(&b.0));
    if keys.windows(2).any(|w| w[0].0 == w[1].0) {
        bail!("{what}: two keys at the same second");
    }
    Ok(one("keys", json!(keys)))
}

/// An entry's read: a clip second (the cut's frame there), `{at}`, `{start}` or `{end}` (so many frames after the span's
/// first, or after the frame that follows it), all three with `play` (frames it runs on a frame), or `{back}` (so many
/// frames before this one), each with `figure = true` the coverage of `objects` there; "before" and "after" (the frames
/// either side of the span), "figure" (hers now), a picture file, `{value, frames}` (the last frames of a value, the newest
/// first), or false: nothing.
fn read(v: &Value, values: &Map, what: &str) -> Result<Value> {
    let v = match v.as_str() {
        _ if *v == json!(false) => return Ok(json!({"none": true})),
        Some("figure") => &json!({"back": 0, "figure": true}),
        Some("before") => &json!({"start": -1}),
        Some("after") => &json!({"end": 0}),
        Some(p) => return Ok(json!({ "picture": p })),
        None => v,
    };
    let Some(m) = v.as_object() else { return Ok(json!({"figure": false, "at": num(v, what, Ge(0.0))?, "play": 0.0})) };
    if m.len() == 2 && m.contains_key("value") && m.contains_key("frames") {
        if !m["value"].as_str().is_some_and(|n| values.contains_key(n)) {
            let mut have: Vec<&str> = values.keys().map(String::as_str).collect();
            have.sort_unstable();
            let have = if have.is_empty() { "none".to_owned() } else { have.join(", ") };
            bail!("{what}: no value {} (have {have})", m["value"].repr());
        }
        return Ok(json!({"value": m["value"], "frames": whole(&m["frames"], &format!("{what} frames"), In(1.0, 600.0))?}));
    }
    let known = ["at", "start", "end", "play", "back", "figure"];
    let when: Vec<&str> = ["at", "start", "end", "back"].into_iter().filter(|k| m.contains_key(*k)).collect();
    let figure = m.get("figure").map_or(Some(false), Value::as_bool);
    let (Some(figure), [k], false) = (figure, when.as_slice(), chk::extra(m, &known).is_some() || m.contains_key("play") && m.contains_key("back")) else {
        let words = WORDS.map(|w| w.repr()).join(", ");
        bail!("{what} = {}: expected a clip second, {{at}}, {{start}}, {{end}} (with play), {{back}} (with figure = true: the coverage of \
               `objects`), {words}, a PNG, {{value, frames}} or false", v.repr());
    };
    let at = format!("{what} {k}");
    if *k == "back" {
        return Ok(json!({"figure": figure, "back": whole(&m["back"], &at, In(0.0, 600.0))?}));
    }
    let n = if *k == "at" { json!(num(&m["at"], &at, Ge(0.0))?) } else { json!(whole(&m[*k], &at, Any)?) };
    let play = num(m.get("play").unwrap_or(&json!(0.0)), &format!("{what} play"), Any)?;
    Ok(json!({"figure": figure, *k: n, "play": play}))
}
