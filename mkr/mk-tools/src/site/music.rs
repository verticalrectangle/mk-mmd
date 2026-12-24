//! A project's music as the site's timeline draws it (docs/design.md: The site), all in clip seconds: the clip's audio (the
//! `[audio]` file cut to the clip, kept as WAV in the site cache), the timeline's beats, bars and onsets, its words by (line,
//! word) and their times (never their text), the hits the project keeps (`[audio] hits`: named lists of hit times, `lanes`
//! picks and orders them), and the cut with its effects (transitions, inserts, glitches, frame effects, medium shifts,
//! freezes, rings, texts). What cannot be read is named in `problems` and the rest is still shown.

use std::path::Path;
use std::process::Command;

use anyhow::{Result, bail};
use mk_base::palette;
use mk_base::project::Project;
use mk_base::pyjson::{self, Repr, Style};
use mk_film::cut::look::Look;
use mk_film::cut::{CutPlan, medium, rings, spans};
use serde_json::{Map, Value, json};
use toml::{Table, Value as Toml};

use crate::brief::TIMELINE;
use crate::common::{code, items, make_room, number, output, read_json, round, sha1, stamp, stem, tail, tables, text, which};

/// A list of hits as `{t, db}` sorted by time (db null for a bare time), or `None` when it is not one.
fn hits(raw: &Value) -> Option<Vec<Value>> {
    let one = |x: &Value| {
        let (t, db) = match x.as_f64() {
            Some(t) => (t, None),
            None => (x["t"].as_f64()?, x["db"].as_f64()),
        };
        Some((round(t, 4), db.map(|d| round(d, 1))))
    };
    let mut out: Vec<(f64, Option<f64>)> = raw.as_array()?.iter().map(one).collect::<Option<_>>()?;
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    Some(out.into_iter().map(|(t, db)| json!({"t": t, "db": db})).collect())
}

/// A word of the timeline: its line and its place there, counted from 1, and its times.
struct Word {
    line: i64,
    word: i64,
    start: f64,
    end: f64,
}

fn words(tl: &Value) -> Vec<Word> {
    let lines = items(&tl["lines"]).iter().zip(1..);
    let all = lines.flat_map(|(l, line)| items(&l["words"]).iter().zip(1..).map(move |(w, word)| (line, word, w)));
    all.filter_map(|(line, word, w)| {
        Some(Word { line, word, start: round(w["start"].as_f64()?, 4), end: round(w["end"].as_f64()?, 4) })
    })
    .collect()
}

// ----------------------------------------------------------------------------------------------------- the texts
/// `over` laid over `base`: tables key by key, anything else replaced.
fn merged(base: &Table, over: &Table) -> Table {
    let mut out = base.clone();
    for (k, v) in over {
        let v = match (out.get(k), v) {
            (Some(Toml::Table(a)), Toml::Table(b)) => Toml::Table(merged(a, b)),
            _ => v.clone(),
        };
        out.insert(k.clone(), v);
    }
    out
}

/// A `[[text]]` entry with the one it `extends` laid under it.
fn resolved<'a>(e: &'a Table, all: &[&'a Table], chain: &mut Vec<&'a str>) -> Result<Table> {
    let kept = |without: &[&str]| -> Table {
        e.iter().filter(|(k, _)| !without.contains(&k.as_str())).map(|(k, v)| (k.clone(), v.clone())).collect()
    };
    let Some(base) = e.get("extends") else { return Ok(kept(&["abstract"])) };
    let Some(name) = e.get("name").and_then(Toml::as_str) else {
        bail!("a [[text]] that extends {} needs a name of its own", base.repr())
    };
    let base = base.as_str().unwrap_or_default();
    if base == name || chain.contains(&base) {
        chain.extend([name, base]);
        bail!("text {}: extends loops ({})", name.repr(), chain.join(" -> "));
    }
    let Some(under) = all.iter().find(|x| x.get("name").and_then(Toml::as_str) == Some(base)) else {
        bail!("text {}: extends {}, which no [[text]] is named", name.repr(), base.repr())
    };
    chain.push(name);
    Ok(merged(&resolved(under, all, chain)?, &kept(&["extends", "abstract"])))
}

/// Where a resolved `[[text]]` entry is on screen in clip seconds, or `None` when it always is.
fn text_span(e: &Table, words: &[Word]) -> Option<[f64; 2]> {
    let table = |k: &str| e.get(k).and_then(Toml::as_table);
    if let Some(ly) = table("lyrics") {
        let line = ly.get("line").and_then(Toml::as_integer);
        let pick = ly.get("words").and_then(Toml::as_array).filter(|w| w.len() == 2);
        let pick = pick.map(|w| [number(w.first()).unwrap_or(0.0), number(w.get(1)).unwrap_or(0.0)]);
        let chosen = |w: &&Word| {
            Some(w.line) == line && pick.is_none_or(|[a, b]| a <= w.word as f64 && w.word as f64 <= b)
        };
        let a = number(ly.get("from")).or_else(|| words.iter().find(chosen).map(|w| w.start))?;
        let b = number(ly.get("to")).or_else(|| words.iter().rfind(chosen).map(|w| w.end))?;
        return (b > a).then_some([a, b]);
    }
    let ink = table("ink").and_then(|i| Some([number(i.get("from"))?, number(i.get("to"))?]));
    let show = table("kinetic").and_then(|k| k.get("show")?.as_array()).filter(|s| s.len() == 2);
    let show = show.and_then(|s| Some([number(s.first())?, number(s.get(1))?]));
    [ink, show].into_iter().flatten().find(|[a, b]| b > a)
}

// ----------------------------------------------------------------------------------------------------- the audio
/// `src` from `start` for `duration` seconds (`None`: to its end) for the page: `{path, offset}` (the file to play, the
/// seconds of it at `start`). With ffmpeg it is cut out as WAV (kept by the file's size and time, start and duration), else
/// the whole file plays from `start`; `problem` says why.
pub fn wav(src: &Path, start: f64, duration: Option<f64>, cache: &Path) -> Result<Value> {
    let Some(ffmpeg) = which("ffmpeg") else { return Ok(json!({"path": src, "offset": start})) };
    let (size, time) = stamp(src)?;
    let time = u64::try_from(time)?;
    let key = sha1(pyjson::dumps(&json!([src, size, time, start, duration]), Style::PLAIN)?.as_bytes());
    let out = cache.join("audio").join(format!("{}.wav", &key[..20]));
    if !out.is_file() {
        make_room(&out)?;
        // two requests for one file each write their own
        let part = out.with_file_name(format!("{}.{:?}.part.wav", stem(&out), std::thread::current().id()));
        let mut c = Command::new(ffmpeg);
        c.args(["-v", "error", "-y", "-ss", &format!("{start:.6}")]);
        if let Some(d) = duration {
            c.args(["-t", &format!("{d:.6}")]);
        }
        c.arg("-i").arg(src).args(["-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le"]).arg(&part);
        let r = output(&mut c)?;
        if !r.status.success() || !part.is_file() {
            let why = String::from_utf8_lossy(&r.stderr);
            let why = tail(why.trim(), 300);
            let why = if why.is_empty() { format!("exit {}", code(r.status)) } else { why.to_owned() };
            return Ok(json!({"path": src, "offset": start, "problem": format!("ffmpeg could not cut it: {why}")}));
        }
        std::fs::rename(&part, &out)?;
    }
    Ok(json!({"path": out, "offset": 0.0}))
}

/// The clip's audio for the page: `{file, path, offset}`, `{file, problem}` when it cannot be played, null without an
/// `[audio]` file.
fn audio(proj: &Project, cache: &Path) -> Result<Value> {
    let au = proj.data.get("audio").and_then(Toml::as_table);
    let Some(file) = au.and_then(|a| a.get("file")?.as_str()).filter(|f| !f.is_empty()) else { return Ok(Value::Null) };
    let src = proj.path(file);
    let mut out = json!({"file": src});
    if !src.is_file() {
        out["problem"] = json!(format!("[audio] file {file} not found"));
        return Ok(out);
    }
    let start = number(au.and_then(|a| a.get("start"))).unwrap_or(0.0);
    if let Value::Object(w) = wav(&src, start, Some(proj.duration), cache)? {
        w.into_iter().for_each(|(k, v)| out[k] = v);
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------------------- the cut
/// What the timeline draws as bars: each effect's kind, label and span.
struct Effects(Vec<(f64, f64, Value)>);

impl Effects {
    fn add(&mut self, kind: &str, label: &str, [from, to]: [f64; 2]) {
        self.0.push((from, to, json!({"kind": kind, "label": label, "from": from, "to": to})));
    }
}

/// The effects and shots of the cut, and what of the project's tables cannot be read.
fn cut(proj: &Project, words: &[Word], problems: &mut Vec<String>) -> (Vec<Value>, Vec<Value>) {
    let (data, fps, frame0) = (&proj.data, proj.fps, proj.frame0);
    let secs = |f: i64| round((f - frame0) as f64 / fps, 4);
    let (mut shots, mut fx) = (Vec::new(), Effects(Vec::new()));
    // a value of a plan as its tables have it
    let field = |v: &dyn Fn() -> serde_json::Result<Value>, k: &str| v().map(|v| v[k].clone()).unwrap_or_default();
    match palette::of(data) {
        Err(e) => problems.push(format!("[look] palette: {e:#}")),
        Ok(pal) => {
            match CutPlan::of(data, fps, frame0, &pal) {
                Err(e) => problems.push(format!("the cut: {e:#}")),
                Ok(plan) => {
                    shots.extend(plan.cuts.iter().map(|c| json!({"name": c.name, "from": secs(c.from), "to": secs(c.to)})));
                    for t in &plan.transitions {
                        let kind = field(&|| serde_json::to_value(t), "kind");
                        fx.add("transition", kind.as_str().unwrap_or_default(), [secs(t.first), secs(t.last + 1)]);
                    }
                    for i in &plan.inserts {
                        let [shot, clip] = ["shot", "clip"].map(|k| field(&|| serde_json::to_value(i), k));
                        // a split's half can be a video
                        let label = shot.as_str().or_else(|| clip["src"].as_str()).unwrap_or_default();
                        fx.add("insert", label, [secs(i.f0), secs(i.f1)]);
                    }
                    plan.glitches.iter().for_each(|g| fx.add("glitch", "glitch", [secs(g.f0), secs(g.f1)]));
                    plan.fx.iter().for_each(|x| fx.add("fx", x.kind.name(), [secs(x.f0), secs(x.f1)]));
                }
            }
            match rings::normalize(data, &pal) {
                Err(e) => problems.push(format!("rings: {e:#}")),
                Ok(r) => r.iter().for_each(|r| {
                    let label = if r.hold { "held ring" } else { "ring" };
                    fx.add("ring", label, [round(r.at, 4), round(r.until.min(proj.duration), 4)]);
                }),
            }
            let named = tables(data, "output").filter_map(|o| o.get("name")?.as_str()).map(str::to_owned);
            let mut outs: Vec<String> = named.collect();
            if outs.is_empty() {
                outs.push("main".to_owned());
            }
            match medium::normalize(data, &outs, &pal, fps, frame0, None) {
                Err(e) => problems.push(format!("medium shifts: {e:#}")),
                Ok(all) => all.iter().for_each(|w| {
                    let label = match w.styles.iter().find_map(|s| s.1.as_ref()) {
                        None => "none",
                        Some(l @ Look::Vector(v)) => {
                            let v = serde_json::to_value(v).unwrap_or_default();
                            let own = ["sketch", "cutout"].into_iter().find(|k| crate::common::truthy(&v[*k]));
                            own.unwrap_or(l.kind())
                        }
                        Some(l) => l.kind(),
                    };
                    fx.add("medium", label, [secs(w.from), secs(w.to)]);
                }),
            }
        }
    }
    match spans::freezes(data, fps, frame0) {
        Err(e) => problems.push(format!("freezes: {e:#}")),
        Ok(all) => all.iter().for_each(|[a, b]| fx.add("freeze", "freeze", [secs(*a), secs(*b)])),
    }
    let all: Vec<&Table> = proj.entries("text").collect();
    let shown = all.iter().filter(|e| !e.get("abstract").is_some_and(mk_base::table::truthy));
    let texts: Result<Vec<Table>> = shown.map(|e| resolved(e, &all, &mut Vec::new())).collect();
    match texts {
        Err(e) => problems.push(format!("texts: {e:#}")),
        Ok(all) => {
            for (k, e) in all.iter().enumerate() {
                let Some([a, b]) = text_span(e, words) else { continue };
                let name = e.get("name").and_then(Toml::as_str).filter(|n| !n.is_empty());
                let label = name.map_or_else(|| format!("text {}", k + 1), str::to_owned);
                fx.add("text", &label, [round(a, 4), round(b, 4)]);
            }
        }
    }
    fx.0.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    (shots, fx.0.into_iter().map(|e| e.2).collect())
}

/// The timeline of the project at `root` (see above).
pub fn music(root: &Path, cache: &Path) -> Result<Value> {
    let proj = Project::load(root)?;
    let mut problems = Vec::new();
    let file = proj.path(TIMELINE);
    let tl = read_json(&file).unwrap_or_else(|| {
        problems.push(if file.is_file() {
            format!("{TIMELINE} cannot be read")
        } else {
            format!("no timeline ({TIMELINE}: `mk timeline analyze` writes it)")
        });
        json!({})
    });
    let times = |k: &str| items(&tl[k]).iter().filter_map(Value::as_f64).map(|t| round(t, 4)).collect::<Vec<f64>>();
    let words = words(&tl);
    let mut lanes = Vec::new();
    let au = proj.data.get("audio").and_then(Toml::as_table);
    if let Some(file) = au.and_then(|a| a.get("hits")?.as_str()).filter(|f| !f.is_empty()) {
        match read_json(&proj.path(file)) {
            Some(Value::Object(doc)) => {
                let own = au.and_then(|a| a.get("lanes")?.as_array()).filter(|l| !l.is_empty());
                let names: Vec<&str> = match own {
                    Some(l) => l.iter().filter_map(Toml::as_str).collect(),
                    None => doc.keys().map(String::as_str).filter(|k| !["beats", "downbeats"].contains(k)).collect(),
                };
                for n in names {
                    match doc.get(n).and_then(hits) {
                        Some(h) => lanes.push(json!({"name": n, "source": "hits", "hits": h})),
                        None => problems.push(format!("[audio] hits {file}: {} is not a list of hit times", n.repr())),
                    }
                }
            }
            _ => problems.push(format!("[audio] hits {file}: not a JSON object of hit lists")),
        }
    }
    let none = Map::new();
    for (stem, ts) in tl["onsets"].as_object().unwrap_or(&none) {
        if let Some(h) = hits(ts) {
            lanes.push(json!({"name": stem, "source": "onsets", "hits": h}));
        }
    }
    let (shots, effects) = cut(&proj, &words, &mut problems);
    let words: Vec<Value> =
        words.iter().map(|w| json!({"line": w.line, "word": w.word, "start": w.start, "end": w.end})).collect();
    Ok(json!({"name": proj.name, "root": text(&proj.root), "fps": proj.fps, "frame0": proj.frame0,
              "duration": proj.duration, "audio": audio(&proj, cache)?, "bpm": tl["bpm"].as_f64(), "beats": times("beats"),
              "downbeats": times("downbeats"), "words": words, "lanes": lanes, "shots": shots, "effects": effects,
              "problems": problems}))
}
