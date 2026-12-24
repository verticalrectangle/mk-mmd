//! `mk round`: a round of a video as one command: build, draw what changed, compare with the last accepted frames by shot, run
//! the checks; on a pass post and hand over a packet of exactly the frames that moved.
//!
//! The diff goes by keys first: a frame whose key (`keys.json`) is the baseline's is the same picture, it and its layers, and
//! none of its files is opened. The files of the other frames (the frame, and its layers below the folder: `plate/NAME/`,
//! `figure/ID/`, `point/ID/`...) are compared by [`mkr::diff`]: the same bytes are the same file, a PNG that differs is
//! compared pixel by pixel, any other file by its bytes. What it says is grouped by shot (the bake's shot table) and layer
//! (`frame`, `plate/NAME`, `figure`, `point`, ...).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use mk_base::project::Project;
use mk_base::pyjson::{self, Repr};
use serde_json::{Map, Value, json};

use crate::common::{
    CHECK_FAILED, Failed, KEPT, ProjectArg, RUNTIME, USAGE, code, emit, items, local_time, make_dir, mk, output, read_json,
    round, truthy, usage, write,
};

const PRESETS: [&str; 3] = ["draft", "final", "preview"];
/// The baseline's checks: `[{name, metric, value, ok, min, max, error}]`.
const CHECKS: &str = "checks.json";
/// The most changed frames a sheet shows.
const SHEET_ROWS: usize = 4;

const HELP: &str = "\
A round, in order (docs/design.md: The round):
  1. mk build as it is (nothing, a look, a camera, one member, whole); --no-build: the round on what is built.
  2. mk render of the whole clip: its by_shot (kept, drawn, why).
  3. the diff against the baseline, renders/<preset>/<output>.accepted/ (the frames of the last `mk round --accept`):
     frames whose keys agree are not opened, the others' files compared; by shot and layer (frame, plate/NAME, figure,
     point): frames, runs, pixels, the largest difference, the changed box. With --expect (or the project's [round]
     expect = [...]) a changed shot not named fails the round; without, the diff only reports.
  4. every [[check]] of the project, as mk check runs them, against the baseline's: a check that passed there and fails
     now, or fails further outside its limits than there, fails the round; one that failed there as much or more is
     KNOWN and does not (--strict: any failing check fails); with no baseline any failing check fails the round.
  5. on a pass: mk post --preset PRESET --output NAME (not with --no-post), then the packet
     out/round/<stamp>/: report.json, report.md and sheets/<shot>__<layer>.png, a before|after sheet of each changed
     shot and layer's most changed frames, cropped to the changed box.
Exit 0 only on a pass, 1 on a failed round, 2 usage, 3 a step that broke.

`mk round --accept`: the frames as they stand become the baseline (a reflink copy with keys.json and the mk.toml that
made them), with the project's checks run now and their results kept beside them (checks.json); nothing else runs.

Examples:
  mk round --output 9x16                         # the round; the diff reports what moved
  mk round --output 9x16 --expect kit,house2     # ... and fails if anything else moved
  mk round --output 9x16 --no-build --no-post    # on what is built, no videos
  mk round --output 9x16 --accept                # the frames on disk are the new baseline
";

/// build, render, diff against the accepted frames by shot, check, post
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    /// the render's preset (default final)
    #[arg(long, default_value = "final", value_parser = PRESETS)]
    pub preset: String,
    /// the output (default: the project's only one)
    #[arg(long, value_name = "NAME")]
    pub output: Option<String>,
    /// the shots this round may change: another one fails it
    #[arg(long, value_name = "SHOT[,SHOT...]")]
    pub expect: Option<String>,
    /// the round on what is built: no mk build
    #[arg(long)]
    pub no_build: bool,
    /// no mk post on a pass (the packet is still made)
    #[arg(long)]
    pub no_post: bool,
    /// fail on any failing check, known at the baseline or not
    #[arg(long)]
    pub strict: bool,
    /// make the frames on disk the baseline, and nothing else
    #[arg(long)]
    pub accept: bool,
    #[command(flatten)]
    pub project: ProjectArg,
}

/// The baseline of a frames folder: `<output>.accepted` beside it.
fn baseline_dir(frames: &Path) -> PathBuf {
    frames.with_file_name(format!("{}.accepted", crate::common::name(frames)))
}

/// One mk command in its own process (its progress on our stderr): its exit code, its report (the last JSON object it
/// printed) and the seconds it took.
fn run_mk(args: &[&str]) -> Result<(i32, Value, f64)> {
    let t0 = Instant::now();
    let r = mk()?.args(args).stdin(Stdio::null()).stderr(Stdio::inherit()).output()?;
    let said = String::from_utf8_lossy(&r.stdout);
    let (mut doc, mut at) = (json!({}), 0);
    while let Some(i) = said[at..].find('{') {
        let mut all = serde_json::Deserializer::from_str(&said[at + i..]).into_iter::<Value>();
        match all.next() {
            Some(Ok(v)) => {
                doc = v;
                at += i + all.byte_offset();
            }
            _ => {
                doc = json!({"stdout": crate::common::tail(&said, 2000)});
                break;
            }
        }
    }
    Ok((code(r.status), doc, secs(t0)))
}

fn secs(t0: Instant) -> f64 {
    round(t0.elapsed().as_secs_f64(), 2)
}

/// `dst` as a reflink copy of the folder `src`, made beside it and swapped in whole.
fn copy(src: &Path, dst: &Path) -> Result<()> {
    let beside = |e: &str| dst.with_file_name(format!("{}.{e}", crate::common::name(dst)));
    let (part, old) = (beside("part"), beside("old"));
    for d in [&part, &old] {
        if d.exists() {
            std::fs::remove_dir_all(d)?;
        }
    }
    let r = output(Command::new("cp").args(["-a", "--reflink=auto"]).arg(src).arg(&part))?;
    if !r.status.success() {
        drop(std::fs::remove_dir_all(&part));
        bail!("cp {} {}: {}", src.display(), part.display(), String::from_utf8_lossy(&r.stderr).trim());
    }
    if dst.exists() {
        std::fs::rename(dst, &old)?;
    }
    std::fs::rename(&part, dst)?;
    if old.exists() {
        std::fs::remove_dir_all(&old)?;
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------------ the diff
/// The key of each frame of a folder, as its render kept them (`keys.json`).
fn keys(d: &Path) -> BTreeMap<i64, String> {
    let doc = read_json(&d.join("keys.json")).filter(|k| k["version"] == 2).unwrap_or_default();
    let all = doc["keys"].as_object().into_iter().flatten();
    all.filter_map(|(f, k)| Some((f.parse().ok()?, k.as_str()?.to_owned()))).collect()
}

/// The frame a file is of (`00361.png`; not `00361.png.part`, not `keys.json`).
fn frame_of(rel: &str) -> Option<i64> {
    let name = rel.rsplit('/').next()?;
    let (n, end) = name.split_once('.')?;
    let ok = n.len() == 5 && n.bytes().all(|b| b.is_ascii_digit());
    (ok && !end.is_empty() && end.bytes().all(|b| b.is_ascii_alphanumeric())).then(|| n.parse().ok())?
}

/// The frame numbers of the frames at the top of a folder.
fn top(d: &Path) -> BTreeSet<i64> {
    let all = std::fs::read_dir(d).into_iter().flatten().flatten().filter(|e| e.path().is_file());
    all.filter_map(|e| frame_of(e.file_name().to_str()?)).collect()
}

/// The layer a file belongs to: `frame` for the frames themselves, `plate/NAME` for a plate shot's, else its folder.
fn layer_of(rel: &str) -> &str {
    let mut slashes = rel.match_indices('/').map(|s| s.0);
    match (slashes.next(), slashes.next()) {
        (None, _) => "frame",
        (Some(5), Some(end)) if rel.starts_with("plate/") => &rel[..end],
        (Some(end), _) => &rel[..end],
    }
}

/// The names of the bake's shots and the frames they start at, plates left out.
struct Cut(Vec<(i64, String)>);

impl Cut {
    /// The shot in force at a frame: the last that starts at or before it, the first one before the first cut.
    fn at(&self, frame: i64) -> &str {
        let started = self.0.iter().filter(|s| s.0 <= frame).max_by_key(|s| s.0);
        started.or_else(|| self.0.iter().min_by_key(|s| s.0)).map_or("-", |s| &s.1)
    }
}

/// The cut's shot table as the scene's bake has it, empty without a bake.
fn cut(proj: &Project) -> Cut {
    let bake = crate::site::api::bake_dir(proj).and_then(|d| read_json(&d.join("bake.json"))).unwrap_or_default();
    let shown = items(&bake["shots"]).iter().filter(|s| !truthy(&s["plate"]));
    Cut(shown.filter_map(|s| Some((s["from"].as_f64()?.ceil() as i64, s["name"].as_str()?.to_owned()))).collect())
}

/// What a layer of a shot changed.
#[derive(Default)]
struct Group {
    frames: BTreeSet<i64>,
    pixels: u64,
    pixels8: u64,
    max: u64,
    boxed: Option<[f64; 4]>,
    /// Files that are no pictures and differ.
    bytes: usize,
    /// Files on one side only.
    only_in: Map<String, Value>,
}

/// Frame numbers as the first and last of each run of consecutive ones.
fn runs(frames: &BTreeSet<i64>) -> Vec<[i64; 2]> {
    let mut out: Vec<[i64; 2]> = Vec::new();
    for f in frames {
        match out.last_mut() {
            Some(r) if r[1] + 1 == *f => r[1] = *f,
            _ => out.push([*f, *f]),
        }
    }
    out
}

impl Group {
    fn report(&self) -> Value {
        let mut v = json!({"frames": self.frames.len(), "pixels": self.pixels, "pixels8": self.pixels8, "max": self.max,
                           "box": self.boxed.map(|b| b.map(|v| round(v, 4)))});
        if self.bytes > 0 {
            v["bytes"] = json!(self.bytes);
        }
        if !self.only_in.is_empty() {
            v["only_in"] = self.only_in.clone().into();
        }
        v["runs"] = json!(runs(&self.frames));
        v
    }
}

/// The diff's report by shot (as they come in the cut) and layer; `box` is the union of the changed pixels' boxes in shares of
/// the frame from the top left.
fn group(report: &Value, cut: &Cut) -> Map<String, Value> {
    // the frames first, then the layers by name
    type Layers = BTreeMap<(bool, String), Group>;
    let mut all: BTreeMap<String, Layers> = BTreeMap::new();
    let mut of = |rec: &Value, put: &dyn Fn(&mut Group)| {
        let rel = rec["path"].as_str().unwrap_or_default();
        let Some(f) = frame_of(rel) else { return };
        let layer = layer_of(rel).to_owned();
        let g = all.entry(cut.at(f).to_owned()).or_default().entry((layer != "frame", layer)).or_default();
        g.frames.insert(f);
        put(g);
    };
    let n = |v: &Value| v.as_u64().unwrap_or(0);
    for rec in items(&report["changed"]) {
        of(rec, &|g| {
            if truthy(&rec["bytes"]) {
                g.bytes += 1;
                return;
            }
            g.pixels += n(&rec["pixels"]);
            g.pixels8 += n(&rec["pixels8"]);
            g.max = g.max.max(n(&rec["max"]));
            let b = [0, 1, 2, 3].map(|i| rec["box"][i].as_f64().unwrap_or(0.0) / rec["size"][i % 2].as_f64().unwrap_or(1.0));
            g.boxed = Some(g.boxed.map_or(b, |a| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]));
        });
    }
    for rec in items(&report["missing"]) {
        of(rec, &|g| {
            let side = match rec["side"].as_str() {
                Some("a") => "now",
                Some("b") => "baseline",
                _ => "neither",
            };
            let had = g.only_in.get(side).map_or(0, n);
            g.only_in.insert(side.to_owned(), json!(had + 1));
        });
    }
    let mut shots: Vec<_> = all.into_iter().collect();
    shots.sort_by_key(|(_, layers)| layers.values().filter_map(|g| g.frames.first().copied()).min());
    let told = |l: Layers| l.into_iter().map(|((_, name), g)| (name, g.report())).collect::<Map<_, _>>();
    shots.into_iter().map(|(s, l)| (s, told(l).into())).collect()
}

/// A sheet's file name for a shot and a layer.
fn tag(shot: &str, layer: &str) -> String {
    let mut out = String::new();
    for c in format!("{shot}__{layer}").chars() {
        if c.is_ascii_alphanumeric() || "_.-".contains(c) {
            out.push(c);
        } else if !out.ends_with('\0') {
            out.push('\0');
        }
    }
    out.replace('\0', "_")
}

/// The files the sheets show: each shot and layer's most changed pictures, and their sheet.
fn worst(report: &Value, cut: &Cut) -> Vec<String> {
    let mut by: BTreeMap<String, Vec<(std::cmp::Reverse<u64>, &str)>> = BTreeMap::new();
    for rec in items(&report["changed"]).iter().filter(|r| !truthy(&r["bytes"])) {
        let rel = rec["path"].as_str().unwrap_or_default();
        let shot = cut.at(frame_of(rel).unwrap_or(0));
        let pixels = std::cmp::Reverse(rec["pixels"].as_u64().unwrap_or(0));
        by.entry(tag(shot, layer_of(rel))).or_default().push((pixels, rel));
    }
    let mut out = Vec::new();
    for (tag, mut recs) in by {
        recs.sort_unstable();
        out.extend(recs.iter().take(SHEET_ROWS).map(|r| format!("{}\t{tag}", r.1)));
    }
    out
}

/// Compares the listed files of two folders (each a path, a tab and its sheet's name after it with `sheets`).
fn compare(base: &Path, now: &Path, list: &[String], work: &Path, sheets: Option<&Path>) -> Result<Value> {
    make_dir(work)?;
    let to = work.join(if sheets.is_some() { "sheets.txt" } else { "diff.txt" });
    write(&to, list.iter().map(|l| format!("{l}\n")).collect::<String>())?;
    let v = mkr::diff::run(base, now, &to, sheets, SHEET_ROWS).context("mkr diff failed")?;
    write(&to.with_extension("json"), pyjson::dumps(&v, KEPT)?)?;
    Ok(v)
}

/// The diff of the frames folder `now` against the baseline: what it opened and what changed by shot; and the raw report.
fn diff(base: &Path, now: &Path, cut: &Cut, work: &Path, expect: Option<&[String]>) -> Result<(Value, Value)> {
    let t0 = Instant::now();
    let (ka, kb) = (keys(base), keys(now));
    let mut frames = top(base);
    frames.extend(top(now).into_iter().chain(ka.keys().copied()).chain(kb.keys().copied()));
    let moved: BTreeSet<i64> = frames.iter().copied().filter(|f| ka.get(f).is_none() || ka.get(f) != kb.get(f)).collect();
    let mut files: BTreeSet<(i64, String)> = BTreeSet::new();
    if !moved.is_empty() {
        for d in [base, now] {
            for p in crate::common::walk(d, &|_| true) {
                let rel = p.strip_prefix(d).unwrap_or(&p).display().to_string();
                if let Some(f) = frame_of(&rel).filter(|f| moved.contains(f)) {
                    files.insert((f, rel));
                }
            }
        }
    }
    let list: Vec<String> = files.into_iter().map(|f| f.1).collect();
    let raw = if list.is_empty() {
        json!({"changed": [], "missing": [], "decoded": 0, "same_bytes": 0, "seconds": 0.0})
    } else {
        compare(base, now, &list, work, None)?
    };
    let by_shot = group(&raw, cut);
    let unexpected: Vec<&String> = expect.map_or_else(Vec::new, |e| by_shot.keys().filter(|s| !e.contains(s)).collect());
    let told = json!({"frames": frames.len(), "same_key": frames.len() - moved.len(), "compared": list.len(),
                      "decoded": raw["decoded"], "same_bytes": raw["same_bytes"], "mkr_seconds": raw["seconds"],
                      "by_shot": by_shot, "unexpected": unexpected, "seconds": secs(t0), "baseline": base});
    Ok((told, raw))
}

// ---------------------------------------------------------------------------------------------------- the checks
/// The frames as they stand become the baseline, with the project's checks run now (their results kept beside them: a round
/// then fails only on a check that got worse); the exit code and the report.
fn accept(proj: &Project, frames: &Path) -> Result<(i32, Value)> {
    let t0 = Instant::now();
    if !frames.join("keys.json").is_file() {
        let d = frames.display();
        return Err(usage(format_args!("{d} holds no keys.json: render it with mk render before accepting it")));
    }
    let mut checks = None;
    if proj.entries("check").next().is_some() {
        let root = proj.root.display().to_string();
        let (code, doc, _) = run_mk(&["check", "--project", &root])?;
        if code != 0 && code != CHECK_FAILED {
            let why = doc["error"].as_str().filter(|e| !e.is_empty()).unwrap_or("failed");
            return Ok((code, json!({"error": format!("mk check: {why}"), "accepted": null})));
        }
        const KEPT: [&str; 7] = ["name", "metric", "value", "ok", "min", "max", "error"];
        let row = |r: &Value| -> Value {
            KEPT.iter().filter_map(|k| Some(((*k).to_owned(), r.get(*k)?.clone()))).collect::<Map<_, _>>().into()
        };
        checks = Some(items(&doc["results"]).iter().map(row).collect::<Vec<_>>());
    }
    let base = baseline_dir(frames);
    copy(frames, &base)?;
    std::fs::copy(proj.root.join("mk.toml"), base.join("mk.toml"))?;
    if let Some(c) = &checks {
        write(&base.join(CHECKS), pyjson::dumps(c, KEPT)?)?;
    }
    let told = checks.map(|c| {
        let failed: Vec<&Value> = c.iter().filter(|c| !truthy(&c["ok"])).map(|c| &c["name"]).collect();
        json!({"passed": c.len() - failed.len(), "failed": failed})
    });
    Ok((0, json!({"accepted": base, "frames": top(&base).len(), "keys": keys(&base).len(), "checks": told,
                  "seconds": secs(t0)})))
}

/// How far a check's result lies outside its limits (`None`: no value, an error).
fn excess(r: &Value) -> Option<f64> {
    let v = r["value"].as_f64()?;
    let over = r["max"].as_f64().map_or(0.0, |hi| (v - hi).max(0.0));
    Some(over + r["min"].as_f64().map_or(0.0, |lo| (lo - v).max(0.0)))
}

/// The failing checks against the baseline's results (`None` without a baseline): those that fail the round, each with why
/// (`no baseline`, `new`, `newly failing`, `worse`: further outside its limits, or an error where there was a value; `strict`),
/// and those `known` to fail there as much or more.
fn judge(results: &[Value], baseline: Option<&[Value]>, strict: bool) -> (Vec<Value>, Vec<Value>) {
    let (mut failing, mut known) = (Vec::new(), Vec::new());
    let said = |r: &Value| if truthy(&r["error"]) { r["error"].clone() } else { r["value"].clone() };
    for r in results.iter().filter(|r| !truthy(&r["ok"])) {
        let was = baseline.and_then(|b| b.iter().rfind(|b| b["name"] == r["name"]));
        let why = match (baseline, was) {
            (None, _) => Some("no baseline"),
            (_, None) => Some("new"),
            (_, Some(w)) if truthy(&w["ok"]) => Some("newly failing"),
            (_, Some(w)) => match (excess(w), excess(r)) {
                (Some(_), None) => Some("worse"),
                (Some(a), Some(b)) if b > a => Some("worse"),
                _ => strict.then_some("strict"),
            },
        };
        let mut row = json!({"name": r["name"], "now": said(r), "baseline": was.map(said)});
        match why {
            Some(w) => {
                row["why"] = json!(w);
                failing.push(row);
            }
            None => known.push(row),
        }
    }
    (failing, known)
}

fn expected(said: Option<&str>, proj: &Project, cut: &Cut) -> Result<Option<Vec<String>>> {
    let names: Vec<String> = match (said.filter(|s| !s.is_empty()), proj.data.get("round").and_then(|r| r.get("expect"))) {
        (Some(s), _) => s.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned).collect(),
        (None, None) => return Ok(None),
        (None, Some(v)) => {
            let all = v.as_array().and_then(|a| a.iter().map(|n| n.as_str().map(str::to_owned)).collect());
            all.ok_or_else(|| usage(format_args!("[round] expect = {}: a list of shot names", v.repr())))?
        }
    };
    let wrong: Vec<&String> = names.iter().filter(|n| !cut.0.is_empty() && !cut.0.iter().any(|s| s.1 == **n)).collect();
    if !wrong.is_empty() {
        let known: BTreeSet<&String> = cut.0.iter().map(|s| &s.1).collect();
        let known: Vec<&String> = known.into_iter().collect();
        return Err(usage(format_args!("--expect: no shot named {} (the cut's: {})", wrong.repr(), known.repr())));
    }
    Ok(Some(names))
}

// ----------------------------------------------------------------------------------------------------- the round
/// The round's report as it grows, and when it began.
struct Round {
    report: Value,
    began: Instant,
}

impl Round {
    fn step(&mut self, name: &str, said: Value) {
        self.report["steps"][name] = said;
    }

    /// Prints the report of a round that ended before its packet.
    fn fail(mut self, code: i32, why: &str) -> Result<()> {
        self.report["failed"] = json!(why);
        self.report["seconds"] = json!(secs(self.began));
        emit(&self.report)?;
        Err(Failed(code).into())
    }

    /// Runs a step that is an mk command; its report, with what `more` tells of it, or the code that ends the round.
    fn mk(&mut self, name: &str, args: &[&str], more: impl Fn(&Value, &mut Value)) -> Result<Result<Value, i32>> {
        let (code, doc, seconds) = run_mk(args)?;
        let mut said = json!({"code": code, "seconds": seconds});
        more(&doc, &mut said);
        if code != 0 {
            said["error"] = doc["error"].clone();
        }
        self.step(name, said);
        let ends = if code == CHECK_FAILED || code == USAGE { code } else { RUNTIME };
        Ok(if code == 0 { Ok(doc) } else { Err(ends) })
    }
}

pub fn run(args: Args) -> Result<()> {
    let proj = args.project.need()?;
    let have = || proj.outputs.iter().map(|o| o.name.as_str()).collect::<Vec<_>>().repr();
    let name = match (&args.output, proj.outputs.as_slice()) {
        (Some(n), all) if all.iter().any(|o| o.name == *n) => n.clone(),
        (Some(n), _) => return Err(usage(format_args!("no [[output]] named {} (the project's: {})", n.repr(), have()))),
        (None, [one]) => one.name.clone(),
        _ => return Err(usage(format_args!("pass --output (the project's: {})", have()))),
    };
    let frames = proj.root.join("renders").join(&args.preset).join(&name);
    if args.accept {
        if args.expect.is_some() || args.no_build || args.no_post || args.strict {
            return Err(usage("--accept only takes the frames and the checks as they stand: no other flag"));
        }
        let (code, doc) = accept(&proj, &frames)?;
        emit(&doc)?;
        return crate::common::ended(code);
    }
    let mut cuts = cut(&proj);
    let expect = expected(args.expect.as_deref(), &proj, &cuts)?;
    let root = proj.root.display().to_string();
    let common = ["--project", root.as_str()];
    let mut r = Round {
        report: json!({"project": root, "output": name, "preset": args.preset, "expect": expect, "steps": {}, "ok": false}),
        began: Instant::now(),
    };
    // 1. the build
    if args.no_build {
        r.step("build", json!({"skipped": "--no-build: the round on what is built"}));
    } else {
        let got = r.mk("build", &[&["build"], &common[..]].concat(), |doc, said| {
            said["unchanged"] = json!(doc.get("unchanged").is_some());
        })?;
        if let Err(code) = got {
            return r.fail(code, "build");
        }
        // a build can move the cut
        cuts = cut(&proj);
    }
    // 2. the render: what changed is drawn, the rest kept by its key
    let of = ["--preset", args.preset.as_str(), "--output", name.as_str()];
    let got = r.mk("render", &[&["render"], &common[..], &of[..]].concat(), |doc, said| {
        let out = &doc["outputs"][&name];
        said["rendered"] = out["rendered"].clone();
        said["by_shot"] = if out["by_shot"].is_null() { json!([]) } else { out["by_shot"].clone() };
        if truthy(&out["stale"]) {
            said["stale"] = out["stale"].clone();
        }
    })?;
    if let Err(code) = got {
        return r.fail(code, "render");
    }
    // 3. the diff against the baseline
    let base = baseline_dir(&frames);
    let work = proj.mk_dir()?.join("round");
    let mut raw = Value::Null;
    if base.is_dir() {
        match diff(&base, &frames, &cuts, &work, expect.as_deref()) {
            Ok((told, all)) => {
                raw = all;
                r.step("diff", told);
            }
            Err(e) => {
                r.step("diff", json!({"error": format!("{e:#}")}));
                return r.fail(RUNTIME, "diff");
            }
        }
    } else {
        r.step("diff", json!({"skipped": format!("no baseline {}: `mk round --accept` makes one", base.display())}));
    }
    // 4. the checks
    let mut why = Vec::new();
    let odd: Vec<&str> = items(&r.report["steps"]["diff"]["unexpected"]).iter().filter_map(Value::as_str).collect();
    if !odd.is_empty() {
        why.push(format!("unexpected shots {}", odd.join(", ")));
    }
    if proj.entries("check").next().is_none() {
        r.step("checks", json!({"skipped": "the project has no [[check]]"}));
    } else {
        let (code, doc, seconds) = run_mk(&[&["check"], &common[..]].concat())?;
        let results = items(&doc["results"]);
        let mut said = json!({"code": code, "seconds": seconds, "passed": doc["passed"], "failed": doc["failed"],
                              "results": results});
        if let Some(e) = doc.get("error") {
            said["error"] = e.clone();
        }
        if code != 0 && code != CHECK_FAILED {
            r.step("checks", said);
            return r.fail(code, "checks");
        }
        let kept = base.join(CHECKS);
        let was = read_json(&kept).filter(Value::is_array);
        let (failing, known) = judge(results, was.as_ref().map(items), args.strict);
        if !failing.is_empty() {
            let each = failing.iter().map(|f| format!("{} ({})", f["name"].repr(), f["why"].as_str().unwrap_or_default()));
            why.push(format!("checks {}", each.collect::<Vec<_>>().join(", ")));
        }
        said["failing"] = failing.into();
        said["known"] = known.into();
        said["against"] = json!(was.map(|_| kept));
        r.step("checks", said);
    }
    if !why.is_empty() {
        return r.fail(CHECK_FAILED, &why.join("; "));
    }
    // 5. a pass: the post, then the packet
    if args.no_post {
        r.step("post", json!({"skipped": "--no-post"}));
    } else {
        let got = r.mk("post", &[&["post"], &common[..], &of[..]].concat(), |doc, said| {
            said["videos"] = if truthy(&doc["videos"]) { doc["videos"].clone() } else { doc["outputs"].clone() };
        })?;
        if let Err(code) = got {
            return r.fail(code, "post");
        }
    }
    let packet = proj.root.join("out").join("round").join(local_time("%Y%m%d-%H%M%S")?);
    let t1 = Instant::now();
    let mut sheets = Map::new();
    if !items(&raw["changed"]).is_empty() {
        match compare(&base, &frames, &worst(&raw, &cuts), &work, Some(&packet.join("sheets"))) {
            Err(e) => {
                r.step("packet", json!({"error": format!("{e:#}")}));
                return r.fail(RUNTIME, "packet");
            }
            Ok(made) => {
                for (k, v) in made["sheets"].as_object().into_iter().flatten() {
                    let p = Path::new(v.as_str().unwrap_or_default());
                    sheets.insert(k.clone(), json!(p.strip_prefix(&packet).unwrap_or(p)));
                }
            }
        }
    }
    r.report["ok"] = json!(true);
    r.report["packet"] = json!(packet);
    r.step("packet", json!({"seconds": secs(t1), "sheets": sheets.len()}));
    r.report["seconds"] = json!(secs(r.began));
    make_dir(&packet)?;
    write(&packet.join("report.json"), pyjson::dumps(&r.report, KEPT)?)?;
    write(&packet.join("report.md"), markdown(&r.report, &sheets))?;
    emit(&r.report)
}

/// A value of the report as a line of text has it.
fn told(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        v => v.repr(),
    }
}

/// The packet's report.md: the steps' seconds, then by shot: kept, drawn, what changed against the baseline (frames, pixels,
/// where, the sheet), then the checks.
fn markdown(report: &Value, sheets: &Map<String, Value>) -> String {
    let st = &report["steps"];
    let packet = PathBuf::from(told(&report["packet"]));
    let expect = report["expect"].as_array().map(|e| e.iter().map(told).collect::<Vec<_>>().join(", "));
    let mut lines = vec![
        format!("# Round {}: {}", crate::common::name(&packet), if report["ok"] == true { "PASS" } else { "FAIL" }),
        String::new(),
        format!(
            "Project `{}`, output `{}`, preset `{}`; expected: {}",
            told(&report["project"]),
            told(&report["output"]),
            told(&report["preset"]),
            expect.as_deref().unwrap_or("anything (the diff only reports)")
        ),
        String::new(),
        "| step | seconds | |".to_owned(),
        "|---|---|---|".to_owned(),
    ];
    let skipped = |s: &Value| s["skipped"].as_str().map(str::to_owned);
    for name in ["build", "render", "diff", "checks", "post", "packet"] {
        let s = &st[name];
        let note = match name {
            "render" => format!("drawn {}", told(&s["rendered"])),
            "diff" if s["skipped"].is_null() => format!(
                "{} of {} frames kept their key (not opened); {} files compared, {} the same bytes, {} decoded",
                told(&s["same_key"]), told(&s["frames"]), told(&s["compared"]), told(&s["same_bytes"]), told(&s["decoded"])
            ),
            "checks" if s["skipped"].is_null() => {
                let known = items(&s["known"]).len();
                let known = if known > 0 { format!(" ({known} known at the baseline)") } else { String::new() };
                format!("{} passed, {} failed{known}", told(&s["passed"]), told(&s["failed"]))
            }
            _ => skipped(s).unwrap_or_else(|| if s["unchanged"] == true { "unchanged".to_owned() } else { String::new() }),
        };
        let seconds = s.get("seconds").map(told).unwrap_or_default();
        lines.push(format!("| {name} | {seconds} | {note} |"));
    }
    lines.push(format!("| round | {} | |", told(&report["seconds"])));
    let none = Map::new();
    let diff = st["diff"]["by_shot"].as_object().unwrap_or(&none);
    let drawn: Vec<(&str, &str)> = items(&st["render"]["by_shot"])
        .iter()
        .filter_map(Value::as_str)
        .map(|l| l.split_once(": ").unwrap_or((l, "")))
        .collect();
    lines.extend(["", "## By shot", ""].map(str::to_owned));
    if let Some(s) = skipped(&st["diff"]) {
        lines.extend([format!("No diff: {s}"), String::new()]);
    }
    let mut shots: Vec<&str> = Vec::new();
    for s in drawn.iter().map(|d| d.0).chain(diff.keys().map(String::as_str)) {
        if !shots.contains(&s) {
            shots.push(s);
        }
    }
    for shot in shots {
        lines.push(format!("### {shot}{}", if diff.contains_key(shot) { "" } else { " (unchanged)" }));
        if let Some(d) = drawn.iter().rfind(|d| d.0 == shot) {
            lines.push(format!("- render: {}", d.1));
        }
        for (layer, g) in diff.get(shot).and_then(Value::as_object).unwrap_or(&none) {
            let place = g["box"].as_array().map(|b| {
                let b = [0, 1, 2, 3].map(|i| b.get(i).and_then(Value::as_f64).unwrap_or(0.0));
                format!(", where x {:.2}-{:.2}, y {:.2}-{:.2} (from the top left)", b[0], b[2], b[1], b[3])
            });
            let what = if g["bytes"].is_null() {
                format!("{} pixels ({} by more than 8 levels), max {}", g["pixels"], g["pixels8"], g["max"])
            } else {
                format!("{} files' bytes", g["bytes"])
            };
            let missing = g["only_in"].as_object().into_iter().flatten().map(|(side, n)| {
                let side = match side.as_str() {
                    "now" => "new",
                    "baseline" => "gone",
                    _ => "on neither side",
                };
                format!(", {n} files {side}")
            });
            let runs = items(&g["runs"]).iter().map(|r| {
                if r[0] == r[1] { r[0].to_string() } else { format!("{}-{}", r[0], r[1]) }
            });
            let sheet = sheets.get(&tag(shot, layer)).map(told).map(|s| format!("; sheet [{s}]({s})"));
            lines.push(format!(
                "- {layer}: {} frames ({}), {what}{}{}{}",
                g["frames"],
                runs.collect::<Vec<_>>().join(", "),
                place.unwrap_or_default(),
                missing.collect::<String>(),
                sheet.unwrap_or_default()
            ));
        }
        lines.push(String::new());
    }
    let (checks, known) = (items(&st["checks"]["results"]), items(&st["checks"]["known"]));
    if !checks.is_empty() {
        lines.extend(["## Checks", ""].map(str::to_owned));
        for r in checks {
            let limits = ["min", "max"].iter().filter(|k| !r[**k].is_null()).map(|k| format!("{k} {}", told(&r[*k])));
            let limits = limits.collect::<Vec<_>>().join(" ");
            let mark = match () {
                _ if truthy(&r["ok"]) => "ok",
                _ if known.iter().any(|k| k["name"] == r["name"]) => "KNOWN",
                _ => "FAIL",
            };
            let value = match r["value"].as_f64() {
                _ if truthy(&r["error"]) => told(&r["error"]),
                Some(v) => four(v),
                None => told(&r["value"]),
            };
            let limits = if limits.is_empty() { limits } else { format!(" ({limits})") };
            lines.push(format!("- {mark} {}: {value}{limits}", told(&r["name"])));
        }
        lines.push(String::new());
    }
    if !known.is_empty() {
        lines.extend(
            ["## Known failing checks", "", "Failing at the baseline too, and no worse now (`--strict` fails on them):", ""]
                .map(str::to_owned),
        );
        for k in known {
            lines.push(format!("- {}: baseline {}, now {}", told(&k["name"]), told(&k["baseline"]), told(&k["now"])));
        }
        lines.push(String::new());
    }
    lines.join("\n")
}

/// A number to four digits (`%.4g`).
fn four(v: f64) -> String {
    if v == 0.0 || !v.is_finite() {
        return pyjson::g(v);
    }
    let digits = format!("{v:.3e}");
    let exp: i32 = digits.split_once('e').and_then(|d| d.1.parse().ok()).unwrap_or(0);
    let trimmed = |s: &str| if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_owned() } else { s.to_owned() };
    if (-4..4).contains(&exp) {
        return trimmed(&format!("{v:.*}", (3 - exp).max(0) as usize));
    }
    let (m, _) = digits.split_once('e').unwrap_or((&digits, ""));
    format!("{}e{}{:02}", trimmed(m), if exp < 0 { '-' } else { '+' }, exp.abs())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Which failing checks stop a round, and which are let through.
    #[test]
    fn a_check_fails_the_round_only_when_it_got_worse() {
        let was = [
            json!({"name": "passed", "ok": true, "value": 1.0, "max": 2.0}),
            json!({"name": "same", "ok": false, "value": 3.0, "max": 2.0}),
            json!({"name": "worse", "ok": false, "value": 3.0, "max": 2.0}),
            json!({"name": "broke", "ok": false, "value": 3.0, "max": 2.0}),
        ];
        let now: Vec<Value> = ["passed", "same", "worse", "broke", "new", "fine"]
            .iter()
            .map(|n| match *n {
                "worse" => json!({"name": n, "ok": false, "value": 3.5, "max": 2.0}),
                "broke" => json!({"name": n, "ok": false, "error": "no hand"}),
                "fine" => json!({"name": n, "ok": true, "value": 1.0}),
                _ => json!({"name": n, "ok": false, "value": 3.0, "max": 2.0}),
            })
            .collect();
        let why = |strict| -> Vec<String> {
            judge(&now, Some(&was), strict).0.iter().map(|f| format!("{}: {}", told(&f["name"]), told(&f["why"]))).collect()
        };
        assert_eq!(why(false), ["passed: newly failing", "worse: worse", "broke: worse", "new: new"]);
        assert_eq!(why(true).len(), 5);
        assert_eq!(judge(&now, None, false).0.len(), 5);
    }

    #[test]
    fn layers_and_numbers() {
        assert_eq!(["00001.png", "plate/a/00001.png", "figure/x/00001.json"].map(layer_of), ["frame", "plate/a", "figure"]);
        assert_eq!((frame_of("a/00361.png"), frame_of("keys.json"), frame_of("00361.png.part")), (Some(361), None, None));
        assert_eq!([12345.6, 0.012345, 3.0, 1e-7].map(four), ["1.235e+04", "0.01235", "3", "1e-07"]);
    }
}
