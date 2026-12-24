//! `mk export web`: a project's scene and music as a folder of static files any web server can host (docs/design.md: Exporting
//! the page). The page is mk site's scene view (web/js/scene/, its music timeline and its 3D viewer) with the server's routes
//! swapped for files (web/js/api_static.js as js/api.js); what it reads goes under data/:
//!
//! | file | what |
//! |---|---|
//! | scene.json, music.json | what the `scene` and `music` routes would answer, with the files' URLs and no local paths |
//! | bake.json | the bake's description as mk build wrote it |
//! | bake.mkz | bake.bin packed ([`pack`]): every number on a grid fine enough to look the same, stored as its change from the frame before (or from the cable's shape on the frame before), gzipped |
//! | scene.glb.gz | scene.glb with its textures as WebP no larger than `side`, gzipped |
//! | <output>.mp4 | mk post's output, H.264 at most `side` px on its longer side, its sound (the page's clock plays the same sound), with draft_<output>.json, the index the Video view decodes it by |
//! | audio.m4a | the clip's sound: from the first video, else the `[audio]` clip |
//!
//! The page loads bake.mkz and scene.glb.gz only when 3D is first shown. CREDITS.md and licences/<asset>/ (each asset's readme
//! files) go beside index.html, since the meshes and textures of the scene leave this machine with it.

use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, anyhow, bail};
use flate2::{Compress, Compression, Crc, FlushCompress};
use image::imageops::FilterType;
use mk_base::config::resolve;
use mk_base::project::Project;
use mk_base::pyjson::{self, Style};
use rayon::prelude::*;
use serde_json::{Value, json};

use super::{api, draft, meshes, music, server, web};
use crate::common::{KEPT, VERSION, code, items, make_dir, make_room, name, output, read, read_json, tail, which, write};

const GENERATOR: &str = "mk export web";
/// The largest step count a stream may hold (changes then fit an i32).
const QMAX: i64 = 1 << 30;

// --------------------------------------------------------------------------------------------------- bake.bin
/// The grid of a stream's numbers, in glTF units: metres for positions and matrices (their rotation part has no unit), mm for
/// a lens; one for all its columns, or one each.
#[derive(Clone, Copy, Debug)]
enum Step {
    All(f64),
    Cable,
}

const JOINTS: Step = Step::All(5e-5);
const NODES: Step = Step::All(5e-5);
const CAMERAS: Step = Step::All(1e-5);
const MORPHS: Step = Step::All(1e-4);
const EXACT: Step = Step::All(1.0);
/// A by-frame vertex: its position, its normal.
const CABLE: [f64; 6] = [1e-4, 1e-4, 1e-4, 1.0 / 256.0, 1.0 / 256.0, 1.0 / 256.0];

impl Step {
    fn at(self, column: usize) -> f64 {
        match self {
            Step::All(s) => s,
            Step::Cable => CABLE[column],
        }
    }

    fn json(self) -> Value {
        match self {
            Step::All(s) => json!(s),
            Step::Cable => json!(CABLE),
        }
    }
}

/// A block of bake.bin as the packer stores it.
#[derive(Clone, Debug)]
struct Block {
    at: usize,
    rows: usize,
    cols: usize,
    /// `None`: stored as it is.
    step: Option<Step>,
    /// A row is its change from the row above.
    delta: bool,
    /// The block it is the change from.
    base: Option<usize>,
}

fn int(v: &Value) -> usize {
    v.as_u64().unwrap_or(0) as usize
}

/// The blocks of bake.bin by their place, those its description does not name as they are.
fn blocks(bake: &Value, total: usize) -> Result<Vec<Block>> {
    let frames = int(&bake["frames"]);
    let mut all: Vec<Block> = Vec::new();
    let mut add = |at: &Value, rows: usize, cols: usize, step: Option<Step>, delta: bool, base: Option<usize>| {
        all.push(Block { at: int(at), rows, cols, step, delta, base });
        all.len() - 1
    };
    for a in items(&bake["armatures"]) {
        let rows = a["runs"].as_array().map_or(frames, |r| r.iter().map(|r| int(&r[1]) - int(&r[0])).sum());
        add(&a["offset"], rows, items(&a["bones"]).len() * 12, Some(JOINTS), true, None);
    }
    for n in items(&bake["nodes"]) {
        add(&n["offset"], int(&n["frames"]), 12, Some(NODES), true, None);
    }
    for s in items(&bake["shown"]) {
        add(&s["offset"], frames, 1, Some(EXACT), true, None);
    }
    for m in items(&bake["morphs"]) {
        add(&m["offset"], frames, int(&m["count"]), Some(MORPHS), true, None);
    }
    for c in items(&bake["cameras"]) {
        add(&c["offset"], frames, 15, Some(CAMERAS), true, None);
    }
    let mut seen = HashSet::new();
    for o in items(&bake["by_frame"]) {
        // the object's shape before: a cable moves little from it
        let mut before: Option<(usize, usize)> = None;
        for g in items(&o["geoms"]) {
            let (vertices, triangles) = (int(&g[1]), int(&g[3]));
            if seen.insert(int(&g[0])) {
                let base = before.filter(|b| b.1 == vertices).map(|b| b.0);
                before = Some((add(&g[0], vertices, 6, Some(Step::Cable), false, base), vertices));
            }
            if seen.insert(int(&g[2])) {
                add(&g[2], triangles, 4, Some(EXACT), false, None);
            }
        }
    }
    for at in bake["rings"]["points"].as_object().into_iter().flatten().map(|p| p.1) {
        // not a number where the ring is not live
        add(at, frames, 3, None, true, None);
    }
    let mut order: Vec<usize> = (0..all.len()).collect();
    order.sort_by_key(|i| all[*i].at);
    let mut place = vec![usize::MAX; all.len()];
    let (mut out, mut at) = (Vec::with_capacity(all.len()), 0);
    let gap = |at: usize, end: usize| Block { at, rows: 1, cols: end - at, step: None, delta: false, base: None };
    for i in order {
        let b = &all[i];
        if b.at < at {
            bail!("bake.bin: the block at float {} overlaps the one before it", b.at);
        }
        if b.at > at {
            out.push(gap(at, b.at));
        }
        at = b.at + b.rows * b.cols;
        place[i] = out.len();
        // a shape that lies before the one it would be the change from is stored whole
        out.push(Block { base: b.base.map(|i| place[i]).filter(|p| *p != usize::MAX), ..b.clone() });
    }
    if at > total {
        bail!("bake.bin holds {total} floats, its description {at}");
    }
    if at < total {
        out.push(gap(at, total));
    }
    Ok(out)
}

/// Changes as four planes of bytes, the low one first, their sign in the lowest bit.
fn planes(d: impl Iterator<Item = i64>, n: usize) -> Vec<u8> {
    let mut out = vec![0; n * 4];
    for (i, v) in d.enumerate() {
        let v = v as i32;
        let z = ((v << 1) ^ (v >> 31)) as u32;
        z.to_le_bytes().iter().enumerate().for_each(|(k, b)| out[k * n + i] = *b);
    }
    out
}

/// bake.bin packed: `MKZ1`, the length of a JSON head, the head (each stream's place, size and how it is stored) and the
/// streams, gzipped; web/js/api_static.js unpacks it.
fn pack(blob: &[f32], bake: &Value) -> Result<Vec<u8>> {
    let blocks = blocks(bake, blob.len())?;
    let steps = |b: &Block| -> Option<Vec<i64>> {
        let (step, x) = (b.step?, &blob[b.at..b.at + b.rows * b.cols]);
        let q = |(i, v): (usize, &f32)| {
            let q = (*v as f64 / step.at(i % b.cols)).round_ties_even();
            (q.is_finite() && q.abs() < QMAX as f64).then_some(q as i64)
        };
        x.iter().enumerate().map(q).collect()
    };
    let kept: Vec<Option<Vec<i64>>> = blocks.par_iter().map(steps).collect();
    let stored = |(b, q): (&Block, &Option<Vec<i64>>)| -> (Value, Vec<u8>) {
        let head = json!({"at": b.at, "rows": b.rows, "cols": b.cols, "mode": if q.is_some() { "q" } else { "raw" }});
        let (Some(q), Some(step)) = (q, b.step) else {
            return (head, bytemuck::cast_slice(&blob[b.at..b.at + b.rows * b.cols]).to_vec());
        };
        let base = b.base.and_then(|i| Some((i, kept[i].as_ref()?)));
        let delta = b.delta && base.is_none();
        let n = q.len();
        let bytes = match base {
            Some((_, r)) => planes(q.iter().zip(r).map(|(q, r)| q - r), n),
            None if delta => planes((0..n).map(|i| if i < b.cols { q[i] } else { q[i] - q[i - b.cols] }), n),
            None => planes(q.iter().copied(), n),
        };
        let mut head = head;
        head["step"] = step.json();
        head["delta"] = json!(delta);
        head["ref"] = json!(base.map(|b| b.0));
        (head, bytes)
    };
    let (heads, parts): (Vec<Value>, Vec<Vec<u8>>) = blocks.par_iter().zip(&kept).map(stored).unzip();
    let head = pyjson::dumps(&json!({"floats": blob.len(), "streams": heads}), Style::COMPACT)?;
    let mut out = b"MKZ1".to_vec();
    out.extend((head.len() as u32).to_le_bytes());
    out.extend(head.as_bytes());
    out.extend(gzip(&parts.concat())?);
    Ok(out)
}

/// One gzip stream, its pieces made side by side.
fn gzip(data: &[u8]) -> Result<Vec<u8>> {
    const PIECE: usize = 4 << 20;
    let n = data.len().div_ceil(PIECE).max(1);
    let piece = |i: usize| -> Result<(Vec<u8>, Crc)> {
        let from = &data[i * PIECE..data.len().min((i + 1) * PIECE)];
        let (mut c, mut out) = (Compress::new(Compression::best(), false), Vec::with_capacity(from.len() / 2 + 1024));
        // every piece but the last ends on a whole byte, so the next can follow it
        let end = if i + 1 == n { FlushCompress::Finish } else { FlushCompress::Sync };
        loop {
            let read = c.total_in() as usize;
            let status = c.compress_vec(&from[read..], &mut out, end)?;
            let done = if i + 1 == n {
                status == flate2::Status::StreamEnd
            } else {
                c.total_in() as usize == from.len() && out.len() < out.capacity()
            };
            if done {
                break;
            }
            out.reserve(from.len() / 4 + 1024);
        }
        let mut crc = Crc::new();
        crc.update(from);
        Ok((out, crc))
    };
    let pieces: Vec<(Vec<u8>, Crc)> = (0..n).into_par_iter().map(piece).collect::<Result<_>>()?;
    let mut out = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 2, 255];
    let mut crc = Crc::new();
    for (p, c) in &pieces {
        out.extend(p);
        crc.combine(c);
    }
    out.extend(crc.sum().to_le_bytes());
    out.extend((data.len() as u32).to_le_bytes());
    Ok(out)
}

// --------------------------------------------------------------------------------------------------- scene.glb
/// A picture as WebP no larger than `side` px, through ffmpeg.
fn webp(data: &[u8], side: u32) -> Result<Vec<u8>> {
    let mut im = image::load_from_memory(data)?;
    let most = im.width().max(im.height());
    if most > side {
        let [w, h] = crate::draw::scaled([im.width(), im.height()], side as f64 / most as f64);
        im = im.resize_exact(w, h, FilterType::Lanczos3);
    }
    let mut px = im.into_rgba8();
    px.pixels_mut().for_each(|p| p.0.swap(0, 2));
    let size = format!("{}x{}", px.width(), px.height());
    let mut c = Command::new("ffmpeg");
    c.args(["-v", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", &size, "-i", "-", "-c:v", "libwebp"]);
    c.args(["-pix_fmt", "bgra", "-lossless", "0", "-quality", "85", "-compression_level", "6", "-f", "webp", "-"]);
    let mut run = c.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
    // it writes nothing before it has read the whole picture; a broken pipe is told by its exit code
    let fed = run.stdin.take().map(|mut i| i.write_all(px.as_raw()));
    let r = run.wait_with_output()?;
    if !r.status.success() || !matches!(fed, Some(Ok(()))) {
        bail!("ffmpeg: {}", String::from_utf8_lossy(&r.stderr).trim());
    }
    Ok(r.stdout)
}

/// A .glb with each picture in it as WebP no larger than `side` px (kept as it is when that is not smaller).
fn web_glb(data: &[u8], side: u32) -> Result<Vec<u8>> {
    let (js, binary) = meshes::parts(data).context("scene.glb is not a .glb")?;
    let mut doc = pyjson::loads(js)?;
    if items(&doc["buffers"]).len() != 1 {
        return Ok(data.to_vec());
    }
    let images: BTreeMap<usize, usize> =
        items(&doc["images"]).iter().enumerate().filter_map(|(i, m)| Some((m["bufferView"].as_u64()? as usize, i))).collect();
    let views = items(&doc["bufferViews"]);
    let held = |v: &Value| {
        let at = int(&v["byteOffset"]);
        binary.get(at..at + int(&v["byteLength"])).context("scene.glb ends before its description")
    };
    let smaller: BTreeMap<usize, Vec<u8>> = images
        .par_iter()
        .map(|(v, _)| {
            let old = held(&views[*v])?;
            webp(old, side).map(|new| (*v, new, old.len()))
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .filter(|(_, new, old)| new.len() < *old)
        .map(|(v, new, _)| (v, new))
        .collect();
    let (mut out, mut places) = (Vec::with_capacity(binary.len()), Vec::with_capacity(views.len()));
    for (i, v) in views.iter().enumerate() {
        let piece = smaller.get(&i).map_or_else(|| held(v), |p| Ok(p.as_slice()))?;
        out.resize(usize::next_multiple_of(out.len(), 4), 0);
        places.push([out.len(), piece.len()]);
        out.extend_from_slice(piece);
    }
    out.resize(out.len().next_multiple_of(4), 0);
    for (i, [at, n]) in places.into_iter().enumerate() {
        doc["bufferViews"][i]["byteOffset"] = json!(at);
        doc["bufferViews"][i]["byteLength"] = json!(n);
    }
    smaller.keys().for_each(|v| doc["images"][images[v]]["mimeType"] = json!("image/webp"));
    doc["buffers"][0]["byteLength"] = json!(out.len());
    crate::scene_glb::join(&doc, &out)
}

// ------------------------------------------------------------------------------------------------------- media
fn ffmpeg(args: &[&str]) -> Result<()> {
    let r = output(Command::new("ffmpeg").args(["-v", "error", "-y"]).args(args))?;
    if !r.status.success() {
        let why = String::from_utf8_lossy(&r.stderr);
        let why = tail(why.trim(), 400);
        bail!("ffmpeg: {}", if why.is_empty() { format!("exit {}", code(r.status)) } else { why.to_owned() });
    }
    Ok(())
}

/// H.264 (yuv420p, a keyframe every second), at most `side` px on its longer side, AAC sound, its index first.
fn web_video(src: &Path, dst: &Path, side: u32, crf: u32, fps: f64) -> Result<()> {
    let scale =
        format!("scale='if(gte(iw,ih),min(iw,{side}),-2)':'if(gte(iw,ih),-2,min(ih,{side}))':flags=lanczos");
    let (src, dst) = (src.display().to_string(), dst.display().to_string());
    let (crf, gop) = (crf.to_string(), (fps.round_ties_even() as i64).to_string());
    ffmpeg(&[
        "-i", &src, "-vf", &scale, "-c:v", "libx264", "-preset", "slow", "-crf", &crf, "-profile:v", "high", "-pix_fmt",
        "yuv420p", "-g", &gop, "-bf", "2", "-c:a", "aac", "-b:a", "160k", "-map_metadata", "-1", "-movflags", "+faststart",
        &dst,
    ])
}

fn has_sound(mp4: &Path) -> bool {
    let mut c = Command::new("ffprobe");
    c.args(["-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0"]).arg(mp4);
    output(&mut c).is_ok_and(|r| !r.stdout.trim_ascii().is_empty())
}

// ---------------------------------------------------------------------------------------------------- the page
/// The files a module of the page imports, as it names them.
fn imports(src: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for (at, line) in src.match_indices('\n').map(|m| m.0 + 1).chain([0]).map(|at| (at, &src[at..])) {
        let trimmed = line.trim_start();
        let rest = trimmed.strip_prefix("import").or_else(|| trimmed.strip_prefix("export"));
        let Some(rest) = rest.filter(|r| !r.starts_with(|c: char| c.is_alphanumeric() || c == '_')) else { continue };
        debug_assert!(at <= src.len());
        let mut quoted = rest.split(['"', '\'']).skip(1);
        out.extend(quoted.next().filter(|p| p.starts_with("./") || p.starts_with("../")));
    }
    out
}

/// A module's name from another's folder.
fn beside(module: &str, named: &str) -> String {
    let mut parts: Vec<&str> = module.split('/').collect();
    parts.pop();
    for p in named.split('/') {
        match p {
            "." | "" => {}
            ".." => drop(parts.pop()),
            p => parts.push(p),
        }
    }
    parts.join("/")
}

/// The page: index.html, its stylesheets and the modules js/export.js imports, with js/api_static.js as js/api.js.
fn page_files() -> Result<BTreeMap<String, &'static [u8]>> {
    let held = |n: &str| web::file(n).ok_or_else(|| anyhow!("the page has no {n}"));
    let mut files: BTreeMap<String, &'static [u8]> = BTreeMap::new();
    for (to, from) in [("index.html", "export.html"), ("app/site.css", "site.css"), ("app/export.css", "export.css")] {
        files.insert(to.to_owned(), held(from)?);
    }
    let mut todo = vec!["export.js".to_owned()];
    while let Some(module) = todo.pop() {
        let to = format!("app/js/{module}");
        if files.contains_key(&to) {
            continue;
        }
        let src = held(&format!("js/{}", if module == "api.js" { "api_static.js" } else { &module }))?;
        files.insert(to, src);
        todo.extend(imports(std::str::from_utf8(src)?).into_iter().map(|n| beside(&module, n)));
    }
    Ok(files)
}

/// Refuses to write over a folder this command did not make.
fn check_out(out: &Path) -> Result<()> {
    let empty = std::fs::read_dir(out).map_or(true, |mut d| d.next().is_none());
    let ours = || read_json(&out.join("manifest.json")).is_some_and(|m| m["generator"] == GENERATOR);
    if !empty && !ours() {
        bail!("{} is not empty and was not written by `{GENERATOR}`; pass another --out", out.display());
    }
    Ok(())
}

/// What to export and how.
pub struct Options<'a> {
    /// The outputs to export videos of; none named: all.
    pub outputs: Vec<String>,
    /// `final` (mk post's output, else its draft), `draft` or `none`.
    pub video: &'a str,
    /// The videos' longer side in px, at most, and their quality.
    pub side: u32,
    pub crf: u32,
    /// The scene's textures' longer side, at most.
    pub texture_side: u32,
    pub credits: &'a str,
    /// Each asset's slug and readme.
    pub licences: Vec<(String, PathBuf)>,
}

/// Writes the page for a project to `out`; gives the manifest (also written as manifest.json) with `out` in it.
pub fn export(proj: &Project, out: &Path, how: &Options) -> Result<Value> {
    let out = resolve(out);
    check_out(&out)?;
    if which("ffmpeg").is_none() || which("ffprobe").is_none() {
        bail!("ffmpeg and ffprobe must be on PATH");
    }
    let bake_dir = api::bake_dir(proj).context("the project has no [project] blend, so `mk build` bakes no scene")?;
    if !["bake.json", "bake.bin"].iter().all(|n| bake_dir.join(n).is_file()) {
        let d = bake_dir.display();
        bail!("no baked scene in {d}: `mk build` bakes it (`mk build --bake` a saved scene)");
    }
    let bake = pyjson::read(&bake_dir.join("bake.json"))?;
    let have: Vec<&str> = items(&bake["outputs"]).iter().filter_map(|o| o["name"].as_str()).collect();
    let outputs: Vec<&str> =
        if how.outputs.is_empty() { have.clone() } else { how.outputs.iter().map(String::as_str).collect() };
    let unknown: Vec<&str> = outputs.iter().copied().filter(|o| !have.contains(o)).collect();
    if !unknown.is_empty() {
        bail!("no output {} in the bake (outputs: {})", unknown.join(", "), have.join(", "));
    }
    let work = out.with_file_name(format!("{}.part", name(&out)));
    if work.exists() {
        std::fs::remove_dir_all(&work)?;
    }
    let data = work.join("data");
    make_dir(&data)?;
    let cache = server::cache()?;
    let mut notes = Vec::new();

    write(&data.join("bake.json"), pyjson::dumps(&bake, Style::COMPACT.utf8())?)?;
    let scene = || -> Result<[usize; 2]> {
        let blob: Vec<f32> = bytemuck::pod_collect_to_vec(&read(&bake_dir.join("bake.bin"))?);
        let packed = pack(&blob, &bake)?;
        write(&data.join("bake.mkz"), &packed)?;
        let glb = gzip(&web_glb(&read(&crate::scene_glb::scene_glb(&bake_dir)?)?, how.texture_side)?)?;
        write(&data.join("scene.glb.gz"), &glb)?;
        Ok([packed.len(), glb.len()])
    };
    // the videos are ffmpeg's work, the scene ours: side by side
    let source = |o: &str| -> Option<PathBuf> {
        let of = |preset: &str| proj.root.join("out").join(crate::play::video_name(proj, o, preset));
        let kinds: &[&str] = match how.video {
            "none" => &[],
            "final" => &["final", "draft"],
            _ => &["draft"],
        };
        kinds.iter().map(|k| of(k)).find(|p| p.is_file())
    };
    let sources: Vec<(&str, PathBuf)> = outputs.iter().filter_map(|o| Some((*o, source(o)?))).collect();
    let film = || -> Result<Vec<Value>> {
        let one = |(o, src): &(&str, PathBuf)| {
            let mp4 = data.join(format!("{o}.mp4"));
            web_video(src, &mp4, how.side, how.crf, proj.fps)?;
            draft::index(&mp4, &cache)
        };
        sources.iter().map(one).collect()
    };
    let (sizes, films) = rayon::join(scene, film);
    let ([bin, glb], films) = (sizes?, films?);
    for ((o, src), index) in sources.iter().zip(films) {
        let (n, frames) = (items(&index["samples"]).len(), int(&bake["frames"]));
        if n != frames {
            notes.push(format!("{o}: the video has {n} frames, the bake {frames}: the Video view and the clock part"));
        }
        let mut doc = json!({"url": format!("data/{o}.mp4")});
        index.as_object().into_iter().flatten().for_each(|(k, v)| doc[k] = v.clone());
        write(&data.join(format!("draft_{o}.json")), pyjson::dumps(&doc, Style::PLAIN)?)?;
        if how.video == "final" && name(src).ends_with("_draft.mp4") {
            notes.push(format!("{o}: no final video (out/{}_{o}.mp4), its draft is exported", proj.name));
        }
    }
    let drafts: Vec<&str> = sources.iter().map(|s| s.0).collect();

    let mut told = music::music(&proj.root, &cache)?;
    told.as_object_mut().map(|m| m.shift_remove("root"));
    told["checks"] = api::check_marks(proj);
    let sound = data.join("audio.m4a");
    let to = sound.display().to_string();
    let first = drafts.iter().map(|o| data.join(format!("{o}.mp4"))).find(|p| has_sound(p));
    if let Some(p) = first {
        ffmpeg(&["-i", &p.display().to_string(), "-vn", "-c:a", "copy", &to])?;
    } else if let Some(p) = told["audio"]["path"].as_str() {
        let from = format!("{:.6}", told["audio"]["offset"].as_f64().unwrap_or(0.0));
        let long = format!("{:.6}", proj.duration);
        ffmpeg(&["-ss", &from, "-t", &long, "-i", p, "-vn", "-c:a", "aac", "-b:a", "160k", &to])?;
    }
    told["audio"] = match &told["audio"]["problem"] {
        _ if sound.is_file() => json!({"url": "data/audio.m4a", "offset": 0.0}),
        Value::Null => Value::Null,
        p => json!({"problem": p}),
    };
    write(&data.join("music.json"), pyjson::dumps(&told, Style::UTF8)?)?;
    let scene = json!({"json": "data/bake.json", "bin": "data/bake.mkz", "glb": "data/scene.glb.gz", "stale": false,
                       "drafts": drafts, "sizes": {"bin": bin, "glb": glb}});
    write(&data.join("scene.json"), pyjson::dumps(&scene, Style::PLAIN)?)?;
    for (rel, b) in page_files()? {
        let p = work.join(rel);
        make_room(&p)?;
        write(&p, b)?;
    }
    if !how.credits.is_empty() {
        write(&work.join("CREDITS.md"), how.credits)?;
    }
    for (slug, readme) in &how.licences {
        let p = work.join("licences").join(slug).join(name(readme));
        make_room(&p)?;
        std::fs::copy(readme, &p).with_context(|| readme.display().to_string())?;
    }

    let mut files: Vec<(String, u64)> = Vec::new();
    for p in crate::common::walk(&work, &|_| true) {
        files.push((p.strip_prefix(&work)?.display().to_string(), p.metadata()?.len()));
    }
    files.sort_unstable();
    let listed: Vec<Value> = files.iter().map(|(p, n)| json!({"path": p, "bytes": n})).collect();
    let mut manifest = json!({"generator": GENERATOR, "mk": VERSION, "project": proj.name, "outputs": outputs,
                              "videos": drafts, "bytes": files.iter().map(|f| f.1).sum::<u64>(),
                              "scene_bytes": bin + glb, "files": listed, "notes": notes});
    write(&work.join("manifest.json"), pyjson::dumps(&manifest, KEPT.ascii())?)?;
    if out.exists() {
        std::fs::remove_dir_all(&out)?;
    }
    std::fs::rename(&work, &out)?;
    manifest["out"] = json!(out);
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The page's decoder takes one gzip stream: pieces made side by side have to read as one.
    #[test]
    fn gzip_in_pieces_is_one_stream() {
        use std::io::Read;
        let data: Vec<u8> = (0..9u32 << 20).map(|i| (i.wrapping_mul(2_654_435_761) >> 27) as u8).collect();
        let mut back = Vec::new();
        flate2::read::GzDecoder::new(gzip(&data).unwrap().as_slice()).read_to_end(&mut back).unwrap();
        assert!(back == data);
    }

    #[test]
    fn every_module_of_the_exported_page_is_there() {
        assert!(page_files().unwrap().contains_key("app/js/api.js"));
        assert_eq!(beside("scene/draw.js", "../viewer/math.js"), "viewer/math.js");
    }
}
