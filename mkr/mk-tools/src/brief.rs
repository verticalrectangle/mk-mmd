//! Briefs (docs/design.md: Briefs): what a person wants from a video, written on the Brief tab of the project's page before
//! anything is built, for the agent to answer with a treatment (a review). The part of the song is the project's clip
//! (`[audio] start` and `[project] duration`, which the tab rewrites in place, every other line of mk.toml as it was); the
//! brief keeps the rest, in `brief/brief.json`:
//!
//! | key | what |
//! |---|---|
//! | version | 1 |
//! | language | "en" (the words are timed: mk's aligner hears English) or "other" (the beats only) |
//! | video | story, cast, place, look, posting (the person's words); sizes (of [`SIZES`]); pictures |
//! | parts | `[{id, from, to, note, pictures, echo}]`: spans of song seconds that do not overlap (a line or a group of lines once the words are timed, or any stretch), what the person wants there, their pictures, and `echo` `{of: an earlier part's id, how: "same" or "bigger"}` for a part that comes back |
//! | saved, sent | when the page last saved it, when Send was pressed |
//!
//! `brief/pictures/` holds the pictures the page was given, named by a hash of their bytes; `audio/lyrics.txt` the lyrics of
//! the part, one sung line per line: written by the page, never sent back to it, never printed. Lines and words are numbers
//! and times here, never text. And `mk brief`: start a video from a song (`new`) and read what the person wants (`show`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

use anyhow::{Context, Result, anyhow, bail};
use clap::Subcommand;
use mk_base::config::{expand, resolve};
use mk_base::project::{FILENAME, Project};
use mk_base::pyjson::{self, Repr};
use serde_json::{Map, Value, json};

use crate::common::{
    KEPT, OrUsage, ProjectArg, emit, items, make_room, name, now, number, output, read_json, round, sha1, splitlines, stamp,
    tail, text, which, write,
};
use crate::site::show;

/// Where `mk timeline analyze` writes a project's timeline.
pub const TIMELINE: &str = "audio/timeline.json";
pub const BRIEF: &str = "brief/brief.json";
const PICTURES: &str = "brief/pictures";
pub const LYRICS: &str = "audio/lyrics.txt";
/// The sizes a video can have: 1080x1920, 1080x1080 and 1920x1080.
pub const SIZES: [&str; 3] = ["9x16", "1x1", "16x9"];
const LANGUAGES: [&str; 2] = ["en", "other"];
const HOW: [&str; 2] = ["same", "bigger"];
const VIDEO_TEXT: [&str; 5] = ["story", "cast", "place", "look", "posting"];
/// Characters in one field.
const TEXT_MAX: usize = 20_000;
/// Bytes.
const LYRICS_MAX: usize = 200_000;
const PICTURE_MAX: usize = 25 << 20;
const MIN_PART_S: f64 = 0.1;
const MIN_CLIP_S: f64 = 1.0;
const FPS: i64 = 30;
const PREROLL_S: i64 = 3;

/// A number as mk.toml writes it: at most three decimals, always a float.
fn num(v: f64) -> String {
    let s = format!("{v:.3}");
    let s = s.trim_end_matches('0');
    if s.ends_with('.') { format!("{s}0") } else { s.to_owned() }
}

/// Song seconds as m:ss.s.
fn mmss(t: f64) -> String {
    let t = t.max(0.0);
    format!("{}:{:04.1}", (t / 60.0).floor() as i64, t.rem_euclid(60.0))
}

// ------------------------------------------------------------------------------------------------------ the song
/// The length of an audio file in seconds (ffprobe; kept by the file's size and time).
fn song_seconds(path: &Path) -> Result<f64> {
    static KNOWN: Mutex<Option<HashMap<(PathBuf, (u64, u128)), f64>>> = Mutex::new(None);
    let p = resolve(path);
    let key = (p.clone(), stamp(&p)?);
    let known = || KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = known().as_ref().and_then(|k| k.get(&key)) {
        return Ok(*s);
    }
    let exe = which("ffprobe").context("ffprobe is not on PATH (it comes with ffmpeg)")?;
    let mut ask = Command::new(exe);
    let said = output(ask.args(["-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0"]).arg(&p))?;
    let s = String::from_utf8_lossy(&said.stdout).trim().parse::<f64>().unwrap_or(0.0);
    if !(s > 0.0) {
        let why = String::from_utf8_lossy(&said.stderr);
        let why = tail(why.trim(), 200);
        let why = if why.is_empty() { String::new() } else { format!(": {why}") };
        bail!("{} cannot be read as audio{why}", name(&p));
    }
    known().get_or_insert_default().insert(key, s);
    Ok(s)
}

fn audio(proj: &Project) -> Option<&toml::Table> {
    proj.data.get("audio").and_then(toml::Value::as_table)
}

/// The project's `[audio]` file and its seconds, or `None` when it has none or the file is missing.
pub fn song(proj: &Project) -> Result<Option<(PathBuf, f64)>> {
    let file = audio(proj).and_then(|a| a.get("file")).and_then(toml::Value::as_str).filter(|f| !f.is_empty());
    let path = file.map(|f| proj.path(f)).filter(|p| p.is_file());
    path.map(|p| song_seconds(&p).map(|s| (p, s))).transpose()
}

/// The part of the song the video is made of, in song seconds.
pub fn clip(proj: &Project) -> [f64; 2] {
    let start = number(audio(proj).and_then(|a| a.get("start"))).unwrap_or(0.0);
    [start, start + proj.duration]
}

// -------------------------------------------------------------------------------------------------- a new video
/// Starts a video at `root` from a song (copied into audio/ unless it is that file already) and, when given, its lyrics: an
/// mk.toml whose clip is the whole song, and an empty brief. Refuses a folder that is a project.
pub fn new(root: &Path, song: &Path, named: Option<&str>, lyrics: Option<&Path>) -> Result<Value> {
    let (root, src) = (resolve(root), resolve(song));
    if root.join(FILENAME).exists() {
        bail!("{} is a project already: `mk site --tab brief` opens its brief", root.display());
    }
    if !src.is_file() {
        bail!("no song {}", src.display());
    }
    let seconds = song_seconds(&src)?;
    let words = match lyrics.map(expand) {
        Some(p) if !p.is_file() => bail!("no lyrics file {}", p.display()),
        Some(p) => Some(std::fs::read_to_string(&p).with_context(|| text(&p))?),
        None => None,
    };
    let dest = root.join("audio").join(name(&src));
    if dest.exists() && resolve(&dest) != src && std::fs::read(&dest)? != std::fs::read(&src)? {
        bail!("{} is there already and is another file", dest.display());
    }
    let title = named.filter(|n| !n.is_empty()).map_or_else(|| name(&root), str::to_owned);
    let title = title.split_whitespace().collect::<Vec<_>>().join(" ");
    make_room(&dest)?;
    if !dest.exists() {
        std::fs::copy(&src, &dest)?;
        let t = std::fs::metadata(&src)?.modified()?;
        std::fs::File::options().append(true).open(&dest)?.set_modified(t)?;
    }
    let frame0 = format!("frame0 = {}", FPS * PREROLL_S + 1);
    let duration = format!("duration = {}", num((seconds * 1000.0).floor() / 1000.0));
    let quoted = |s: &str| pyjson::dumps(s, pyjson::Style::UTF8);
    let file = quoted(&format!("audio/{}", name(&src)))?;
    let toml = format!(
        "# {title}: a video made from its brief (the Brief tab: `mk site --tab brief`; brief/brief.json).\n\
         # No lyric text anywhere: words are (line, word) of audio/timeline.json.\n\
         \n\
         [project]\n\
         name = {}\n\
         fps = {FPS}\n\
         {frame0:<30}# Blender frame of clip time 0, after {PREROLL_S} s of pre-roll\n\
         {duration:<30}# clip length, seconds: the part of the song (the Brief tab sets it)\n\
         \n\
         [audio]\n\
         file = {file}\n\
         start = 0.0                   # song seconds at clip time 0 (the Brief tab sets it)\n",
        quoted(&title)?
    );
    write(&root.join(FILENAME), toml)?;
    keep(&root, &empty())?;
    let lines = words.map(|w| set_lyrics(&root, &json!(w))).transpose()?;
    Ok(json!({"project": root, "mk_toml": root.join(FILENAME), "song": dest, "seconds": round(seconds, 3),
              "lyrics_lines": lines, "brief": root.join(BRIEF)}))
}

// ------------------------------------------------------------------------------------------------------ the clip
/// A line taken apart: a table's header, or a key with its value, and what follows them.
fn header(line: &str) -> Option<&str> {
    let (name, rest) = line.trim_start().strip_prefix('[')?.split_once(']')?;
    let rest = rest.trim();
    (!name.is_empty() && !name.contains('[') && (rest.is_empty() || rest.starts_with('#'))).then(|| name.trim())
}

/// `text` (a TOML file) with `key = value` in `[table]`: the value of its line replaced (its comment kept), or a line added
/// under the table's header.
fn set_value(text: &str, table: &str, key: &str, value: f64) -> Result<String> {
    let mut lines: Vec<String> = text.split_inclusive('\n').map(str::to_owned).collect();
    let Some(head) = lines.iter().position(|l| header(l) == Some(table)) else {
        bail!("{FILENAME} has no [{table}] table: set [{table}] {key} = {} by hand", num(value));
    };
    let end = (head + 1..lines.len()).find(|j| lines[*j].trim_start().starts_with('[')).unwrap_or(lines.len());
    for line in &mut lines[head + 1..end] {
        let Some((before, after)) = line.split_once('=') else { continue };
        if before.trim() != key {
            continue;
        }
        let gap = &after[..after.len() - after.trim_start_matches([' ', '\t']).len()];
        let old = after[gap.len()..].split(['#', '\r', '\n']).next().unwrap_or_default().trim_end();
        *line = format!("{before}={gap}{}{}", num(value), &after[gap.len() + old.len()..]);
        return Ok(lines.concat());
    }
    if !lines[head].ends_with('\n') {
        lines[head].push('\n');
    }
    lines.insert(head + 1, format!("{key} = {}\n", num(value)));
    Ok(lines.concat())
}

/// Makes a stretch of the song (song seconds, at least [`MIN_CLIP_S`] long) the project's clip: `[audio] start` and
/// `[project] duration` rewritten in mk.toml, every other line as it was.
pub fn set_clip(root: &Path, start: &Value, end: &Value) -> Result<[f64; 2]> {
    let proj = Project::load(root)?;
    let (_, seconds) = song(&proj)?.context("the project has no [audio] file, so it has no song to take a part of")?;
    let (Some(start), Some(end)) = (start.as_f64(), end.as_f64()) else {
        bail!("a part is two numbers, start and end, in song seconds")
    };
    if !(0.0 <= start && start < end && end <= seconds + 0.05) {
        bail!("the part {start:.2}-{end:.2} s is not inside the song (0-{seconds:.2} s)");
    }
    let end = end.min((seconds * 1000.0).floor() / 1000.0);
    if end - start < MIN_CLIP_S {
        bail!("a part is at least {} s long", pyjson::g(MIN_CLIP_S));
    }
    let (start, dur) = (round(start, 3), round(end - start, 3));
    let path = proj.root.join(FILENAME);
    let old = std::fs::read_to_string(&path)?;
    let new = set_value(&set_value(&old, "audio", "start", start)?, "project", "duration", dur)?;
    let reads = |data: &toml::Table, table: &str, key: &str, v: f64| {
        number(data.get(table).and_then(|t| t.get(key))).is_some_and(|x| (x - v).abs() < 1e-9)
    };
    let ok = mk_base::tomllib::loads(&new)
        .is_ok_and(|d| reads(&d, "audio", "start", start) && reads(&d, "project", "duration", dur));
    if !ok {
        bail!(
            "{FILENAME} cannot be rewritten in place: set [audio] start = {} and [project] duration = {} by hand",
            num(start),
            num(dur)
        );
    }
    write(&path, new)?;
    Ok([start, round(start + dur, 3)])
}

/// How many `[[shot]]` entries the project has: the clip carries them.
pub fn shots(proj: &Project) -> usize {
    proj.data.get("shot").and_then(toml::Value::as_array).map_or(0, Vec::len)
}

// ------------------------------------------------------------------------------------------ lyrics and pictures
/// How many sung lines the project's lyrics file has, or `None` without one.
pub fn lyrics_lines(root: &Path) -> Option<usize> {
    let said = std::fs::read(root.join(LYRICS)).ok()?;
    Some(splitlines(&String::from_utf8_lossy(&said)).iter().filter(|l| !l.trim().is_empty()).count())
}

/// Keeps the lyrics of the part (one sung line per line; blank lines dropped); empty text removes them. Gives how many lines
/// there are, never the text.
pub fn set_lyrics(root: &Path, said: &Value) -> Result<usize> {
    let said = said.as_str().context("lyrics are text, one sung line per line")?;
    if said.len() > LYRICS_MAX {
        bail!("lyrics are at most {} kB", LYRICS_MAX / 1000);
    }
    let lines: Vec<&str> = said.split(['\n', '\r']).map(str::trim).filter(|l| !l.is_empty()).collect();
    let p = root.join(LYRICS);
    if lines.is_empty() {
        if p.exists() {
            std::fs::remove_file(&p)?;
        }
        return Ok(0);
    }
    make_room(&p)?;
    write(&p, lines.join("\n") + "\n")?;
    Ok(lines.len())
}

/// Keeps a picture the page was given in brief/pictures/, named by a hash of its bytes; gives its path in the project.
/// Anything but a PNG, JPEG, WebP or GIF image is refused.
pub fn add_picture(root: &Path, data: &[u8]) -> Result<String> {
    if data.is_empty() {
        bail!("an empty picture");
    }
    if data.len() > PICTURE_MAX {
        bail!("a picture is at most {} MB", PICTURE_MAX >> 20);
    }
    let kind = image::guess_format(data).map_err(|e| anyhow!("not a picture: {e}"))?;
    let ending = match kind {
        image::ImageFormat::Png => ".png",
        image::ImageFormat::Jpeg => ".jpg",
        image::ImageFormat::WebP => ".webp",
        image::ImageFormat::Gif => ".gif",
        k => bail!("a {k:?} picture: PNG, JPEG, WebP or GIF"),
    };
    image::load_from_memory_with_format(data, kind).map_err(|e| anyhow!("not a picture: {e}"))?;
    let rel = format!("{PICTURES}/{}{ending}", &sha1(data)[..16]);
    let out = root.join(&rel);
    make_room(&out)?;
    write(&out, data)?;
    Ok(rel)
}

// ---------------------------------------------------------------------------------------------------- the brief
fn no_video() -> Map<String, Value> {
    let words = VIDEO_TEXT.iter().map(|k| ((*k).to_owned(), json!("")));
    words.chain([("sizes".to_owned(), json!([])), ("pictures".to_owned(), json!([]))]).collect()
}

fn empty() -> Value {
    json!({"version": 1, "language": "en", "video": no_video(), "parts": [], "saved": null, "sent": null})
}

/// The brief of the project at `root` (an empty one when it has none yet).
pub fn read(root: &Path) -> Result<Value> {
    let p = root.join(BRIEF);
    let mut doc = empty();
    if !p.is_file() {
        return Ok(doc);
    }
    let got = pyjson::read(&p).map_err(|e| anyhow!("{BRIEF} cannot be read: {e:#}"))?;
    let Value::Object(got) = got else { bail!("{BRIEF} is not a brief") };
    for (k, v) in got {
        let Some(slot) = doc.get_mut(&k) else { continue };
        if k == "video" {
            if let (Some(all), Value::Object(v)) = (slot.as_object_mut(), v) {
                all.extend(v);
            }
        } else {
            *slot = v;
        }
    }
    Ok(doc)
}

fn keep(root: &Path, doc: &Value) -> Result<()> {
    let p = root.join(BRIEF);
    make_room(&p)?;
    write(&p, pyjson::dumps(doc, KEPT)?)
}

fn pictures(root: &Path, given: &Value, at: &str, problems: &mut Vec<String>) -> Vec<String> {
    let Some(given) = given.as_array() else {
        problems.push(format!("{at}: pictures are a list of paths in {PICTURES}/"));
        return Vec::new();
    };
    let base = resolve(root.join(PICTURES));
    let mut out: Vec<String> = Vec::new();
    for x in given {
        let there = x.as_str().filter(|x| {
            let p = resolve(root.join(x));
            p.parent() == Some(&base) && p.is_file()
        });
        match there {
            None => problems.push(format!("{at}: {} is not a picture in {PICTURES}/", x.repr())),
            Some(x) if out.iter().any(|o| o == x) => {}
            Some(x) => out.push(x.to_owned()),
        }
    }
    out
}

fn words(v: &Value, at: &str, problems: &mut Vec<String>) -> String {
    let Some(v) = v.as_str() else {
        problems.push(format!("{at} is text"));
        return String::new();
    };
    if v.chars().count() > TEXT_MAX {
        problems.push(format!("{at} is at most {TEXT_MAX} characters"));
    }
    v.to_owned()
}

fn one_of(set: &[&str], v: &Value) -> bool {
    v.as_str().is_some_and(|v| set.contains(&v))
}

/// `p1`, `p2` ... `p9999`
fn part_id(v: &Value) -> Option<&str> {
    let digits = v.as_str()?.strip_prefix('p')?;
    let ok = (1..=4).contains(&digits.len()) && !digits.starts_with('0') && digits.bytes().all(|b| b.is_ascii_digit());
    ok.then(|| v.as_str()).flatten()
}

/// The editable part of a brief (`{language, video, parts}`) checked against the song (`seconds` long, `None` without one):
/// parts sorted by time. A part may lie outside the clip (the part of the song changed after it was written): [`show`] says
/// so. An error names every problem.
fn check(given: &Value, root: &Path, seconds: Option<f64>) -> Result<Map<String, Value>> {
    let given = given.as_object().context("a brief is {language, video, parts}")?;
    let mut problems: Vec<String> = given
        .keys()
        .filter(|k| !["language", "video", "parts"].contains(&k.as_str()))
        .map(|k| format!("unknown key {} (a brief has language, video and parts)", k.repr()))
        .collect();
    let language = given.get("language").cloned().unwrap_or(json!("en"));
    if !one_of(&LANGUAGES, &language) {
        problems.push(format!("language {}: one of {}", language.repr(), LANGUAGES.join(", ")));
    }
    let mut video = no_video();
    let none = Map::new();
    let said = given.get("video").map_or(Some(&none), Value::as_object).unwrap_or_else(|| {
        problems.push(format!("video is {{{}, sizes, pictures}}", VIDEO_TEXT.join(", ")));
        &none
    });
    for (k, x) in said {
        let v = match k.as_str() {
            k if VIDEO_TEXT.contains(&k) => json!(words(x, &format!("video {k}"), &mut problems)),
            "sizes" => {
                let all = x.as_array().filter(|a| {
                    a.iter().enumerate().all(|(i, s)| one_of(&SIZES, s) && !a[..i].contains(s))
                });
                match all {
                    Some(a) => json!(a),
                    None => {
                        problems.push(format!("video sizes: each one of {}, once", SIZES.join(", ")));
                        continue;
                    }
                }
            }
            "pictures" => json!(pictures(root, x, "video", &mut problems)),
            _ => {
                problems.push(format!("video: unknown key {}", k.repr()));
                continue;
            }
        };
        video.insert(k.clone(), v);
    }
    let mut raw = given.get("parts").map_or(&[][..], items);
    if given.get("parts").is_some_and(|p| !p.is_array()) {
        problems.push("parts are a list".to_owned());
    }
    if !raw.is_empty() && seconds.is_none() {
        problems.push("the project has no song, so it has no parts".to_owned());
        raw = &[];
    }
    let seconds = seconds.unwrap_or(0.0);
    let (mut parts, mut ids): (Vec<(f64, f64, Value)>, Vec<&str>) = (Vec::new(), Vec::new());
    for (k, p) in raw.iter().enumerate() {
        const KEYS: [&str; 6] = ["id", "from", "to", "note", "pictures", "echo"];
        let at = format!("part {}", k + 1);
        let Some(p) = p.as_object() else {
            problems.push(format!("{at} is {{id, from, to, note, pictures, echo}}"));
            continue;
        };
        let mut extra: Vec<String> = p.keys().filter(|k| !KEYS.contains(&k.as_str())).map(|k| k.repr()).collect();
        if !extra.is_empty() {
            extra.sort_unstable();
            problems.push(format!("{at}: unknown {}", extra.join(", ")));
        }
        let get = |k: &str| p.get(k).unwrap_or(&Value::Null);
        let id = get("id");
        if part_id(id).is_none_or(|i| ids.contains(&i)) {
            problems.push(format!("{at}: id {} (p1, p2 ...: once each)", id.repr()));
        }
        ids.extend(id.as_str());
        let (Some(a), Some(b)) = (get("from").as_f64(), get("to").as_f64()) else {
            problems.push(format!("{at}: from and to are song seconds"));
            continue;
        };
        if b - a < MIN_PART_S || a < -0.01 || b > seconds + 0.05 {
            problems.push(format!(
                "{at}: {}-{} is not a stretch of the song (0:00.0-{})",
                mmss(a),
                mmss(b),
                mmss(seconds)
            ));
        }
        let mut echo = get("echo").clone();
        let right = |e: &Value| {
            e.as_object().is_some_and(|o| o.len() == 2) && e["of"].is_string() && one_of(&HOW, &e["how"])
        };
        if !echo.is_null() && !right(&echo) {
            problems.push(format!("{at}: echo is {{of: an earlier part's id, how: {}}}", HOW.map(|h| h.repr()).join(" or ")));
            echo = Value::Null;
        }
        if !echo.is_null() {
            echo = json!({"of": echo["of"], "how": echo["how"]});
        }
        let (a, b) = (round(a, 3), round(b, 3));
        let note = p.get("note").map(|n| words(n, &format!("{at} note"), &mut problems)).unwrap_or_default();
        let pics = p.get("pictures").map(|x| pictures(root, x, &at, &mut problems)).unwrap_or_default();
        let part = json!({"id": id, "from": a, "to": b, "note": note, "pictures": pics, "echo": echo});
        parts.push((a, b, part));
    }
    parts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let id = |p: &Value| p["id"].as_str().map_or_else(|| p["id"].repr(), str::to_owned);
    for w in parts.windows(2) {
        let ((_, end, prev), (from, _, p)) = (&w[0], &w[1]);
        if *from < end - 1e-6 {
            problems.push(format!("{} ({}) overlaps {} (until {})", id(p), mmss(*from), id(prev), mmss(*end)));
        }
    }
    for (i, (_, _, p)) in parts.iter().enumerate() {
        let of = &p["echo"]["of"];
        if !of.is_null() && !parts[..i].iter().any(|q| &q.2["id"] == of) {
            problems.push(format!("{}: it comes back from {}, which is no part before it", id(p), of.repr()));
        }
    }
    if !problems.is_empty() {
        bail!("{}", problems.join("\n"));
    }
    let parts: Vec<Value> = parts.into_iter().map(|p| p.2).collect();
    Ok([("language".to_owned(), language), ("video".to_owned(), video.into()), ("parts".to_owned(), parts.into())]
        .into_iter()
        .collect())
}

/// Lays the checked part of a brief over the whole.
fn lay(doc: &mut Value, checked: Map<String, Value>) {
    checked.into_iter().for_each(|(k, v)| doc[k] = v);
}

/// Keeps what the page gives (see [`check`]); gives the brief as written.
pub fn save(root: &Path, given: &Value) -> Result<Value> {
    let proj = Project::load(root)?;
    let clean = check(given, &proj.root, song(&proj)?.map(|s| s.1))?;
    let mut doc = read(&proj.root)?;
    lay(&mut doc, clean);
    doc["saved"] = json!(now());
    keep(&proj.root, &doc)?;
    Ok(doc)
}

// ------------------------------------------------------------------------------------------- what the agent reads
/// The project's timeline in song seconds, numbers only: the stretch it was analysed on, bpm, beats, downbeats, and the lines
/// (numbered as the file numbers them) with each word's start and end. `None` without one.
pub fn timeline(proj: &Project) -> Option<Value> {
    let tl = read_json(&proj.path(TIMELINE)).filter(Value::is_object)?;
    let t0 = tl["audio"]["start"].as_f64().unwrap_or_else(|| clip(proj)[0]);
    let dur = tl["audio"]["duration"].as_f64().unwrap_or(proj.duration);
    let at = |v: &Value| v.as_f64().map(|v| round(t0 + v, 3));
    let times = |k: &str| items(&tl[k]).iter().filter_map(at).collect::<Vec<f64>>();
    let mut lines = Vec::new();
    for (i, l) in items(&tl["lines"]).iter().enumerate() {
        let words = items(&l["words"]).iter().filter_map(|w| Some([at(&w["start"])?, at(&w["end"])?]));
        let words: Vec<[f64; 2]> = words.collect();
        if let (Some(a), Some(z)) = (words.first(), words.last()) {
            lines.push(json!({"line": i + 1, "start": a[0], "end": z[1], "words": words}));
        }
    }
    Some(json!({"start": round(t0, 3), "end": round(t0 + dur, 3), "bpm": tl["bpm"].as_f64(), "beats": times("beats"),
                "downbeats": times("downbeats"), "lines": lines, "words_source": tl["words_source"]}))
}

/// The lines, the first and last words (line, word) and the bars (from the downbeats) of song seconds a..b.
fn covered(tl: &Value, a: f64, b: f64) -> Value {
    let mid = |s: &Value, e: &Value| {
        let m = (s.as_f64().unwrap_or(0.0) + e.as_f64().unwrap_or(0.0)) / 2.0;
        a <= m && m <= b
    };
    let all = items(&tl["lines"]);
    let mut lines = all.iter().filter(|l| mid(&l["start"], &l["end"])).map(|l| &l["line"]);
    let each = |l: &'_ Value| -> Vec<Value> {
        let own = items(&l["words"]).iter().enumerate().filter(|(_, w)| mid(&w[0], &w[1]));
        own.map(|(j, _)| json!([l["line"], j + 1])).collect()
    };
    let words: Vec<Value> = all.iter().flat_map(each).collect();
    let lines = lines.next().map(|f| [f.clone(), lines.last().unwrap_or(f).clone()]);
    let words = words.first().zip(words.last());
    let down: Vec<f64> = items(&tl["downbeats"]).iter().filter_map(Value::as_f64).collect();
    // bar k starts at downbeat k; 0 is the pickup
    let bars = (!down.is_empty()).then(|| {
        let first = down.iter().filter(|x| **x <= a + 1e-3).count();
        [first, first.max(down.iter().filter(|x| **x < b - 1e-3).count())]
    });
    json!({"lines": lines, "words": words, "bars": bars})
}

/// What the agent reads (`mk brief show`): the brief with each part placed on the song and on the clip (`in_clip` false for a
/// part the clip no longer holds) with the lines, words and bars it covers, pictures as paths, `open` (the stretches of the
/// clip no part covers: the agent's to fill), the lyrics' line count and the timeline's numbers. Never lyric text.
pub fn show(root: &Path) -> Result<Value> {
    let proj = Project::load(root)?;
    let root = &proj.root;
    let mut doc = read(root)?;
    let song = song(&proj)?;
    let own = json!({"language": doc["language"], "video": doc["video"], "parts": doc["parts"]});
    lay(&mut doc, check(&own, root, song.as_ref().map(|s| s.1))?);
    let [c0, c1] = clip(&proj);
    let tl = timeline(&proj);
    let path = |x: &Value| json!(root.join(x.as_str().unwrap_or_default()));
    let paths = |v: &Value| items(v).iter().map(path).collect::<Vec<_>>();
    let (parts, mut out, mut held) = (items(&doc["parts"]), Vec::new(), Vec::new());
    for (k, p) in parts.iter().enumerate() {
        let (a, b) = (p["from"].as_f64().unwrap_or(0.0), p["to"].as_f64().unwrap_or(0.0));
        let mut item = json!({"n": k + 1, "id": p["id"], "song": [a, b], "clip": [round(a - c0, 3), round(b - c0, 3)],
                              "in_clip": a >= c0 - 0.01 && b <= c1 + 0.01, "seconds": round(b - a, 3),
                              "lines": null, "words": null, "bars": null, "note": p["note"],
                              "pictures": paths(&p["pictures"]), "echo": null});
        if let Some(Value::Object(c)) = tl.as_ref().map(|t| covered(t, a, b)) {
            c.into_iter().for_each(|(k, v)| item[k] = v);
        }
        let echo = &p["echo"];
        if !echo.is_null() {
            let of = parts.iter().position(|q| q["id"] == echo["of"]).map(|i| i + 1);
            item["echo"] = json!({"part": of, "id": echo["of"], "how": echo["how"]});
        }
        out.push(item);
        if b > c0 && a < c1 {
            held.push((a.max(c0), b.min(c1)));
        }
    }
    held.push((c1, c1));
    let (mut open, mut t) = (Vec::new(), c0);
    for (a, b) in held {
        if a - t >= 0.5 {
            open.push(json!({"song": [round(t, 3), round(a, 3)], "clip": [round(t - c0, 3), round(a - c0, 3)]}));
        }
        t = t.max(b);
    }
    let timed = tl.map(|t| {
        let ends = |k: &str, c: f64| (t[k].as_f64().unwrap_or(f64::INFINITY) - c).abs() < 0.01;
        let lines = items(&t["lines"]);
        let words: usize = lines.iter().map(|l| items(&l["words"]).len()).sum();
        json!({"file": proj.path(TIMELINE), "matches_clip": ends("start", c0) && ends("end", c1), "bpm": t["bpm"],
               "beats": items(&t["beats"]).len(), "bars": items(&t["downbeats"]).len(), "lines": lines.len(),
               "words": words, "words_source": t["words_source"]})
    });
    let mut video: Map<String, Value> =
        VIDEO_TEXT.iter().chain(&["sizes"]).map(|k| ((*k).to_owned(), doc["video"][*k].clone())).collect();
    video.insert("pictures".into(), json!(paths(&doc["video"]["pictures"])));
    let whole = song.as_ref().is_some_and(|s| c0 < 0.01 && c1 > s.1 - 0.05);
    Ok(json!({
        "project": root, "name": proj.name, "file": root.join(BRIEF), "saved": doc["saved"], "sent": doc["sent"],
        "song": song.map(|s| json!({"file": s.0, "seconds": round(s.1, 3)})),
        "clip": {"start": round(c0, 3), "end": round(c1, 3), "seconds": round(c1 - c0, 3), "whole_song": whole},
        "lyrics": lyrics_lines(root).map(|n| json!({"file": root.join(LYRICS), "lines": n})),
        "language": doc["language"], "timeline": timed, "video": video, "parts": out, "open": open,
    }))
}

/// What the agent reads when the brief is sent: the part of the song, the video, each part with its lines and the person's
/// note.
fn message(root: &Path) -> Result<String> {
    let b = show(root)?;
    let s = |v: &Value| v.as_str().unwrap_or_default().to_owned();
    let f = |v: &Value| v.as_f64().unwrap_or(0.0);
    let flat = |v: &Value| v.as_str().unwrap_or_default().split_whitespace().collect::<Vec<_>>().join(" ");
    let (c, tl, v) = (&b["clip"], &b["timeline"], &b["video"]);
    let mut lines = vec![format!("Brief sent: {} ({}).", s(&b["name"]), s(&b["file"]))];
    let mut head =
        format!("The part: {}-{} of the song ({:.1} s", mmss(f(&c["start"])), mmss(f(&c["end"])), f(&c["seconds"]));
    head += if c["whole_song"] == true { ", the whole song)" } else { ")" };
    if tl["lines"].as_u64().is_some_and(|n| n > 0) {
        let moved = if tl["matches_clip"] == true { "" } else { " before the part changed" };
        head += &format!(", {} lines timed{moved}", tl["lines"]);
    }
    let sizes: Vec<String> = items(&v["sizes"]).iter().map(s).collect();
    if !sizes.is_empty() {
        head += &format!("; sizes {}", sizes.join(", "));
    }
    lines.push(head + ".");
    let labels = [("story", "the story"), ("cast", "who's in it"), ("place", "where"), ("look", "the look"),
                  ("posting", "posted on")];
    let said = labels.iter().map(|(k, l)| (l, flat(&v[*k]))).filter(|(_, t)| !t.is_empty());
    let mut bits: Vec<String> = said.map(|(l, t)| format!("{l}: {t}")).collect();
    let pictures = |v: &Value| match items(v).len() {
        0 => None,
        1 => Some("1 picture".to_owned()),
        n => Some(format!("{n} pictures")),
    };
    bits.extend(pictures(&v["pictures"]));
    if !bits.is_empty() {
        lines.push(format!("Video: {}.", bits.join("; ")));
    }
    for p in items(&b["parts"]) {
        let mut at = match items(&p["lines"]) {
            [a, z] if a == z => format!("line {a}, "),
            [a, z] => format!("lines {a}-{z}, "),
            _ => String::new(),
        };
        at += &format!("{}-{}", mmss(f(&p["song"][0])), mmss(f(&p["song"][1])));
        if !p["echo"].is_null() {
            let how = if p["echo"]["how"] == "same" { "the same" } else { "bigger" };
            at += &format!(", comes back from part {}, {how}", p["echo"]["part"]);
        }
        if p["in_clip"] == false {
            at += ", outside the part of the song";
        }
        let pics = pictures(&p["pictures"]).map(|n| format!(" [{n}]")).unwrap_or_default();
        let note = flat(&p["note"]);
        lines.push(format!("Part {} ({at}): {}{pics}", p["n"], if note.is_empty() { "(no note)" } else { &note }));
    }
    lines.push(format!("`mk brief show --project {}` reads it all (times, lines, bars, pictures).", s(&b["project"])));
    Ok(lines.join("\n"))
}

/// Sends the brief: it gets the time; gives the message the agent reads.
pub fn send(root: &Path) -> Result<String> {
    let said = message(root)?;
    let mut doc = read(root)?;
    doc["sent"] = json!(now());
    keep(root, &doc)?;
    Ok(said)
}

// ---------------------------------------------------------------------------------------------------- the command
const HELP: &str = "\
A video starts from a brief (docs/design.md: Briefs): the part of the song, what the person wants for each line
or group of lines, and the video as a whole. `new` makes the project (the song copied into audio/, an mk.toml whose
clip is the whole song, an empty brief) and opens its Brief tab beside this pane: there the person chooses the part,
pastes its lyrics, times the words and writes; Send types the brief into the pane of the agent that opened the page.
`show` prints it with each part on the song and on the clip (song and clip seconds, the lines, words and bars it
covers), the stretches no part covers, the lyrics' line count and the timeline's numbers: numbers and the person's
words, never lyric text.

Examples:
  mk brief new ~/videos/blue --song ~/Music/blue.flac             # the project; its Brief tab opens beside this pane
  mk brief new ~/videos/blue --song blue.flac --lyrics blue.txt   # with the lyrics, one sung line per line
  mk brief show                                                   # this project's brief, as the agent reads it
  mk site --tab brief                                             # the Brief tab again
";

/// start a video from a song and read what the person wants (the Brief tab)
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    #[command(subcommand)]
    pub action: Action,
}

#[derive(Subcommand, Debug)]
pub enum Action {
    /// a project from a song, its Brief tab opened
    New {
        /// the project's folder (made when missing; refused when it has an mk.toml)
        dir: PathBuf,
        /// the song (copied into audio/)
        #[arg(long)]
        song: PathBuf,
        /// its lyrics, one sung line per line (kept as audio/lyrics.txt, never printed)
        #[arg(long)]
        lyrics: Option<PathBuf>,
        /// the project's name (default: the folder's)
        #[arg(long)]
        name: Option<String>,
        /// where the page opens in Tern (default: right of this pane)
        #[arg(long = "where", default_value = "right", value_parser = show::PLACES)]
        place: String,
        /// make the project, open no page
        #[arg(long)]
        no_open: bool,
    },
    /// the brief as the agent reads it: numbers and the person's words, no lyrics
    Show {
        #[command(flatten)]
        project: ProjectArg,
    },
}

pub fn run(args: Args) -> Result<()> {
    match args.action {
        Action::New { dir, song, lyrics, name, place, no_open } => {
            let mut out = new(&dir, &song, name.as_deref(), lyrics.as_deref()).or_usage()?;
            if !no_open {
                let opened = show::page("project", out["project"].as_str().unwrap_or_default()).and_then(|url| {
                    let url = url + "&tab=brief";
                    show::show(&url, &place, None).map(|how| (url, how))
                });
                match opened {
                    Ok((url, (how, at))) => {
                        out["url"] = json!(url);
                        out[how] = at;
                    }
                    Err(e) => {
                        out["not_opened"] = json!(format!(
                            "the page did not open ({e:#}): `mk site --tab brief` in the project opens it"
                        ));
                    }
                }
            }
            emit(&out)
        }
        Action::Show { project } => emit(&show(&project.need()?.root).or_usage()?),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Brief tab rewrites two lines of a file a person wrote: everything else of it stays.
    #[test]
    fn a_clip_is_set_in_place() {
        let old = "[project]\nname = \"a\"\n  duration=12 # long\r\n[[shot]]\nduration = 3\n[audio] # song\nfile = \"x\"";
        let new = set_value(&set_value(old, "project", "duration", 7.25).unwrap(), "audio", "start", 3.0).unwrap();
        assert_eq!(
            new,
            "[project]\nname = \"a\"\n  duration=7.25 # long\r\n[[shot]]\nduration = 3\n[audio] # song\nstart = 3.0\nfile = \"x\""
        );
        assert!(set_value("[a]\n", "b", "c", 1.0).is_err());
    }
}
