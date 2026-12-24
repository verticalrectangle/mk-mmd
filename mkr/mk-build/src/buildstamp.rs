//! Whether a build would make again what the last one made (docs/design.md: Building).
//!
//! A build that succeeds leaves a stamp, `<cache>/build/<hash of the scene's path>.json`: the hash of its job (the project but
//! its mk.toml tables, the stages and paths asked for, the configuration, the program), the hash of each top-level table of
//! mk.toml the build looked at ([`Tables`]; all of mk.toml when it read it whole), the hash of what it took from tables through
//! a function run again here ([`Derive`]: the cut's plan), every file it read, each with its size, mtime and content
//! fingerprint, the names in every folder it listed, and the files it made with their size and mtime. A build with the same
//! job whose tables, derived values and files are all as they were (a file the same size and mtime, or else the same content)
//! and whose made files are untouched would make them again: [`check`] answers the last build's report. A table no stage reads
//! (`[[fx]]`, `[post]`, a render preset) is no input. What is not an input either: the project's cache (each entry is keyed by
//! its own inputs), what the build itself wrote or read and removed, the job folders, /proc, /sys, /dev and /run.
//!
//! [`cameras`], [`looks`] and [`member`] answer for a build that differs from the last one only in some shots' cameras, only
//! in looks, or only in one cast member's own tables. Grade A.

use crate::shotspec;
use anyhow::{Context, Result};
use mk_base::cache;
use mk_base::pyjson::{Repr, from_toml};
use mk_base::table::truthy;
use serde::{Deserialize, Serialize};
use serde_json::Value as Json;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::ErrorKind;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf, absolute};
use std::sync::{Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};
use toml::{Table, Value};

/// Of the stamps' form.
const VERSION: u32 = 1;
/// A build that read mk.toml whole.
pub const ALL: &str = "*";
/// The stamps' folder in the project's cache.
const FOLDER: &str = "build";
/// Folders a build writes beside the scene.
const SIDECARS: [&str; 3] = ["bake", "wear", "cloth"];
const SYSTEM: [&str; 4] = ["/proc", "/sys", "/dev", "/run"];

// ------------------------------------------------------------------------------------------------- hashes
fn put(h: &mut blake3::Hasher, v: &Value) {
    let mut one = |tag: u8, b: &[u8]| {
        h.update(&[tag]);
        h.update(&(b.len() as u64).to_le_bytes());
        h.update(b);
    };
    match v {
        Value::String(s) => one(b's', s.as_bytes()),
        Value::Integer(n) => one(b'i', &n.to_le_bytes()),
        Value::Float(x) => one(b'f', &x.to_bits().to_le_bytes()),
        Value::Boolean(b) => one(b'b', &[*b as u8]),
        Value::Datetime(d) => one(b'd', d.to_string().as_bytes()),
        Value::Array(a) => {
            one(b'a', &(a.len() as u64).to_le_bytes());
            a.iter().for_each(|v| put(h, v));
        }
        Value::Table(t) => put_table(h, t),
    }
}

/// A table's keys in order of name: the order they are written in changes nothing.
fn put_table(h: &mut blake3::Hasher, t: &Table) {
    h.update(b"t");
    h.update(&(t.len() as u64).to_le_bytes());
    let mut keys: Vec<(&String, &Value)> = t.iter().collect();
    keys.sort_unstable_by_key(|k| k.0);
    for (k, v) in keys {
        h.update(&(k.len() as u64).to_le_bytes());
        h.update(k.as_bytes());
        put(h, v);
    }
}

fn digest(f: impl FnOnce(&mut blake3::Hasher)) -> String {
    let mut h = blake3::Hasher::new();
    f(&mut h);
    h.finalize().to_hex().to_string()
}

fn of_value(v: &Value) -> String {
    digest(|h| put(h, v))
}

fn of_table(t: &Table) -> String {
    digest(|h| put_table(h, t))
}

fn put_json(h: &mut blake3::Hasher, v: &Json) {
    match v {
        Json::Object(o) => {
            h.update(b"t");
            h.update(&(o.len() as u64).to_le_bytes());
            let mut keys: Vec<(&String, &Json)> = o.iter().collect();
            keys.sort_unstable_by_key(|k| k.0);
            for (k, v) in keys {
                h.update(&(k.len() as u64).to_le_bytes());
                h.update(k.as_bytes());
                put_json(h, v);
            }
        }
        Json::Array(a) => {
            h.update(b"a");
            h.update(&(a.len() as u64).to_le_bytes());
            a.iter().for_each(|v| put_json(h, v));
        }
        v => {
            let s = v.to_string();
            h.update(&(s.len() as u64).to_le_bytes());
            h.update(s.as_bytes());
        }
    }
}

pub fn of_json(v: &Json) -> String {
    digest(|h| put_json(h, v))
}

/// The hash of a build's job.
pub fn job_key<T: Serialize + ?Sized>(job: &T) -> Result<String> {
    Ok(of_json(&serde_json::to_value(job)?))
}

/// {name: hash} of the top-level tables of mk.toml's `data`, each as present or not and its value ([`ALL`]: the whole).
pub fn tables<'a>(data: &Table, names: impl IntoIterator<Item = &'a str>) -> BTreeMap<String, String> {
    let hash = |n: &str| match data.get(n) {
        _ if n == ALL => of_table(data),
        Some(v) => of_value(v),
        None => String::new(),
    };
    names.into_iter().map(|n| (n.to_string(), hash(n))).collect()
}

// ------------------------------------------------------------------------------------- what a build reads
#[derive(Debug, Default)]
struct Seen {
    by: BTreeMap<String, BTreeSet<String>>,
    taken: BTreeSet<String>,
}

/// mk.toml's tables as a build reads them: which top-level tables its stages looked at, present or not, and what they take
/// through a function of its own.
#[derive(Debug)]
pub struct Tables {
    data: Table,
    seen: Mutex<Seen>,
}

impl Tables {
    pub fn new(data: Table) -> Tables {
        Tables { data, seen: Mutex::default() }
    }

    /// The tables as a stage sees them ("" outside the stages).
    pub fn stage<'a>(&'a self, stage: &'a str) -> Reader<'a> {
        Reader { tables: self, stage }
    }

    fn seen<T>(&self, f: impl FnOnce(&mut Seen) -> T) -> T {
        f(&mut self.seen.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// The names of the tables looked at with the stages that looked at each, and of what was taken through a function.
    pub fn reads(&self) -> (BTreeMap<String, BTreeSet<String>>, BTreeSet<String>) {
        self.seen(|s| (s.by.clone(), s.taken.clone()))
    }
}

/// A stage's view of [`Tables`]: every look is noted.
#[derive(Clone, Copy, Debug)]
pub struct Reader<'a> {
    tables: &'a Tables,
    stage: &'a str,
}

impl<'a> Reader<'a> {
    fn note(&self, key: &str) {
        self.tables.seen(|s| {
            let by = match s.by.get_mut(key) {
                Some(by) => by,
                None => s.by.entry(key.to_string()).or_default(),
            };
            if !by.contains(self.stage) {
                by.insert(self.stage.to_string());
            }
        });
    }

    pub fn get(&self, key: &str) -> Option<&'a Value> {
        self.note(key);
        self.tables.data.get(key)
    }

    /// All of mk.toml.
    pub fn whole(&self) -> &'a Table {
        self.note(ALL);
        &self.tables.data
    }

    /// All of mk.toml for the function `name` a stamp runs again ([`Derive`]), which answers for what it reads.
    pub fn taking(&self, name: &str) -> &'a Table {
        self.tables.seen(|s| s.taken.insert(name.to_string()));
        &self.tables.data
    }
}

// ------------------------------------------------------------------------------------------ what is derived
/// What a build takes from mk.toml through a function: its value, and the summary of the cut's effects for the shots' report
/// when it has some.
#[derive(Clone, Debug, Default)]
pub struct Derived {
    pub value: Json,
    pub effects: Option<Json>,
}

/// The functions a build takes values from mk.toml through, by name. `cut` is the cut's plan: `{needs: the frames each shot
/// lends to transitions, inserts and collages, points: [frame, key, expression, shot] the layers ask for, dives: a quad
/// insert's}` or `{error: the plan's}`.
pub type Derive<'a> = dyn Fn(&str, &Table) -> Result<Derived> + 'a;

/// What the build takes from the cut's plan but the shot cutting on each point's frame: all a move of a cut's time changes in
/// it, besides the cameras.
pub fn cut_frames(value: &Json) -> Json {
    let Some(points) = value.get("points").and_then(Json::as_array) else { return value.clone() };
    let short = |p: &Json| match p {
        Json::Array(p) => p.iter().take(3).cloned().collect(),
        p => p.clone(),
    };
    let mut got = serde_json::json!({"needs": value["needs"], "points": points.iter().map(short).collect::<Json>()});
    if let Some(d) = value.get("dives").filter(|d| !d.is_null()) {
        got["dives"] = d.clone();
    }
    got
}

pub type Hashes = BTreeMap<String, Option<String>>;

/// The hashes of what the functions `names` give, and what they give. One that fails gives none, which no stamp takes for the
/// same: the build runs (and says what is wrong, if anything).
fn derived<'a>(
    data: &Table,
    names: impl IntoIterator<Item = &'a String>,
    derive: &Derive,
) -> (Hashes, BTreeMap<String, Derived>) {
    let (mut hashes, mut values) = (Hashes::new(), BTreeMap::new());
    for n in names {
        let got = derive(n, data).ok();
        hashes.insert(n.clone(), got.as_ref().map(|g| of_json(&g.value)));
        values.extend(got.map(|g| (n.clone(), g)));
    }
    (hashes, values)
}

/// The last build's report with what it says of the cut's plan made from today's mk.toml: those tables may have changed
/// without a change to what the build made.
fn report(mut result: Json, derived: &BTreeMap<String, Derived>) -> Json {
    let shots = result.get_mut("stages").and_then(|s| s.get_mut("shots")).and_then(Json::as_object_mut);
    if let (Some(cut), Some(shots)) = (derived.get("cut"), shots) {
        match &cut.effects {
            Some(e) => shots.insert("_cut_effects".into(), e.clone()),
            None => shots.shift_remove("_cut_effects"),
        };
    }
    result
}

// --------------------------------------------------------------------------------------------------- files
/// A file's size and mtime (ns).
pub type FileStamp = (u64, i64);

/// None when there is no such file.
pub fn file_stamp(path: impl AsRef<Path>) -> Option<FileStamp> {
    let st = fs::metadata(path).ok().filter(|s| s.is_file())?;
    Some((st.len(), st.mtime() * 1_000_000_000 + st.mtime_nsec()))
}

/// Where the stamp of the build that saves `out` is kept.
pub fn path(cache: &Path, out: &Path) -> Result<PathBuf> {
    let name = blake3::hash(absolute(out)?.as_os_str().as_encoded_bytes()).to_hex();
    Ok(cache.join(FOLDER).join(format!("{}.json", &name[..16])))
}

fn text(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

/// The files a build of `out` made, with their stamps: the scene and the files of the folders beside it.
pub fn made(out: &Path) -> Result<BTreeMap<String, FileStamp>> {
    fn walk(dir: &Path, found: &mut BTreeMap<String, FileStamp>) {
        for e in fs::read_dir(dir).into_iter().flatten().flatten() {
            let p = e.path();
            if e.file_type().is_ok_and(|t| t.is_dir()) {
                walk(&p, found);
            } else {
                found.extend(file_stamp(&p).map(|s| (text(&p), s)));
            }
        }
    }
    let out = absolute(out)?;
    let mut found: BTreeMap<String, FileStamp> = file_stamp(&out).map(|s| (text(&out), s)).into_iter().collect();
    SIDECARS.iter().for_each(|ext| walk(&out.with_extension(ext), &mut found));
    Ok(found)
}

/// The hash of the names in a folder, None when it cannot be listed.
fn names(folder: &str) -> Option<String> {
    let all = fs::read_dir(folder).ok()?.map(|e| e.map(|e| e.file_name())).collect::<std::io::Result<Vec<_>>>();
    let mut all = all.ok()?;
    all.sort_unstable();
    Some(digest(|h| {
        for n in all {
            h.update(n.as_encoded_bytes());
            h.update(b"/");
        }
    }))
}

fn fingerprint(p: &str) -> Result<String> {
    Ok(blake3::Hash::from(cache::fingerprint(Path::new(p))?).to_hex().to_string())
}

/// Removes a stamp (a build is about to change what it vouches for).
pub fn forget(stamp: &Path) -> Result<()> {
    match fs::remove_file(stamp) {
        Err(e) if e.kind() != ErrorKind::NotFound => Err(e).with_context(|| stamp.display().to_string()),
        _ => Ok(()),
    }
}

// ------------------------------------------------------------------------------------------------ the stamp
/// What the shots stage read, for a camera made again ([`cameras`]).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Camera {
    /// The file of its readings, and the one of where its clip search saw each object.
    pub samples: Option<String>,
    pub reach: Option<String>,
    /// The targets ([`shotspec::ref_key`]) and mounts read on every frame.
    pub points: BTreeSet<String>,
    pub mounts: BTreeSet<String>,
    /// The cameras (`<shot>@<output>`) a stage after shots touched.
    pub touched: BTreeSet<String>,
    /// What else reads a camera.
    pub refused: Vec<String>,
    /// The `[[shot]]` entries it was made of, and the hash of the cut's part.
    shot: Option<Json>,
    cut_frames: String,
}

/// What a build read, beside mk.toml's tables.
#[derive(Clone, Debug, Default)]
pub struct Reads {
    /// Files with their stamps when they were read, when known.
    pub files: BTreeMap<String, Option<FileStamp>>,
    pub dirs: BTreeSet<String>,
    /// The tables looked at with the stages that did ([`Tables::reads`]).
    pub by: BTreeMap<String, BTreeSet<String>>,
    pub derived: BTreeSet<String>,
    pub camera: Option<Camera>,
    /// What the shots stage found of the cast's materials, for a look made again ([`looks`]).
    pub look: Option<Json>,
}

/// What a finished build leaves.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Stamp {
    version: u32,
    key: String,
    /// Unix seconds.
    pub at: u64,
    data: String,
    pub record: Record,
    files: BTreeMap<String, (FileStamp, String)>,
    dirs: BTreeMap<String, Option<String>>,
    made: BTreeMap<String, FileStamp>,
    /// The build's report.
    pub result: Json,
    members: Members,
}

/// What a build took of mk.toml: all the rules for a part made again read.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub tables: BTreeMap<String, String>,
    pub by: BTreeMap<String, BTreeSet<String>>,
    pub derived: Hashes,
    pub camera: Option<Camera>,
    pub look: Option<Json>,
}

impl Record {
    /// The record of a build of `data` that read `reads`.
    pub fn new(data: &Table, reads: &Reads, derive: &Derive) -> Record {
        let (hashes, values) = derived(data, &reads.derived, derive);
        let camera = reads.camera.clone().map(|c| Camera {
            shot: data.get("shot").map(from_toml),
            cut_frames: of_json(&cut_frames(values.get("cut").map_or(&Json::Null, |c| &c.value))),
            ..c
        });
        Record {
            tables: tables(data, reads.by.keys().map(String::as_str)),
            by: reads.by.clone(),
            derived: hashes,
            camera,
            look: reads.look.clone(),
        }
    }

    /// This record after a change of cameras (what the build then takes of the tables: its values and their hashes) or of
    /// looks (none) was made on that build.
    pub fn renewed(&self, data: &Table, taken: Option<(&BTreeMap<String, Derived>, &Hashes)>) -> Record {
        let mut r = Record { tables: tables(data, self.tables.keys().map(String::as_str)), ..self.clone() };
        if let Some(c) = &mut r.camera {
            c.shot = data.get("shot").map(from_toml);
            if let Some((values, hashes)) = taken.filter(|t| *t.1 != self.derived) {
                c.cut_frames = of_json(&cut_frames(values.get("cut").map_or(&Json::Null, |c| &c.value)));
                r.derived = hashes.clone();
            }
        }
        r
    }

    /// The top-level tables of `data` whose hash is not the one kept; None when that build read mk.toml whole.
    pub fn changed(&self, data: &Table) -> Option<Vec<String>> {
        if self.tables.contains_key(ALL) {
            return None;
        }
        let now = tables(data, self.tables.keys().map(String::as_str));
        Some(now.into_iter().filter(|(n, h)| self.tables[n] != *h).map(|t| t.0).collect())
    }
}

/// Writes the stamp of a build of `out` that just succeeded; `skip`: folders whose files are no inputs (the cache, the job
/// folders). A file that changed after the build read it leaves no stamp (the next build runs) and is answered.
#[allow(clippy::too_many_arguments)]
pub fn record(
    stamp: &Path,
    key: &str,
    reads: &Reads,
    out: &Path,
    skip: &[PathBuf],
    result: Json,
    data: &Table,
    derive: &Derive,
) -> Result<Option<String>> {
    let out = absolute(out)?;
    let mut roots = skip.iter().map(absolute).collect::<std::io::Result<Vec<_>>>()?;
    roots.extend(SIDECARS.iter().chain(&["bake.part"]).map(|ext| out.with_extension(ext)));
    let mut backup = out.clone().into_os_string();
    backup.push("1");
    roots.extend([out.clone(), backup.into()]);
    roots.extend(SYSTEM.iter().map(PathBuf::from));
    let under = |p: &str| roots.iter().any(|r| Path::new(p).starts_with(r));
    let mut files = BTreeMap::new();
    for (p, then) in reads.files.iter().filter(|f| !under(f.0)) {
        let Some(now) = file_stamp(p) else { continue }; // read, then gone: the build's own scratch
        if then.is_some_and(|t| t != now) {
            forget(stamp)?;
            return Ok(Some(p.clone()));
        }
        files.insert(p.clone(), (now, fingerprint(p)?));
    }
    let dirs = reads.dirs.iter().filter(|d| !under(d) && Path::new(d).is_dir());
    let doc = Stamp {
        version: VERSION,
        key: key.to_string(),
        at: SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()),
        data: of_table(data),
        record: Record::new(data, reads, derive),
        files,
        dirs: dirs.map(|d| (d.clone(), names(d))).collect(),
        made: made(&out)?,
        result,
        members: members(data),
    };
    doc.write(stamp)?;
    Ok(None)
}

impl Stamp {
    /// The stamp when it is of this version and job and what the build made is untouched.
    fn load(stamp: &Path, key: &str, out: &Path) -> Result<Option<Stamp>> {
        let Ok(text) = fs::read(stamp) else { return Ok(None) };
        let Ok(doc) = serde_json::from_slice::<Stamp>(&text) else { return Ok(None) };
        Ok(if doc.version == VERSION && doc.key == key && made(out)? == doc.made { Some(doc) } else { None })
    }

    fn write(&self, stamp: &Path) -> Result<()> {
        let write = || {
            fs::create_dir_all(stamp.parent().unwrap_or(Path::new(".")))?;
            let mut tmp = stamp.as_os_str().to_owned();
            tmp.push(format!(".{}.tmp", std::process::id()));
            fs::write(&tmp, serde_json::to_vec(self)?)?;
            fs::rename(&tmp, stamp)
        };
        write().with_context(|| stamp.display().to_string())
    }

    /// Whether every file and folder the build read is as it was, and whether a file's mtime moved with its content the same:
    /// its new mtime is then kept.
    fn inputs(&mut self) -> (bool, bool) {
        let mut moved = false;
        for (p, (then, print)) in &mut self.files {
            let now = match file_stamp(p) {
                Some(now) if now.0 == then.0 => now,
                _ => return (false, moved),
            };
            if now.1 != then.1 {
                if fingerprint(p).ok().as_ref() != Some(print) {
                    return (false, moved);
                }
                *then = now;
                moved = true;
            }
        }
        (self.dirs.iter().all(|(d, n)| names(d) == *n), moved)
    }

    /// What a build that made some cameras or the looks again on this build's scene read (`reads`) with what this one did, for
    /// [`record`].
    pub fn carry(&self, reads: &Reads) -> Reads {
        let mut by = self.record.by.clone();
        for (k, v) in &reads.by {
            by.entry(k.clone()).or_default().extend(v.iter().cloned());
        }
        let mut files: BTreeMap<_, _> = self.files.iter().map(|(p, f)| (p.clone(), Some(f.0))).collect();
        files.extend(reads.files.iter().map(|(p, s)| (p.clone(), *s)));
        Reads {
            files,
            dirs: self.dirs.keys().chain(&reads.dirs).cloned().collect(),
            by,
            derived: self.record.derived.keys().chain(&reads.derived).cloned().collect(),
            camera: self.record.camera.clone(),
            look: self.record.look.clone(),
        }
    }
}

/// The last build's report when a build with job `key` of `data` would make again what is there. A file whose mtime moved but
/// whose content is the same keeps the stamp. The tables the build read and what it derived from mk.toml are compared only
/// when mk.toml is not the same as a whole: with every file the same, the same mk.toml derives the same.
pub fn check(stamp: &Path, key: &str, out: &Path, data: &Table, derive: &Derive) -> Result<Option<Json>> {
    let Some(mut doc) = Stamp::load(stamp, key, out)? else { return Ok(None) };
    let whole = of_table(data);
    let same = whole == doc.data;
    if !same && tables(data, doc.record.tables.keys().map(String::as_str)) != doc.record.tables {
        return Ok(None);
    }
    let (held, moved) = doc.inputs();
    if !held {
        return Ok(None);
    }
    if !same {
        // last: the cut's plan is the dearest to make
        let (hashes, values) = derived(data, doc.record.derived.keys(), derive);
        if hashes != doc.record.derived || hashes.values().any(Option::is_none) {
            return Ok(None);
        }
        doc.data = whole; // the next check needs no plan
        doc.result = report(std::mem::take(&mut doc.result), &values);
    }
    if moved || !same {
        doc.write(stamp)?;
    }
    Ok(Some(doc.result))
}

// ---------------------------------------------------------------------------------------------- the cameras
/// Shots whose cameras alone are to be made again.
#[derive(Clone, Debug)]
pub struct CameraChange {
    pub shots: Vec<String>,
    pub samples: String,
    pub reach: Option<String>,
    /// What the build takes from the tables through its functions, as they are now.
    pub derived: BTreeMap<String, Derived>,
    /// Their hashes, as a [`Record`] keeps them.
    pub hashes: Hashes,
}

/// A part of the last build to make again on its scene: what, the report, the stamp.
#[derive(Clone, Debug)]
pub struct Again<T> {
    pub change: T,
    pub result: Json,
    pub stamp: Stamp,
}

/// When a build of `data` would differ from the last one only in some shots' cameras. The rule is [`camera_change`]'s, on the
/// stamp whose files and folders are all as they were.
pub fn cameras(
    stamp: &Path,
    key: &str,
    out: &Path,
    data: &Table,
    outputs: &[&str],
    derive: &Derive,
) -> Result<Option<Again<CameraChange>>> {
    let Some(mut doc) = Stamp::load(stamp, key, out)? else { return Ok(None) };
    let rec = doc.record.clone();
    let got = camera_change(&rec, data, outputs, derive, |_| doc.inputs().0, &mut Vec::new())?;
    Ok(got.map(|change| Again { result: report(doc.result.clone(), &change.derived), change, stamp: doc }))
}

/// THE rule of a camera change made on the saved scene: when a build of `data` would differ from the build that left `rec`
/// only in some shots' cameras. That is when the tables differ only in `[[shot]]` entries that differ only in what makes their
/// cameras ([`camera_shots`]), no stage but shots read `[[shot]]`, everything else the build read is as it was (`held`), the
/// cut's plan gives the same but, maybe, which shot cuts on a point's frame ([`cut_frames`]), the build kept its readings and
/// found nothing else that reads a camera, no stage after shots touched those cameras, and every target and mount they read
/// was read on every frame. `why`: the condition that failed is added to it (`held` may add its own).
pub fn camera_change(
    rec: &Record,
    data: &Table,
    outputs: &[&str],
    derive: &Derive,
    held: impl FnOnce(&mut Vec<String>) -> bool,
    why: &mut Vec<String>,
) -> Result<Option<CameraChange>> {
    let mut no = |line: String| {
        why.push(line);
        Ok(None)
    };
    let Some(cam) = &rec.camera else { return no("the last build kept no record of its cameras".into()) };
    if !cam.refused.is_empty() {
        return no(format!("something reads a shot camera: {}", cam.refused.join("; ")));
    }
    let Some(changed) = rec.changed(data) else { return no("the last build read mk.toml whole".into()) };
    if changed.is_empty() {
        return no("no table changed".into());
    }
    if changed != ["shot"] {
        return no(format!("the tables changed are not [[shot]] alone: {}", changed.join(", ")));
    }
    let by: Vec<&str> = rec.by.get("shot").into_iter().flatten().map(String::as_str).collect();
    if by != ["shots"] {
        return no(format!("[[shot]] is read by {}, not the shots stage alone", by.join(", ")));
    }
    let shots = camera_shots(cam.shot.as_ref(), data.get("shot")).unwrap_or_default();
    if shots.is_empty() {
        return no("[[shot]] changed in more than its cameras".into());
    }
    let Some(samples) = cam.samples.clone().filter(|s| Path::new(s).is_file()) else {
        return no("no record of what the shots stage read".into());
    };
    let entries = data["shot"].as_array().into_iter().flatten().filter_map(Value::as_table);
    for spec in entries {
        let Some(name) = spec.get("name").and_then(Value::as_str).filter(|n| shots.iter().any(|s| s == n)) else {
            continue;
        };
        for o in if outputs.is_empty() { &["main"] } else { outputs } {
            let over = spec.get("aspect").and_then(|a| a.get(*o)).and_then(Value::as_table);
            let sp = shotspec::merged(spec, over);
            let camera = format!("{name}@{o}");
            if cam.touched.contains(&camera) {
                return no(format!("a stage after shots touched the camera of {camera}"));
            }
            if let Some(m) = sp.get("mount").filter(|m| truthy(m))
                && !m.as_str().is_some_and(|m| cam.mounts.contains(m))
            {
                return no(format!("{camera} mounts on {}, which the shots stage did not read", m.repr()));
            }
            for r in shotspec::refs(&sp).into_iter().filter(|r| !shotspec::is_point(r)) {
                if !cam.points.contains(&shotspec::ref_key(r)?) {
                    return no(format!("{camera} reads a target the shots stage did not read on every frame"));
                }
            }
        }
    }
    if !held(why) {
        why.push("a read is not as it was".into());
        return Ok(None);
    }
    let (hashes, values) = derived(data, rec.derived.keys(), derive);
    let same = |n: &str, h: &Option<String>| {
        h.is_some()
            && (*h == rec.derived[n] || n == "cut" && of_json(&cut_frames(&values[n].value)) == cam.cut_frames)
    };
    let bad: Vec<&str> = hashes.iter().filter(|(n, h)| !same(n, h)).map(|h| h.0.as_str()).collect();
    if !bad.is_empty() {
        why.push(format!("what the build takes from the tables changed: {}", bad.join(", ")));
        return Ok(None);
    }
    Ok(Some(CameraChange { shots, samples, reach: cam.reach.clone(), derived: values, hashes }))
}

/// The names of the `[[shot]]` entries of `new` that differ from those of `old` only in what makes their cameras (in the shot
/// or in its `aspect` tables); None when anything else differs: an entry added, removed, renamed or moved, a look, a plate, a
/// fisheye.
pub fn camera_shots(old: Option<&Json>, new: Option<&Value>) -> Option<Vec<String>> {
    only_keys(old, new, &shotspec::CAMERA)
}

fn only_keys(old: Option<&Json>, new: Option<&Value>, keys: &[&str]) -> Option<Vec<String>> {
    let new = from_toml(new?);
    let (old, new) = (old?.as_array()?, new.as_array()?);
    if old.len() != new.len() {
        return None;
    }
    let mut names = Vec::new();
    for (a, b) in old.iter().zip(new) {
        let (a, b) = (a.as_object()?, b.as_object()?);
        if a.get("name") != b.get("name") {
            return None;
        }
        if a != b {
            if !only(a, b, keys, true) {
                return None;
            }
            names.push(b.get("name")?.as_str()?.to_string());
        }
    }
    Some(names)
}

type Object = serde_json::Map<String, Json>;

/// Whether two tables differ only in `keys`, there or (`aspect`) in the tables of their outputs.
fn only(a: &Object, b: &Object, keys: &[&str], aspect: bool) -> bool {
    a.keys().chain(b.keys().filter(|k| !a.contains_key(*k))).all(|k| {
        let (x, y) = (a.get(k), b.get(k));
        if keys.contains(&k.as_str()) || x == y {
            return true;
        }
        let (Some(x), Some(y)) = (x.and_then(Json::as_object), y.and_then(Json::as_object)) else { return false };
        aspect
            && k == "aspect"
            && x.len() == y.len()
            && x.iter().all(|(o, x)| match (x.as_object(), y.get(o).and_then(Json::as_object)) {
                (Some(x), Some(y)) => only(x, y, keys, false),
                _ => false,
            })
    })
}

// ---------------------------------------------------------------------------------------------- the members
/// `[<table>.<cast name>]`
const MEMBER_TABLES: [&str; 7] = ["pose", "perform", "sim", "move", "motion", "folds", "cloth"];
/// `[[<table>]]` entries, each of one `cast`.
const MEMBER_LISTS: [&str; 1] = ["stepped"];

/// The hash of each cast member's part of a table; a list's entries in order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Parts {
    Tables(BTreeMap<String, String>),
    List(Vec<(String, String)>),
}

/// The members' parts by table; None for a table not of that form.
pub type Members = BTreeMap<String, Option<Parts>>;

/// The hash of each cast member's part of the member tables of mk.toml's `data`.
pub fn members(data: &Table) -> Members {
    let table = |t: &str| match data.get(t) {
        None => Some(Parts::Tables(BTreeMap::new())),
        Some(Value::Table(v)) => Some(Parts::Tables(v.iter().map(|(k, x)| (k.clone(), of_value(x))).collect())),
        Some(_) => None,
    };
    let list = |t: &str| {
        let entries = data.get(t).map_or(Some(&[][..]), |v| v.as_array().map(Vec::as_slice))?;
        let one = |e: &Value| Some((e.as_table()?.get("cast")?.as_str()?.to_string(), of_value(e)));
        entries.iter().map(one).collect::<Option<Vec<_>>>().map(Parts::List)
    };
    let tables = MEMBER_TABLES.iter().map(|t| (t.to_string(), table(t)));
    tables.chain(MEMBER_LISTS.iter().map(|t| (t.to_string(), list(t)))).collect()
}

/// The cast members whose parts of the tables `names` differ; None when a change cannot be put to members (a table not of
/// that form, an entry added to or removed from a list).
pub fn changed_members(old: &Members, new: &Members, names: &[String]) -> Option<BTreeSet<String>> {
    let mut who = BTreeSet::new();
    for t in names {
        match (old.get(t)?.as_ref()?, new.get(t)?.as_ref()?) {
            (Parts::List(a), Parts::List(b)) if a.len() == b.len() => {
                for (x, y) in a.iter().zip(b).filter(|(x, y)| x != y) {
                    who.extend([x.0.clone(), y.0.clone()]);
                }
            }
            (Parts::Tables(a), Parts::Tables(b)) => {
                who.extend(a.keys().chain(b.keys()).filter(|k| a.get(*k) != b.get(*k)).cloned());
            }
            _ => return None,
        }
    }
    Some(who)
}

/// A cast member whose own tables alone changed, and which of them did.
#[derive(Clone, Debug, PartialEq)]
pub struct MemberChange {
    pub member: String,
    pub tables: Vec<String>,
}

/// When a build of `data` would differ from the last one only in one cast member's parts of the member tables. That is when
/// the stamp holds for everything but those tables, every change in them is that member's, it is a `[[cast]]` of the project,
/// and the cut's plan gives the same. The stages then run whole and the bake is made for what that member reaches.
pub fn member(stamp: &Path, key: &str, out: &Path, data: &Table, derive: &Derive) -> Result<Option<MemberChange>> {
    let Some(mut doc) = Stamp::load(stamp, key, out)? else { return Ok(None) };
    let Some(changed) = doc.record.changed(data).filter(|c| !c.is_empty()) else { return Ok(None) };
    if changed.iter().any(|n| !MEMBER_TABLES.contains(&n.as_str()) && !MEMBER_LISTS.contains(&n.as_str())) {
        return Ok(None);
    }
    let who = changed_members(&doc.members, &members(data), &changed);
    let Some(member) = who.filter(|w| w.len() == 1).and_then(|mut w| w.pop_first()) else { return Ok(None) };
    let cast = data.get("cast").and_then(Value::as_array).into_iter().flatten();
    if !cast.filter_map(|c| c.get("name")?.as_str()).any(|c| c == member) || !doc.inputs().0 {
        return Ok(None);
    }
    let (hashes, _) = derived(data, doc.record.derived.keys(), derive);
    let same = hashes == doc.record.derived && hashes.values().all(Option::is_some);
    Ok(same.then_some(MemberChange { member, tables: changed }))
}

// ------------------------------------------------------------------------------------------------ the looks
/// A look's tables, when the shots stage alone reads them.
const LOOK_TABLES: [&str; 3] = ["vector", "medium", "shot"];

/// Looks alone to be made again.
#[derive(Clone, Debug)]
pub struct LookChange {
    pub tables: Vec<String>,
    /// What the last build's shots stage found of the cast's materials.
    pub owned: Json,
    /// As [`CameraChange::derived`].
    pub derived: BTreeMap<String, Derived>,
}

/// When a build of `data` would differ from the last one only in looks. The rule is [`look_change`]'s, on the stamp whose
/// files and folders are all as they were.
pub fn looks(stamp: &Path, key: &str, out: &Path, data: &Table, derive: &Derive) -> Result<Option<Again<LookChange>>> {
    let Some(mut doc) = Stamp::load(stamp, key, out)? else { return Ok(None) };
    let rec = doc.record.clone();
    let got = look_change(&rec, data, derive, |_| doc.inputs().0, &mut Vec::new());
    Ok(got.map(|change| Again { result: report(doc.result.clone(), &change.derived), change, stamp: doc }))
}

/// THE rule of a look change made on the saved scene: when a build of `data` would differ from the build that left `rec` only
/// in looks. That is when the tables differ only in those of a look that only the shots stage read, of which `[[shot]]` entries
/// differ only in a look's keys, everything else the build read is as it was (`held`), the cut's plan gives the same, the
/// project does not breathe (its probe's palette normalises the looks too) and the build kept what its shots stage found.
/// `why`: as [`camera_change`]'s.
pub fn look_change(
    rec: &Record,
    data: &Table,
    derive: &Derive,
    held: impl FnOnce(&mut Vec<String>) -> bool,
    why: &mut Vec<String>,
) -> Option<LookChange> {
    let mut no = |line: String| {
        why.push(line);
        None
    };
    let Some(owned) = rec.look.as_ref().and_then(|l| l.get("owned")).filter(|o| !o.is_null()) else {
        return no("the last build kept no record of what its shots stage found of the materials".into());
    };
    if data.get("look").and_then(|l| l.get("breathe")).is_some_and(truthy) {
        return no("the project breathes".into());
    }
    let Some(changed) = rec.changed(data) else { return no("the last build read mk.toml whole".into()) };
    if changed.is_empty() {
        return no("no table changed".into());
    }
    let pick = |f: &dyn Fn(&str) -> bool| changed.iter().map(String::as_str).filter(|n| f(n)).collect::<Vec<_>>().join(", ");
    let other = pick(&|n| !LOOK_TABLES.contains(&n));
    if !other.is_empty() {
        return no(format!("tables other than a look's changed: {other}"));
    }
    let other = pick(&|n| !rec.by.get(n).is_some_and(|by| by.iter().eq(["shots"])));
    if !other.is_empty() {
        return no(format!("{other} read by other stages than shots"));
    }
    let shot = rec.camera.as_ref().and_then(|c| c.shot.as_ref());
    if changed.iter().any(|n| n == "shot") && only_keys(shot, data.get("shot"), &shotspec::LOOK).is_none() {
        return no("[[shot]] changed in more than its looks".into());
    }
    if !held(why) {
        why.push("a read is not as it was".into());
        return None;
    }
    let (hashes, values) = derived(data, rec.derived.keys(), derive);
    if hashes != rec.derived {
        let bad: Vec<&str> = hashes.iter().filter(|(n, h)| rec.derived[*n] != **h).map(|h| h.0.as_str()).collect();
        why.push(format!("what the build takes from the tables changed: {}", bad.join(", ")));
        return None;
    }
    Some(LookChange { tables: changed, owned: owned.clone(), derived: values })
}
