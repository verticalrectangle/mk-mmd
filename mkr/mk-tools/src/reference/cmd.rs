//! `mk ref`: its arguments, and what each action reads, writes and prints.

use std::path::{Path, PathBuf};

use anyhow::Result;
use mk_base::project::Project;
use mk_base::pyjson;
use mk_base::{config, palette};
use mk_film::finish::clips;
use serde_json::{Map, Value, json};

use super::footage::{self, FOLDER, Shape};
use super::pexels::Pexels;
use super::photos;
use super::store::{self, Clean, Put, Set};
use super::track::Track;
use super::web::{Curl, Web};
use super::{matte, measure, pexels, sheet, watch};
use crate::assets::{Entry, Registry, word};
use crate::common::{CHECK_FAILED, KEPT, OrUsage, ProjectArg, emit, ended, head, make_room, round, text, usage, write};

const HELP: &str = "\
Reference clips -> numbers for the performance stage ([perform.<cast>]).

Find short Pexels clips of people doing what the character does (singing, driving, listening), track them (face,
blendshapes, head pose, hands, shoulders, camera drift; MediaPipe's networks) and read off how people really blink, look
around, nod, sway, breathe and open their mouths. `measure` pools the clips (median and IQR over clips and over
events) and recommends blink / lids / gaze / head_share / eye_max / nod / sway / breath / bob / sing values with a
`why`, `range`, sample count and confidence for each.

Sets live in ~/.cache/mk/ref/<project name | default>/<set>/ (clips.json, clips/, track/). Downloads (at most 150 MB per
clip, the smallest rendition >= 720p) and tracking data are copyrighted and large: they never go into a repository;
`mk ref clean` deletes them. Inside a project, `measure` writes <project>/ref/<set>.json (numbers only, safe to keep).
The Pexels API key (search, add, footage) is read from the system keyring (secret-tool lookup service pexels key api;
store it with `secret-tool store --label=Pexels service pexels key api`) and never printed.

Reference photos (modelling): `mk ref photos QUERY` searches Wikimedia Commons (no login), keeps photographs wide enough
with their licence, author and page, downloads thumbnails into <project>/refs/<set>/ (outside a project:
~/.cache/mk/ref/photos/<set>/) with SOURCES.json and a contact sheet to look at. They are visual references only: never
textures, never in a render. Compare a model with them side by side: `mk look ... --ref refs/<set>/photo.jpg`.

Footage (the `footage` frame effect lays a figure over a video): `mk ref footage ID...` downloads each Pexels video's
best rendition (the largest with a short side of at least --min-height under the 150 MB cap) into
<project>/footage/pexels_<id>.mp4 and registers it in the asset registry as `pexels_<id>` (kind reference: author, their
page, the video's page, the Pexels License and what it forbids, a credit line, the file's own size, frame rate and
length), so `[[fx]] clip = \"pexels_<id>\"` names it and `mk assets credits` credits it. A file smaller than --min-height
(Pexels labelled it bigger) is not registered. Find the ids with `mk ref search`.

Cut-outs: `mk ref matte CLIP --on T,X,Y` cuts a moving thing out of footage. Point at it in one frame (seconds, then across
and down in shares of the frame); it is followed forwards and back through the clip, and written with its colours run on
past its outline and a matte beside it (`<out>.matte.mp4`), which the `footage` effect reads. Look at `<out>.check.jpg`; where
the outline goes wrong, point again in that frame (--on, --off). The network (Segment Anything 2.1) is fetched once.

Examples:
  mk ref search 'woman singing in car' --n 20
  mk ref add 8042695 6954269 --set singing --note 'front-on, studio light'
  mk ref track --set singing
  mk ref measure --set singing                 # recommend + why on stdout, everything in the .json
  mk ref sheet --set singing                   # landmarks drawn on frames at the measured events
  mk ref clean --set singing                   # delete downloads, tracks and the sheet
  mk ref photos 'old red convertible' --set convertible --n 12    # photos to model a car from
  mk ref search 'driving forest road pov' --min-height 1080        # then:
  mk ref footage 4254119                                           # footage/pexels_4254119.mp4, asset pexels_4254119
  mk ref matte footage/pexels_4254119.mp4 --on 1.2,0.5,0.6 --off 1.2,0.1,0.1 --out footage/hand.mp4
";

/// reference clips: search, track, measure, performance parameters
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    #[command(subcommand)]
    pub action: Action,
}

#[derive(clap::Subcommand, Debug)]
pub enum Action {
    /// Wikimedia Commons photos as modelling references (licence and author kept)
    Photos(Photos),
    /// Pexels video search (downloads nothing)
    Search(Search),
    /// Pexels videos into <project>/footage/, registered as assets for [[fx]] footage
    Footage(Footage),
    /// a moving thing cut out of footage from a few points on it
    Matte(matte::Args),
    /// remember clips in a reference set (id, author, url, license note, why)
    Add(Add),
    /// download (capped) and track the clips of a set
    Track(TrackArgs),
    /// per-clip and pooled metrics, recommended perform parameters
    Measure(Measure),
    /// contact sheet with the landmarks drawn at the measured events
    Sheet(Sheet),
    /// delete downloads, tracks and the contact sheet
    Clean(CleanArgs),
}

/// A reference set of a project.
#[derive(clap::Args, Debug)]
pub struct Of {
    /// reference set (default: main)
    #[arg(long = "set", value_name = "NAME")]
    pub set: Option<String>,
    #[command(flatten)]
    pub project: ProjectArg,
}

#[derive(clap::Args, Debug)]
pub struct Photos {
    /// search words, e.g. 'old red convertible' or 'convertible dashboard'
    pub query: String,
    /// photos of this query the set should hold (the same query again downloads nothing, another query adds its own)
    #[arg(long, default_value_t = 12)]
    pub n: usize,
    /// smallest original width, px
    #[arg(long, default_value_t = 1000)]
    pub min_width: u32,
    /// thumbnail width, px: Wikimedia serves 120 250 330 500 960 1280 1920 3840
    #[arg(long, default_value_t = 1280)]
    pub width: u32,
    /// folder name under refs/ (default: the query's words)
    #[arg(long = "set", value_name = "NAME")]
    pub set: Option<String>,
    #[command(flatten)]
    pub project: ProjectArg,
}

/// The shapes a search can ask for.
#[derive(Clone, Copy, Debug, PartialEq, clap::ValueEnum)]
pub enum Wanted {
    Landscape,
    Portrait,
    Any,
}

#[derive(clap::Args, Debug)]
pub struct Search {
    /// search words, e.g. 'woman singing in car'
    pub query: String,
    /// how many results
    #[arg(long, default_value_t = 30)]
    pub n: usize,
    /// smallest short side of a usable rendition, px
    #[arg(long, default_value_t = 720)]
    pub min_height: u32,
    /// shape of the clips
    #[arg(long, value_enum, default_value_t = Wanted::Landscape)]
    pub orientation: Wanted,
}

#[derive(clap::Args, Debug)]
pub struct Footage {
    /// Pexels video ids (mk ref search finds them)
    #[arg(required = true, value_name = "ID")]
    pub ids: Vec<i64>,
    /// smallest short side of the rendition, px (the largest rendition under the 150 MB cap is taken; a file smaller than
    /// Pexels labelled it and under this is not registered)
    #[arg(long, default_value_t = 1080)]
    pub min_height: u32,
    /// refuse a video of another shape (default: any)
    #[arg(long, value_enum)]
    pub orientation: Option<Shape>,
    #[command(flatten)]
    pub project: ProjectArg,
}

#[derive(clap::Args, Debug)]
pub struct Add {
    /// Pexels video ids
    #[arg(required = true, value_name = "ID")]
    pub ids: Vec<i64>,
    /// why these clips (kept in clips.json and in the measure output)
    #[arg(long)]
    pub note: Option<String>,
    #[command(flatten)]
    pub of: Of,
}

#[derive(clap::Args, Debug)]
pub struct TrackArgs {
    /// clips tracked at once (one keeps the whole processor busy)
    #[arg(long, default_value_t = 1)]
    pub jobs: usize,
    /// smallest short side of the rendition to download
    #[arg(long, default_value_t = 720)]
    pub min_height: u32,
    /// track at most this much of a clip
    #[arg(long, default_value_t = 90.0)]
    pub max_seconds: f64,
    /// track again even if a track exists
    #[arg(long)]
    pub force: bool,
    #[command(flatten)]
    pub of: Of,
}

#[derive(clap::Args, Debug)]
pub struct Measure {
    /// where the full result goes (default <project>/ref/<set>.json, else the set's cache folder)
    #[arg(long, value_name = "FILE.json")]
    pub out: Option<PathBuf>,
    /// print the full result on stdout instead of the digest
    #[arg(long)]
    pub full: bool,
    #[command(flatten)]
    pub of: Of,
}

#[derive(clap::Args, Debug)]
pub struct Sheet {
    /// default: contact_sheet.jpg in the set's cache folder
    #[arg(long, value_name = "FILE.jpg")]
    pub out: Option<PathBuf>,
    /// frames per clip
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u8).range(1..=24))]
    pub per_row: u8,
    #[command(flatten)]
    pub of: Of,
}

#[derive(clap::Args, Debug)]
pub struct CleanArgs {
    /// every set of this project (or the default scope) and the networks
    #[arg(long)]
    pub all: bool,
    /// delete the downloads and the sheet only
    #[arg(long)]
    pub keep_tracks: bool,
    /// also delete the set itself (clips.json, measure.json)
    #[arg(long)]
    pub forget: bool,
    #[command(flatten)]
    pub of: Of,
}

pub fn run(a: Args) -> Result<()> {
    match a.action {
        Action::Photos(a) => fetch_photos(&mut Web::new(Curl::new(photos::AGENT), photos::GAP), &a),
        Action::Search(a) => search(&a),
        Action::Footage(a) => fetch_footage(&a),
        Action::Matte(a) => matte::run(&a),
        Action::Add(a) => add(&a),
        Action::Track(a) => track(&a),
        Action::Measure(a) => measured(&a),
        Action::Sheet(a) => {
            let (proj, set) = a.of.open()?;
            let colours = proj.as_ref().map_or_else(|| palette::get("rose-pine-moon", []), |p| palette::of(&p.data)).or_usage()?;
            let out = a.out.unwrap_or_else(|| set.sheet());
            emit(&sheet::make(&set, &out, a.per_row as usize, &colours)?)
        }
        Action::Clean(a) => clean(&a),
    }
}

impl Of {
    fn open(&self) -> Result<(Option<Project>, Set)> {
        let proj = self.project.find()?;
        let set = Set::new(&store::scope(proj.as_ref())?, self.set.as_deref())?;
        Ok((proj, set))
    }
}

fn name(p: Option<&Project>) -> Option<&str> {
    p.map(|p| p.name.as_str())
}

/// Exit 1 when something on the list failed.
fn unless_failed(failed: &Value) -> Result<()> {
    if failed.as_array().is_none_or(Vec::is_empty) { Ok(()) } else { ended(CHECK_FAILED) }
}

fn fetch_photos<W: super::web::Wire>(web: &mut Web<W>, a: &Photos) -> Result<()> {
    let proj = a.project.find()?;
    let of_query = photos::slug(&a.query);
    let set = store::set_name(Some(a.set.as_deref().unwrap_or_else(|| head(&of_query, 40).trim_matches('_'))))?;
    let folder = match &proj {
        Some(p) => p.root.join("refs").join(&set),
        None => store::root()?.join("photos").join(&set),
    };
    let ask = photos::Ask { query: &a.query, n: a.n, min_width: a.min_width, width: a.width };
    let res = photos::fetch(web, &folder, &ask)?;
    let mut out = Map::from_iter([("set".to_owned(), json!(set)), ("project".to_owned(), json!(name(proj.as_ref())))]);
    out.extend(res.as_object().cloned().unwrap_or_default());
    emit(&out)?;
    unless_failed(&out["failed"])
}

fn search(a: &Search) -> Result<()> {
    let shape = match a.orientation {
        Wanted::Landscape => Some("landscape"),
        Wanted::Portrait => Some("portrait"),
        Wanted::Any => None,
    };
    let found = Pexels::open()?.search(&a.query, a.n, a.min_height, shape)?;
    emit(&json!({
        "query": a.query, "count": found.len(), "min_height": a.min_height, "orientation": shape.unwrap_or("any"),
        "note": "`pick` is the rendition `mk ref track` downloads; `mk ref add ID ... --set NAME` remembers clips", "results": found,
    }))
}

fn add(a: &Add) -> Result<()> {
    let (proj, set) = a.of.open()?;
    let mut web = Pexels::open()?;
    let (mut added, mut updated, mut failed) = (Vec::new(), Vec::new(), Vec::new());
    for &id in &a.ids {
        match web.video(id) {
            Ok(v) => match set.put(pexels::entry(&v), a.note.as_deref())? {
                Put::Added => added.push(id),
                Put::Updated => updated.push(id),
            },
            Err(e) => failed.push(json!({"id": id, "error": format!("{e:#}")})),
        }
    }
    let clips = set.clips()?;
    let keys = ["id", "author", "url", "duration_s", "license", "why"];
    let rows: Vec<Map<String, Value>> = clips.iter().map(|c| keys.iter().map(|k| (k.to_string(), c[*k].clone())).collect()).collect();
    let failed = json!(failed);
    emit(&json!({
        "set": set.name, "project": name(proj.as_ref()), "path": text(&set.file()), "added": added, "updated": updated,
        "failed": failed, "count": clips.len(), "clips": rows,
    }))?;
    unless_failed(&failed)
}

fn track(a: &TrackArgs) -> Result<()> {
    let (_, set) = a.of.open()?;
    let ask = watch::Ask { jobs: a.jobs, min_height: a.min_height, most: a.max_seconds, force: a.force };
    let mut done = watch::track_set(&set, &ask)?;
    done["usage"] = set.usage();
    emit(&done)?;
    unless_failed(&done["failed"])
}

fn measured(a: &Measure) -> Result<()> {
    let (proj, set) = a.of.open()?;
    let id = |c: &Value| c["id"].as_i64().unwrap_or_default();
    let (have, missing): (Vec<Value>, Vec<Value>) = set.need_clips()?.into_iter().partition(|c| set.track(id(c)).exists());
    if have.is_empty() {
        let n = &set.name;
        return Err(usage(format!("no tracks for set '{n}': run `mk ref track --set {n}` first")));
    }
    let clips: Vec<(Value, Track)> = have.into_iter().map(|c| Track::read(&set.track(id(&c))).map(|t| (c, t))).collect::<Result<_>>()?;
    let mut out = measure::measure(&clips, name(proj.as_ref()), &set.name, proj.as_ref().map_or(30.0, |p| p.fps))?;
    out["untracked"] = missing.iter().map(|c| c["id"].clone()).collect();
    let path = match (&a.out, &proj) {
        (Some(o), _) => config::expand(text(o)),
        (None, Some(p)) => p.root.join("ref").join(format!("{}.json", set.name)),
        (None, None) => set.measure(),
    };
    make_room(&path)?;
    pyjson::rounded(&mut out, 6);
    write(&path, pyjson::dumps(&out, KEPT)? + "\n")?;
    out["out"] = json!(text(&path));
    if a.full { emit(&out) } else { emit(&measure::digest(&out)) }
}

fn clean(a: &CleanArgs) -> Result<()> {
    let proj = a.of.project.find()?;
    let scope = store::scope(proj.as_ref())?;
    let how = Clean { tracks: !a.keep_tracks, forget: a.forget };
    let sets = if a.all {
        store::clean_all(&scope, how)?
    } else {
        let set = Set::new(&scope, a.of.set.as_deref())?;
        Map::from_iter([(set.name.clone(), set.clean(how)?.into())])
    };
    let freed: u64 = sets.values().flat_map(|s| s.as_object().into_iter().flatten()).filter_map(|(_, n)| n.as_u64()).sum();
    emit(&json!({"scope": text(&scope), "freed_bytes": freed, "freed_mb": round(freed as f64 / 1e6, 1), "sets": sets}))
}

fn fetch_footage(a: &Footage) -> Result<()> {
    let proj = a.project.need()?;
    let folder = proj.root.join(FOLDER);
    let mut web = Pexels::open()?;
    let mut reg = Registry::load()?;
    let (mut rows, mut failed) = (Vec::new(), Vec::new());
    for &id in &a.ids {
        let one = footage::fetch(&mut web, id, &folder, a.min_height, a.orientation).and_then(|g| registered(&mut reg, &proj.root, id, &g, a.min_height));
        match one {
            Ok(row) => rows.push(row),
            Err(e) => failed.push(json!({"id": id, "error": format!("{e:#}")})),
        }
    }
    if !rows.is_empty() {
        reg.save()?;
    }
    let failed = json!(failed);
    emit(&json!({
        "project": proj.name, "folder": text(&folder), "registry": text(&reg.path), "clips": rows, "failed": failed,
        "note": "use one as [[fx]] kind = \"footage\", clip = \"<slug>\"; `mk assets credits` credits the clips a project's footage names",
    }))?;
    unless_failed(&failed)
}

/// Puts a fetched video in the registry by what its file really is; what the command says of it.
fn registered(reg: &mut Registry, root: &Path, id: i64, g: &footage::Got, min_height: u32) -> Result<Value> {
    let clip = clips::open(&g.path, None).map_err(|e| e.context("the download does not play"))?;
    let (s, [w, h]) = (&clip.source, clip.size());
    let here = g.path.strip_prefix(root).unwrap_or(&g.path);
    anyhow::ensure!(
        w.min(h) >= min_height,
        "Pexels labels the rendition {}x{} but the file is {w}x{h}, under --min-height {min_height}: not registered ({} stays)",
        g.file.w, g.file.h, here.display()
    );
    let seconds = s.count as f64 / s.fps;
    let mut e: Entry = footage::entry(&g.video, &g.path, &g.file);
    let x = &mut e["extra"];
    (x["size"], x["frames"]) = (json!([w, h]), json!(s.count));
    (x["fps"], x["duration_s"]) = (json!(round(s.fps, 3)), json!(round(seconds, 3)));
    let slug = word(&e, "slug").unwrap_or_default().to_owned();
    let row = json!({
        "id": id, "slug": slug, "path": text(here), "downloaded": g.fresh, "mb": round(g.bytes as f64 / 1e6, 1),
        "rendition": e["extra"]["rendition"], "size": [w, h], "fps": round(s.fps, 3), "seconds": round(seconds, 2),
        "orientation": Shape::of(w as u64, h as u64).said(), "name": e["name"], "author": e["author"], "url": e["source_url"],
        "credit": e["credit"],
    });
    // Again: what was added by hand stays, the tags join.
    if let Ok(old) = reg.get(&slug) {
        let mut tags = old.get("tags").and_then(Value::as_array).cloned().unwrap_or_default();
        for t in e["tags"].as_array().into_iter().flatten() {
            if !tags.contains(t) {
                tags.push(t.clone());
            }
        }
        e.insert("tags".into(), tags.into());
        e.shift_remove("slug");
        reg.update(&slug, e)?;
    } else {
        reg.add(e, false)?;
    }
    Ok(row)
}
