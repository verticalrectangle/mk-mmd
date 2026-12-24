//! `mk render`: every output's frames and layers drawn from the scene's bake, those that are still right kept.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime};

use anyhow::{Context, Result};
use mk_base::project::{Output, Project, parse_frames};
use mk_base::pyjson;
use mk_film::cut::{CutPlan, Layers, medium};
use mk_film::render::reuse::{Keys, Signature};
use mk_film::render::{Keep, RenderPlan, Settings, runs};
use mk_tools::common::{Failed, KEPT, OrUsage, ProjectArg, RUNTIME, emit, make_dir, read_json, round, usage, write};
use mkr::bake::Bake;
use mkr::params::Params;
use mkr::run::{Draw, Host};
use serde_json::{Map, Value, json};

use crate::film::{self, Scratch};
use crate::post;

const HELP: &str = "\
Render the project's cut (shot cameras, per output) to PNG frames in
<project>/renders/<preset>/<output>/<frame>.png (<frame> is the scene's frame, five digits), from the scene's bake (`mk
build` makes it). A frame that is still right is not drawn again: each picture's key, in keys.json beside the frames, says
what went into it (what of the scene the frame shows, over the frames its shutter reaches, and everything that is part of
every frame; docs/design.md: Rendering), and a picture whose key has not changed stays (the report's `reused`; `by_shot`
says it shot by shot). So a stopped render resumes, and a rebuild that changed one shot draws that shot. --keep takes the
frames on disk as they are. Before starting, mk checks that the disk can hold the frames.

Presets: draft (50 %, 16 samples, no motion blur), preview (50 %, 32 samples, motion blur), final (100 %, 36 samples of
twice the scene's shadow rays, motion blur). [render] in mk.toml can override samples and shutter (motion blur, 0.35);
--samples and --percent override them for one run.

Shots with a render-time look (`style = \"silhouette\"` or `\"vector\"`, `reflection = {...}` in [[shot]], see
docs/design.md: Shots) are rendered in it: the frame on disk is the finished flat frame. What cannot be drawn is refused
before anything is: the error names the shots, the frames and the reason.

[[transition]], [[insert]], [[glitch]] and [[fx]] entries (docs/design.md: Shots) need more than the cut's frames: the
other shot's frames (plates), a figure alone, a shot without its objects (bare frames) and projected points. They are
rendered next to the frames in <output>/{plate,figure,bare,point}/ on the same terms; mk post composites them.
--no-transitions leaves them out. Screen type ([[text]] with `screen`, docs/design.md: Text: Screen type) is kept off the
frames, in <output>/screen/<frame>.png (RGBA, only for the frames that have any); mk post lays it over the cut and its
effects.

--post makes each output's video in the same process while it draws, with no picture kept on the disk (the whole clip,
every frame; see mk post). The frames in renders/ stay as they are, and the good ones are not drawn again; what of the
video there would come out the same stays in it (--fresh: nothing does).
--post-args are more of mk post's flags for it.

Examples:
  mk render --preset draft                     # every output, the whole clip
  mk render --output 9x16 --frames t=0:5
  mk render --preset final --post
";

/// render the cut per output (resumable)
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    /// output(s) to render (default: all)
    #[arg(long, value_name = "NAME")]
    output: Vec<String>,
    /// frame spec: 181:280, 181:280:5, 100,140,200, t=0:5 (clip seconds), all (default: the whole clip)
    #[arg(long)]
    frames: Option<String>,
    #[arg(long, value_parser = ["draft", "final", "preview"], default_value = "draft", help = "draft, preview or final")]
    preset: String,
    /// render samples (default: the preset's, or [render] samples)
    #[arg(long)]
    samples: Option<u32>,
    /// resolution percentage (default: the preset's, 50 or 100)
    #[arg(long)]
    percent: Option<u32>,
    /// do not render the layers of [[transition]] / [[insert]] / [[glitch]] / [[fx]]
    #[arg(long)]
    no_transitions: bool,
    /// take the frames on disk as they are (by default those that show another scene or other settings are drawn again)
    #[arg(long)]
    keep: bool,
    /// make each output's video as mk post does, in this process, while it is drawn
    #[arg(long)]
    post: bool,
    /// with --post: make the whole video anew, and keep nothing of the one there
    #[arg(long)]
    fresh: bool,
    /// more flags for that mk post (one string, e.g. "--encoder x264")
    #[arg(long, value_name = "ARGS", default_value = "", allow_hyphen_values = true)]
    post_args: String,
    #[command(flatten)]
    project: ProjectArg,
}

/// The folder of an output's frames.
pub fn folder(proj: &Project, preset: &str, output: &str) -> PathBuf {
    proj.root.join("renders").join(preset).join(output)
}

/// One output, planned.
struct Planned<'a> {
    out: &'a Output,
    dir: PathBuf,
    plan: RenderPlan,
    keys: Keys,
}

/// The pictures of a render, by their path in the output's folder, each with what it is drawn from: a frame's own first,
/// then its layers', its keep mask's and its screen type's.
fn pictures(plan: &RenderPlan, keys: &Keys) -> BTreeMap<i64, Vec<(String, [u8; 32])>> {
    let mut out: BTreeMap<i64, Vec<(String, [u8; 32])>> = BTreeMap::new();
    let mut add = |f: i64, rel: String, key: &[u8; 32]| {
        let of = out.entry(f).or_default();
        if !of.iter().any(|(r, _)| *r == rel) {
            of.push((rel, *key));
        }
    };
    keys.frames.iter().for_each(|(f, k)| add(*f, format!("{f:05}.png"), k));
    for (f, items) in &plan.request.items {
        for (item, k) in items.iter().zip(keys.layers.get(f).into_iter().flatten()) {
            if let Some(rel) = item.rel(*f) {
                add(*f, rel, k);
            }
        }
    }
    keys.keep.iter().for_each(|(f, k)| add(*f, format!("keep/{f:05}.png"), k));
    for (f, k) in &keys.screen {
        add(*f, format!("screen/{f:05}.png"), k);
        if plan.negative.contains(f) {
            add(*f, format!("negative/{f:05}.png"), k);
        }
    }
    out
}

/// What the pictures in an output's folder were drawn from, as the render that drew them wrote it down (`keys.json`).
fn stored(dir: &Path) -> Map<String, Value> {
    match read_json(&dir.join("keys.json")) {
        // another shape is another program's: its pictures are of unknown keys
        Some(Value::Object(m)) if m.values().all(Value::is_string) => m,
        _ => Map::new(),
    }
}

/// Whether a picture on the disk is the one that would be drawn now: by its key, or as it is with --keep.
fn right(stored: &Map<String, Value>, rel: &str, key: &[u8; 32], keep: bool) -> bool {
    keep || key.iter().any(|b| *b != 0) && stored.get(rel).and_then(Value::as_str) == Some(&hex(key))
}

fn full(path: &Path) -> bool {
    path.metadata().is_ok_and(|m| m.len() > 0)
}

/// The good pictures of `home` as links in the folder `work` (a picture is renamed into its place, so nothing done there
/// reaches them): their paths in it.
fn linked(p: &Planned, home: &Path, keep: bool) -> Result<HashSet<String>> {
    let (home, was) = (std::path::absolute(home)?, stored(home));
    let mut good = HashSet::new();
    for (rel, key) in pictures(&p.plan, &p.keys).into_values().flatten() {
        let from = home.join(&rel);
        if right(&was, &rel, &key, keep) && full(&from) {
            let to = p.dir.join(&rel);
            if let Some(d) = to.parent().filter(|d| !d.is_dir()) {
                make_dir(d)?;
            }
            std::os::unix::fs::symlink(&from, &to).with_context(|| to.display().to_string())?;
            good.insert(rel);
        }
    }
    Ok(good)
}

fn hex(key: &[u8; 32]) -> String {
    key.iter().map(|b| format!("{b:02x}")).collect()
}

/// What the renderer of this program is known by: another build may draw another picture.
fn program() -> Result<Vec<u8>> {
    let me = std::env::current_exe()?.metadata()?;
    Ok(format!("{} {:?}", me.len(), me.modified()?).into_bytes())
}

/// The frames asked for: whole ones.
fn frames(args: &Args, proj: &Project) -> Result<Vec<i64>> {
    let Some(spec) = &args.frames else { return Ok((proj.frame0..=proj.last_frame()).collect()) };
    let given = parse_frames(spec, Some(proj)).or_usage()?;
    if let Some(f) = given.iter().find(|f| f.fract() != 0.0) {
        let near = mk_base::np::rint(*f) as i64;
        return Err(usage(format_args!(
            "--frames {spec}: frame {} is between two frames and mk render draws whole ones (frame {near} is t={:.4})",
            pyjson::g(*f), (near - proj.frame0) as f64 / proj.fps
        )));
    }
    let mut out: Vec<i64> = given.into_iter().map(|f| f as i64).collect();
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// About how many MB the pictures of `n` frames take.
fn weight(size: [u32; 2], percent: u32, n: usize) -> f64 {
    let scale = (f64::from(size[0].max(size[1])) / 1920.0).powi(2);
    n as f64 * scale * if percent > 50 { 3.2 } else { 0.9 }
}

/// One line a shot of the frames kept and drawn.
fn by_shot(bake: &Bake, frames: &[i64], drawn: &HashSet<i64>) -> Vec<String> {
    let mut out: Vec<(&str, [usize; 2])> = Vec::new();
    for &f in frames {
        let shot = mkr::frames::shot_at(&bake.doc.shots, f).map_or("-", |s| s.name.as_str());
        let at = out.iter().position(|(s, _)| *s == shot).unwrap_or_else(|| {
            out.push((shot, [0, 0]));
            out.len() - 1
        });
        out[at].1[usize::from(drawn.contains(&f))] += 1;
    }
    out.into_iter().map(|(s, [kept, drawn])| format!("{s}: kept {kept}, drawn {drawn}")).collect()
}

fn removed(path: &Path) {
    // not there is as good as gone
    std::fs::remove_file(path).ok();
}

pub fn run(args: Args) -> Result<()> {
    let proj = args.project.need()?;
    let outs = film::outputs(&proj, &args.output)?;
    let frames = frames(&args, &proj)?;
    let settings = Settings::of(&proj.data, &args.preset, args.percent, args.samples).or_usage()?;
    let cut = (!args.no_transitions).then(|| CutPlan::new(&proj)).transpose().or_usage()?;
    let keep = Keep::of(&proj).or_usage()?;
    let finishing = args.post.then(|| post::Args::beside(&args.preset, &args.post_args)).transpose()?;
    if args.post && frames.len() as i64 != proj.last_frame() - proj.frame0 + 1 {
        return Err(usage("--post makes the whole video: leave out --frames, or render the frames and run mk post"));
    }
    let bake = film::bake(&proj)?;
    let warnings = medium::replaced(&proj.data, proj.fps, proj.frame0);
    warnings.iter().for_each(|w| eprintln!("mk render: {w}"));
    let (sig, program) = (Signature::of(&bake)?, program()?);
    let mut planned = Vec::new();
    for out in outs {
        let layers = match &cut {
            Some(c) if c.has_effects() => c.demands(Some(&frames)).or_usage()?,
            _ => Layers::default(),
        };
        // with --post the pictures go when the video is made, so they never lie among the frames kept in renders/
        let dir = match args.post {
            true => proj.mk_dir()?.join("cache/film").join(format!("{}_{}.frames", args.preset, out.name)),
            false => folder(&proj, &args.preset, &out.name),
        };
        let size = out.size.map(i64::from);
        let plan = RenderPlan::new(&bake, &out.name, size, &settings, &frames, layers, keep.as_ref(), &dir).or_usage()?;
        let keys = Keys::of(&plan, &bake, &sig, &settings, &program);
        planned.push(Planned { out, dir, plan, keys });
    }
    match finishing {
        Some(f) => films(&args, &proj, f, bake, &settings, planned, warnings),
        None => stills(&args, &proj, bake, &settings, &frames, planned, warnings),
    }
}

/// The outputs drawn as files.
fn stills(args: &Args, proj: &Project, bake: Bake, settings: &Settings, frames: &[i64], planned: Vec<Planned>, warnings: Vec<String>) -> Result<()> {
    let t0 = Instant::now();
    // what is to be drawn of each output, what stays
    struct Todo {
        files: HashSet<PathBuf>,
        frames: HashSet<i64>,
        stored: Map<String, Value>,
        stale: usize,
    }
    let mut todo = Vec::new();
    let mut need = 0.0;
    for p in &planned {
        let mut t = Todo { files: HashSet::new(), frames: HashSet::new(), stored: stored(&p.dir), stale: 0 };
        for (f, of) in pictures(&p.plan, &p.keys) {
            for (rel, key) in of {
                let path = p.dir.join(&rel);
                let there = full(&path);
                if there && right(&t.stored, &rel, &key, args.keep) {
                    continue;
                }
                if there {
                    t.stale += 1;
                    removed(&path);
                }
                t.stored.remove(&rel);
                if !rel.contains('/') {
                    t.frames.insert(f);
                }
                t.files.insert(path);
            }
        }
        need += weight(p.out.size, settings.percent, t.files.iter().filter(|f| f.extension().is_some_and(|e| e == "png")).count());
        todo.push(t);
    }
    if let Some(free) = mk_tools::doctor::free_gb(&proj.root).map(|g| g * 1e3)
        && need > free - 1500.0
    {
        return Err(usage(format_args!("not enough disk: about {need:.0} MB of frames, {free:.0} MB free (keeping 1.5 GB \
                                       spare); render fewer frames or outputs, or free space")));
    }
    let params = settings.params.clone().map(|p| Params::parse(&Value::Object(p))).transpose()?.unwrap_or_default();
    let (mut report, mut drawn, mut failed) = (Map::new(), Map::new(), None);
    if todo.iter().any(|t| !t.files.is_empty()) {
        mkr_gpulock::hold()?;
    }
    let mut bake = Some(bake);
    let last = planned.len() - 1;
    for (i, (mut p, mut t)) in planned.into_iter().zip(todo).enumerate() {
        let scene = bake.as_ref().context("the bake")?;
        let shots = by_shot(scene, frames, &t.frames);
        let mut said = json!({"dir": p.dir, "rendered": t.frames.len()});
        if !t.files.is_empty() && failed.is_none() {
            make_dir(&p.dir)?;
            // written down before it starts, so a picture that goes now is known to be gone
            write(&p.dir.join("keys.json"), pyjson::dumps(&t.stored, KEPT)?)?;
            let pictures = pictures(&p.plan, &p.keys);
            let own: Vec<i64> = p.plan.frames.iter().copied().filter(|f| t.frames.contains(f)).collect();
            let files = t.files.clone();
            let only = move || Ok(files.clone());
            let order = p.plan.order(&p.dir, p.dir.join(format!(".order-{}.jsonl", std::process::id())));
            let started = SystemTime::now();
            let again = if i == last { None } else { Some(scene.again()?) };
            let mine = std::mem::replace(&mut bake, again).context("the bake")?;
            let draw = Draw {
                bake: mine,
                output: p.out.name.clone(),
                frames: Some(runs(&own)).filter(|r| !r.is_empty()),
                out: p.dir.clone(),
                samples: settings.samples,
                percent: settings.percent,
                shutter: settings.shutter.map(|s| s as f32),
                params: params.clone(),
                threads: None,
                layers: Some(p.plan.request),
            };
            match mkr::run::draw(draw, Host { only: Some(&only), ..Host::default() }) {
                Ok(r) => _ = drawn.insert(p.out.name.clone(), r),
                Err(e) => failed = Some(format!("{}: {e:#}", p.out.name)),
            }
            order.keep(&p.dir, |rel| t.files.contains(&p.dir.join(rel)))?;
            // what came of it: whole pictures of this run
            for (rel, key) in pictures.into_values().flatten() {
                let path = p.dir.join(&rel);
                if t.files.contains(&path) && path.metadata().and_then(|m| m.modified()).is_ok_and(|at| at >= started) {
                    t.stored.insert(rel, hex(&key).into());
                }
            }
            write(&p.dir.join("keys.json"), pyjson::dumps(&t.stored, KEPT)?)?;
        }
        let there = |f: &&i64| p.dir.join(format!("{f:05}.png")).is_file();
        said["frames_on_disk"] = frames.iter().filter(there).count().into();
        said["layers"] = (t.files.len() - t.frames.len()).into();
        said["reused"] = (frames.len() - t.frames.len()).into();
        if t.stale > 0 {
            said["stale"] = json!({"files": t.stale, "drawn_again": true});
        }
        said["by_shot"] = shots.into();
        report.insert(p.out.name.clone(), said);
    }
    let mut out = json!({"preset": args.preset, "outputs": report, "mkr": drawn});
    if let Some(e) = &failed {
        out["error"] = format!("mkr: {e}").into();
    }
    if !warnings.is_empty() {
        out["warnings"] = warnings.into();
    }
    out["seconds"] = round(t0.elapsed().as_secs_f64(), 1).into();
    emit(&out)?;
    if failed.is_some() { Err(Failed(RUNTIME).into()) } else { Ok(()) }
}

/// The outputs drawn, finished and encoded in this process.
fn films(args: &Args, proj: &Project, finishing: post::Args, bake: Bake, settings: &Settings, planned: Vec<Planned>, warnings: Vec<String>) -> Result<()> {
    let t0 = Instant::now();
    let around = film::Around::default();
    let s = post::settle(&finishing, proj, !args.no_transitions)?;
    let params = settings.params.clone().map(|p| Params::parse(&Value::Object(p))).transpose()?.unwrap_or_default();
    mkr_gpulock::hold()?;
    let mut report = Map::new();
    let mut bake = Some(bake);
    let last = planned.len() - 1;
    for (i, mut p) in planned.into_iter().enumerate() {
        let scratch = Scratch::new("mkfilm")?;
        // everything a frame is made from, as one key
        let keys: HashMap<String, String> = pictures(&p.plan, &p.keys)
            .into_iter()
            .map(|(f, of)| {
                let mut h = blake3::Hasher::new();
                of.iter().for_each(|(rel, k)| _ = h.update(rel.as_bytes()).update(k));
                (f.to_string(), h.finalize().to_hex().to_string())
            })
            .collect();
        let again = if i == last { None } else { Some(bake.as_ref().context("the bake")?.again()?) };
        // what a run that was ended half way left there would be taken for this one's
        std::fs::remove_dir_all(&p.dir).ok();
        make_dir(&p.dir)?;
        let home = folder(proj, &args.preset, &p.out.name);
        let good = linked(&p, &home, args.keep)?;
        let mut coming = post::Coming::of(&p.plan);
        coming.0.retain(|rel| !good.contains(rel));
        let reused = p.plan.frames.iter().filter(|f| good.contains(&format!("{f:05}.png"))).count();
        let order = p.plan.order(&p.dir, scratch.0.join("order.jsonl"));
        let job = Draw {
            bake: std::mem::replace(&mut bake, again).context("the bake")?,
            output: p.out.name.clone(),
            frames: Some(runs(&p.plan.frames)),
            out: p.dir.clone(),
            samples: settings.samples,
            percent: settings.percent,
            shutter: settings.shutter.map(|s| s as f32),
            params: params.clone(),
            threads: None,
            layers: Some(p.plan.request),
        };
        let state = proj.mk_dir()?.join("cache/film").join(format!("{}_{}.json", args.preset, p.out.name));
        if args.fresh {
            removed(&state);
        }
        let of = post::Drawn { job, keys, state, coming };
        let size = p.plan.size.map(|v| v / 2 * 2);
        let said = post::finish(proj, &s, &around, &p.out.name, &args.preset, size, &p.dir, Some(of), &scratch);
        std::fs::remove_dir_all(&p.dir).ok();
        let mut said = said?;
        // mk check reads it beside the frames; the frames that lie there keep their own
        let bare = |d: &Path| std::fs::read_dir(d).map_or(true, |mut l| !l.any(|e| e.is_ok_and(|e| e.path().extension().is_some_and(|x| x == "png"))));
        if bare(&home) {
            // a picture that stayed in the video was not drawn: its record is still true
            order.keep(&home, |rel| !order.has(rel))?;
        }
        said["reused"] = reused.into();
        report.insert(p.out.name.clone(), said);
    }
    post::copies(&finishing, &mut report)?;
    let mut out = json!({"preset": args.preset, "outputs": report, "audio": s.audio.is_some(), "audio_master": s.mastering});
    if !warnings.is_empty() {
        out["warnings"] = warnings.into();
    }
    out["seconds"] = round(t0.elapsed().as_secs_f64(), 1).into();
    emit(&out)
}
