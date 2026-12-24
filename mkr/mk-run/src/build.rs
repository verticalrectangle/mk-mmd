//! The driver: the stages asked for, in order, over one context.

use crate::parts::Parts;
use crate::short::Kept;
use crate::stamp::Stamp;
use crate::{cast, props, save, sets, vehicles};
use anyhow::{Result, anyhow};
use mk_base::aside::{self, Aside};
use mk_base::project::Project;
use mk_base::cache::Cache;
use mk_base::reads::{Read, Stood, Watch};
use mk_ctx::{Ctx, Options, Report, Stage, camera};
use serde_json::{Value, json};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime};

/// What `mk build` is asked for.
#[derive(Clone, Debug, Default)]
pub struct Asked {
    /// Stop after this stage (then clip, save and bake).
    pub until: Option<Stage>,
    pub skip: Vec<Stage>,
    /// Bake again whatever the last build noted: a build, as `force`.
    pub bake: bool,
    /// Build even when nothing it reads changed.
    pub force: bool,
    /// Where to save; `[project] blend` by default.
    pub out: Option<PathBuf>,
    /// The folder of registered assets; `~/mk-assets` by default.
    pub assets: PathBuf,
    /// Where results are kept; the project's `.mk/cache` by default.
    pub cache: Option<PathBuf>,
}

impl Asked {
    /// The stages it runs, in order.
    pub fn stages(&self) -> Vec<Stage> {
        let ends = [Stage::Clip, Stage::Save, Stage::Bake];
        let last = self.until.and_then(|u| Stage::ALL.iter().position(|&s| s == u)).unwrap_or(Stage::ALL.len());
        let asked = Stage::ALL.iter().enumerate().filter(|(i, s)| *i <= last || ends.contains(s)).map(|(_, s)| *s);
        asked.filter(|s| !self.skip.contains(s)).collect()
    }
}

/// The bake of a build that saves to `out`.
pub fn bake_path(out: &Path) -> PathBuf {
    out.with_extension("bake")
}

/// Dates a bake after the scene saved beside it: one older than its scene is taken for a bake of the scene before.
pub(crate) fn after_scene(bake: &Path) -> Result<()> {
    Ok(File::options().write(true).open(bake.join("bake.json"))?.set_modified(SystemTime::now())?)
}

/// The project without the tables only the render, the post and the checks read: a stage cannot read what is not there, so
/// a change of them asks for no build. (Of `[[fx]]` the build takes which shots lend it frames: [`short::cut`].)
fn building(project: Arc<Project>) -> Arc<Project> {
    const OTHERS: [&str; 5] = ["post", "excerpt", "credits", "check", "round"];
    let mut p = Arc::unwrap_or_clone(project);
    p.data = p.data.into_iter().filter(|(k, _)| !OTHERS.contains(&k.as_str())).collect();
    if let Some(audio) = p.data.get_mut("audio").and_then(toml::Value::as_table_mut) {
        // of the song, only when its drums are hit
        audio.retain(|k, _| k == "hits");
    }
    Arc::new(p)
}

/// Builds the project's scene: the report ({stages, log, frames, frame0, seconds}), with `failed` {stage, error} when a
/// stage did not finish. An error is one of the project or of what was asked.
pub fn build(project: Arc<Project>, asked: &Asked) -> Result<Value> {
    let begun = Instant::now();
    let project = building(project);
    let out = asked.out.clone().or_else(|| project.blend.clone());
    let out = out.ok_or_else(|| anyhow!("set [project] blend in mk.toml or pass --out"))?;
    let stages = asked.stages();
    let assets = if asked.assets.as_os_str().is_empty() { project.path("~/mk-assets") } else { asked.assets.clone() };
    let cache = asked.cache.clone().unwrap_or_else(|| project.root.join(".mk/cache"));
    let stamp = Stamp::of(project.clone(), &stages, &assets, &Cache::new(&cache), &out)?;
    let noted = || if asked.force || asked.bake { None } else { stamp.last() };
    let unchanged = |mut report: Value| {
        report["unchanged"] = json!({"built": report["seconds"], "stamp": stamp.file});
        report["seconds"] = mk_base::np::py_round(begun.elapsed().as_secs_f64(), 4).into();
        Ok(report)
    };
    let (saved, bake) = (save::scene_path(&project.path(&out)), bake_path(&project.path(&out)));
    // one build at a time saves to a place: what stands there is looked at once the others are done
    let held = stamp.hold(|| eprintln!("BUILD another build saves to {}: waiting for it", saved.display()));
    let last = noted();
    if last.as_ref().is_some_and(|l| l.same) {
        // what a killed build left half made goes
        if held.is_ok() && [&saved, &bake].into_iter().any(|p| aside::left_over(p)) {
            let mut half = Aside::default();
            // a place that cannot be written holds nobody up here
            [&saved, &bake].into_iter().for_each(|p| drop(half.of(p)));
        }
        return unchanged(last.map(|l| l.report).unwrap_or_default());
    }
    let _held = held?;
    let options = Options { cache: Some(cache), out: Some(out.clone()), stages: Some(stages), assets, ..Options::default() };
    let watch = Watch::start();
    let mut ctx = Ctx::new(project.clone(), options.clone())?;
    let left = [saved.clone(), bake.clone()];
    if let Some(last) = last {
        let (kept, mut why) = (stamp.load().filter(|_| ctx.stages.contains(&Stage::Bake)), Vec::new());
        if let Some(kept) = kept
            && let Some(change) = kept.change(&ctx, &mut why)?
        {
            let mut aside = Aside::default();
            let made = kept.make(&mut ctx, &change, &bake, &mut aside).and_then(|made| {
                stamp.forget();
                aside.place()?;
                after_scene(&bake)?;
                Ok(made)
            });
            match made {
                Ok((made, kept)) => {
                    let mut report = renewed(last.report, made, &ctx, begun);
                    note(&stamp, watch.noted(), last.reads, &left, &mut report, Some(&kept));
                    return Ok(report);
                }
                // what it cannot do a whole build can, from the start: this one's scene is half changed
                Err(e) => {
                    why.push(format!("{e:#}"));
                    ctx = Ctx::new(project, options)?;
                }
            }
        }
        why.into_iter().for_each(|w| ctx.log(format_args!("not made on the last build: {w}")));
    }
    [&saved, &bake].into_iter().try_for_each(|p| aside::recover(p))?;
    let mut aside = Aside::default();
    for (stage, p) in [(Stage::Save, &saved), (Stage::Bake, &bake)] {
        if ctx.stages.contains(&stage) {
            aside.folder(p)?;
        }
    }
    let (stages, mut failed) = run(&mut ctx, &mut aside);
    if failed.is_none() {
        stamp.forget();
        let place = || {
            aside.place()?;
            if ctx.stages.contains(&Stage::Bake) { after_scene(&bake) } else { Ok(()) }
        };
        failed = place().err().map(|e| (Stage::Save, e));
    } else if saved.exists() {
        ctx.log(format_args!("{} and its bake are the last build's, as they were", saved.display()));
    }
    let mut report = json!({
        "stages": stages,
        "log": ctx.log_lines,
        "frames": [ctx.start, ctx.end],
        "frame0": ctx.frame0,
        "seconds": mk_base::np::py_round(begun.elapsed().as_secs_f64(), 2),
    });
    if let Some((stage, e)) = failed {
        report["failed"] = json!({"stage": stage.name(), "error": format!("{e:#}")});
    } else {
        let kept = Kept::of(&ctx, &stamp.kept());
        note(&stamp, watch.noted(), Vec::new(), &left, &mut report, kept.as_ref());
    }
    Ok(report)
}

/// Notes a build that finished. One that cannot be noted is whole all the same: its report says what the next one costs.
fn note(stamp: &Stamp, reads: Stood, last: Vec<Read>, left: &[PathBuf], report: &mut Value, kept: Option<&Kept>) {
    if let Err(e) = stamp.note(reads, last, left, report, kept) {
        let line = format!("WARNING this build could not be noted, the next one makes everything again: {e:#}");
        eprintln!("BUILD {line}");
        report["log"].as_array_mut().into_iter().for_each(|l| l.push(line.as_str().into()));
    }
}

/// The last build's report with what was made again on it.
fn renewed(mut report: Value, made: Report, ctx: &Ctx, begun: Instant) -> Value {
    if let Some(r) = report.as_object_mut() {
        r.retain(|k, _| !["cameras", "looks", "keys"].contains(&k.as_str()));
    }
    for (k, v) in made {
        if k == "bake" { report["stages"]["bake"] = v } else { report[k] = v }
    }
    report["log"] = json!(ctx.log_lines);
    report["seconds"] = mk_base::np::py_round(begun.elapsed().as_secs_f64(), 3).into();
    report
}

/// The context's stages in order: each one's report with its `seconds`, and the stage that failed. What they save stands
/// `aside`.
pub fn run(ctx: &mut Ctx, aside: &mut Aside) -> (Report, Option<(Stage, anyhow::Error)>) {
    large_blocks_apart();
    let mut out = Report::new();
    let parts = Parts::start(ctx);
    for stage in ctx.stages.clone() {
        let begun = Instant::now();
        let mut report = match step(ctx, stage, &parts, aside) {
            Ok(r) => r,
            Err(e) => return (out, Some((stage, e))),
        };
        if begun.elapsed().as_secs_f64() > 0.5 {
            give_back();
        }
        report.insert("seconds".into(), mk_base::np::py_round(begun.elapsed().as_secs_f64(), 3).into());
        out.insert(stage.name().into(), report.into());
        ctx.log(format_args!("{} done", stage.name()));
    }
    (out, None)
}

/// Blocks of a quarter megabyte and more come from the system and go back to it when they are freed: the allocator would
/// raise that bound to 32 MB on its own, and keep a gigabyte of holes in a large film.
fn large_blocks_apart() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn mallopt(param: i32, value: i32) -> i32;
        }
        const M_MMAP_THRESHOLD: i32 = -3;
        // SAFETY: glibc's own with a documented parameter; blocks handed out before stay as they are.
        unsafe { mallopt(M_MMAP_THRESHOLD, 256 << 10) };
    }
}

/// Memory a stage freed goes back to the system: the allocator keeps it for the threads that made the parts, gigabytes in a
/// film of two hundred props.
fn give_back() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        // SAFETY: glibc's own, callable at any time from any thread; it touches free memory only.
        unsafe { malloc_trim(0) };
    }
}

/// One stage.
pub fn step(ctx: &mut Ctx, stage: Stage, parts: &Parts, aside: &mut Aside) -> Result<Report> {
    use {mk_stage_body as body, mk_stage_cut as cut, mk_stage_sim as sim};
    match stage {
        Stage::Scene => cut::scene::run(ctx),
        Stage::Sets => sets::run(ctx, parts),
        Stage::Props => props::run(ctx, parts),
        Stage::Vehicles => vehicles::run(ctx),
        Stage::Cast => cast::run(ctx, parts),
        Stage::Pose => body::pose::run(ctx),
        Stage::Motion => body::motion::run(ctx),
        Stage::Flight => body::flight::run(ctx),
        Stage::Perform => body::perform::run(ctx),
        Stage::Shots => {
            let report = cut::shots::run(ctx)?;
            camera::watch(ctx)?;
            Ok(report)
        }
        Stage::Lights => cut::lights::run(ctx),
        Stage::Keys => cut::keys::run(ctx),
        Stage::Breathe => cut::breathe::run(ctx, &|made, other| parts.twin(made, other)),
        Stage::Ribbons => cut::ribbons::run(ctx),
        Stage::Text => cut::text::run(ctx),
        Stage::Sim => sim::sim::run(ctx),
        Stage::Folds => sim::folds::run(ctx),
        Stage::Cloth => sim::cloth::run(ctx),
        Stage::Stepped => sim::stepped::run(ctx),
        Stage::Marionette => sim::marionette::run(ctx),
        Stage::Wire => body::flight::finish(ctx),
        Stage::Yarn => sim::yarn::run(ctx),
        // the search is the bake's own walk
        Stage::Clip => {
            ctx.clip_in_bake = true;
            Ok(json!({"in": "bake"}).as_object().cloned().unwrap_or_default())
        }
        Stage::Save => save::run(ctx, aside),
        Stage::Bake => {
            let dir = bake_path(&ctx.path(ctx.out.clone().ok_or_else(|| anyhow!("bake: no place to save to"))?));
            // it keys where each shot camera starts to see: the scene is saved with that
            let (bake, mut report) = mk_bake::stage::run(ctx, &dir)?;
            let scene = if ctx.stages.contains(&Stage::Save) { Some(aside.of(&save::place(ctx)?)?) } else { None };
            let (written, saved) = rayon::join(|| bake.write(&dir, aside), || scene.map_or(Ok(()), |to| ctx.sc.save(&to, Some(ctx.frame0 as i32))));
            written.and(saved)?;
            report.insert("out".into(), dir.to_string_lossy().into());
            Ok(report)
        }
    }
}
