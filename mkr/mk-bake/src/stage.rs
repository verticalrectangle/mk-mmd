//! The build's last stages: `clip`, `save`, `bake`.

use std::path::Path;
use std::time::Instant;

use anyhow::{Result, anyhow, bail};
use mk_base::aside::Aside;
use mk_ctx::{Ctx, ctx::{Reach, Report}};
use mk_scene::{Camera, Data, Interp, KeyOptions, KeyWrite};
use mkr_rig::bakerows::clipwalk::Clip;
use serde_json::json;

use crate::short::{self, Changed};
use crate::{Bake, Job, bake};

/// Bakes the build's scene as the folder `dir` would hold it, and puts what the clip search found on the scene: the cameras'
/// near ends, keyed, and where everything it saw was.
pub fn run(ctx: &mut Ctx, dir: &Path) -> Result<(Bake, Report)> {
    let b = make(ctx, dir)?;
    if let Some(c) = &b.clip {
        key(ctx, c)?;
        let r = &c.run.reach;
        ctx.clip_reach = Some(Reach {
            objects: r.names.iter().map(|&n| c.names[n].clone()).collect(),
            boxes: r.blocks.iter().flat_map(|b| b.idx.iter().zip(b.lo.iter().zip(&b.hi)).map(|(&i, (lo, hi))| {
                (i, b.block as i32, lo.map(|x| x as f32), hi.map(|x| x as f32))
            })).collect(),
        });
    }
    let r = report(&b);
    Ok((b, r))
}

/// Brings the last bake of this scene up to a change of shot cameras or looks alone; the whole bake where the change
/// reaches further. Its report says which.
pub fn rerun(ctx: &mut Ctx, last: Bake, changed: &Changed) -> Result<(Bake, Report)> {
    let mut last = last;
    let dir = last.dir.clone();
    ctx.sc.goto(ctx.frame0 as i32)?;
    if let Some(why) = with(ctx, &dir, |sc, job| short::again(sc, job, &mut last, changed))? {
        drop(last);
        let (b, mut r) = run(ctx, &dir)?;
        r.insert("whole".into(), why.into());
        return Ok((b, r));
    }
    if let Some(c) = &last.clip {
        key(ctx, c)?;
    }
    let r = report(&last);
    Ok((last, r))
}

/// Brings the bake in the folder `dir` up to a change of shot cameras or looks alone, and the changed cameras' keyed near
/// ends, all written `aside`; an error where there is none or the change reaches further.
pub fn refresh(ctx: &mut Ctx, dir: &Path, changed: &Changed, aside: &mut Aside) -> Result<Report> {
    let begun = Instant::now();
    ctx.sc.goto(ctx.frame0 as i32)?;
    let mut steps = Vec::from([("first frame", begun.elapsed().as_secs_f64())]);
    let clip = match with(ctx, dir, |sc, job| short::in_folder(sc, job, dir, changed, aside, &mut steps))? {
        Ok(clip) => clip,
        // a saved scene has not every mesh a whole bake draws: that is the whole build's to make
        Err(why) => bail!("{why}"),
    };
    let mut r = Report::new();
    r.insert("out".into(), dir.to_string_lossy().into());
    let t = Instant::now();
    if let Some(c) = &clip {
        key(ctx, c)?;
        steps.push(("key", t.elapsed().as_secs_f64()));
        r.insert("clip_report".into(), c.report());
    }
    r.insert("times".into(), json!({"total": begun.elapsed().as_secs_f64()}));
    r.insert("steps".into(), steps.iter().map(|(k, s)| ((*k).to_owned(), json!(s))).collect::<serde_json::Map<_, _>>().into());
    Ok(r)
}

fn report(b: &Bake) -> Report {
    let mut r = Report::new();
    r.insert("out".into(), b.dir.to_string_lossy().into());
    r.insert("times".into(), json!({
        "scene": b.times.scene, "meshes": b.times.meshes, "records": b.times.records, "walk": b.times.walk, "arrays": b.times.arrays, "total": b.times.total,
    }));
    if let Some(c) = &b.clip {
        r.insert("clip_report".into(), c.report());
    }
    if !b.notes.is_empty() {
        r.insert("notes".into(), json!(b.notes));
    }
    r
}

/// Keys the cameras' near ends as the clip search found them.
fn key(ctx: &mut Ctx, c: &Clip) -> Result<()> {
    let keys: Vec<(Data, Vec<f64>, Vec<f64>)> = c.run.keys.iter().map(|(cam, k)| {
        let data = c.data.get(cam).ok_or_else(|| anyhow!("the clip search keyed '{cam}', which has no camera data"))?;
        let id = ctx.sc.get::<Camera>(data)?;
        Ok((id.into(), k.iter().map(|x| x.0 as f64).collect(), k.iter().map(|x| x.1).collect()))
    }).collect::<Result<_>>()?;
    let writes: Vec<KeyWrite> = keys.iter().map(|(owner, frames, values)| KeyWrite {
        owner: *owner, path: "clip_start", index: 0, frames, values, options: KeyOptions::interp(Interp::Constant),
    }).collect();
    ctx.sc.key_many(&writes)?;
    Ok(())
}

/// The bake of the build's scene on the clip's first frame.
pub fn make(ctx: &mut Ctx, dir: &Path) -> Result<Bake> {
    ctx.sc.goto(ctx.frame0 as i32)?;
    as_it_stands(ctx, dir)
}

/// [`make`] with what the scene shows left as it is.
pub fn as_it_stands(ctx: &mut Ctx, dir: &Path) -> Result<Bake> {
    with(ctx, dir, bake)
}

fn with<T>(ctx: &mut Ctx, dir: &Path, f: impl FnOnce(&mut mk_scene::Scene, &Job) -> Result<T>) -> Result<T> {
    let cut = mk_film::cut::CutPlan::of(&ctx.project.data, ctx.fps, ctx.frame0, &ctx.palette)?;
    let words = ctx.typed.iter().map(|(n, w)| (n.to_string(), w.clone())).collect();
    let job = Job {
        fps: ctx.fps,
        frame0: ctx.frame0,
        frames: (ctx.duration * ctx.fps).round_ties_even() as usize,
        duration: ctx.duration,
        outputs: ctx.project.outputs.iter().map(|o| (o.name.clone(), o.size)).collect(),
        root: ctx.project.root.clone(),
        cut: &cut,
        clip: true,
        words: &words,
        fits: Some(dir.with_extension("bake.bendfit")),
        drawn: dir.with_extension("bake.pictures"),
        dir: dir.to_owned(),
    };
    f(&mut ctx.sc, &job)
}
