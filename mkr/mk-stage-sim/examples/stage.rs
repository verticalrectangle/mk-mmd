//! Runs one stage (or several, `sim,folds`) on a recorded state and saves its scene, for `mkr-rig diff` against the recording after it
//! (`golden/stages/<project>/<NN>_<stage>`): `stage STAGE BEFORE PROJECT OUT [times]`. Solves are kept in `OUT/../cache`.
//! `cloth_any` is `cloth` without its refusals. For `cloth`, `THEIRS=FILE.pc2` prints the same checks of another simulation of the first copy (points in the armature's space).
//! `none` runs nothing (what loading and saving alone change); `UPDATE=1` evaluates the loaded frame first, `TAKEN=1`
//! takes the loaded objects as evaluated where they stand.

use anyhow::{Context, Result, bail};
use std::path::Path;
use std::time::Instant;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [stage, before, project, out, more @ ..] = args.as_slice() else { bail!("stage STAGE BEFORE PROJECT OUT [times]") };
    // `sim,folds`: one after the other, unbroken
    let stages = stage.split(',').map(|s| Ok(match s {
        "none" => (|_: &mut mk_ctx::Ctx| Ok(mk_ctx::Report::new())) as fn(&mut mk_ctx::Ctx) -> Result<mk_ctx::Report>,
        "cloth" => mk_stage_sim::cloth::run,
        "cloth_any" => mk_stage_sim::cloth::run_any,
        "folds" => mk_stage_sim::folds::run,
        "marionette" => mk_stage_sim::marionette::run,
        "sim" => mk_stage_sim::sim::run,
        "stepped" => mk_stage_sim::stepped::run,
        "yarn" => mk_stage_sim::yarn::run,
        s => bail!("{s}: not a stage of this crate"),
    })).collect::<Result<Vec<fn(&mut mk_ctx::Ctx) -> Result<mk_ctx::Report>>>>()?;
    let times: usize = more.first().map_or(Ok(1), |n| n.parse()).context("times")?;
    for k in 0..times.max(1) {
        let mut ctx = mk_ctx::state::load(Path::new(before), Path::new(project))?;
        ctx.assets = std::env::home_dir().context("no home folder")?.join("mk-assets");
        ctx.cache = mk_base::cache::Cache::new(Path::new(out).join("../cache"));
        if std::env::var_os("TAKEN").is_some() {
            ctx.sc.taken_as_evaluated();
        }
        if std::env::var_os("UPDATE").is_some() {
            ctx.sc.update()?;
        }
        if stage == "cloth"
            && let Some(file) = std::env::var_os("THEIRS")
        {
            theirs(&mut ctx, Path::new(&file))?;
        }
        let t = Instant::now();
        let mut report = mk_ctx::Report::new();
        for run in &stages {
            report = run(&mut ctx)?;
        }
        eprintln!("{stage}: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
        if k + 1 == times.max(1) {
            ctx.sc.save(Path::new(out).join("scene"), None)?;
            std::fs::write(Path::new(out).join("report.json"), serde_json::to_vec_pretty(&report)?)?;
        }
    }
    Ok(())
}

/// The checks of a cloth another program simulated, on the same goal and body.
fn theirs(ctx: &mut mk_ctx::Ctx, file: &Path) -> Result<()> {
    use mk_stage_sim::cloth::{carried, cloth, copies, simulated, solve};
    let names: Vec<String> = ctx.cast.names().map(str::to_owned).collect();
    for name in names {
        let m = ctx.cast.get(&name).context("a name of the cast")?.clone();
        let want = simulated(ctx, &m)?;
        let Some(c) = copies(ctx, &m, &want)?.into_iter().next() else { continue };
        let on = carried(ctx, &m, &c)?;
        let b = std::fs::read(file)?;
        let points: Vec<[f32; 3]> = b[32..].chunks_exact(12).map(|p| std::array::from_fn(|k| f32::from_le_bytes([p[4 * k], p[4 * k + 1], p[4 * k + 2], p[4 * k + 3]]))).collect();
        let frames = ctx.frames();
        let mut ask = mk_scene::Request::new();
        ask.world(m.arm);
        let got = ctx.sc.sample(&ask, &frames, mk_scene::Then::Back)?;
        let world = got.matrix_world(m.arm)?;
        let n = c.points.len();
        anyhow::ensure!(points.len() == n * frames.len(), "{} points for {n} on {} frames", points.len(), frames.len());
        let at = points.iter().enumerate().map(|(i, p)| glam::DVec3::from(world[i / n] * mk_base::xf::Vector3::new(p[0], p[1], p[2]))).collect();
        let x = solve::Frames { n, at };
        let from = (ctx.frame0.min(ctx.end - 2) - ctx.start).max(0) as usize;
        if let Some(to) = std::env::var_os("POINTS") {
            // the goal, theirs and ours, for a look at where they part
            let flat = |f: &solve::Frames| f.at.iter().flat_map(|p| p.as_vec3().to_array()).flat_map(f32::to_le_bytes).collect::<Vec<u8>>();
            let ours = solve::simulate(&cloth(&c, &on, ctx.fps), &c.settings);
            std::fs::write(Path::new(&to), [flat(&on.goal), flat(&x), flat(&ours)].concat())?;
        }
        println!("theirs {name} {}: {}", c.name, solve::checks(&x, &cloth(&c, &on, ctx.fps), from, ctx.start)?);
        return Ok(());
    }
    bail!("no copy to check")
}
