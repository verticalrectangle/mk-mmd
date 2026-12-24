//! Runs stages on a recorded state and saves the scene they leave, for `mkr-rig diff` against the recording after them
//! (`golden/stages/<project>/<NN>_<stage>`): `stage STAGE[,STAGE...] BEFORE PROJECT OUT [times]`.

use anyhow::{Context, Result, bail};
use std::path::Path;
use std::time::Instant;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [stages, before, project, out, more @ ..] = args.as_slice() else {
        bail!("stage STAGE[,STAGE...] BEFORE PROJECT OUT [times]")
    };
    let stages: Vec<(&str, fn(&mut mk_ctx::Ctx) -> Result<mk_ctx::Report>)> = stages
        .split(',')
        .map(|s| {
            Ok((s, match s {
                "pose" => mk_stage_body::pose::run,
                "motion" => mk_stage_body::motion::run,
                "flight" => mk_stage_body::flight::run,
                "wire" => mk_stage_body::flight::finish,
                "perform" => mk_stage_body::perform::run,
                s => bail!("{s}: not a stage of this crate"),
            }))
        })
        .collect::<Result<_>>()?;
    let times: usize = more.first().map_or(Ok(1), |n| n.parse()).context("times")?;
    for k in 0..times.max(1) {
        let mut ctx = mk_ctx::state::load(Path::new(before), Path::new(project))?;
        ctx.assets = std::env::home_dir().context("no home folder")?.join("mk-assets");
        ctx.sc.taken_as_evaluated();
        let lets_go = |m: &mk_ctx::Member| m.moves.as_ref().is_some_and(|p| p.free.0.iter().any(|f| !f.is_empty()));
        if stages[0].0 == "motion" && ctx.cast.iter().any(|(_, m)| lets_go(m)) {
            mk_stage_body::moves::read_bodies(&mut ctx)?;
        }
        // the pose stage reads every member's meshes; a stage after it finds them read
        let meshes: Vec<_> = ctx.cast.iter().flat_map(|(_, m)| m.meshes.iter().copied()).collect();
        for o in meshes {
            ctx.sc.geometry(o)?;
        }
        let mut report = Default::default();
        for (name, run) in &stages {
            let t = Instant::now();
            report = run(&mut ctx)?;
            eprintln!("{name}: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
        }
        if k + 1 == times.max(1) {
            for l in &ctx.log_lines {
                eprintln!("{l}");
            }
            ctx.sc.save(Path::new(out).join("scene"), None)?;
            std::fs::write(Path::new(out).join("report.json"), serde_json::to_vec_pretty(&report)?)?;
        }
    }
    Ok(())
}
