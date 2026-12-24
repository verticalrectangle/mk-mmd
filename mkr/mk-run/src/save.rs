//! save: the finished scene checked and written where the project says, on frame0: what `mk check`, `mk q` and a camera or
//! a look made again read.

use anyhow::{Result, anyhow};
use mk_base::aside::Aside;
use mk_base::pyjson::{Style, dumps};
use mk_ctx::{Ctx, Report, Stage};
use mk_scene::Val;
use mk_stage_cut::{recamera, shots};
use serde_json::json;
use std::path::{Path, PathBuf};

/// The scene file of a build that saves to `out`: beside it, `.scene` for its extension.
pub fn scene_path(out: &Path) -> PathBuf {
    out.with_extension("scene")
}

pub fn run(ctx: &mut Ctx, aside: &mut Aside) -> Result<Report> {
    // the checks resolve a prop by its name and read its use points and colliders from its root
    let empty = json!({});
    for p in ctx.props.values() {
        let colliders = dumps(p.colliders(), Style::PLAIN)?;
        let uses = dumps(p.card.get("use").unwrap_or(&empty), Style::PLAIN)?;
        let own = &mut ctx.sc.edit(p.root).custom.0;
        own.set("mk_colliders", Val::from(colliders.as_str()));
        own.set("mk_use", Val::from(uses.as_str()));
    }
    shots::check_looks(ctx);
    recamera::facts(ctx)?;
    // the bake still keys the cameras: it saves the scene after that
    if !ctx.stages.contains(&Stage::Bake) {
        write(ctx, aside)?;
    }
    let mut report = Report::new();
    report.insert("out".into(), place(ctx)?.to_string_lossy().into());
    Ok(report)
}

/// Where the build's scene file goes.
pub fn place(ctx: &Ctx) -> Result<PathBuf> {
    let out = ctx.out.as_ref().ok_or_else(|| anyhow!("save: no place to save to"))?;
    Ok(scene_path(&ctx.path(out)))
}

/// Writes the scene file beside its place, the scene on frame0.
pub fn write(ctx: &mut Ctx, aside: &mut Aside) -> Result<()> {
    let new = aside.of(&place(ctx)?)?;
    ctx.sc.save(&new, Some(ctx.frame0 as i32))
}
