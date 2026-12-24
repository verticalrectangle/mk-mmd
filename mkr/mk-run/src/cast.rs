//! cast: every `[[cast]]` model in the scene (docs/design.md: Cast). Keys: name, asset (a registry slug) or pmx (a path),
//! rig (default: the registry's), armature (its name; default `<Name>_arm`), at [x, y, z], yaw (degrees; 0 faces -Y), parent
//! (the object the model rides on), physics ("mk" or "none"), materials, shows.

use crate::parts::{Parts, model_of, text};
use anyhow::{Result, anyhow, bail};
use mk_base::pyjson::Repr;
use mk_ctx::rig::BoneMap;
use mk_ctx::{Ctx, Member, Report, Table};
use mk_scene::Object;
use serde_json::{Value, json};
use std::sync::Arc;

pub fn run(ctx: &mut Ctx, parts: &Parts) -> Result<Report> {
    ctx.sc.make_collection("Cast", None)?;
    let mut out = Report::new();
    for spec in ctx.entries("cast").cloned().collect::<Vec<_>>() {
        let name = text(&spec, "name", "cast")?;
        let who = format!("cast {}", name.repr());
        let physics = physics(&spec).map_err(|e| anyhow!("{who}: {e}"))?;
        shows(&spec).map_err(|e| anyhow!("{who}: {e}"))?;
        if let Some(up) = spec.get("parent").and_then(Value::as_str).filter(|u| !u.is_empty()) {
            ctx.sc.find::<Object>(up).ok_or_else(|| anyhow!("{who}: parent object {} not found", up.repr()))?;
        }
        let (pmx, rig) = model_of(ctx, &spec)?;
        let part = parts.take("cast", name)?;
        let made = ctx.sc.merge(part, None)?;
        let [root, arm, meshes, told] = made.returns["$tuple"].as_array().map_or(&[][..], Vec::as_slice) else {
            bail!("{who}: its part returned {}", made.returns);
        };
        let (root, arm) = (ctx.sc.returned::<Object>(root)?, ctx.sc.returned::<Object>(arm)?);
        let meshes = meshes.as_array().into_iter().flatten().map(|m| ctx.sc.returned::<Object>(m)).collect::<Result<Vec<_>>>()?;
        if told["bound_morphs"].as_u64().is_some_and(|n| n > 0) {
            // binding the sliders evaluates the scene: what was keyed since the last update stands as on this frame
            ctx.sc.update()?;
        }
        if let Some(made_from) = rig.as_ref().and_then(|r| r["source"]["sha1"].as_str().and(r["source"]["path"].as_str())) {
            if ctx.path(made_from) != pmx {
                ctx.log(format_args!("cast {name}: rig.json was made from {made_from}, the model is {}", pmx.display()));
            }
        }
        let armature = ctx.sc.name(arm).to_owned();
        let mut report = json!({
            "armature": armature,
            "meshes": meshes.len(),
            "physics": physics,
            "rig": rig.as_ref().is_some_and(|r| r.as_object().is_none_or(|r| !r.is_empty())),
            "textures_relinked": told["textures_relinked"],
            "textures_missing": told["textures_missing"],
            "textures_unread": told["textures_unread"],
            "bound_morphs": told["bound_morphs"],
        });
        if told["materials"].as_object().is_some_and(|m| !m.is_empty()) {
            report["materials"] = told["materials"].clone();
        }
        out.insert(name.into(), report);
        let bones = Arc::new(BoneMap::read(&ctx.sc, arm));
        let mut m = Member::new(name, spec.clone(), root, arm, meshes, bones);
        (m.rig, m.pmx) = (rig, Some(pmx));
        ctx.cast.insert(name, m);
        ctx.log(format_args!("cast {name} {armature}"));
    }
    Ok(out)
}

/// `physics`: "mk" (the default: the chains come from rig.json and `[sim.<name>]` solves them) or "none" (no secondary
/// motion at all).
fn physics(spec: &Table) -> Result<&str> {
    match spec.get("physics") {
        None => Ok("mk"),
        Some(Value::String(w)) if w == "mk" || w == "none" => Ok(w),
        Some(Value::String(w)) if w == "bullet" => {
            bail!("physics = 'bullet' was Blender's own simulation of the author's rigid bodies: use mk (rig.json's chains) or none")
        }
        Some(w) => bail!("physics = {}: one of mk, none", w.repr()),
    }
}

/// `shows`: the clip seconds the member renders in, [from, to) each; None without the key.
pub fn shows(spec: &Table) -> Result<Option<Vec<[f64; 2]>>> {
    let Some(v) = spec.get("shows") else { return Ok(None) };
    let spans = v.as_array().filter(|l| !l.is_empty() && l.iter().all(|s| s.as_array().is_some_and(|s| s.len() == 2)));
    let Some(spans) = spans else {
        bail!("shows = {}: a list of [from, to] clip seconds, e.g. shows = [[0.0, 9.5]]", v.repr());
    };
    let mut out = Vec::with_capacity(spans.len());
    for s in spans {
        match (s[0].as_f64(), s[1].as_f64()) {
            (Some(a), Some(b)) if a < b => out.push([a, b]),
            _ => bail!("shows: [{}, {}] is not [from, to] in clip seconds with from before to", s[0].repr(), s[1].repr()),
        }
    }
    out.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    Ok(Some(out))
}
