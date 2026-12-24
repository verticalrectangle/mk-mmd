//! Whether a camera change can be made on the built scene instead of a whole build (docs/design.md: Building): the
//! cameras a stage after shots changed, and what else in the finished scene reads a shot camera, any of which makes a
//! camera change a full build: an object that rides one or points at one, a driver or a node that reads one, a layer's
//! point whose expression may read one, a light aimed at one, rings, letters round where one sees a point. The change itself is
//! [`crate::shots::replay`]; a look's is [`crate::shots::relook`].

use anyhow::Result;
use mk_base::expr::Expr;
use mk_ctx::{CameraFacts, Ctx, camera};
use mk_film::cut::{CutPlan, Item};
use mk_scene::{Bag, Data, Material, Object, Scene, Val};
use rayon::prelude::*;
use serde_json::Value;
use std::collections::{BTreeSet, HashSet};

fn names_one(v: &Val, names: &HashSet<&str>) -> bool {
    match v {
        Val::Id(r) => names.contains(r.name.as_str()),
        Val::Str(s) => names.contains(&**s),
        Val::List(l) => l.iter().any(|v| names_one(v, names)),
        Val::Map(m) => bag_names_one(m, names),
        _ => false,
    }
}

fn bag_names_one(b: &Bag, names: &HashSet<&str>) -> bool {
    b.iter().any(|(_, v)| names_one(v, names))
}

/// A node tree's record that names a camera or reads the active one.
fn tree_reads(v: &Value, names: &HashSet<&str>) -> bool {
    match v {
        Value::String(s) => names.contains(s.as_str()) || s == "GeometryNodeInputActiveCamera",
        Value::Array(l) => l.iter().any(|v| tree_reads(v, names)),
        Value::Object(t) => t.values().any(|v| tree_reads(v, names)),
        _ => false,
    }
}

/// What in the scene reads one of `cams` (the cameras and their data), besides the cameras themselves: lines saying so.
fn readers(sc: &Scene, cams: &HashSet<&str>, data: &HashSet<&str>) -> Vec<String> {
    let both: HashSet<&str> = cams.union(data).copied().collect();
    let mut found = Vec::new();
    let mut groups = BTreeSet::new();
    for id in sc.made::<Object>() {
        let o = &sc[id];
        if cams.contains(o.name.as_str()) {
            continue;
        }
        if let Some(p) = o.parent.as_deref().filter(|p| cams.contains(p)) {
            found.push(format!("{} rides {p}", o.name));
        }
        let on_bones = o.pose.iter().flat_map(|p| &p.bones).flat_map(|b| &b.constraints);
        for c in o.constraints.iter().chain(on_bones) {
            if c.target.as_deref().is_some_and(|t| cams.contains(t)) || bag_names_one(&c.props.0, cams) {
                found.push(format!("{}: {} points at a shot camera", o.name, c.name));
            }
        }
        for m in &o.modifiers {
            if bag_names_one(&m.props.0, cams) {
                found.push(format!("{}: {} points at a shot camera", o.name, m.name));
            }
            if m.kind == "NODES" {
                if bag_names_one(&m.custom.0, &both) {
                    found.push(format!("{}: {} takes a shot camera", o.name, m.name));
                }
                groups.extend(m.props.0.get("node_group").and_then(Val::as_id).map(|r| r.name.clone()));
            }
        }
    }
    for a in sc.anims() {
        let reads = |d: &mk_scene::Driver| {
            let target = |t: &mk_scene::DriverTarget| t.data_path.contains("camera") || t.id.as_ref().is_some_and(|i| both.contains(i.name.as_str()));
            d.expression.contains("camera") || d.variables.iter().flat_map(|v| &v.targets).any(target)
        };
        found.extend(a.drivers.iter().filter(|d| reads(d)).map(|_| format!("a driver of {} reads a camera", a.owner.name)));
    }
    found.extend(groups.iter().filter(|g| sc.node_group(g).is_some_and(|r| tree_reads(r, &both))).map(|g| format!("node group {g} reads a camera")));
    let materials: Vec<String> = sc
        .made::<Material>()
        .into_par_iter()
        .filter(|&m| sc.lit(m).is_some_and(|r| tree_reads(r, &both)))
        .map(|m| format!("material {}'s tree reads a camera", sc.name(m)))
        .collect();
    found.extend(materials);
    found
}

/// On the finished scene (the save stage), after [`camera::watch`] at the end of the shots stage: into
/// `ctx.camera_facts`.
pub fn facts(ctx: &mut Ctx) -> Result<()> {
    if ctx.camera_states.is_empty() {
        return Ok(());
    }
    let cams = camera::cameras(&ctx.sc);
    let data: Vec<String> = cams
        .iter()
        .filter_map(|c| match ctx.sc.data(c.1)? {
            Data::Camera(d) => Some(ctx.sc.name(d).to_owned()),
            _ => None,
        })
        .collect();
    let mut refused = Vec::new();
    if ctx.camera_aimed {
        refused.push("a target names the camera (a light's look)".to_owned());
    }
    let (names, data): (HashSet<&str>, HashSet<&str>) = (cams.iter().map(|c| c.0.as_str()).collect(), data.iter().map(String::as_str).collect());
    refused.extend(readers(&ctx.sc, &names, &data));
    let points = CutPlan::of(&ctx.project.data, ctx.fps, ctx.frame0, &ctx.palette).and_then(|p| p.demands(None));
    let both: Vec<&str> = names.union(&data).copied().collect();
    let free = |i: &Item| match i {
        Item::Point { expr, .. } => Expr::parse(expr, "<mk point>").is_ok_and(|e| e.camera_free(&both)),
        _ => true,
    };
    if points.is_ok_and(|l| !l.items.iter().all(free)) {
        refused.push("a layer's point may read a camera".to_owned());
    }
    let rings = ctx.sc.info().custom.0.get("mk_rings").and_then(Val::as_str).and_then(|s| serde_json::from_str::<Value>(s).ok());
    if rings.is_some_and(|r| r["rings"].as_array().is_some_and(|l| !l.is_empty())) {
        refused.push("rings".to_owned());
    }
    if ctx.camera_placed {
        refused.push("letters round a point of the scene as the camera sees it".to_owned());
    }
    let mut touched = camera::touched(ctx);
    touched.sort_unstable();
    ctx.camera_facts = Some(CameraFacts { refused, touched });
    Ok(())
}
