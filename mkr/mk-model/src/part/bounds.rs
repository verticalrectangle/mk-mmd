//! The boxes Blender keeps of the armature and of the mesh: of the bones where their constraints leave them, and of the
//! mesh those bones bend. A merge into a scene computes them there; the part's folder holds them.

use std::path::Path;

use anyhow::{Context, Result};
use glam::DVec3;
use mkr_rig::eval::Evaluator;
use mkr_rig::frame::Frame;
use mkr_rig::math::DMat4;
use mkr_rig::meshcache::Mesh;
use mkr_rig::scene::{Keys, Scene};
use mkr_rig::skin::SceneSkin;
use serde_json::{Value, json};

use mk_scene::part::Part;

/// Boxes by object name, eight corners each in the object's own space.
pub type Boxes = Vec<(String, [f32; 24])>;

/// The corners of a box in Blender's order.
fn corners(lo: DVec3, hi: DVec3) -> [DVec3; 8] {
    let c = |x: bool, y: bool, z: bool| DVec3::new(if x { hi.x } else { lo.x }, if y { hi.y } else { lo.y }, if z { hi.z } else { lo.z });
    [
        c(false, false, false),
        c(false, false, true),
        c(false, true, true),
        c(false, true, false),
        c(true, false, false),
        c(true, false, true),
        c(true, true, true),
        c(true, true, false),
    ]
}

fn flat(c: [DVec3; 8]) -> [f32; 24] {
    let mut o = [0.0; 24];
    for (o, v) in o.chunks_exact_mut(3).zip(c) {
        o.copy_from_slice(&v.to_array().map(|x| x as f32));
    }
    o
}

fn evaluated(scene: &Scene) -> Result<(Evaluator<'_>, Frame)> {
    let ev = Evaluator::new(scene, false)?;
    let mut frame = ev.new_frame();
    ev.eval(1.0, &mut frame)?;
    Ok((ev, frame))
}

/// The boxes of the part whose scene document is `doc` and whose meshes are dumped under `folder`.
pub fn boxes(part: &Part, doc: &Value, folder: &Path) -> Result<Boxes> {
    // the empty scene a build starts from, with the part in it
    let mut whole: Value = serde_json::from_str(include_str!("../../../mk-scene/data/start.json"))?;
    for k in ["objects", "armatures", "meshes", "shape_keys", "anim", "materials", "fcurves", "arrays"] {
        whole[k] = doc[k].clone();
    }
    whole["file"] = json!("");
    for o in whole["objects"].as_array_mut().into_iter().flatten() {
        o["collections"] = json!([]);
        // a warp of the UVs moves no vertex
        if let Some(m) = o["modifiers"].as_array_mut() {
            m.retain(|m| m["type"] == "ARMATURE");
        }
    }
    let scene = Scene::from_json(folder, &serde_json::to_vec(&whole)?, Keys::default())?;
    // chains the evaluator does not solve (two ending on one bone) leave the bones where they rest
    let (rest, posed);
    let (ev, frame) = match evaluated(&scene) {
        Ok(x) => {
            posed = x;
            (&posed.0, &posed.1)
        }
        Err(_) => {
            for o in whole["objects"].as_array_mut().into_iter().flatten() {
                for b in o.pointer_mut("/pose/bones").and_then(Value::as_array_mut).into_iter().flatten() {
                    b["constraints"] = json!([]);
                }
            }
            rest = Scene::from_json(folder, &serde_json::to_vec(&whole)?, Keys::default())?;
            posed = evaluated(&rest)?;
            (&posed.0, &posed.1)
        }
    };
    let mut out = Vec::new();
    for (slot, &ob) in ev.layout().armatures.iter().enumerate() {
        let o = &scene.objects[ob];
        let a = scene.armature(o.data.as_deref().unwrap_or_default())?;
        let world = frame.matrix_world[ob];
        // a bone is drawn when it is in no collection or in one that is shown
        let shown = |b: &str| {
            let mut mine = a.collections.iter().filter(|c| c.bones.iter().any(|n| n == b)).peekable();
            mine.peek().is_none() || mine.any(|c| c.is_visible_effectively)
        };
        let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
        for (b, pose) in a.bones.iter().zip(&frame.bones[slot]).filter(|(b, _)| !b.hide && shown(&b.name)) {
            for p in [DVec3::ZERO, DVec3::Y * b.length] {
                let p = (world * *pose).transform_point3(p);
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }
        if o.name != super::morphs::DUMMY {
            let back: DMat4 = world.inverse();
            out.push((o.name.clone(), flat(corners(lo, hi).map(|c| back.transform_point3(c)))));
        }
    }
    for (i, (name, m)) in part.meshes.iter().enumerate().filter(|(_, m)| !m.1.positions.is_empty()) {
        let dump = Mesh::read(folder.join(format!("meshes/{i:03}")))?;
        let skin = SceneSkin::new(&scene, ev.layout(), name, &dump).with_context(|| format!("{name} ({} vertices)", m.positions.len()))?;
        let (mut work, mut bent) = (skin.skin.work(), skin.skin.evaluated_local());
        skin.deform_frame(frame, &mut work, &mut bent)?;
        let mut b = [0.0; 24];
        b.copy_from_slice(bent.bound_box.as_flattened());
        out.push((name.clone(), b));
    }
    Ok(out)
}
