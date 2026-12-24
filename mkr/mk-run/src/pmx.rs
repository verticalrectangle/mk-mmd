//! An MMD model as a prop (docs/design.md: PMX props): its mesh and armature under the prop's root, its origin moved, its
//! card made from its geometry, its static rigid bodies turned into colliders. It keeps its armature when bones move parts
//! of it; else it is a still mesh.

use crate::propcard::{Body, Bone, Form, Shape, Source, bounds, make_card, moving_parts, origin_shift};
use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DMat4, DVec3};
use mk_base::np::py_round;
use mk_base::palette::Palette;
use mk_base::pyjson::Repr;
use mk_base::xf::{EulerOrder, Matrix3};
use mk_build::place::{Cut, layers_of_triangles};
use mk_kit::{Clock, Kit};
use mk_model::part::{Importer, Member, Model};
use mk_scene::part::{Lit, Part};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Metres an MMD unit.
const UNIT: f64 = 0.08;

/// A `[[prop]]` whose card is a model.
#[derive(Clone, Debug)]
pub struct Asked {
    pub name: String,
    pub file: PathBuf,
    /// Its size, before anything is measured.
    pub scale: f64,
    /// Where its origin goes: `floor_center`, `center` or `keep`.
    pub origin: String,
    pub extra: Value,
    pub clock: Clock,
}

pub fn make(of: &Asked, importer: &Importer) -> Result<Part> {
    let who = format!("prop {}", of.name.repr());
    let model = importer.unbound(&of.name, &of.file).map_err(|e| anyhow!("{who}: could not import {}: {e:#}", of.file.display()))?;
    let at = |i: u32| DVec3::from_array(model.mesh.positions[i as usize].map(f64::from)) * of.scale;
    let mut tris: Vec<[DVec3; 3]> = model.mesh.triangle_verts().map(|t| t.map(at)).collect();
    if tris.is_empty() {
        bail!("{who}: {} has no triangles", of.file.display());
    }
    let (lo, hi) = bounds(&tris)?;
    let shift = origin_shift(lo, hi, &of.origin).map_err(|e| anyhow!("{who}: {e}"))?;
    tris.iter_mut().flatten().for_each(|p| *p += shift);

    let carried = carried(&model);
    let bones: Vec<Bone> = model
        .rig
        .bones
        .iter()
        .map(|b| Bone { name: &b.name, parent: b.parent.as_deref(), verts: carried.iter().find(|c| c.0 == b.name).map_or(0, |c| c.1) })
        .collect();
    let place = |p: [f64; 3]| (DVec3::from_array(p) * of.scale + shift).to_array().map(|x| py_round(x, 4));
    let parts: Vec<Value> = moving_parts(&bones)
        .into_iter()
        .filter_map(|name| {
            let (b, n) = (model.rig.bones.iter().find(|b| b.name == name)?, bones.iter().find(|b| b.name == name)?.verts);
            Some(json!({"bone": name, "parent": b.parent, "head": place(b.head_local), "tail": place(b.tail_local), "vertices": n}))
        })
        .collect();
    let bodies: Vec<Body> = model.pmx.bodies.iter().map(|b| body(b, of.scale, shift)).collect();
    let arm = format!("{}_arm", of.name);
    let file = of.file.to_string_lossy();
    let card = Source {
        kind: "pmx",
        name: &of.name,
        source: &file,
        parts: &parts,
        armature: (!parts.is_empty()).then_some(&arm),
        front: "-Y",
        origin: &of.origin,
    };
    let (mut card, shapes) = make_card(&card, &tris, &bodies)?;

    let member = Member { name: of.name.clone(), armature: Some(arm.clone()), ..Member::default() };
    let import = model.part(&member);
    // the root and the colliders' boxes are a library part's
    let mut kit = Kit::for_prop(&of.name, of.clock, no_palette()?);
    card["colliders"] = shapes.iter().enumerate().map(|(i, s)| collider(&mut kit, &of.name, i, s)).collect();
    let mut names = model.materials.names.clone();
    names.sort();
    card["materials"] = names.into();
    for k in ["textures_missing", "textures_unread", "textures_relinked"] {
        if import.meta.report[k].as_array().is_some_and(|l| !l.is_empty()) {
            card["stats"][k] = import.meta.report[k].clone();
        }
    }
    card["stats"]["scale"] = of.scale.into();
    mk_kit::request::merge_extra(&mut card, &of.extra);
    let mut part = kit.finish(card)?;
    join(&mut part, import, &member, of, shift, !parts.is_empty());

    // as `place::local_bounds` and `local_layers` measure it: an object with a modifier by its box as well
    let all = model.mesh.positions.iter().map(|p| DVec3::from_array(p.map(f64::from)) * of.scale + shift);
    let (lo, hi) = all.fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), p| (lo.min(p), hi.max(p)));
    let corner = |i: usize| DVec3::from_array(std::array::from_fn(|k| if i >> k & 1 == 0 { lo[k] } else { hi[k] }));
    let corners: Vec<DVec3> = if parts.is_empty() { Vec::new() } else { (0..8).map(corner).collect() };
    let layers: Vec<[f64; 6]> = layers_of_triangles(&tris, &corners, &Cut::default())
        .iter()
        .map(|l| [l.z0, l.z1, l.lo.x, l.lo.y, l.hi.x, l.hi.y].map(|x| py_round(x, 5)))
        .collect();
    part.meta.measure = json!({"local_bounds": [lo.to_array(), hi.to_array()], "local_layers": layers});
    Ok(part)
}

/// A model keeps its own colours.
pub(crate) fn no_palette() -> Result<Palette> {
    mk_base::palette::of(&toml::Table::new())
}

/// How many vertices each bone moves most.
fn carried(model: &Model) -> Vec<(String, usize)> {
    let m = &model.mesh;
    let mut counts = vec![0; m.vertex_groups.len()];
    for v in m.deform_offsets.windows(2) {
        let (mut best, mut most) = (None, 1e-4);
        for i in v[0] as usize..v[1] as usize {
            let (g, w) = (m.deform_groups[i] as usize, m.deform_weights[i]);
            if w > most && !m.vertex_groups[g].starts_with("mmd_") {
                (best, most) = (Some(g), w);
            }
        }
        if let Some(g) = best {
            counts[g] += 1;
        }
    }
    m.vertex_groups.iter().cloned().zip(counts).collect()
}

/// A rigid body of the file in the prop's frame.
fn body(b: &mk_model::pmx::Body, scale: f64, shift: DVec3) -> Body {
    // the file is Y up and left-handed: its y and z change places, its turns their sense
    let up = |v: [f32; 3]| DVec3::new(v[0].into(), v[2].into(), v[1].into());
    let turn = -up(b.rot);
    let size = b.size.map(f64::from);
    let (form, half) = match b.shape {
        0 => (Form::Sphere, DVec3::splat(size[0])),
        1 => (Form::Box, up(b.size)),
        _ => (Form::Capsule, DVec3::new(size[0], size[0], size[1] / 2.0 + size[0])),
    };
    Body {
        form,
        fixed: b.mode == 0,
        center: up(b.pos) * UNIT * scale + shift,
        rot: DMat3::from_rotation_z(turn.z) * DMat3::from_rotation_x(turn.x) * DMat3::from_rotation_y(turn.y),
        half: half * UNIT * scale,
    }
}

/// A collider's entry in the card, and the hidden box one needs.
pub(crate) fn collider(kit: &mut Kit, name: &str, i: usize, s: &Shape) -> Value {
    let round = |v: DVec3| v.to_array().map(|x| py_round(x, 5));
    match *s {
        Shape::Sphere { c, r } => json!({"type": "sphere", "object": name, "c": round(c), "R": py_round(r, 5), "tag": name}),
        Shape::Capsule { a, b, r } => {
            json!({"type": "capsule", "object": name, "a": round(a), "b": round(b), "R": py_round(r, 5), "tag": name})
        }
        Shape::Box { center, rot, half } => {
            let object = format!("{name}_col{i}");
            let turn = Matrix3::from(rot).to_euler(EulerOrder::Xyz, None).angles.map(|a| f64::from(a).to_degrees());
            let o = kit.cuboid(&object, center.to_array(), (half * 2.0).to_array(), kit.root, turn, None);
            kit.as_collider(o);
            json!({"type": "box", "object": object, "rnd": 0.0, "tag": name})
        }
    }
}

/// The imported mesh, and its armature when parts of it move, put into the part under its root.
fn join(part: &mut Part, import: Part, member: &Member, of: &Asked, shift: DVec3, moves: bool) {
    let (arm, was_root) = (member.armature_name(), member.root_name());
    let (was_mesh, mesh) = (format!("{was_root}_mesh0"), format!("{}_mesh0", of.name));
    let world = DMat4::from_scale_rotation_translation(DVec3::splat(of.scale), glam::DQuat::IDENTITY, shift);
    let world = world.transpose().to_cols_array().map(|x| f64::from(x as f32));
    let gone = |n: &str| n == was_root || !moves && n == arm;
    let mut own = import.scene;
    // the armature before the mesh that hangs from it
    own.objects.sort_by_key(|o| o.name != arm);
    for mut o in own.objects.drain(..).filter(|o| !gone(&o.name)) {
        o.matrix_world = world;
        o.collections = vec!["Props".into()];
        if o.name == arm || !moves {
            o.parent = Some(of.name.clone());
            o.location = shift.to_array().map(|x| f64::from(x as f32));
            o.scale = [f64::from(of.scale as f32); 3];
        }
        if o.name != arm {
            o.name = mesh.clone();
            if !moves {
                o.modifiers.clear();
            }
        }
        // the props' own collection, which the root is in
        for c in part.scene.collections.iter_mut().filter(|c| !c.own) {
            c.collection.objects.push(o.name.clone());
        }
        part.scene.objects.push(o);
    }
    let s = &mut part.scene;
    if moves {
        s.armatures.append(&mut own.armatures);
    }
    s.meshes.append(&mut own.meshes);
    s.shape_keys.append(&mut own.shape_keys);
    s.materials.append(&mut own.materials);
    s.node_groups.append(&mut own.node_groups);
    part.meshes.extend(import.meshes.into_iter().map(|(n, m)| (if n == was_mesh { mesh.clone() } else { n }, m)));
    // its materials are its own, as a cast member's
    part.meta.materials_by_name = false;
    part.meta.material_ids = import.meta.material_ids;

    let boxes = part.lit.take().map(Arc::unwrap_or_clone).unwrap_or_default();
    let mut lit: Lit = import.lit.map(Arc::unwrap_or_clone).unwrap_or_default();
    for r in &mut lit.meshes {
        if r["name"] == was_mesh.as_str() {
            r["name"] = mesh.as_str().into();
            if !moves {
                (r["kind"], r["armature"]) = ("static".into(), Value::Null);
                if let Some(a) = r["geom"]["attributes"].as_object_mut() {
                    a.retain(|k, _| k != "joints" && k != "weights");
                }
            }
        }
    }
    lit.objects = std::mem::take(&mut lit.objects)
        .into_iter()
        .filter(|(n, _)| !gone(n))
        .map(|(n, r)| (if n == was_mesh { mesh.clone() } else { n }, r))
        .chain(boxes.objects)
        .collect();
    part.lit = Some(Arc::new(lit));

    for (kind, names) in import.meta.order {
        let names = names.into_iter().filter(|n| !gone(n)).map(|n| if n == was_mesh { mesh.clone() } else { n });
        match part.meta.order.iter_mut().find(|o| o.0 == kind) {
            Some(o) => o.1.extend(names),
            None => part.meta.order.push((kind, names.collect())),
        }
    }
    part.meta.images = import.meta.images;
}

/// Whether a card's file is a model.
pub fn is_model(p: &Path) -> bool {
    p.extension().is_some_and(|e| e.eq_ignore_ascii_case("pmx") || e.eq_ignore_ascii_case("pmd"))
}
