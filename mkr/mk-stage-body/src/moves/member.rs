//! A member's body as her moves read it: her landmarks at rest, what her hands stay off, which wink shuts which eye.

use crate::pose::hand_rest;
use anyhow::{Result, anyhow};
use glam::DMat4;
use mk_base::pyjson::Repr;
use mk_base::xf::{Matrix4, Vector3};
use mk_base::families::HAIR_FAMILIES;
use mk_build::moves::Marks;
use mk_build::moves::body::{self, Body, RestLimb, Skinned};
use mk_ctx::keys::shape_keys;
use mk_ctx::rig::{BoneMap, bone, palm_normal, resolve_bone, rest_rot};
use mk_ctx::{Clearance, Ctx, Side, Sides};
use mk_scene::{MeshData, ObjectId, Scene};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::sync::Arc;

/// Chains that make way for a hand when the sim moves them, beside the hair's families.
const YIELD: [&str; 4] = ["ears", "tail", "skirt", "ribbon"];

/// The bone the moved hands ride: the chest, or `upper_body` on a rig without one.
pub fn chest_of(bones: &BoneMap) -> &'static str {
    if bones.has("upper_body2") { "upper_body2" } else { "upper_body" }
}

pub(super) struct Read {
    pub marks: Marks,
    /// Her body with, and without, the skirt the sim moves.
    pub clear: Clearance,
    pub cloth: Clearance,
    pub winks: Option<Sides<String>>,
}

/// One of her meshes: its vertices in the pose they have now, and its matrix from there to her own frame.
struct Part {
    rest: Arc<MeshData>,
    now: Vec<[f32; 3]>,
    world: DMat4,
}

fn skinned<'a>(p: &'a Part, at: &'a [[f32; 3]]) -> Skinned<'a> {
    let g = &p.rest;
    Skinned {
        at,
        corners: &g.corner_verts,
        faces: &g.face_offsets,
        groups: &g.vertex_groups,
        deform: &g.deform_offsets,
        deform_groups: &g.deform_groups,
        deform_weights: &g.deform_weights,
        world: p.world,
    }
}

pub(super) fn read(ctx: &mut Ctx, name: &str) -> Result<Read> {
    let m = ctx.cast.get(name).expect("a member").clone();
    let own = ctx.sc.world(m.root)?.inverted().ok_or_else(|| anyhow!("{name}: her root is flat"))?;
    let mut parts = Vec::with_capacity(m.meshes.len());
    for &o in &m.meshes {
        let world = exact_product(&own, &ctx.sc.world(o)?);
        parts.push(Part { rest: ctx.sc.geometry(o)?, now: ctx.sc.mesh(o, None)?.vertices, world });
    }
    let marks = marks_of(ctx, name, &own, &parts)?;

    let bones: HashSet<&str> = ctx.sc[ctx.sc.armature_of(m.arm)?].bones.iter().map(|b| b.name.as_str()).collect();
    let is_bone = |b: &str| bones.contains(b);
    let arms: HashSet<&str> = m.bones.iter().filter(|(sem, _)| body::is_arm(sem)).map(|(_, b)| b).collect();
    let moved = simulated(ctx, name);
    let chains = m.rig.as_ref().and_then(|r| r.get("chains")?.as_array()).map_or(&[][..], Vec::as_slice);
    let soft = |but: &str| -> HashSet<&str> {
        let gives = |f: &str| f != but && (HAIR_FAMILIES.contains(&f) || YIELD.contains(&f)) && moved.iter().any(|m| m == f);
        let of = chains.iter().filter(|c| c["family"].as_str().is_some_and(gives));
        of.filter_map(|c| c["bones"].as_array()).flatten().filter_map(Value::as_str).collect()
    };
    let now: Vec<Skinned> = parts.iter().map(|p| skinned(p, &p.now)).collect();
    let off = |soft: &HashSet<&str>| -> Result<Clearance> {
        Ok(match Body::new(&now, &is_bone, &arms, soft)? {
            Some(b) => Arc::new(move |p| b.clear(p)),
            None => Arc::new(|_| f64::INFINITY),
        })
    };
    let (yields, rigid) = (soft(""), soft("skirt"));
    let clear = off(&yields)?;
    let cloth = if rigid == yields { clear.clone() } else { off(&rigid)? };
    Ok(Read { marks, clear, cloth, winks: winks(&ctx.sc, &m.meshes, &m.rig, &parts) })
}

/// The product of two stored matrices in 64 bits.
fn exact_product(a: &Matrix4, b: &Matrix4) -> DMat4 {
    DMat4::from(*a) * DMat4::from(*b)
}

/// The chain families the sim moves for a member: those of `[sim.<cast>] families` (by default the hair's, ears and tail)
/// her rig has; none without a table, or with `physics = "none"`.
fn simulated(ctx: &Ctx, name: &str) -> Vec<String> {
    let Some(spec) = ctx.section("sim", name).filter(|s| !s.is_empty()) else { return Vec::new() };
    let m = ctx.cast.get(name).expect("a member");
    let Some(rig) = m.rig.as_ref().filter(|_| m.spec.get("physics").is_none_or(|p| p != "none")) else { return Vec::new() };
    let told = spec.get("families").and_then(Value::as_array).filter(|f| !f.is_empty());
    let wanted: Vec<&str> = match told {
        Some(f) => f.iter().filter_map(Value::as_str).collect(),
        None => HAIR_FAMILIES.into_iter().chain(["ears", "tail"]).collect(),
    };
    let have = |f: &str| rig["chains"].as_array().is_some_and(|c| c.iter().any(|c| c["family"] == f));
    wanted.into_iter().filter(|f| have(f)).map(str::to_owned).collect()
}

/// The landmarks of a member in her own frame from her rest pose.
pub fn marks(ctx: &mut Ctx, name: &str) -> Result<Marks> {
    let m = ctx.cast.get(name).ok_or_else(|| anyhow!("no cast member {}", name.repr()))?;
    let (root, meshes) = (m.root, m.meshes.clone());
    let own = ctx.sc.world(root)?.inverted().ok_or_else(|| anyhow!("{name}: her root is flat"))?;
    let mut parts = Vec::with_capacity(meshes.len());
    for o in meshes {
        let world = exact_product(&own, &ctx.sc.world(o)?);
        parts.push(Part { rest: ctx.sc.geometry(o)?, now: Vec::new(), world });
    }
    marks_of(ctx, name, &own, &parts)
}

fn marks_of(ctx: &mut Ctx, name: &str, own: &Matrix4, parts: &[Part]) -> Result<Marks> {
    let m = ctx.cast.get(name).expect("a member").clone();
    let world = ctx.sc.world(m.arm)?;
    let mut table = {
        let sc = &ctx.sc;
        let at = |sem: &str, tail: bool| {
            let b = resolve_bone(sc, m.arm, &m.bones, sem).ok()?;
            let b = bone(sc, m.arm, &b).ok()?;
            Some(*own * (world * Vector3::from(if tail { b.tail_local } else { b.head_local })))
        };
        body::landmarks(&body::Bones { head: &|b| at(b, false), tail: &|b| at(b, true) }).map_err(|e| anyhow!("{name}: {e}"))?
    };
    let eye = |s: Side| resolve_bone(&ctx.sc, m.arm, &m.bones, &s.of("eye")).ok();
    if let Some((l, r)) = eye(Side::L).zip(eye(Side::R)) {
        let bones: HashSet<&str> = ctx.sc[ctx.sc.armature_of(m.arm)?].bones.iter().map(|b| b.name.as_str()).collect();
        let skins: Vec<Skinned> = parts.iter().map(|p| skinned(p, &p.rest.positions)).collect();
        if let Some(p) = body::pupil(&skins, &|b| bones.contains(b), [&l, &r]) {
            table.insert("pupil".into(), json!(p));
        }
    }
    if let Some(r) = arm_rest(ctx, name, own)? {
        table.insert("arm_rest".into(), r);
    }
    let mut marks = Marks::read(&table)?;
    let mut hands = Vec::with_capacity(2);
    for side in Side::BOTH {
        let Some(wrist) = m.bones.get(&side.of("wrist")).map(str::to_owned) else { break };
        let Some(hand) = hand_rest(ctx, name, side)? else { break };
        let at = world * Vector3::from(bone(&ctx.sc, m.arm, &wrist)?.head_local);
        let way = rest_rot(&mut ctx.sc, m.arm, &wrist)? * Vector3::new(0.0, 1.0, 0.0);
        hands.push((hand, at.into(), way.into()));
    }
    if let Ok(both) = <[_; 2]>::try_from(hands) {
        marks.fingers = body::hand_frame(&both);
    }
    Ok(marks)
}

/// The landmark `arm_rest`; None for a rig without the bones.
pub(crate) fn arm_rest(ctx: &mut Ctx, name: &str, own: &Matrix4) -> Result<Option<Value>> {
    let m = ctx.cast.get(name).expect("a member");
    let sc = &mut ctx.sc;
    let need = ["arm", "elbow", "wrist", "index1", "little1"];
    if need.iter().any(|k| Side::BOTH.iter().any(|s| !m.bones.has(&s.of(k)))) {
        return Ok(None);
    }
    let mut arms = Vec::with_capacity(2);
    for side in Side::BOTH {
        let head = |k: &str| Ok::<_, anyhow::Error>(Vector3::from(bone(sc, m.arm, m.bones.side(k, side)?)?.head_local));
        let (shoulder, elbow, wrist) = (head("arm")?, head("elbow")?, head("wrist")?);
        let dir = rest_rot(sc, m.arm, m.bones.side("wrist", side)?)? * Vector3::new(0.0, 1.0, 0.0);
        arms.push(RestLimb { shoulder, elbow, wrist, dir, palm: palm_normal(sc, m, side)? });
    }
    let world = sc.world(m.arm)?;
    Ok(body::arm_rest(&[arms[0], arms[1]], &(*own * world).to_3x3(), &world.to_3x3()))
}

/// The semantic winks that shut her left eye and her right, read off where each moves her meshes.
fn winks(sc: &Scene, meshes: &[ObjectId], rig: &Option<Arc<Value>>, parts: &[Part]) -> Option<Sides<String>> {
    let side = |sem: &str| {
        let name = rig.as_ref().and_then(|r| r.get("morphs")?.get(sem)?.as_str()).unwrap_or(sem);
        let shapes = meshes.iter().zip(parts).filter_map(|(&o, p)| {
            let k = &sc[shape_keys(sc, o)?];
            let base = k.blocks.iter().find(|b| b.name == name)?.relative_key.as_deref().filter(|r| *r != name)?;
            Some((p.rest.shape_key(base)?, p.rest.shape_key(name)?, p.world))
        });
        body::morph_side(shapes)
    };
    let [l, r] = body::wink_sides(side("wink_l"), side("wink_r"))?;
    Some(Sides([l.to_owned(), r.to_owned()]))
}
