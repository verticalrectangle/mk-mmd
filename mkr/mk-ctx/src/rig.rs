//! Reading a member's armature: bones by what they are, rest and posed places, her meshes, what holds her morphs; and
//! hanging an object on a bone (`scene` and the pose stage's helpers other stages use).

use crate::keys::shape_keys;
use crate::member::{Member, Side};
use anyhow::{Result, anyhow};
use mk_base::bonemap;
use mk_base::pyjson::Repr;
use mk_base::xf::{Matrix3, Matrix4, Vector3};
use mk_build::pose_math::armtwist;
use mk_scene::{Bone, ObjectId, Request, Sample, Scene, Then, Val};

/// Semantic bone name (`wrist.R`, `head`) -> the armature's bone name, in the bone map's own order.
#[derive(Clone, Debug, Default)]
pub struct BoneMap(Vec<(String, String)>);

impl BoneMap {
    /// Of an armature object's bones.
    pub fn read(sc: &Scene, arm: ObjectId) -> BoneMap {
        let pose = sc[arm].pose.as_ref().map_or(&[][..], |p| &p.bones);
        BoneMap(bonemap::build_map(pose.iter().map(|b| (b.name.as_str(), pmx_name(b)))))
    }

    pub fn get(&self, semantic: &str) -> Option<&str> {
        self.0.iter().find(|e| e.0 == semantic).map(|e| e.1.as_str())
    }

    pub fn has(&self, semantic: &str) -> bool {
        self.get(semantic).is_some()
    }

    /// Every (semantic name, bone).
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = (&str, &str)> + ExactSizeIterator {
        self.0.iter().map(|e| (e.0.as_str(), e.1.as_str()))
    }

    /// The bone, or an error naming what the model lacks.
    pub fn need(&self, semantic: &str) -> Result<&str> {
        self.get(semantic).ok_or_else(|| anyhow!("{}", semantic.repr()))
    }

    /// `stem.L` or `stem.R`.
    pub fn side(&self, stem: &str, side: Side) -> Result<&str> {
        self.need(&side.of(stem))
    }
}

/// A pose bone's PMX name (`name_j`), empty when it has none.
pub fn pmx_name(b: &mk_scene::PoseBone) -> &str {
    match b.mmd_bone.as_ref().and_then(|p| p.0.get("name_j")) {
        Some(Val::Str(s)) => s,
        _ => "",
    }
}

/// The name of an armature's bone from its own name, a semantic one (`wrist.R`) or a PMX one (右手首).
pub fn resolve_bone(sc: &Scene, arm: ObjectId, map: &BoneMap, name: &str) -> Result<String> {
    let pose = sc[arm].pose.as_ref().map_or(&[][..], |p| &p.bones);
    if pose.iter().any(|b| b.name == name) {
        return Ok(name.to_owned());
    }
    if let Some(b) = map.get(name) {
        return Ok(b.to_owned());
    }
    let want = bonemap::norm(name);
    let hit = pose.iter().find(|b| bonemap::norm(pmx_name(b)) == want);
    hit.map(|b| b.name.clone())
        .ok_or_else(|| anyhow!("bone {} not in {}; list them with `mk q --list bones`", name.repr(), sc[arm].name))
}

/// A bone at rest.
pub fn bone<'a>(sc: &'a Scene, arm: ObjectId, name: &str) -> Result<&'a Bone> {
    let data = &sc[sc.armature_of(arm)?];
    data.bones.iter().find(|b| b.name == name).ok_or_else(|| anyhow!("bone {} not in {}", name.repr(), sc[arm].name))
}

/// A bone's rest matrix in the armature's space.
pub fn rest(sc: &Scene, arm: ObjectId, name: &str) -> Result<Matrix4> {
    let m = &bone(sc, arm, name)?.matrix_local;
    Ok(Matrix4::from(std::array::from_fn(|i| std::array::from_fn(|j| m[4 * i + j]))))
}

/// Where a bone's head is at rest, in the world.
pub fn world_head(sc: &mut Scene, arm: ObjectId, name: &str) -> Result<Vector3> {
    let head = bone(sc, arm, name)?.head_local;
    Ok(sc.world(arm)? * Vector3::from(head))
}

/// Everything under an object, each child before its own children.
pub fn children_recursive(sc: &mut Scene, ob: ObjectId) -> Vec<ObjectId> {
    let mut out = sc.children(ob);
    let mut i = 0;
    while i < out.len() {
        let more = sc.children(out[i]);
        out.extend(more);
        i += 1;
    }
    out
}

/// The mesh objects an armature deforms, of those under its model's root (or the armature itself).
pub fn model_meshes(sc: &mut Scene, arm: ObjectId) -> Vec<ObjectId> {
    let top = sc.parent(arm).unwrap_or(arm);
    let name = sc[arm].name.clone();
    let mut all = children_recursive(sc, top);
    all.retain(|&o| {
        let o = &sc[o];
        o.kind == "MESH" && o.modifiers.iter().any(|m| m.kind == "ARMATURE" && deformed_by(m, &name))
    });
    all
}

/// The objects whose shape keys hold a model's morphs: the root's placeholder when the morph sliders are bound (every
/// morph, group, bone and material ones too, is a shape key there and drives the model), else the model's meshes.
pub fn morph_holders(sc: &mut Scene, arm: ObjectId) -> Vec<ObjectId> {
    let top = sc.parent(arm).unwrap_or(arm);
    let kids = sc.children(top);
    let bound = kids.into_iter().find(|&o| sc[o].kind == "MESH" && placeholder(&sc[o]));
    match bound {
        Some(o) if shape_keys(sc, o).is_some_and(|k| sc[k].blocks.first().is_some_and(|b| !b.mute)) => vec![o],
        _ => model_meshes(sc, arm),
    }
}

fn placeholder(o: &mk_scene::Object) -> bool {
    // a recorded model has it as the add-on's property, one made here as a custom one
    let says = |v: Option<&Val>| matches!(v, Some(Val::Str(s)) if s.as_ref() == "PLACEHOLDER");
    says(o.props.0.get("mmd_type")) || says(o.custom.0.get("mmd_type"))
}

fn deformed_by(m: &mk_scene::Modifier, arm: &str) -> bool {
    matches!(m.props.0.get("object"), Some(Val::Id(id)) if id.name == arm)
}

/// The world and the asked bones of an armature on one frame, the scene left where it was: the settled base pose, read
/// before anything later keys over it. `worlds`: other objects' world matrices with them.
pub fn settled(sc: &mut Scene, arm: ObjectId, bones: &[&str], frame: i64, worlds: &[ObjectId]) -> Result<Sample> {
    let mut req = Request::new();
    req.world(arm).bones(arm, bones, true, true, false);
    for &o in worlds {
        req.world(o);
    }
    sc.sample_as(&req, &[frame as f64], Then::Back, false)
}

/// The world head of a bone where the settled base pose has it on `frame`.
pub fn settled_head(sc: &mut Scene, arm: ObjectId, name: &str, frame: i64) -> Result<Vector3> {
    let got = settled(sc, arm, &[name], frame, &[])?;
    Ok(got.matrix_world(arm)?[0] * Vector3::from(got.bones(arm)?.head[0]))
}

/// The model's axes at rest in the world: her left, her back, up.
pub fn axes(sc: &mut Scene, m: &Member) -> Result<[Vector3; 3]> {
    let r = sc.world(m.arm)?.to_3x3().normalized();
    Ok([r * Vector3::new(1.0, 0.0, 0.0), r * Vector3::new(0.0, 1.0, 0.0), Vector3::new(0.0, 0.0, 1.0)])
}

/// A hand's palm normal at rest in the world: the palms face down in the armature's own frame, whatever way the body
/// lies.
pub fn palm_normal(sc: &mut Scene, m: &Member, side: Side) -> Result<Vector3> {
    let wrist = world_head(sc, m.arm, m.bones.side("wrist", side)?)?;
    let index = world_head(sc, m.arm, m.bones.side("index1", side)?)?;
    let little = world_head(sc, m.arm, m.bones.side("little1", side)?)?;
    let n = (index - wrist).cross(little - wrist).normalized();
    let up = sc.world(m.arm)?.to_3x3() * Vector3::new(0.0, 0.0, 1.0);
    Ok(armtwist::palm_down(n.into(), up.into()).into())
}

/// Hang an object on a bone, `rel` its matrix in the bone's HEAD frame (a bone's children stand in its tail's).
pub fn attach_to_bone(sc: &mut Scene, ob: ObjectId, arm: ObjectId, name: &str, rel: &Matrix4) -> Result<()> {
    let length = bone(sc, arm, name)?.length;
    sc.set_parent_bone(ob, arm, name)?;
    sc.edit(ob).matrix_parent_inverse = std::array::from_fn(|i| if i % 5 == 0 { 1.0 } else { 0.0 });
    sc.set_basis(ob, &(Matrix4::from_translation([0.0, -length, 0.0].into()) * *rel))
}

/// A bone's rest rotation in the world.
pub fn rest_rot(sc: &mut Scene, arm: ObjectId, name: &str) -> Result<Matrix3> {
    let r = rest(sc, arm, name)?.to_3x3();
    Ok((sc.world(arm)?.to_3x3() * r).normalized())
}
