//! A mesh as Blender's evaluation gives it on a frame, without Blender: `object.evaluated_get(depsgraph).to_mesh()`
//! of a mesh with relative shape keys and Armature modifiers, its world positions and its `bound_box`; and a BVH over
//! a deformed mesh's polygons ([`bvh`]: `mathutils.bvhtree.BVHTree.FromPolygons`' `find_nearest` and `ray_cast`).
//!
//! Built once per mesh object ([`Skin::new`] from the mesh dump, `meshcache::Mesh`, and the settings, [`Spec`]:
//! by hand or [`Spec::from_scene`]); a frame ([`Skin::deform`]) allocates nothing, and frames run in parallel
//! ([`SceneSkin::deform_frames`]). Corner normals of the result are `meshcache::Normals::corner_normals` on
//! [`Evaluated::positions`].
//!
//! # What Blender computes (from its numbers, tests/blender/skin_cases.py), bit for bit
//!
//! Everything in 32-bit floats in Blender's order (the inputs are Blender's stored 32-bit numbers; `bone`'s
//! [`inverse_f32`], [`mul_f32`] (a product's four terms summed in pairs) and [`point_f32`] (`((c₀x + c₁y) + c₂z) +
//! c₃`)).
//!
//! **Shape keys** (relative): the reference key's own vertex data (not the mesh's vertices, which may differ), then
//! for every other block that is not muted and whose value is not 0, in block order, `p + d · v` (`d = block −
//! its relative_key's block`, `v` its value), `p + d · (w · v)` with the block's vertex group weight `w` (0 off the
//! group). A block relative to itself adds nothing. With `show_only_shape_key`: the active block alone at full
//! strength, relative to the REFERENCE key whatever its `relative_key` (`reference + (active − reference) · w`), its
//! value ignored; the reference key itself when the active block is the reference or muted.
//!
//! **Armature modifier**: `post = inverse(object.matrix_world) · armature.matrix_world`, `pre = inverse(post)` (so
//! the space round trip moves a vertex the bones do not); each used bone's `D = pose matrix · inverse(matrix_local)`
//! (`matrix_local` itself for the pose matrix under `pose_position` `REST`). A vertex the modifier's own
//! `vertex_group` weighs 0 (`1 − weight` with `invert_vertex_group`; 0 off the group) is left untouched. Otherwise
//! `x = pre · p`; its vertex group entries, in the mesh's stored order, that name a bone with `use_deform` and weigh
//! more than 0 (a group naming no bone or a bone that does not deform is passed over) are summed as `a += (D x − x) ·
//! w`, `c += w`; when `c > 1e-4` (the cases hold sums of 7e-5 and 1.3e-4) `y = a · (m / c) + x` (`m` the modifier
//! group's weight, 1 without), else `y = x`; `p = post · y`. Modifiers apply in stack order, each on the last's
//! result; one hidden in the viewport (`show_viewport` false) or without an armature object does nothing.
//!
//! **`bound_box`**: the evaluated vertices' axis-aligned bounds in object space, Blender's 8 corners
//! `(x₀y₀z₀, x₀y₀z₁, x₀y₁z₁, x₀y₁z₀, x₁y₀z₀, x₁y₀z₁, x₁y₁z₁, x₁y₁z₀)`.
//!
//! Measured: every vertex of the cases and of the bench's 36 bending meshes on 8 frames bit for bit Blender's.
//!
//! `Err` (not implemented): absolute shape keys (`use_relative` false); bone envelopes (`use_bone_envelopes`);
//! `use_multi_modifier`; preserve volume (`use_deform_preserve_volume`: dual quaternions, not at Blender's bits); a
//! deforming bone with B-Bone segments that a vertex weighs; any other modifier shown in the viewport; a vertex group
//! named by a block or a modifier that the mesh lacks; shape key blocks that are not the mesh dump's.

pub mod bound;
pub mod bvh;

use anyhow::{Context, Result, anyhow, ensure};
use rayon::prelude::*;

use glam::{Mat4, Vec3};

use crate::bone::{inverse_f32, mul_f32, point_f32};
use crate::frame::{Frame, Layout};
use crate::math::{DMat4, DVec3, mat4_rows};
use crate::meshcache::Mesh;
use crate::scene::{Generic, Scene};

/// A vertex whose deforming weights sum to this or less is not moved by the bones.
pub const CONTRIB_MIN: f32 = 1e-4;

// ======================================================================================================== settings

/// A shape key block's settings (its vertex data is the mesh dump's).
#[derive(Debug, Clone)]
pub struct KeyBlockSpec {
    pub name: String,
    pub relative_key: String,
    pub mute: bool,
    /// Empty for none.
    pub vertex_group: String,
}

#[derive(Debug, Clone)]
pub struct KeysSpec {
    pub use_relative: bool,
    pub reference_key: String,
    pub blocks: Vec<KeyBlockSpec>,
}

#[derive(Debug, Clone)]
pub struct BoneSpec {
    pub name: String,
    pub use_deform: bool,
    pub bbone_segments: i32,
    /// Armature space.
    pub matrix_local: DMat4,
}

/// An armature object a modifier deforms by: its data's bones, in the order of the pose matrices it is given.
#[derive(Debug, Clone)]
pub struct ArmatureSpec {
    pub object: String,
    /// `pose_position` `REST`.
    pub rest_position: bool,
    pub bones: Vec<BoneSpec>,
}

#[derive(Debug, Clone)]
pub struct ModifierSpec {
    pub name: String,
    /// Blender's `type`.
    pub kind: String,
    pub show_viewport: bool,
    /// An Armature modifier's object.
    pub object: Option<String>,
    pub use_vertex_groups: bool,
    pub use_bone_envelopes: bool,
    pub use_deform_preserve_volume: bool,
    pub use_multi_modifier: bool,
    /// Empty for none.
    pub vertex_group: String,
    pub invert_vertex_group: bool,
}

/// What a mesh object's evaluation takes besides its mesh dump.
#[derive(Debug, Clone)]
pub struct Spec {
    pub object: String,
    pub keys: Option<KeysSpec>,
    pub show_only_shape_key: bool,
    pub active_shape_key_index: usize,
    /// In stack order.
    pub modifiers: Vec<ModifierSpec>,
    /// The armature objects the modifiers name, each once, in the order they are first named.
    pub armatures: Vec<ArmatureSpec>,
}

impl Spec {
    /// The settings of mesh object `object` in a scene file.
    pub fn from_scene(scene: &Scene, object: &str) -> Result<Spec> {
        let ob = scene.object(object)?;
        ensure!(ob.kind == "MESH", "object '{object}' is a {}, not a mesh", ob.kind);
        let keys = scene.shape_keys_of(ob)?.map(|k| {
            let reference = k.reference_key.clone().or_else(|| k.blocks.first().map(|b| b.name.clone())).unwrap_or_default();
            KeysSpec {
                use_relative: k.use_relative,
                blocks: k
                    .blocks
                    .iter()
                    .map(|b| KeyBlockSpec {
                        name: b.name.clone(),
                        relative_key: b.relative_key.clone().unwrap_or_else(|| reference.clone()),
                        mute: b.mute,
                        vertex_group: b.vertex_group.clone(),
                    })
                    .collect(),
                reference_key: reference,
            }
        });
        let mut modifiers = Vec::new();
        let mut armatures: Vec<ArmatureSpec> = Vec::new();
        for m in &ob.modifiers {
            let mut spec = ModifierSpec {
                name: m.name.clone(),
                kind: m.kind.clone(),
                show_viewport: m.bool("show_viewport")?,
                object: None,
                use_vertex_groups: false,
                use_bone_envelopes: false,
                use_deform_preserve_volume: false,
                use_multi_modifier: false,
                vertex_group: String::new(),
                invert_vertex_group: false,
            };
            if m.kind == "ARMATURE" {
                spec.object = m.id("object")?.map(|r| r.name);
                spec.use_vertex_groups = m.bool("use_vertex_groups")?;
                spec.use_bone_envelopes = m.bool("use_bone_envelopes")?;
                spec.use_deform_preserve_volume = m.bool("use_deform_preserve_volume")?;
                spec.use_multi_modifier = m.bool("use_multi_modifier")?;
                spec.vertex_group = m.str("vertex_group")?.to_string();
                spec.invert_vertex_group = m.bool("invert_vertex_group")?;
                if let Some(name) = &spec.object
                    && !armatures.iter().any(|a| &a.object == name)
                {
                    let aob = scene.object(name)?;
                    let data = aob.data.as_deref().ok_or_else(|| anyhow!("armature object '{name}' has no data"))?;
                    let arm = scene.armature(data)?;
                    armatures.push(ArmatureSpec {
                        object: name.clone(),
                        rest_position: arm.pose_position == "REST",
                        bones: arm
                            .bones
                            .iter()
                            .map(|b| BoneSpec {
                                name: b.name.clone(),
                                use_deform: b.use_deform,
                                bbone_segments: b.bbone_segments,
                                matrix_local: mat4_rows(&b.matrix_local),
                            })
                            .collect(),
                    });
                }
            }
            modifiers.push(spec);
        }
        Ok(Spec {
            object: object.to_string(),
            keys,
            show_only_shape_key: ob.bool("show_only_shape_key")?,
            active_shape_key_index: ob.i64("active_shape_key_index")?.max(0) as usize,
            modifiers,
            armatures,
        })
    }
}

// ======================================================================================================== the skin

/// A relative block, sparse: the vertices it may change, each's `block − relative` (32-bit, as Blender subtracts)
/// and, with a vertex group, its weight.
struct Block {
    index: usize,
    verts: Vec<u32>,
    diff: Vec<Vec3>,
    weight: Option<Vec<f32>>,
}

/// An Armature modifier, compiled.
struct ArmatureDeform {
    armature: usize,
    /// Per vertex `offsets[v] .. offsets[v + 1]` of `bones` (index into the armature's bones) and `weights`: its
    /// entries on deforming bones with a weight above 0, in the mesh's order.
    offsets: Vec<u32>,
    bones: Vec<u32>,
    weights: Vec<f32>,
    /// The modifier's vertex group per vertex (`1 − w` inverted; 0 off the group): a vertex at 0 is left alone.
    mask: Option<Vec<f32>>,
    /// Per bone `matrix_local⁻¹` (Blender's 32-bit inverse), and whether a vertex weighs it.
    rest_inv: Vec<Mat4>,
    used: Vec<bool>,
    /// Under `pose_position` `REST`: the bones' `matrix_local`, which stand for their pose matrices.
    rest: Option<Vec<Mat4>>,
}

/// A mesh object's evaluation, built once: [`Skin::deform`] on each frame.
pub struct Skin {
    object: String,
    base: Vec<Vec3>,
    blocks: Vec<Block>,
    key_count: usize,
    mods: Vec<ArmatureDeform>,
    armature_bones: Vec<usize>,
}

/// One thread's scratch for [`Skin::deform`].
pub struct Work {
    co: Vec<Vec3>,
    mats: Vec<Mat4>,
}

/// A frame's evaluated mesh.
#[derive(Debug, Clone)]
pub struct Evaluated {
    /// Object space, as Blender's evaluated mesh holds them (32-bit).
    pub positions: Vec<[f32; 3]>,
    /// `matrix_world · positions`; left empty (and not computed) by an [`Evaluated`] made with
    /// [`Skin::evaluated_local`].
    pub world: Vec<DVec3>,
    /// The object's `bound_box` (object space), Blender's corner order.
    pub bound_box: [[f32; 3]; 8],
}

fn group_index(mesh: &Mesh, name: &str, what: &str) -> Result<usize> {
    mesh.vertex_groups
        .iter()
        .position(|g| g == name)
        .ok_or_else(|| anyhow!("{what}: vertex group '{name}' is not on mesh object '{}'", mesh.object))
}

fn v3(p: [f32; 3]) -> DVec3 {
    DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64)
}

/// A coordinate of `p` that is negative zero (adding a zero term turns it positive: such a vertex takes every term).
fn negative_zero(p: Vec3) -> bool {
    p.to_array().iter().any(|x| *x == 0.0 && x.is_sign_negative())
}

impl Skin {
    /// The evaluation of `mesh` (its dump) with the settings `spec`.
    pub fn new(mesh: &Mesh, spec: &Spec) -> Result<Skin> {
        let nv = mesh.vertex_count();
        ensure!(nv > 0, "mesh object '{}' has no vertices", spec.object);
        let mut base: Vec<Vec3> = mesh.positions.iter().map(|&p| Vec3::from_array(p)).collect();
        let mut blocks = Vec::new();
        let mut key_count = 0;
        if let Some(keys) = &spec.keys {
            let what = format!("shape keys of '{}'", spec.object);
            ensure!(keys.use_relative, "{what}: absolute shape keys (use_relative false) not implemented");
            let names: Vec<&str> = keys.blocks.iter().map(|b| b.name.as_str()).collect();
            let dumped = mesh.shape_keys.as_deref().unwrap_or(&[]);
            ensure!(
                dumped.iter().map(String::as_str).eq(names.iter().copied()),
                "{what}: blocks {names:?}, the mesh dump has {dumped:?}"
            );
            ensure!(
                mesh.shape_key_positions.len() == names.len() * nv,
                "{what}: the mesh dump has no shape key positions (a format 1 dump)"
            );
            key_count = names.len();
            let find = |n: &str| names.iter().position(|&m| m == n).ok_or_else(|| anyhow!("{what}: no block '{n}'"));
            let block = |i: usize| &mesh.shape_key_positions[i * nv..(i + 1) * nv];
            let reference = find(&keys.reference_key)?;
            base = block(reference).iter().map(|&p| Vec3::from_array(p)).collect();
            let weights = |b: &KeyBlockSpec| -> Result<Option<Vec<f32>>> {
                if b.vertex_group.is_empty() {
                    return Ok(None);
                }
                Ok(Some(mesh.group_weight(group_index(mesh, &b.vertex_group, &format!("{what}, block '{}'", b.name))?)))
            };
            if spec.show_only_shape_key {
                let a = spec.active_shape_key_index;
                let b = keys.blocks.get(a).ok_or_else(|| anyhow!("{what}: active block {a} of {}", names.len()))?;
                if a != reference && !b.mute {
                    // the active block at full strength over the reference: `reference + (active − reference) · w`
                    let w = weights(b)?;
                    let (k, r) = (block(a), block(reference));
                    for (v, p) in base.iter_mut().enumerate() {
                        let d = Vec3::from_array(k[v]) - Vec3::from_array(r[v]);
                        *p += d * w.as_ref().map_or(1.0, |w| w[v]);
                    }
                }
            } else {
                let negative: Vec<bool> = base.iter().map(|&p| negative_zero(p)).collect();
                for (i, b) in keys.blocks.iter().enumerate() {
                    if i == reference || b.mute {
                        continue;
                    }
                    let (k, r) = (block(i), block(find(&b.relative_key)?));
                    let w = weights(b)?;
                    let mut out = Block { index: i, verts: Vec::new(), diff: Vec::new(), weight: w.as_ref().map(|_| Vec::new()) };
                    for v in 0..nv {
                        let d = Vec3::from_array(k[v]) - Vec3::from_array(r[v]);
                        let wv = w.as_ref().map_or(1.0, |w| w[v]);
                        // a term that is zero changes nothing but a negative zero
                        if (d != Vec3::ZERO && wv != 0.0) || negative[v] {
                            out.verts.push(v as u32);
                            out.diff.push(d);
                            if let Some(ws) = &mut out.weight {
                                ws.push(wv);
                            }
                        }
                    }
                    if !out.verts.is_empty() {
                        blocks.push(out);
                    }
                }
            }
        }
        let mut mods = Vec::new();
        for m in &spec.modifiers {
            let what = format!("modifier '{}' ({}) of '{}'", m.name, m.kind, spec.object);
            if !m.show_viewport {
                continue;
            }
            ensure!(m.kind == "ARMATURE", "{what}: not implemented");
            let Some(object) = &m.object else { continue };
            ensure!(!m.use_bone_envelopes, "{what}: bone envelopes not implemented");
            ensure!(!m.use_multi_modifier, "{what}: use_multi_modifier not implemented");
            ensure!(
                !m.use_deform_preserve_volume,
                "{what}: preserve volume (dual quaternions) not implemented at Blender's bits"
            );
            let armature = spec
                .armatures
                .iter()
                .position(|a| &a.object == object)
                .ok_or_else(|| anyhow!("{what}: armature '{object}' not in the spec"))?;
            let arm = &spec.armatures[armature];
            let mask = if m.vertex_group.is_empty() {
                None
            } else {
                let w = mesh.group_weight(group_index(mesh, &m.vertex_group, &what)?);
                Some(if m.invert_vertex_group { w.iter().map(|&x| 1.0 - x).collect() } else { w })
            };
            // group → deforming bone
            let bone_of: Vec<Option<u32>> = mesh
                .vertex_groups
                .iter()
                .map(|g| arm.bones.iter().position(|b| &b.name == g && b.use_deform).map(|i| i as u32))
                .collect();
            let (mut offsets, mut bones, mut weights) = (vec![0u32], Vec::new(), Vec::new());
            let mut used = vec![false; arm.bones.len()];
            if m.use_vertex_groups {
                for r in mesh.deform_offsets.windows(2) {
                    for i in r[0] as usize..r[1] as usize {
                        let w = mesh.deform_weights[i];
                        if let Some(b) = bone_of[mesh.deform_groups[i] as usize]
                            && w > 0.0
                        {
                            bones.push(b);
                            weights.push(w);
                            used[b as usize] = true;
                        }
                    }
                    offsets.push(bones.len() as u32);
                }
            } else {
                offsets = vec![0; nv + 1];
            }
            for (b, bone) in arm.bones.iter().enumerate() {
                ensure!(
                    !used[b] || bone.bbone_segments <= 1,
                    "{what}: bone '{}' has {} B-Bone segments: B-Bone deform not implemented",
                    bone.name,
                    bone.bbone_segments
                );
            }
            let local: Vec<Mat4> = arm.bones.iter().map(|b| b.matrix_local.as_mat4()).collect();
            mods.push(ArmatureDeform {
                armature,
                offsets,
                bones,
                weights,
                mask,
                rest_inv: local.iter().map(inverse_f32).collect(),
                used,
                rest: arm.rest_position.then_some(local),
            });
        }
        Ok(Skin {
            object: spec.object.clone(),
            base,
            blocks,
            key_count,
            mods,
            armature_bones: spec.armatures.iter().map(|a| a.bones.len()).collect(),
        })
    }

    pub fn vertex_count(&self) -> usize {
        self.base.len()
    }

    pub fn work(&self) -> Work {
        let bones = self.armature_bones.iter().copied().max().unwrap_or(0);
        Work { co: vec![Vec3::ZERO; self.base.len()], mats: vec![Mat4::IDENTITY; bones] }
    }

    pub fn evaluated(&self) -> Evaluated {
        let n = self.base.len();
        Evaluated { positions: vec![[0.0; 3]; n], world: vec![DVec3::ZERO; n], bound_box: [[0.0; 3]; 8] }
    }

    /// An [`Evaluated`] without world positions: [`Skin::deform`] fills only `positions` and `bound_box`.
    pub fn evaluated_local(&self) -> Evaluated {
        Evaluated { positions: vec![[0.0; 3]; self.base.len()], world: Vec::new(), bound_box: [[0.0; 3]; 8] }
    }

    /// The mesh on a frame: `key_values` its shape key blocks' values (block order), `world` the object's
    /// `matrix_world`, `armature(i)` the world matrix and pose bones' matrices (armature space, the bones' order)
    /// of `Spec::armatures[i]`. `out.world` is filled when it is not empty ([`Skin::evaluated_local`]). The values
    /// and matrices are taken as Blender's 32-bit numbers (64-bit carriers of them: the cast is exact).
    pub fn deform<'a>(
        &self,
        key_values: &[f64],
        world: &DMat4,
        armature: impl Fn(usize) -> (DMat4, &'a [DMat4]),
        work: &mut Work,
        out: &mut Evaluated,
    ) -> Result<()> {
        let nv = self.base.len();
        ensure!(
            key_values.len() == self.key_count || self.blocks.is_empty(),
            "'{}': {} shape key values, {} blocks",
            self.object,
            key_values.len(),
            self.key_count
        );
        let want_world = !out.world.is_empty();
        ensure!(
            work.co.len() == nv && out.positions.len() == nv && (out.world.len() == nv || !want_world),
            "'{}': work of another mesh",
            self.object
        );
        let co = &mut work.co;
        co.copy_from_slice(&self.base);
        for b in &self.blocks {
            let value = key_values[b.index] as f32;
            if value == 0.0 {
                continue;
            }
            match &b.weight {
                None => {
                    for (&v, d) in b.verts.iter().zip(&b.diff) {
                        co[v as usize] += *d * value;
                    }
                }
                Some(w) => {
                    for ((&v, d), &w) in b.verts.iter().zip(&b.diff).zip(w) {
                        co[v as usize] += *d * (w * value);
                    }
                }
            }
        }
        let world32 = world.as_mat4();
        for m in &self.mods {
            let (arm_world, pose) = armature(m.armature);
            ensure!(
                pose.len() == m.rest_inv.len(),
                "'{}': {} pose matrices for {} bones",
                self.object,
                pose.len(),
                m.rest_inv.len()
            );
            let (pre, post) = m.prepare(&world32, &arm_world, pose, &mut work.mats);
            linear(m, &pre, &post, &work.mats, co, 0);
        }
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for (p, c) in out.positions.iter_mut().zip(co.iter()) {
            *p = c.to_array();
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        if want_world {
            for (w, p) in out.world.iter_mut().zip(&out.positions) {
                *w = world.transform_point3(v3(*p));
            }
        }
        out.bound_box = [
            [lo[0], lo[1], lo[2]],
            [lo[0], lo[1], hi[2]],
            [lo[0], hi[1], hi[2]],
            [lo[0], hi[1], lo[2]],
            [hi[0], lo[1], lo[2]],
            [hi[0], lo[1], hi[2]],
            [hi[0], hi[1], hi[2]],
            [hi[0], hi[1], lo[2]],
        ];
        Ok(())
    }
}

impl ArmatureDeform {
    /// A frame's maps: into the armature's space and back (`pre`, `post`: `object⁻¹ · armature` and its inverse),
    /// per used bone `pose · matrix_local⁻¹` into `mats`.
    fn prepare(&self, world32: &Mat4, arm_world: &DMat4, pose: &[DMat4], mats: &mut [Mat4]) -> (Mat4, Mat4) {
        let post = mul_f32(&inverse_f32(world32), &arm_world.as_mat4());
        let pre = inverse_f32(&post);
        for (b, mat) in mats.iter_mut().enumerate().take(pose.len()) {
            if self.used[b] {
                let p = match &self.rest {
                    Some(local) => local[b],
                    None => pose[b].as_mat4(),
                };
                *mat = mul_f32(&p, &self.rest_inv[b]);
            }
        }
        (pre, post)
    }
}

/// Linear blend in Blender's 32-bit order: the vertex into the armature's space (`pre`), each entry's
/// `(D p − p) · w` summed in the mesh's order with the weights, the sum times `mask / Σw` added to `p` when `Σw`
/// exceeds 1e-4, back (`post`); a vertex the modifier's group weighs 0 is not touched. `co` holds the vertices
/// from `v0` on.
fn linear(m: &ArmatureDeform, pre: &Mat4, post: &Mat4, mats: &[Mat4], co: &mut [Vec3], v0: usize) {
    for (i, p) in co.iter_mut().enumerate() {
        let v = v0 + i;
        let scale = match &m.mask {
            Some(mask) if mask[v] == 0.0 => continue,
            Some(mask) => mask[v],
            None => 1.0,
        };
        let x = point_f32(pre, *p);
        let (s, e) = (m.offsets[v] as usize, m.offsets[v + 1] as usize);
        let (mut acc, mut contrib) = (Vec3::ZERO, 0.0f32);
        for i in s..e {
            let w = m.weights[i];
            acc += (point_f32(&mats[m.bones[i] as usize], x) - x) * w;
            contrib += w;
        }
        let y = if contrib > CONTRIB_MIN { acc * (scale / contrib) + x } else { x };
        *p = point_f32(post, y);
    }
}

// ===================================================================================================== on a scene

/// A mesh object of a scene file with its [`Skin`], fed from the evaluator's [`Frame`].
pub struct SceneSkin {
    pub skin: Skin,
    object: usize,
    shape_keys: Option<usize>,
    /// Per `Spec::armatures`: its object's index in `Scene::objects` and its slot in `Frame::bones`.
    armatures: Vec<(usize, usize)>,
}

impl SceneSkin {
    /// Mesh object `object` of `scene` with its mesh dump `mesh`; `layout` is the frames' (`Frame::bones` order).
    pub fn new(scene: &Scene, layout: &Layout, object: &str, mesh: &Mesh) -> Result<SceneSkin> {
        SceneSkin::with_spec(scene, layout, object, mesh, &Spec::from_scene(scene, object)?)
    }

    /// [`SceneSkin::new`] with the settings `spec` (`Spec::from_scene`'s, a caller having taken out a modifier it
    /// plays itself: the C interface's Mesh Cache).
    pub fn with_spec(scene: &Scene, layout: &Layout, object: &str, mesh: &Mesh, spec: &Spec) -> Result<SceneSkin> {
        let skin = Skin::new(mesh, spec).with_context(|| format!("mesh object '{object}'"))?;
        let index = |name: &str| {
            scene.objects.iter().position(|o| o.name == name).ok_or_else(|| anyhow!("no object '{name}' in the scene"))
        };
        let ob = scene.object(object)?;
        let shape_keys = match scene.shape_keys_of(ob)? {
            Some(k) => Some(scene.shape_keys.iter().position(|s| s.name == k.name).ok_or_else(|| anyhow!("no key '{}'", k.name))?),
            None => None,
        };
        let armatures = spec
            .armatures
            .iter()
            .map(|a| {
                let i = index(&a.object)?;
                let slot = layout
                    .armatures
                    .iter()
                    .position(|&j| j == i)
                    .ok_or_else(|| anyhow!("armature '{}' is not among the frames' armatures", a.object))?;
                Ok((i, slot))
            })
            .collect::<Result<_>>()?;
        Ok(SceneSkin { skin, object: index(object)?, shape_keys, armatures })
    }

    /// The mesh on `frame`.
    pub fn deform_frame(&self, frame: &Frame, work: &mut Work, out: &mut Evaluated) -> Result<()> {
        let keys: &[f64] = match self.shape_keys {
            Some(k) => &frame.shape_keys[k],
            None => &[],
        };
        self.skin.deform(
            keys,
            &frame.matrix_world[self.object],
            |i| {
                let (ob, slot) = self.armatures[i];
                (frame.matrix_world[ob], &frame.bones[slot][..])
            },
            work,
            out,
        )
    }

    /// The mesh's box on `frame` ([`Skin::bound`]): `None` where only the whole mesh gives its bits.
    pub fn bound_frame(&self, boxer: &bound::Boxer, frame: &Frame, work: &mut bound::BoxWork) -> Result<Option<([f32; 3], [f32; 3])>> {
        let keys: &[f64] = match self.shape_keys {
            Some(k) => &frame.shape_keys[k],
            None => &[],
        };
        self.skin.bound(
            boxer,
            keys,
            &frame.matrix_world[self.object],
            |i| {
                let (ob, slot) = self.armatures[i];
                (frame.matrix_world[ob], &frame.bones[slot][..])
            },
            work,
        )
    }

    /// The mesh on every frame of `frames`, in parallel: `each(i, mesh)` is called with frame `i`'s (on any thread,
    /// in any order).
    pub fn deform_frames(&self, frames: &[Frame], each: impl Fn(usize, &Evaluated) -> Result<()> + Sync + Send) -> Result<()> {
        frames.par_iter().enumerate().try_for_each_init(
            || (self.skin.work(), self.skin.evaluated()),
            |(work, out), (i, frame)| {
                self.deform_frame(frame, work, out)?;
                each(i, out)
            },
        )
    }
}
