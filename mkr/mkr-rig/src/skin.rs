//! A mesh as Blender's evaluation gives it on a frame, without Blender: `object.evaluated_get(depsgraph).to_mesh()`
//! of a mesh with relative shape keys and Armature modifiers, its world positions and its `bound_box`; and a BVH over
//! a deformed mesh's polygons ([`bvh`]: `mathutils.bvhtree.BVHTree.FromPolygons`' `find_nearest` and `ray_cast`).
//!
//! Built once per mesh object ([`Skin::new`] from the mesh dump, `meshcache::Mesh`, and the settings, [`Spec`]:
//! by hand or [`Spec::from_scene`]); a frame ([`Skin::deform`]) allocates nothing, and frames run in parallel
//! ([`SceneSkin::deform_frames`]). Corner normals of the result are `meshcache::Normals::corner_normals` on
//! [`Evaluated::positions`].
//!
//! # What Blender computes (from its numbers, tests/blender/skin_cases.py)
//!
//! **Shape keys** (relative): the reference key's own vertex data (not the mesh's vertices, which may differ), plus
//! for every other block that is not muted and whose value is not 0, `(block − its relative_key's block) · value`,
//! times the block's vertex group weight (0 off the group) when it names one. A block relative to itself adds
//! nothing. With `show_only_shape_key`: the active block alone at full strength, relative to the REFERENCE key
//! whatever its `relative_key` (`reference + (active − reference) · group weight`), its value ignored; the reference
//! key itself when the active block is the reference or muted.
//!
//! **Armature modifier**, in the armature's space (`armature.matrix_world⁻¹ · object.matrix_world`, then back): each
//! bone's deform `pose matrix · matrix_local⁻¹` (identity under `pose_position` `REST`). A vertex takes its vertex
//! group entries, in the mesh's stored order, that name a bone with `use_deform` and weigh more than 0 (a group
//! naming no bone or a bone that does not deform is passed over; a vertex in no group stays). Their weights are
//! summed (`contrib`); a vertex whose sum is 1e-4 or less stays where it is (the cases hold sums of 7e-5 and
//! 1.3e-4); otherwise the weights are normalised by the sum: linear blend `Σ wᵢ Dᵢ p / Σ wᵢ`. With
//! `use_deform_preserve_volume`, dual quaternions: each deform as a unit dual quaternion, each added with its sign
//! flipped when its rotation's dot product with the sum so far is negative, the sum normalised by its rotation
//! part's length. The modifier's own `vertex_group` (`1 − weight` with `invert_vertex_group`; 0 off the group)
//! blends the vertex from where it was to where the bones take it. Modifiers apply in stack order, each on the
//! last's result; one hidden in the viewport (`show_viewport` false) or without an armature object does nothing.
//!
//! **`bound_box`**: the evaluated vertices' axis-aligned bounds in object space, Blender's 8 corners
//! `(x₀y₀z₀, x₀y₀z₁, x₀y₁z₁, x₀y₁z₀, x₁y₀z₀, x₁y₀z₁, x₁y₁z₁, x₁y₁z₀)`.
//!
//! Where ours differs: Blender computes in 32-bit floats, this module in 64-bit (positions rounded to 32-bit at the
//! end); measured on the cases within 1.6e-6, on the bench see docs.
//!
//! `Err` (not implemented): absolute shape keys (`use_relative` false); bone envelopes (`use_bone_envelopes`);
//! `use_multi_modifier`; a deforming bone with B-Bone segments that a vertex weighs; preserve volume where a
//! weighed bone's deform scales or mirrors (Blender splits off the scale in a way its numbers have not shown); any
//! other modifier shown in the viewport; a vertex group named by a block or a modifier that the mesh lacks; shape key
//! blocks that are not the mesh dump's.

pub mod bvh;

use anyhow::{Context, Result, anyhow, ensure};
use rayon::prelude::*;

use crate::frame::{Frame, Layout};
use crate::math::{DMat3, DMat4, DQuat, DVec3, mat4_rows};
use crate::meshcache::Mesh;
use crate::scene::{Generic, Scene};

/// A vertex whose deforming weights sum to this or less stays where it is.
pub const CONTRIB_MIN: f64 = 1e-4;
/// Preserve volume takes a deform as rigid when `D₃ᵀD₃` is within this of the identity (32-bit pose matrices).
const RIGID_TOLERANCE: f64 = 1e-5;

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

/// A relative block, sparse: its vertices that move, each's `(block − relative) · group weight`.
struct Block {
    index: usize,
    verts: Vec<u32>,
    delta: Vec<DVec3>,
}

/// An Armature modifier, compiled.
struct ArmatureDeform {
    armature: usize,
    /// Per vertex `offsets[v] .. offsets[v + 1]` of `bones` (index into the armature's bones) and `weights`: its
    /// entries on deforming bones with a weight above 0, in the mesh's order.
    offsets: Vec<u32>,
    bones: Vec<u32>,
    weights: Vec<f64>,
    /// The modifier's vertex group per vertex (inverted when asked).
    mask: Option<Vec<f64>>,
    volume: bool,
    /// Per bone `matrix_local⁻¹`, and whether a vertex weighs it.
    rest_inv: Vec<DMat4>,
    used: Vec<bool>,
}

/// A mesh object's evaluation, built once: [`Skin::deform`] on each frame.
pub struct Skin {
    object: String,
    base: Vec<DVec3>,
    blocks: Vec<Block>,
    key_count: usize,
    mods: Vec<ArmatureDeform>,
    armature_bones: Vec<usize>,
}

/// One thread's scratch for [`Skin::deform`].
pub struct Work {
    co: Vec<DVec3>,
    mats: Vec<DMat4>,
    dqs: Vec<[f64; 8]>,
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

impl Skin {
    /// The evaluation of `mesh` (its dump) with the settings `spec`.
    pub fn new(mesh: &Mesh, spec: &Spec) -> Result<Skin> {
        let nv = mesh.vertex_count();
        ensure!(nv > 0, "mesh object '{}' has no vertices", spec.object);
        let mut base: Vec<DVec3> = mesh.positions.iter().map(|&p| v3(p)).collect();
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
            base = block(reference).iter().map(|&p| v3(p)).collect();
            let weights = |b: &KeyBlockSpec| -> Result<Option<Vec<f32>>> {
                if b.vertex_group.is_empty() {
                    return Ok(None);
                }
                Ok(Some(mesh.group_weight(group_index(mesh, &b.vertex_group, &format!("{what}, block '{}'", b.name))?)))
            };
            let sparse = |i: usize, rel: usize, w: Option<Vec<f32>>| {
                let (k, r) = (block(i), block(rel));
                let mut out = Block { index: i, verts: Vec::new(), delta: Vec::new() };
                for v in 0..nv {
                    let wv = w.as_ref().map_or(1.0, |w| w[v] as f64);
                    let d = (v3(k[v]) - v3(r[v])) * wv;
                    if d != DVec3::ZERO {
                        out.verts.push(v as u32);
                        out.delta.push(d);
                    }
                }
                out
            };
            if spec.show_only_shape_key {
                let a = spec.active_shape_key_index;
                let b = keys.blocks.get(a).ok_or_else(|| anyhow!("{what}: active block {a} of {}", names.len()))?;
                if a != reference && !b.mute {
                    let s = sparse(a, reference, weights(b)?);
                    for (&v, d) in s.verts.iter().zip(&s.delta) {
                        base[v as usize] += *d;
                    }
                }
            } else {
                for (i, b) in keys.blocks.iter().enumerate() {
                    if i == reference || b.mute {
                        continue;
                    }
                    let s = sparse(i, find(&b.relative_key)?, weights(b)?);
                    if !s.verts.is_empty() {
                        blocks.push(s);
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
                Some(w.iter().map(|&x| if m.invert_vertex_group { 1.0 - x as f64 } else { x as f64 }).collect())
            };
            if arm.rest_position {
                continue; // every deform is the identity: the vertices stay
            }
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
                            weights.push(w as f64);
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
            mods.push(ArmatureDeform {
                armature,
                offsets,
                bones,
                weights,
                mask,
                volume: m.use_deform_preserve_volume,
                rest_inv: arm.bones.iter().map(|b| b.matrix_local.inverse()).collect(),
                used,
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
        Work { co: vec![DVec3::ZERO; self.base.len()], mats: vec![DMat4::IDENTITY; bones], dqs: vec![[0.0; 8]; bones] }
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
    /// of `Spec::armatures[i]`. `out.world` is filled when it is not empty ([`Skin::evaluated_local`]).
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
            let value = key_values[b.index];
            if value != 0.0 {
                for (&v, d) in b.verts.iter().zip(&b.delta) {
                    co[v as usize] += *d * value;
                }
            }
        }
        for m in &self.mods {
            let (arm_world, pose) = armature(m.armature);
            ensure!(
                pose.len() == m.rest_inv.len(),
                "'{}': {} pose matrices for {} bones",
                self.object,
                pose.len(),
                m.rest_inv.len()
            );
            let pre = arm_world.inverse() * *world;
            let post = pre.inverse();
            if m.volume {
                self.dual_quaternions(m, pose, &pre, &post, work)?;
            } else {
                self.linear(m, pose, &pre, &post, work);
            }
        }
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for (p, c) in out.positions.iter_mut().zip(&work.co) {
            *p = [c.x as f32, c.y as f32, c.z as f32];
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

    /// Linear blend: per bone its deform carried into object space (`post · P · B⁻¹ · pre`).
    fn linear(&self, m: &ArmatureDeform, pose: &[DMat4], pre: &DMat4, post: &DMat4, work: &mut Work) {
        for (b, mat) in work.mats.iter_mut().enumerate().take(pose.len()) {
            if m.used[b] {
                *mat = *post * pose[b] * m.rest_inv[b] * *pre;
            }
        }
        for (v, p) in work.co.iter_mut().enumerate() {
            let (s, e) = (m.offsets[v] as usize, m.offsets[v + 1] as usize);
            if s == e {
                continue;
            }
            let (mut acc, mut contrib) = (DVec3::ZERO, 0.0);
            for i in s..e {
                let w = m.weights[i];
                acc += work.mats[m.bones[i] as usize].transform_point3(*p) * w;
                contrib += w;
            }
            if contrib > CONTRIB_MIN {
                let x = acc / contrib;
                *p = match &m.mask {
                    Some(mask) => *p + (x - *p) * mask[v],
                    None => x,
                };
            }
        }
    }

    /// Dual quaternion blend, in the armature's space.
    fn dual_quaternions(&self, m: &ArmatureDeform, pose: &[DMat4], pre: &DMat4, post: &DMat4, work: &mut Work) -> Result<()> {
        for (b, dq) in work.dqs.iter_mut().enumerate().take(pose.len()) {
            if !m.used[b] {
                continue;
            }
            let d = pose[b] * m.rest_inv[b];
            let r = DMat3::from_mat4(d);
            let gram = r.transpose() * r - DMat3::IDENTITY;
            let off = gram.to_cols_array().iter().fold(0.0f64, |a, x| a.max(x.abs()));
            ensure!(
                off < RIGID_TOLERANCE && r.determinant() > 0.0,
                "'{}': preserve volume with a deform that scales or mirrors (a bone's pose matrix · matrix_local⁻¹, \
                 |DᵀD − I| {off:.2e}, det {:.3}) not implemented",
                self.object,
                r.determinant()
            );
            let q = DQuat::from_mat3(&r);
            let q = [q.w, q.x, q.y, q.z];
            let t = d.w_axis.truncate();
            let dual = qmul([0.0, t.x, t.y, t.z], q);
            *dq = [q[0], q[1], q[2], q[3], 0.5 * dual[0], 0.5 * dual[1], 0.5 * dual[2], 0.5 * dual[3]];
        }
        for (v, p) in work.co.iter_mut().enumerate() {
            let (s, e) = (m.offsets[v] as usize, m.offsets[v + 1] as usize);
            if s == e {
                continue;
            }
            let mut sum = [0.0f64; 8];
            let mut contrib = 0.0;
            for i in s..e {
                let w = m.weights[i];
                let dq = &work.dqs[m.bones[i] as usize];
                let dot = sum[0] * dq[0] + sum[1] * dq[1] + sum[2] * dq[2] + sum[3] * dq[3];
                let w = if dot < 0.0 { -w } else { w };
                for k in 0..8 {
                    sum[k] += w * dq[k];
                }
                contrib += m.weights[i];
            }
            if contrib <= CONTRIB_MIN {
                continue;
            }
            let n = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2] + sum[3] * sum[3]).sqrt();
            let q = [sum[0] / n, sum[1] / n, sum[2] / n, sum[3] / n];
            let d = [sum[4] / n, sum[5] / n, sum[6] / n, sum[7] / n];
            let t = qmul(d, [q[0], -q[1], -q[2], -q[3]]);
            let rot = DMat3::from_quat(DQuat::from_xyzw(q[1], q[2], q[3], q[0]));
            let a = pre.transform_point3(*p);
            let x = rot * a + DVec3::new(2.0 * t[1], 2.0 * t[2], 2.0 * t[3]);
            let x = match &m.mask {
                Some(mask) => a + (x - a) * mask[v],
                None => x,
            };
            *p = post.transform_point3(x);
        }
        Ok(())
    }
}

/// Hamilton product of `(w, x, y, z)` quaternions.
fn qmul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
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
        let spec = Spec::from_scene(scene, object)?;
        let skin = Skin::new(mesh, &spec).with_context(|| format!("mesh object '{object}'"))?;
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
