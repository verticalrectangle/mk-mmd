//! The scene file: what a saved scene holds that the evaluator reads (objects, armatures, constraints, curves, drivers).
//!
//! `scene_dump` writes it from Blender (docs/native_build.md, "The scene file"): a folder with
//! `scene.json` (the structure) and the raw little-endian arrays it names (every F-curve's keys). [`Scene::read`]
//! reads it whole; [`Scene::from_json`] builds one from the structure's text and key arrays already in memory (a
//! caller's, shared without a copy: [`Shared`]). Constraints, modifiers, F-curve modifiers, cameras, lights, curves'
//! settings and objects' settings
//! are kept generically, every simple RNA property of the thing in a [`Props`] map, read through the [`Generic`]
//! accessors, whose `Err` names the thing and the missing key. Values are Blender's 32-bit floats widened to `f64`.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::{Deserialize, Serialize};
use rayon::prelude::*;
use serde_json::value::RawValue;
use serde_json::{Map, Value};

use crate::math::{DMat4, DVec3, mat4_rows};

mod edit;
mod patch;
mod props;

pub use edit::{Fragment, Kind, PartCollection, Record};
pub use props::{Bag, Key, Refer, Val};

/// The version of the format this reader reads (`format` in `scene.json`).
pub const FORMAT: u32 = 1;

/// Generic properties: every simple RNA property of a constraint, modifier, camera... by its Blender name, as
/// open-ended values ([`Val`]). Cloning shares them.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Props(pub Bag);

/// A datablock named by a property.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IdRef {
    /// Blender's ID type (`OBJECT`, `KEY`, `MATERIAL`...).
    pub id_type: String,
    pub name: String,
    /// The library file of a linked datablock.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub library: Option<String>,
}

/// `custom_ranges`: `[min, max]` by ID property name (a bound may be `"inf"`).
fn ranges<'de, D: serde::Deserializer<'de>>(d: D) -> Result<HashMap<String, [f64; 2]>, D::Error> {
    let raw = HashMap::<String, [Val; 2]>::deserialize(d)?;
    raw.into_iter()
        .map(|(k, [lo, hi])| match (number(&lo), number(&hi)) {
            (Some(lo), Some(hi)) => Ok((k, [lo, hi])),
            _ => Err(serde::de::Error::custom(format!("custom range of '{k}' is not two numbers: [{lo}, {hi}]"))),
        })
        .collect()
}

fn number(v: &Val) -> Option<f64> {
    v.as_f64()
}

/// `custom_ranges` in the file's form, by name.
fn write_ranges<S: serde::Serializer>(r: &HashMap<String, [f64; 2]>, s: S) -> Result<S::Ok, S::Error> {
    let mut v: Vec<_> = r.iter().map(|(k, [lo, hi])| (k, [Val::Num(*lo), Val::Num(*hi)])).collect();
    v.sort_unstable_by_key(|x| x.0);
    s.collect_map(v)
}

/// Typed access to a thing's generic [`Props`]; an `Err` names the thing and the key (missing, or not of the type
/// asked).
pub trait Generic {
    fn props(&self) -> &Props;
    /// What the thing is, for errors (`constraint 'IK' (IK) of bone 'tip'`).
    fn label(&self) -> String;

    fn has(&self, key: &str) -> bool {
        self.props().0.contains_key(key)
    }
    fn get(&self, key: &str) -> Result<&Val> {
        self.props().0.get(key).ok_or_else(|| anyhow!("{}: no property '{key}'", self.label()))
    }
    fn f64(&self, key: &str) -> Result<f64> {
        let v = self.get(key)?;
        number(v).ok_or_else(|| anyhow!("{}: property '{key}' is not a number: {v}", self.label()))
    }
    fn i64(&self, key: &str) -> Result<i64> {
        let v = self.get(key)?;
        v.as_i64().ok_or_else(|| anyhow!("{}: property '{key}' is not an integer: {v}", self.label()))
    }
    fn bool(&self, key: &str) -> Result<bool> {
        let v = self.get(key)?;
        v.as_bool().ok_or_else(|| anyhow!("{}: property '{key}' is not a boolean: {v}", self.label()))
    }
    /// A string or an enum's identifier.
    fn str(&self, key: &str) -> Result<&str> {
        let v = self.get(key)?;
        v.as_str().ok_or_else(|| anyhow!("{}: property '{key}' is not a string: {v}", self.label()))
    }
    /// An array of numbers (a vector, a matrix row-major).
    fn f64s(&self, key: &str) -> Result<Vec<f64>> {
        let v = self.get(key)?;
        v.as_array()
            .and_then(|a| a.iter().map(number).collect())
            .ok_or_else(|| anyhow!("{}: property '{key}' is not an array of numbers: {v}", self.label()))
    }
    fn i64s(&self, key: &str) -> Result<Vec<i64>> {
        let v = self.get(key)?;
        v.as_array()
            .and_then(|a| a.iter().map(Val::as_i64).collect())
            .ok_or_else(|| anyhow!("{}: property '{key}' is not an array of integers: {v}", self.label()))
    }
    fn bools(&self, key: &str) -> Result<Vec<bool>> {
        let v = self.get(key)?;
        v.as_array()
            .and_then(|a| a.iter().map(Val::as_bool).collect())
            .ok_or_else(|| anyhow!("{}: property '{key}' is not an array of booleans: {v}", self.label()))
    }
    /// An enum flag set.
    fn flags(&self, key: &str) -> Result<Vec<&str>> {
        let v = self.get(key)?;
        v.as_array()
            .and_then(|a| a.iter().map(Val::as_str).collect())
            .ok_or_else(|| anyhow!("{}: property '{key}' is not a set of identifiers: {v}", self.label()))
    }
    fn vec3(&self, key: &str) -> Result<DVec3> {
        match self.f64s(key)?.as_slice() {
            &[x, y, z] => Ok(DVec3::new(x, y, z)),
            a => bail!("{}: property '{key}' has {} numbers, not 3", self.label(), a.len()),
        }
    }
    fn mat4(&self, key: &str) -> Result<DMat4> {
        let a = self.f64s(key)?;
        let m: [f64; 16] = a
            .as_slice()
            .try_into()
            .map_err(|_| anyhow!("{}: property '{key}' has {} numbers, not 16", self.label(), a.len()))?;
        Ok(mat4_rows(&m))
    }
    /// A datablock pointer: `None` when it is empty.
    fn id(&self, key: &str) -> Result<Option<IdRef>> {
        match self.get(key)? {
            Val::Null => Ok(None),
            Val::Id(i) => Ok(Some((**i).clone())),
            v => Err(anyhow!("{}: property '{key}' is not a datablock: {v}", self.label())),
        }
    }
    /// A nested settings struct (a camera's `dof`, a hook's `falloff_curve`).
    fn nested(&self, key: &str) -> Result<Props> {
        match self.get(key)? {
            Val::Map(m) => Ok(Props(m.clone())),
            v => bail!("{}: property '{key}' is not a settings struct: {v}", self.label()),
        }
    }
}

impl Generic for Props {
    fn props(&self) -> &Props {
        self
    }
    fn label(&self) -> String {
        "settings".into()
    }
}

/// The scene's own settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneInfo {
    pub name: String,
    pub frame_start: i32,
    pub frame_end: i32,
    pub frame_step: i32,
    pub frame_current: i32,
    pub fps: i32,
    pub fps_base: f64,
    /// Time remapping (`render.frame_map_old/new`): 100/100 when off.
    pub frame_map_old: i32,
    pub frame_map_new: i32,
    pub use_preview_range: bool,
    pub frame_preview_start: i32,
    pub frame_preview_end: i32,
    pub camera: Option<String>,
    pub world: Option<String>,
    /// Timeline markers; one with a camera switches the scene's camera from its frame on.
    pub markers: Vec<Marker>,
    pub custom: Props,
    /// The hard ranges writes to numeric ID properties clamp to (their UI data's `min`, `max`), by name.
    #[serde(default, deserialize_with = "ranges", serialize_with = "write_ranges")]
    pub custom_ranges: HashMap<String, [f64; 2]>,
    /// ID properties' UI defaults (what the NLA takes for a channel nothing plays), by name.
    #[serde(default)]
    pub custom_defaults: Props,
    /// The file's other scenes (not dumped).
    pub other_scenes: Vec<String>,
    /// The scene's rigid body world, if it has one (the evaluator simulates none: an enabled one is unsupported).
    #[serde(default)]
    pub rigidbody_world: Option<RigidBodyWorld>,
    /// Every RenderSettings value (resolution, fps, film, dither, `image_settings` nested...), generically.
    #[serde(default)]
    pub render: Props,
    /// The colour management the frames go through (`curve_mapping` nested), generically.
    #[serde(default)]
    pub view_settings: Props,
    #[serde(default)]
    pub display_settings: Props,
    #[serde(default)]
    pub sequencer_colorspace_settings: Props,
    /// Every EEVEE value, generically.
    #[serde(default)]
    pub eevee: Props,
    /// The viewport's display (`shading` nested: Workbench's studio light, its rotation, back-face culling).
    #[serde(default)]
    pub display: Props,
    /// The scene's units (`system`, `scale_length`, `length_unit`...), generically.
    #[serde(default)]
    pub unit_settings: Props,
    /// The preferences' studio light the shading names (`name`, `type`, `light_ambient`, `solid_lights`), if any.
    #[serde(default)]
    pub studio_light: Option<Props>,
}

/// A scene's rigid body world.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RigidBodyWorld {
    pub enabled: bool,
    /// The collection of its rigid bodies.
    pub collection: Option<String>,
    /// The number of objects in that collection.
    pub objects: usize,
    /// Its point cache's frame range.
    pub frame_start: i32,
    pub frame_end: i32,
    /// Every simple property (`time_scale`, `substeps_per_frame`, `solver_iterations`, `point_cache` nested...).
    pub props: Props,
}

impl Generic for RigidBodyWorld {
    fn props(&self) -> &Props {
        &self.props
    }
    fn label(&self) -> String {
        "rigid body world".into()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Marker {
    pub name: String,
    pub frame: i32,
    pub camera: Option<String>,
}

/// A collection (the scene's master collection first) with its children and objects by name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Collection {
    pub name: String,
    pub children: Vec<String>,
    pub objects: Vec<String>,
    pub hide_render: bool,
    pub hide_viewport: bool,
    pub hide_select: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViewLayer {
    pub name: String,
    #[serde(rename = "use")]
    pub enabled: bool,
    /// By collection name (the master collection as `Scene Collection`).
    pub layer_collections: BTreeMap<String, LayerCollection>,
    /// The scene's objects hidden in this view layer by the outliner's eye (`hide_set`, `hide_get(view_layer=)`): the
    /// view layer's depsgraph leaves them out (its `object_instances` do not have them), as it does `hide_viewport`.
    #[serde(default)]
    pub hidden: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerCollection {
    pub exclude: bool,
    pub hide_viewport: bool,
    pub holdout: bool,
    pub indirect_only: bool,
}

/// A constraint of an object or a pose bone, in its stack's order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Constraint {
    /// Blender's `type` (`IK`, `COPY_ROTATION`...).
    #[serde(rename = "type")]
    pub kind: String,
    pub name: String,
    pub mute: bool,
    pub influence: f64,
    /// The `target` object's name, for a constraint that has one.
    pub target: Option<String>,
    pub subtarget: String,
    /// Every simple property, these above included.
    pub props: Props,
}

impl Generic for Constraint {
    fn props(&self) -> &Props {
        &self.props
    }
    fn label(&self) -> String {
        format!("constraint '{}' ({})", self.name, self.kind)
    }
}

/// An object's modifier, in its stack's order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Modifier {
    #[serde(rename = "type")]
    pub kind: String,
    pub name: String,
    /// Every simple property: the objects it names as datablocks; a hook's `vertex_indices`, `matrix_inverse`
    /// (row-major), `center`.
    pub props: Props,
    /// A Mesh Cache's file, absolute.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// Its ID properties (a Geometry Nodes modifier's inputs, `m["Socket_2"]`), with their UI ranges and defaults.
    #[serde(default)]
    pub custom: Props,
    #[serde(default, deserialize_with = "ranges", serialize_with = "write_ranges")]
    pub custom_ranges: HashMap<String, [f64; 2]>,
    #[serde(default)]
    pub custom_defaults: Props,
}

impl Generic for Modifier {
    fn props(&self) -> &Props {
        &self.props
    }
    fn label(&self) -> String {
        format!("modifier '{}' ({})", self.name, self.kind)
    }
}

/// An F-curve modifier: its generic properties (`type`, `mute`, `influence`, a Generator's `coefficients`...).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct FModifier {
    pub props: Props,
}

impl FModifier {
    pub fn kind(&self) -> Result<&str> {
        self.str("type")
    }
}

impl Generic for FModifier {
    fn props(&self) -> &Props {
        &self.props
    }
    fn label(&self) -> String {
        let kind = self.props.0.get("type").and_then(Val::as_str).unwrap_or("?");
        format!("F-curve modifier ({kind})")
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Object {
    pub name: String,
    /// Blender's `type` (`MESH`, `EMPTY`, `ARMATURE`, `CAMERA`, `CURVE`...).
    #[serde(rename = "type")]
    pub kind: String,
    /// Its data's name (in `armatures`, `meshes`, `curves`, `cameras`, `lights` by its kind).
    pub data: Option<String>,
    pub parent: Option<String>,
    /// `OBJECT`, `BONE`, `VERTEX`, `VERTEX_3`, `ARMATURE`...
    pub parent_type: String,
    pub parent_bone: String,
    pub parent_vertices: [i32; 3],
    /// In the dumped scene (else only in the file).
    pub in_scene: bool,
    pub collections: Vec<String>,
    /// Its material slots in order.
    #[serde(default)]
    pub material_slots: Vec<MaterialSlot>,
    pub rotation_mode: String,
    pub location: [f64; 3],
    pub rotation_euler: [f64; 3],
    /// `(w, x, y, z)`.
    pub rotation_quaternion: [f64; 4],
    /// `(angle, x, y, z)`.
    pub rotation_axis_angle: [f64; 4],
    pub scale: [f64; 3],
    pub delta_location: [f64; 3],
    pub delta_rotation_euler: [f64; 3],
    pub delta_rotation_quaternion: [f64; 4],
    pub delta_scale: [f64; 3],
    /// Row-major.
    pub matrix_parent_inverse: [f64; 16],
    /// As saved (the file's current frame), row-major.
    pub matrix_world: [f64; 16],
    pub hide_render: bool,
    pub hide_viewport: bool,
    pub constraints: Vec<Constraint>,
    pub modifiers: Vec<Modifier>,
    /// An armature object's pose.
    pub pose: Option<Pose>,
    /// ID properties (`object["name"]`).
    pub custom: Props,
    /// The hard ranges writes to numeric ID properties clamp to (their UI data's `min`, `max`), by name.
    #[serde(default, deserialize_with = "ranges", serialize_with = "write_ranges")]
    pub custom_ranges: HashMap<String, [f64; 2]>,
    /// ID properties' UI defaults (what the NLA takes for a channel nothing plays), by name.
    #[serde(default)]
    pub custom_defaults: Props,
    /// Every simple property of the object (not walked into its structs).
    pub props: Props,
}

impl Generic for Object {
    fn props(&self) -> &Props {
        &self.props
    }
    fn label(&self) -> String {
        format!("object '{}'", self.name)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pose {
    /// `LEGACY` or `ITASC`.
    pub ik_solver: String,
    pub ik_param: Option<Props>,
    /// In the armature's bone order.
    pub bones: Vec<PoseBone>,
    /// The bones by name, made on first use (shared by the scene's versions that share the object).
    #[serde(skip)]
    memo: Memo,
}

impl Pose {
    /// The first pose bone named `name`.
    pub fn bone(&self, name: &str) -> Option<&PoseBone> {
        let index = self.memo.get_or_init(|| {
            let mut m: HashMap<String, usize> = HashMap::with_capacity(self.bones.len());
            for (i, b) in self.bones.iter().enumerate() {
                m.entry(b.name.clone()).or_insert(i);
            }
            m
        });
        index.get(name).map(|&i| &self.bones[i])
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoseBone {
    pub name: String,
    pub rotation_mode: String,
    pub location: [f64; 3],
    /// `(w, x, y, z)`.
    pub rotation_quaternion: [f64; 4],
    pub rotation_euler: [f64; 3],
    /// `(angle, x, y, z)`.
    pub rotation_axis_angle: [f64; 4],
    pub scale: [f64; 3],
    pub lock_ik_x: bool,
    pub lock_ik_y: bool,
    pub lock_ik_z: bool,
    pub use_ik_limit_x: bool,
    pub use_ik_limit_y: bool,
    pub use_ik_limit_z: bool,
    pub ik_min_x: f64,
    pub ik_max_x: f64,
    pub ik_min_y: f64,
    pub ik_max_y: f64,
    pub ik_min_z: f64,
    pub ik_max_z: f64,
    pub ik_stiffness_x: f64,
    pub ik_stiffness_y: f64,
    pub ik_stiffness_z: f64,
    pub ik_stretch: f64,
    pub use_ik_rotation_control: bool,
    pub use_ik_linear_control: bool,
    pub ik_rotation_weight: f64,
    pub ik_linear_weight: f64,
    pub constraints: Vec<Constraint>,
    /// mmd_tools' PMX data of the bone (`name_j`, `name_e`, `bone_id`...), generically; absent where the add-on was
    /// not enabled.
    #[serde(default)]
    pub mmd_bone: Option<Props>,
    pub custom: Props,
    /// The hard ranges writes to numeric ID properties clamp to (their UI data's `min`, `max`), by name.
    #[serde(default, deserialize_with = "ranges", serialize_with = "write_ranges")]
    pub custom_ranges: HashMap<String, [f64; 2]>,
    /// ID properties' UI defaults (what the NLA takes for a channel nothing plays), by name.
    #[serde(default)]
    pub custom_defaults: Props,
}

impl PoseBone {
    pub fn lock_ik(&self) -> [bool; 3] {
        [self.lock_ik_x, self.lock_ik_y, self.lock_ik_z]
    }
    pub fn use_ik_limit(&self) -> [bool; 3] {
        [self.use_ik_limit_x, self.use_ik_limit_y, self.use_ik_limit_z]
    }
    pub fn ik_min(&self) -> [f64; 3] {
        [self.ik_min_x, self.ik_min_y, self.ik_min_z]
    }
    pub fn ik_max(&self) -> [f64; 3] {
        [self.ik_max_x, self.ik_max_y, self.ik_max_z]
    }
    pub fn ik_stiffness(&self) -> [f64; 3] {
        [self.ik_stiffness_x, self.ik_stiffness_y, self.ik_stiffness_z]
    }
}

/// A bone collection of an armature.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoneCollection {
    pub name: String,
    pub parent: Option<String>,
    pub is_visible: bool,
    pub is_solo: bool,
    /// Visible as its parents and the solo state leave it.
    pub is_visible_effectively: bool,
    pub bones: Vec<String>,
}

/// Armature data: its bones at rest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Armature {
    pub name: String,
    /// `POSE` or `REST`.
    pub pose_position: String,
    /// Parents before children (Blender's order).
    pub bones: Vec<Bone>,
    /// Its bone collections, parents first, with their visibility and bones by name.
    #[serde(default)]
    pub collections: Vec<BoneCollection>,
    pub custom: Props,
    /// The hard ranges writes to numeric ID properties clamp to (their UI data's `min`, `max`), by name.
    #[serde(default, deserialize_with = "ranges", serialize_with = "write_ranges")]
    pub custom_ranges: HashMap<String, [f64; 2]>,
    /// ID properties' UI defaults (what the NLA takes for a channel nothing plays), by name.
    #[serde(default)]
    pub custom_defaults: Props,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bone {
    pub name: String,
    pub parent: Option<String>,
    /// Relative to the parent bone (Blender's `Bone.head`, `tail`).
    pub head: [f64; 3],
    pub tail: [f64; 3],
    /// Armature space.
    pub head_local: [f64; 3],
    pub tail_local: [f64; 3],
    pub length: f64,
    /// The 3x3 rest rotation relative to the parent, row-major.
    pub matrix: [f64; 9],
    /// Armature space, row-major.
    pub matrix_local: [f64; 16],
    pub use_connect: bool,
    pub use_inherit_rotation: bool,
    /// `FULL`, `FIX_SHEAR`, `ALIGNED`, `AVERAGE`, `NONE`, `NONE_LEGACY`.
    pub inherit_scale: String,
    pub use_local_location: bool,
    pub use_relative_parent: bool,
    pub use_deform: bool,
    pub use_envelope_multiply: bool,
    pub bbone_segments: i32,
    /// Hidden (`Bone.hide`): not drawn, and left out of the armature object's bounds.
    #[serde(default)]
    pub hide: bool,
    pub custom: Props,
    /// The hard ranges writes to numeric ID properties clamp to (their UI data's `min`, `max`), by name.
    #[serde(default, deserialize_with = "ranges", serialize_with = "write_ranges")]
    pub custom_ranges: HashMap<String, [f64; 2]>,
    /// ID properties' UI defaults (what the NLA takes for a channel nothing plays), by name.
    #[serde(default)]
    pub custom_defaults: Props,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mesh {
    pub name: String,
    pub shape_keys: Option<String>,
    pub vertices: usize,
    /// Its material slots' materials (`mesh.materials`).
    #[serde(default)]
    pub materials: Vec<Option<String>>,
    pub custom: Props,
    /// The hard ranges writes to numeric ID properties clamp to (their UI data's `min`, `max`), by name.
    #[serde(default, deserialize_with = "ranges", serialize_with = "write_ranges")]
    pub custom_ranges: HashMap<String, [f64; 2]>,
    /// ID properties' UI defaults (what the NLA takes for a channel nothing plays), by name.
    #[serde(default)]
    pub custom_defaults: Props,
}

/// A shape key datablock (`Key`): its blocks' settings, not their vertex data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShapeKeys {
    pub name: String,
    /// The mesh, curve or lattice it belongs to.
    pub user: Option<IdRef>,
    pub use_relative: bool,
    pub reference_key: Option<String>,
    pub eval_time: f64,
    pub blocks: Vec<KeyBlock>,
    pub custom: Props,
    /// The hard ranges writes to numeric ID properties clamp to (their UI data's `min`, `max`), by name.
    #[serde(default, deserialize_with = "ranges", serialize_with = "write_ranges")]
    pub custom_ranges: HashMap<String, [f64; 2]>,
    /// ID properties' UI defaults (what the NLA takes for a channel nothing plays), by name.
    #[serde(default)]
    pub custom_defaults: Props,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeyBlock {
    pub name: String,
    pub value: f64,
    pub slider_min: f64,
    pub slider_max: f64,
    pub relative_key: Option<String>,
    pub mute: bool,
    pub interpolation: String,
    pub vertex_group: String,
    pub frame: f64,
}

/// Curve data (`Curve`, `TextCurve`, `SurfaceCurve`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurveData {
    pub name: String,
    /// The RNA type: `Curve`, `TextCurve`, `SurfaceCurve`.
    #[serde(rename = "type")]
    pub kind: String,
    pub shape_keys: Option<String>,
    /// Its material slots' materials (`curve.materials`).
    #[serde(default)]
    pub materials: Vec<Option<String>>,
    /// `bevel_depth`, `extrude`, `dimensions`, `resolution_u`, `twist_mode`...
    pub props: Props,
    pub splines: Vec<Spline>,
    pub custom: Props,
    /// The hard ranges writes to numeric ID properties clamp to (their UI data's `min`, `max`), by name.
    #[serde(default, deserialize_with = "ranges", serialize_with = "write_ranges")]
    pub custom_ranges: HashMap<String, [f64; 2]>,
    /// ID properties' UI defaults (what the NLA takes for a channel nothing plays), by name.
    #[serde(default)]
    pub custom_defaults: Props,
}

impl Generic for CurveData {
    fn props(&self) -> &Props {
        &self.props
    }
    fn label(&self) -> String {
        format!("curve '{}'", self.name)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Spline {
    /// `POLY`, `NURBS`, `BEZIER`.
    #[serde(rename = "type")]
    pub kind: String,
    /// `use_cyclic_u`, `order_u`, `use_endpoint_u`, `resolution_u`...
    pub props: Props,
    /// Poly and NURBS points.
    pub points: Vec<SplinePoint>,
    pub bezier_points: Vec<BezierPoint>,
}

impl Generic for Spline {
    fn props(&self) -> &Props {
        &self.props
    }
    fn label(&self) -> String {
        format!("spline ({})", self.kind)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SplinePoint {
    /// `(x, y, z, w)`: `w` is the NURBS weight.
    pub co: [f64; 4],
    pub radius: f64,
    pub tilt: f64,
    /// The soft body goal weight (`weight_softbody`; Blender 4.2's `SplinePoint.weight` is the NURBS weight, `co[3]`).
    pub weight: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BezierPoint {
    pub co: [f64; 3],
    pub handle_left: [f64; 3],
    pub handle_right: [f64; 3],
    pub handle_left_type: String,
    pub handle_right_type: String,
    pub radius: f64,
    pub tilt: f64,
    /// The soft body goal weight (`weight_softbody`).
    pub weight: f64,
}

/// Camera data, generically: `lens`, `sensor_width`, `sensor_height`, `sensor_fit`, `shift_x`, `shift_y`,
/// `clip_start`, `clip_end`, `type`, `ortho_scale`, `dof` (nested)...
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Camera {
    pub name: String,
    pub props: Props,
    pub custom: Props,
    /// The hard ranges writes to numeric ID properties clamp to (their UI data's `min`, `max`), by name.
    #[serde(default, deserialize_with = "ranges", serialize_with = "write_ranges")]
    pub custom_ranges: HashMap<String, [f64; 2]>,
    /// ID properties' UI defaults (what the NLA takes for a channel nothing plays), by name.
    #[serde(default)]
    pub custom_defaults: Props,
}

impl Generic for Camera {
    fn props(&self) -> &Props {
        &self.props
    }
    fn label(&self) -> String {
        format!("camera '{}'", self.name)
    }
}

/// Light data, generically.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Light {
    pub name: String,
    pub props: Props,
    pub custom: Props,
    /// The hard ranges writes to numeric ID properties clamp to (their UI data's `min`, `max`), by name.
    #[serde(default, deserialize_with = "ranges", serialize_with = "write_ranges")]
    pub custom_ranges: HashMap<String, [f64; 2]>,
    /// ID properties' UI defaults (what the NLA takes for a channel nothing plays), by name.
    #[serde(default)]
    pub custom_defaults: Props,
}

impl Generic for Light {
    fn props(&self) -> &Props {
        &self.props
    }
    fn label(&self) -> String {
        format!("light '{}'", self.name)
    }
}

/// An object's material slot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialSlot {
    /// `OBJECT` or `DATA`: where the slot takes its material from.
    pub link: String,
    pub material: Option<String>,
}

/// A world: every value generically, its node graph in the bake's GRAPH format (`None` without nodes) and the node
/// groups (`{interface, tree}`), images and objects the graph uses.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct World {
    pub name: String,
    pub use_nodes: bool,
    pub color: [f64; 3],
    pub props: Props,
    pub tree: Option<Value>,
    pub groups: Map<String, Value>,
    pub images: Vec<String>,
    pub objects: Vec<String>,
    pub custom: Props,
}

impl Generic for World {
    fn props(&self) -> &Props {
        &self.props
    }
    fn label(&self) -> String {
        format!("world '{}'", self.name)
    }
}

/// A material by name (its settings and graph are the parts' captures).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Material {
    pub name: String,
    pub use_nodes: bool,
    pub custom: Props,
    #[serde(default, deserialize_with = "ranges", serialize_with = "write_ranges")]
    pub custom_ranges: HashMap<String, [f64; 2]>,
    #[serde(default)]
    pub custom_defaults: Props,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Action {
    pub name: String,
    pub id_root: String,
    pub frame_range: [f64; 2],
    pub use_frame_range: bool,
    pub use_cyclic: bool,
    /// Indices into [`Scene::fcurves`].
    pub fcurves: Vec<usize>,
}

/// An F-curve (of an action, of an NLA strip, of a driver); its keys through [`Scene::keys`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FCurve {
    pub data_path: String,
    pub array_index: i32,
    /// `CONSTANT` or `LINEAR`.
    pub extrapolation: String,
    pub mute: bool,
    pub group: Option<String>,
    pub auto_smoothing: String,
    /// Baked samples, not keys (evaluated linearly between them; no keys of their own).
    pub sampled: bool,
    /// `[start, count]` in the key arrays.
    pub keys: [usize; 2],
    /// Start in the handle arrays, for a curve with a key neither constant nor linear.
    /// Keys of its own (a curve written since the scene was read): `keys` is `[0, count]` and `ext` 0 into them.
    #[serde(skip)]
    pub own: Option<Arc<OwnKeys>>,
    pub ext: Option<usize>,
    pub modifiers: Vec<FModifier>,
    /// The curve's DISCRETE_VALUES flag (not in RNA; set by `keyframe_insert` on a boolean or enum property): its
    /// value holds the left key's between keys. Measured by the dump with `FCurve.evaluate`; `None` where it makes no
    /// difference to the values (no segment of differing keys that is not constant) or the path does not resolve.
    #[serde(default)]
    pub discrete: Option<bool>,
    /// The curve's INT_VALUES flag (set by `keyframe_insert` on an integer, boolean or enum property): its value is
    /// rounded half up (`floor(v + 0.5)`). `None` as for `discrete`.
    #[serde(default)]
    pub integer: Option<bool>,
    /// What the property store derives from this record and its keys (`anim`), made once and shared by every version
    /// of the scene that shares the record ([`Scene::patch`], the C interface's `set_keys`); a changed curve is a new
    /// record, made anew.
    #[serde(skip)]
    pub(crate) memo: Memo,
}

/// A value derived once from the record holding it (and the keys at that record's ranges, which a new version of the
/// scene keeps for every curve it does not change). Cloning gives an empty one: a clone is a record to change.
#[derive(Default)]
pub struct Memo(std::sync::OnceLock<Arc<dyn std::any::Any + Send + Sync>>);

impl Clone for Memo {
    fn clone(&self) -> Memo {
        Memo::default()
    }
}

/// Derived data: no part of a record's value.
impl PartialEq for Memo {
    fn eq(&self, _: &Memo) -> bool {
        true
    }
}

impl std::fmt::Debug for Memo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Memo")
    }
}

impl Memo {
    /// The value, made by `make` on first use (one kind of value per memo).
    pub(crate) fn get_or_init<T: std::any::Any + Send + Sync>(&self, make: impl FnOnce() -> T) -> &T {
        self.0.get_or_init(|| Arc::new(make())).downcast_ref::<T>().expect("a memo holds one kind of value")
    }
}

/// Which datablock animation data belongs to.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Owner {
    /// The `bpy.data` collection: `objects`, `cameras`, `curves`, `shape_keys`, `materials`, `node_groups`,
    /// `scenes`...
    pub collection: String,
    pub name: String,
    /// `node_tree`: the node tree embedded in that datablock (a material's).
    pub embedded: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimData {
    pub owner: Owner,
    pub action: Option<String>,
    pub action_blend_type: String,
    pub action_extrapolation: String,
    pub action_influence: f64,
    pub use_nla: bool,
    pub use_tweak_mode: bool,
    /// Bottom to top.
    pub nla_tracks: Vec<NlaTrack>,
    pub drivers: Vec<Driver>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NlaTrack {
    pub name: String,
    pub mute: bool,
    pub is_solo: bool,
    pub strips: Vec<NlaStrip>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NlaStrip {
    pub name: String,
    /// `CLIP`, `TRANSITION`, `META`, `SOUND`.
    #[serde(rename = "type")]
    pub kind: String,
    pub frame_start: f64,
    pub frame_end: f64,
    pub action_frame_start: f64,
    pub action_frame_end: f64,
    pub scale: f64,
    pub repeat: f64,
    pub blend_type: String,
    pub extrapolation: String,
    pub blend_in: f64,
    pub blend_out: f64,
    pub use_auto_blend: bool,
    pub influence: f64,
    pub use_animated_influence: bool,
    pub strip_time: f64,
    pub use_animated_time: bool,
    pub use_animated_time_cyclic: bool,
    pub use_reverse: bool,
    pub mute: bool,
    pub use_sync_length: bool,
    pub action: Option<String>,
    /// The strip's own curves (`influence`, `strip_time`): indices into [`Scene::fcurves`].
    pub fcurves: Vec<usize>,
    pub modifiers: Vec<FModifier>,
    /// A meta strip's strips.
    pub strips: Vec<NlaStrip>,
    pub props: Props,
}

impl Generic for NlaStrip {
    fn props(&self) -> &Props {
        &self.props
    }
    fn label(&self) -> String {
        format!("NLA strip '{}'", self.name)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Driver {
    /// Its F-curve (path, index, keys and modifiers mapping the driver's value): an index into [`Scene::fcurves`].
    pub fcurve: usize,
    /// `AVERAGE`, `SUM`, `SCRIPTED`, `MIN`, `MAX`.
    #[serde(rename = "type")]
    pub kind: String,
    pub expression: String,
    pub use_self: bool,
    pub is_valid: bool,
    /// Whether Blender's own simple evaluator runs the expression (else Python does). `None` (`null` in the file):
    /// unknown, a driver a stage made natively; the reader decides by its own parse.
    #[serde(default)]
    pub is_simple_expression: Option<bool>,
    pub variables: Vec<DriverVar>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DriverVar {
    pub name: String,
    /// `SINGLE_PROP`, `TRANSFORMS`, `ROTATION_DIFF`, `LOC_DIFF`, `CONTEXT_PROP`.
    #[serde(rename = "type")]
    pub kind: String,
    pub targets: Vec<DriverTarget>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DriverTarget {
    pub id: Option<IdRef>,
    pub data_path: String,
    pub bone_target: String,
    pub transform_type: String,
    pub transform_space: String,
    pub rotation_mode: String,
    /// A `SINGLE_PROP` target's value as saved (what the path resolved to in Blender), else `null`.
    pub value: Option<Val>,
    /// The rest (`context_property`, `use_fallback_value`, `fallback_value`...).
    #[serde(flatten)]
    pub props: Props,
}

impl Generic for DriverTarget {
    fn props(&self) -> &Props {
        &self.props
    }
    fn label(&self) -> String {
        format!("driver target '{}'", self.data_path)
    }
}

/// A key's interpolation (to the next key), Blender's codes (`eBezTriple_Interpolation`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Interp {
    Constant = 0,
    Linear = 1,
    Bezier = 2,
    Back = 3,
    Bounce = 4,
    Circ = 5,
    Cubic = 6,
    Elastic = 7,
    Expo = 8,
    Quad = 9,
    Quart = 10,
    Quint = 11,
    Sine = 12,
}

const INTERP: [(&str, Interp); 13] = [
    ("CONSTANT", Interp::Constant),
    ("LINEAR", Interp::Linear),
    ("BEZIER", Interp::Bezier),
    ("BACK", Interp::Back),
    ("BOUNCE", Interp::Bounce),
    ("CIRC", Interp::Circ),
    ("CUBIC", Interp::Cubic),
    ("ELASTIC", Interp::Elastic),
    ("EXPO", Interp::Expo),
    ("QUAD", Interp::Quad),
    ("QUART", Interp::Quart),
    ("QUINT", Interp::Quint),
    ("SINE", Interp::Sine),
];

impl Interp {
    pub fn from_code(c: u8) -> Result<Interp> {
        INTERP.get(c as usize).map(|&(_, i)| i).ok_or_else(|| anyhow!("unknown key interpolation code {c}"))
    }
}

/// An eased key's easing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Easing {
    Auto = 0,
    In = 1,
    Out = 2,
    InOut = 3,
}

const EASING: [(&str, Easing); 4] =
    [("AUTO", Easing::Auto), ("EASE_IN", Easing::In), ("EASE_OUT", Easing::Out), ("EASE_IN_OUT", Easing::InOut)];

impl Easing {
    pub fn from_code(c: u8) -> Result<Easing> {
        EASING.get(c as usize).map(|&(_, e)| e).ok_or_else(|| anyhow!("unknown key easing code {c}"))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum HandleType {
    Free = 0,
    Auto = 1,
    Vector = 2,
    Aligned = 3,
    AutoClamped = 4,
}

const HANDLE: [(&str, HandleType); 5] = [
    ("FREE", HandleType::Free),
    ("AUTO", HandleType::Auto),
    ("VECTOR", HandleType::Vector),
    ("ALIGNED", HandleType::Aligned),
    ("AUTO_CLAMPED", HandleType::AutoClamped),
];

impl HandleType {
    pub fn from_code(c: u8) -> Result<HandleType> {
        HANDLE.get(c as usize).map(|&(_, h)| h).ok_or_else(|| anyhow!("unknown key handle type code {c}"))
    }
}

/// An immutable array the scene reads: its own (`From<Vec<T>>`, as [`Scene::read`] makes it) or memory another owner
/// keeps alive for as long as the scene shares it (any `AsRef<[T]>`: the C interface's view of a caller's arrays).
/// Derefs to `[T]` (its own without a dynamic call: the evaluator's key reads); cloning shares it.
#[derive(Clone)]
pub struct Shared<T: 'static>(Store<T>);

#[derive(Clone)]
enum Store<T: 'static> {
    Own(Arc<Vec<T>>),
    /// A file's bytes, and them as `T`: the slice lives as long as the mapping beside it.
    Mapped(&'static [T], #[allow(dead_code)] Arc<memmap2::Mmap>),
    Other(Arc<dyn AsRef<[T]> + Send + Sync>),
}

impl<T: 'static> Shared<T> {
    pub fn new(data: impl AsRef<[T]> + Send + Sync + 'static) -> Self {
        Self(Store::Other(Arc::new(data)))
    }
}

impl<T: 'static> From<Vec<T>> for Shared<T> {
    fn from(v: Vec<T>) -> Self {
        Self(Store::Own(Arc::new(v)))
    }
}

impl<T: 'static> Default for Shared<T> {
    fn default() -> Self {
        Vec::new().into()
    }
}

impl<T: 'static> std::ops::Deref for Shared<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        match &self.0 {
            Store::Own(v) => v,
            Store::Mapped(v, _) => v,
            Store::Other(o) => (**o).as_ref(),
        }
    }
}

impl<T: 'static> std::fmt::Debug for Shared<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{} items]", self.len())
    }
}

/// Every F-curve's keys, as stored (Blender's 32-bit floats).
#[derive(Debug, Clone, Default)]
pub struct Keys {
    pub frame: Shared<f32>,
    pub value: Shared<f32>,
    /// [`Interp`] codes.
    pub interp: Shared<u8>,
    /// Per key of a curve with `ext`: handle left x, y, handle right x, y, back, amplitude, period.
    pub ext_f32: Shared<[f32; 7]>,
    /// Per key of a curve with `ext`: handle left type, handle right type ([`HandleType`]), easing ([`Easing`]).
    pub ext_u8: Shared<[u8; 3]>,
}

/// A curve's own keys, as structure of arrays; `ext_f32` and `ext_u8` are empty while every key is constant or linear.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OwnKeys {
    pub frame: Vec<f32>,
    pub value: Vec<f32>,
    /// [`Interp`] codes.
    pub interp: Vec<u8>,
    /// As [`Keys::ext_f32`].
    pub ext_f32: Vec<[f32; 7]>,
    /// As [`Keys::ext_u8`].
    pub ext_u8: Vec<[u8; 3]>,
}

/// One curve's keys, as slices.
#[derive(Debug, Clone, Copy)]
pub struct CurveKeys<'a> {
    pub frame: &'a [f32],
    pub value: &'a [f32],
    /// [`Interp`] codes ([`Interp::from_code`]).
    pub interp: &'a [u8],
    /// Handles and easing, for a curve with a key neither constant nor linear.
    pub ext: Option<KeyExt<'a>>,
}

impl CurveKeys<'_> {
    pub fn len(&self) -> usize {
        self.frame.len()
    }
    pub fn is_empty(&self) -> bool {
        self.frame.is_empty()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct KeyExt<'a> {
    pub f32: &'a [[f32; 7]],
    pub u8: &'a [[u8; 3]],
}

impl KeyExt<'_> {
    /// Key `i`'s left handle `(frame, value)`.
    pub fn handle_left(&self, i: usize) -> [f32; 2] {
        [self.f32[i][0], self.f32[i][1]]
    }
    pub fn handle_right(&self, i: usize) -> [f32; 2] {
        [self.f32[i][2], self.f32[i][3]]
    }
    pub fn back(&self, i: usize) -> f32 {
        self.f32[i][4]
    }
    pub fn amplitude(&self, i: usize) -> f32 {
        self.f32[i][5]
    }
    pub fn period(&self, i: usize) -> f32 {
        self.f32[i][6]
    }
    pub fn handle_types(&self, i: usize) -> Result<[HandleType; 2]> {
        Ok([HandleType::from_code(self.u8[i][0])?, HandleType::from_code(self.u8[i][1])?])
    }
    pub fn easing(&self, i: usize) -> Result<Easing> {
        Easing::from_code(self.u8[i][2])
    }
}

/// A saved scene, read from its scene file.
#[derive(Debug, Clone)]
pub struct Scene {
    pub dir: PathBuf,
    /// The Blender that wrote it, and the `.blend` it was read from.
    pub blender: String,
    pub file: String,
    pub scene: SceneInfo,
    pub collections: Vec<Arc<Collection>>,
    pub view_layers: Vec<Arc<ViewLayer>>,
    /// Every object of the file (`in_scene` marks the scene's).
    pub objects: Vec<Arc<Object>>,
    pub armatures: Vec<Arc<Armature>>,
    pub meshes: Vec<Arc<Mesh>>,
    pub shape_keys: Vec<Arc<ShapeKeys>>,
    pub curves: Vec<Arc<CurveData>>,
    pub cameras: Vec<Arc<Camera>>,
    pub lights: Vec<Arc<Light>>,
    /// The file's worlds (the scene's is `scene.world`) and materials by name.
    pub worlds: Vec<Arc<World>>,
    pub materials: Vec<Arc<Material>>,
    pub actions: Vec<Arc<Action>>,
    /// Every datablock's animation data (action, NLA, drivers).
    pub anim: Vec<Arc<AnimData>>,
    pub fcurves: Vec<Arc<FCurve>>,
    pub keys: Keys,
    /// Images parts brought: their files by name.
    pub image_files: Map<String, Value>,
    /// mmd_tools' material numbers by material.
    pub material_ids: Map<String, Value>,
    pub node_groups: Vec<String>,
    pub images: Vec<String>,
    /// Every record's index by name, a table a kind; versions share those they do not change.
    names: [Arc<HashMap<String, usize>>; Kind::COUNT],
    anim_by_owner: Arc<HashMap<Owner, usize>>,
}

#[derive(Deserialize)]
struct ArraySpec {
    file: String,
    dtype: String,
    shape: Vec<usize>,
}

#[derive(Deserialize)]
struct Arrays {
    key_frame: ArraySpec,
    key_value: ArraySpec,
    key_interp: ArraySpec,
    key_ext_f32: ArraySpec,
    key_ext_u8: ArraySpec,
}

#[derive(Deserialize)]
struct Enums {
    interpolation: HashMap<String, u8>,
    easing: HashMap<String, u8>,
    handle_type: HashMap<String, u8>,
}

struct Doc {
    format: u32,
    blender: String,
    file: String,
    enums: Enums,
    scene: SceneInfo,
    collections: Vec<Collection>,
    view_layers: Vec<ViewLayer>,
    objects: Vec<Object>,
    armatures: Vec<Armature>,
    meshes: Vec<Mesh>,
    shape_keys: Vec<ShapeKeys>,
    curves: Vec<CurveData>,
    cameras: Vec<Camera>,
    lights: Vec<Light>,
    worlds: Vec<World>,
    materials: Vec<Material>,
    actions: Vec<Action>,
    anim: Vec<AnimData>,
    fcurves: Vec<FCurve>,
    arrays: Arrays,
    image_files: Map<String, Value>,
    material_ids: Map<String, Value>,
    node_groups: Vec<String>,
    images: Vec<String>,
}

/// `scene.json` with its long lists cut into records, which every core then reads.
#[derive(Deserialize)]
struct RawDoc<'a> {
    format: u32,
    blender: String,
    file: String,
    enums: Enums,
    scene: SceneInfo,
    collections: Vec<Collection>,
    view_layers: Vec<ViewLayer>,
    #[serde(borrow, default)]
    objects: Vec<&'a RawValue>,
    #[serde(borrow, default)]
    armatures: Vec<&'a RawValue>,
    #[serde(borrow, default)]
    meshes: Vec<&'a RawValue>,
    #[serde(borrow, default)]
    shape_keys: Vec<&'a RawValue>,
    #[serde(borrow, default)]
    curves: Vec<&'a RawValue>,
    #[serde(borrow, default)]
    cameras: Vec<&'a RawValue>,
    lights: Vec<Light>,
    #[serde(default)]
    worlds: Vec<World>,
    #[serde(borrow, default)]
    materials: Vec<&'a RawValue>,
    #[serde(borrow, default)]
    actions: Vec<&'a RawValue>,
    #[serde(borrow, default)]
    anim: Vec<&'a RawValue>,
    #[serde(borrow, default)]
    fcurves: Vec<&'a RawValue>,
    arrays: Arrays,
    #[serde(default)]
    image_files: Map<String, Value>,
    #[serde(default)]
    material_ids: Map<String, Value>,
    #[serde(default)]
    node_groups: Vec<String>,
    #[serde(default)]
    images: Vec<String>,
}

impl Doc {
    fn parse(text: &[u8]) -> serde_json::Result<Doc> {
        fn each<T: serde::de::DeserializeOwned + Send>(v: &[&RawValue]) -> serde_json::Result<Vec<T>> {
            v.par_iter().with_min_len(16).map(|r| serde_json::from_str(r.get())).collect()
        }
        let raw: RawDoc = serde_json::from_slice(text)?;
        let ((objects, (armatures, fcurves)), ((anim, actions), ((meshes, materials), (shape_keys, (curves, cameras))))) = rayon::join(
            || rayon::join(|| each(&raw.objects), || rayon::join(|| each(&raw.armatures), || each(&raw.fcurves))),
            || {
                rayon::join(
                    || rayon::join(|| each(&raw.anim), || each(&raw.actions)),
                    || {
                        rayon::join(
                            || rayon::join(|| each(&raw.meshes), || each(&raw.materials)),
                            || rayon::join(|| each(&raw.shape_keys), || rayon::join(|| each(&raw.curves), || each(&raw.cameras))),
                        )
                    },
                )
            },
        );
        Ok(Doc {
            format: raw.format,
            blender: raw.blender,
            file: raw.file,
            enums: raw.enums,
            scene: raw.scene,
            collections: raw.collections,
            view_layers: raw.view_layers,
            objects: objects?,
            armatures: armatures?,
            meshes: meshes?,
            shape_keys: shape_keys?,
            curves: curves?,
            cameras: cameras?,
            lights: raw.lights,
            worlds: raw.worlds,
            materials: materials?,
            actions: actions?,
            anim: anim?,
            fcurves: fcurves?,
            arrays: raw.arrays,
            image_files: raw.image_files,
            material_ids: raw.material_ids,
            node_groups: raw.node_groups,
            images: raw.images,
        })
    }
}

/// The file's codes must be ours (they are Blender's DNA values, stable; a mismatch is a different format).
fn check_codes<T: Copy + Into<u8>>(what: &str, file: &HashMap<String, u8>, ours: &[(&str, T)]) -> Result<()> {
    for &(name, v) in ours {
        let code: u8 = v.into();
        ensure!(
            file.get(name) == Some(&code),
            "scene file: {what} '{name}' has code {:?}, the reader expects {code}",
            file.get(name)
        );
    }
    ensure!(file.len() == ours.len(), "scene file: {what} has codes the reader does not know: {file:?}");
    Ok(())
}

impl From<Interp> for u8 {
    fn from(v: Interp) -> u8 {
        v as u8
    }
}
impl From<Easing> for u8 {
    fn from(v: Easing) -> u8 {
        v as u8
    }
}
impl From<HandleType> for u8 {
    fn from(v: HandleType) -> u8 {
        v as u8
    }
}

/// A raw little-endian array of `T` (`elems` scalars of `dtype` each) named by `spec`, checked against its shape: the file
/// as it lies on the disk, of which only what is looked at is read.
fn read_array<T: bytemuck::Pod>(dir: &Path, spec: &ArraySpec, dtype: &str, elems: usize) -> Result<Shared<T>> {
    ensure!(cfg!(target_endian = "little"), "scene file: arrays are little-endian");
    ensure!(spec.dtype == dtype, "scene file: {} is {}, not {dtype}", spec.file, spec.dtype);
    let rows = spec.shape.first().copied().unwrap_or(0);
    let per: usize = spec.shape[1..].iter().product();
    ensure!(per == elems, "scene file: {} has shape {:?}, not [N, {elems}]", spec.file, spec.shape);
    let path = dir.join(&spec.file);
    let f = File::open(&path).with_context(|| format!("scene file: {}", path.display()))?;
    let want = rows * std::mem::size_of::<T>();
    let len = f.metadata()?.len() as usize;
    ensure!(len == want, "scene file: {} is {len} bytes, its shape {:?} makes {want}", spec.file, spec.shape);
    if rows == 0 {
        return Ok(Shared::default());
    }
    // SAFETY: a scene's arrays are written once, into a folder of their own that then takes the old one's place; what a
    // reader has mapped stays as it was
    let map = Arc::new(unsafe { memmap2::Mmap::map(&f) }.with_context(|| format!("scene file: {}", path.display()))?);
    let v: &[T] = bytemuck::try_cast_slice(&map).map_err(|e| anyhow!("scene file: {}: {e}", path.display()))?;
    // SAFETY: the bytes stand still while the mapping lives, and `Store` keeps it beside the slice
    let v = unsafe { std::slice::from_raw_parts(v.as_ptr(), v.len()) };
    Ok(Shared(Store::Mapped(v, map)))
}

/// The key arrays `a` names, in `dir`.
fn read_keys(dir: &Path, a: &Arrays) -> Result<Keys> {
    let ((frame, value), (interp, (ext_f32, ext_u8))) = rayon::join(
        || rayon::join(|| read_array(dir, &a.key_frame, "float32", 1), || read_array(dir, &a.key_value, "float32", 1)),
        || {
            rayon::join(
                || read_array(dir, &a.key_interp, "uint8", 1),
                || (read_array(dir, &a.key_ext_f32, "float32", 7), read_array(dir, &a.key_ext_u8, "uint8", 3)),
            )
        },
    );
    Ok(Keys { frame: frame?, value: value?, interp: interp?, ext_f32: ext_f32?, ext_u8: ext_u8? })
}

fn check_strip_curves(strips: &[NlaStrip], n: usize) -> Result<()> {
    for s in strips {
        ensure!(s.fcurves.iter().all(|&i| i < n), "scene file: strip '{}' names an F-curve out of range", s.name);
        check_strip_curves(&s.strips, n)?;
    }
    Ok(())
}

/// Records as a scene holds them: each behind its own `Arc`, which versions of the scene share.
fn shared<T>(v: Vec<T>) -> Vec<Arc<T>> {
    v.into_iter().map(Arc::new).collect()
}

impl Scene {
    /// Reads the scene file in `dir` (`scene.json` and its arrays), checking every index and size it holds.
    pub fn read(dir: impl AsRef<Path>) -> Result<Scene> {
        let dir = dir.as_ref();
        let json_path = dir.join("scene.json");
        let text = std::fs::read(&json_path).with_context(|| format!("scene file: {}", json_path.display()))?;
        let doc = Doc::parse(&text).with_context(|| format!("scene file: {}", json_path.display()))?;
        let keys = read_keys(dir, &doc.arrays)?;
        Self::build(dir, doc, keys)
    }

    /// A scene from `scene.json`'s text and its key arrays already in memory (each as long as the shape `arrays`
    /// gives it), checked as [`Scene::read`] checks a file. `dir` is the folder the scene's relative paths are of.
    pub fn from_json(dir: impl AsRef<Path>, text: &[u8], keys: Keys) -> Result<Scene> {
        let doc = Doc::parse(text).context("scene file: scene.json text")?;
        let a = &doc.arrays;
        for (spec, dtype, elems, len) in [
            (&a.key_frame, "float32", 1, keys.frame.len()),
            (&a.key_value, "float32", 1, keys.value.len()),
            (&a.key_interp, "uint8", 1, keys.interp.len()),
            (&a.key_ext_f32, "float32", 7, keys.ext_f32.len()),
            (&a.key_ext_u8, "uint8", 3, keys.ext_u8.len()),
        ] {
            ensure!(spec.dtype == dtype, "scene file: {} is {}, not {dtype}", spec.file, spec.dtype);
            let per: usize = spec.shape.get(1..).map_or(1, |s| s.iter().product());
            ensure!(
                spec.shape.first() == Some(&len) && per == elems,
                "scene file: {} has shape {:?}, the array given is [{len}, {elems}]",
                spec.file,
                spec.shape
            );
        }
        Self::build(dir.as_ref(), doc, keys)
    }

    fn build(dir: &Path, doc: Doc, keys: Keys) -> Result<Scene> {
        ensure!(doc.format == FORMAT, "scene file: format {}, the reader reads {FORMAT}", doc.format);
        check_codes("interpolation", &doc.enums.interpolation, &INTERP)?;
        check_codes("easing", &doc.enums.easing, &EASING)?;
        check_codes("handle type", &doc.enums.handle_type, &HANDLE)?;

        let n = keys.frame.len();
        ensure!(
            keys.value.len() == n && keys.interp.len() == n && keys.ext_f32.len() == keys.ext_u8.len(),
            "scene file: key arrays of different lengths"
        );
        for fc in &doc.fcurves {
            let [start, count] = fc.keys;
            ensure!(start + count <= n, "scene file: F-curve '{}' keys out of range", fc.data_path);
            if let Some(e) = fc.ext {
                ensure!(e + count <= keys.ext_f32.len(), "scene file: F-curve '{}' handles out of range", fc.data_path);
            }
        }
        let nf = doc.fcurves.len();
        for act in &doc.actions {
            ensure!(act.fcurves.iter().all(|&i| i < nf), "scene file: action '{}' names an F-curve out of range", act.name);
        }
        for ad in &doc.anim {
            ensure!(ad.drivers.iter().all(|d| d.fcurve < nf), "scene file: a driver of '{}' out of range", ad.owner.name);
            for t in &ad.nla_tracks {
                check_strip_curves(&t.strips, nf)?;
            }
        }

        let mut anim_by_owner = HashMap::new();
        for (i, ad) in doc.anim.iter().enumerate() {
            ensure!(anim_by_owner.insert(ad.owner.clone(), i).is_none(), "scene file: two animation data of {:?}", ad.owner);
        }

        let mut sc = Scene {
            dir: dir.to_path_buf(),
            blender: doc.blender,
            file: doc.file,
            scene: doc.scene,
            collections: shared(doc.collections),
            view_layers: shared(doc.view_layers),
            objects: shared(doc.objects),
            armatures: shared(doc.armatures),
            meshes: shared(doc.meshes),
            shape_keys: shared(doc.shape_keys),
            curves: shared(doc.curves),
            cameras: shared(doc.cameras),
            lights: shared(doc.lights),
            worlds: shared(doc.worlds),
            materials: shared(doc.materials),
            actions: shared(doc.actions),
            anim: shared(doc.anim),
            fcurves: shared(doc.fcurves),
            keys,
            image_files: doc.image_files,
            material_ids: doc.material_ids,
            node_groups: doc.node_groups,
            images: doc.images,
            names: Default::default(),
            anim_by_owner: Arc::new(anim_by_owner),
        };
        sc.index_names("scene file")?;
        Ok(sc)
    }

    fn find(&self, kind: Kind, name: &str) -> Result<usize> {
        self.names[kind as usize]
            .get(name)
            .copied()
            .ok_or_else(|| anyhow!("scene file: no {kind:?} named '{name}'"))
    }

    pub fn object(&self, name: &str) -> Result<&Object> {
        Ok(&self.objects[self.find(Kind::Object, name)?])
    }
    pub fn armature(&self, name: &str) -> Result<&Armature> {
        Ok(&self.armatures[self.find(Kind::Armature, name)?])
    }
    pub fn mesh(&self, name: &str) -> Result<&Mesh> {
        Ok(&self.meshes[self.find(Kind::Mesh, name)?])
    }
    pub fn shape_keys_named(&self, name: &str) -> Result<&ShapeKeys> {
        Ok(&self.shape_keys[self.find(Kind::ShapeKeys, name)?])
    }
    pub fn curve(&self, name: &str) -> Result<&CurveData> {
        Ok(&self.curves[self.find(Kind::Curve, name)?])
    }
    pub fn camera(&self, name: &str) -> Result<&Camera> {
        Ok(&self.cameras[self.find(Kind::Camera, name)?])
    }
    pub fn light(&self, name: &str) -> Result<&Light> {
        Ok(&self.lights[self.find(Kind::Light, name)?])
    }
    pub fn action(&self, name: &str) -> Result<&Action> {
        Ok(&self.actions[self.find(Kind::Action, name)?])
    }

    /// The animation data of datablock `name` of `bpy.data.<collection>` (`embedded`: its `node_tree`'s), if it has.
    pub fn anim_of(&self, collection: &str, name: &str, embedded: Option<&str>) -> Option<&AnimData> {
        let owner =
            Owner { collection: collection.to_string(), name: name.to_string(), embedded: embedded.map(str::to_string) };
        self.anim_by_owner.get(&owner).map(|&i| &*self.anim[i])
    }

    /// The shape key datablock of an object's data (a mesh's or a curve's), if it has one.
    pub fn shape_keys_of(&self, object: &Object) -> Result<Option<&ShapeKeys>> {
        let Some(data) = &object.data else { return Ok(None) };
        let key = match object.kind.as_str() {
            "MESH" => &self.mesh(data)?.shape_keys,
            "CURVE" | "SURFACE" | "FONT" => &self.curve(data)?.shape_keys,
            _ => return Ok(None),
        };
        key.as_deref().map(|k| self.shape_keys_named(k)).transpose()
    }

    /// F-curve `i`'s keys as slices.
    pub fn keys(&self, i: usize) -> CurveKeys<'_> {
        self.curve_keys(&self.fcurves[i])
    }

    pub fn curve_keys<'s>(&'s self, fc: &'s FCurve) -> CurveKeys<'s> {
        if let Some(k) = &fc.own {
            return CurveKeys {
                frame: &k.frame,
                value: &k.value,
                interp: &k.interp,
                ext: fc.ext.map(|_| KeyExt { f32: &k.ext_f32, u8: &k.ext_u8 }),
            };
        }
        let [s, n] = fc.keys;
        let k = &self.keys;
        CurveKeys {
            frame: &k.frame[s..s + n],
            value: &k.value[s..s + n],
            interp: &k.interp[s..s + n],
            ext: fc.ext.map(|e| KeyExt { f32: &k.ext_f32[e..e + n], u8: &k.ext_u8[e..e + n] }),
        }
    }
}
