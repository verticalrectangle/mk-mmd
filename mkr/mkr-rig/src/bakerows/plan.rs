//! Which rows a bake writes and where each one's values come from in the scene ([`Plan`]); read off an existing
//! bake by the names it gives ([`Plan::from_bake`]) or made by hand.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, bail, ensure, Context, Result};
use serde_json::Value;

use super::byframe::{ByFrame, Make, RibbonAttr, CACHE_VALUES, RIBBON_INPUTS};
use super::json::J;
use super::source::object_index;
use crate::anim::Animation;
use crate::math::{mat4_rows, DMat4};
use crate::scene::{Generic, NlaStrip, Object, Owner, Props, Scene};

/// Where one value of a row comes from.
#[derive(Debug, Clone, PartialEq)]
pub enum Src {
    /// Not animated: the scene's stored value.
    Const(f64),
    /// Animated or driven: `Frame::slots[i]`.
    Slot(usize),
    /// Animated, and the plan was made without the property store that evaluates it: the record's rows are copied
    /// from the source bake and the report names them (why).
    Unfed(String),
}

/// The rows a bake's walk writes. Indices of objects are into `Scene::objects`; `order` is where the record's rows
/// go in bake.bin (the source bake's offset, so Blender's layout is kept; records of equal order keep the plan's
/// order, which by hand is Blender's: joints, nodes, cameras, by-frame geometry, tints, the lit section's meshes,
/// points, lights, cameras, sockets, objects).
#[derive(Debug, Clone, Default)]
pub struct Plan {
    /// Blender frame of row 0 (bake.json `frame0`).
    pub frame0: f64,
    /// Rows a per-frame array has (bake.json `frames`).
    pub frames: usize,
    /// The project's outputs (bake.json `outputs`): name and picture size (w, h px) where it has one.
    pub outputs: Vec<(String, Option<[f64; 2]>)>,
    pub armatures: Vec<Joints>,
    pub nodes: Vec<Node>,
    pub cameras: Vec<Camera>,
    pub by_frame: Vec<ByFrame>,
    pub tints: Vec<Tint>,
    pub shows: Vec<Shows>,
    pub lit_meshes: Vec<LitMesh>,
    pub points: Vec<Point>,
    pub lights: Vec<Light>,
    pub lit_cameras: Vec<LitCamera>,
    pub sockets: Vec<Socket>,
    pub lit_objects: Vec<LitObject>,
    /// The freezes (bake.json `freezes`): Blender frames `[f0, f1)` that hold the world on `f0`
    /// ([`Frozen`](super::Frozen)).
    pub freezes: Vec<[f64; 2]>,
    /// The plan of cameras alone ([`Plan::only_cameras`]): a bake written from it holds bake.bin and bake.json, the
    /// rows of its cameras, and the frames are evaluated as far as those cameras and the clip search need.
    pub rows_only: bool,
}

/// `joints/NAME`: `gl(W P B⁻¹ W⁻¹)` per bone.
#[derive(Debug, Clone)]
pub struct Joints {
    pub name: String,
    pub object: usize,
    /// Per joint (bake.json `bones` order): the bone's index in `Frame::bones` of its armature.
    pub bones: Vec<usize>,
    /// Per joint: `bone.matrix_local⁻¹`.
    pub rest_inv: Vec<DMat4>,
    pub order: u64,
}

/// A mesh of scene.glb: `nodes/NAME` (`gl(W)`, or `gl(W_k)·gl(W_0)⁻¹` for world-space vertices; held once when it
/// does not move), `shown/NAME` (when some frame hides it), `morphs/NAME`.
#[derive(Debug, Clone)]
pub struct Node {
    pub name: String,
    pub object: usize,
    /// Its vertices were exported where they stood on frame0 (bake.json `vertices: "world"`).
    pub world: bool,
    pub morphs: Option<Morphs>,
    pub order: u64,
}

/// Every key block's value but the first.
#[derive(Debug, Clone)]
pub struct Morphs {
    /// Index into `Scene::shape_keys`.
    pub key: usize,
    pub count: usize,
}

/// `cameras/NAME` (`affine(gl(W))`, lens, shift x, y) and `camera_clip/NAME`.
#[derive(Debug, Clone)]
pub struct Camera {
    pub name: String,
    pub object: usize,
    pub order: u64,
    /// `clip_start` per frame where the clip stage's search keyed the camera's data (`bakerows::clipwalk`): its
    /// `camera_clip` row's first column; `None`: the scene's own clip_start on each frame.
    pub clip: Option<Vec<f32>>,
}

/// What a plan is made with besides the bake and the scene ([`Plan::from_bake`]).
#[derive(Debug, Clone, Default)]
pub struct Inputs<'a> {
    /// The property store the slots of a [`Frames`](super::Frames) come from; without it an animated property is
    /// [`Src::Unfed`].
    pub anim: Option<&'a Animation<'a>>,
    /// Per armature object, a point expression's bone names that are not the bone's own (mk's semantic names
    /// `wrist.L`, PMX names) to the bone's (what `mkmmd.core.bonemap` resolves).
    pub bone_names: HashMap<String, HashMap<String, String>>,
    /// A folder of mesh dumps (`mkmmd/blender/mesh_dump.py`) by object name: the base meshes of by-frame meshes played
    /// from a point cache, a ribbon's centre line, the evaluated mesh of a mesh whose modifiers make the same mesh on
    /// every frame (its mesh.json marked `"evaluated": true`).
    pub meshes: Option<PathBuf>,
    /// `(old, new)` prefixes of a mesh cache's file path (a project moved since the scene was saved).
    pub remap: Vec<(String, String)>,
    /// Per ribbon object its tree's constants ([`read_members_in`]: the assembler's `members_in.json`).
    pub ribbons: HashMap<String, RibbonTree>,
    /// Per by-frame lit mesh what its materials read (bake_lit `_reads`: `attr:NAME`, `uv:`...), beside the keys of
    /// the source bake's geometries ([`read_members_in`]).
    pub reads: HashMap<String, Vec<String>>,
}

/// A ribbon's node tree (`ribbon_nodes.tree`) as the plan is given it: its constants, the modifier running it and
/// the modifier's property ids of the tree's inputs ([`RIBBON_INPUTS`] order).
#[derive(Debug, Clone)]
pub struct RibbonTree {
    pub settings: crate::ribbonmesh::Settings,
    pub modifier: String,
    pub inputs: [String; 3],
}

/// What the assembler gives the walk in `members_in.json` (the source bake's folder; nothing without the file or
/// the keys) into `inputs`: `"ribbons": {object: {resolution, half, aspect, spacing, near, cap, cap_cuts, materials,
/// inputs: {Grow, Tail, Thick: id}, modifier}}` ([`Inputs::ribbons`]), `"reads": {object: [key, ...]}`
/// ([`Inputs::reads`]).
pub fn read_members_in(src: &Path, inputs: &mut Inputs) -> Result<()> {
    let path = src.join("members_in.json");
    if !path.is_file() {
        return Ok(());
    }
    let doc: Value = serde_json::from_slice(&std::fs::read(&path)?).with_context(|| format!("{}", path.display()))?;
    for (name, r) in doc.get("reads").and_then(Value::as_object).into_iter().flatten() {
        let keys = r.as_array().and_then(|a| a.iter().map(|k| k.as_str().map(str::to_string)).collect::<Option<Vec<_>>>());
        let keys = keys.ok_or_else(|| anyhow!("{}: reads of '{name}' are not a list of strings", path.display()))?;
        inputs.reads.insert(name.clone(), keys);
    }
    let out = &mut inputs.ribbons;
    let Some(rs) = doc.get("ribbons").and_then(Value::as_object) else { return Ok(()) };
    for (name, r) in rs {
        let what = || format!("{}: ribbon '{name}'", path.display());
        let f = |k: &str| r.get(k).and_then(Value::as_f64).ok_or_else(|| anyhow!("{}: no number '{k}'", what()));
        let u = |k: &str| r.get(k).and_then(Value::as_u64).ok_or_else(|| anyhow!("{}: no whole number '{k}'", what()));
        let id = |k: &str| {
            r.get("inputs").and_then(|i| i.get(k)).and_then(Value::as_str).map(str::to_string)
                .ok_or_else(|| anyhow!("{}: no inputs.{k}", what()))
        };
        let settings = crate::ribbonmesh::Settings {
            resolution: u("resolution")? as usize,
            half: f("half")?,
            aspect: f("aspect")?,
            spacing: f("spacing")?,
            near: f("near")?,
            cap: f("cap")?,
            cap_cuts: u("cap_cuts")? as u32,
            materials: u("materials")? as usize,
        };
        let modifier = r.get("modifier").and_then(Value::as_str).unwrap_or("Ribbon").to_string();
        let inputs = [id(RIBBON_INPUTS[0])?, id(RIBBON_INPUTS[1])?, id(RIBBON_INPUTS[2])?];
        out.insert(name.clone(), RibbonTree { settings, modifier, inputs });
    }
    Ok(())
}

/// A mesh dump's own fields beyond what `meshcache::Mesh` reads: its `evaluated` mark and its attributes' arrays.
pub(crate) struct DumpExtra {
    doc: Value,
    bin: Vec<u8>,
}

impl DumpExtra {
    pub(crate) fn read(dir: &Path) -> Result<DumpExtra> {
        let doc: Value = serde_json::from_slice(&std::fs::read(dir.join("mesh.json"))?)
            .with_context(|| format!("{}: mesh.json", dir.display()))?;
        let bin = std::fs::read(dir.join("mesh.bin")).with_context(|| format!("cannot read {}", dir.join("mesh.bin").display()))?;
        Ok(DumpExtra { doc, bin })
    }

    /// The dump is of the object's evaluated mesh (its modifiers applied), not its own.
    pub(crate) fn evaluated(&self) -> bool {
        self.doc.get("evaluated").and_then(Value::as_bool).unwrap_or(false)
    }

    /// It has a (non-internal) attribute `name`.
    pub(crate) fn has_attr(&self, name: &str) -> bool {
        !name.is_empty()
            && !name.starts_with('.')
            && self.doc.get("attributes").and_then(Value::as_array).is_some_and(|a| {
                a.iter().any(|x| x.get("name").and_then(Value::as_str) == Some(name))
            })
    }

    /// It has a UV map.
    pub(crate) fn has_uv(&self) -> bool {
        self.doc.get("uv_maps").and_then(Value::as_array).is_some_and(|a| !a.is_empty())
    }

    /// It has a colour attribute.
    pub(crate) fn has_color(&self) -> bool {
        self.doc.get("attributes").and_then(Value::as_array).is_some_and(|a| {
            a.iter().any(|x| matches!(x.get("data_type").and_then(Value::as_str), Some("FLOAT_COLOR" | "BYTE_COLOR")))
        })
    }

    /// Attribute `name`'s values as stored (4-byte words: `<f4` or `<i4`), with its domain; `None` without it.
    fn words(&self, name: &str) -> Result<Option<(String, &str, Vec<[u8; 4]>)>> {
        let Some(a) = self.doc.get("attributes").and_then(Value::as_array).and_then(|a| {
            a.iter().find(|x| x.get("name").and_then(Value::as_str) == Some(name))
        }) else {
            return Ok(None);
        };
        let domain = a.get("domain").and_then(Value::as_str).unwrap_or("").to_string();
        let key = a.get("array").and_then(Value::as_str).ok_or_else(|| anyhow!("mesh dump: attribute '{name}' has no array"))?;
        let spec = self.doc.get("arrays").and_then(|x| x.get(key)).ok_or_else(|| anyhow!("mesh dump: no array '{key}'"))?;
        let off = spec.get("offset").and_then(Value::as_u64).ok_or_else(|| anyhow!("mesh dump: array '{key}' has no offset"))? as usize;
        let dtype = spec.get("dtype").and_then(Value::as_str).unwrap_or("");
        let n: usize = spec.get("shape").and_then(Value::as_array).map_or(0, |s| s.iter().filter_map(Value::as_u64).product::<u64>() as usize);
        let bytes = self.bin.get(off..off + 4 * n).ok_or_else(|| anyhow!("mesh dump: array '{key}' past the end of mesh.bin"))?;
        let words = bytes.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
        let dtype = match dtype {
            "<f4" => "f32",
            "<i4" => "i32",
            d => bail!("mesh dump: attribute '{name}' of dtype {d}"),
        };
        Ok(Some((domain, dtype, words)))
    }

    /// A float attribute (`<f4`) of `domain`, flat; `None` without it.
    pub(crate) fn floats(&self, name: &str, domain: &str) -> Result<Option<Vec<f32>>> {
        match self.words(name)? {
            None => Ok(None),
            Some((d, "f32", w)) if d == domain => Ok(Some(w.into_iter().map(f32::from_le_bytes).collect())),
            Some((d, t, _)) => bail!("mesh dump: attribute '{name}' is {t} on {d}, not f32 on {domain}"),
        }
    }

    /// An integer attribute (`<i4`) of `domain`; `None` without it.
    pub(crate) fn ints(&self, name: &str, domain: &str) -> Result<Option<Vec<i32>>> {
        match self.words(name)? {
            None => Ok(None),
            Some((d, "i32", w)) if d == domain => Ok(Some(w.into_iter().map(i32::from_le_bytes).collect())),
            Some((d, t, _)) => bail!("mesh dump: attribute '{name}' is {t} on {d}, not i32 on {domain}"),
        }
    }
}

/// `tints/OBJECT.PROP`: an object's custom property (0 when the object or the property is missing).
#[derive(Debug, Clone)]
pub struct Tint {
    pub object: String,
    pub prop: String,
    pub value: Src,
    pub order: u64,
}

/// Which record list a [`Shows`] patches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShowsList {
    /// bake.json `objects[]`.
    Objects,
    /// `blocks[]`.
    Blocks,
    /// `lit.left_out[]`.
    LeftOut,
}

/// A record's `shows`: the frame ranges `[k0, k1)` where the object is shown (not `hide_render`, or `always`).
#[derive(Debug, Clone)]
pub struct Shows {
    pub list: ShowsList,
    pub name: String,
    pub object: usize,
    /// Shown whatever `hide_render` says (the lit section's `mk_aspect` objects with no `hide_render` keys).
    pub always: bool,
}

/// A mesh of the lit section: `matrix` (held once when still), `shown` (when some frame hides it), `morph_values`,
/// `object_attrs/*`.
#[derive(Debug, Clone)]
pub struct LitMesh {
    pub name: String,
    pub object: usize,
    /// A by-frame mesh (its frames and geometry: [`ByFrame`] of the same name): a hidden frame's matrix is the last
    /// shown frame's (the first shown one's before it), `shown` is whether it has a geometry.
    pub by_frame: bool,
    pub always: bool,
    pub morphs: Option<LitMorphs>,
    pub attrs: Vec<Attr>,
    pub order: u64,
}

/// The shape keys that move a lit mesh: their values, times 0 for a muted one.
#[derive(Debug, Clone)]
pub struct LitMorphs {
    pub key: usize,
    pub blocks: Vec<usize>,
    pub mute: Vec<bool>,
}

/// What an Attribute node of type OBJECT reads off the object: RGBA.
#[derive(Debug, Clone)]
pub struct Attr {
    /// `OBJECT:name`.
    pub key: String,
    pub value: [Src; 4],
}

/// `lit.points/KEY`: a point in the world, glTF axes, on the frames of its runs (NaN elsewhere).
#[derive(Debug, Clone)]
pub struct Point {
    pub key: String,
    /// `[k0, k1)`.
    pub runs: Vec<[usize; 2]>,
    pub at: PointAt,
    /// The `Vector` the expression adds to it (`EXPR + Vector((x, y, z))`, or `-`), in the world; zero without one.
    pub add: [f64; 3],
    pub order: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum PointAt {
    /// `Vector((x, y, z))`.
    Const([f64; 3]),
    /// `obj(NAME).loc`: the object's world translation.
    Origin(usize),
    /// `bone(NAME, ARMATURE).head` (`tail: None`) or `.tail` (`Some(length)`): `W @ pose_bone.head|tail`.
    Bone { object: usize, bone: usize, tail: Option<f64> },
    /// `o.matrix_world @ o.data.splines[s].points[i].co.xyz` of the evaluated curve: `index` into `Frame::curves`.
    CurvePoint { object: usize, index: usize },
    /// `o.matrix_world @ Vector(o.bound_box[i])`: a point of the object's own frame (its bounding box's corner as the
    /// scene file saved it) through its world matrix.
    Local { object: usize, at: [f64; 3] },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightKind {
    Point,
    Sun,
    Spot,
    Area,
}

/// `lit.lights/NAME` (bake_lit `_light_row`): position, forward, right, up, colour, energy, size x, y, spot size,
/// blend, radius, shown.
#[derive(Debug, Clone)]
pub struct Light {
    pub name: String,
    pub object: usize,
    pub kind: LightKind,
    /// An area light of shape RECTANGLE or ELLIPSE (its own `size_y`).
    pub rect: bool,
    pub color: [Src; 3],
    pub energy: Src,
    pub size: Src,
    pub size_y: Src,
    pub spot_size: Src,
    pub spot_blend: Src,
    /// `angle` of a sun, else `shadow_soft_size`.
    pub radius: Src,
    pub always: bool,
    pub order: u64,
}

/// `lit.cameras/NAME` (bake_lit `_camera_row`): use_dof, focus distance, f-stop, blades, rotation, ratio, ortho
/// scale (`values`), then the frame's sensor width.
#[derive(Debug, Clone)]
pub struct LitCamera {
    pub name: String,
    pub object: usize,
    pub values: [Src; 7],
    pub focus: Option<Focus>,
    pub order: u64,
}

/// A focus object: the focus distance is `|z·(camera − target)|`, target its origin or a pose bone's head.
#[derive(Debug, Clone)]
pub struct Focus {
    pub object: usize,
    /// The bone's index in `Frame::bones` of the armature.
    pub bone: Option<usize>,
}

/// `lit.anim/KIND/OWNER/NODE/IO/SOCKET`: an animated node socket's value.
#[derive(Debug, Clone)]
pub struct Socket {
    /// `material`, `group` or `world`.
    pub kind: String,
    pub owner: String,
    pub node: String,
    pub socket: String,
    pub io: String,
    pub values: Vec<Src>,
    pub order: u64,
}

/// `lit.objects/NAME`: `affine(gl(W))` of an object a node graph points at.
#[derive(Debug, Clone)]
pub struct LitObject {
    pub name: String,
    pub object: usize,
    pub order: u64,
}

impl Src {
    pub fn unfed(&self) -> Option<&str> {
        match self {
            Src::Unfed(why) => Some(why),
            _ => None,
        }
    }
}

/// The first unfed value of a row's, if any.
pub(crate) fn unfed<'a>(srcs: impl IntoIterator<Item = &'a Src>) -> Option<&'a str> {
    srcs.into_iter().find_map(Src::unfed)
}

/// Resolves property values to [`Src`].
struct Res<'a> {
    scene: &'a Scene,
    anim: Option<&'a Animation<'a>>,
}

/// Whether an F-curve (an action's, a driver's, an NLA strip's action's) writes `path[index]` of `o`.
pub(crate) fn is_animated(scene: &Scene, o: &Owner, path: &str, index: usize) -> Result<bool> {
    Res { scene, anim: None }.animated(o, path, index)
}

fn owner(collection: &str, name: &str, embedded: Option<&str>) -> Owner {
    Owner { collection: collection.into(), name: name.into(), embedded: embedded.map(str::to_string) }
}

fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Bool(b) => Some(*b as u8 as f64),
        Value::Number(n) => n.as_f64(),
        _ => None,
    }
}

impl Res<'_> {
    /// Whether an F-curve (an action's, a driver's, an NLA strip's action's) writes `path[index]` of `owner`.
    fn animated(&self, o: &Owner, path: &str, index: usize) -> Result<bool> {
        let s = self.scene;
        let Some(ad) = s.anim_of(&o.collection, &o.name, o.embedded.as_deref()) else { return Ok(false) };
        let hit = |i: &usize| s.fcurves[*i].data_path == path && s.fcurves[*i].array_index == index as i32;
        let in_action = |a: &Option<String>| -> Result<bool> {
            Ok(match a {
                Some(a) => s.action(a)?.fcurves.iter().any(hit),
                None => false,
            })
        };
        fn strips(s: &[NlaStrip], f: &dyn Fn(&Option<String>) -> Result<bool>) -> Result<bool> {
            for st in s {
                if f(&st.action)? || strips(&st.strips, f)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        if in_action(&ad.action)? || ad.drivers.iter().any(|d| hit(&d.fcurve)) {
            return Ok(true);
        }
        for t in &ad.nla_tracks {
            if strips(&t.strips, &in_action)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// `path[index]` of `o`: its slot when animated, else `stored` (an `Err` when there is none).
    fn src(&self, o: &Owner, path: &str, index: usize, stored: Option<f64>, what: &str) -> Result<Src> {
        let not_stored = || anyhow!("{what}: not animated, and its value is not in the scene file");
        match self.anim {
            Some(a) => match a.slot(o, path, index) {
                Some(s) => Ok(Src::Slot(s)),
                None => stored.map(Src::Const).ok_or_else(not_stored),
            },
            None if self.animated(o, path, index)? => {
                Ok(Src::Unfed(format!("{what} is animated: the plan was made without the property store (anim)")))
            }
            None => stored.map(Src::Const).ok_or_else(not_stored),
        }
    }

    /// A property's value as an Attribute node reads it (bake_lit `_rgba`): a number `(v, v, v, 1)`, 1 to 4 numbers
    /// into `(0, 0, 0, 1)`; `None` for anything else.
    fn rgba(&self, o: &Owner, path: &str, v: &Value, what: &str) -> Result<Option<[Src; 4]>> {
        if let Some(x) = number(v) {
            let s = self.src(o, path, 0, Some(x), what)?;
            return Ok(Some([s.clone(), s.clone(), s, Src::Const(1.0)]));
        }
        let Some(a) = v.as_array() else { return Ok(None) };
        let Some(xs) = a.iter().map(number).collect::<Option<Vec<f64>>>() else { return Ok(None) };
        if xs.is_empty() || xs.len() > 4 {
            return Ok(None);
        }
        let mut out = [Src::Const(0.0), Src::Const(0.0), Src::Const(0.0), Src::Const(1.0)];
        for (i, &x) in xs.iter().enumerate() {
            out[i] = self.src(o, path, i, Some(x), what)?;
        }
        Ok(Some(out))
    }

    /// bake_lit `_object_attr` for `OBJECT:name`: a custom property of the object, else its property, else its
    /// data's custom property, else its data's property.
    fn object_attr(&self, key: &str, ob: &Object) -> Result<[Src; 4]> {
        let what = format!("object attribute '{key}' of '{}'", ob.name);
        let name = match key.split_once(':') {
            Some(("OBJECT", name)) => name,
            _ => bail!("{what}: only OBJECT attributes are implemented"),
        };
        let custom = format!("[\"{}\"]", name.replace('\\', "\\\\").replace('"', "\\\""));
        let oo = owner("objects", &ob.name, None);
        if let Some(v) = ob.custom.0.get(name) {
            if let Some(s) = self.rgba(&oo, &custom, v, &what)? {
                return Ok(s);
            }
        }
        if let Some(v) = ob.props.0.get(name) {
            if let Some(s) = self.rgba(&oo, name, v, &what)? {
                return Ok(s);
            }
        }
        let data = ob.data.as_deref().ok_or_else(|| anyhow!("{what}: no custom property or property of that name"))?;
        let (coll, custom_props, props): (&str, &Props, Option<&Props>) = match ob.kind.as_str() {
            "MESH" => ("meshes", &self.scene.mesh(data)?.custom, None),
            "CURVE" | "SURFACE" | "FONT" => {
                let c = self.scene.curve(data)?;
                ("curves", &c.custom, Some(&c.props))
            }
            k => bail!("{what}: the data of a {k} object is not implemented"),
        };
        let od = owner(coll, data, None);
        if let Some(v) = custom_props.0.get(name) {
            if let Some(s) = self.rgba(&od, &custom, v, &what)? {
                return Ok(s);
            }
        }
        if let Some(v) = props.and_then(|p| p.0.get(name)) {
            if let Some(s) = self.rgba(&od, name, v, &what)? {
                return Ok(s);
            }
        }
        bail!("{what}: not a custom property or property of the object or its data in the scene file (a mesh's own properties are not dumped)")
    }
}

/// Blender's quoting of a name in a data path (`nodes["..."]`).
fn quoted(name: &str) -> String {
    format!("\"{}\"", name.replace('\\', "\\\\").replace('"', "\\\""))
}

fn offsets(rec: &J, keys: &[&str]) -> u64 {
    keys.iter().filter_map(|k| rec.get(k).and_then(J::as_u64)).min().unwrap_or(0)
}

/// An object's `always` (bake_lit `Lit.watch`): it has `mk_aspect` and no `hide_render` keys in its action.
fn always(scene: &Scene, ob: &Object) -> Result<bool> {
    if !ob.custom.0.contains_key("mk_aspect") {
        return Ok(false);
    }
    let keyed = match scene.anim_of("objects", &ob.name, None).and_then(|a| a.action.as_deref()) {
        Some(a) => scene.action(a)?.fcurves.iter().any(|&i| scene.fcurves[i].data_path == "hide_render"),
        None => false,
    };
    Ok(!keyed)
}

/// A string literal of a point expression (`'name'` or `"name"`, no escapes), and what follows it.
fn literal(s: &str) -> Option<(&str, &str)> {
    let q = s.chars().next().filter(|c| *c == '\'' || *c == '"')?;
    let end = s[1..].find(q)? + 1;
    let v = &s[1..end];
    (!v.contains('\\')).then_some((v, &s[end + 1..]))
}

impl Plan {
    /// This plan for the shot cameras `names` alone: their `cameras/`, `camera_clip/` and `lit.cameras/` rows (the
    /// freezes kept: they hold the world the cameras are read in); nothing else is walked, so a bake written from it
    /// takes every other row from its source bake.
    pub fn only_cameras(mut self, names: &[String]) -> Plan {
        self.cameras.retain(|c| names.contains(&c.name));
        self.lit_cameras.retain(|c| names.contains(&c.name));
        self.armatures.clear();
        self.nodes.clear();
        self.by_frame.clear();
        self.tints.clear();
        self.shows.clear();
        self.lit_meshes.clear();
        self.points.clear();
        self.lights.clear();
        self.sockets.clear();
        self.lit_objects.clear();
        self.rows_only = true;
        self
    }

    /// The plan of an existing bake (`dir`: a `.bake` folder): every per-frame record bake.json names, each found in
    /// the scene by its name (a mesh's shape keys by its data's: the key datablock's user). `anim`: the property store
    /// the slots of a [`Frames`](super::Frames) come from; without it an animated property is [`Src::Unfed`].
    /// `bone_names`: per armature object, a point expression's bone names that are not the bone's own (mk's semantic
    /// names `wrist.L`, PMX names) to the bone's (what `mkmmd.core.bonemap` resolves); a name found neither way is an
    /// `Err`. Anything of the bake this does not implement (point rings, screen type, instances, an
    /// expression other than those `PointAt` lists) is an `Err` naming it.
    pub fn from_bake(
        dir: impl AsRef<Path>,
        scene: &Scene,
        inputs: &Inputs,
    ) -> Result<Plan> {
        let doc = J::read(&dir.as_ref().join("bake.json"))?;
        Plan::from_doc(&doc, scene, inputs)
    }

    /// [`Plan::from_bake`] on a bake.json already read.
    pub fn from_doc(
        doc: &J,
        scene: &Scene,
        inputs: &Inputs,
    ) -> Result<Plan> {
        let (anim, bone_names) = (inputs.anim, &inputs.bone_names);
        let res = Res { scene, anim };
        let index = object_index(scene);
        let obj = |name: &str, kind: Option<&str>| -> Result<usize> {
            let i = *index.get(name).ok_or_else(|| anyhow!("bake.json names object '{name}': not in the scene file"))?;
            if let Some(k) = kind {
                if scene.objects[i].kind != k {
                    bail!("bake.json: '{name}' is a {} object, not {k}", scene.objects[i].kind);
                }
            }
            Ok(i)
        };
        let data = |o: usize| -> Result<&str> {
            scene.objects[o].data.as_deref().ok_or_else(|| anyhow!("scene file: object '{}' has no data", scene.objects[o].name))
        };
        let key_index = |o: usize| -> Result<Option<usize>> {
            Ok(match scene.shape_keys_of(&scene.objects[o])? {
                Some(k) => Some(scene.shape_keys.iter().position(|s| s.name == k.name).expect("a scene's own key")),
                None => None,
            })
        };
        let bone_index = |o: usize, name: &str| -> Result<Option<usize>> {
            Ok(scene.armature(data(o)?)?.bones.iter().position(|b| b.name == name))
        };
        let freezes = doc
            .arr_at("freezes", "the bake")?
            .iter()
            .map(|w| match w.as_arr().map(|w| w.iter().map(J::as_f64).collect::<Option<Vec<f64>>>()) {
                Some(Some(w)) if w.len() == 2 && w[0] < w[1] => Ok([w[0], w[1]]),
                _ => Err(anyhow!("bake.json: a freeze is not [f0, f1] frames")),
            })
            .collect::<Result<Vec<_>>>()?;
        let mut by_frame_info: HashMap<String, (usize, Vec<String>)> = HashMap::new();
        let mut plan = Plan {
            frame0: doc.at("frame0", "the bake")?.as_f64().ok_or_else(|| anyhow!("bake.json: frame0 is not a number"))?,
            frames: doc.u64_at("frames", "the bake")? as usize,
            freezes,
            ..Plan::default()
        };
        for o in doc.get("outputs").and_then(J::as_arr).into_iter().flatten() {
            let name = o.str_at("name", "an output")?;
            let size = match o.get("size").and_then(J::as_arr).map(|s| s.iter().map(J::as_f64).collect::<Option<Vec<f64>>>()) {
                Some(Some(s)) if s.len() == 2 => Some([s[0], s[1]]),
                None => None,
                _ => bail!("bake.json: output '{name}': size is not [w, h]"),
            };
            plan.outputs.push((name.to_string(), size));
        }
        let n = plan.frames;

        for a in doc.arr_at("armatures", "the bake")? {
            let name = a.str_at("name", "an armature")?;
            let object = obj(name, Some("ARMATURE"))?;
            let arm = scene.armature(data(object)?)?;
            let mut bones = Vec::new();
            let mut rest_inv = Vec::new();
            for b in a.arr_at("bones", name)? {
                let b = b.as_str().ok_or_else(|| anyhow!("bake.json: armature '{name}': a bone name is not a string"))?;
                let i = arm.bones.iter().position(|x| x.name == b).ok_or_else(|| anyhow!("armature '{name}' has no bone '{b}'"))?;
                bones.push(i);
                rest_inv.push(mat4_rows(&arm.bones[i].matrix_local).inverse());
            }
            plan.armatures.push(Joints { name: name.into(), object, bones, rest_inv, order: a.u64_at("offset", name)? });
        }

        let morphs: HashMap<&str, &J> = doc
            .arr_at("morphs", "the bake")?
            .iter()
            .map(|m| Ok((m.str_at("name", "a morphs record")?, m)))
            .collect::<Result<_>>()?;
        let shown: HashMap<&str, &J> = doc
            .arr_at("shown", "the bake")?
            .iter()
            .map(|m| Ok((m.str_at("name", "a shown record")?, m)))
            .collect::<Result<_>>()?;
        for e in doc.arr_at("nodes", "the bake")? {
            let name = e.str_at("name", "a node")?;
            let object = obj(name, None)?;
            let world = match e.str_at("vertices", name)? {
                "world" => true,
                "local" => false,
                v => bail!("bake.json: node '{name}': vertices '{v}' is not implemented"),
            };
            let mut order = e.u64_at("offset", name)?;
            if let Some(s) = shown.get(name) {
                order = order.min(s.u64_at("offset", name)?);
            }
            let morphs = match morphs.get(name) {
                Some(m) => {
                    let key = key_index(object)?.ok_or_else(|| anyhow!("mesh '{name}' has morphs in the bake and no shape keys"))?;
                    let count = m.u64_at("count", name)? as usize;
                    if scene.shape_keys[key].blocks.len() != count + 1 {
                        bail!("mesh '{name}': {count} morphs in the bake, {} key blocks", scene.shape_keys[key].blocks.len());
                    }
                    order = order.min(m.u64_at("offset", name)?);
                    Some(Morphs { key, count })
                }
                None => None,
            };
            plan.nodes.push(Node { name: name.into(), object, world, morphs, order });
        }
        for c in doc.arr_at("cameras", "the bake")? {
            let name = c.str_at("name", "a camera")?;
            plan.cameras.push(Camera {
                name: name.into(),
                object: obj(name, Some("CAMERA"))?,
                order: offsets(c, &["offset", "clip_at"]),
                clip: None,
            });
        }
        for b in doc.arr_at("by_frame", "the bake")? {
            let name = b.str_at("name", "a by-frame object")?;
            let order = b
                .arr_at("geoms", name)?
                .iter()
                .filter_map(|g| g.as_arr().and_then(|g| g.first()).and_then(J::as_u64))
                .min()
                .unwrap_or(0);
            let materials = b.get("materials").and_then(J::as_arr).map_or(0, Vec::len);
            let make = Make::Copy { why: String::new(), lit_frames: None };
            let object = obj(name, None)?;
            plan.by_frame.push(ByFrame { name: name.into(), object, bake_bin: true, lit: false, always: false, make, order });
            by_frame_info.insert(name.to_string(), (materials, Vec::<String>::new()));
        }
        let rings = doc.at("rings", "the bake")?;
        if rings.get("points").and_then(J::as_obj).is_some_and(|p| !p.is_empty()) {
            bail!("bake.json: point rings' centres (rings/*) are not implemented");
        }
        let looks = doc.at("looks", "the bake")?;
        for t in looks.arr_at("tints", "looks")? {
            let object = t.str_at("object", "a tint")?;
            let prop = t.str_at("prop", "a tint")?;
            let what = format!("tint '{object}.{prop}'");
            let value = match index.get(object).map(|&i| &scene.objects[i]) {
                Some(ob) => match ob.custom.0.get(prop) {
                    Some(v) => {
                        let x = number(v).ok_or_else(|| anyhow!("{what}: not a number"))?;
                        res.src(&owner("objects", object, None), &format!("[{}]", quoted(prop)), 0, Some(x), &what)?
                    }
                    None => Src::Const(0.0),
                },
                None => Src::Const(0.0),
            };
            plan.tints.push(Tint { object: object.into(), prop: prop.into(), value, order: t.u64_at("offset", &what)? });
        }
        for (list, key) in [(ShowsList::Objects, "objects"), (ShowsList::Blocks, "blocks")] {
            for r in doc.arr_at(key, "the bake")? {
                let name = r.str_at("name", key)?;
                plan.shows.push(Shows { list, name: name.into(), object: obj(name, None)?, always: false });
            }
        }

        let lit = doc.at("lit", "the bake")?;
        if !lit.at("screen", "lit")?.is_null() {
            bail!("bake.json: screen type (lit.screen) is not implemented");
        }
        for m in lit.arr_at("meshes", "lit")? {
            let name = m.str_at("name", "a lit mesh")?;
            if !m.at("instance", name)?.is_null() {
                bail!("bake.json: lit mesh '{name}' is an instance: instances are not implemented");
            }
            let object = obj(name, None)?;
            let ob = &scene.objects[object];
            let by_frame = match m.str_at("kind", name)? {
                "static" | "skinned" => false,
                "by_frame" => {
                    let bf = m.at("by_frame", name)?;
                    let frames = bf
                        .arr_at("frames", name)?
                        .iter()
                        .map(|f| f.as_i64().ok_or_else(|| anyhow!("bake.json: lit mesh '{name}': a frame is not a whole number")))
                        .collect::<Result<Vec<i64>>>()?;
                    if frames.len() != n {
                        bail!("bake.json: lit mesh '{name}': by-frame frames are not {n}");
                    }
                    let mut keys: Vec<String> = Vec::new();
                    for g in bf.arr_at("geoms", name)? {
                        for (k, _) in g.obj_at("attributes", name)? {
                            if !keys.contains(k) {
                                keys.push(k.clone());
                            }
                        }
                    }
                    let materials = m.get("materials").and_then(J::as_arr).map_or(0, Vec::len);
                    let info = by_frame_info.entry(name.to_string()).or_insert((0, Vec::new()));
                    info.0 = info.0.max(materials);
                    info.1 = keys;
                    let lit_frames = Some(frames);
                    match plan.by_frame.iter_mut().find(|b| b.name == name) {
                        Some(b) => {
                            b.lit = true;
                            b.always = always(scene, ob)?;
                            b.make = Make::Copy { why: String::new(), lit_frames };
                        }
                        None => plan.by_frame.push(ByFrame {
                            name: name.into(),
                            object,
                            bake_bin: false,
                            lit: true,
                            always: always(scene, ob)?,
                            make: Make::Copy { why: String::new(), lit_frames },
                            order: 0,
                        }),
                    }
                    true
                }
                k => bail!("bake.json: lit mesh '{name}': kind '{k}' is not implemented"),
            };
            let mut order = offsets(m.at("matrix", name)?, &["offset"]);
            if let Some(s) = m.at("shown", name)?.as_u64() {
                order = order.min(s);
            }
            let morphs = match m.at("morphs", name)? {
                J::Null => None,
                mo => {
                    let key = key_index(object)?.ok_or_else(|| anyhow!("lit mesh '{name}' has morphs and no shape keys"))?;
                    let sk = &scene.shape_keys[key];
                    let mut blocks = Vec::new();
                    for b in mo.arr_at("names", name)? {
                        let b = b.as_str().ok_or_else(|| anyhow!("bake.json: lit mesh '{name}': a morph name is not a string"))?;
                        blocks.push(sk.blocks.iter().position(|x| x.name == b).ok_or_else(|| anyhow!("shape keys '{}' have no block '{b}'", sk.name))?);
                    }
                    order = order.min(mo.u64_at("values", name)?);
                    let mute = blocks.iter().map(|&b| sk.blocks[b].mute).collect();
                    Some(LitMorphs { key, blocks, mute })
                }
            };
            let mut attrs = Vec::new();
            for (key, r) in m.obj_at("object_attrs", name)? {
                order = order.min(r.u64_at("offset", key)?);
                attrs.push(Attr { key: key.clone(), value: res.object_attr(key, ob)? });
            }
            plan.lit_meshes.push(LitMesh { name: name.into(), object, always: always(scene, ob)?, by_frame, morphs, attrs, order });
        }
        for b in &mut plan.by_frame {
            let (materials, keys) = by_frame_info.get(&b.name).cloned().unwrap_or_default();
            let lit_frames = match &b.make {
                Make::Copy { lit_frames, .. } => lit_frames.clone(),
                _ => None,
            };
            b.make = match make_of(&res, inputs, &scene.objects[b.object], materials, &keys)? {
                Ok(m) => m,
                Err(why) => Make::Copy { why, lit_frames },
            };
        }
        for r in lit.arr_at("left_out", "lit")? {
            let name = r.str_at("name", "a left-out record")?;
            let object = obj(name, None)?;
            plan.shows.push(Shows { list: ShowsList::LeftOut, name: name.into(), object, always: always(scene, &scene.objects[object])? });
        }
        for (key, p) in lit.obj_at("points", "lit")? {
            let expr = p.str_at("expr", key)?;
            let (base, add) = split_added(expr).with_context(|| format!("lit.points '{key}': {expr}"))?;
            let at = point_at(base, scene, &index, bone_names).with_context(|| format!("lit.points '{key}': {expr}"))?;
            let runs = p
                .arr_at("frames", key)?
                .iter()
                .map(|r| {
                    let r = r.as_arr().ok_or_else(|| anyhow!("bake.json: point '{key}': a run is not a list"))?;
                    let k = |i: usize| r.get(i).and_then(J::as_u64).map(|v| v as usize);
                    match (k(0), k(1)) {
                        (Some(a), Some(b)) if a <= b && b <= n => Ok([a, b]),
                        _ => bail!("bake.json: point '{key}': a run is not [k0, k1, shot] within the clip"),
                    }
                })
                .collect::<Result<_>>()?;
            plan.points.push(Point { key: key.clone(), runs, at, add, order: p.u64_at("offset", key)? });
        }
        for l in lit.arr_at("lights", "lit")? {
            let name = l.str_at("name", "a light")?;
            let object = obj(name, Some("LIGHT"))?;
            let ld = scene.light(data(object)?)?;
            let o = owner("lights", &ld.name, None);
            let kind = match ld.str("type")? {
                "POINT" => LightKind::Point,
                "SUN" => LightKind::Sun,
                "SPOT" => LightKind::Spot,
                "AREA" => LightKind::Area,
                t => bail!("light '{name}': type {t} is not implemented"),
            };
            let rect = kind == LightKind::Area && matches!(ld.str("shape")?, "RECTANGLE" | "ELLIPSE");
            let what = |p: &str| format!("light '{}' {p}", ld.name);
            let one = |p: &str| -> Result<Src> { res.src(&o, p, 0, ld.f64(p).ok(), &what(p)) };
            let col = ld.f64s("color")?;
            if col.len() != 3 {
                bail!("light '{}': color has {} values", ld.name, col.len());
            }
            let color = [0, 1, 2].map(|i| res.src(&o, "color", i, Some(col[i]), &what("color")));
            let [c0, c1, c2] = color;
            let zero = Src::Const(0.0);
            plan.lights.push(Light {
                name: name.into(),
                object,
                kind,
                rect,
                color: [c0?, c1?, c2?],
                energy: one("energy")?,
                size: if kind == LightKind::Area { one("size")? } else { zero.clone() },
                size_y: if rect { one("size_y")? } else { zero.clone() },
                spot_size: if kind == LightKind::Spot { one("spot_size")? } else { zero.clone() },
                spot_blend: if kind == LightKind::Spot { one("spot_blend")? } else { zero },
                radius: if kind == LightKind::Sun { one("angle")? } else { one("shadow_soft_size")? },
                always: always(scene, &scene.objects[object])?,
                order: l.u64_at("offset", name)?,
            });
        }
        for (name, c) in lit.obj_at("cameras", "lit")? {
            let object = obj(name, Some("CAMERA"))?;
            let cd = scene.camera(data(object)?)?;
            let dof = cd.nested("dof")?;
            let o = owner("cameras", &cd.name, None);
            let what = |p: &str| format!("camera '{}' {p}", cd.name);
            let mut values = Vec::new();
            for p in ["use_dof", "focus_distance", "aperture_fstop", "aperture_blades", "aperture_rotation", "aperture_ratio"] {
                let stored = dof.get(p).ok().and_then(number);
                values.push(res.src(&o, &format!("dof.{p}"), 0, stored, &what(&format!("dof.{p}")))?);
            }
            values.push(res.src(&o, "ortho_scale", 0, cd.f64("ortho_scale").ok(), &what("ortho_scale"))?);
            let focus = match dof.id("focus_object")? {
                None => None,
                Some(id) => {
                    let t = obj(&id.name, None)?;
                    let sub = dof.str("focus_subtarget").unwrap_or("");
                    let bone = if scene.objects[t].kind == "ARMATURE" && !sub.is_empty() { bone_index(t, sub)? } else { None };
                    Some(Focus { object: t, bone })
                }
            };
            plan.lit_cameras.push(LitCamera {
                name: name.clone(),
                object,
                values: values.try_into().expect("seven values"),
                focus,
                order: c.u64_at("offset", name)?,
            });
        }
        let mut socket_docs: Vec<(&str, &str, &J)> = Vec::new();
        for (kind, key) in [("material", "materials"), ("group", "groups")] {
            for (owner_name, d) in lit.obj_at(key, "lit")? {
                socket_docs.push((kind, owner_name, d));
            }
        }
        if let Some(w) = lit.get("world").filter(|w| !w.is_null()) {
            socket_docs.push(("world", w.str_at("name", "the world")?, w));
        }
        for (kind, owner_name, d) in socket_docs {
            let Some(anims) = d.get("anim").and_then(J::as_arr) else { continue };
            let o = match kind {
                "material" => owner("materials", owner_name, Some("node_tree")),
                "world" => owner("worlds", owner_name, Some("node_tree")),
                _ => owner("node_groups", owner_name, None),
            };
            for a in anims {
                let node = a.str_at("node", owner_name)?;
                let socket = a.str_at("socket", owner_name)?;
                let io = a.str_at("io", owner_name)?;
                let size = a.u64_at("size", owner_name)? as usize;
                let what = format!("{kind} '{owner_name}' node '{node}' {io} '{socket}'");
                // the socket's place among its node's inputs (or outputs) in the bake's graph: the F-curve's index
                let sockets = d
                    .get("tree")
                    .and_then(|t| t.get("nodes"))
                    .and_then(J::as_arr)
                    .and_then(|ns| ns.iter().find(|n| n.get("name").and_then(J::as_str) == Some(node)))
                    .and_then(|n| n.get(if io == "output" { "outputs" } else { "inputs" }))
                    .and_then(J::as_arr);
                let index = sockets.and_then(|ss| ss.iter().position(|s| s.get("identifier").and_then(J::as_str) == Some(socket)));
                let path = socket_path(scene, &o, node, socket, index, io).with_context(|| what.clone())?;
                // a component nothing animates: the socket's value as the bake's graph holds it
                let stored = |i: usize| -> Option<f64> {
                    let v = sockets?.get(index?)?.get("value")?;
                    match v.as_arr() {
                        Some(a) => a.get(i)?.as_f64(),
                        None if i == 0 => v.as_f64(),
                        None => None,
                    }
                };
                let values = (0..size).map(|i| res.src(&o, &path, i, stored(i), &what)).collect::<Result<_>>()?;
                plan.sockets.push(Socket {
                    kind: kind.into(),
                    owner: owner_name.to_string(),
                    node: node.into(),
                    socket: socket.into(),
                    io: io.into(),
                    values,
                    order: a.u64_at("offset", &what)?,
                });
            }
        }
        for (name, r) in lit.obj_at("objects", "lit")? {
            plan.lit_objects.push(LitObject { name: name.clone(), object: obj(name, None)?, order: r.u64_at("offset", name)? });
        }
        Ok(plan)
    }
}

/// How a by-frame object's mesh is made: `Ok(Err(why))` when no piece makes it (it is then copied); the why names
/// what is missing and who makes it.
fn make_of(res: &Res, inputs: &Inputs, ob: &Object, materials: usize, keys: &[String]) -> Result<std::result::Result<Make, String>> {
    let render: Vec<&crate::scene::Modifier> =
        ob.modifiers.iter().filter(|m| m.props.0.get("show_render").and_then(Value::as_bool).unwrap_or(true)).collect();
    if ob.kind == "MESH" && !render.is_empty() && render.iter().all(|m| m.kind == "NODES") {
        return nodes_make(res, inputs, ob, &render, materials, keys);
    }
    if let Some(k) = keys.iter().find(|k| *k != "position" && *k != "normal") {
        return Ok(Err(format!("its materials read '{k}', which the native by-frame meshes do not make")));
    }
    if materials > 1 {
        return Ok(Err(format!("{materials} material slots (one is implemented)")));
    }
    let data = ob.data.as_deref().unwrap_or("");
    match ob.kind.as_str() {
        "CURVE" => {
            if let Some(m) = render.iter().find(|m| m.kind != "HOOK") {
                return Ok(Err(format!("a curve with a {} modifier", m.kind)));
            }
            let cu = res.scene.curve(data)?;
            let tube = match crate::curvemesh::Tube::new(cu) {
                Ok(t) => t,
                Err(e) => return Ok(Err(format!("{e:#}"))),
            };
            let what = format!("curve '{}' bevel_depth", cu.name);
            let depth = res.src(&owner("curves", &cu.name, None), "bevel_depth", 0, cu.f64("bevel_depth").ok(), &what)?;
            if let Src::Const(d) = depth {
                if d <= 0.0 {
                    return Ok(Err("a curve without a bevel (a wire)".into()));
                }
            }
            if let Src::Unfed(why) = &depth {
                return Ok(Err(why.clone()));
            }
            Ok(Ok(Make::Tube { tube, depth }))
        }
        "MESH" => {
            let [m] = render.as_slice() else {
                return Ok(Err(format!("a mesh with modifiers {:?}", render.iter().map(|m| &m.kind).collect::<Vec<_>>())));
            };
            if m.kind != "MESH_CACHE" {
                return Ok(Err(format!("a mesh with a {} modifier", m.kind)));
            }
            let mut settings = match crate::meshcache::Settings::from_modifier(m) {
                Ok(s) => s,
                Err(e) => return Ok(Err(format!("{e:#}"))),
            };
            if let Some((old, new)) = inputs.remap.iter().find(|(old, _)| settings.file.starts_with(old.as_str())) {
                settings.file = format!("{new}{}", &settings.file[old.len()..]);
            }
            if !Path::new(&settings.file).is_file() {
                bail!("by-frame mesh '{}': its mesh cache '{}' is not there (--remap OLD=NEW for a moved project)",
                    ob.name, settings.file);
            }
            let Some(dir) = dump_dir(inputs, ob) else {
                return Ok(Err("no dump of its base mesh (--meshes)".into()));
            };
            let mesh = Arc::new(crate::meshcache::Mesh::read(&dir)?);
            let o = owner("objects", &ob.name, None);
            let v = &settings.values;
            let stored = [v.frame_start, v.frame_scale, v.eval_frame, v.eval_time, v.eval_factor, v.factor];
            let mut values = Vec::new();
            for (name, x) in CACHE_VALUES.iter().zip(stored) {
                let path = format!("modifiers[{}].{name}", quoted(&m.name));
                let s = res.src(&o, &path, 0, Some(x), &format!("'{}' {path}", ob.name))?;
                if let Src::Unfed(why) = &s {
                    return Ok(Err(why.clone()));
                }
                values.push(s);
            }
            Ok(Ok(Make::Cache { mesh, settings, values: values.try_into().expect("six") }))
        }
        k => Ok(Err(format!("a {k} object"))),
    }
}

/// The folder of `ob`'s mesh dump (`--meshes DIR/<object>`), when there is one.
fn dump_dir(inputs: &Inputs, ob: &Object) -> Option<PathBuf> {
    inputs.meshes.as_ref().map(|d| d.join(&ob.name)).filter(|d| d.is_dir())
}

/// The node group a Geometry Nodes modifier runs.
pub(crate) fn node_group(m: &crate::scene::Modifier) -> &str {
    m.props.0.get("node_group").and_then(|g| g.get("name")).and_then(Value::as_str).unwrap_or("")
}

/// Whether a mesh object's modifiers are a ribbon's (one Geometry Nodes modifier on a `mk_ribbon_` tree).
pub(crate) fn is_ribbon(render: &[&crate::scene::Modifier]) -> bool {
    matches!(render, [m] if m.kind == "NODES" && node_group(m).starts_with("mk_ribbon_"))
}

/// A ribbon's surface from its centre line's dump and its tree ([`RibbonTree`]), with `mk_s` when `with_s`:
/// `Ok(Err(why))` when the plan lacks either (why: what is missing and who makes it).
pub(crate) fn ribbon_of(inputs: &Inputs, ob: &Object, with_s: bool) -> Result<std::result::Result<(crate::ribbonmesh::Ribbon, RibbonTree), String>> {
    let Some(tree) = inputs.ribbons.get(&ob.name) else {
        return Ok(Err("a ribbon whose tree's constants the walk is not given (members_in.json \"ribbons\": the bake's \
                       assembler, from the ribbon node group's part)"
            .into()));
    };
    let Some(dir) = dump_dir(inputs, ob) else {
        return Ok(Err("a ribbon without its centre line's dump (--meshes: the ribbons stage's hand-over mesh)".into()));
    };
    let mesh = crate::meshcache::Mesh::read(&dir)?;
    let extra = DumpExtra::read(&dir)?;
    let what = |a: &str| format!("ribbon '{}': its centre line's dump {} has no POINT attribute '{a}' (the ribbons stage's hand-over)", ob.name, dir.display());
    let Some(f) = extra.floats("mk_f", "POINT")? else { return Ok(Err(what("mk_f"))) };
    let Some(w) = extra.floats("mk_w", "POINT")? else { return Ok(Err(what("mk_w"))) };
    let f: Vec<[f32; 3]> = f.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    let mut ribbon = match crate::ribbonmesh::Ribbon::new(&tree.settings, &mesh.positions, &f, &w) {
        Ok(r) => r,
        Err(e) => return Ok(Err(format!("{e:#}"))),
    };
    if with_s {
        let Some(s) = extra.floats("mk_s", "POINT")? else { return Ok(Err(what("mk_s"))) };
        ribbon.set_s(&s)?;
    }
    Ok(Ok((ribbon, tree.clone())))
}

/// A mesh whose rendering modifiers are all Geometry Nodes: a ribbon ([`Make::Ribbon`]), or one whose evaluated
/// mesh is the same on every frame (no node input animated) from its evaluated dump ([`Make::Dump`]).
fn nodes_make(
    res: &Res,
    inputs: &Inputs,
    ob: &Object,
    render: &[&crate::scene::Modifier],
    materials: usize,
    keys: &[String],
) -> Result<std::result::Result<Make, String>> {
    let o = owner("objects", &ob.name, None);
    // what its materials read: the template's geometries' keys and what the assembler names ([`Inputs::reads`])
    let mut keys = keys.to_vec();
    for k in inputs.reads.get(&ob.name).into_iter().flatten() {
        if !keys.contains(k) {
            keys.push(k.clone());
        }
    }
    if is_ribbon(render) {
        let mut attrs = Vec::new();
        for k in &keys {
            match k.as_str() {
                "position" | "normal" => {}
                "attr:mk_pv" => attrs.push(RibbonAttr::Pv),
                "attr:mk_s" => attrs.push(RibbonAttr::S),
                "attr:mk_f" | "attr:mk_w" | "generated" => {
                    return Ok(Err(format!("its materials read '{k}', which the native ribbons do not make")));
                }
                // what the ribbon's mesh has not (no UV map or colour attribute): Blender's bake leaves it out too
                k if ["attr:", "uv", "color", "tangent"].iter().any(|p| k.starts_with(p)) => {}
                _ => return Ok(Err(format!("its materials read '{k}', which the native ribbons do not make"))),
            }
        }
        // bake_lit's order: by source name
        attrs.sort_by_key(|a| a.key().0);
        let (ribbon, tree) = match ribbon_of(inputs, ob, attrs.contains(&RibbonAttr::S))? {
            Ok(x) => x,
            Err(why) => return Ok(Err(why)),
        };
        if materials > 0 && materials != tree.settings.materials {
            return Ok(Err(format!("a ribbon of {} materials in a record of {materials} material slots", tree.settings.materials)));
        }
        let m = render[0];
        if m.name != tree.modifier {
            return Ok(Err(format!("a ribbon whose modifier is '{}', where its tree is given for '{}'", m.name, tree.modifier)));
        }
        let mut srcs = Vec::new();
        for (name, id) in RIBBON_INPUTS.iter().zip(&tree.inputs) {
            let path = format!("modifiers[{}][{}]", quoted(&m.name), quoted(id));
            let stored = m.custom.0.get(id).and_then(number);
            let s = res.src(&o, &path, 0, stored, &format!("ribbon '{}' {name} ({path})", ob.name))?;
            if let Src::Unfed(why) = &s {
                return Ok(Err(why.clone()));
            }
            srcs.push(s);
        }
        return Ok(Ok(Make::Ribbon { ribbon: Arc::new(ribbon), inputs: srcs.try_into().expect("three"), attrs }));
    }
    let groups = render.iter().map(|m| format!("'{}'", node_group(m))).collect::<Vec<_>>().join(", ");
    let producer = "the part maker's evaluated dump (part.json `meshes_eval`), given by the bake's assembler";
    let Some(dir) = dump_dir(inputs, ob) else {
        return Ok(Err(format!("a mesh of Geometry Nodes ({groups}) without its evaluated mesh's dump (--meshes: {producer})")));
    };
    let extra = DumpExtra::read(&dir)?;
    if !extra.evaluated() {
        return Ok(Err(format!("a mesh of Geometry Nodes ({groups}) whose dump {} is its base mesh, not its evaluated one \
                               (marked \"evaluated\": {producer})", dir.display())));
    }
    for k in &keys {
        let (kind, name) = k.split_once(':').unwrap_or((k.as_str(), ""));
        let has = match kind {
            "position" | "normal" => false,
            "attr" => extra.has_attr(name),
            "uv" | "tangent" => extra.has_uv(),
            "color" => extra.has_color(),
            _ => true,
        };
        if has {
            return Ok(Err(format!("a mesh of Geometry Nodes ({groups}) whose materials read '{k}', which the native by-frame meshes do not make")));
        }
    }
    for m in render {
        for (id, v) in &m.custom.0 {
            if id.ends_with("_use_attribute") || id.ends_with("_attribute_name") {
                continue;
            }
            let path = format!("modifiers[{}][{}]", quoted(&m.name), quoted(id));
            if !matches!(res.src(&o, &path, 0, number(v).or(Some(0.0)), &path)?, Src::Const(_)) {
                return Ok(Err(format!("a mesh of Geometry Nodes ({groups}) whose input {path} is animated: a mesh made on \
                                       every frame, which no native piece makes")));
            }
        }
    }
    let mesh = crate::meshcache::Mesh::read(&dir)?;
    let nslots = ob.material_slots.len().max(1);
    let face_slot = extra.ints("material_index", "FACE")?.unwrap_or_else(|| vec![0; mesh.face_count()]);
    ensure!(face_slot.len() == mesh.face_count(), "{}: {} material indices for {} faces", dir.display(), face_slot.len(), mesh.face_count());
    let slots = mesh.tri_faces.iter().map(|&f| face_slot[f as usize].clamp(0, nslots as i32 - 1) as u32).collect();
    Ok(Ok(Make::Dump { mesh: Arc::new(mesh), slots: Arc::new(slots) }))
}

/// The data path of an animated socket (`nodes["NODE"].inputs[KEY].default_value`) among those `o`'s animation
/// writes: the one naming `socket`, else the one at its `index` among the node's sockets, else the only one of the
/// node's inputs (or outputs) animated.
fn socket_path(scene: &Scene, o: &Owner, node: &str, socket: &str, index: Option<usize>, io: &str) -> Result<String> {
    let ad = scene.anim_of(&o.collection, &o.name, o.embedded.as_deref()).ok_or_else(|| anyhow!("nothing animates it"))?;
    let prefix = format!("nodes[{}].{}s[", quoted(node), io);
    let mut curves: Vec<usize> = ad.drivers.iter().map(|d| d.fcurve).collect();
    if let Some(a) = &ad.action {
        curves.extend(&scene.action(a)?.fcurves);
    }
    if !ad.nla_tracks.is_empty() {
        bail!("NLA on a node tree is not implemented");
    }
    let mut keys: Vec<&str> = curves
        .iter()
        .filter_map(|&i| scene.fcurves[i].data_path.strip_prefix(prefix.as_str())?.strip_suffix("].default_value"))
        .collect();
    keys.sort_unstable();
    keys.dedup();
    let named = quoted(socket);
    let at = index.map(|i| i.to_string());
    let key = match keys.iter().find(|k| **k == named).or_else(|| keys.iter().find(|k| Some(**k) == at.as_deref())) {
        Some(k) => *k,
        None if keys.len() == 1 => keys[0],
        None => bail!("{} animated sockets of the node, none named '{socket}' nor at its index {index:?}", keys.len()),
    };
    Ok(format!("{prefix}{key}].default_value"))
}

/// `EXPR + Vector((x, y, z))` or `EXPR - Vector((x, y, z))` as (EXPR, the vector added); (the expression, zero)
/// without such an end.
fn split_added(expr: &str) -> Result<(&str, [f64; 3])> {
    let e = expr.trim();
    for (sep, sign) in [(" + Vector((", 1.0), (" - Vector((", -1.0)] {
        let Some(i) = e.rfind(sep) else { continue };
        let Some(r) = e[i + sep.len()..].strip_suffix("))") else { continue };
        let v: Vec<f64> =
            r.split(',').map(|x| x.trim().parse::<f64>()).collect::<Result<_, _>>().map_err(|_| anyhow!("the added Vector is not three numbers"))?;
        return match v.as_slice() {
            &[x, y, z] => Ok((e[..i].trim_end(), [sign * x, sign * y, sign * z])),
            _ => bail!("the added Vector is not three numbers"),
        };
    }
    Ok((e, [0.0; 3]))
}

/// A point expression (mk's query namespace) as a [`PointAt`].
fn point_at(
    expr: &str,
    scene: &Scene,
    index: &HashMap<&str, usize>,
    bone_names: &HashMap<String, HashMap<String, String>>,
) -> Result<PointAt> {
    let e = expr.trim();
    let obj = |name: &str| index.get(name).copied().ok_or_else(|| anyhow!("no object '{name}' in the scene file"));
    if let Some(r) = e.strip_prefix("Vector((").and_then(|r| r.strip_suffix("))")) {
        let v: Vec<f64> = r.split(',').map(|x| x.trim().parse::<f64>()).collect::<Result<_, _>>().map_err(|_| anyhow!("not three numbers"))?;
        return match v.as_slice() {
            &[x, y, z] => Ok(PointAt::Const([x, y, z])),
            _ => bail!("not three numbers"),
        };
    }
    if let Some(r) = e.strip_prefix("obj(") {
        let (name, rest) = literal(r).ok_or_else(|| anyhow!("an object name that is not a plain string"))?;
        if rest != ").loc" {
            bail!("only obj(NAME).loc is implemented");
        }
        return Ok(PointAt::Origin(obj(name)?));
    }
    if let Some(r) = e.strip_prefix("bone(") {
        let (name, rest) = literal(r).ok_or_else(|| anyhow!("a bone name that is not a plain string"))?;
        let rest = rest.trim_start().strip_prefix(',').ok_or_else(|| anyhow!("bone(NAME) without its armature is not implemented"))?;
        let (arm, rest) = literal(rest.trim_start()).ok_or_else(|| anyhow!("an armature name that is not a plain string"))?;
        let tail = match rest.trim_start() {
            ").head" => false,
            ").tail" => true,
            _ => bail!("only bone(NAME, ARMATURE).head and .tail are implemented"),
        };
        let object = find_armature(scene, index, arm)?;
        let a = scene.armature(scene.objects[object].data.as_deref().unwrap_or(""))?;
        let pose = scene.objects[object].pose.as_ref();
        let by_name = |n: &str| a.bones.iter().position(|b| b.name == n);
        let pmx = |n: &str| {
            pose.and_then(|p| {
                p.bones.iter().position(|pb| {
                    pb.custom.0.get("mmd_bone").and_then(|m| m.get("name_j")).and_then(Value::as_str) == Some(n)
                })
            })
        };
        let bone = by_name(name)
            .or_else(|| bone_names.get(&scene.objects[object].name).and_then(|m| m.get(name)).and_then(|b| by_name(b)))
            .or_else(|| pmx(name))
            .ok_or_else(|| {
                anyhow!("bone '{name}' is not a bone of '{arm}' (a semantic name needs its resolution: `bone_names`)")
            })?;
        return Ok(PointAt::Bone { object, bone, tail: tail.then_some(a.bones[bone].length) });
    }
    const HEAD: &str = "(lambda o: o.matrix_world @ Vector(o.data.splines[";
    const OBJ: &str = "(bpy.data.objects[";
    const TAIL: &str = "].evaluated_get(bpy.context.evaluated_depsgraph_get()))";
    const BOX: &str = "(lambda o: o.matrix_world @ Vector(o.bound_box[";
    if let Some(r) = e.strip_prefix(BOX) {
        let (i, r) = r.split_once("]))").ok_or_else(|| anyhow!("not a bounding box corner"))?;
        let r = r.strip_prefix(OBJ).and_then(|r| r.strip_suffix("])")).ok_or_else(|| anyhow!("not a bounding box corner"))?;
        let (name, rest) = literal(r).ok_or_else(|| anyhow!("an object name that is not a plain string"))?;
        if !rest.is_empty() {
            bail!("not a bounding box corner");
        }
        let i: usize = i.trim().parse()?;
        if i >= 8 {
            bail!("a bounding box has 8 corners, not {}", i + 1);
        }
        let object = obj(name)?;
        let b = scene.objects[object].f64s("bound_box")?;
        if b.len() != 24 {
            bail!("'{name}': a bound_box of {} numbers", b.len());
        }
        return Ok(PointAt::Local { object, at: [b[3 * i], b[3 * i + 1], b[3 * i + 2]] });
    }
    if let Some(r) = e.strip_prefix(HEAD) {
        let (s, r) = r.split_once("].points[").ok_or_else(|| anyhow!("not a curve point"))?;
        let (i, r) = r.split_once("].co[:3]))").ok_or_else(|| anyhow!("not a curve point"))?;
        let r = r.strip_prefix(OBJ).and_then(|r| r.strip_suffix(TAIL)).ok_or_else(|| anyhow!("not a curve point"))?;
        let (name, rest) = literal(r).ok_or_else(|| anyhow!("an object name that is not a plain string"))?;
        if !rest.is_empty() {
            bail!("not a curve point");
        }
        let (s, i): (usize, usize) = (s.trim().parse()?, i.trim().parse()?);
        let object = obj(name)?;
        let ob = &scene.objects[object];
        if ob.kind != "CURVE" {
            bail!("'{name}' is not a curve");
        }
        let cu = scene.curve(ob.data.as_deref().unwrap_or(""))?;
        let mut start = 0;
        for (j, sp) in cu.splines.iter().enumerate() {
            let count = if sp.kind == "BEZIER" { 3 * sp.bezier_points.len() } else { sp.points.len() };
            if j == s {
                if sp.kind == "BEZIER" {
                    bail!("a Bezier spline has no points (Blender's expression fails)");
                }
                if i >= count {
                    bail!("spline {s} has {count} points (Blender's expression fails)");
                }
                return Ok(PointAt::CurvePoint { object, index: start + i });
            }
            start += count;
        }
        bail!("'{name}' has {} splines", cu.splines.len());
    }
    bail!("this expression is not implemented natively (only constants, obj().loc, bone().head/.tail, curve points and \
           bounding box corners)")
}

/// mk's `find_armature(name)`: by exact name, then by case-insensitive substring of the armature's or its parent's
/// name, when one matches.
fn find_armature(scene: &Scene, index: &HashMap<&str, usize>, name: &str) -> Result<usize> {
    if let Some(&i) = index.get(name) {
        if scene.objects[i].kind == "ARMATURE" {
            return Ok(i);
        }
    }
    let low = name.to_lowercase();
    let hits: Vec<usize> = scene
        .objects
        .iter()
        .enumerate()
        .filter(|(_, o)| {
            o.kind == "ARMATURE"
                && (o.name.to_lowercase().contains(&low)
                    || o.parent.as_deref().is_some_and(|p| p.to_lowercase().contains(&low)))
        })
        .map(|(i, _)| i)
        .collect();
    match hits.as_slice() {
        &[i] => Ok(i),
        _ => bail!("armature '{name}': {} matches", hits.len()),
    }
}

#[cfg(test)]
mod tests {
    use super::split_added;

    #[test]
    fn a_vector_added_to_or_taken_from_a_point_is_split_off() {
        assert_eq!(split_added("bone('head', 'A_arm').head + Vector((0.0, -0.02, 0.09))").unwrap(), ("bone('head', 'A_arm').head", [0.0, -0.02, 0.09]));
        assert_eq!(split_added(" obj('a').loc - Vector((1, 2, 3)) ").unwrap(), ("obj('a').loc", [-1.0, -2.0, -3.0]));
        assert_eq!(split_added("Vector((1.07, 0.95, 1.54))").unwrap(), ("Vector((1.07, 0.95, 1.54))", [0.0; 3]));
        assert!(split_added("obj('a').loc + Vector((1, 2))").is_err());
    }
}
