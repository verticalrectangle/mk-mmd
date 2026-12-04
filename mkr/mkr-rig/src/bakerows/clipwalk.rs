//! The clip stage on the bake's inputs (docs/native_build.md, "The clip stage's search"): every shot camera's
//! `clip_start` on every frame it is keyed over, from the nearest geometry it sees there, without Blender. The search
//! and the stage over the frames are `clip::walk` (`mkmmd/core/clip.py`, `mkmmd/blender/depth.py`,
//! `mkmmd/blender/build/clip.py`); this is the [`walk::Scene`] it searches, made of what the bake already reads: the
//! frames ([`Frames`]: the evaluator, or Blender's truth dump), the scene file, the property store and the mesh dumps.
//! Blender's behaviour here is found from its numbers (`~/mk-scratch/native/clipwire/probe_*.py`).
//!
//! - **What a frame draws** (`Depth.frame` over `evaluated_depsgraph_get().object_instances`): the objects the
//!   viewport's dependency graph lists, in its order: those with `hide_viewport` off and not hidden in the view layer
//!   (`hide_get()`: the scene file's `view_layers[].hidden`), reached through collections none of
//!   which is excluded or `hide_viewport` (a parent collection's counts, a layer collection's eye does not, a parent
//!   object's switches do not); the order is the view layer's: each collection's
//!   children (in order, depth first) before its own objects, an object in several collections where it comes last.
//!   Of them: a mesh or a curve as itself (its triangles, in its box) where its `hide_render` is off on the frame and
//!   it is in a collection of its own whose `hide_render` is off (or in none); and a bevelled curve's evaluated mesh
//!   as an instance of it, right after it, on every frame whatever `hide_render` says: Blender 4.2 lists a curve
//!   object twice, and the stage takes an instance as a solid box (`Depth.frame`: no `hide_render` test, `_none`
//!   triangles). That box is what the stage keys on: a hidden thread round a camera puts its clip_start at 1 mm.
//! - **Each one's geometry on a frame** (object space, Blender's 32-bit values; modifiers the viewport's,
//!   `show_viewport`): a mesh nothing deforms, its dump's vertices and `loop_triangles`; a mesh with shape keys or
//!   Armature modifiers, `skin::SceneSkin` on the frame's bones and key values; a mesh played from a point cache,
//!   `meshcache::MeshCache` with its animated settings; a bevelled curve, `curvemesh::Tube` on the frame's control
//!   points and bevel depth, and where all of a poly spline's points fall together (within `curvemesh::MERGE`) one
//!   ring of the bevel round them without faces, in the plane of z at angles `2π(j + 1)/n` from x, the tilt left out
//!   (Blender's; curvemesh makes nothing there). A mesh's box (`bound_box`) is the min and max of its vertices; a
//!   curve object's own box is `Tube::bounds` (its control points each grown by its radius). Triangles are Blender's
//!   tessellation of the shape on the frame the search first chunks the thing (a deformed quad split as
//!   `meshcache::Normals::triangles` measured; a triangle as it is).
//! - **The cameras** on a frame: `matrix_world`, lens, shifts, sensor width and clip end from the frame's camera row;
//!   type, sensor fit and panorama type as the scene file stores them; sensor height and the fisheye's lens, field and
//!   polynomial from their slots when animated, else as stored.
//! - **The live frames** (`Clip.__init__`): the scene's `mk_shots`, each entry's frames `int(a)..=int(b)`, its cameras
//!   by output, each output's picture size from the bake's `outputs`.
//!
//! A frame's values are evaluated once per thread for the walk's calls about it (the frame `drawn` asked for, and one
//! other: the frame a thing is chunked on), the deformed meshes made once per frame and thread. The walk asks every
//! live frame twice (its counts pass, then the search), so each is evaluated twice.
//!
//! What the run gives back ([`Clip`]): the bake's `camera_clip` rows ([`Clip::rows`]), the keys `Clip.key` writes
//! into the scene and its report, `Clip.seen` and the `Reach` record as `Reach.save` writes it ([`Clip::json`],
//! [`Clip::reach_npz`]).
//!
//! `Err` (not implemented): freezes (`mk_freeze`); instances (collection, vertex and face instancing, particle
//! systems); several view layers; drawn on a live frame: an object of a kind read as a box (hair curves, point clouds,
//! volumes, grease pencil), a text, surface or metaball, a curve without a bevel (a wire: its centre line), one
//! `curvemesh` does not make, with a modifier but hooks or with its points' radius animated, a cyclic or NURBS spline
//! collapsed to a point, a mesh with another modifier than Armature, a Mesh Cache with shape keys or another
//! modifier, a deformed mesh with a face of more than four corners (Blender's tessellation of it on the frame), a mesh
//! without vertices, a mesh without its dump; an output without a size; a live camera the frames lack.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex};
use std::thread::ThreadId;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail, ensure};
use rayon::prelude::*;
use serde_json::Value;

use super::byframe::CACHE_VALUES;
use super::json::J;
use super::plan::{Inputs, Plan, Src};
use super::source::Frames;
use crate::anim::Animation;
use crate::clip::walk::{self, Drawn, Live, Run, Shot};
use crate::clip::{Fit, Kind, Panorama};
use crate::curvemesh::{self, Tube};
use crate::frame::Frame;
use crate::math::DVec3;
use crate::meshcache::{Mesh, MeshCache, Normals, PointCache, Settings};
use crate::scene::{Generic, Owner, Scene};
use crate::skin::{self, SceneSkin};

/// Kinds of object the search reads as triangles, and as solid boxes (`depth.py` `GEOMETRY`, `BOXES`).
const GEOMETRY: [&str; 5] = ["MESH", "CURVE", "SURFACE", "FONT", "META"];
const BOXES: [&str; 4] = ["CURVES", "POINTCLOUD", "VOLUME", "GPENCIL"];

/// The shot table (`mk_shots`) with each output's picture: `outputs` are the bake's (name, size).
pub fn shots(scene: &Scene, outputs: &[(String, Option<[f64; 2]>)]) -> Result<Vec<Shot>> {
    let custom = &scene.scene.custom.0;
    if let Some(v) = custom.get("mk_freeze") {
        let windows = match v {
            Value::String(s) => J::parse(s).context("scene: mk_freeze")?,
            v => bail!("scene: mk_freeze is not a JSON text: {v}"),
        };
        if windows.as_arr().is_none_or(|w| !w.is_empty()) {
            bail!("clip: freezes (mk_freeze) are not implemented (the world on a frozen frame, the cameras on theirs)");
        }
    }
    let text = match custom.get("mk_shots") {
        None => return Ok(Vec::new()),
        Some(Value::String(s)) => s,
        Some(v) => bail!("scene: mk_shots is not a JSON text: {v}"),
    };
    let doc = J::parse(text).context("scene: mk_shots")?;
    let mut out = Vec::new();
    for e in doc.as_arr().ok_or_else(|| anyhow!("scene: mk_shots is not a list"))? {
        let name = e.get("name").and_then(J::as_str).unwrap_or("?");
        let k = e.arr_at("keyed", name)?;
        let num = |j: Option<&J>| j.and_then(J::as_f64).ok_or_else(|| anyhow!("shot '{name}': keyed is not [a, b]"));
        let keyed = [num(k.first())?, num(k.get(1))?];
        let mut cameras = Vec::new();
        for (output, cam) in e.obj_at("cameras", name)? {
            let camera = cam.as_str().ok_or_else(|| anyhow!("shot '{name}': camera of '{output}' is not a name"))?;
            let size = outputs.iter().find(|o| o.0 == *output).and_then(|o| o.1).ok_or_else(|| {
                anyhow!("shot '{name}': output '{output}' has no size in the bake's outputs (the scene's render resolution, \
                         the stage's fallback, is not in the scene file)")
            })?;
            cameras.push(Live { camera: camera.to_string(), size });
        }
        out.push(Shot { keyed, cameras });
    }
    Ok(out)
}

/// The scene's objects a viewport's dependency graph lists, in its order (the module doc's rule): indices into
/// `Scene::objects`.
pub fn listed(scene: &Scene) -> Result<Vec<usize>> {
    let [vl] = scene.view_layers.as_slice() else {
        bail!("clip: {} view layers (the one the walk sees is not implemented)", scene.view_layers.len());
    };
    ensure!(!scene.collections.is_empty(), "scene file: no collections");
    let by_name: HashMap<&str, usize> = scene.collections.iter().enumerate().map(|(i, c)| (c.name.as_str(), i)).collect();
    let objects: HashMap<&str, usize> = scene.objects.iter().enumerate().map(|(i, o)| (o.name.as_str(), i)).collect();
    // (object, reached through collections none of which hides it in the viewport), post-order
    let mut seq: Vec<(usize, bool)> = Vec::new();
    fn walk(
        scene: &Scene,
        vl: &crate::scene::ViewLayer,
        by_name: &HashMap<&str, usize>,
        objects: &HashMap<&str, usize>,
        c: usize,
        open: bool,
        seq: &mut Vec<(usize, bool)>,
    ) -> Result<()> {
        let col = &scene.collections[c];
        // the master collection's layer collection is `Scene Collection`, as its name in the file
        let lc = vl
            .layer_collections
            .get(col.name.as_str())
            .ok_or_else(|| anyhow!("view layer '{}': no layer collection '{}'", vl.name, col.name))?;
        if lc.exclude {
            return Ok(());
        }
        let open = open && !col.hide_viewport;
        for ch in &col.children {
            let &i = by_name.get(ch.as_str()).ok_or_else(|| anyhow!("collection '{}': no child '{ch}'", col.name))?;
            walk(scene, vl, by_name, objects, i, open, seq)?;
        }
        for o in &col.objects {
            let &i = objects.get(o.as_str()).ok_or_else(|| anyhow!("collection '{}': no object '{o}'", col.name))?;
            seq.push((i, open));
        }
        Ok(())
    }
    walk(scene, vl, &by_name, &objects, 0, true, &mut seq)?;
    let mut last = vec![usize::MAX; scene.objects.len()];
    let mut open = vec![false; scene.objects.len()];
    for (k, &(o, op)) in seq.iter().enumerate() {
        last[o] = k;
        open[o] |= op;
    }
    Ok(seq
        .iter()
        .enumerate()
        .filter(|&(k, &(o, _))| {
            last[o] == k && open[o] && !scene.objects[o].hide_viewport && !vl.hidden.contains(&scene.objects[o].name)
        })
        .map(|(_, &(o, _))| o)
        .collect())
}

/// The mesh dumps the search reads (`--meshes DIR`: `DIR/<object name>/`), read in parallel; a folder shared by
/// several objects (a symlink to one dump) is read once.
pub struct Meshes {
    by_object: HashMap<usize, std::result::Result<Arc<Mesh>, String>>,
    /// Seconds reading them, and how many dumps.
    pub read_s: f64,
    pub dumps: usize,
}

impl Meshes {
    /// The dumps of every mesh object the search may draw ([`listed`]); one missing is an `Err` only if it is drawn.
    pub fn read(scene: &Scene, dir: Option<&Path>) -> Result<Meshes> {
        let t = Instant::now();
        let mut wanted: Vec<(usize, PathBuf)> = Vec::new();
        if let Some(d) = dir {
            for o in listed(scene)? {
                let ob = &scene.objects[o];
                if ob.kind == "MESH" {
                    wanted.push((o, d.join(&ob.name)));
                }
            }
        }
        let mut by_path: HashMap<PathBuf, Vec<usize>> = HashMap::new();
        let mut missing = HashMap::new();
        for (o, p) in wanted {
            match std::fs::canonicalize(&p) {
                Ok(c) => by_path.entry(c).or_default().push(o),
                Err(_) => {
                    missing.insert(o, Err(format!("no mesh dump {} (--meshes)", p.display())));
                }
            }
        }
        let paths: Vec<(PathBuf, Vec<usize>)> = by_path.into_iter().collect();
        let read: Vec<std::result::Result<Arc<Mesh>, String>> =
            paths.par_iter().map(|(p, _)| Mesh::read(p).map(Arc::new).map_err(|e| format!("{e:#}"))).collect();
        let dumps = paths.len();
        let mut by_object = missing;
        for ((_, objects), m) in paths.into_iter().zip(read) {
            for o in objects {
                by_object.insert(o, m.clone());
            }
        }
        Ok(Meshes { by_object, read_s: t.elapsed().as_secs_f64(), dumps })
    }

    /// From dumps already read, by object name (a caller's own, a test's).
    pub fn from_meshes(scene: &Scene, meshes: Vec<(String, Mesh)>) -> Result<Meshes> {
        let mut by_object = HashMap::new();
        let dumps = meshes.len();
        for (name, m) in meshes {
            let o = scene.objects.iter().position(|o| o.name == name).ok_or_else(|| anyhow!("no object '{name}'"))?;
            by_object.insert(o, Ok(Arc::new(m)));
        }
        Ok(Meshes { by_object, read_s: 0.0, dumps })
    }
}

/// A deformed mesh's triangles on a shape.
enum Tris {
    /// Every face a triangle: the dump's.
    Fixed(Vec<[u32; 3]>),
    /// Quads among them: split on the shape (`Normals::triangles`), corners to vertices.
    Split(Normals),
}

/// How a drawn object's geometry is made on a frame.
enum Geom<'m> {
    /// A mesh nothing deforms: its dump's vertices, triangles (vertex indices) and box.
    Still { mesh: &'m Mesh, tris: Vec<[u32; 3]>, lo: DVec3, hi: DVec3 },
    /// Shape keys and Armature modifiers.
    Skin { mesh: &'m Mesh, skin: SceneSkin, tris: Tris },
    /// A Mesh Cache modifier: its playback and the settings the frames animate ([`CACHE_VALUES`]).
    Cache { mesh: &'m Mesh, player: MeshCache<'m>, values: [Src; 6], tris: Tris },
    /// A bevelled curve: its control points are `Frame::curves[curve]`; its splines.
    Tube { tube: Tube, depth: Src, curve: usize, splines: Vec<SplineAt> },
    /// Not implemented: an `Err` on a frame it is drawn.
    No(String),
}

/// A listed object: `own`, drawn as itself where it is not `hide_render` (it is in a drawn collection); `instance`,
/// its evaluated mesh drawn as an instance on every frame (a bevelled curve: Blender 4.2 lists a curve object twice,
/// itself and its mesh as an instance of it, and the stage takes an instance as a solid box whatever `hide_render`).
struct Thing<'m> {
    object: usize,
    own: bool,
    instance: bool,
    geom: Geom<'m>,
}

/// A live camera's settings besides the frame's camera row.
struct CamSpec {
    object: usize,
    /// Its row in `Frame::cameras`.
    row: usize,
    kind: Kind,
    fit: Fit,
    panorama: Panorama,
    sensor_height: Src,
    fisheye_lens: Src,
    fisheye_fov: Src,
    polynomial: [Src; 5],
}

/// A thing's geometry on one frame (a deformed one).
#[derive(Default)]
struct Made {
    frame: Option<i64>,
    skin: Option<skin::Evaluated>,
    pos: Vec<[f32; 3]>,
    tri: Vec<[u32; 3]>,
    nv: usize,
    nt: usize,
    lo: DVec3,
    hi: DVec3,
}

impl Made {
    fn positions(&self) -> &[[f32; 3]] {
        match &self.skin {
            Some(e) => &e.positions,
            None => &self.pos[..self.nv],
        }
    }
}

/// One frame's values, and the things made on it.
struct Slot {
    frame: Option<i64>,
    fr: Frame,
    made: Vec<Made>,
}

/// A thread's frames and scratch.
struct Local<S> {
    state: S,
    slots: [Slot; 2],
    skin: Vec<Option<skin::Work>>,
    tube: Vec<Option<curvemesh::Work>>,
    normals: Vec<[f32; 3]>,
}

/// The bake's inputs as the search's scene.
struct Search<'a, F: Frames> {
    frames: &'a F,
    scene: &'a Scene,
    things: Vec<Thing<'a>>,
    cams: HashMap<String, CamSpec>,
    locals: Mutex<HashMap<ThreadId, Box<Local<F::State>>>>,
    eval_ns: AtomicU64,
    evals: AtomicU64,
    /// Per kind made (skin, cache, tube): nanoseconds, and how many.
    make_ns: [AtomicU64; 3],
    made: [AtomicU64; 3],
    /// The first live frame: the meshes are chunked from their mesh there (`Chunks::Fixed`).
    first: i64,
}

fn value(s: &Src, fr: &Frame) -> f64 {
    match s {
        Src::Const(x) => *x,
        Src::Slot(i) => fr.slots[*i],
        Src::Unfed(_) => f64::NAN,
    }
}

/// `path[index]` of `owner`: its slot when animated, else the stored value.
fn src(anim: &Animation, owner: &Owner, path: &str, index: usize, stored: Result<f64>, what: &str) -> Result<Src> {
    match anim.slot(owner, path, index) {
        Some(s) => Ok(Src::Slot(s)),
        None => Ok(Src::Const(stored.with_context(|| format!("{what}: not animated, and not in the scene file"))?)),
    }
}

fn owner(collection: &str, name: &str) -> Owner {
    Owner { collection: collection.into(), name: name.into(), embedded: None }
}

/// The triangles of a deformed mesh's shapes, or why they are not implemented.
fn tris_of(mesh: &Mesh) -> std::result::Result<Tris, String> {
    let sizes = mesh.face_offsets.windows(2).map(|w| w[1] - w[0]);
    if sizes.clone().all(|n| n == 3) {
        return Ok(Tris::Fixed(rest_tris(mesh)));
    }
    if sizes.clone().any(|n| n > 4) {
        return Err("a deformed mesh with a face of more than four corners (Blender's tessellation of it on a frame is \
                    not implemented)"
            .into());
    }
    Normals::new(mesh).map(Tris::Split).map_err(|e| format!("{e:#}"))
}

/// The dump's `loop_triangles` as vertex indices.
fn rest_tris(mesh: &Mesh) -> Vec<[u32; 3]> {
    let cv = &mesh.corner_verts;
    mesh.tri_corners.iter().map(|t| [cv[t[0] as usize], cv[t[1] as usize], cv[t[2] as usize]]).collect()
}

fn bounds(p: &[[f32; 3]]) -> (DVec3, DVec3) {
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for q in p {
        for a in 0..3 {
            lo[a] = lo[a].min(q[a]);
            hi[a] = hi[a].max(q[a]);
        }
    }
    let v = |x: [f32; 3]| DVec3::new(x[0] as f64, x[1] as f64, x[2] as f64);
    (v(lo), v(hi))
}

/// Whether `_in_drawn_collection`: no collection, or one of its own whose hide_render is off.
fn in_drawn_collection(scene: &Scene, o: usize) -> bool {
    let ob = &scene.objects[o];
    ob.collections.is_empty()
        || ob.collections.iter().any(|c| scene.collections.iter().find(|x| &x.name == c).is_some_and(|x| !x.hide_render))
}

/// What one listed object is to the search: `None` when it is never drawn.
fn thing<'m, F: Frames>(
    scene: &Scene,
    inputs: &Inputs,
    anim: &Animation,
    frames: &F,
    meshes: &'m Meshes,
    o: usize,
) -> Result<Option<Thing<'m>>> {
    let ob = &scene.objects[o];
    let kind = ob.kind.as_str();
    if !GEOMETRY.contains(&kind) && !BOXES.contains(&kind) {
        return Ok(None);
    }
    let own = in_drawn_collection(scene, o);
    if !own && kind != "CURVE" {
        return Ok(None);
    }
    let thing = |geom: Geom<'m>| Ok(Some(Thing { object: o, own, instance: false, geom }));
    let shown: Vec<&crate::scene::Modifier> =
        ob.modifiers.iter().filter(|m| m.props.0.get("show_viewport").and_then(Value::as_bool).unwrap_or(true)).collect();
    if let Some(m) = shown.iter().find(|m| m.kind == "PARTICLE_SYSTEM") {
        bail!("clip: '{}' has a particle system '{}': instances are not implemented", ob.name, m.name);
    }
    let no = |why: String| thing(Geom::No(why));
    match kind {
        "MESH" => {
            let mesh: &'m Mesh = match meshes.by_object.get(&o) {
                Some(Ok(m)) => m,
                Some(Err(why)) => return no(why.clone()),
                None => return no("no mesh dump (--meshes)".into()),
            };
            if mesh.vertex_count() == 0 {
                return no("a mesh without vertices (Blender's box of it is not implemented)".into());
            }
            let keys = scene.shape_keys_of(ob)?.is_some();
            let kinds: Vec<&str> = shown.iter().map(|m| m.kind.as_str()).collect();
            if kinds.is_empty() && !keys {
                let (lo, hi) = bounds(&mesh.positions);
                return thing(Geom::Still { mesh, tris: rest_tris(mesh), lo, hi });
            }
            if kinds.iter().all(|&k| k == "ARMATURE") {
                let skin = match SceneSkin::new(scene, frames.layout(), &ob.name, mesh) {
                    Ok(s) => s,
                    Err(e) => return no(format!("{e:#}")),
                };
                return thing(match tris_of(mesh) {
                    Ok(tris) => Geom::Skin { mesh, skin, tris },
                    Err(why) => Geom::No(why),
                });
            }
            if let [m] = shown.as_slice()
                && m.kind == "MESH_CACHE"
            {
                if keys {
                    return no("a Mesh Cache over shape keys".into());
                }
                let mut settings = match Settings::from_modifier(m) {
                    Ok(s) => s,
                    Err(e) => return no(format!("{e:#}")),
                };
                if let Some((old, new)) = inputs.remap.iter().find(|(old, _)| settings.file.starts_with(old.as_str())) {
                    settings.file = format!("{new}{}", &settings.file[old.len()..]);
                }
                let file = PointCache::open(&settings.file, settings.format)
                    .with_context(|| format!("'{}': its mesh cache (--remap OLD=NEW for a moved project)", ob.name))?;
                let fps = scene.scene.fps as f64 / scene.scene.fps_base;
                let v = &settings.values;
                let stored = [v.frame_start, v.frame_scale, v.eval_frame, v.eval_time, v.eval_factor, v.factor];
                let modifier_owner = owner("objects", &ob.name);
                let mut values = Vec::new();
                for (name, x) in CACHE_VALUES.iter().zip(stored) {
                    let path = format!("modifiers[\"{}\"].{name}", m.name.replace('\\', "\\\\").replace('"', "\\\""));
                    values.push(src(anim, &modifier_owner, &path, 0, Ok(x), &ob.name)?);
                }
                let player = MeshCache::new(mesh, settings, file, fps)?;
                return thing(match tris_of(mesh) {
                    Ok(tris) => Geom::Cache { mesh, player, values: values.try_into().expect("six"), tris },
                    Err(why) => Geom::No(why),
                });
            }
            no(format!("a mesh with modifiers {kinds:?}{} (Armature and Mesh Cache are implemented)", if keys { " and shape keys" } else { "" }))
        }
        "CURVE" => {
            let data = ob.data.as_deref().ok_or_else(|| anyhow!("curve object '{}' has no data", ob.name))?;
            let cu = scene.curve(data)?;
            let depth = src(anim, &owner("curves", &cu.name), "bevel_depth", 0, cu.f64("bevel_depth"), &cu.name)?;
            // a wire (no bevel) has no mesh to be an instance; a bevelled curve's is drawn whatever else holds
            let instance = !matches!(depth, Src::Const(d) if d <= 0.0);
            let geom = if !instance {
                Geom::No("a curve without a bevel (a wire: its mesh, the evaluated centre line, is not implemented)".into())
            } else if let Some(m) = shown.iter().find(|m| m.kind != "HOOK") {
                Geom::No(format!("a curve with a {} modifier", m.kind))
            } else if let Some(s) = anim.slots().iter().find(|s| scene.anim[s.owner].owner == owner("curves", &cu.name) && s.path.ends_with(".radius")) {
                Geom::No(format!("a curve whose points' radius is animated ({})", s.path))
            } else {
                match Tube::new(cu) {
                    Ok(tube) => {
                        let curve = frames
                            .layout()
                            .curves
                            .iter()
                            .position(|&c| c == o)
                            .ok_or_else(|| anyhow!("curve '{}' is not among the frames' curves", ob.name))?;
                        let mut start = 0;
                        let mut splines = Vec::new();
                        for s in &cu.splines {
                            let open_poly = s.kind == "POLY" && !s.bool("use_cyclic_u")?;
                            let radius = s.points.first().map_or(0.0, |p| p.radius);
                            splines.push(SplineAt { start, count: s.points.len(), radius, open_poly });
                            start += s.points.len();
                        }
                        Geom::Tube { tube, depth, curve, splines }
                    }
                    Err(e) => Geom::No(format!("{e:#}")),
                }
            };
            if !own && !instance {
                return Ok(None);
            }
            Ok(Some(Thing { object: o, own, instance, geom }))
        }
        k if BOXES.contains(&k) => no(format!("a {k} object (read as a solid box: its box is not implemented)")),
        k => no(format!("a {k} object (its mesh is not implemented)")),
    }
}

fn cam_spec<F: Frames>(scene: &Scene, anim: &Animation, frames: &F, name: &str) -> Result<CamSpec> {
    let object = scene.objects.iter().position(|o| o.name == name).ok_or_else(|| anyhow!("clip: no camera object '{name}'"))?;
    let ob = &scene.objects[object];
    ensure!(ob.kind == "CAMERA", "clip: '{name}' is a {} object, not a camera", ob.kind);
    let data = ob.data.as_deref().ok_or_else(|| anyhow!("camera '{name}' has no data"))?;
    let cd = scene.camera(data)?;
    let own = owner("cameras", data);
    let f = |p: &str| src(anim, &own, p, 0, cd.f64(p), &format!("camera '{data}' {p}"));
    let kind = Kind::from_blender(cd.str("type")?)?;
    Ok(CamSpec {
        object,
        row: frames.layout().cameras.iter().position(|&c| c == object).ok_or_else(|| anyhow!("camera '{name}' is not among the frames' cameras"))?,
        kind,
        fit: Fit::from_blender(cd.str("sensor_fit")?)?,
        panorama: if kind == Kind::Pano { Panorama::from_blender(cd.str("panorama_type")?)? } else { Panorama::FisheyeEquisolid },
        sensor_height: f("sensor_height")?,
        fisheye_lens: f("fisheye_lens")?,
        fisheye_fov: f("fisheye_fov")?,
        polynomial: [
            f("fisheye_polynomial_k0")?,
            f("fisheye_polynomial_k1")?,
            f("fisheye_polynomial_k2")?,
            f("fisheye_polynomial_k3")?,
            f("fisheye_polynomial_k4")?,
        ],
    })
}

impl<F: Frames> Search<'_, F> {
    fn name(&self, i: usize) -> &str {
        &self.scene.objects[self.things[i].object].name
    }

    /// The calling thread's frames and scratch, for `f`'s span.
    fn with<R>(&self, f: impl FnOnce(&mut Local<F::State>) -> Result<R>) -> Result<R> {
        let id = std::thread::current().id();
        let got = self.locals.lock().expect("a thread failed").remove(&id);
        let mut l = got.unwrap_or_else(|| {
            let slot = || Slot { frame: None, fr: self.frames.new_frame(), made: (0..self.things.len()).map(|_| Made::default()).collect() };
            Box::new(Local {
                state: self.frames.state(),
                slots: [slot(), slot()],
                skin: (0..self.things.len()).map(|_| None).collect(),
                tube: (0..self.things.len()).map(|_| None).collect(),
                normals: Vec::new(),
            })
        });
        let r = f(&mut l);
        self.locals.lock().expect("a thread failed").insert(id, l);
        r
    }

    /// The slot holding frame `f`, evaluated into the first (`current`: the frame `drawn` asks for) or the second.
    fn slot(&self, l: &mut Local<F::State>, f: i64, current: bool) -> Result<usize> {
        if l.slots[0].frame == Some(f) {
            return Ok(0);
        }
        if l.slots[1].frame == Some(f) {
            if current {
                l.slots.swap(0, 1);
                return Ok(0);
            }
            return Ok(1);
        }
        let s = if current { 0 } else { 1 };
        let t = Instant::now();
        l.slots[s].frame = None;
        self.frames.frame(&mut l.state, f as f64, &mut l.slots[s].fr)?;
        l.slots[s].frame = Some(f);
        self.eval_ns.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        self.evals.fetch_add(1, Relaxed);
        Ok(s)
    }

    /// Thing `i`'s geometry on slot `s`'s frame `f`.
    fn make(&self, l: &mut Local<F::State>, s: usize, i: usize, f: i64) -> Result<()> {
        let Local { slots, skin: skin_work, tube: tube_work, normals, .. } = l;
        let Slot { fr, made, .. } = &mut slots[s];
        let m = &mut made[i];
        if m.frame == Some(f) {
            return Ok(());
        }
        let t = Instant::now();
        m.frame = None;
        match &self.things[i].geom {
            Geom::Skin { skin, .. } => {
                let out = m.skin.get_or_insert_with(|| skin.skin.evaluated());
                let work = skin_work[i].get_or_insert_with(|| skin.skin.work());
                skin.deform_frame(fr, work, out)?;
                m.nv = out.positions.len();
            }
            Geom::Cache { mesh, player, values, .. } => {
                let mut v = player.settings.values;
                for (name, s) in CACHE_VALUES.iter().zip(values) {
                    if !matches!(s, Src::Const(_)) {
                        v.set(name, value(s, fr))?;
                    }
                }
                m.pos.resize(mesh.vertex_count(), [0.0; 3]);
                player.positions(f as f64, &v, &mut m.pos)?;
                m.nv = m.pos.len();
            }
            Geom::Tube { tube, depth, curve, .. } => {
                let work = tube_work[i].get_or_insert_with(|| tube.work());
                m.pos.resize(tube.max_vertices(), [0.0; 3]);
                m.tri.resize(tube.max_triangles(), [0; 3]);
                if normals.len() < tube.max_vertices() {
                    normals.resize(tube.max_vertices(), [0.0; 3]);
                }
                let sh = tube.eval(&fr.curves[*curve], value(depth, fr), work, &mut m.pos, normals, &mut m.tri)
                    .with_context(|| format!("curve '{}' on frame {f}", self.name(i)))?;
                m.nv = sh.vertices;
                m.nt = sh.triangles;
                // A spline whose points all fall together: Blender 4.2 makes one ring of the bevel there without
                // faces, in the plane of z, at angles 2π(j + 1)/n from x, the tilt left out (curvemesh makes nothing)
                let points = &fr.curves[*curve];
                for sp in self.collapsed(i, points)? {
                    let n = tube.ring();
                    let c = points[sp.start];
                    let r = value(depth, fr) * sp.radius;
                    if m.pos.len() < m.nv + n {
                        m.pos.resize(m.nv + n, [0.0; 3]);
                    }
                    for j in 0..n {
                        let (sin, cos) = (std::f64::consts::TAU * (j + 1) as f64 / n as f64).sin_cos();
                        m.pos[m.nv + j] = [(c[0] + r * cos) as f32, (c[1] + r * sin) as f32, c[2] as f32];
                    }
                    m.nv += n;
                }
            }
            Geom::Still { .. } | Geom::No(_) => unreachable!("made only for deformed things"),
        }
        ensure!(m.nv > 0, "clip: '{}' has no vertices on frame {f} (Blender's box of it is not implemented)", self.name(i));
        (m.lo, m.hi) = bounds(m.positions());
        m.frame = Some(f);
        let kind = match &self.things[i].geom {
            Geom::Skin { .. } => 0,
            Geom::Cache { .. } => 1,
            _ => 2,
        };
        self.make_ns[kind].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        self.made[kind].fetch_add(1, Relaxed);
        Ok(())
    }

    /// What frame `f` draws, with the boxes (`boxes`) or only the counts of the things with a mesh.
    fn list(&self, f: i64, boxes: bool, mut each: impl FnMut(Drawn)) -> Result<()> {
        self.with(|l| {
            let s = self.slot(l, f, true)?;
            for (i, t) in self.things.iter().enumerate() {
                let own = t.own && !l.slots[s].fr.hide_render[t.object];
                if !own && !t.instance {
                    continue;
                }
                let world = l.slots[s].fr.matrix_world[t.object];
                let (lo, hi, counts) = match &t.geom {
                    Geom::No(why) => bail!("clip: '{}' is drawn on frame {f}: {why}", self.name(i)),
                    Geom::Still { mesh, tris, lo, hi } => (*lo, *hi, [mesh.vertex_count(), tris.len()]),
                    Geom::Skin { mesh, .. } | Geom::Cache { mesh, .. } if !boxes => {
                        (DVec3::ZERO, DVec3::ZERO, [mesh.vertex_count(), mesh.tri_corners.len()])
                    }
                    Geom::Skin { mesh, .. } | Geom::Cache { mesh, .. } => {
                        self.make(l, s, i, f)?;
                        let m = &l.slots[s].made[i];
                        (m.lo, m.hi, [mesh.vertex_count(), mesh.tri_corners.len()])
                    }
                    Geom::Tube { tube, curve, .. } => {
                        if own || boxes {
                            self.make(l, s, i, f)?;
                        }
                        let m = &l.slots[s].made[i];
                        // itself: its triangles, in its saved bounds (`Tube::bounds`: the control points each grown
                        // by its radius)
                        if own {
                            let (lo, hi) = match boxes {
                                true => {
                                    let (lo, hi) = tube.bounds(&l.slots[s].fr.curves[*curve])?;
                                    (DVec3::from(lo), DVec3::from(hi))
                                }
                                false => (DVec3::ZERO, DVec3::ZERO),
                            };
                            each(Drawn { name: i, lo, hi, world, mesh: Some([m.nv, m.nt]) });
                        }
                        // its mesh as an instance: a solid box
                        if boxes {
                            each(Drawn { name: i, lo: m.lo, hi: m.hi, world, mesh: None });
                        }
                        continue;
                    }
                };
                each(Drawn { name: i, lo, hi, world, mesh: Some(counts) });
            }
            Ok(())
        })
    }

    /// Curve thing `i`'s splines whose points all fall together on a frame (`points`): an open poly spline of two
    /// points or more, every one within `curvemesh::MERGE` of its first in every coordinate (curvemesh's merge).
    /// Another kind of spline collapsed is an `Err` (Blender's mesh of it not measured).
    fn collapsed<'s>(&'s self, i: usize, points: &'s [[f64; 4]]) -> Result<impl Iterator<Item = &'s SplineAt> + 's> {
        let Geom::Tube { splines, .. } = &self.things[i].geom else { unreachable!("a curve thing") };
        let fallen = |sp: &SplineAt| {
            let p = &points[sp.start..sp.start + sp.count];
            sp.count >= 2 && p.iter().all(|q| (0..3).all(|a| (q[a] - p[0][a]).abs() < curvemesh::MERGE))
        };
        if let Some(sp) = splines.iter().find(|sp| !sp.open_poly && fallen(sp)) {
            bail!("clip: curve '{}': a cyclic or NURBS spline whose points all fall together (points {}..{}): Blender's \
                   mesh of it is not implemented", self.name(i), sp.start, sp.start + sp.count);
        }
        Ok(splines.iter().filter(move |sp| fallen(sp)))
    }
}

/// A curve's spline: its points in `Frame::curves`' entry, its first point's radius, whether an open poly spline.
struct SplineAt {
    start: usize,
    count: usize,
    radius: f64,
    open_poly: bool,
}

impl<F: Frames> walk::Scene for Search<'_, F> {
    /// No counts pass: a mesh's triangles never change (chunked from the first live frame), a curve's may (chunked on
    /// each frame it is read).
    fn runs(&self) -> bool {
        false
    }

    fn chunks(&self, name: usize) -> walk::Chunks {
        match self.things[name].geom {
            Geom::Tube { .. } => walk::Chunks::EachFrame,
            _ => walk::Chunks::Fixed(self.first),
        }
    }

    fn drawn(&self, frame: i64, out: &mut Vec<Drawn>) -> Result<()> {
        out.clear();
        self.list(frame, true, |d| out.push(d))
    }

    fn meshes(&self, frame: i64, out: &mut Vec<(usize, [usize; 2])>) -> Result<()> {
        out.clear();
        self.list(frame, false, |d| {
            if let Some(m) = d.mesh {
                out.push((d.name, m));
            }
        })
    }

    fn vertices(&self, frame: i64, name: usize, out: &mut Vec<DVec3>) -> Result<()> {
        out.clear();
        let v = |p: &[f32; 3]| DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64);
        if let Geom::Still { mesh, .. } = &self.things[name].geom {
            out.extend(mesh.positions.iter().map(v));
            return Ok(());
        }
        self.with(|l| {
            let s = self.slot(l, frame, false)?;
            self.make(l, s, name, frame)?;
            out.extend(l.slots[s].made[name].positions().iter().map(v));
            Ok(())
        })
    }

    fn triangles(&self, frame: i64, name: usize, out: &mut Vec<[u32; 3]>) -> Result<()> {
        out.clear();
        let split = match &self.things[name].geom {
            Geom::Still { tris, .. } | Geom::Skin { tris: Tris::Fixed(tris), .. } | Geom::Cache { tris: Tris::Fixed(tris), .. } => {
                out.extend_from_slice(tris);
                return Ok(());
            }
            Geom::Skin { mesh, tris: Tris::Split(n), .. } | Geom::Cache { mesh, tris: Tris::Split(n), .. } => Some((mesh, n)),
            Geom::Tube { .. } => None,
            Geom::No(why) => bail!("clip: '{}': {why}", self.name(name)),
        };
        self.with(|l| {
            let s = self.slot(l, frame, false)?;
            self.make(l, s, name, frame)?;
            let m = &l.slots[s].made[name];
            match split {
                Some((mesh, n)) => {
                    let mut corners = vec![[0u32; 3]; n.triangle_count()];
                    n.triangles(m.positions(), &mut corners)?;
                    let cv = &mesh.corner_verts;
                    out.extend(corners.iter().map(|t| [cv[t[0] as usize], cv[t[1] as usize], cv[t[2] as usize]]));
                }
                None => out.extend_from_slice(&m.tri[..m.nt]),
            }
            Ok(())
        })
    }

    fn camera(&self, frame: i64, name: &str) -> Result<walk::Camera> {
        let c = self.cams.get(name).ok_or_else(|| anyhow!("clip: camera '{name}' is not a live camera"))?;
        self.with(|l| {
            let s = self.slot(l, frame, false)?;
            let fr = &l.slots[s].fr;
            let row = &fr.cameras[c.row];
            let v = |s: &Src| value(s, fr);
            Ok(walk::Camera {
                world: fr.matrix_world[c.object],
                kind: c.kind,
                lens: row[0],
                sensor_width: row[3],
                sensor_height: v(&c.sensor_height),
                fit: c.fit,
                shift: [row[1], row[2]],
                clip_end: row[5],
                panorama: c.panorama,
                fisheye_lens: v(&c.fisheye_lens),
                fisheye_fov: v(&c.fisheye_fov),
                polynomial: [v(&c.polynomial[0]), v(&c.polynomial[1]), v(&c.polynomial[2]), v(&c.polynomial[3]), v(&c.polynomial[4])],
            })
        })
    }
}

/// Where the time went (seconds; `*_cpu_s` summed over the threads).
#[derive(Debug, Clone, Default)]
pub struct Times {
    /// Making the search's scene: the things (skins, caches, tubes), the cameras.
    pub build_s: f64,
    /// The walk (`walk::run`: the counts' pass, then the frames searched), wall.
    pub walk_s: f64,
    /// Evaluating frames (how many: each live frame twice, the counts' pass and the search's, and a frame a thing
    /// is chunked on when another is in hand), and making deformed geometry (per kind: skinned and shape-keyed
    /// meshes, mesh caches, curves; how many).
    pub eval_cpu_s: f64,
    pub evals: u64,
    pub make_cpu_s: [f64; 3],
    pub made: [u64; 3],
    pub threads: usize,
}

/// The stage's work on the bake's inputs.
pub struct Clip {
    pub run: Run,
    pub live: BTreeMap<i64, Vec<Live>>,
    /// `Drawn::name` -> its object's name.
    pub names: Vec<String>,
    /// Camera object -> its data's name.
    pub data: HashMap<String, String>,
    pub times: Times,
}

/// The stage on the bake's frames: every live camera searched on every frame it is live on (`frames` evaluated on
/// them), its keys and records. `outputs`: the bake's `(name, size)`; `inputs.anim` must be the property store the
/// frames' slots come from.
pub fn search<F: Frames>(scene: &Scene, inputs: &Inputs, meshes: &Meshes, frames: &F, outputs: &[(String, Option<[f64; 2]>)]) -> Result<Clip> {
    let shots = shots(scene, outputs)?;
    let live = walk::live(&shots);
    let t = Instant::now();
    let mut sc = Search::new(scene, inputs, meshes, frames, live.values().flatten().map(|l| l.camera.as_str()))?;
    sc.first = live.keys().next().copied().unwrap_or(0);
    let build_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let run = walk::run(&sc, &live)?;
    let times = Times {
        build_s,
        walk_s: t.elapsed().as_secs_f64(),
        eval_cpu_s: sc.eval_ns.load(Relaxed) as f64 * 1e-9,
        evals: sc.evals.load(Relaxed),
        make_cpu_s: sc.make_ns.each_ref().map(|x| x.load(Relaxed) as f64 * 1e-9),
        made: sc.made.each_ref().map(|x| x.load(Relaxed)),
        threads: rayon::current_num_threads(),
    };
    let names = sc.things.iter().map(|t| scene.objects[t.object].name.clone()).collect();
    let data = sc.cams.iter().map(|(c, s)| (c.clone(), scene.objects[s.object].data.clone().unwrap_or_default())).collect();
    Ok(Clip { run, live, names, data, times })
}

/// What the search draws on `frame` (`Depth.frame`), in its order: each entry's object, box in its own frame and
/// (vertex, triangle) counts (None: a solid box, a curve's mesh as an instance). For a proof against Blender's.
pub fn drawn_on<F: Frames>(scene: &Scene, inputs: &Inputs, meshes: &Meshes, frames: &F, frame: i64) -> Result<Vec<(String, DVec3, DVec3, Option<[usize; 2]>)>> {
    let sc = Search::new(scene, inputs, meshes, frames, std::iter::empty())?;
    let mut out = Vec::new();
    walk::Scene::drawn(&sc, frame, &mut out)?;
    Ok(out.iter().map(|d| (sc.name(d.name).to_string(), d.lo, d.hi, d.mesh)).collect())
}

impl<'a, F: Frames> Search<'a, F> {
    /// The things every frame may draw and the cameras `cameras` (each name once or more).
    fn new<'c>(scene: &'a Scene, inputs: &Inputs, meshes: &'a Meshes, frames: &'a F, cameras: impl Iterator<Item = &'c str>) -> Result<Self> {
        let anim = inputs.anim.ok_or_else(|| anyhow!("clip: the search needs the property store (anim)"))?;
        let mut things = Vec::new();
        for o in listed(scene)? {
            let ob = &scene.objects[o];
            let inst = ob.props.0.get("instance_type").and_then(Value::as_str).unwrap_or("NONE");
            let instancing = match inst {
                "COLLECTION" => ob.props.0.get("instance_collection").is_some_and(|c| !c.is_null()),
                "VERTS" | "FACES" => scene.objects.iter().any(|c| c.parent.as_deref() == Some(ob.name.as_str())),
                _ => false,
            };
            if instancing {
                bail!("clip: '{}' instances ({inst}): instances are not implemented", ob.name);
            }
            if let Some(t) = thing(scene, inputs, anim, frames, meshes, o)? {
                things.push(t);
            }
        }
        let mut cams = HashMap::new();
        for c in cameras {
            if !cams.contains_key(c) {
                cams.insert(c.to_string(), cam_spec(scene, anim, frames, c)?);
            }
        }
        Ok(Search {
            frames,
            scene,
            things,
            cams,
            locals: Mutex::new(HashMap::new()),
            eval_ns: AtomicU64::new(0),
            evals: AtomicU64::new(0),
            make_ns: Default::default(),
            made: Default::default(),
            first: 0,
        })
    }
}

/// Python's `round(x, places)` (the decimal nearest the float's exact value).
fn round(x: f64, places: usize) -> f64 {
    format!("{x:.places$}").parse().expect("a number")
}

/// A float as Python's `json` writes it.
fn num(x: f64) -> J {
    J::Num(if x.is_nan() {
        "NaN".into()
    } else if x.is_infinite() {
        if x > 0.0 { "Infinity" } else { "-Infinity" }.into()
    } else if x == x.trunc() && x.abs() < 1e16 {
        format!("{x:.1}")
    } else {
        format!("{x}")
    })
}

impl Clip {
    /// Per camera data, the keys its `clip_start` F-curve holds after `Clip.key`: the last camera keyed with that
    /// data writes it.
    pub fn data_keys(&self) -> HashMap<&str, &[(i64, f64)]> {
        let mut out = HashMap::new();
        for (cam, keys) in &self.run.keys {
            out.insert(self.data[cam].as_str(), keys.as_slice());
        }
        out
    }

    /// The bake's `camera_clip` rows from the keys: per plan camera whose data the stage keyed, its clip_start on
    /// every bake frame (`walk::clip_start_at`); the others keep the scene's own.
    pub fn rows(&self, plan: &mut Plan, scene: &Scene) -> Result<usize> {
        let keys = self.data_keys();
        let mut n = 0;
        for cam in &mut plan.cameras {
            let data = scene.objects[cam.object].data.as_deref().unwrap_or("");
            cam.clip = match keys.get(data) {
                Some(k) => {
                    n += 1;
                    Some((0..plan.frames).map(|i| walk::clip_start_at(k, plan.frame0 + i as f64)).collect::<Result<_>>()?)
                }
                None => None,
            };
        }
        Ok(n)
    }

    /// The stage's report as `Clip.key` leaves it riding the bake (`in`, cameras, frames, near_m rounded as the
    /// Python rounds them, touching); `{"in": "bake"}` without keys.
    pub fn report(&self) -> J {
        let mut r = vec![("in".to_string(), J::str("bake"))];
        if let Some(w) = walk::report(&self.run.keys) {
            r.push(("cameras".into(), J::int(w.cameras as u64)));
            r.push(("frames".into(), J::int(w.frames as u64)));
            r.push(("near_m".into(), J::Arr(vec![num(round(w.near_m[0], 4)), num(round(w.near_m[1], 3)), num(round(w.near_m[2], 2))])));
            r.push(("touching".into(), J::int(w.touching as u64)));
        }
        J::Obj(r)
    }

    /// clip.json: `keys` (per camera keyed, in the order `Clip.key` keys them: the camera object, its data
    /// (`owner`: the `bpy.data` collection and name, as `sc.key` takes it), `path`, `index`, `interp`, `frames`,
    /// `values`), `report`, `seen` (`Clip.seen`: `"frame,j"` -> [least depth, the object it is of]) and `reach` (the
    /// file `Reach.save` would write, [`Clip::reach_npz`], named by the caller).
    pub fn json(&self, reach_file: &str) -> String {
        let keys = self
            .run
            .keys
            .iter()
            .map(|(cam, k)| {
                J::Obj(vec![
                    ("camera".into(), J::str(cam)),
                    ("owner".into(), J::Arr(vec![J::str("cameras"), J::str(&self.data[cam])])),
                    ("path".into(), J::str("clip_start")),
                    ("index".into(), J::int(0)),
                    ("interp".into(), J::str("CONSTANT")),
                    ("frames".into(), J::Arr(k.iter().map(|x| J::i64(x.0)).collect())),
                    ("values".into(), J::Arr(k.iter().map(|x| num(x.1)).collect())),
                ])
            })
            .collect();
        let mut seen = Vec::new();
        for (f, s) in &self.run.frames {
            for (j, x) in s.iter().enumerate() {
                let who = x.who.map_or(J::Null, |w| J::str(&self.names[w]));
                seen.push((format!("{f},{j}"), J::Arr(vec![x.depth.map_or(J::Null, num), who])));
            }
        }
        let mut text = J::Obj(vec![
            ("keys".into(), J::Arr(keys)),
            ("report".into(), self.report()),
            ("seen".into(), J::Obj(seen)),
            ("reach".into(), J::str(reach_file)),
        ])
        .text();
        text.push('\n');
        text
    }

    /// The `Reach` record as `Reach.save` writes it with `np.savez`: `names` (a JSON list, a 0-d unicode array),
    /// `blocks`, `start`, `idx` (int64), `lo`, `hi` (float64 `[n, 3]`), each a `.npy` in an uncompressed zip.
    pub fn reach_npz(&self) -> Vec<u8> {
        let r = &self.run.reach;
        let names = J::Arr(r.names.iter().map(|&n| J::str(&self.names[n])).collect()).text();
        let names = json_ascii(&names);
        let mut start = vec![0i64];
        for b in &r.blocks {
            start.push(start.last().unwrap() + b.idx.len() as i64);
        }
        let ints = |v: &[i64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let rows = |f: &dyn Fn(&walk::ReachBlock) -> &Vec<[f64; 3]>| {
            r.blocks.iter().flat_map(|b| f(b).iter().flatten().flat_map(|x| x.to_le_bytes())).collect::<Vec<u8>>()
        };
        let n = start.last().copied().unwrap_or(0) as usize;
        let blocks: Vec<i64> = r.blocks.iter().map(|b| b.block).collect();
        let idx: Vec<i64> = r.blocks.iter().flat_map(|b| b.idx.iter().map(|&i| i as i64)).collect();
        let chars = names.chars().count();
        zip_stored(&[
            ("names.npy", npy(&format!("<U{chars}"), "()", &names.chars().flat_map(|c| (c as u32).to_le_bytes()).collect::<Vec<u8>>())),
            ("blocks.npy", npy("<i8", &format!("({},)", blocks.len()), &ints(&blocks))),
            ("start.npy", npy("<i8", &format!("({},)", start.len()), &ints(&start))),
            ("idx.npy", npy("<i8", &format!("({n},)"), &ints(&idx))),
            ("lo.npy", npy("<f8", &format!("({n}, 3)"), &rows(&|b| &b.lo))),
            ("hi.npy", npy("<f8", &format!("({n}, 3)"), &rows(&|b| &b.hi))),
        ])
    }
}

/// `json.dumps`' escapes of characters outside ASCII (`ensure_ascii`).
fn json_ascii(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            let mut b = [0u16; 2];
            for u in c.encode_utf16(&mut b) {
                let _ = write!(out, "\\u{u:04x}");
            }
        }
    }
    out
}

/// A `.npy` (format 1.0): the header numpy writes, padded to 64 bytes, then the data.
fn npy(descr: &str, shape: &str, data: &[u8]) -> Vec<u8> {
    let mut h = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    while (10 + h.len() + 1) % 64 != 0 {
        h.push(' ');
    }
    h.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend((h.len() as u16).to_le_bytes());
    out.extend(h.as_bytes());
    out.extend(data);
    out
}

fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (i, t) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        *t = c;
    }
    !data.iter().fold(!0u32, |c, &b| table[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8))
}

/// A zip of stored (uncompressed) members, as `np.savez` makes one.
fn zip_stored(members: &[(&str, Vec<u8>)]) -> Vec<u8> {
    const DATE: u16 = 0x21; // 1980-01-01
    let mut out = Vec::new();
    let mut central = Vec::new();
    for (name, data) in members {
        let (crc, size, at) = (crc32(data), data.len() as u32, out.len() as u32);
        let head = |sig: u32, central: bool, out: &mut Vec<u8>| {
            out.extend(sig.to_le_bytes());
            if central {
                out.extend(20u16.to_le_bytes());
            }
            for v in [20u16, 0, 0, 0, DATE] {
                out.extend(v.to_le_bytes());
            }
            for v in [crc, size, size] {
                out.extend(v.to_le_bytes());
            }
            out.extend((name.len() as u16).to_le_bytes());
            out.extend(0u16.to_le_bytes());
            if central {
                for v in [0u16, 0, 0] {
                    out.extend(v.to_le_bytes());
                }
                out.extend(0u32.to_le_bytes());
                out.extend(at.to_le_bytes());
            }
            out.extend(name.as_bytes());
        };
        head(0x0403_4b50, false, &mut out);
        out.extend(data);
        head(0x0201_4b50, true, &mut central);
    }
    let (cd_at, cd_len, n) = (out.len() as u32, central.len() as u32, members.len() as u16);
    out.extend(central);
    out.extend(0x0605_4b50u32.to_le_bytes());
    for v in [0u16, 0, n, n] {
        out.extend(v.to_le_bytes());
    }
    out.extend(cd_len.to_le_bytes());
    out.extend(cd_at.to_le_bytes());
    out.extend(0u16.to_le_bytes());
    out
}
