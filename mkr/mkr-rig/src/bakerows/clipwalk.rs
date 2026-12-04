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
//! Freezes (`mk_freeze`) are the frames' to hold: a frame searched is the clock's, its values the held world's with
//! the cameras' own ([`Frozen`](super::Frozen)), as Blender's bake runs the stage after `freeze.frame_set`.
//!
//! `Err` (not implemented): instances (collection, vertex and face instancing, particle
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
use std::cell::RefCell;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail, ensure};
use rayon::prelude::*;
use serde_json::Value;

use super::byframe::{Make, CACHE_VALUES, RIBBON_INPUTS};
use super::json::J;
use super::plan::{is_animated, is_ribbon, ribbon_of, DumpExtra, Inputs, Plan, Src};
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
    // an object whose hide_viewport is keyed is listed on the frames it is off ([`Thing::viewport`])
    let keyed = |o: usize| is_animated(scene, &owner("objects", &scene.objects[o].name), "hide_viewport", 0);
    let mut viewport_keyed = vec![false; scene.objects.len()];
    for &(o, _) in &seq {
        if scene.objects[o].hide_viewport {
            viewport_keyed[o] = keyed(o)?;
        }
    }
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
            last[o] == k
                && open[o]
                && (!scene.objects[o].hide_viewport || viewport_keyed[o])
                && !vl.hidden.contains(&scene.objects[o].name)
        })
        .map(|(_, &(o, _))| o)
        .collect())
}

/// The mesh dumps the search reads (`--meshes DIR`: `DIR/<object name>/`), read in parallel; a folder shared by
/// several objects (a symlink to one dump) is read once.
pub struct Meshes {
    by_object: HashMap<usize, std::result::Result<Arc<Mesh>, String>>,
    /// By-frame lit meshes the walk copies from the source bake, read there ([`Meshes::add_copies`]).
    copies: HashMap<usize, Arc<Copied>>,
    /// Seconds reading them, and how many dumps.
    pub read_s: f64,
    pub dumps: usize,
}

/// A by-frame lit mesh the walk copies from the source bake (a text the assembler made frame by frame): per frame its
/// geometry (`frames`, from `frame0`; `extra`: live frames outside the bake, the assembler's `clip_frames`), each
/// geometry's positions (Blender's axes) and triangles.
struct Copied {
    frame0: f64,
    frames: Vec<i64>,
    extra: HashMap<i64, i64>,
    geoms: Vec<(Vec<[f32; 3]>, Vec<[u32; 3]>)>,
}

impl Copied {
    /// The geometry it shows on scene frame `f`, `None` where it shows none: the record's, else `extra`'s, else (a
    /// frame outside the bake the assembler did not give) the nearest bake frame's.
    fn geom(&self, f: i64) -> Option<usize> {
        let k = f as f64 - self.frame0;
        let g = if k >= 0.0 && (k as usize) < self.frames.len() {
            self.frames[k as usize]
        } else if let Some(&g) = self.extra.get(&f) {
            g
        } else {
            self.frames[if k < 0.0 { 0 } else { self.frames.len() - 1 }]
        };
        (g >= 0).then_some(g as usize)
    }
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
        Ok(Meshes { by_object, copies: HashMap::new(), read_s: t.elapsed().as_secs_f64(), dumps })
    }

    /// The by-frame lit meshes `plan` copies from the source bake `src` that are meshes of Geometry Nodes without a
    /// dump here: their geometries read from the source's bake.json and lit.bin (object space, glTF's axes there).
    pub fn add_copies(&mut self, scene: &Scene, plan: &Plan, src: &Path) -> Result<()> {
        let mut want: Vec<(usize, &str, &[i64])> = Vec::new();
        for b in &plan.by_frame {
            let ob = &scene.objects[b.object];
            let nodes = ob.kind == "MESH" && !ob.modifiers.is_empty() && ob.modifiers.iter().all(|m| m.kind == "NODES");
            if let (true, true, Make::Copy { lit_frames: Some(f), .. }) = (b.lit, nodes, &b.make) {
                if !matches!(self.by_object.get(&b.object), Some(Ok(_))) {
                    want.push((b.object, &b.name, f));
                }
            }
        }
        if want.is_empty() {
            return Ok(());
        }
        let doc = J::read(&src.join("bake.json"))?;
        let lit = std::fs::read(src.join("lit.bin")).with_context(|| format!("cannot read {}", src.join("lit.bin").display()))?;
        let words = |off: usize, n: usize| -> Result<Vec<u32>> {
            let b = lit.get(off..off + 4 * n).ok_or_else(|| anyhow!("lit.bin: {n} words at {off}, past its end"))?;
            Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        };
        let recs = doc.at("lit", "the bake")?.arr_at("meshes", "lit")?;
        // members_in.json "clip_frames": {object: {frame: geometry or -1}}, the live frames outside the bake
        let members: Value = match std::fs::read(src.join("members_in.json")) {
            Ok(b) => serde_json::from_slice(&b).context("members_in.json")?,
            Err(_) => Value::Null,
        };
        for (o, name, frames) in want {
            let rec = recs
                .iter()
                .find(|m| m.get("name").and_then(J::as_str) == Some(name))
                .ok_or_else(|| anyhow!("bake.json: no lit mesh '{name}'"))?;
            let mut geoms = Vec::new();
            for g in rec.at("by_frame", name)?.arr_at("geoms", name)? {
                let nv = g.u64_at("vertices", name)? as usize;
                let at = g.at("attributes", name)?.at("position", name)?.u64_at("offset", name)? as usize;
                let tr = g.at("triangles", name)?;
                let (toff, nt) = (tr.u64_at("offset", name)? as usize, tr.u64_at("count", name)? as usize);
                // glTF's (x, z, −y) back to Blender's
                let p = words(at, 3 * nv)?.chunks_exact(3).map(|c| [f32::from_bits(c[0]), -f32::from_bits(c[2]), f32::from_bits(c[1])]).collect();
                let t = words(toff, 3 * nt)?.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
                geoms.push((p, t));
            }
            let mut extra = HashMap::new();
            for (f, g) in members.get("clip_frames").and_then(|c| c.get(name)).and_then(Value::as_object).into_iter().flatten() {
                let f: i64 = f.parse().with_context(|| format!("members_in.json: clip_frames of '{name}': frame '{f}'"))?;
                let g = g.as_i64().ok_or_else(|| anyhow!("members_in.json: clip_frames of '{name}': frame {f} is not a geometry index"))?;
                ensure!(g < geoms.len() as i64, "members_in.json: clip_frames of '{name}': geometry {g} of {}", geoms.len());
                extra.insert(f, g);
            }
            self.copies.insert(o, Arc::new(Copied { frame0: plan.frame0, frames: frames.to_vec(), extra, geoms }));
        }
        Ok(())
    }

    /// From dumps already read, by object name (a caller's own, a test's).
    pub fn from_meshes(scene: &Scene, meshes: Vec<(String, Mesh)>) -> Result<Meshes> {
        let mut by_object = HashMap::new();
        let dumps = meshes.len();
        for (name, m) in meshes {
            let o = scene.objects.iter().position(|o| o.name == name).ok_or_else(|| anyhow!("no object '{name}'"))?;
            by_object.insert(o, Ok(Arc::new(m)));
        }
        Ok(Meshes { by_object, copies: HashMap::new(), read_s: 0.0, dumps })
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
    /// Shape keys and Armature modifiers; `boxer`: its box without every vertex (`skin::bound`).
    Skin { mesh: &'m Mesh, skin: SceneSkin, boxer: skin::bound::Boxer, tris: Tris },
    /// A Mesh Cache modifier: its playback and the settings the frames animate ([`CACHE_VALUES`]).
    Cache { mesh: &'m Mesh, player: MeshCache<'m>, values: [Src; 6], tris: Tris },
    /// A bevelled curve: its control points are `Frame::curves[curve]`.
    Tube { tube: Tube, depth: Src, curve: usize },
    /// A ribbon's surface (`ribbonmesh`): its tree's inputs Grow, Tail, Thick.
    Ribbon { ribbon: crate::ribbonmesh::Ribbon, inputs: [Src; 3] },
    /// A by-frame lit mesh copied from the source bake: its geometry of each frame.
    Frames(Arc<Copied>),
    /// Not implemented: an `Err` on a frame it is drawn.
    No(String),
}

/// A listed object: `own`, drawn as itself where it is not `hide_render` (it is in a drawn collection); `instance`,
/// its evaluated mesh drawn as an instance on every frame (a bevelled curve: Blender 4.2 lists a curve object twice,
/// itself and its mesh as an instance of it, and the stage takes an instance as a solid box whatever `hide_render`);
/// `viewport`: its keyed `hide_viewport` (Blender's viewport graph leaves it out, own and instance, on the frames it
/// is on), `None` when it is off and not keyed.
struct Thing<'m> {
    object: usize,
    own: bool,
    instance: bool,
    viewport: Option<Src>,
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
    /// Its whole mesh was made (a curve's triangles too; else its positions alone: its instance's box).
    full: bool,
    skin: Option<skin::Evaluated>,
    pos: Vec<[f32; 3]>,
    tri: Vec<[u32; 3]>,
    nv: usize,
    nt: usize,
    lo: DVec3,
    hi: DVec3,
    /// A curve's, ribbon's, skinned mesh's or copied geometry's inputs (bits) the arrays above were made from
    /// (empty: none): equal inputs, the same mesh, made again on no frame.
    inputs: Vec<u64>,
    /// Which making of this thread's the arrays are (`Geo::made`): equal, the same vertices.
    version: u64,
}

impl Made {
    /// Whether the arrays were made from these inputs (as far as `full` asks); else they are taken as the next ones.
    fn same_inputs(&mut self, inputs: impl Iterator<Item = u64> + Clone, full: bool) -> bool {
        if (self.full || !full) && !self.inputs.is_empty() && self.inputs.iter().copied().eq(inputs.clone()) {
            return true;
        }
        self.inputs.clear();
        self.inputs.extend(inputs);
        false
    }
}

impl Made {
    fn positions(&self) -> &[[f32; 3]] {
        match &self.skin {
            Some(e) => &e.positions,
            None => &self.pos[..self.nv],
        }
    }
}

/// A thread's geometry: the things made on the frame in hand (`cur`) and on the first live frame (`first`, where
/// the meshes are chunked), with their scratch.
struct Geo {
    cur: Vec<Made>,
    first: Vec<Made>,
    skin: Vec<Option<skin::Work>>,
    boxes: Vec<Option<skin::bound::BoxWork>>,
    tube: Vec<Option<curvemesh::Work>>,
    ribbon: Vec<Option<crate::ribbonmesh::Work>>,
    /// A ribbon's triangles' material slots (unused here).
    mats: Vec<u32>,
    normals: Vec<[f32; 3]>,
    /// Makings so far (from 2^32: a still mesh's version is its thing's number), and a skin's inputs' bits.
    made: u64,
    bits: Vec<u64>,
}

/// A thread's scratch for [`Searcher::frame`], kept from frame to frame.
pub struct Local {
    work: walk::Work,
    geo: RefCell<Geo>,
}

/// The clip stage's search on the bake's inputs, built once (the things every frame may draw, the live cameras) and
/// fed one evaluated frame at a time by the caller's walk over the frames ([`Searcher::frame`], frames in any order
/// and on any thread), its work gathered by [`Searcher::finish`].
pub struct Searcher<'a> {
    scene: &'a Scene,
    things: Vec<Thing<'a>>,
    cams: HashMap<String, CamSpec>,
    /// Frame -> the cameras live on it (`Clip.__init__`).
    pub live: BTreeMap<i64, Vec<Live>>,
    stage: walk::Stage,
    /// The first live frame and its values: the meshes are chunked from their mesh there (`Chunks::Fixed`).
    first: i64,
    first_frame: Frame,
    outs: Mutex<Vec<(i64, walk::FrameOut)>>,
    /// Per kind made (skin, cache, tube): nanoseconds, and how many; the frames' searches (making included).
    make_ns: [AtomicU64; 4],
    made: [AtomicU64; 4],
    search_ns: AtomicU64,
    build_s: f64,
}

/// One frame as the search's scene (`walk::Scene`): the frame in hand and a thread's geometry.
struct View<'s, 'a> {
    s: &'s Searcher<'a>,
    fr: &'s Frame,
    f: i64,
    geo: &'s RefCell<Geo>,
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
    let viewport = match src(anim, &owner("objects", &ob.name), "hide_viewport", 0, Ok(ob.hide_viewport as u8 as f64), &ob.name)? {
        Src::Const(x) if x == 0.0 => None,
        s => Some(s),
    };
    let thing = |geom: Geom<'m>| Ok(Some(Thing { object: o, own, instance: false, viewport: viewport.clone(), geom }));
    let shown: Vec<&crate::scene::Modifier> =
        ob.modifiers.iter().filter(|m| m.props.0.get("show_viewport").and_then(Value::as_bool).unwrap_or(true)).collect();
    if let Some(m) = shown.iter().find(|m| m.kind == "PARTICLE_SYSTEM") {
        bail!("clip: '{}' has a particle system '{}': instances are not implemented", ob.name, m.name);
    }
    let no = |why: String| thing(Geom::No(why));
    match kind {
        "MESH" => {
            if !shown.is_empty() && shown.iter().all(|m| m.kind == "NODES") {
                if is_ribbon(&shown) {
                    let (ribbon, tree) = match ribbon_of(inputs, ob, false)? {
                        Ok(x) => x,
                        Err(why) => return no(why),
                    };
                    let m = shown[0];
                    let modifier_owner = owner("objects", &ob.name);
                    let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
                    let mut values = Vec::new();
                    for (name, id) in RIBBON_INPUTS.iter().zip(&tree.inputs) {
                        let path = format!("modifiers[\"{}\"][\"{}\"]", esc(&m.name), esc(id));
                        let stored = m.custom.0.get(id).and_then(Value::as_f64).ok_or_else(|| anyhow!("ribbon '{}' {name}: no stored value", ob.name));
                        values.push(src(anim, &modifier_owner, &path, 0, stored, &ob.name)?);
                    }
                    return thing(Geom::Ribbon { ribbon, inputs: values.try_into().expect("three") });
                }
                // a mesh whose Geometry Nodes make the same mesh on every frame: its evaluated dump
                let producer = "the part maker's evaluated dump (part.json `meshes_eval`), given by the bake's assembler";
                let mesh: &'m Mesh = match meshes.by_object.get(&o) {
                    Some(Ok(m)) => m,
                    _ => match meshes.copies.get(&o) {
                        Some(c) => return thing(Geom::Frames(c.clone())),
                        None => return no(format!("a mesh of Geometry Nodes without its evaluated mesh's dump (--meshes: {producer})")),
                    },
                };
                let evaluated = inputs.meshes.as_ref().is_some_and(|d| DumpExtra::read(&d.join(&ob.name)).is_ok_and(|e| e.evaluated()));
                if !evaluated {
                    return no(format!("a mesh of Geometry Nodes whose dump is its base mesh, not its evaluated one (marked \"evaluated\": {producer})"));
                }
                if scene.shape_keys_of(ob)?.is_some() {
                    return no("a mesh of Geometry Nodes over shape keys".into());
                }
                if mesh.vertex_count() == 0 {
                    return no("a mesh without vertices (Blender's box of it is not implemented)".into());
                }
                let (lo, hi) = bounds(&mesh.positions);
                return thing(Geom::Still { mesh, tris: rest_tris(mesh), lo, hi });
            }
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
                    Ok(tris) => Geom::Skin { mesh, boxer: skin.skin.boxer(), skin, tris },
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
                        Geom::Tube { tube, depth, curve }
                    }
                    Err(e) => Geom::No(format!("{e:#}")),
                }
            };
            if !own && !instance {
                return Ok(None);
            }
            Ok(Some(Thing { object: o, own, instance, viewport, geom }))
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

impl<'a> Searcher<'a> {
    /// The search over the live frames of the scene's shot table (`outputs`: the bake's `(name, size)`): its things
    /// and cameras, and the first live frame's values from `frames`. `inputs.anim` must be the property store the
    /// frames' slots come from.
    pub fn new<F: Frames>(
        scene: &'a Scene,
        inputs: &Inputs,
        meshes: &'a Meshes,
        frames: &F,
        outputs: &[(String, Option<[f64; 2]>)],
    ) -> Result<Searcher<'a>> {
        Searcher::new_for(scene, inputs, meshes, frames, outputs, None)
    }

    /// [`Searcher::new`] for the cameras `only` alone (all when `None`): their live frames, searched as the whole
    /// search searches them (the meshes chunked on the first frame any camera is live, as there).
    pub fn new_for<F: Frames>(
        scene: &'a Scene,
        inputs: &Inputs,
        meshes: &'a Meshes,
        frames: &F,
        outputs: &[(String, Option<[f64; 2]>)],
        only: Option<&[String]>,
    ) -> Result<Searcher<'a>> {
        let t = Instant::now();
        let mut live = walk::live(&shots(scene, outputs)?);
        let first = live.iter().find(|(_, c)| !c.is_empty()).map(|(&f, _)| f);
        if let Some(only) = only {
            for c in live.values_mut() {
                c.retain(|l| only.contains(&l.camera));
            }
            live.retain(|_, c| !c.is_empty());
        }
        let mut s = Searcher::build(scene, inputs, meshes, frames, live, first)?;
        s.build_s = t.elapsed().as_secs_f64();
        Ok(s)
    }

    fn build<F: Frames>(scene: &'a Scene, inputs: &Inputs, meshes: &'a Meshes, frames: &F, live: BTreeMap<i64, Vec<Live>>, first: Option<i64>) -> Result<Self> {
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
        for c in live.values().flatten() {
            if !cams.contains_key(&c.camera) {
                cams.insert(c.camera.clone(), cam_spec(scene, anim, frames, &c.camera)?);
            }
        }
        let mut first_frame = frames.new_frame();
        if let Some(f) = first {
            frames.frame(&mut frames.state(), f as f64, &mut first_frame)?;
        }
        Ok(Searcher {
            scene,
            things,
            cams,
            live,
            stage: walk::Stage::fixed(),
            first: first.unwrap_or(0),
            first_frame,
            outs: Mutex::new(Vec::new()),
            make_ns: Default::default(),
            made: Default::default(),
            search_ns: AtomicU64::new(0),
            build_s: 0.0,
        })
    }

    fn name(&self, i: usize) -> &str {
        &self.scene.objects[self.things[i].object].name
    }

    /// The cameras live on (Blender) frame `f`, if any.
    pub fn live_on(&self, f: f64) -> Option<&[Live]> {
        if f.fract() != 0.0 {
            return None;
        }
        self.live.get(&(f as i64)).filter(|c| !c.is_empty()).map(Vec::as_slice)
    }

    /// The live frames, ascending.
    pub fn frames(&self) -> impl Iterator<Item = i64> + '_ {
        self.live.iter().filter(|(_, c)| !c.is_empty()).map(|(&f, _)| f)
    }

    /// A thread's scratch.
    pub fn local(&self) -> Local {
        let n = self.things.len();
        let made = || (0..n).map(|_| Made::default()).collect();
        Local {
            work: walk::Work::default(),
            geo: RefCell::new(Geo {
                cur: made(),
                first: made(),
                skin: (0..n).map(|_| None).collect(),
                boxes: (0..n).map(|_| None).collect(),
                tube: (0..n).map(|_| None).collect(),
                ribbon: (0..n).map(|_| None).collect(),
                mats: Vec::new(),
                normals: Vec::new(),
                made: 1 << 32,
                bits: Vec::new(),
            }),
        }
    }

    /// The search on the clock's frame `frame` when cameras are live there (`Clip.frame`); nothing on another frame.
    /// Each live frame once. `fr` holds the values the search sees: the frame's own, or in a freeze the held world's
    /// with the cameras' on `frame` ([`Frozen`](super::Frozen); `Frame::frame` the world's, a Mesh Cache's time).
    pub fn frame(&self, local: &mut Local, fr: &Frame, frame: f64) -> Result<()> {
        let Some(cams) = self.live_on(frame) else { return Ok(()) };
        let t = super::ThreadClock::now();
        let f = frame as i64;
        let view = View { s: self, fr, f, geo: &local.geo };
        let out = self.stage.frame(&view, f, cams, &mut local.work)?;
        self.outs.lock().expect("a thread failed").push((f, out));
        self.search_ns.fetch_add(t.ns(), Relaxed);
        Ok(())
    }

    /// The stage's work, once every live frame went through [`Searcher::frame`] (`Clip.key`, `Reach`).
    pub fn finish(self) -> Result<Clip> {
        let outs = self.outs.into_inner().expect("a thread failed");
        let run = walk::finish(&self.live, outs)?;
        let times = Times {
            build_s: self.build_s,
            search_cpu_s: self.search_ns.load(Relaxed) as f64 * 1e-9,
            make_cpu_s: self.make_ns.each_ref().map(|x| x.load(Relaxed) as f64 * 1e-9),
            made: self.made.each_ref().map(|x| x.load(Relaxed)),
            threads: rayon::current_num_threads(),
            ..Times::default()
        };
        let names = self.things.iter().map(|t| self.scene.objects[t.object].name.clone()).collect();
        let data = self.cams.iter().map(|(c, s)| (c.clone(), self.scene.objects[s.object].data.clone().unwrap_or_default())).collect();
        Ok(Clip { run, live: self.live, names, data, times })
    }

    /// Thing `i`'s geometry on frame `f` (its values `fr`; into the first live frame's slot or the one in hand): a
    /// curve's whole mesh when `full`, else its positions alone.
    fn make(&self, g: &mut Geo, first: bool, fr: &Frame, i: usize, f: i64, full: bool) -> Result<()> {
        let Geo { cur, first: at_first, skin: skin_work, boxes: box_work, tube: tube_work, ribbon: ribbon_work, normals, mats, made, bits } = g;
        let m = if first { &mut at_first[i] } else { &mut cur[i] };
        if m.frame == Some(f) && (m.full || !full) {
            return Ok(());
        }
        let t = super::ThreadClock::now();
        m.frame = None;
        let same = match &self.things[i].geom {
            Geom::Tube { depth, curve, .. } => {
                let d = value(depth, fr).to_bits();
                m.same_inputs(std::iter::once(d).chain(fr.curves[*curve].iter().flatten().map(|x| x.to_bits())), full)
            }
            Geom::Ribbon { inputs, .. } => m.same_inputs(inputs.iter().map(|s| (value(s, fr) as f32).to_bits() as u64), full),
            Geom::Skin { skin, .. } if full => {
                bits.clear();
                skin.input_bits(fr, bits);
                m.same_inputs(bits.iter().copied(), full)
            }
            Geom::Frames(c) => m.same_inputs(std::iter::once(c.geom(f).map_or(u64::MAX, |g| g as u64)), full),
            _ => false,
        };
        if same {
            m.frame = Some(f);
            return Ok(());
        }
        *made += 1;
        m.version = *made;
        // a skinned mesh's box alone (its instance in `drawn`) where its bits come without every vertex
        let mut boxed = None;
        let kind = match &self.things[i].geom {
            Geom::Skin { skin, boxer, .. } => {
                if !full {
                    let bw = box_work[i].get_or_insert_with(|| skin.skin.box_work(boxer));
                    boxed = skin.bound_frame(boxer, fr, bw)?;
                }
                if boxed.is_some() {
                    m.nv = skin.skin.vertex_count();
                    m.full = false;
                } else {
                    let out = m.skin.get_or_insert_with(|| skin.skin.evaluated_local());
                    let work = skin_work[i].get_or_insert_with(|| skin.skin.work());
                    skin.deform_frame(fr, work, out)?;
                    m.nv = out.positions.len();
                    m.full = true;
                }
                0
            }
            Geom::Cache { mesh, player, values, .. } => {
                let mut v = player.settings.values;
                for (name, s) in CACHE_VALUES.iter().zip(values) {
                    if !matches!(s, Src::Const(_)) {
                        v.set(name, value(s, fr))?;
                    }
                }
                m.pos.resize(mesh.vertex_count(), [0.0; 3]);
                player.positions(fr.frame, &v, &mut m.pos)?;
                m.nv = m.pos.len();
                m.full = true;
                1
            }
            Geom::Tube { tube, depth, curve } => {
                let work = tube_work[i].get_or_insert_with(|| tube.work());
                m.pos.resize(tube.max_vertices(), [0.0; 3]);
                let (points, d) = (&fr.curves[*curve], value(depth, fr));
                let what = || format!("curve '{}' on frame {f}", self.name(i));
                if full {
                    m.tri.resize(tube.max_triangles(), [0; 3]);
                    if normals.len() < tube.max_vertices() {
                        normals.resize(tube.max_vertices(), [0.0; 3]);
                    }
                    let sh = tube.eval(points, d, work, &mut m.pos, normals, &mut m.tri).with_context(what)?;
                    (m.nv, m.nt) = (sh.vertices, sh.triangles);
                } else {
                    m.nv = tube.positions(points, d, work, &mut m.pos).with_context(what)?;
                    m.nt = 0;
                }
                m.full = full;
                2
            }
            Geom::Ribbon { ribbon, inputs } => {
                let work = ribbon_work[i].get_or_insert_with(|| ribbon.work());
                m.pos.resize(ribbon.max_vertices(), [0.0; 3]);
                m.tri.resize(ribbon.max_triangles(), [0; 3]);
                if normals.len() < ribbon.max_vertices() {
                    normals.resize(ribbon.max_vertices(), [0.0; 3]);
                }
                if mats.len() < ribbon.max_triangles() {
                    mats.resize(ribbon.max_triangles(), 0);
                }
                let [grow, tail, thick] = [0, 1, 2].map(|k| value(&inputs[k], fr) as f32);
                let what = || format!("ribbon '{}' on frame {f}", self.name(i));
                let sh = ribbon.eval(grow, tail, thick, work, &mut m.pos, normals, &mut m.tri, mats).with_context(what)?;
                (m.nv, m.nt) = (sh.vertices, sh.triangles);
                m.full = true;
                3
            }
            Geom::Frames(c) => {
                let g = c.geom(f).ok_or_else(|| anyhow!("clip: '{}' has no geometry on frame {f}", self.name(i)))?;
                let (p, t) = &c.geoms[g];
                m.pos.clear();
                m.pos.extend_from_slice(p);
                m.tri.clear();
                m.tri.extend_from_slice(t);
                (m.nv, m.nt) = (p.len(), t.len());
                m.full = true;
                3
            }
            Geom::Still { .. } | Geom::No(_) => unreachable!("made only for deformed things"),
        };
        // a ribbon before it grows: an empty mesh, its box at its origin (Blender 4.2's `bound_box` of it)
        let empty_ok = matches!(self.things[i].geom, Geom::Ribbon { .. });
        ensure!(m.nv > 0 || empty_ok, "clip: '{}' has no vertices on frame {f} (Blender's box of it is not implemented)", self.name(i));
        let v = |x: [f32; 3]| DVec3::new(x[0] as f64, x[1] as f64, x[2] as f64);
        (m.lo, m.hi) = match boxed {
            Some((lo, hi)) => (v(lo), v(hi)),
            None if m.nv == 0 => (DVec3::ZERO, DVec3::ZERO),
            None => bounds(m.positions()),
        };
        m.frame = Some(f);
        self.make_ns[kind].fetch_add(t.ns(), Relaxed);
        self.made[kind].fetch_add(1, Relaxed);
        Ok(())
    }
}

impl View<'_, '_> {
    /// The values of frame `frame` and whether it is the first live frame's slot: the frame in hand, or the first
    /// live frame (a mesh's chunks).
    fn at(&self, frame: i64) -> Result<(&Frame, bool)> {
        if frame == self.f {
            Ok((self.fr, false))
        } else if frame == self.s.first {
            Ok((&self.s.first_frame, true))
        } else {
            bail!("clip: frame {frame} asked for on frame {}", self.f)
        }
    }
}

impl walk::Scene for View<'_, '_> {
    /// No counts pass: a mesh's triangles never change (chunked from the first live frame), a curve's may (chunked on
    /// each frame it is read).
    fn runs(&self) -> bool {
        false
    }

    fn chunks(&self, name: usize) -> walk::Chunks {
        match self.s.things[name].geom {
            Geom::Tube { .. } | Geom::Ribbon { .. } | Geom::Frames(_) => walk::Chunks::EachFrame,
            _ => walk::Chunks::Fixed(self.s.first),
        }
    }

    fn drawn(&self, frame: i64, out: &mut Vec<Drawn>) -> Result<()> {
        out.clear();
        ensure!(frame == self.f, "clip: frame {frame} drawn on frame {}", self.f);
        let (s, fr) = (self.s, self.fr);
        let mut g = self.geo.borrow_mut();
        for (i, t) in s.things.iter().enumerate() {
            if t.viewport.as_ref().is_some_and(|v| value(v, fr) != 0.0) {
                continue;
            }
            let own = t.own && !fr.hide_render[t.object];
            if !own && !t.instance {
                continue;
            }
            let world = fr.matrix_world[t.object];
            let (lo, hi, counts) = match &t.geom {
                Geom::No(why) => bail!("clip: '{}' is drawn on frame {frame}: {why}", s.name(i)),
                Geom::Still { mesh, tris, lo, hi } => (*lo, *hi, [mesh.vertex_count(), tris.len()]),
                Geom::Skin { mesh, .. } => {
                    // its box: its vertices are made only if a camera's search reads them
                    s.make(&mut g, false, fr, i, frame, false)?;
                    let m = &g.cur[i];
                    (m.lo, m.hi, [mesh.vertex_count(), mesh.tri_corners.len()])
                }
                Geom::Cache { mesh, .. } => {
                    s.make(&mut g, false, fr, i, frame, true)?;
                    let m = &g.cur[i];
                    (m.lo, m.hi, [mesh.vertex_count(), mesh.tri_corners.len()])
                }
                Geom::Ribbon { .. } => {
                    s.make(&mut g, false, fr, i, frame, true)?;
                    let m = &g.cur[i];
                    (m.lo, m.hi, [m.nv, m.nt])
                }
                Geom::Frames(c) => {
                    // drawn where its record has a geometry
                    if c.geom(frame).is_none() {
                        continue;
                    }
                    s.make(&mut g, false, fr, i, frame, true)?;
                    let m = &g.cur[i];
                    (m.lo, m.hi, [m.nv, m.nt])
                }
                Geom::Tube { tube, curve, .. } => {
                    // drawn as itself: its triangles; as its instance: a box of its mesh's vertices
                    s.make(&mut g, false, fr, i, frame, own)?;
                    let m = &g.cur[i];
                    if own {
                        // in its saved bounds (`Tube::bounds`: the control points each grown by its radius)
                        let (lo, hi) = tube.bounds(&fr.curves[*curve])?;
                        out.push(Drawn { name: i, lo: DVec3::from(lo), hi: DVec3::from(hi), world, mesh: Some([m.nv, m.nt]) });
                    }
                    out.push(Drawn { name: i, lo: m.lo, hi: m.hi, world, mesh: None });
                    continue;
                }
            };
            out.push(Drawn { name: i, lo, hi, world, mesh: Some(counts) });
        }
        Ok(())
    }

    fn vertices(&self, frame: i64, name: usize, out: &mut Vec<DVec3>) -> Result<()> {
        self.vertices_again(frame, name, out, None).map(|_| ())
    }

    fn vertices_again(&self, frame: i64, name: usize, out: &mut Vec<DVec3>, have: Option<u64>) -> Result<Option<u64>> {
        let v = |p: &[f32; 3]| DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64);
        if let Geom::Still { mesh, .. } = &self.s.things[name].geom {
            let version = name as u64;
            if have != Some(version) {
                out.clear();
                out.extend(mesh.positions.iter().map(v));
            }
            return Ok(Some(version));
        }
        let (fr, first) = self.at(frame)?;
        let mut g = self.geo.borrow_mut();
        self.s.make(&mut g, first, fr, name, frame, true)?;
        let m = if first { &g.first[name] } else { &g.cur[name] };
        if have != Some(m.version) {
            out.clear();
            out.extend(m.positions().iter().map(v));
        }
        Ok(Some(m.version))
    }

    fn triangles(&self, frame: i64, name: usize, out: &mut Vec<[u32; 3]>) -> Result<()> {
        out.clear();
        let split = match &self.s.things[name].geom {
            Geom::Still { tris, .. } | Geom::Skin { tris: Tris::Fixed(tris), .. } | Geom::Cache { tris: Tris::Fixed(tris), .. } => {
                out.extend_from_slice(tris);
                return Ok(());
            }
            Geom::Skin { mesh, tris: Tris::Split(n), .. } | Geom::Cache { mesh, tris: Tris::Split(n), .. } => Some((mesh, n)),
            Geom::Tube { .. } | Geom::Ribbon { .. } | Geom::Frames(_) => None,
            Geom::No(why) => bail!("clip: '{}': {why}", self.s.name(name)),
        };
        let (fr, first) = self.at(frame)?;
        let mut g = self.geo.borrow_mut();
        self.s.make(&mut g, first, fr, name, frame, true)?;
        let m = if first { &g.first[name] } else { &g.cur[name] };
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
    }

    fn camera(&self, frame: i64, name: &str) -> Result<walk::Camera> {
        ensure!(frame == self.f, "clip: camera '{name}' on frame {frame} asked for on frame {}", self.f);
        let c = self.s.cams.get(name).ok_or_else(|| anyhow!("clip: camera '{name}' is not a live camera"))?;
        let fr = self.fr;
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
    }
}

/// Where the time went (seconds; `*_cpu_s` summed over the threads).
#[derive(Debug, Clone, Default)]
pub struct Times {
    /// Making the search's scene: the things (skins, caches, tubes), the cameras, the first live frame's values.
    pub build_s: f64,
    /// [`search`]'s walk over the live frames (wall), its frames' evaluations (how many); 0 when the caller walks.
    pub walk_s: f64,
    pub eval_cpu_s: f64,
    pub evals: u64,
    /// The frames' searches, making their deformed geometry included; of which making it (per kind: skinned and
    /// shape-keyed meshes, mesh caches, curves; how many).
    pub search_cpu_s: f64,
    pub make_cpu_s: [f64; 4],
    pub made: [u64; 4],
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

/// The stage on its own walk over the live frames: every live camera searched on every frame it is live on
/// (`frames` evaluated there, frames in parallel), its keys and records. `outputs`: the bake's `(name, size)`;
/// `inputs.anim` must be the property store the frames' slots come from. (The bake's walk feeds a [`Searcher`] the
/// frames it evaluates anyway instead.) In a scene with freezes `frames` must hold them ([`Frozen`](super::Frozen)).
pub fn search<F: Frames>(scene: &Scene, inputs: &Inputs, meshes: &Meshes, frames: &F, outputs: &[(String, Option<[f64; 2]>)]) -> Result<Clip> {
    let s = Searcher::new(scene, inputs, meshes, frames, outputs)?;
    let t = Instant::now();
    let live: Vec<i64> = s.frames().collect();
    let (eval_ns, evals) = (AtomicU64::new(0), AtomicU64::new(0));
    live.par_iter().try_for_each_init(
        || (frames.new_frame(), frames.state(), s.local()),
        |(fr, st, l), &f| -> Result<()> {
            let t = Instant::now();
            frames.frame(st, f as f64, fr)?;
            eval_ns.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
            evals.fetch_add(1, Relaxed);
            s.frame(l, fr, f as f64)
        },
    )?;
    let walk_s = t.elapsed().as_secs_f64();
    let mut c = s.finish()?;
    c.times.walk_s = walk_s;
    c.times.eval_cpu_s = eval_ns.into_inner() as f64 * 1e-9;
    c.times.evals = evals.into_inner();
    Ok(c)
}

/// What the search draws on `frame` (`Depth.frame`), in its order: each entry's object, box in its own frame and
/// (vertex, triangle) counts (None: a solid box, a curve's mesh as an instance). For a proof against Blender's.
pub fn drawn_on<F: Frames>(scene: &Scene, inputs: &Inputs, meshes: &Meshes, frames: &F, frame: i64) -> Result<Vec<(String, DVec3, DVec3, Option<[usize; 2]>)>> {
    let s = Searcher::build(scene, inputs, meshes, frames, BTreeMap::new(), None)?;
    let mut fr = frames.new_frame();
    frames.frame(&mut frames.state(), frame as f64, &mut fr)?;
    let l = s.local();
    let view = View { s: &s, fr: &fr, f: frame, geo: &l.geo };
    let mut out = Vec::new();
    walk::Scene::drawn(&view, frame, &mut out)?;
    Ok(out.iter().map(|d| (s.name(d.name).to_string(), d.lo, d.hi, d.mesh)).collect())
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
