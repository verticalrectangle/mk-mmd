//! The clip stage over the frames (`clip`: `Clip.frame`, `Clip.key`, `Reach`; with
//! `depth`'s `Depth`): on each frame a shot camera is live on, the depth of the nearest geometry it
//! sees, the clip_start that makes, the keys the stage writes and where each object was. Frames in parallel; the scene
//! is the caller's, behind [`Scene`].

use super::lens::{Fields, Fisheye, Panorama};
use super::search::{Affine, Item, Mesh, Piece, Pieces, Scratch, Seed, least_depth_of, least_distance_of};
use super::{CHUNK, Cone, Fit, MARGIN, NEAR_MIN, View, near_of, nmax, nmin};
use crate::math::{DMat4, DVec3, DVec4};
use anyhow::{Result, anyhow, bail};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, OnceLock};

/// Frames: the boxes the search saw are kept as one box in the world per object over these (`Reach`).
pub const BLOCK: i64 = 16;
/// Frames read ahead at a time (a bound on what is held at once).
const GROUP: usize = 512;

/// A thing drawn on a frame (`Depth.frame`): `name` the caller's number for the name it goes by (an instance's
/// instancer's; `Reach` and the depth's `who` are by it), its box [lo, hi] in its own frame and its `world` matrix;
/// `mesh`: None for a thing taken as a solid box (an instance, or an object of a kind read as a box), else its
/// (vertex, triangle) counts on the frame, its triangles read through [`Scene::vertices`] and [`Scene::triangles`]
/// when the search wants them (a thing with a mesh is an object of its own: its `name` is its own).
#[derive(Clone, Copy, Debug)]
pub struct Drawn {
    pub name: usize,
    pub lo: DVec3,
    pub hi: DVec3,
    pub world: DMat4,
    pub mesh: Option<[usize; 2]>,
}

/// A camera's type (Blender's `Camera.type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Persp,
    Ortho,
    Pano,
}

impl Kind {
    pub fn from_blender(name: &str) -> Result<Kind> {
        Ok(match name {
            "PERSP" => Kind::Persp,
            "ORTHO" => Kind::Ortho,
            "PANO" => Kind::Pano,
            _ => bail!("clip: unknown camera type {name:?}"),
        })
    }
}

/// A camera on a frame, as its object and data evaluate there (Blender's fields, 32-bit values as stored).
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    /// `matrix_world`.
    pub world: DMat4,
    pub kind: Kind,
    /// mm.
    pub lens: f64,
    pub sensor_width: f64,
    pub sensor_height: f64,
    pub fit: Fit,
    /// `shift_x`, `shift_y`.
    pub shift: [f64; 2],
    pub clip_end: f64,
    pub panorama: Panorama,
    pub fisheye_lens: f64,
    pub fisheye_fov: f64,
    /// `fisheye_polynomial_k0` .. `k4`.
    pub polynomial: [f64; 5],
}

/// A camera live on a frame and the picture (w, h px) it is searched for: its output's size (the project's
/// `outputs[].size`), else the scene's resolution (`Clip.__init__`).
#[derive(Clone, Debug, PartialEq)]
pub struct Live {
    pub camera: String,
    pub size: [f64; 2],
}

/// A shot's entry of the shot table (`mk_shots`): the frames it is keyed over and per output its camera and picture.
#[derive(Clone, Debug)]
pub struct Shot {
    pub keyed: [f64; 2],
    pub cameras: Vec<Live>,
}

/// Frame -> the cameras live on it, in the order `Clip.__init__` lists them (the table's entries in order, each
/// entry's outputs in order).
pub fn live(shots: &[Shot]) -> BTreeMap<i64, Vec<Live>> {
    let mut out: BTreeMap<i64, Vec<Live>> = BTreeMap::new();
    for e in shots {
        let (a, b) = (e.keyed[0].trunc() as i64, e.keyed[1].trunc() as i64);
        for cam in &e.cameras {
            for f in a..=b {
                out.entry(f).or_default().push(cam.clone());
            }
        }
    }
    out
}

/// The scene the stage searches, frame by frame. Through [`run`] every call may come from any thread (the scene is
/// `Sync` there), for any frame, in any order; through [`Stage::frame`] a caller may hand a scene of one frame's.
pub trait Scene {
    /// What a render draws on `frame`, in the order of Blender's `depsgraph.object_instances` (`Depth.frame`: the
    /// order breaks ties between equally near things), into `out` (cleared).
    fn drawn(&self, frame: i64, out: &mut Vec<Drawn>) -> Result<()>;

    /// The (name, counts) of the things with a mesh drawn on `frame` (what `drawn` gives them), into `out` (cleared).
    /// Read on every live frame before the search when `runs` says so.
    fn meshes(&self, frame: i64, out: &mut Vec<(usize, [usize; 2])>) -> Result<()> {
        let mut d = Vec::new();
        self.drawn(frame, &mut d)?;
        out.clear();
        out.extend(d.iter().filter_map(|x| x.mesh.map(|m| (x.name, m))));
        Ok(())
    }

    /// How thing `name`'s triangles are chunked when the search reads them ([`Chunks`]; `Depth`'s rule by default).
    fn chunks(&self, _name: usize) -> Chunks {
        Chunks::Runs
    }

    /// Whether any thing is chunked by `Chunks::Runs`: the walk then reads `meshes` on every live frame first. A thing
    /// chunked by runs when this is false is an `Err`.
    fn runs(&self) -> bool {
        true
    }

    /// Object `name`'s vertices on `frame`, in its own frame (`mesh.vertices`' `co`), into `out` (cleared).
    fn vertices(&self, frame: i64, name: usize, out: &mut Vec<DVec3>) -> Result<()>;

    /// [`Scene::vertices`] with a version: `out` already holding the vertices of version `have`, they are left
    /// there when they are the same. The version given (none: unknown) names the vertices now in `out`.
    fn vertices_again(&self, frame: i64, name: usize, out: &mut Vec<DVec3>, _have: Option<u64>) -> Result<Option<u64>> {
        self.vertices(frame, name, out)?;
        Ok(None)
    }

    /// Its triangles on `frame` (`mesh.loop_triangles`' vertices), into `out` (cleared).
    fn triangles(&self, frame: i64, name: usize, out: &mut Vec<[u32; 3]>) -> Result<()>;

    /// Camera object `name` on `frame`.
    fn camera(&self, frame: i64, name: &str) -> Result<Camera>;
}

/// How a thing's triangles are chunked (`Scene::chunks`). The chunks only order and prune the work: the depth found is
/// the same whichever is chosen (but where rounding puts a triangle's computed depth under its chunk box's nearest
/// corner), as long as the triangles are the thing's on the frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Chunks {
    /// `Depth`'s rule: chunked from its mesh on the first frame of each run of live frames it is drawn with the same
    /// (vertex, triangle) counts, the triangles of that frame kept for the run (needs `Scene::meshes` on every frame).
    Runs,
    /// Its triangles never change: chunked once, from its mesh on this frame (any frame `Scene::vertices` and
    /// `Scene::triangles` answer for it, drawn there or not; its counts must be the ones it is drawn with).
    Fixed(i64),
    /// Chunked from its mesh as it is on the frame, its triangles as they come, and again when they are others.
    EachFrame,
}

/// What the search found for one live camera on a frame (`Clip.seen`, and the key `Clip.frame` makes of it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seen {
    /// The least depth (a fisheye's: distance), inf where it sees nothing; None for a camera the search does not
    /// project (orthographic, a panorama that is no fisheye mk makes): no key.
    pub depth: Option<f64>,
    /// The `Drawn::name` of the thing it is the depth of.
    pub who: Option<usize>,
    /// The clip_start keyed on the frame (`near_of`).
    pub near: Option<f64>,
}

/// Where each thing the search saw was in the world (`Reach`, as `Reach.save` writes it): `names` the
/// `Drawn::name`s in the order first seen, per block of `BLOCK` frames (ascending) the indices into `names` (sorted)
/// and the box round every box each had on the block's frames.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reach {
    pub names: Vec<usize>,
    pub blocks: Vec<ReachBlock>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReachBlock {
    pub block: i64,
    pub idx: Vec<u32>,
    pub lo: Vec<[f64; 3]>,
    pub hi: Vec<[f64; 3]>,
}

/// The stage's work over the live frames.
#[derive(Clone, Debug, Default)]
pub struct Run {
    /// Per live frame (ascending), per camera live on it (in `live`'s order): what the search found.
    pub frames: Vec<(i64, Vec<Seen>)>,
    /// Per camera in the order first keyed: its keys (frame, clip_start), as `Clip.key` writes them (CONSTANT; Blender
    /// stores the value in 32 bits).
    pub keys: Vec<(String, Vec<(i64, f64)>)>,
    pub reach: Reach,
}

/// A camera's matrix from the world into its axes: `inv(matrix_world.normalized())` (each axis made unit; one of
/// length under 1e-35 squared made 0, as Blender's `normalize_v3`).
pub fn to_camera(world: &DMat4) -> DMat4 {
    let unit = |c: DVec4| {
        let d = (c.x * c.x + c.y * c.y) + c.z * c.z;
        if d > 1e-35 {
            let s = 1.0 / d.sqrt();
            DVec4::new(c.x * s, c.y * s, c.z * s, c.w)
        } else {
            DVec4::new(0.0, 0.0, 0.0, c.w)
        }
    };
    DMat4::from_cols(unit(world.x_axis), unit(world.y_axis), unit(world.z_axis), world.w_axis).inverse()
}

/// The depth (m) of the nearest geometry camera `cam` sees for a picture of `size` px (`Depth.least`): `items` the
/// drawn things in its axes (`to_camera(cam.world) @ world`), `pieces` their triangles. Through a fisheye, its distance.
/// None for a camera the search does not project; else (depth, its triangle, the index of the item it is of).
/// `seed`: a triangle that is likely near.
pub fn least(items: &[Item], pieces: &mut dyn Pieces, cam: &Camera, size: [f64; 2], sc: &mut Scratch, seed: Seed) -> Result<Option<(f64, Seed, Option<usize>)>> {
    Ok(match cam.kind {
        Kind::Pano => {
            let fields = Fields {
                panorama: cam.panorama,
                fisheye_lens: cam.fisheye_lens,
                fisheye_fov: cam.fisheye_fov,
                polynomial: cam.polynomial,
                sensor_width: cam.sensor_width,
                sensor_height: cam.sensor_height,
                fit: cam.fit,
                shift: cam.shift,
            };
            match Fisheye::from_blender(&fields, size) {
                Ok(lens) => Some(least_distance_of(items, pieces, &Cone::new(lens.reach(), MARGIN), sc, seed)?),
                Err(_) => None,
            }
        }
        Kind::Ortho => None,
        Kind::Persp => {
            let sensor = if cam.fit == Fit::Vertical { cam.sensor_height } else { cam.sensor_width };
            let view = View::new(cam.lens, sensor, size, cam.shift, cam.fit, MARGIN);
            Some(least_depth_of(items, pieces, &view, sc, seed)?)
        }
    })
}

/// A thing's chunks over the frames of one run of equal counts, made from its mesh on the run's first frame.
struct PieceRun {
    from: i64,
    counts: [usize; 2],
    piece: OnceLock<std::result::Result<Piece, String>>,
}

/// `Depth.pieces`: a thing's piece is made again when its counts change.
struct Runs(HashMap<usize, Vec<PieceRun>>);

impl Runs {
    fn find(&self, name: usize, frame: i64, counts: [usize; 2]) -> Result<&PieceRun> {
        let runs = self.0.get(&name).ok_or_else(|| {
            anyhow!("clip: thing {name} is chunked by runs but has no counts on frame {frame} (`Scene::meshes`, `Scene::runs`)")
        })?;
        let at = runs.partition_point(|r| r.from <= frame);
        match at.checked_sub(1).map(|i| &runs[i]) {
            Some(r) if r.counts == counts => Ok(r),
            _ => bail!("clip: thing {name}'s counts {counts:?} on frame {frame} are not what `meshes` gave"),
        }
    }
}

/// Thing `name`'s piece from its mesh on `frame`, which has `counts`.
fn piece_at<S: Scene>(scene: &S, name: usize, frame: i64, counts: [usize; 2]) -> Result<Piece> {
    let (mut v, mut t) = (Vec::new(), Vec::new());
    scene.vertices(frame, name, &mut v)?;
    scene.triangles(frame, name, &mut t)?;
    if [v.len(), t.len()] != counts {
        bail!("clip: thing {name} on frame {frame} has {} vertices and {} triangles where `drawn` says {counts:?}", v.len(), t.len());
    }
    Piece::new(&v, &t, CHUNK)
}

type Made = OnceLock<std::result::Result<Piece, String>>;

/// The pieces: by runs (`Chunks::Runs`), and once per thing and frame (`Chunks::Fixed`).
struct Store {
    runs: Runs,
    fixed: Mutex<HashMap<(usize, i64), Arc<Made>>>,
}

impl Store {
    fn fixed(&self, name: usize, frame: i64) -> Arc<Made> {
        self.fixed.lock().unwrap().entry((name, frame)).or_default().clone()
    }
}

fn made(cell: &Made, make: impl FnOnce() -> Result<Piece>) -> Result<&Piece> {
    cell.get_or_init(|| make().map_err(|e| format!("{e:#}"))).as_ref().map_err(|e| anyhow!("{e}"))
}

/// Where a frame's read of a thing has its piece.
#[derive(Default)]
enum Held {
    #[default]
    Run,
    Fixed(Arc<Made>),
    Own(Piece),
}

/// A frame's read of a thing's vertices (`Depth.read`), shared by the frame's cameras.
#[derive(Default)]
struct Slot {
    verts: Vec<DVec3>,
    tris: Vec<[u32; 3]>,
    boxes: Vec<[DVec3; 2]>,
    held: Held,
    /// The thing it held last and its vertices' version ([`Scene::vertices_again`]): the same, its chunk boxes too.
    name: Option<usize>,
    version: Option<u64>,
}

/// A thread's buffers for [`Stage::frame`], kept from frame to frame.
#[derive(Default)]
pub struct Work {
    drawn: Vec<Drawn>,
    items: Vec<Item>,
    scratch: Scratch,
    slots: Vec<Slot>,
    at: HashMap<usize, usize>,
    /// Per thing the slot it was read into last (kept from frame to frame), and per slot whether this frame took it.
    home: HashMap<usize, usize>,
    taken: Vec<bool>,
    /// Per camera the thing and triangle nearest on the frame before.
    nearest: HashMap<String, (usize, u32)>,
}

struct FramePieces<'a, S: Scene> {
    scene: &'a S,
    store: &'a Store,
    frame: i64,
    drawn: &'a [Drawn],
    slots: &'a mut Vec<Slot>,
    at: &'a mut HashMap<usize, usize>,
    home: &'a mut HashMap<usize, usize>,
    taken: &'a mut Vec<bool>,
}

/// The piece a slot holds.
fn held<'b, S: Scene>(slot: &'b Slot, store: &'b Store, scene: &S, name: usize, frame: i64, counts: [usize; 2]) -> Result<&'b Piece> {
    let p = match &slot.held {
        Held::Run => {
            let run = store.runs.find(name, frame, counts)?;
            made(&run.piece, || piece_at(scene, name, run.from, run.counts))?
        }
        Held::Fixed(cell) => made(cell, || bail!("clip: thing {name}'s piece was not made"))?,
        Held::Own(p) => p,
    };
    if [p.verts, p.tris.len()] != counts {
        bail!("clip: thing {name} has counts {counts:?} on frame {frame}, its chunks {:?}", [p.verts, p.tris.len()]);
    }
    Ok(p)
}

impl<S: Scene> Pieces for FramePieces<'_, S> {
    fn get(&mut self, i: usize) -> Result<Option<Mesh<'_>>> {
        let d = &self.drawn[i];
        let Some(counts) = d.mesh else { return Ok(None) };
        let s = match self.at.get(&d.name) {
            Some(&s) => s,
            None => {
                let (scene, frame, name) = (self.scene, self.frame, d.name);
                // the slot it had (its vertices and boxes there still, when no other thing took it since), else a
                // free one, one that never held a thing first
                let s = match self.home.get(&name) {
                    Some(&s) if !self.taken[s] && self.slots[s].name == Some(name) => s,
                    _ => match (0..self.slots.len()).filter(|&s| !self.taken[s]).min_by_key(|&s| self.slots[s].name.is_some()) {
                        Some(s) => s,
                        None => {
                            self.slots.push(Slot::default());
                            self.taken.push(false);
                            self.slots.len() - 1
                        }
                    },
                };
                self.taken[s] = true;
                self.home.insert(name, s);
                let slot = &mut self.slots[s];
                if slot.name != Some(name) {
                    slot.name = Some(name);
                    slot.version = None;
                }
                let have = slot.version.take();
                let version = scene.vertices_again(frame, name, &mut slot.verts, have)?;
                let chunks = scene.chunks(name);
                if version.is_some() && version == have && !matches!(chunks, Chunks::Runs) {
                    // the same vertices: the same piece and chunk boxes
                    slot.version = version;
                    self.at.insert(name, s);
                    let slot = &self.slots[s];
                    let piece = held(slot, self.store, self.scene, d.name, self.frame, counts)?;
                    return Ok(Some(Mesh { piece, verts: &slot.verts, boxes: &slot.boxes }));
                }
                slot.held = match chunks {
                    Chunks::Runs => Held::Run,
                    Chunks::Fixed(from) => {
                        let cell = self.store.fixed(name, from);
                        made(&cell, || piece_at(scene, name, from, counts))?;
                        Held::Fixed(cell)
                    }
                    Chunks::EachFrame => {
                        scene.triangles(frame, name, &mut slot.tris)?;
                        match std::mem::take(&mut slot.held) {
                            Held::Own(p) if p.verts == slot.verts.len() && p.tris == slot.tris => Held::Own(p),
                            _ => Held::Own(Piece::in_order(slot.verts.len(), &slot.tris, CHUNK)?),
                        }
                    }
                };
                let slot = &mut self.slots[s];
                let mut boxes = std::mem::take(&mut slot.boxes);
                let ok = held(slot, self.store, scene, name, frame, counts).and_then(|p| p.boxes(&slot.verts, &mut boxes));
                slot.boxes = boxes;
                ok?;
                slot.version = version;
                self.at.insert(name, s);
                s
            }
        };
        let slot = &self.slots[s];
        let piece = held(slot, self.store, self.scene, d.name, self.frame, counts)?;
        Ok(Some(Mesh { piece, verts: &slot.verts, boxes: &slot.boxes }))
    }
}

/// One frame's work ([`Stage::frame`]): what each camera found, and each drawn thing's box in the world
/// (`Reach.add`); taken by [`Gather::add`].
pub struct FrameOut {
    seen: Vec<Seen>,
    boxes: Vec<(usize, [f64; 3], [f64; 3])>,
}

fn frame<S: Scene>(scene: &S, store: &Store, f: i64, cams: &[Live], w: &mut Work) -> Result<FrameOut> {
    let Work { drawn, items, scratch, slots, at, home, taken, nearest } = w;
    scene.drawn(f, drawn)?;
    let boxes = drawn
        .iter()
        .map(|d| {
            let c = Affine::of(&d.world).box_corners(d.lo, d.hi);
            let (mut lo, mut hi) = (c[0], c[0]);
            for p in &c[1..] {
                for a in 0..3 {
                    lo[a] = nmin(lo[a], p[a]);
                    hi[a] = nmax(hi[a], p[a]);
                }
            }
            (d.name, lo, hi)
        })
        .collect();
    at.clear();
    taken.clear();
    taken.resize(slots.len(), false);
    let mut seen = Vec::with_capacity(cams.len());
    for live in cams {
        let cam = scene.camera(f, &live.camera)?;
        let to_cam = to_camera(&cam.world);
        items.clear();
        items.extend(drawn.iter().map(|d| Item { lo: d.lo, hi: d.hi, m: to_cam * d.world }));
        let mut pieces = FramePieces { scene, store, frame: f, drawn, slots, at, home, taken };
        let seed = nearest.get(&live.camera).and_then(|&(name, t)| Some((drawn.iter().position(|d| d.name == name && d.mesh.is_some())?, t)));
        let got = least(items, &mut pieces, &cam, live.size, scratch, seed)?;
        let depth = got.map(|g| g.0);
        match got.and_then(|g| g.1) {
            Some((i, t)) => {
                let now = (drawn[i].name, t);
                match nearest.get_mut(&live.camera) {
                    Some(n) => *n = now,
                    None => drop(nearest.insert(live.camera.clone(), now)),
                }
            }
            None => drop(nearest.remove(&live.camera)),
        }
        seen.push(Seen { depth, who: got.and_then(|g| g.2).map(|i| drawn[i].name), near: near_of(depth, cam.clip_end) });
    }
    Ok(FrameOut { seen, boxes })
}

/// Things and the box of each.
type Boxes = Vec<(usize, [f64; 3], [f64; 3])>;

/// The frames' work as it comes in, in any order and from any thread. The boxes of a block of frames are made one a thing
/// as soon as the block is whole: a frame's take a third of a megabyte where there are thousands of things.
pub struct Gather {
    /// Per block of frames, how many of it are live.
    want: HashMap<i64, usize>,
    held: Mutex<Got>,
}

#[derive(Default)]
struct Got {
    seen: Vec<(i64, Vec<Seen>)>,
    open: HashMap<i64, Vec<(i64, Boxes)>>,
    /// The blocks that are whole, their things in the order they were first drawn.
    blocks: BTreeMap<i64, Boxes>,
}

impl Gather {
    pub fn new(live: &BTreeMap<i64, Vec<Live>>) -> Gather {
        let mut want = HashMap::new();
        for (f, _) in live.iter().filter(|(_, c)| !c.is_empty()) {
            *want.entry(f.div_euclid(BLOCK)).or_default() += 1;
        }
        Gather { want, held: Mutex::default() }
    }

    pub fn add(&self, f: i64, out: FrameOut) {
        let b = f.div_euclid(BLOCK);
        let whole = {
            let mut h = self.held.lock().expect("a thread failed");
            h.seen.push((f, out.seen));
            let open = h.open.entry(b).or_default();
            open.push((f, out.boxes));
            (self.want.get(&b) == Some(&open.len())).then(|| h.open.remove(&b)).flatten()
        };
        if let Some(frames) = whole {
            let boxes = joined(frames);
            self.held.lock().expect("a thread failed").blocks.insert(b, boxes);
        }
    }
}

/// The boxes of some frames, one a thing (`Reach.add`), in the frames' order.
fn joined(mut frames: Vec<(i64, Boxes)>) -> Boxes {
    frames.sort_unstable_by_key(|f| f.0);
    let mut at: HashMap<usize, usize> = HashMap::new();
    let mut out: Boxes = Vec::new();
    for (name, lo, hi) in frames.into_iter().flat_map(|f| f.1) {
        let i = *at.entry(name).or_insert(out.len());
        if i == out.len() {
            out.push((name, [f64::INFINITY; 3], [f64::NEG_INFINITY; 3]));
        }
        for a in 0..3 {
            out[i].1[a] = nmin(out[i].1[a], lo[a]);
            out[i].2[a] = nmax(out[i].2[a], hi[a]);
        }
    }
    out
}

/// The blocks' boxes as the bake keeps them: a thing's index is its place among all in the order they are first drawn.
fn reach(blocks: BTreeMap<i64, Boxes>) -> Reach {
    let (mut names, mut index) = (Vec::new(), HashMap::new());
    let blocks = blocks
        .into_iter()
        .filter(|(_, b)| !b.is_empty())
        .map(|(block, boxes)| {
            let mut of: Vec<(u32, [f64; 3], [f64; 3])> = boxes
                .into_iter()
                .map(|(name, lo, hi)| {
                    let i = *index.entry(name).or_insert_with(|| {
                        names.push(name);
                        names.len() as u32 - 1
                    });
                    (i, lo, hi)
                })
                .collect();
            of.sort_unstable_by_key(|b| b.0);
            ReachBlock {
                block,
                idx: of.iter().map(|b| b.0).collect(),
                lo: of.iter().map(|b| b.1).collect(),
                hi: of.iter().map(|b| b.2).collect(),
            }
        })
        .collect();
    Reach { names, blocks }
}

/// The stage over the live frames (`Clip.frame` on each, in ascending order, then `Clip.key`): every frame of `live`
/// searched for each camera live on it, frames in parallel.
/// The stage's pieces over a set of live frames: [`Stage::frame`] on each (any order, any thread) into a [`Gather`], then
/// [`finish`].
pub struct Stage {
    store: Store,
}

impl Stage {
    /// The pieces chunked by runs (`Chunks::Runs`: one per run of frames each thing is drawn with the same counts),
    /// read off `scene.meshes` on every live frame when `scene.runs()`.
    pub fn new<S: Scene + Sync>(scene: &S, live: &BTreeMap<i64, Vec<Live>>) -> Result<Stage> {
        let frames: Vec<i64> = live.iter().filter(|(_, c)| !c.is_empty()).map(|(&f, _)| f).collect();
        let mut runs: HashMap<usize, Vec<PieceRun>> = HashMap::new();
        for group in frames.chunks(GROUP).filter(|_| scene.runs()) {
            let got: Vec<Vec<(usize, [usize; 2])>> = group
                .par_iter()
                .map(|&f| {
                    let mut v = Vec::new();
                    scene.meshes(f, &mut v)?;
                    Ok(v)
                })
                .collect::<Result<_>>()?;
            for (&f, list) in group.iter().zip(got) {
                for (name, counts) in list {
                    if scene.chunks(name) != Chunks::Runs {
                        continue;
                    }
                    let r = runs.entry(name).or_default();
                    if r.last().is_none_or(|l| l.counts != counts) {
                        r.push(PieceRun { from: f, counts, piece: OnceLock::new() });
                    }
                }
            }
        }
        Ok(Stage { store: Store { runs: Runs(runs), fixed: Mutex::default() } })
    }

    /// `Clip.frame` on live frame `f` for the cameras `cams` live there (`live[&f]`).
    pub fn frame<S: Scene>(&self, scene: &S, f: i64, cams: &[Live], w: &mut Work) -> Result<FrameOut> {
        frame(scene, &self.store, f, cams, w)
    }

    /// No pieces chunked by runs: for a scene whose `runs()` is false (its things are chunked `Fixed` or
    /// `EachFrame`), which [`Stage::frame`] may then be handed one frame at a time.
    pub fn fixed() -> Stage {
        Stage { store: Store { runs: Runs(HashMap::new()), fixed: Mutex::default() } }
    }
}

/// `Clip.key` over the frames' work in ascending frame order: `outs` was given every live frame of `live` (with cameras)
/// once.
pub fn finish(live: &BTreeMap<i64, Vec<Live>>, outs: Gather) -> Result<Run> {
    let Got { seen: mut outs, blocks, .. } = outs.held.into_inner().expect("a thread failed");
    outs.sort_unstable_by_key(|o| o.0);
    let want = live.values().filter(|c| !c.is_empty()).count();
    if outs.len() != want || outs.windows(2).any(|w| w[0].0 == w[1].0) {
        bail!("clip: {} frames searched, {want} live", outs.len());
    }
    let mut out = Run::default();
    let mut keyed: HashMap<String, usize> = HashMap::new();
    for (f, seen) in outs {
        let cams = live.get(&f).ok_or_else(|| anyhow!("clip: frame {f} searched, not live"))?;
        for (cam, s) in cams.iter().zip(&seen) {
            if let Some(n) = s.near {
                let k = *keyed.entry(cam.camera.clone()).or_insert_with(|| {
                    out.keys.push((cam.camera.clone(), Vec::new()));
                    out.keys.len() - 1
                });
                out.keys[k].1.push((f, n));
            }
        }
        out.frames.push((f, seen));
    }
    out.reach = reach(blocks);
    Ok(out)
}

/// The stage over the live frames (`Clip.frame` on each, in ascending order, then `Clip.key`): every frame of `live`
/// searched for each camera live on it, frames in parallel.
pub fn run<S: Scene + Sync>(scene: &S, live: &BTreeMap<i64, Vec<Live>>) -> Result<Run> {
    let stage = Stage::new(scene, live)?;
    let frames: Vec<i64> = live.iter().filter(|(_, c)| !c.is_empty()).map(|(&f, _)| f).collect();
    let outs = Gather::new(live);
    frames.par_iter().try_for_each_init(Work::default, |w, &f| -> Result<()> {
        outs.add(f, stage.frame(scene, f, &live[&f], w)?);
        Ok(())
    })?;
    finish(live, outs)
}

/// A camera's clip_start on `frame` from the keys the stage wrote for it (CONSTANT, constant extrapolation, as
/// `FCurve.evaluate` reads them: the bake's `camera_clip` row): the value of the last key at or before the frame, the
/// first key's before it, in Blender's 32 bits. An `Err` for no keys, and for two keys on one frame with different
/// values (a camera searched twice on a frame, for two outputs: which one Blender's curve gives is not implemented).
pub fn clip_start_at(keys: &[(i64, f64)], frame: f64) -> Result<f32> {
    let Some(first) = keys.first() else { bail!("clip: a camera without keys") };
    let at = keys.partition_point(|k| (k.0 as f64) <= frame);
    let k = if at == 0 { first } else { &keys[at - 1] };
    if keys.iter().any(|o| o.0 == k.0 && o.1 as f32 != k.1 as f32) {
        bail!("clip: two keys on frame {} with different values (a camera searched twice on a frame)", k.0);
    }
    Ok(k.1 as f32)
}

/// The stage's report (`Clip.key`): cameras keyed, keys, the least, median and most clip_start (m; the Python rounds
/// them to 4, 3 and 2 places) and how many are at `NEAR_MIN` (something touching a lens). None without keys.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Report {
    pub cameras: usize,
    pub frames: usize,
    pub near_m: [f64; 3],
    pub touching: usize,
}

pub fn report(keys: &[(String, Vec<(i64, f64)>)]) -> Option<Report> {
    let mut v: Vec<f64> = keys.iter().flat_map(|(_, k)| k.iter().map(|x| x.1)).collect();
    if v.is_empty() {
        return None;
    }
    let touching = v.iter().filter(|&&x| x <= NEAR_MIN).count();
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    let median = if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 };
    Some(Report { cameras: keys.len(), frames: n, near_m: [v[0], median, v[n - 1]], touching })
}
