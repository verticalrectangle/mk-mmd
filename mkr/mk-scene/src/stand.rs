//! The evaluator in step with the scene, and Blender's frame change on the stored values.
//!
//! A [`Version`] is the scene as it stood when something was evaluated: the record lists cloned (the records shared),
//! its evaluator derived from the version's before. A frame change (`goto`, `update`, a walk's end) only pins a version
//! and a frame ([`Debt`]); when a datablock is read or written, what the frame changes owe it is evaluated, for it
//! alone, and stored: its animated values, its drivers' results, its matrices, its bounds. The rules of what a frame
//! change reaches are Blender's, recorded (docs/native_build.md, "What a walk leaves"): grade A against the Python.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Result, anyhow};
use glam::Mat4;
use mk_base::xf::{Euler, Quaternion, Vector};
use mkr_rig::eval::{Cut, Evaluator, Scope};
use mkr_rig::frame::Frame;
use mkr_rig::math::{DMat4, rows_mat4};
use mkr_rig::object as rob;
use mkr_rig::scene::{Collection, Kind, Object, Record, Scene as Doc, ShapeKeys};
use rayon::prelude::*;

use crate::graph::Graph;
use crate::ids::{Data, Slots, Unit, collection_kind, data_kind};
use crate::mesh::box_corners;
use crate::scene::{Scene, mirror, order, rotation_path};
use crate::{anim, path};

/// Older frame changes than this many are decided for every object at once.
const KEEP: usize = 8;
/// More frame changes than this are not kept: each holds the scene as it was and a frame of it, some 30 MB in a film of
/// thirty members.
const LONG: usize = 24;
/// A frame change read in more pieces than this is evaluated whole.
const WHOLE: u32 = 10;

/// The scene as something evaluated it.
pub(crate) struct Version {
    // Borrows `doc`: dropped before it.
    ev: OnceLock<std::result::Result<Evaluator<'static>, String>>,
    /// Its records are paid: what a frame hides stands where they say, as in a saved scene ([`Scene::paid_version`]).
    paid: bool,
    pub doc: Arc<Doc>,
    pub slots: [Arc<Slots>; Kind::COUNT],
    before: Mutex<Option<Arc<Version>>>,
    owners: OnceLock<Arc<Owners>>,
    units: OnceLock<Arc<Units>>,
    /// The last made before it.
    owners_before: Option<Arc<Owners>>,
    units_before: Option<Arc<Units>>,
    cuts: Mutex<HashMap<(Vec<u32>, Vec<u32>), Arc<Cut>>>,
    /// An evaluation's scratch and frame, kept for the next one.
    scratch: Mutex<Vec<(mkr_rig::eval::State, Frame)>>,
}

/// Whose each animation data is.
#[derive(Default)]
struct Owners {
    list: Vec<Option<Unit>>,
    any: HashSet<Unit>,
}

/// The evaluator's slots by what they are.
#[derive(Default, Clone)]
pub(crate) struct Units {
    /// The store's slot list this was made of, and whose each animation data is.
    of: Arc<Vec<mkr_rig::anim::Slot>>,
    owners: Arc<Owners>,
    pub by: HashMap<Unit, Vec<usize>>,
    /// Object -> its keyed `hide_viewport`.
    pub hides: HashMap<u32, usize>,
    /// Object -> its channels: (0 location, 1 a rotation of the mode in `modes`, 2 scale; index; slot).
    pub channels: HashMap<u32, Vec<(&'static str, usize, usize)>>,
    /// Shape keys -> (block, slot of its value).
    pub blocks: HashMap<u32, Vec<(String, usize)>>,
}

/// The stored values animation data of `owner` writes.
fn unit_of(doc: &Doc, slots: &[Arc<Slots>; Kind::COUNT], owner: &mkr_rig::scene::Owner) -> Option<Unit> {
    if owner.collection == "scenes" {
        return owner.embedded.is_none().then_some(Unit::SCENE);
    }
    let kind = collection_kind(&owner.collection)?;
    if owner.embedded.is_some() != (kind == Kind::Material) {
        return None;
    }
    unit_named(doc, slots, kind, &owner.name)
}

/// The unit of the record of `kind` named `n`.
fn unit_named(doc: &Doc, slots: &[Arc<Slots>; Kind::COUNT], kind: Kind, n: &str) -> Option<Unit> {
    let at = |i: Option<usize>| i.map(|i| slots[kind as usize].of[i]);
    use mkr_rig::scene as s;
    let slot = match kind {
        Kind::Object => at(doc.index_of::<Object>(n)),
        Kind::Armature => at(doc.index_of::<s::Armature>(n)),
        Kind::Mesh => at(doc.index_of::<s::Mesh>(n)),
        Kind::ShapeKeys => at(doc.index_of::<ShapeKeys>(n)),
        Kind::Curve => at(doc.index_of::<s::CurveData>(n)),
        Kind::Camera => at(doc.index_of::<s::Camera>(n)),
        Kind::Light => at(doc.index_of::<s::Light>(n)),
        Kind::Material => at(doc.index_of::<s::Material>(n)),
        Kind::Action | Kind::Collection | Kind::World => None,
    }?;
    Some(Unit { kind: Some(kind), slot })
}
/// Whether `u` is the [`unit_of`] `owner`: without a look-up by name.
fn is_unit_of(doc: &Doc, slots: &[Arc<Slots>; Kind::COUNT], owner: &mkr_rig::scene::Owner, u: Unit) -> bool {
    let Some(kind) = u.kind else { return owner.collection == "scenes" && owner.embedded.is_none() };
    if owner.collection != crate::graph::collection_of(kind) || owner.embedded.is_some() != (kind == Kind::Material) {
        return false;
    }
    let Some(i) = slots[kind as usize].at(u.slot) else { return false };
    let name = match kind {
        Kind::Object => &doc.objects[i].name,
        Kind::Armature => &doc.armatures[i].name,
        Kind::Mesh => &doc.meshes[i].name,
        Kind::ShapeKeys => &doc.shape_keys[i].name,
        Kind::Curve => &doc.curves[i].name,
        Kind::Camera => &doc.cameras[i].name,
        Kind::Light => &doc.lights[i].name,
        Kind::Material => &doc.materials[i].name,
        Kind::Action | Kind::Collection | Kind::World => return false,
    };
    *name == owner.name
}


impl Version {
    pub fn ev(&self) -> Result<&Evaluator<'static>> {
        self.ev
            .get_or_init(|| {
                // SAFETY: the evaluator borrows the document this version's `Arc` keeps alive (its address does not
                // move), and `ev` is declared before `doc`, so it is dropped first.
                let doc: &'static Doc = unsafe { &*Arc::as_ptr(&self.doc) };
                let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner()).take();
                while let Some(v) = before {
                    if let Some(ev) = v.ev.get() {
                        if let Ok(ev) = ev
                            && let Some((mut new, cuts)) = ev.derive_cuts(doc)
                        {
                            self.unshown(&mut new);
                            if cuts {
                                *self.cuts.lock().unwrap_or_else(|e| e.into_inner()) =
                                    v.cuts.lock().unwrap_or_else(|e| e.into_inner()).clone();
                            }
                            return Ok(new);
                        }
                        break;
                    }
                    before = v.before.lock().unwrap_or_else(|e| e.into_inner()).clone();
                }
                let mut ev = Evaluator::new(doc, false).map_err(|e| format!("{e:#}"))?;
                self.unshown(&mut ev);
                Ok(ev)
            })
            .as_ref()
            .map_err(|e| anyhow!("{e}"))
    }

    fn unshown(&self, ev: &mut Evaluator) {
        if self.paid { ev.unshown_as_saved() } else { ev.unshown_as_made() }
    }

    pub fn object(&self, slot: u32) -> Option<usize> {
        self.slots[Kind::Object as usize].at(slot)
    }

    /// The version before's answers hold wherever the record still has the owner's name.
    fn owners(&self) -> &Arc<Owners> {
        self.owners.get_or_init(|| {
            let before = self.owners_before.as_ref();
            let list: Vec<Option<Unit>> = self.doc.anim.iter().enumerate()
                .map(|(i, a)| {
                    let was = before.and_then(|b| *b.list.get(i)?);
                    was.filter(|&u| is_unit_of(&self.doc, &self.slots, &a.owner, u))
                        .or_else(|| unit_of(&self.doc, &self.slots, &a.owner))
                })
                .collect();
            match before {
                Some(b) if b.list == list => b.clone(),
                _ => Arc::new(Owners { any: list.iter().flatten().copied().collect(), list }),
            }
        })
    }

    pub fn units(&self) -> Result<&Arc<Units>> {
        if let Some(u) = self.units.get() {
            return Ok(u);
        }
        let slots = self.ev()?.anim().slot_list();
        let owners = self.owners();
        // The version before's, when its slots are the first of these and belong to the same.
        let before = self.units_before.as_ref().filter(|u| {
            (Arc::ptr_eq(owners, &u.owners) || owners.list.starts_with(&u.owners.list))
                && (Arc::ptr_eq(&u.of, slots) || slots.starts_with(&u.of))
        });
        if let Some(u) = before.filter(|u| u.of.len() == slots.len() && u.owners.list.len() == owners.list.len()) {
            return Ok(self.units.get_or_init(|| u.clone()));
        }
        let mut u = before.map_or_else(Units::default, |u| (**u).clone());
        let from = u.of.len();
        (u.of, u.owners) = (slots.clone(), owners.clone());
        for (j, s) in slots.iter().enumerate().skip(from) {
            let Some(unit) = u.owners.list[s.owner] else { continue };
            u.by.entry(unit).or_default().push(j);
            match unit.kind {
                Some(Kind::Object) => {
                    if s.path == "hide_viewport" {
                        u.hides.insert(unit.slot, j);
                    }
                    let channel = ["location", "rotation_euler", "rotation_quaternion", "rotation_axis_angle", "scale"];
                    if let Some(c) = channel.into_iter().find(|c| *c == s.path) {
                        u.channels.entry(unit.slot).or_default().push((c, s.index, j));
                    }
                }
                Some(Kind::ShapeKeys) => {
                    if let Some(b) = s.path.strip_prefix("key_blocks[\"").and_then(|p| p.strip_suffix("\"].value")) {
                        u.blocks.entry(unit.slot).or_default().push((b.replace("\\\"", "\"").replace("\\\\", "\\"), j));
                    }
                }
                _ => {}
            }
        }
        Ok(self.units.get_or_init(|| Arc::new(u)))
    }

    /// Evaluates `cut` on `frame` and hands the frame to `take` (only what the cut covers is of that frame).
    fn once<R>(&self, cut: &Cut, frame: f64, take: impl FnOnce(&Frame) -> R) -> Result<R> {
        let ev = self.ev()?;
        let kept = self.scratch.lock().unwrap_or_else(|e| e.into_inner()).pop();
        let (mut st, mut fr) = kept.unwrap_or_else(|| (ev.state(), ev.new_frame()));
        ev.eval_cut(cut, &mut st, frame, &mut fr)?;
        let r = take(&fr);
        self.scratch.lock().unwrap_or_else(|e| e.into_inner()).push((st, fr));
        Ok(r)
    }

    /// The cut of the evaluator for these objects' matrices and these slots, kept.
    fn cut(&self, objects: &[u32], slots: &[u32]) -> Result<Arc<Cut>> {
        let ev = self.ev()?;
        let key = (objects.to_vec(), slots.to_vec());
        if let Some(c) = self.cuts.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
            return Ok(c.clone());
        }
        let scope = Scope {
            objects: objects.iter().map(|&o| self.doc.objects[o as usize].name.clone()).collect(),
            slots: slots.iter().map(|&s| s as usize).collect(),
            ..Scope::default()
        };
        let c = Arc::new(ev.cut(&scope)?);
        self.cuts.lock().unwrap_or_else(|e| e.into_inner()).insert(key, c.clone());
        Ok(c)
    }
}

/// What a frame change reaches.
pub(crate) enum Reach {
    /// Every object and value.
    Whole,
    /// These objects, their data and shape keys: values and matrices.
    Names(HashSet<u32>),
    /// `view_layer.update()`: matrices and bounds, of these or of all.
    Update(Option<HashSet<u32>>),
    /// These objects' matrices and drivers' results, not their own animation.
    Driven(HashSet<u32>),
    /// The end of a walk that hid every object outside these: them, what changed since its last evaluation, the keyed
    /// hides and what the cameras read; what depends on those gets matrices and bounds only.
    Exit(HashSet<u32>),
}

type Place = (Unit, String, usize);

/// A frame change owed.
struct Debt {
    frame: f64,
    v: Arc<Version>,
    names: Option<HashSet<u32>>,
    values: bool,
    /// Objects a walk put back: shown whatever their key.
    shown: HashSet<u32>,
    /// Only these driven values.
    driven: Option<Arc<HashSet<Place>>>,
}
impl Debt {
    fn whole(&self) -> bool {
        self.names.is_none() && self.values
    }
    fn covers(&self, o: u32) -> bool {
        self.names.as_ref().is_none_or(|n| n.contains(&o))
    }
}

/// Which objects a version's keyed hides leave out, as they are asked for ([`Scene::hide_slot`]).
struct Hides {
    units: Arc<Units>,
    /// The collections shown in viewports.
    shown: HashSet<String>,
    needed: HashMap<u32, bool>,
}

/// A frame change taken, evaluated as it is read.
struct Taken {
    d: Debt,
    /// The datablocks of `names`.
    own: Option<HashSet<Unit>>,
    vals: Vec<f64>,
    w: Vec<DMat4>,
    got_s: Vec<bool>,
    got_w: Vec<bool>,
    /// How often a piece of it was evaluated: past `WHOLE`, all of it is.
    pieces: u32,
    all: bool,
    moved: HashMap<u32, bool>,
    wrote: HashMap<u32, bool>,
}
impl Taken {
    /// Whether it writes values of `u`.
    fn writes(&self, u: Unit, units: &Units) -> bool {
        self.d.values
            && units.by.contains_key(&u)
            && (u == Unit::SCENE || self.own.as_ref().is_none_or(|o| o.contains(&u)))
    }
    fn matrices_only(&self) -> bool {
        !self.d.values || self.d.driven.is_some()
    }
}

/// The bookkeeping of what is evaluated and owed.
pub(crate) struct State {
    version: Option<(u64, Arc<Version>)>,
    /// Records frame changes wrote since: not changes of the scene, so a version keeps the ones it had.
    settled: HashSet<(Kind, u32)>,
    debts: Vec<Debt>,
    log: Vec<Taken>,
    /// How much of `log` is written: into a datablock, an object's matrices alone, a datablock's values for those.
    paid: HashMap<Unit, usize>,
    paid_m: HashMap<u32, usize>,
    paid_v: HashMap<Unit, usize>,
    /// The matrix the log leaves an object, and how much of it that is decided of.
    mat: HashMap<u32, [f32; 16]>,
    next: HashMap<u32, usize>,
    done: usize,
    last_whole: Option<(f64, usize, u64)>,
    stood: u64,
    owed: u64,
    unevaluated: HashSet<u32>,
    /// Objects a scene read back had written and not yet followed ([`Scene::resume`]).
    follow: HashSet<u32>,
    stale: Option<HashSet<u32>>,
    load_frame: f64,
    hides: (u64, Vec<Hides>),
    driven: Option<(u64, Arc<HashSet<Place>>)>,
    /// Curve objects that lost a modifier since their box was evaluated.
    pub dropped: HashSet<u32>,
    /// F-curves made here (their flags follow their keys), and those whose flags `keyframe_insert` set.
    pub fresh: HashSet<u32>,
    pub true_flags: HashSet<u32>,
    /// Deformed meshes whose saved box is of this evaluation.
    boxes: HashMap<u32, (f64, Arc<Version>)>,
    /// Armature object -> the evaluation its stored pose is of.
    posed: HashMap<u32, (Arc<Version>, f64)>,
    /// What could not be written back, and why.
    pub failed: Vec<String>,
}

impl State {
    pub fn new(doc: &Doc) -> State {
        State {
            version: None,
            settled: HashSet::new(),
            debts: Vec::new(),
            log: Vec::new(),
            paid: HashMap::new(),
            paid_m: HashMap::new(),
            paid_v: HashMap::new(),
            mat: HashMap::new(),
            next: HashMap::new(),
            done: 0,
            last_whole: None,
            stood: 0,
            owed: 0,
            unevaluated: HashSet::new(),
            follow: HashSet::new(),
            stale: None,
            load_frame: doc.scene.frame_current as f64,
            hides: (0, Vec::new()),
            driven: None,
            dropped: HashSet::new(),
            fresh: HashSet::new(),
            true_flags: HashSet::new(),
            boxes: HashMap::new(),
            posed: HashMap::new(),
            failed: Vec::new(),
        }
    }
}

type M = [f32; 16];
fn rows(m: &DMat4) -> M {
    rows_mat4(m).map(|x| x as f32)
}
fn mat(m: &M) -> Mat4 {
    Mat4::from_cols_array(m).transpose()
}
fn unmat(m: &Mat4) -> M {
    m.transpose().to_cols_array()
}
fn wide(m: &M) -> [f64; 16] {
    m.map(|x| x as f64)
}
fn narrow(m: &[f64; 16]) -> M {
    m.map(|x| x as f32)
}
fn same_bits(a: &M, b: &M) -> bool {
    a.iter().zip(b).all(|(x, y)| x == y || (x.is_nan() && y.is_nan()))
}

/// An object's channels as stored: location, its mode's rotation, scale.
#[derive(Clone, PartialEq)]
struct Channels {
    location: [f64; 3],
    rotation: [f64; 4],
    scale: [f64; 3],
}
fn channels(o: &Object) -> Channels {
    let e = o.rotation_euler;
    Channels {
        location: o.location,
        rotation: match o.rotation_mode.as_str() {
            "QUATERNION" => o.rotation_quaternion,
            "AXIS_ANGLE" => o.rotation_axis_angle,
            _ => [e[0], e[1], e[2], 0.0],
        },
        scale: o.scale,
    }
}
impl Channels {
    /// The place of a channel's item; `None` for a rotation of another mode.
    fn item(&mut self, mode: &str, channel: &str, i: usize) -> Option<&mut f64> {
        match channel {
            "location" => self.location.get_mut(i),
            "scale" => self.scale.get_mut(i),
            c if c == rotation_path(mode) => self.rotation.get_mut(i),
            _ => None,
        }
    }
}

/// An object's `matrix_basis` from channels (its deltas included).
fn basis(o: &Object, c: &Channels) -> [f64; 16] {
    let f = |v: [f64; 4]| v.map(|x| x as f32);
    let (r, d) = match o.rotation_mode.as_str() {
        "QUATERNION" => (
            Quaternion(f(c.rotation)).normalized().to_matrix(),
            Quaternion(f(o.delta_rotation_quaternion)).normalized().to_matrix(),
        ),
        "AXIS_ANGLE" => {
            let a = f(c.rotation);
            let axis = Vector([a[1], a[2], a[3]]).normalized();
            // Blender leaves the delta quaternion out in this mode.
            (mk_base::xf::Matrix3::rotation(c.rotation[0], axis), Quaternion([1.0, 0.0, 0.0, 0.0]).to_matrix())
        }
        m => {
            let e = |v: [f64; 3]| Euler::new(v.map(|x| x as f32), order(m)).to_matrix();
            (e([c.rotation[0], c.rotation[1], c.rotation[2]]), e(o.delta_rotation_euler))
        }
    };
    let (r, d) = (r.to_f64(), d.to_f64());
    let mut out = [0.0; 16];
    for i in 0..3 {
        for j in 0..3 {
            let x: f64 = (0..3).map(|k| d[i][k] * r[k][j]).sum();
            out[4 * i + j] = x * (c.scale[j] * o.delta_scale[j]);
        }
        out[4 * i + 3] = c.location[i] + o.delta_location[i];
    }
    out[15] = 1.0;
    out
}

/// An object's world matrix from channels under its parent's: Blender's float32 products.
fn placed(o: &Object, c: &Channels, parent: Option<&M>) -> M {
    let b = narrow(&basis(o, c));
    let Some(p) = parent else { return b };
    unmat(&rob::mul_f32(&rob::mul_f32(&mat(p), &mat(&narrow(&o.matrix_parent_inverse))), &mat(&b)))
}

/// An object child's `matrix_local`: its world matrix in its parent's.
fn local(parent: &M, world: &M) -> M {
    unmat(&rob::mul_f32(&rob::inverse_f32(&mat(parent)), &mat(world)))
}

/// An object's `dimensions`: its box's extent times its world matrix's column lengths, in 32 bits.
fn dimensions(b: &[[f32; 3]; 8], world: &M) -> [f64; 3] {
    std::array::from_fn(|k| {
        let (a, c, e) = (world[k], world[4 + k], world[8 + k]);
        ((b[6][k] - b[0][k]) * ((a * a + c * c) + e * e).sqrt()) as f64
    })
}

fn stored_box(o: &Object) -> Option<[[f32; 3]; 8]> {
    let v = o.props.0.get("bound_box")?.as_array()?;
    (v.len() == 24).then(|| std::array::from_fn(|i| std::array::from_fn(|k| v[3 * i + k].as_f64().unwrap_or(0.0) as f32)))
}

impl Scene {
    pub(crate) fn unit(&self, d: Data) -> Option<Unit> {
        let (kind, slot) = anim::data_unit(d)?;
        Some(Unit { kind, slot: slot.unwrap_or(0) })
    }
    pub(crate) fn unit_index(&self, u: Unit) -> Option<usize> {
        match u.kind {
            None => Some(0),
            Some(k) => self.slots[k as usize].at(u.slot),
        }
    }
    fn object_at(&self, slot: u32) -> Option<&Object> {
        self.slots[Kind::Object as usize].at(slot).map(|i| &*self.doc.objects[i])
    }

    /// The bags' copies of typed fields, `in_scene`, brought up to date for the records written since `since`.
    fn tidy(&mut self, since: u64) {
        if self.structure <= since {
            return;
        }
        let mut inside: HashSet<&str> = HashSet::new();
        let mut seen: HashSet<&str> = HashSet::new();
        let mut todo: Vec<&str> = self.doc.collections.first().map(|c| c.name.as_str()).into_iter().collect();
        while let Some(n) = todo.pop() {
            if seen.insert(n)
                && let Some(i) = self.doc.index_of::<Collection>(n)
            {
                let c = &self.doc.collections[i];
                inside.extend(c.objects.iter().map(String::as_str));
                todo.extend(c.children.iter().map(String::as_str));
            }
        }
        let moved: Vec<(usize, bool)> = self.doc.objects.iter().enumerate()
            .map(|(i, o)| (i, inside.contains(o.name.as_str())))
            .filter(|&(i, x)| x != self.doc.objects[i].in_scene)
            .collect();
        for (i, x) in moved {
            self.doc.record_mut::<Object>(i).in_scene = x;
            let slot = self.slots[0].of[i];
            self.written[0][slot as usize] = self.now;
        }
        for i in 0..self.doc.objects.len() {
            if self.written[0][self.slots[0].of[i] as usize] > since {
                mirror(self.doc.record_mut(i));
            }
        }
    }

    /// The scene as it stands, for the evaluator.
    pub(crate) fn pin(&mut self) -> Arc<Version> {
        let before = match &self.stand.version {
            Some((at, v)) if *at == self.now => return v.clone(),
            v => v.clone(),
        };
        let since = before.as_ref().map_or(0, |b| b.0);
        self.tidy(since);
        self.read_variables(Some(since));
        let mut doc = self.doc.clone();
        if let Some((at, old)) = &before {
            fn keep<T: Record>(doc: &mut Doc, old: &Version, now: &Slots, slot: u32) {
                if let (Some(i), Some(j)) = (now.at(slot), old.slots[T::KIND as usize].at(slot)) {
                    T::list_mut(doc)[i] = T::list(&old.doc)[j].clone();
                }
            }
            for &(k, slot) in &self.stand.settled {
                if self.written[k as usize][slot as usize] > *at {
                    continue;
                }
                let now = &self.slots[k as usize];
                match k {
                    Kind::Object => keep::<Object>(&mut doc, old, now, slot),
                    Kind::ShapeKeys => keep::<ShapeKeys>(&mut doc, old, now, slot),
                    Kind::Curve => keep::<mkr_rig::scene::CurveData>(&mut doc, old, now, slot),
                    Kind::Camera => keep::<mkr_rig::scene::Camera>(&mut doc, old, now, slot),
                    Kind::Light => keep::<mkr_rig::scene::Light>(&mut doc, old, now, slot),
                    Kind::Mesh => keep::<mkr_rig::scene::Mesh>(&mut doc, old, now, slot),
                    Kind::Armature => keep::<mkr_rig::scene::Armature>(&mut doc, old, now, slot),
                    _ => {}
                }
            }
            if self.scene_written <= *at {
                doc.scene = old.doc.scene.clone();
            } else {
                // The evaluator does not read the frame the scene stands on.
                doc.scene.frame_current = old.doc.scene.frame_current;
            }
        }
        let at = before.as_ref().map(|b| b.0);
        self.stand.settled.retain(|&(k, s)| at.is_none_or(|a| self.written[k as usize][s as usize] <= a));
        let v = Arc::new(Version {
            ev: OnceLock::new(),
            paid: false,
            doc: Arc::new(doc),
            slots: self.slots.clone(),
            owners: OnceLock::new(),
            owners_before: before.as_ref().and_then(|(_, b)| b.owners.get().or(b.owners_before.as_ref()).cloned()),
            units_before: before.as_ref().and_then(|(_, b)| b.units.get().or(b.units_before.as_ref()).cloned()),
            before: Mutex::new(before.map(|b| b.1)),
            units: OnceLock::new(),
            cuts: Mutex::default(),
            scratch: Mutex::default(),
        });
        self.stand.version = Some((self.now, v.clone()));
        v
    }

    /// The scene as a file of it would hold it, for the evaluator. [`Scene::pin`]'s versions keep the records as the
    /// stages wrote them; there an object no frame change evaluated (one hidden) stands where its part was made.
    pub(crate) fn paid_version(&mut self) -> Arc<Version> {
        let before = self.pin();
        self.pay_all();
        self.mirror_all();
        let mut doc = self.doc.clone();
        doc.scene.frame_current = before.doc.scene.frame_current; // the evaluator does not read it
        Arc::new(Version {
            ev: OnceLock::new(),
            paid: true,
            doc: Arc::new(doc),
            slots: self.slots.clone(),
            owners: OnceLock::new(),
            owners_before: None,
            units_before: None,
            before: Mutex::new(Some(before)),
            units: OnceLock::new(),
            cuts: Mutex::default(),
            scratch: Mutex::default(),
        })
    }

    fn reach(&mut self, from: impl IntoIterator<Item = u32>) -> HashSet<u32> {
        let g = self.graph();
        Graph::reach(&g.reads, from)
    }
    /// The objects `names` and all their evaluation depends on.
    pub(crate) fn depends(&mut self, names: impl IntoIterator<Item = u32>) -> HashSet<u32> {
        self.reach(names)
    }
    fn dependents(&mut self, names: &HashSet<u32>) -> HashSet<u32> {
        let g = self.graph();
        Graph::reach(&g.readers, names.iter().copied())
    }

    /// The objects changed since the frame change owed before: their records (not `keys_only`), or keys of their own,
    /// their data's or their shape keys' animation.
    fn changed(&self, keys_only: bool) -> HashSet<u32> {
        let since = self.stand.owed;
        let mut out = HashSet::new();
        let mut data: HashSet<(Kind, &str)> = HashSet::new();
        let doc = &self.doc;
        let curves = self.curve_written.iter().any(|&g| g > since);
        if curves {
            let hit = |c: &usize| self.curve_written[*c] > since;
            let actions: HashSet<&str> =
                doc.actions.iter().filter(|a| a.fcurves.iter().any(hit)).map(|a| a.name.as_str()).collect();
            for a in &doc.anim {
                if a.owner.embedded.is_some() {
                    continue;
                }
                let mut on = a.action.as_deref().is_some_and(|a| actions.contains(a)) || a.drivers.iter().any(|d| hit(&d.fcurve));
                for t in &a.nla_tracks {
                    crate::graph::each_strip(&t.strips, &mut |s| {
                        on |= s.action.as_deref().is_some_and(|a| actions.contains(a)) || s.fcurves.iter().any(hit)
                    });
                }
                if on && let Some(k) = collection_kind(&a.owner.collection) {
                    data.insert((k, &a.owner.name));
                }
            }
        }
        if !keys_only {
            for (i, a) in doc.anim.iter().enumerate() {
                if self.anim_written[i] > since && let Some(k) = collection_kind(&a.owner.collection) {
                    data.insert((k, &a.owner.name));
                }
            }
        }
        let data_written = |k: Kind, i: usize| !keys_only && self.written[k as usize][self.slots[k as usize].of[i] as usize] > since;
        if data.is_empty() && (keys_only || self.structure <= since) {
            return out;
        }
        for (i, o) in doc.objects.iter().enumerate() {
            let hit = data_written(Kind::Object, i) || data.contains(&(Kind::Object, &o.name)) || {
                match (data_kind(&o.kind), o.data.as_deref()) {
                    (Some(k), Some(d)) => {
                        let at = match k {
                            Kind::Mesh => doc.index_of::<mkr_rig::scene::Mesh>(d),
                            Kind::Armature => doc.index_of::<mkr_rig::scene::Armature>(d),
                            Kind::Curve => doc.index_of::<mkr_rig::scene::CurveData>(d),
                            Kind::Camera => doc.index_of::<mkr_rig::scene::Camera>(d),
                            _ => doc.index_of::<mkr_rig::scene::Light>(d),
                        };
                        let keys = at.filter(|_| k == Kind::Mesh).and_then(|i| doc.meshes[i].shape_keys.as_deref());
                        data.contains(&(k, d))
                            || at.is_some_and(|i| data_written(k, i))
                            || keys.is_some_and(|s| {
                                data.contains(&(Kind::ShapeKeys, s))
                                    || doc.index_of::<ShapeKeys>(s).is_some_and(|i| data_written(Kind::ShapeKeys, i))
                            })
                    }
                    _ => false,
                }
            };
            if hit {
                out.insert(self.slots[0].of[i]);
            }
        }
        out
    }

    /// Goes on from a scene read back in the middle of a build, with what it still owed (objects by name): those
    /// `changed` since their last evaluation, those of them `keyed`, and those `written` since the values were last
    /// written back (`None`: all).
    pub fn resume(&mut self, changed: &[&str], keyed: &[&str], written: Option<&[&str]>) -> Result<()> {
        let slots = |sc: &Scene, names: &[&str]| -> Result<HashSet<u32>> { names.iter().map(|n| Ok(sc.get::<Object>(n)?.slot)).collect() };
        let keyed = slots(self, keyed)?;
        self.stand.unevaluated = slots(self, changed)?;
        self.stand.unevaluated.extend(&keyed);
        self.stand.stale = Some(keyed);
        self.stand.follow = match written {
            Some(w) => slots(self, w)?,
            None => self.slots[0].of.iter().copied().collect(),
        };
        (self.stand.owed, self.stand.stood) = (self.now, self.now);
        Ok(())
    }
    /// What could not be written back onto the stored values so far, and why. A save fails on these, but not on an
    /// evaluated mesh or its box: the object then keeps the box it had.
    pub fn failures(&self) -> &[String] {
        &self.stand.failed
    }
    /// Takes the scene as evaluated where it stands: one read back in the middle of a build, whose objects were
    /// evaluated since their keys were written or are to keep their values as if they were not keyed yet.
    pub fn taken_as_evaluated(&mut self) {
        self.stand.stale = Some(HashSet::new());
    }

    /// The objects whose stored animated values are not those of the frame the file was saved on, once: their keys
    /// were written after they were last evaluated.
    fn load_mark(&mut self, v: &Arc<Version>) -> Result<()> {
        if self.stand.stale.is_some() {
            return Ok(());
        }
        self.stand.stale = Some(HashSet::new());
        if v.doc.anim.is_empty() {
            return Ok(());
        }
        let ev = v.ev()?;
        let (mut st, mut fr) = (ev.state(), ev.new_frame());
        ev.eval_with(&mut st, self.stand.load_frame, &mut fr)?;
        let units = v.units()?.clone();
        let slots = ev.anim().slots();
        let mut bad = HashSet::new();
        for (u, js) in &units.by {
            let (Some(k), Some(i)) = (u.kind, self.unit_index(*u)) else { continue };
            if k == Kind::Material {
                continue;
            }
            for &j in js {
                let s = &slots[j];
                let Some(x) = path::cell(&mut self.doc, u.kind, i, &s.path).and_then(|c| c.get(s.index)) else { continue };
                let (x, y) = (x as f32, fr.slots[j] as f32);
                // Shown where its key hides it: put back by a walk that hid it, not another evaluation.
                let put_back = k == Kind::Object && s.path == "hide_viewport" && x == 0.0;
                if x != y && !x.is_nan() && !y.is_nan() && !put_back {
                    bad.insert(*u);
                    break;
                }
            }
        }
        if !bad.is_empty() {
            let all: HashSet<u32> = self.slots[0].of.iter().copied().collect();
            let stale: HashSet<u32> =
                all.into_iter().filter(|&o| self.owned([o]).iter().any(|u| bad.contains(u))).collect();
            self.stand.unevaluated.extend(&stale);
            self.stand.stale = Some(stale);
        }
        Ok(())
    }

    /// The datablocks of objects: theirs, their data, their meshes' shape keys.
    fn owned(&self, names: impl IntoIterator<Item = u32>) -> HashSet<Unit> {
        let mut out = HashSet::new();
        for n in names {
            out.insert(Unit::object(n));
            let Some(o) = self.object_at(n) else { continue };
            let Some(i) = self.slots[0].at(n) else { continue };
            if let Some(u) = self.data(self.id_at(i)).and_then(|d| self.unit(d)) {
                out.insert(u);
                if u.kind == Some(Kind::Mesh)
                    && let Some(k) = o.data.as_deref().and_then(|d| self.doc.mesh(d).ok()).and_then(|m| m.shape_keys.as_deref())
                    && let Some(k) = self.find::<ShapeKeys>(k)
                {
                    out.insert(Unit { kind: Some(Kind::ShapeKeys), slot: k.slot });
                }
            }
        }
        out
    }

    fn driven(&mut self, v: &Version) -> Arc<HashSet<Place>> {
        if let Some((at, d)) = &self.stand.driven
            && *at == self.structure
        {
            return d.clone();
        }
        let mut out = HashSet::new();
        for (a, u) in v.doc.anim.iter().zip(&v.owners().list).filter(|(a, _)| a.owner.embedded.is_none()) {
            let Some(u) = *u else { continue };
            for d in &a.drivers {
                let f = &v.doc.fcurves[d.fcurve];
                out.insert((u, f.data_path.clone(), f.array_index as usize));
            }
        }
        let d = Arc::new(out);
        self.stand.driven = Some((self.structure, d.clone()));
        d
    }

    /// The drivers a walk's exit runs again on the objects it puts back: those reading only the scene and objects of
    /// `now`.
    fn driven_back(&mut self, v: &Version, keep: &HashSet<u32>, now: &HashSet<u32>) -> (HashSet<u32>, HashSet<Place>) {
        let (mut objects, mut places) = (HashSet::new(), HashSet::new());
        if v.doc.anim.iter().all(|a| a.drivers.is_empty() || a.owner.embedded.is_some()) {
            return (objects, places);
        }
        let mut users: HashMap<Unit, Vec<u32>> = HashMap::new();
        for &o in &self.slots[0].of {
            for u in self.owned([o]) {
                users.entry(u).or_default().push(o);
            }
        }
        for (a, u) in v.doc.anim.iter().zip(&v.owners().list).filter(|(a, _)| a.owner.embedded.is_none()) {
            let Some((u, us)) = u.and_then(|u| Some((u, users.get(&u)?))) else { continue };
            for d in &a.drivers {
                let reads_now = d.variables.iter().flat_map(|v| &v.targets).all(|t| match &t.id {
                    Some(i) if i.id_type == "SCENE" => true,
                    Some(i) if i.id_type == "OBJECT" => self.find::<Object>(&i.name).is_some_and(|o| now.contains(&o.slot)),
                    _ => false,
                });
                if !reads_now {
                    continue;
                }
                let back: Vec<u32> = us.iter().copied()
                    .filter(|o| !keep.contains(o) && self.object_at(*o).is_some_and(|r| r.in_scene && !r.hide_viewport))
                    .collect();
                if !back.is_empty() {
                    objects.extend(back);
                    let f = &v.doc.fcurves[d.fcurve];
                    places.insert((u, f.data_path.clone(), f.array_index as usize));
                }
            }
        }
        (objects, places)
    }

    /// Which of `hides` (object, its slot) version `v` hides on `frame`.
    fn hidden_at(v: &Version, frame: f64, hides: &[(u32, usize)]) -> Result<HashSet<u32>> {
        if hides.is_empty() {
            return Ok(HashSet::new());
        }
        let slots: Vec<u32> = hides.iter().map(|h| h.1 as u32).collect();
        let cut = v.cut(&[], &slots)?;
        v.once(&cut, frame, |fr| hides.iter().filter(|h| fr.slots[h.1] != 0.0).map(|h| h.0).collect())
    }

    /// The keyed-hide objects a walk that hid everything outside `keep` leaves shown.
    fn put_back(&mut self, v: &Version, keep: &HashSet<u32>) -> Result<HashSet<u32>> {
        let hides: Vec<u32> = v.units()?.hides.keys().copied().filter(|n| !keep.contains(n)).collect();
        let mut out = HashSet::new();
        for n in hides {
            if !self.stored_hide(n)? {
                out.insert(n);
            }
        }
        Ok(out)
    }
    /// An object's stored `hide_viewport` once the frame changes owed are written.
    fn stored_hide(&mut self, n: u32) -> Result<bool> {
        for d in self.stand.debts.iter().rev() {
            if d.values && d.covers(n) {
                if d.shown.contains(&n) {
                    return Ok(false);
                }
                if let Some(&j) = d.v.units()?.hides.get(&n) {
                    return Ok(!Self::hidden_at(&d.v, d.frame, &[(n, j)])?.is_empty());
                }
            }
        }
        for k in (0..self.stand.log.len()).rev() {
            let t = &self.stand.log[k];
            if t.d.values && t.d.covers(n) {
                if t.d.shown.contains(&n) {
                    return Ok(false);
                }
                if let Some(&j) = t.d.v.units()?.hides.get(&n) {
                    self.eval(k, &[], &[j])?;
                    return Ok(self.stand.log[k].vals[j] != 0.0);
                }
            }
        }
        Ok(self.object_at(n).is_some_and(|o| o.hide_viewport))
    }

    /// A frame change on `frame`: `walk`: the frames of the walk it ends; `put`: the walk's objects, when a whole one
    /// follows a walk that hid the others on its last frame.
    pub(crate) fn owe(&mut self, frame: f64, reach: Reach, walk: Option<&[f64]>, put: Option<&HashSet<u32>>) -> Result<()> {
        let v = self.pin();
        self.load_mark(&v)?;
        let mut changed = std::mem::take(&mut self.stand.unevaluated);
        changed.extend(self.changed(false));
        let debt = |names, values| Debt { frame, v: v.clone(), names, values, shown: HashSet::new(), driven: None };
        let mut more = Vec::new();
        let d = match reach {
            Reach::Exit(keep) => {
                let hides: Vec<u32> = v.units()?.hides.keys().copied().collect();
                let s = &self.doc.scene;
                let cameras: Vec<u32> = s.camera.iter().chain(s.markers.iter().filter_map(|m| m.camera.as_ref()))
                    .filter_map(|n| self.find::<Object>(n)).map(|o| o.slot).collect();
                let mut names = self.depends(hides.into_iter().chain(cameras));
                names.extend(&keep);
                names.extend(&changed);
                let shown = self.put_back(&v, &keep)?;
                let mut rest = self.dependents(&names);
                rest.retain(|n| !names.contains(n));
                if !rest.is_empty() {
                    more.push(debt(Some(rest), false));
                }
                let (mut back, places) = self.driven_back(&v, &keep, &names);
                back.retain(|n| !names.contains(n));
                if !back.is_empty() {
                    more.push(Debt { driven: Some(Arc::new(places)), ..debt(Some(back), true) });
                }
                Debt { shown, ..debt(Some(names), true) }
            }
            Reach::Driven(names) => {
                let own = self.owned(names.iter().copied());
                let dv: HashSet<Place> = self.driven(&v).iter().filter(|p| own.contains(&p.0)).cloned().collect();
                if dv.is_empty() {
                    self.stand.unevaluated = changed;
                    return Ok(());
                }
                Debt { driven: Some(Arc::new(dv)), ..debt(Some(names), true) }
            }
            Reach::Update(names) => debt(names, false),
            Reach::Names(names) => debt(Some(names), true),
            Reach::Whole => {
                let shown = put.map(|p| self.put_back(&v, p)).transpose()?.unwrap_or_default();
                Debt { shown, ..debt(None, true) }
            }
        };
        self.stand.unevaluated = match (&d.names, d.values && d.driven.is_none()) {
            (_, false) => changed,
            (None, true) => HashSet::new(),
            (Some(n), true) => &changed - n,
        };
        let held = walk.map(|w| self.walk_debts(&v, w)).transpose()?.unwrap_or_default();
        let mut keep = std::mem::take(&mut self.stand.debts);
        if d.whole() {
            // It replaces the rest, but an object its key hides on this frame keeps the last one that showed it.
            let hides: Vec<(u32, usize)> = v.units()?.hides.iter().map(|(&n, &j)| (n, j)).collect();
            let mut hidden = if keep.is_empty() { HashSet::new() } else { Self::hidden_at(&v, frame, &hides)? };
            hidden.retain(|n| !d.shown.contains(n));
            let mut kept = Vec::new();
            for x in keep.into_iter().rev() {
                if hidden.is_empty() {
                    break;
                }
                let hx = &x.v.units()?.hides;
                let cand: Vec<(u32, usize)> = hidden.iter().filter(|n| x.covers(**n)).filter_map(|n| Some((*n, *hx.get(n)?))).collect();
                let off = Self::hidden_at(&x.v, x.frame, &cand)?;
                let shown: HashSet<u32> = cand.iter().map(|c| c.0).filter(|n| !off.contains(n) || x.shown.contains(n)).collect();
                if !shown.is_empty() {
                    hidden.retain(|n| !shown.contains(n));
                    let was = x.shown.intersection(&shown).copied().collect();
                    kept.push(Debt { names: Some(shown), shown: was, driven: None, ..x });
                }
            }
            kept.reverse();
            keep = kept;
        }
        keep.extend(held);
        keep.push(d);
        keep.extend(more);
        self.stand.debts = keep;
        self.stand.owed = self.now;
        Ok(())
    }

    /// A walk's frames where they matter after it: an object its key hides at the walk's end keeps what the last frame
    /// showing it left.
    fn walk_debts(&mut self, v: &Arc<Version>, frames: &[f64]) -> Result<Vec<Debt>> {
        let hides: Vec<(u32, usize)> = v.units()?.hides.iter().map(|(&n, &j)| (n, j)).collect();
        if hides.is_empty() || frames.is_empty() {
            return Ok(Vec::new());
        }
        let slots: Vec<u32> = hides.iter().map(|h| h.1 as u32).collect();
        let (ev, cut) = (v.ev()?, v.cut(&[], &slots)?);
        let (mut st, mut fr) = (ev.state(), ev.new_frame());
        let mut open = hides;
        let mut out: Vec<Debt> = Vec::new();
        for (at, &f) in frames.iter().enumerate().rev() {
            ev.eval_cut(&cut, &mut st, f, &mut fr)?;
            let (shown, rest): (Vec<_>, Vec<_>) = open.into_iter().partition(|h| fr.slots[h.1] == 0.0);
            open = rest;
            if !shown.is_empty() && at + 1 < frames.len() {
                let names = shown.iter().map(|h| h.0).collect();
                out.push(Debt { frame: f, v: v.clone(), names: Some(names), values: true, shown: HashSet::new(), driven: None });
            }
            if open.is_empty() {
                break;
            }
        }
        out.reverse();
        Ok(out)
    }

    /// Blender's `view_layer.update()`: the objects keyed since their last evaluation are evaluated where the scene
    /// stands, what depends on them follows, and the matrices and bounds of the objects written since follow their
    /// stored channels.
    pub fn update(&mut self) -> Result<()> {
        let v = self.pin();
        self.load_mark(&v)?;
        let mut keyed = self.changed(true);
        if let Some(s) = &self.stand.stale {
            keyed.extend(s.intersection(&self.stand.unevaluated));
        }
        let mut deps = self.dependents(&keyed);
        deps.retain(|n| !keyed.contains(n));
        let names = if self.removed > self.stand.stood {
            None
        } else {
            let since = self.stand.stood;
            let from: Vec<u32> = self.slots[0].of.iter().copied()
                .filter(|&s| self.written[0][s as usize] > since || self.stand.follow.contains(&s) || keyed.contains(&s) || deps.contains(&s)).collect();
            Some(Graph::reach(&self.graph().children, from))
        };
        let frame = self.doc.scene.frame_current as f64;
        if !keyed.is_empty() {
            self.owe(frame, Reach::Names(keyed), None, None)?;
        }
        if !deps.is_empty() {
            self.owe(frame, Reach::Driven(deps), None, None)?;
        }
        if names.as_ref().is_none_or(|n| !n.is_empty()) {
            self.owe(frame, Reach::Update(names), None, None)?;
        }
        Ok(())
    }

    /// The frame the scene stands on; the scene's camera becomes the last marker's with one at or before it.
    pub(crate) fn stand_on(&mut self, frame: i32) {
        let s = &mut self.doc.scene;
        s.frame_current = frame;
        let mut last: Option<(i32, &String)> = None;
        for m in &s.markers {
            if let Some(c) = &m.camera
                && m.frame <= frame
                && last.is_none_or(|l| m.frame >= l.0)
            {
                last = Some((m.frame, c));
            }
        }
        if let Some((_, c)) = last
            && s.camera.as_ref() != Some(c)
        {
            s.camera = Some(c.clone());
        }
    }
    /// Puts the scene on a whole frame, for the stored values read and written there after it (Blender's `frame_set`).
    pub fn goto(&mut self, frame: i32) -> Result<()> {
        self.stand_on(frame);
        self.owe(frame as f64, Reach::Whole, None, None)
    }

    // --------------------------------------------------------------------------------------------------- paying
    /// Writes what the frame changes owe datablock `u`.
    pub(crate) fn pay(&mut self, u: Unit) {
        if self.stand.debts.is_empty() && self.stand.log.is_empty() {
            return;
        }
        let r = self.pay_unit(u, false);
        self.note(r);
    }
    /// Before a datablock's animation changes: what the frame changes so far wrote on it, by the animation it had. The
    /// values they left are its own from here on: the next version reads them.
    pub(crate) fn pay_animated(&mut self, i: usize) {
        let Some(u) = unit_of(&self.doc, &self.slots, &self.doc.anim[i].owner) else { return };
        self.pay(u);
        match u.kind {
            Some(k) if self.stand.settled.contains(&(k, u.slot)) => self.touch(k, u.slot),
            Some(_) => {}
            None => {
                self.now += 1;
                self.scene_written = self.now;
            }
        }
    }
    /// Only an object's stored matrices.
    pub(crate) fn pay_matrices(&mut self, o: u32) -> Result<()> {
        if self.stand.debts.is_empty() && self.stand.log.is_empty() {
            return Ok(());
        }
        self.pay_unit(Unit::object(o), true)
    }
    fn note(&mut self, r: Result<()>) {
        if let Err(e) = r {
            self.stand.failed.push(format!("{e:#}"));
        }
    }
    fn pay_unit(&mut self, u: Unit, matrices: bool) -> Result<()> {
        // No animation data is an action's, a collection's or a world's own (`unit_of`): a frame change writes none of them.
        if matches!(u.kind, Some(Kind::Action | Kind::Collection | Kind::World)) {
            return Ok(());
        }
        // One made after every frame change owed is owed nothing.
        if let Some(k) = u.kind {
            let mut owed = self.stand.debts.iter().map(|d| &d.v).chain(self.stand.log.iter().map(|t| &t.d.v));
            if !owed.any(|v| v.slots[k as usize].at(u.slot).is_some()) {
                return Ok(());
            }
        }
        if !matches!(u.kind, Some(Kind::Object | Kind::Curve)) {
            let mut any = false;
            for v in self.stand.debts.iter().map(|d| &d.v).chain(self.stand.log.iter().map(|t| &t.d.v)) {
                // (An evaluator is not made for a datablock without animation.)
                any |= v.owners().any.contains(&u) && v.units()?.by.contains_key(&u);
            }
            if !any {
                return Ok(());
            }
        }
        self.take()?;
        if self.stand.paid.get(&u).copied().unwrap_or(0) < self.stand.log.len() {
            self.write_back(&[u], matrices)?;
        }
        Ok(())
    }
    /// Writes everything owed.
    pub(crate) fn pay_all(&mut self) {
        let r = self.pay_all_of();
        self.note(r);
    }
    fn pay_all_of(&mut self) -> Result<()> {
        self.take()?;
        if self.stand.log.is_empty() { Ok(()) } else { self.settle_log() }
    }
    /// What every frame change taken wrote, put into the records; the log is empty after.
    fn settle_log(&mut self) -> Result<()> {
        let n = self.stand.log.len();
        for k in 0..n {
            self.eval_whole(k)?;
        }
        let mut units: Vec<Unit> = Vec::new();
        let mut seen = HashSet::new();
        for t in &self.stand.log {
            let us = t.d.v.units()?;
            units.extend(us.by.keys().filter(|u| t.writes(**u, us) && seen.insert(**u)));
        }
        units.extend(self.slots[0].of.iter().map(|&s| Unit::object(s)).filter(|u| seen.insert(*u)));
        units.extend(self.slots[Kind::Curve as usize].of.iter().map(|&slot| Unit { kind: Some(Kind::Curve), slot }).filter(|u| seen.insert(*u)));
        self.write_back(&units, false)?;
        let s = &mut self.stand;
        s.log.clear();
        s.paid.clear();
        s.paid_m.clear();
        s.paid_v.clear();
        s.mat.clear();
        s.next.clear();
        s.done = 0;
        s.hides.1.clear();
        Ok(())
    }

    fn take(&mut self) -> Result<()> {
        if self.stand.debts.is_empty() {
            return Ok(());
        }
        for d in std::mem::take(&mut self.stand.debts) {
            let key = (d.frame, Arc::as_ptr(&d.v) as usize, self.now);
            if d.whole() && d.shown.is_empty() && self.stand.last_whole == Some(key) {
                continue;
            }
            self.stand.last_whole = d.whole().then_some(key);
            let own = d.names.as_ref().map(|n| self.owned(n.iter().copied()));
            self.stand.log.push(Taken {
                d, own, vals: vec![], w: vec![], got_s: vec![], got_w: vec![], pieces: 0, all: false,
                moved: HashMap::new(), wrote: HashMap::new(),
            });
        }
        let n = self.stand.log.len();
        if n - self.stand.done > KEEP {
            let upto = n - KEEP - 1;
            self.eval_wholes(self.stand.done..upto + 1)?;
            for i in 0..self.slots[0].of.len() {
                self.decide(self.slots[0].of[i], upto)?;
            }
            self.stand.done = upto + 1;
        }
        self.stand.stood = self.now;
        self.stand.follow.clear();
        if self.stand.log.len() > LONG { self.settle_log() } else { Ok(()) }
    }

    fn eval_whole(&mut self, k: usize) -> Result<()> {
        self.eval_wholes(k..k + 1)
    }
    /// These frame changes evaluated whole, on every core: each is a version and a frame of its own. What a walk put
    /// back follows in order.
    fn eval_wholes(&mut self, ks: std::ops::Range<usize>) -> Result<()> {
        let new: Vec<usize> = ks.filter(|&k| !self.stand.log[k].all).collect();
        self.stand.log.par_iter_mut().enumerate().filter(|(k, _)| new.binary_search(k).is_ok()).try_for_each(|(_, t)| -> Result<()> {
            let ev = t.d.v.ev()?;
            let kept = t.d.v.scratch.lock().unwrap_or_else(|e| e.into_inner()).pop();
            let (mut st, mut fr) = kept.unwrap_or_else(|| (ev.state(), ev.new_frame()));
            ev.eval_with(&mut st, t.d.frame, &mut fr)?;
            t.vals.clone_from(&fr.slots);
            t.w.clone_from(&fr.matrix_world);
            t.all = true;
            t.d.v.scratch.lock().unwrap_or_else(|e| e.into_inner()).push((st, fr));
            Ok(())
        })?;
        for k in new {
            if !self.stand.log[k].d.shown.is_empty() {
                self.reshow(k, None)?;
            }
        }
        Ok(())
    }

    /// Frame change `k` evaluated where it is read: these objects' matrices (their places in its version), these
    /// slots.
    fn eval(&mut self, k: usize, objects: &[usize], slots: &[usize]) -> Result<()> {
        let t = &mut self.stand.log[k];
        if t.all {
            return Ok(());
        }
        let ev = t.d.v.ev()?;
        if t.got_w.is_empty() && t.got_s.is_empty() {
            let (n, m) = (ev.anim().len(), t.d.v.doc.objects.len());
            t.vals = vec![0.0; n];
            t.w = vec![DMat4::ZERO; m];
            t.got_s = vec![false; n];
            t.got_w = vec![false; m];
        }
        let o: Vec<u32> = objects.iter().filter(|&&i| !t.got_w[i]).map(|&i| i as u32).collect();
        let s: Vec<u32> = slots.iter().filter(|&&i| !t.got_s[i]).map(|&i| i as u32).collect();
        if o.is_empty() && s.is_empty() {
            return Ok(());
        }
        t.pieces += 1;
        if t.pieces > WHOLE {
            return self.eval_whole(k);
        }
        let v = t.d.v.clone();
        let cut = v.cut(&o, &s)?;
        v.once(&cut, t.d.frame, |fr| {
            for &i in &o {
                t.w[i as usize] = fr.matrix_world[i as usize];
                t.got_w[i as usize] = true;
            }
            for &i in &s {
                t.vals[i as usize] = fr.slots[i as usize];
                t.got_s[i as usize] = true;
            }
        })?;
        if !t.d.shown.is_empty() && !o.is_empty() {
            let o: Vec<usize> = o.into_iter().map(|i| i as usize).collect();
            self.reshow(k, Some(&o))?;
        }
        Ok(())
    }

    /// The matrices of the objects a walk put back whose key hides them on the frame: from their parent's matrix and
    /// their channels as the frame change wrote them.
    fn reshow(&mut self, k: usize, only: Option<&[usize]>) -> Result<()> {
        let v = self.stand.log[k].d.v.clone();
        let units = v.units()?.clone();
        for n in self.stand.log[k].d.shown.clone() {
            let (Some(i), Some(&j)) = (v.object(n), units.hides.get(&n)) else { continue };
            let Some(o) = self.object_at(n).cloned() else { continue };
            if only.is_some_and(|l| !l.contains(&i)) {
                continue;
            }
            let pi = o.parent.as_deref().map(|p| v.doc.index_of::<Object>(p));
            if pi == Some(None) || (pi.is_some() && o.parent_type != "OBJECT") {
                continue;
            }
            let pi = pi.flatten();
            let ch = units.channels.get(&n).cloned().unwrap_or_default();
            let want: Vec<usize> = std::iter::once(j).chain(ch.iter().map(|c| c.2)).collect();
            self.eval(k, pi.as_slice(), &want)?;
            let t = &self.stand.log[k];
            if t.vals[j] == 0.0 {
                continue;
            }
            let mut c = channels(&o);
            for (p, x, s) in ch {
                if let Some(e) = c.item(&o.rotation_mode, p, x) {
                    *e = t.vals[s];
                }
            }
            let p = pi.map(|p| rows(&t.w[p]));
            let w = placed(&o, &c, p.as_ref());
            self.stand.log[k].w[i] = mkr_rig::math::mat4_rows(&wide(&w));
        }
        Ok(())
    }

    /// The slot that hides object `x` as frame change `k` finds the scene, when a keyed hide leaves it out of the
    /// evaluation on the frames it hides it: when no evaluated object needs it.
    fn hide_slot(&mut self, k: usize, x: u32) -> Result<Option<usize>> {
        let units = self.stand.log[k].d.v.units()?.clone();
        let Some(&j) = units.hides.get(&x) else { return Ok(None) };
        if self.stand.hides.0 != self.structure {
            self.stand.hides = (self.structure, Vec::new());
        }
        let at = match self.stand.hides.1.iter().position(|h| Arc::ptr_eq(&h.units, &units)) {
            Some(at) => at,
            None => {
                let shown = self.shown_collections().into_iter().map(str::to_owned).collect();
                self.stand.hides.1.push(Hides { units: units.clone(), shown, needed: HashMap::new() });
                self.stand.hides.1.len() - 1
            }
        };
        if let Some(&needed) = self.stand.hides.1[at].needed.get(&x) {
            return Ok((!needed).then_some(j));
        }
        let g = self.graph();
        let shown = &self.stand.hides.1[at].shown;
        let mut needed = g.needed.contains(&x);
        let mut seen = HashSet::from([x]);
        let mut todo = vec![x];
        while let Some(y) = todo.pop().filter(|_| !needed) {
            for &z in &g.needers[y as usize] {
                let Some(r) = self.object_at(z).filter(|r| r.in_scene) else { continue };
                if !seen.insert(z) {
                    continue;
                }
                if g.needed.contains(&z)
                    || (!units.hides.contains_key(&z) && !r.hide_viewport && r.collections.iter().any(|c| shown.contains(c.as_str())))
                {
                    needed = true;
                    break;
                }
                todo.push(z);
            }
        }
        self.stand.hides.1[at].needed.insert(x, needed);
        Ok((!needed).then_some(j))
    }
    /// The collections shown in viewports: the scene's, and under it those neither hidden nor excluded.
    fn shown_collections(&self) -> HashSet<&str> {
        let layers = self.doc.view_layers.first().map(|v| &v.layer_collections);
        let mut todo: Vec<&Collection> = self.doc.collections.first().map(|c| &**c).into_iter().collect();
        let mut out: HashSet<&str> = todo.iter().map(|c| c.name.as_str()).collect();
        while let Some(c) = todo.pop() {
            for n in &c.children {
                let Some(i) = self.doc.index_of::<Collection>(n) else { continue };
                let c = &*self.doc.collections[i];
                if !c.hide_viewport && !layers.is_some_and(|l| l.get(n).is_some_and(|l| l.exclude)) && out.insert(&c.name) {
                    todo.push(c);
                }
            }
        }
        out
    }
    /// Whether an object's key hides it on frame change `k`'s frame.
    fn hidden(&mut self, k: usize, o: u32) -> Result<bool> {
        if self.stand.log[k].d.shown.contains(&o) {
            return Ok(false);
        }
        let Some(j) = self.hide_slot(k, o)? else { return Ok(false) };
        self.eval(k, &[], &[j])?;
        Ok(self.stand.log[k].vals[j] != 0.0)
    }

    /// An object's channels as frame change `k` finds them: the animated values of the last one before it that writes
    /// them, else as stored.
    fn channels_before(&mut self, o: u32, k: usize) -> Result<Channels> {
        let r = self.object_at(o).ok_or_else(|| anyhow!("a removed object"))?;
        let mode = r.rotation_mode.clone();
        let mut c = channels(r);
        for j in (0..k).rev() {
            let t = &self.stand.log[j];
            let units = t.d.v.units()?.clone();
            if t.d.driven.is_some() || !t.writes(Unit::object(o), &units) || t.d.v.object(o).is_none() {
                continue;
            }
            if let Some(ch) = units.channels.get(&o) {
                let want: Vec<usize> = ch.iter().map(|c| c.2).collect();
                self.eval(j, &[], &want)?;
                for &(p, x, s) in ch {
                    if let Some(e) = c.item(&mode, p, x) {
                        *e = self.stand.log[j].vals[s];
                    }
                }
            }
            break;
        }
        Ok(c)
    }

    /// Object `o`'s matrix as matrices-only frame change `k` leaves it: from its stored channels, not animated again,
    /// under its parent's as `k` leaves that. The evaluator's own where those are what it read.
    fn unanimated(&mut self, k: usize, o: u32, stored: bool) -> Result<M> {
        let v = self.stand.log[k].d.v.clone();
        let i = v.object(o).ok_or_else(|| anyhow!("an object its version does not hold"))?;
        self.eval(k, &[i], &[])?;
        let w = rows(&self.stand.log[k].w[i]);
        let Some(r) = self.object_at(o) else { return Ok(w) };
        let parent = r.parent.as_deref().map(|p| (self.find::<Object>(p).map(|p| p.slot), v.doc.index_of::<Object>(p)));
        if !r.constraints.is_empty() || (parent.is_some() && (parent.is_some_and(|p| p.1.is_none()) || r.parent_type != "OBJECT")) {
            return Ok(w);
        }
        let mut over = None;
        if let Some((slot, Some(pi))) = parent {
            self.eval(k, &[pi], &[])?;
            let evaluated = rows(&self.stand.log[k].w[pi]);
            let covered = slot.filter(|p| self.stand.log[k].d.names.as_ref().is_some_and(|n| n.contains(p)));
            over = Some((covered.map(|p| self.unanimated(k, p, stored)).transpose()?.unwrap_or(evaluated), evaluated));
        }
        let c = if stored { channels(self.object_at(o).expect("read above")) } else { self.channels_before(o, k)? };
        let units = v.units()?.clone();
        if let Some(ch) = units.channels.get(&o) {
            let want: Vec<usize> = ch.iter().map(|c| c.2).collect();
            self.eval(k, &[], &want)?;
            let r = self.object_at(o).expect("read above");
            let mut x = c.clone();
            let differs = ch.iter().any(|&(p, i, s)| {
                x.item(&r.rotation_mode, p, i).is_some_and(|e| *e as f32 != self.stand.log[k].vals[s] as f32)
            });
            if differs {
                return Ok(placed(r, &c, over.as_ref().map(|p| &p.0)));
            }
        }
        match over {
            Some((p, evaluated)) if !same_bits(&p, &evaluated) => Ok(placed(self.object_at(o).expect("read above"), &c, Some(&p))),
            _ => Ok(w),
        }
    }

    /// Whether each frame change up to `upto` moved the object and rewrites its stored matrices: where it does not
    /// move, Blender's stored bits stay.
    fn decide(&mut self, o: u32, upto: usize) -> Result<()> {
        let mut j = self.stand.next.get(&o).copied().unwrap_or(0);
        while j <= upto {
            let t = &self.stand.log[j];
            let at = t.d.v.object(o);
            let covered = t.d.covers(o);
            let only = t.matrices_only();
            let (mut moved, mut wrote) = (false, false);
            if let Some(i) = at.filter(|_| self.object_at(o).is_some())
                && !self.hidden(j, o)?
            {
                let w = if only && covered {
                    self.unanimated(j, o, false)?
                } else {
                    self.eval(j, &[i], &[])?;
                    rows(&self.stand.log[j].w[i])
                };
                let r = self.object_at(o).expect("checked above");
                let was = self.stand.mat.get(&o).copied().unwrap_or_else(|| narrow(&r.matrix_world));
                moved = !same_bits(&w, &was);
                wrote = moved;
                if !moved
                    && let Some(p) = r.parent.as_deref().and_then(|p| self.find::<Object>(p))
                    && self.stand.log[j].d.v.object(p.slot).is_some()
                {
                    self.decide(p.slot, j)?;
                    wrote = self.stand.log[j].moved[&p.slot];
                }
                wrote &= covered;
                if wrote {
                    self.stand.mat.insert(o, w);
                }
            }
            let t = &mut self.stand.log[j];
            t.moved.insert(o, moved);
            t.wrote.insert(o, wrote);
            j += 1;
            self.stand.next.insert(o, j);
        }
        Ok(())
    }

    /// Of the frame changes `ks` (in order) that write a datablock's values, those whose values stay: the last; under
    /// one of drivers' results only, the last before it that writes all.
    fn last_values(&self, ks: &[usize]) -> Vec<usize> {
        let Some(&last) = ks.last() else { return vec![] };
        if self.stand.log[last].d.driven.is_none() {
            return vec![last];
        }
        ks.iter().rev().find(|&&k| self.stand.log[k].d.driven.is_none()).copied().into_iter().chain([last]).collect()
    }

    fn write_back(&mut self, units: &[Unit], matrices: bool) -> Result<()> {
        let n = self.stand.log.len();
        enum At {
            Matrices,
            Texture,
        }
        let (mut pre, mut anchors, mut post) = (Vec::new(), Vec::new(), Vec::new());
        let mut boxes: Vec<(u32, usize, usize)> = Vec::new();
        // The slots by datablock of the frame changes one of them is still owed.
        let first = units.iter().map(|u| self.stand.paid.get(u).copied().unwrap_or(0)).min().unwrap_or(n).min(n);
        let versions: Vec<Arc<Units>> = self.stand.log[first..].iter().map(|t| t.d.v.units().cloned()).collect::<Result<_>>()?;
        for &u in units {
            let start = self.stand.paid.get(&u).copied().unwrap_or(0);
            if start >= n {
                continue;
            }
            let from = start.max(self.stand.paid_v.get(&u).copied().unwrap_or(0));
            let vk: Vec<usize> = (from..n).filter(|&k| self.stand.log[k].writes(u, &versions[k - first])).collect();
            let mut anchor = None;
            let object = u.kind == Some(Kind::Object);
            if object {
                if self.object_at(u.slot).is_none() {
                    continue;
                }
                self.decide(u.slot, n - 1)?;
                let from = self.stand.paid_m.get(&u.slot).copied().unwrap_or(start);
                anchor = (from..n).rev().find(|&k| self.stand.log[k].wrote[&u.slot]).map(|k| (At::Matrices, k));
            } else if u.kind == Some(Kind::Curve) && !matrices {
                let Some(i) = self.unit_index(u) else { continue };
                let name = &self.doc.curves[i].name;
                let users: Vec<u32> = self.doc.objects.iter().enumerate()
                    .filter(|(_, o)| o.kind == "CURVE" && o.data.as_ref() == Some(name) && o.in_scene && o.props.0.contains_key("bound_box"))
                    .map(|(i, _)| self.slots[0].of[i]).collect();
                anchor = (start..n).rev()
                    .find(|&k| {
                        let d = &self.stand.log[k].d;
                        users.iter().any(|&o| d.covers(o) && d.v.object(o).is_some())
                    })
                    .map(|k| (At::Texture, k));
            }
            let upto = anchor.as_ref().map(|a| a.1);
            if matrices {
                let Some((at, k)) = anchor else { continue };
                let v1: Vec<usize> = vk.iter().copied().filter(|&x| x <= k).collect();
                if !v1.is_empty() {
                    pre.extend(self.last_values(&v1).into_iter().map(|k| (u, k)));
                    self.stand.paid_v.insert(u, k + 1);
                }
                anchors.push((u, at, k));
                self.stand.paid_m.insert(u.slot, n);
                continue;
            }
            match anchor {
                Some((at, k)) => {
                    let (v1, v2): (Vec<usize>, Vec<usize>) = vk.iter().partition(|&&x| x <= k);
                    pre.extend(self.last_values(&v1).into_iter().map(|k| (u, k)));
                    anchors.push((u, at, k));
                    post.extend(self.last_values(&v2).into_iter().map(|k| (u, k)));
                }
                None => pre.extend(self.last_values(&vk).into_iter().map(|k| (u, k))),
            }
            let _ = upto;
            if object {
                let o = self.object_at(u.slot).expect("checked above");
                let (armature, boxed) = (o.kind == "ARMATURE", o.props.0.contains_key("bound_box"));
                if armature {
                    for k in (start..n).rev() {
                        let d = &self.stand.log[k].d;
                        if d.values && d.driven.is_none() && d.covers(u.slot) && d.v.object(u.slot).is_some() && !self.hidden(k, u.slot)? {
                            let d = &self.stand.log[k].d;
                            self.stand.posed.insert(u.slot, (d.v.clone(), d.frame));
                            break;
                        }
                    }
                }
                if boxed
                    && let Some(k) = (start..n).rev().find(|&k| {
                        let d = &self.stand.log[k].d;
                        d.covers(u.slot) && d.v.object(u.slot).is_some()
                    })
                {
                    boxes.push((u.slot, k, start));
                }
                self.stand.paid_m.remove(&u.slot);
            }
            self.stand.paid_v.remove(&u);
            self.stand.paid.insert(u, n);
        }
        // Objects whose channels a frame change writes, as they stood.
        let mut stood: HashMap<u32, Channels> = HashMap::new();
        let mut want: HashMap<usize, Vec<usize>> = HashMap::new();
        for (u, k) in pre.iter().chain(&post) {
            if u.kind == Some(Kind::Object)
                && let Some(o) = self.object_at(u.slot).filter(|o| o.props.0.contains_key("matrix_basis"))
            {
                stood.entry(u.slot).or_insert_with(|| channels(o));
            }
            want.entry(*k).or_default().extend(&versions[*k - first].by[u]);
        }
        for (k, slots) in want {
            self.eval(k, &[], &slots)?;
        }
        for &(u, k) in &pre {
            self.store(u, k, &versions[k - first])?;
        }
        let mut made_of: HashMap<u32, Channels> = HashMap::new();
        for (u, at, k) in anchors {
            match at {
                At::Matrices => {
                    let v = self.stand.log[k].d.v.clone();
                    let o = self.object_at(u.slot).expect("checked above");
                    let pi = o.parent.as_deref().and_then(|p| v.doc.index_of::<Object>(p));
                    let i = v.object(u.slot).expect("it wrote it");
                    let w = if self.stand.log[k].matrices_only() {
                        self.unanimated(k, u.slot, false)?
                    } else {
                        self.eval(k, &[i], &[])?;
                        rows(&self.stand.log[k].w[i])
                    };
                    self.eval(k, pi.as_slice(), &[])?;
                    let p = pi.map(|p| rows(&self.stand.log[k].w[p]));
                    made_of.insert(u.slot, self.store_matrices(u.slot, &w, p.as_ref()));
                    self.stand.mat.remove(&u.slot);
                }
                At::Texture => self.texture_space(u),
            }
        }
        for &(u, k) in &post {
            self.store(u, k, &versions[k - first])?;
        }
        // `matrix_basis` follows channels a frame change wrote, even where the world matrix stood.
        for (o, was) in stood {
            let r = self.object_at(o).expect("checked above");
            let now = channels(r);
            if now != *made_of.get(&o).unwrap_or(&was) {
                let b = wide(&narrow(&basis(r, &now)));
                self.settle_object(o).props.0.set("matrix_basis", b);
            }
        }
        for (o, k, start) in boxes {
            let r = self.save_box(o, k, start);
            self.note(r.map_err(|e| e.context(format!("the bound box of '{}'", self.object_at(o).map_or("", |o| &o.name)))));
            let r = self.object_at(o).expect("checked above");
            if r.props.0.contains_key("dimensions")
                && let Some(b) = stored_box(r)
            {
                let d = dimensions(&b, &narrow(&r.matrix_world));
                self.settle_object(o).props.0.set("dimensions", d);
            }
        }
        Ok(())
    }

    /// An object's record written by a frame change: not a change of the scene.
    pub(crate) fn settle_object(&mut self, o: u32) -> &mut Object {
        self.stand.settled.insert((Kind::Object, o));
        let i = self.slots[0].at(o).expect("an object of the scene");
        self.doc.record_mut(i)
    }

    fn store_matrices(&mut self, o: u32, w: &M, parent: Option<&M>) -> Channels {
        let r = self.settle_object(o);
        let c = channels(r);
        r.matrix_world = wide(w);
        let b = basis(r, &c);
        if r.props.0.contains_key("matrix_world") {
            r.props.0.set("matrix_world", wide(w));
        }
        if r.props.0.contains_key("matrix_basis") {
            r.props.0.set("matrix_basis", wide(&narrow(&b)));
        }
        if r.props.0.contains_key("matrix_local") {
            let l = match parent {
                None => *w,
                Some(_) if r.parent_type == "BONE" => {
                    let p = &r.matrix_parent_inverse;
                    std::array::from_fn(|i| (0..4).map(|k| p[4 * (i / 4) + k] * b[4 * k + i % 4]).sum::<f64>() as f32)
                }
                Some(p) => local(p, w),
            };
            r.props.0.set("matrix_local", wide(&l));
        }
        c
    }

    /// The values frame change `k` writes into a datablock.
    fn store(&mut self, u: Unit, k: usize, units: &Units) -> Result<()> {
        let v = self.stand.log[k].d.v.clone();
        let object = u.kind == Some(Kind::Object);
        let shown = object && self.stand.log[k].d.shown.contains(&u.slot);
        // An object its key hides on the frame gets its keyed values, not its drivers' results.
        let skip = if object && !shown && self.hidden(k, u.slot)? { Some(self.driven(&v)) } else { None };
        let only = self.stand.log[k].d.driven.clone();
        let Some(i) = self.unit_index(u) else { return Ok(()) };
        if let Some(kind) = u.kind {
            self.stand.settled.insert((kind, u.slot));
        }
        let slots = v.ev()?.anim().slots();
        let mut nodes: Vec<(&str, usize, f64)> = Vec::new();
        for &j in &units.by[&u] {
            let s = &slots[j];
            if only.is_some() || skip.is_some() {
                let p = (u, s.path.clone(), s.index);
                if only.as_ref().is_some_and(|d| !d.contains(&p)) || skip.as_ref().is_some_and(|d| d.contains(&p)) {
                    continue;
                }
            }
            let x = if shown && s.path == "hide_viewport" { 0.0 } else { self.stand.log[k].vals[j] };
            if u.kind == Some(Kind::Material) {
                nodes.push((&s.path, s.index, x));
            } else if let Some(c) = path::cell(&mut self.doc, u.kind, i, &s.path) {
                c.set(s.index, x);
            }
        }
        if !nodes.is_empty() {
            self.store_nodes(u.slot, &nodes);
        }
        Ok(())
    }

    /// A material's node inputs (`nodes["N"].inputs[i].default_value`) into its lit record.
    fn store_nodes(&mut self, m: u32, values: &[(&str, usize, f64)]) {
        let Some((rec, _)) = self.lit.get_mut(&m) else { return };
        let rec = Arc::make_mut(rec);
        for (p, item, x) in values {
            let input = p.strip_prefix("nodes[\"").and_then(|p| p.split_once("\"].inputs[")).and_then(|(n, r)| {
                let i: usize = r.strip_suffix("].default_value")?.parse().ok()?;
                let n = n.replace("\\\"", "\"").replace("\\\\", "\\");
                rec["tree"]["nodes"].as_array_mut()?.iter_mut().find(|x| x["name"] == n)?.get_mut("inputs")?.get_mut(i)?.get_mut("value")
            });
            let x = serde_json::Value::from(*x as f32 as f64);
            match input {
                Some(serde_json::Value::Array(a)) if *item < a.len() => a[*item] = x,
                Some(v) if !v.is_array() => *v = x,
                _ => {}
            }
        }
    }

    /// A curve's automatic texture space: its control points' box, one wider on each side.
    fn texture_space(&mut self, u: Unit) {
        let Some(i) = self.unit_index(u) else { return };
        let c = &self.doc.curves[i];
        let auto = c.props.0.get("use_auto_texspace").and_then(|v| v.as_bool()).unwrap_or(true);
        if !auto || !c.props.0.contains_key("texspace_location") {
            return;
        }
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        let mut any = false;
        for s in &c.splines {
            // Each point as wide as its radius.
            let points = s.points.iter().map(|p| ([p.co[0], p.co[1], p.co[2]], p.radius)).chain(s.bezier_points.iter().map(|p| (p.co, p.radius)));
            for (p, r) in points {
                any = true;
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k] as f32 - r as f32);
                    hi[k] = hi[k].max(p[k] as f32 + r as f32);
                }
            }
        }
        if !any {
            return;
        }
        let at: [f32; 3] = std::array::from_fn(|k| (lo[k] + hi[k]) * 0.5);
        let size: [f32; 3] = std::array::from_fn(|k| (hi[k] - lo[k]) * 0.5);
        self.stand.settled.insert((Kind::Curve, u.slot));
        let p = &mut self.doc.record_mut::<mkr_rig::scene::CurveData>(i).props.0;
        p.set("texspace_location", at);
        p.set("texspace_size", size);
    }

    /// The saved bound box of an object covered last by frame change `k`.
    fn save_box(&mut self, o: u32, k: usize, start: usize) -> Result<()> {
        let r = self.object_at(o).expect("an object of the scene");
        if !r.in_scene {
            return Ok(());
        }
        let b = match r.kind.as_str() {
            "CURVE" => {
                let (v, f) = (self.stand.log[k].d.v.clone(), self.stand.log[k].d.frame);
                let b = curve_box(&v, o, f)?;
                self.stand.dropped.remove(&o);
                Some(b)
            }
            "ARMATURE" => {
                let (v, f) = (self.stand.log[k].d.v.clone(), self.stand.log[k].d.frame);
                Some(self.armature_box(&v, o, f)?)
            }
            "MESH" => {
                // A frame change of matrices alone does not animate shape keys again.
                let mut at = None;
                for j in (start..=k).rev() {
                    let d = &self.stand.log[j].d;
                    if d.covers(o) && d.v.object(o).is_some() && ((d.values && d.driven.is_none()) || !self.keys_moved(j, o)?) {
                        at = Some(j);
                        break;
                    }
                }
                match at {
                    Some(j) => {
                        let (v, f) = (self.stand.log[j].d.v.clone(), self.stand.log[j].d.frame);
                        self.mesh_box(&v, o, f)?
                    }
                    None => None,
                }
            }
            _ => None,
        };
        if let Some(b) = b {
            self.settle_object(o).props.0.set("bound_box", &b.as_flattened()[..]);
        }
        Ok(())
    }

    /// Whether a mesh deforms by its shape keys alone and frame change `k` evaluates one of their values other than
    /// the stored one.
    fn keys_moved(&mut self, k: usize, o: u32) -> Result<bool> {
        let r = self.object_at(o).expect("an object of the scene");
        if r.kind != "MESH" || deformed(r) {
            return Ok(false);
        }
        let Some(key) = r.data.as_deref().and_then(|d| self.doc.mesh(d).ok()).and_then(|m| m.shape_keys.as_deref()).and_then(|k| self.find::<ShapeKeys>(k)) else {
            return Ok(false);
        };
        let units = self.stand.log[k].d.v.units()?.clone();
        let Some(blocks) = units.blocks.get(&key.slot) else { return Ok(false) };
        let want: Vec<usize> = blocks.iter().map(|b| b.1).collect();
        self.eval(k, &[], &want)?;
        let t = &self.stand.log[k];
        Ok(self[key].blocks.iter().any(|b| blocks.iter().any(|(n, j)| *n == b.name && b.value as f32 != t.vals[*j] as f32)))
    }

    /// A mesh object's box on a frame: a made mesh's its vertices'; a deformed one's is owed to the save (or to a
    /// read of its bounds); any other keeps the one it has.
    fn mesh_box(&mut self, v: &Arc<Version>, o: u32, frame: f64) -> Result<Option<[[f32; 3]; 8]>> {
        let r = self.object_at(o).expect("an object of the scene");
        let Some(m) = r.data.as_deref().and_then(|d| self.find::<mkr_rig::scene::Mesh>(d)) else { return Ok(None) };
        if deformed(r) || self[m].shape_keys.is_some() {
            if self.meshes.has(m.slot) {
                if self.as_merged(o) && !self.meshes.boxless.contains(&o) {
                    self.stand.boxes.remove(&o);
                } else {
                    self.stand.boxes.insert(o, (frame, v.clone()));
                }
            }
            return Ok(None);
        }
        if self.meshes.boxless.contains(&o) && self.meshes.has(m.slot) {
            return Ok(Some(box_corners(&self.meshes.get(m.slot)?.positions)));
        }
        Ok(self.meshes.made_here(m.slot).map(|d| box_corners(&d.positions)))
    }

    /// An armature object's box: its visible pose bones' heads and tails taken to world space, the corners of their box
    /// carried back.
    fn armature_box(&mut self, v: &Arc<Version>, o: u32, frame: f64) -> Result<[[f32; 3]; 8]> {
        let i = v.object(o).ok_or_else(|| anyhow!("an armature its version does not hold"))?;
        let ob = &v.doc.objects[i];
        let arm = v.doc.armature(ob.data.as_deref().unwrap_or(""))?;
        let mut member: HashMap<&str, bool> = HashMap::new();
        for c in &arm.collections {
            for b in &c.bones {
                *member.entry(b).or_default() |= c.is_visible_effectively;
            }
        }
        let ev = v.ev()?;
        let scope = Scope { armatures: vec![ob.name.clone()], objects: vec![ob.name.clone()], ..Scope::default() };
        let (mut st, mut fr) = (ev.state(), ev.new_frame());
        ev.eval_cut(&ev.cut(&scope)?, &mut st, frame, &mut fr)?;
        let at = ev.layout().armatures.iter().position(|&a| a == i).ok_or_else(|| anyhow!("'{}' is not evaluated", ob.name))?;
        let w = rows(&fr.matrix_world[i]);
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        let mut any = false;
        for (b, m) in arm.bones.iter().zip(&fr.bones[at]) {
            if b.hide || !member.get(b.name.as_str()).copied().unwrap_or(true) {
                continue;
            }
            any = true;
            let m = rows(m);
            let head = [m[3], m[7], m[11]];
            let l = b.length as f32;
            let tail = [head[0] + m[1] * l, head[1] + m[5] * l, head[2] + m[9] * l];
            for p in [head, tail] {
                let q = point(&w, p);
                for k in 0..3 {
                    lo[k] = lo[k].min(q[k]);
                    hi[k] = hi[k].max(q[k]);
                }
            }
        }
        if !any {
            return Ok([[0.0; 3]; 8]);
        }
        let inv = unmat(&rob::inverse_f32(&mat(&w)));
        Ok(corners(point(&inv, lo), point(&inv, hi)))
    }

    /// Blender's box for the deformed meshes, evaluated once.
    pub(crate) fn pay_boxes(&mut self) -> Result<()> {
        let mut owed: Vec<_> = std::mem::take(&mut self.stand.boxes).into_iter().collect();
        // Merged without a box and not evaluated since: its box where the scene stands.
        let bare: Vec<u32> = self.meshes.boxless.iter().copied().filter(|&o| {
            let r = self.object_at(o).filter(|r| r.in_scene && r.data.as_deref().and_then(|d| self.find::<mkr_rig::scene::Mesh>(d)).is_some_and(|m| self.meshes.has(m.slot)));
            r.and_then(stored_box).is_some_and(|b| b.as_flattened().iter().all(|&x| x == 0.0)) && owed.iter().all(|x| x.0 != o)
        }).collect();
        if !bare.is_empty() {
            let (f, v) = (self.doc.scene.frame_current as f64, self.pin());
            owed.extend(bare.into_iter().map(|o| (o, (f, v.clone()))));
        }
        owed.sort_by_key(|x| x.0);
        // most stand in one version on one frame: it is evaluated once for them all
        let mut last: Option<(Arc<Version>, f64, Frame)> = None;
        for (o, (frame, v)) in owed {
            if self.object_at(o).is_none() {
                continue;
            }
            if !last.as_ref().is_some_and(|l| Arc::ptr_eq(&l.0, &v) && l.1 == frame) {
                let made = v.ev().and_then(|ev| {
                    let mut fr = ev.new_frame();
                    ev.eval_with(&mut ev.state(), frame, &mut fr)?;
                    Ok(fr)
                });
                match made {
                    Ok(fr) => last = Some((v.clone(), frame, fr)),
                    Err(e) => {
                        self.stand.failed.push(format!("{e:#}"));
                        continue;
                    }
                }
            }
            match self.skinned_by(&v, o, &[frame], last.as_ref().map(|l| &l.2)) {
                Ok(p) => {
                    let b = box_corners(&p[0]);
                    let w = narrow(&self.object_at(o).expect("checked above").matrix_world);
                    let r = self.settle_object(o);
                    r.props.0.set("bound_box", &b.as_flattened()[..]);
                    if r.props.0.contains_key("dimensions") {
                        r.props.0.set("dimensions", dimensions(&b, &w));
                    }
                }
                Err(e) => self.stand.failed.push(format!("{e:#}")),
            }
        }
        // A curve that lost a modifier since: the box of its stored points, each as wide as its radius.
        for o in std::mem::take(&mut self.stand.dropped) {
            let Some(r) = self.object_at(o) else { continue };
            let Ok(c) = self.doc.curve(r.data.as_deref().unwrap_or("")) else { continue };
            let mut p: Vec<[f32; 3]> = Vec::new();
            for s in &c.splines {
                let wide = |c: [f64; 3], r: f64| [c.map(|x| x as f32 - r as f32), c.map(|x| x as f32 + r as f32)];
                p.extend(s.points.iter().flat_map(|q| wide([q.co[0], q.co[1], q.co[2]], q.radius)));
                for q in &s.bezier_points {
                    p.extend(wide(q.co, q.radius));
                    p.extend([q.handle_left, q.handle_right].map(|h| h.map(|x| x as f32)));
                }
            }
            if !p.is_empty() {
                let b = box_corners(&p);
                let d = dimensions(&b, &narrow(&r.matrix_world));
                let r = self.settle_object(o);
                r.props.0.set("bound_box", &b.as_flattened()[..]);
                if r.props.0.contains_key("dimensions") {
                    r.props.0.set("dimensions", d);
                }
            }
        }
        Ok(())
    }

    /// `matrix_local` as the file has it: from the stored matrices as they are now.
    pub(crate) fn save_locals(&mut self) -> Result<()> {
        for i in 0..self.doc.objects.len() {
            let r = &self.doc.objects[i];
            if !r.props.0.contains_key("matrix_local") {
                continue;
            }
            let w = narrow(&r.matrix_world);
            let l = match r.parent.as_deref().map(|p| self.doc.object(p)).transpose()? {
                None => w,
                Some(p) if r.parent_type == "OBJECT" => local(&narrow(&p.matrix_world), &w),
                Some(p) if r.parent_type == "BONE" => {
                    let o = self.find::<Object>(&p.name).expect("found above").slot;
                    let Some((v, frame)) = self.stand.posed.get(&o) else { continue };
                    let ev = v.ev()?;
                    let i = v.object(o).ok_or_else(|| anyhow!("an armature its version does not hold"))?;
                    let scope = Scope { bones: vec![(v.doc.objects[i].name.clone(), r.parent_bone.clone())], ..Scope::default() };
                    let (mut st, mut fr) = (ev.state(), ev.new_frame());
                    ev.eval_cut(&ev.cut(&scope)?, &mut st, *frame, &mut fr)?;
                    let at = ev.layout().armatures.iter().position(|&a| a == i).ok_or_else(|| anyhow!("'{}' is not evaluated", p.name))?;
                    let arm = v.doc.armature(v.doc.objects[i].data.as_deref().unwrap_or(""))?;
                    let b = arm.bones.iter().position(|b| b.name == r.parent_bone).ok_or_else(|| anyhow!("no bone '{}'", r.parent_bone))?;
                    let bone = &arm.bones[b];
                    let parent = rob::parent_matrix_f32(&rob::Parent::Bone {
                        armature: mkr_rig::math::mat4_rows(&p.matrix_world),
                        bone: rob::BoneParent {
                            matrix: mkr_rig::math::mat4_rows(&wide(&rows(&fr.bones[at][b]))),
                            length: bone.length,
                            use_relative_parent: bone.use_relative_parent,
                            matrix_local: mkr_rig::math::mat4_rows(&bone.matrix_local),
                        },
                    });
                    unmat(&rob::mul_f32(&rob::inverse_f32(&parent), &mat(&w)))
                }
                Some(_) => continue,
            };
            let l: mkr_rig::scene::Val = wide(&l).into();
            if r.props.0.get("matrix_local") != Some(&l) {
                let slot = self.slots[0].of[i];
                self.settle_object(slot).props.0.insert("matrix_local", l);
            }
        }
        Ok(())
    }

    /// The datablock a path of an object goes through to (`data.`, `data.shape_keys.`), and the path from there.
    pub(crate) fn through(&self, kind: Option<Kind>, i: Option<usize>, p: &str) -> (Option<Kind>, Option<usize>, String) {
        let stay = (kind, i, p.to_string());
        let (Some(Kind::Object), Some(o), Some(rest)) = (kind, i, p.strip_prefix("data.")) else { return stay };
        let Some(u) = self.data(self.id_at(o)).and_then(|d| self.unit(d)) else { return stay };
        let at = self.unit_index(u);
        let Some(rest) = rest.strip_prefix("shape_keys.") else { return (u.kind, at, rest.into()) };
        let name = match (u.kind, at) {
            (Some(Kind::Mesh), Some(i)) => self.doc.meshes[i].shape_keys.as_deref(),
            (Some(Kind::Curve), Some(i)) => self.doc.curves[i].shape_keys.as_deref(),
            _ => None,
        };
        (Some(Kind::ShapeKeys), name.and_then(|n| self.doc.index_of::<ShapeKeys>(n)), rest.into())
    }

    /// The angles of the cameras written since the scene was read: Blender derives them from lens and sensor.
    pub(crate) fn save_angles(&mut self) {
        for i in 0..self.doc.cameras.len() {
            let slot = self.slots[Kind::Camera as usize].of[i];
            if self.written[Kind::Camera as usize][slot as usize] == 0 && !self.stand.settled.contains(&(Kind::Camera, slot)) {
                continue;
            }
            let p = &self.doc.cameras[i].props.0;
            let n = |k: &str| p.get(k).and_then(|v| v.as_f64()).map(|v| v as f32);
            let (Some(l), Some(w), Some(h)) = (n("lens"), n("sensor_width"), n("sensor_height")) else { continue };
            let angle = |s: f32| 2.0 * ((s * 0.5) / l).atan();
            let (x, y) = (angle(w), angle(h));
            let a = if p.get("sensor_fit").and_then(|v| v.as_str()) == Some("VERTICAL") { y } else { x };
            let new = [("angle_x", x), ("angle_y", y), ("angle", a)];
            if new.iter().any(|&(k, v)| n(k).is_some_and(|old| old != v)) {
                let p = &mut self.doc.record_mut::<mkr_rig::scene::Camera>(i).props.0;
                new.into_iter().for_each(|(k, v)| p.set(k, v));
            }
        }
    }

    /// Whether a curve or a driver of record `i`'s own animation writes its property `path`.
    fn is_animated(&self, kind: Option<Kind>, i: usize, path: &str) -> bool {
        let unit = Unit { kind, slot: kind.map_or(0, |k| self.slots[k as usize].of[i]) };
        let path = path.strip_suffix(']').and_then(|p| p.rsplit_once('[')).filter(|p| p.1.bytes().all(|b| b.is_ascii_digit())).map_or(path, |p| p.0);
        self.doc.anim.iter().filter(|a| a.owner.embedded.is_none() && is_unit_of(&self.doc, &self.slots, &a.owner, unit)).any(|a| {
            let is = |c: &usize| self.doc.fcurves[*c].data_path == path;
            let mut on = a.drivers.iter().any(|d| is(&d.fcurve)) || a.action.as_deref().and_then(|n| self.doc.action(n).ok()).is_some_and(|x| x.fcurves.iter().any(is));
            for t in &a.nla_tracks {
                crate::graph::each_strip(&t.strips, &mut |s| {
                    on |= s.action.as_deref().and_then(|n| self.doc.action(n).ok()).is_some_and(|x| x.fcurves.iter().any(is));
                });
            }
            on
        })
    }

    /// Each driver variable's value as saved: what its path resolves to in the stored values.
    pub(crate) fn save_variables(&mut self) {
        self.read_variables(None);
    }
    /// Those values: every one, or for the evaluator (`since` its last version) those it takes as they are stored (no
    /// curve or driver writes the property) whose datablock or driver was written since.
    fn read_variables(&mut self, since: Option<u64>) {
        for a in 0..self.doc.anim.len() {
            for d in 0..self.doc.anim[a].drivers.len() {
                for v in 0..self.doc.anim[a].drivers[d].variables.len() {
                    let var = &self.doc.anim[a].drivers[d].variables[v];
                    if var.kind != "SINGLE_PROP" {
                        continue;
                    }
                    let Some(t) = var.targets.first() else { continue };
                    let Some(id) = &t.id else { continue };
                    let (kind, i) = if id.id_type == "SCENE" {
                        (None, (id.name == self.doc.scene.name).then_some(0))
                    } else {
                        let k = crate::ids::kind_of_id_type(&id.id_type);
                        // (A material's own values have no unit: its animation is its node tree's.)
                        let u = k.filter(|&k| k != Kind::Material).and_then(|k| unit_named(&self.doc, &self.slots, k, &id.name));
                        (k, u.and_then(|u| self.unit_index(u)))
                    };
                    let old = t.value.clone();
                    let (kind, i, p) = self.through(kind, i, &t.data_path);
                    if let (Some(since), Some(i)) = (since, i) {
                        let written = match kind {
                            Some(k) => self.written[k as usize][self.slots[k as usize].of[i] as usize],
                            None => self.scene_written,
                        };
                        if written.max(self.anim_written[a]) <= since || self.is_animated(kind, i, &p) {
                            continue;
                        }
                    }
                    let Some(x) = i.and_then(|i| path::cell(&mut self.doc, kind, i, &p)?.get(0)) else { continue };
                    if old.as_ref().and_then(|v| v.as_f64()) != Some(x) {
                        Arc::make_mut(&mut self.doc.anim[a]).drivers[d].variables[v].targets[0].value = Some(x.into());
                    }
                }
            }
        }
    }
}

/// Whether an object's modifiers move its vertices.
pub(crate) fn deformed(o: &Object) -> bool {
    o.modifiers.iter().any(|m| m.kind == "ARMATURE" || m.kind == "MESH_CACHE")
}

/// `m · p` in 32 bits, as Blender sums it.
fn point(m: &M, p: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|i| ((p[0] * m[4 * i] + p[1] * m[4 * i + 1]) + m[4 * i + 2] * p[2]) + m[4 * i + 3])
}

/// Blender's corner order.
pub(crate) fn corners(a: [f32; 3], b: [f32; 3]) -> [[f32; 3]; 8] {
    let (x, y, z) = ([a[0], b[0]], [a[1], b[1]], [a[2], b[2]]);
    [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0], [1, 0, 0], [1, 0, 1], [1, 1, 1], [1, 1, 0]].map(|[i, j, k]| [x[i], y[j], z[k]])
}

/// A curve object's box on a frame: its bevel's mesh's.
pub(crate) fn curve_box(v: &Version, o: u32, frame: f64) -> Result<[[f32; 3]; 8]> {
    let i = v.object(o).ok_or_else(|| anyhow!("a curve its version does not hold"))?;
    let ob = &v.doc.objects[i];
    let cu = v.doc.curve(ob.data.as_deref().ok_or_else(|| anyhow!("'{}' has no data", ob.name))?)?;
    let tube = mkr_rig::curvemesh::Tube::new(cu)?;
    let ev = v.ev()?;
    let at = ev.layout().curves.iter().position(|&c| c == i).ok_or_else(|| anyhow!("'{}' is not a curve of the evaluator", ob.name))?;
    let owner = mkr_rig::scene::Owner { collection: "curves".into(), name: cu.name.clone(), embedded: None };
    let (mut st, mut fr) = (ev.state(), ev.new_frame());
    ev.eval_with(&mut st, frame, &mut fr)?;
    let depth = match ev.anim().slot(&owner, "bevel_depth", 0) {
        Some(s) => fr.slots[s],
        None => mkr_rig::scene::Generic::f64(cu, "bevel_depth")?,
    };
    let end = ev.anim().slot(&owner, "bevel_factor_end", 0);
    anyhow::ensure!(end.is_none() || tube.can_end().is_some(), "'{}': an animated bevel_factor_end on a cyclic spline", ob.name);
    let n = tube.max_vertices();
    let (mut work, mut p, mut nm, mut t) = (tube.work(), vec![[0f32; 3]; n], vec![[0f32; 3]; n], vec![[0u32; 3]; tube.max_triangles()]);
    if let Some(s) = end {
        work.set_end(fr.slots[s]);
    }
    let shape = tube.eval(&fr.curves[at], depth, &mut work, &mut p, &mut nm, &mut t)?;
    anyhow::ensure!(shape.vertices > 0, "'{}' on frame {frame}: its mesh is empty", ob.name);
    Ok(box_corners(&p[..shape.vertices]))
}

/// An object's `matrix_basis` from its channels' items in a row: location, its mode's rotation, scale.
pub(crate) fn basis_of(o: &Object, x: &[f64]) -> mk_base::xf::Matrix4 {
    let n = x.len();
    let mut rotation = [0.0; 4];
    rotation[..n - 6].copy_from_slice(&x[3..n - 3]);
    let c = Channels { location: [x[0], x[1], x[2]], rotation, scale: [x[n - 3], x[n - 2], x[n - 1]] };
    crate::scene::matrix(&basis(o, &c))
}
