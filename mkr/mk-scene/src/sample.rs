//! The scene evaluated on frames ([`Scene::sample`]), and where it stands: world matrices, placing, bounds, a point in
//! the picture.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use anyhow::{Result, anyhow, bail, ensure};
use mk_base::xf::{Matrix, Matrix4};
use mkr_rig::eval::Scope;
use mkr_rig::math::{DMat4, DVec3, mat4_rows, quat_wxyz, rows_mat4, wxyz};
use mkr_rig::object as rob;
use mkr_rig::scene::{Generic, Owner, Val};

use crate::ids::{Data, ObjectId, Unit};
use crate::kept::{self, Column};
use crate::mesh::box_corners;
use crate::path::quote;
use crate::scene::{Scene, flat, matrix, rotation_path};
use crate::stand::{Reach, curve_box, deformed};

/// What a walk reads on every frame. Build it, then ask once ([`Scene::sample`]). Asking twice merges.
#[derive(Debug, Clone, Default)]
pub struct Request {
    world: Vec<ObjectId>,
    basis: Vec<ObjectId>,
    meshes: Vec<ObjectId>,
    bones: Vec<BoneRequest>,
    shapes: Vec<(ObjectId, Option<Vec<String>>)>,
    hidden: Vec<ObjectId>,
    props: Vec<(ObjectId, String)>,
}
#[derive(Debug, Clone)]
struct BoneRequest {
    arm: ObjectId,
    /// `None`: every bone.
    names: Option<Vec<String>>,
    matrix: bool,
    head: bool,
    tail: bool,
}

fn once<T: PartialEq>(v: &mut Vec<T>, x: T) {
    if !v.contains(&x) {
        v.push(x);
    }
}

impl Request {
    pub fn new() -> Request {
        Request::default()
    }
    /// An object's `matrix_world`.
    pub fn world(&mut self, ob: ObjectId) -> &mut Self {
        once(&mut self.world, ob);
        self
    }
    /// An object's own channels as a matrix: no parent, no constraint.
    pub fn basis(&mut self, ob: ObjectId) -> &mut Self {
        once(&mut self.basis, ob);
        self
    }
    /// A mesh object's evaluated vertices, in its own space.
    pub fn mesh(&mut self, ob: ObjectId) -> &mut Self {
        once(&mut self.meshes, ob);
        self
    }
    /// Named pose bones of an armature object, in armature space: their matrices, heads, tails.
    pub fn bones<S: AsRef<str>>(&mut self, arm: ObjectId, names: &[S], matrix: bool, head: bool, tail: bool) -> &mut Self {
        let e = self.bone_request(arm, matrix, head, tail);
        if let Some(have) = &mut e.names {
            let mut set: HashSet<String> = have.iter().cloned().collect();
            have.extend(names.iter().map(|n| n.as_ref().to_string()).filter(|n| set.insert(n.clone())));
        }
        self
    }
    /// Every pose bone, in the armature's order.
    pub fn all_bones(&mut self, arm: ObjectId, matrix: bool, head: bool, tail: bool) -> &mut Self {
        self.bone_request(arm, matrix, head, tail).names = None;
        self
    }
    fn bone_request(&mut self, arm: ObjectId, matrix: bool, head: bool, tail: bool) -> &mut BoneRequest {
        let i = self.bones.iter().position(|b| b.arm == arm).unwrap_or_else(|| {
            self.bones.push(BoneRequest { arm, names: Some(Vec::new()), matrix: false, head: false, tail: false });
            self.bones.len() - 1
        });
        let e = &mut self.bones[i];
        e.matrix |= matrix;
        e.head |= head;
        e.tail |= tail;
        e
    }
    /// Values of a mesh object's shape keys (`None`: every block, the reference first).
    pub fn shapes(&mut self, ob: ObjectId, names: Option<&[&str]>) -> &mut Self {
        let i = self.shapes.iter().position(|s| s.0 == ob).unwrap_or_else(|| {
            self.shapes.push((ob, Some(Vec::new())));
            self.shapes.len() - 1
        });
        match (names, &mut self.shapes[i].1) {
            (Some(n), Some(have)) => n.iter().for_each(|n| once(have, n.to_string())),
            (None, all) => *all = None,
            _ => {}
        }
        self
    }
    /// An object's `hide_render`.
    pub fn hidden(&mut self, ob: ObjectId) -> &mut Self {
        once(&mut self.hidden, ob);
        self
    }
    /// An object's custom property.
    pub fn prop(&mut self, ob: ObjectId, name: &str) -> &mut Self {
        once(&mut self.props, (ob, name.to_string()));
        self
    }
    /// Every object it reads.
    pub fn objects(&self) -> Vec<ObjectId> {
        let mut seen = HashSet::new();
        self.world.iter().chain(&self.basis).chain(&self.meshes).copied()
            .chain(self.bones.iter().map(|b| b.arm))
            .chain(self.shapes.iter().map(|s| s.0))
            .chain(self.hidden.iter().copied())
            .chain(self.props.iter().map(|p| p.0))
            .filter(|o| seen.insert(*o))
            .collect()
    }
    pub fn is_empty(&self) -> bool {
        self.objects().is_empty()
    }
}

/// An armature's sampled bones: `names` B, each array `[F * B]`, frame after frame.
#[derive(Debug, Clone, Default)]
pub struct Bones {
    pub names: Vec<String>,
    /// Armature space; empty when not asked, as `head` and `tail`.
    pub matrix: Arc<Vec<Matrix4>>,
    pub head: Vec<[f32; 3]>,
    pub tail: Vec<[f32; 3]>,
}
impl Bones {
    /// The column of a bone.
    pub fn index(&self, name: &str) -> Result<usize> {
        self.names.iter().position(|n| n == name)
            .ok_or_else(|| anyhow!("bone '{name}' was not sampled (asked: {} bones)", self.names.len()))
    }
    /// Frame `f`'s bones.
    pub fn frame(&self, f: usize) -> &[Matrix4] {
        &self.matrix[f * self.names.len()..][..self.names.len()]
    }
}

/// An object's sampled shape keys: `value` `[F * K]`.
#[derive(Debug, Clone, Default)]
pub struct Shapes {
    pub names: Vec<String>,
    pub value: Vec<f32>,
}
impl Shapes {
    pub fn index(&self, name: &str) -> Result<usize> {
        self.names.iter().position(|n| n == name).ok_or_else(|| anyhow!("shape key '{name}' was not sampled"))
    }
}

/// What [`Scene::sample`] read, a row a frame in the order asked. Reading what was not asked is an `Err` naming it.
#[derive(Debug, Clone, Default)]
pub struct Sample {
    pub frames: Vec<f64>,
    world: HashMap<ObjectId, Arc<Vec<Matrix4>>>,
    basis: HashMap<ObjectId, Vec<Matrix4>>,
    meshes: HashMap<ObjectId, Vec<Vec<[f32; 3]>>>,
    bones: HashMap<ObjectId, Bones>,
    shapes: HashMap<ObjectId, Shapes>,
    hidden: HashMap<ObjectId, Vec<bool>>,
    props: HashMap<(ObjectId, String), Vec<f64>>,
}
fn asked<'a, K: std::hash::Hash + Eq + std::fmt::Debug, V>(m: &'a HashMap<K, V>, k: &K, what: &str) -> Result<&'a V> {
    m.get(k).ok_or_else(|| anyhow!("sample: {what} of {k:?} was not requested"))
}
impl Sample {
    pub fn matrix_world(&self, ob: ObjectId) -> Result<&[Matrix4]> {
        Ok(asked(&self.world, &ob, "matrix_world")?)
    }
    pub fn matrix_basis(&self, ob: ObjectId) -> Result<&[Matrix4]> {
        Ok(asked(&self.basis, &ob, "matrix_basis")?)
    }
    /// The vertices of each frame.
    pub fn mesh(&self, ob: ObjectId) -> Result<&[Vec<[f32; 3]>]> {
        Ok(asked(&self.meshes, &ob, "mesh")?)
    }
    pub fn bones(&self, arm: ObjectId) -> Result<&Bones> {
        asked(&self.bones, &arm, "bones")
    }
    pub fn shapes(&self, ob: ObjectId) -> Result<&Shapes> {
        asked(&self.shapes, &ob, "shapes")
    }
    pub fn hide_render(&self, ob: ObjectId) -> Result<&[bool]> {
        Ok(asked(&self.hidden, &ob, "hide_render")?)
    }
    pub fn prop(&self, ob: ObjectId, name: &str) -> Result<&[f64]> {
        Ok(asked(&self.props, &(ob, name.to_string()), "prop")?)
    }
    /// The rows of these frames (indices, any order, repeats allowed): several walks asked at once each take theirs.
    pub fn take(&self, rows: &[usize]) -> Sample {
        fn pick<T: Clone>(v: &[T], rows: &[usize], n: usize) -> Vec<T> {
            if v.is_empty() { vec![] } else { rows.iter().flat_map(|&r| v[r * n..][..n].iter().cloned()).collect() }
        }
        fn each<K: Clone + Eq + std::hash::Hash, T: Clone>(m: &HashMap<K, Vec<T>>, rows: &[usize]) -> HashMap<K, Vec<T>> {
            m.iter().map(|(k, v)| (k.clone(), pick(v, rows, 1))).collect()
        }
        Sample {
            frames: pick(&self.frames, rows, 1),
            world: self.world.iter().map(|(k, v)| (*k, Arc::new(pick(v, rows, 1)))).collect(),
            basis: each(&self.basis, rows),
            meshes: each(&self.meshes, rows),
            hidden: each(&self.hidden, rows),
            props: each(&self.props, rows),
            bones: self.bones.iter().map(|(k, b)| {
                let n = b.names.len();
                (*k, Bones { names: b.names.clone(), matrix: Arc::new(pick(&b.matrix, rows, n)), head: pick(&b.head, rows, n), tail: pick(&b.tail, rows, n) })
            }).collect(),
            shapes: self.shapes.iter().map(|(k, s)| {
                (*k, Shapes { names: s.names.clone(), value: pick(&s.value, rows, s.names.len()) })
            }).collect(),
        }
    }
}

/// Where the scene stands after a [`Scene::sample`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum Then {
    /// On the frame it stood on before.
    #[default]
    Back,
    /// As the walk left it on its last frame, with no frame change after: the objects outside it keep the values of
    /// their last evaluation.
    Last,
    /// On this frame.
    At(i32),
}

/// Rows of `width` a frame, written by the frames' threads.
struct Out<T>(*mut T, usize);
// SAFETY: each frame writes its own row (`row`), and the buffer outlives the walk.
unsafe impl<T: Send> Sync for Out<T> {}
impl<T> Out<T> {
    /// SAFETY: one caller a frame.
    #[allow(clippy::mut_from_ref)]
    unsafe fn row(&self, f: usize) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(f * self.1), self.1) }
    }
}
fn out<T>(v: &mut [T], width: usize) -> Out<T> {
    Out(v.as_mut_ptr(), width)
}

/// A value of each frame: an animated property's slot, else what is stored.
#[derive(Clone, Copy)]
enum From {
    Slot(usize),
    Stored(f64),
}

impl Scene {
    /// Evaluates the scene on every frame of `frames` (any order, repeats allowed, between two frames too) and reads
    /// what `req` asks. Only what that depends on is evaluated; values are those of the whole scene on that frame.
    pub fn sample(&mut self, req: &Request, frames: &[f64], then: Then) -> Result<Sample> {
        self.sample_as(req, frames, then, true)
    }
    /// [`Scene::sample`]; `scoped`: the walk hid what it does not read, as Blender's scoped walks do (it is deselected).
    pub fn sample_as(&mut self, req: &Request, frames: &[f64], then: Then, scoped: bool) -> Result<Sample> {
        // The view layer is updated where the scene stands first, so an object the walk leaves out keeps that.
        self.update()?;
        let got = self.read_at(req, frames)?;
        self.stand_walked(req, frames, then, scoped)?;
        Ok(got)
    }
    /// Leaves the scene as [`Scene::sample`] of `req` on `frame` with [`Then::Last`] does, for a walk nobody reads.
    pub fn stand_after(&mut self, req: &Request, frame: f64) -> Result<()> {
        for o in req.objects() {
            self.check(o)?;
        }
        self.update()?;
        self.stand_walked(req, &[frame], Then::Last, true)
    }
    /// Where the scene stands after a walk over `frames`.
    fn stand_walked(&mut self, req: &Request, frames: &[f64], then: Then, scoped: bool) -> Result<()> {
        let stood = self.doc.scene.frame_current;
        let mut keep = HashSet::new();
        if !frames.is_empty() && (scoped || then == Then::Last) {
            keep = self.depends(req.objects().into_iter().map(|o| o.slot));
        }
        if scoped && !frames.is_empty() {
            self.deselect(&keep);
        }
        let walk = (!frames.is_empty()).then_some(frames);
        match (then, frames.last()) {
            (Then::Last, None) => {}
            (Then::Last, Some(&f)) => {
                self.stand_on(f as i32);
                self.owe(f as i32 as f64, Reach::Exit(keep), walk, None)?;
            }
            (then, last) => {
                let to = if let Then::At(f) = then { f } else { stood };
                self.stand_on(to);
                let put = scoped && last == Some(&(to as f64));
                self.owe(to as f64, Reach::Whole, walk, put.then_some(&keep))?;
            }
        }
        Ok(())
    }

    fn deselect(&mut self, keep: &HashSet<u32>) {
        for s in std::mem::take(&mut self.selected) {
            let Some(i) = self.slots[0].at(s) else { continue };
            let o = &self.doc.objects[i];
            if o.props.0.get("select").and_then(Val::as_bool) != Some(true) {
                continue;
            }
            if keep.contains(&s) || o.hide_viewport {
                self.selected.push(s);
            } else {
                self.settle_object(s).props.0.set("select", false);
            }
        }
    }

    /// What `req` asks on `frames`, no frame change after it.
    pub fn read_at(&mut self, req: &Request, frames: &[f64]) -> Result<Sample> {
        let mut got = Sample { frames: frames.to_vec(), ..Sample::default() };
        let n = frames.len();
        for o in req.objects() {
            self.check(o)?;
        }
        let v = self.pin();
        let ev = v.ev()?;
        let doc = &v.doc;
        let at = |o: ObjectId| v.object(o.slot).ok_or_else(|| anyhow!("sample: no such object"));
        let store = ev.anim();
        let from = |owner: &Owner, path: &str, index: usize, stored: f64| {
            store.slot(owner, path, index).map_or(From::Stored(stored), From::Slot)
        };
        let own = |collection: &str, name: &str| Owner { collection: collection.into(), name: name.into(), embedded: None };
        let mut scope = Scope::default();

        let world: Vec<usize> = req.world.iter().map(|&o| at(o)).collect::<Result<_>>()?;

        struct Arm {
            at: usize,
            bones: Arc<[usize]>,
            length: Vec<f32>,
        }
        let mut arms = Vec::new();
        for b in &req.bones {
            let i = at(b.arm)?;
            let o = &doc.objects[i];
            let arm = doc.armature(o.data.as_deref().filter(|_| o.kind == "ARMATURE").ok_or_else(|| anyhow!("sample: '{}' is not an armature object", o.name))?)?;
            let bones: Vec<usize> = match &b.names {
                None => (0..arm.bones.len()).collect(),
                Some(names) => {
                    let by: HashMap<&str, usize> = arm.bones.iter().enumerate().map(|(i, b)| (b.name.as_str(), i)).collect();
                    let bad: Vec<&String> = names.iter().filter(|n| !by.contains_key(n.as_str())).collect();
                    ensure!(bad.is_empty(), "sample: armature '{}' has no bones {bad:?}", o.name);
                    names.iter().map(|n| by[n.as_str()]).collect()
                }
            };
            let layout = ev.layout().armatures.iter().position(|&x| x == i).ok_or_else(|| anyhow!("sample: '{}' is not an armature of the scene", o.name))?;
            arms.push(Arm { at: layout, length: bones.iter().map(|&b| arm.bones[b].length as f32).collect(), bones: bones.into() });
        }

        // Every value read off the property store, and where it goes.
        let mut values: Vec<Vec<From>> = Vec::new();
        for (o, names) in &req.shapes {
            let ob = &doc.objects[at(*o)?];
            let key = ob.data.as_deref().filter(|_| ob.kind == "MESH").and_then(|d| doc.mesh(d).ok()).and_then(|m| m.shape_keys.as_deref())
                .ok_or_else(|| anyhow!("sample: object '{}' has no shape keys", ob.name))?;
            let key = doc.shape_keys_named(key)?;
            let owner = own("shape_keys", &key.name);
            let blocks: Vec<&mkr_rig::scene::KeyBlock> = match names {
                None => key.blocks.iter().collect(),
                Some(names) => names.iter().map(|n| {
                    key.blocks.iter().find(|b| b.name == *n).ok_or_else(|| anyhow!("sample: object '{}' has no shape key '{n}'", ob.name))
                }).collect::<Result<_>>()?,
            };
            values.push(blocks.iter().map(|b| from(&owner, &format!("key_blocks[\"{}\"].value", quote(&b.name)), 0, b.value)).collect());
            got.shapes.insert(*o, Shapes { names: blocks.iter().map(|b| b.name.clone()).collect(), value: vec![] });
        }
        for &o in &req.hidden {
            let ob = &doc.objects[at(o)?];
            values.push(vec![from(&own("objects", &ob.name), "hide_render", 0, ob.hide_render as u8 as f64)]);
        }
        for (o, name) in &req.props {
            let ob = &doc.objects[at(*o)?];
            let stored = self[*o].custom.0.get(name)
                .and_then(|v| v.as_f64().or_else(|| v.as_bool().map(|b| b as u8 as f64)));
            let f = from(&own("objects", &ob.name), &format!("[\"{}\"]", quote(name)), 0, stored.unwrap_or(0.0));
            ensure!(stored.is_some() || matches!(f, From::Slot(_)), "sample: object '{}' has no number '{name}'", ob.name);
            values.push(vec![f]);
        }
        for &o in &req.basis {
            // The stored channels are the scene's now, not the ones the version kept.
            let (ob, r) = (&doc.objects[at(o)?], &self[o]);
            let owner = own("objects", &ob.name);
            let rot: &[f64] = match r.rotation_mode.as_str() {
                "QUATERNION" => &r.rotation_quaternion,
                "AXIS_ANGLE" => &r.rotation_axis_angle,
                _ => &r.rotation_euler,
            };
            let path = rotation_path(&r.rotation_mode);
            let mut f = Vec::with_capacity(10);
            for (p, c) in [("location", &r.location[..]), (path, rot), ("scale", &r.scale[..])] {
                f.extend(c.iter().enumerate().map(|(i, &x)| from(&owner, p, i, x)));
            }
            values.push(f);
        }
        scope.slots = values.iter().flatten().filter_map(|f| if let From::Slot(s) = f { Some(*s) } else { None }).collect();
        scope.slots.sort_unstable();
        scope.slots.dedup();

        if !ev.unsupported().is_empty() {
            let asked: Vec<String> = req.objects().iter().map(|&o| format!("'{}'", self[o].name)).collect();
            if let Some(u) = ev.unsupported().iter().find(|u| asked.iter().any(|a| u.what.contains(a) || u.why.contains(a))) {
                bail!("sample: {}: {}: the evaluator does not support it", u.what, u.why);
            }
        }

        let mut numbers: Vec<Vec<f64>> = values.iter().map(|v| vec![0.0; n * v.len()]).collect();
        {
            let on: Vec<Out<f64>> = numbers.iter_mut().zip(&values).map(|(b, v)| out(b, v.len())).collect();
            let put = |f: usize, fr: Option<&mkr_rig::frame::Frame>| {
                for (v, o) in values.iter().zip(&on) {
                    // SAFETY: frame `f` is evaluated once, by this call.
                    for (o, x) in unsafe { o.row(f) }.iter_mut().zip(v) {
                        *o = match *x {
                            From::Slot(s) => fr.map_or(0.0, |fr| fr.slots[s]),
                            From::Stored(x) => x,
                        };
                    }
                }
            };
            if scope.slots.is_empty() {
                (0..n).for_each(|f| put(f, None));
            } else {
                let every: Vec<usize> = (0..n).collect();
                kept::walk(ev, &ev.cut(&scope)?, frames, &every, &|f, fr| put(f, Some(fr)))?;
            }
        }
        let want: Vec<Column> = world.iter().map(|&o| Column::World(o)).chain(arms.iter().map(|a| Column::Bones(a.at, a.bones.clone()))).collect();
        let mut matrices = self.kept.read(&v, frames, &want, |columns| {
            let mut scope = Scope::default();
            for c in columns {
                match c {
                    Column::World(o) => scope.objects.push(doc.objects[*o].name.clone()),
                    Column::Bones(a, bones) => {
                        let o = &doc.objects[ev.layout().armatures[*a]];
                        let all = &o.pose.as_ref().expect("an armature object's pose").bones;
                        if bones.len() == all.len() {
                            scope.armatures.push(o.name.clone());
                        } else {
                            scope.bones.extend(bones.iter().map(|&b| (o.name.clone(), all[b].name.clone())));
                        }
                    }
                }
            }
            scope
        })?;
        let bones = matrices.split_off(world.len());
        got.world.extend(req.world.iter().copied().zip(matrices));
        for ((b, a), m) in req.bones.iter().zip(&arms).zip(bones) {
            let w = a.bones.len();
            let head = |m: &Matrix4| [m.0[0][3], m.0[1][3], m.0[2][3]];
            let heads = if b.head { m.iter().map(head).collect() } else { vec![] };
            // Blender's `tail`: the head and the y axis by the bone's length, in 32 bits.
            let tails = if b.tail {
                m.iter().enumerate().map(|(i, m)| {
                    let (h, l) = (head(m), a.length[i % w]);
                    std::array::from_fn(|k| h[k] + m.0[k][1] * l)
                }).collect()
            } else {
                vec![]
            };
            let arm = &self[self.armature_of(b.arm)?].bones;
            let names = a.bones.iter().map(|&i| arm[i].name.clone()).collect();
            got.bones.insert(b.arm, Bones { names, matrix: if b.matrix { m } else { Arc::default() }, head: heads, tail: tails });
        }
        let mut numbers = numbers.into_iter();
        for (o, _) in &req.shapes {
            got.shapes.get_mut(o).expect("made above").value = numbers.next().expect("a value").into_iter().map(|x| x as f32).collect();
        }
        for &o in &req.hidden {
            got.hidden.insert(o, numbers.next().expect("a value").into_iter().map(|x| x != 0.0).collect());
        }
        for p in &req.props {
            got.props.insert(p.clone(), numbers.next().expect("a value"));
        }
        for &o in &req.basis {
            let x = numbers.next().expect("a value");
            let r = &self[o];
            let w = x.len() / n.max(1);
            got.basis.insert(o, x.chunks_exact(w.max(1)).map(|c| crate::stand::basis_of(r, c)).collect());
        }
        for &o in &req.meshes {
            got.meshes.insert(o, self.skinned(&v, o.slot, frames)?);
        }
        Ok(got)
    }

    /// An object's stored world matrix where the scene stands: for what does not move, or a rest pose before any key. On
    /// many frames it is a [`Scene::sample`].
    pub fn world(&mut self, ob: ObjectId) -> Result<Matrix4> {
        self.check(ob)?;
        self.pay_matrices(ob.slot)?;
        Ok(matrix(&self[ob].matrix_world))
    }

    /// What a child of `ob`'s parent hangs from where the scene stands.
    fn parent_of(&mut self, ob: ObjectId) -> Result<Option<rob::Parent>> {
        let Some(p) = self.parent(ob) else { return Ok(None) };
        self.pay_matrices(p.slot)?;
        let w = mat4_rows(&self[p].matrix_world);
        Ok(Some(match self[ob].parent_type.as_str() {
            "OBJECT" => rob::Parent::Object(w),
            "BONE" => {
                let name = self[ob].parent_bone.clone();
                let mut r = Request::new();
                r.bones(p, &[&name], true, false, false);
                let frame = self.doc.scene.frame_current as f64;
                let m = self.read_at(&r, &[frame])?.bones(p)?.matrix[0];
                let b = &self[self.armature_of(p)?].bones[self.bone_index(p, &name)?];
                rob::Parent::Bone {
                    armature: w,
                    bone: rob::BoneParent {
                        matrix: mat4_rows(&flat(&m)),
                        length: b.length,
                        use_relative_parent: b.use_relative_parent,
                        matrix_local: mat4_rows(&flat(&matrix(&b.matrix_local))),
                    },
                }
            }
            t => bail!("place: a parent of type '{t}': object and bone parents only"),
        }))
    }

    /// Sets an object's channels (location, rotation in its mode, scale) so that its world matrix where the scene stands
    /// is `m`, its parent where it is there: Blender's `matrix_world = m`. Keys on those channels win again on the next
    /// frame change. `frame`: on that frame, the scene back on its own after.
    pub fn place(&mut self, ob: ObjectId, m: &Matrix4, frame: Option<i32>) -> Result<()> {
        self.check(ob)?;
        let stood = self.doc.scene.frame_current;
        if let Some(f) = frame {
            self.goto(f)?;
        }
        self.pay(Unit::object(ob.slot));
        let parent = self.parent_of(ob)?;
        self.set_channels(ob, m, parent)?;
        if frame.is_some() {
            self.goto(stood)?;
        }
        Ok(())
    }
    /// Sets an object's channels from its own matrix (Blender's `matrix_basis = m`).
    pub fn set_basis(&mut self, ob: ObjectId, m: &Matrix4) -> Result<()> {
        self.check(ob)?;
        let world = self.stored(ob).matrix_world;
        let props = self[ob].props.clone();
        self.set_channels(ob, m, None)?;
        // Only the channels: its matrices follow at the next evaluation.
        let o = self.edit(ob);
        o.matrix_world = world;
        o.props = props;
        Ok(())
    }
    fn set_channels(&mut self, ob: ObjectId, m: &Matrix4, parent: Option<rob::Parent>) -> Result<()> {
        let o = self.edit(ob);
        let v3 = |a: [f64; 3]| DVec3::from_array(a);
        let current = rob::Channels {
            location: v3(o.location),
            rotation_mode: mkr_rig::math::RotationMode::from_blender(&o.rotation_mode)?,
            rotation_euler: v3(o.rotation_euler),
            rotation_quaternion: quat_wxyz(o.rotation_quaternion),
            rotation_axis_angle: o.rotation_axis_angle,
            scale: v3(o.scale),
            delta_location: v3(o.delta_location),
            delta_rotation_euler: v3(o.delta_rotation_euler),
            delta_rotation_quaternion: quat_wxyz(o.delta_rotation_quaternion),
            delta_scale: v3(o.delta_scale),
        };
        let w = mat4_rows(&flat(m)).as_mat4();
        let inverse = mat4_rows(&flat(&matrix(&o.matrix_parent_inverse)));
        let p = rob::apply_world(&w, &current, parent.as_ref().map(|p| (p, &inverse)));
        let f = |a: f64| a as f32 as f64;
        o.location = p.channels.location.to_array().map(f);
        o.scale = p.channels.scale.to_array().map(f);
        match o.rotation_mode.as_str() {
            "QUATERNION" => o.rotation_quaternion = wxyz(p.channels.rotation_quaternion).map(f),
            "AXIS_ANGLE" => o.rotation_axis_angle = p.channels.rotation_axis_angle.map(f),
            _ => o.rotation_euler = p.channels.rotation_euler.to_array().map(f),
        }
        o.matrix_world = rows_mat4(&p.matrix_world.as_dmat4());
        for (k, m) in [("matrix_basis", p.matrix_basis), ("matrix_local", p.matrix_local)] {
            if o.props.0.contains_key(k) {
                o.props.0.set(k, rows_mat4(&m.as_dmat4()));
            }
        }
        Ok(())
    }

    /// An object's evaluated bound box in its own space where the scene stands, in Blender's corner order.
    pub fn bounds(&mut self, ob: ObjectId) -> Result<[[f32; 3]; 8]> {
        self.check(ob)?;
        let frame = self.doc.scene.frame_current as f64;
        let o = &self[ob];
        if o.kind == "CURVE" {
            self.pay(Unit::object(ob.slot));
            let v = self.pin();
            return curve_box(&v, ob.slot, frame);
        }
        if o.kind == "MESH" {
            let m = self.mesh_of(ob)?;
            if self.meshes.has(m.slot) {
                let still = !deformed(o) && self[m].shape_keys.is_none();
                if still {
                    return Ok(box_corners(&self.meshes.get(m.slot)?.positions));
                }
                let v = self.pin();
                return Ok(box_corners(&self.skinned(&v, ob.slot, &[frame])?[0]));
            }
        }
        // As saved: an empty, a mesh nothing changed.
        let b = self.object(ob).props.0.get("bound_box").and_then(Val::as_array).filter(|b| b.len() == 24)
            .ok_or_else(|| anyhow!("sc.bounds: the scene file has no bound box"))?;
        Ok(std::array::from_fn(|i| std::array::from_fn(|k| b[3 * i + k].as_f64().unwrap_or(0.0) as f32)))
    }

    /// Where world points (one a frame) fall through a camera: x, y in 0..1 from the picture's bottom left for a picture
    /// of `size` (`None`: the scene's), and the depth along its axis. A lens, shift or sensor keyed on the frames is
    /// taken there. A fisheye camera is an `Err`: `mk_build::fisheye::Lens::project` is its projection.
    pub fn view(&mut self, cam: ObjectId, frames: &[f64], points: &[DVec3], size: Option<[f64; 2]>) -> Result<Vec<DVec3>> {
        ensure!(points.len() == frames.len(), "view: {} points on {} frames", points.len(), frames.len());
        let Some(Data::Camera(c)) = self.data(cam) else { bail!("view: '{}' is not a camera object", self[cam].name) };
        let render = &self.doc.scene.render;
        let [w, h] = match size {
            Some(s) => s,
            None => [render.f64("resolution_x")?, render.f64("resolution_y")?],
        };
        let aspect = render.f64("pixel_aspect_y").unwrap_or(1.0) / render.f64("pixel_aspect_x").unwrap_or(1.0);
        let kind = self[c].str("type")?.to_string();
        ensure!(kind != "PANO", "view: '{}' is a fisheye camera: take the points into its space and call mk_build::fisheye::Lens::of(..).project(point)", self[cam].name);
        let mut r = Request::new();
        r.world(cam);
        let world = self.read_at(&r, frames)?;
        let v = self.pin();
        let ev = v.ev()?;
        let owner = Owner { collection: "cameras".into(), name: self[c].name.clone(), embedded: None };
        let names = ["lens", "shift_x", "shift_y", "ortho_scale", "sensor_width", "sensor_height"];
        let from: Vec<From> = names.iter()
            .map(|n| Ok(ev.anim().slot(&owner, n, 0).map_or(From::Stored(self[c].f64(n)?), From::Slot))).collect::<Result<_>>()?;
        let slots: Vec<usize> = from.iter().filter_map(|f| if let From::Slot(s) = f { Some(*s) } else { None }).collect();
        let cut = if slots.is_empty() { None } else { Some(ev.cut(&Scope { slots, ..Scope::default() })?) };
        let fit = self[c].str("sensor_fit")?;
        let across = fit == "HORIZONTAL" || (fit == "AUTO" && w * aspect >= h);
        let (mut st, mut fr) = (ev.state(), ev.new_frame());
        let mut res = Vec::with_capacity(frames.len());
        for ((&f, p), m) in frames.iter().zip(points).zip(world.matrix_world(cam)?) {
            if let Some(cut) = &cut {
                ev.eval_cut(cut, &mut st, f, &mut fr)?;
            }
            let x: Vec<f64> = from.iter().map(|x| match *x { From::Slot(s) => fr.slots[s], From::Stored(x) => x }).collect();
            let [lens, shift_x, shift_y, ortho, sensor_w, sensor_h] = x[..] else { unreachable!("six numbers") };
            let m = mat4_rows(&flat(m));
            let d = *p - m.w_axis.truncate();
            let axis = |k: usize| {
                let a = m.col(k).truncate();
                (a / a.length()).dot(d)
            };
            let (mut a, mut b, depth) = (axis(0), axis(1), -axis(2));
            let span = if kind == "ORTHO" {
                ortho
            } else {
                a /= depth;
                b /= depth;
                (if fit == "VERTICAL" { sensor_h } else { sensor_w }) / lens
            };
            let (sw, sh) = if across { (span, span * (h / (w * aspect))) } else { (span * (w * aspect / h), span) };
            let unit = if fit == "AUTO" { sw.max(sh) } else { span };
            res.push(DVec3::new((a - shift_x * unit) / sw + 0.5, (b - shift_y * unit) / sh + 0.5, depth));
        }
        Ok(res)
    }
}

pub(crate) fn narrow(m: &DMat4) -> Matrix4 {
    let r = rows_mat4(m);
    Matrix(std::array::from_fn(|i| std::array::from_fn(|j| r[4 * i + j] as f32)))
}
