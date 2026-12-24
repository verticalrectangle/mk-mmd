//! A frame evaluated only as far as what it draws ([`ShownCuts`]): the walk's frames, cut per frame to the objects
//! and bones the frame can show and what they depend on.
//!
//! On a frame, an object whose `hide_render` is on is not drawn, and its rows there are read only for the motion blur of
//! a frame beside it that shows it ([`beside`]: there it is evaluated as if shown). Farther off its matrix is unspecified
//! (`bakediff` counts such entries apart as "hidden"). A frame is evaluated in
//! three steps: the property store whole and the outputs that are not matrices (`hide_render` among them,
//! [`Evaluator::eval_outputs`]); then the evaluator's cut ([`Evaluator::cut`]) of what the frame needs; then the
//! outputs again and the hooks, as a whole frame computes them ([`Evaluator::eval_after_store`]). What the frame
//! needs:
//! - always: every camera; every curve (a bevelled curve is drawn as its instance whatever `hide_render` says, the
//!   clip stage's search takes its box) and what its hooks read; the lights, lit objects, lit cameras and their focus,
//!   the points' objects and bones; the lit and by-frame meshes drawn whatever `hide_render` says (`always`); every
//!   transform driver (their slots feed shape keys and other outputs on every frame);
//! - per object not `hide_render` on the frame: the object, the armatures its Armature modifiers name (every bone:
//!   the joints of its skin) and what its Hook modifiers read.
//!
//! Every matrix outside the cut holds the value [`Evaluator::new_frame`] gives (the saved matrix, an identity bone),
//! so a hidden thing's rows are the same on every run. The cuts are made once per set of shown objects and kept.
//! `None` (every frame whole) where a transform driver writes a `hide_render` (it is known only after the steps).

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, OnceLock, RwLock};

use anyhow::Result;
use rayon::prelude::*;

use super::plan::{Plan, PointAt, Src};
use crate::eval::{Cut, Evaluator, Scope};
use crate::frame::Frame;
use crate::math::DMat4;
use crate::scene::{Generic, Owner, Scene};

/// One set of shown objects' cut, and which matrices it computes.
pub struct Entry {
    cut: Cut,
    objects: Vec<usize>,
    bones: Vec<(usize, usize)>,
    has_object: Vec<bool>,
    has_bone: Vec<Vec<bool>>,
    /// Per armature: a mesh skinned to it shows.
    skins: Vec<bool>,
}

impl Entry {
    /// Whether a mesh skinned to armature `a` (its place in `Layout::armatures`) shows.
    pub fn skins(&self, a: usize) -> bool {
        self.skins[a]
    }
}

/// The cuts of a walk's frames by the objects each shows ([`ShownCuts::new`]).
pub struct ShownCuts {
    always: Scope,
    /// The objects whose `hide_render` changes what a frame needs, and what each adds when shown.
    keyed: Vec<(usize, Scope)>,
    cache: RwLock<HashMap<Vec<u64>, Arc<Entry>>>,
    saved: Vec<DMat4>,
    bone_counts: Vec<usize>,
    /// Cuts made; frames evaluated through them, and their steps summed (the evaluator's whole is `whole` steps).
    pub made: AtomicUsize,
    pub frames: AtomicUsize,
    pub steps: AtomicUsize,
    pub whole: usize,
    /// [`ShownCuts::lean`]
    lean: Option<Lean>,
    lean_cut: OnceLock<Arc<Entry>>,
}

/// A walk for cameras alone: the frames `full` are evaluated as far as they show; every other frame only as far as the
/// plan's cameras (their objects and focus) need, through `lean_cut`.
struct Lean {
    scope: Scope,
    full: std::collections::HashSet<i64>,
    /// The properties of these are read besides their matrices: the cameras' objects and data.
    read: Vec<Owner>,
    /// Nothing else of the frame is read: the property store too is evaluated only as far as they need.
    alone: bool,
}

/// Bake frames a renderer looks to each side of the one it draws: the shutter is centred on its frame and at most two
/// frames long, and a time between two frames is read from both.
pub const REACH: usize = 1;

/// Per frame of `frames`, the objects its `hide_render` hides that a frame within [`REACH`] of it shows, and the
/// armatures that bend them.
pub fn beside(ev: &Evaluator, frames: &[f64]) -> Result<Vec<Vec<u32>>> {
    let (scene, anim) = (ev.scene(), ev.anim());
    let driven: std::collections::HashSet<usize> = anim.transform_drivers().iter().map(|d| d.slot).collect();
    let mut keyed = Vec::new();
    for (o, ob) in scene.objects.iter().enumerate().filter(|(_, ob)| ob.in_scene) {
        let own = Owner { collection: "objects".into(), name: ob.name.clone(), embedded: None };
        // (one a transform driver hides: known only once the frame is evaluated)
        let Some(slot) = anim.slot(&own, "hide_render", 0).filter(|s| !driven.contains(s)) else { continue };
        let mut s = Scope::default();
        deps(scene, ev, o, &mut s)?;
        let arms = s.armatures.iter().chain(s.bones.iter().map(|b| &b.0)).filter_map(|n| scene.objects.iter().position(|x| x.name == *n));
        keyed.push((slot, std::iter::once(o).chain(arms).map(|i| i as u32).collect::<Vec<_>>()));
    }
    let mut out = vec![Vec::new(); frames.len()];
    if keyed.is_empty() {
        return Ok(out);
    }
    let part = anim.part(keyed.iter().map(|k| k.0));
    let rows: Vec<Vec<bool>> = frames
        .par_chunks(256)
        .map(|run| {
            let (mut st, mut slots) = (anim.state(), ev.new_frame().slots);
            let mut on = Vec::with_capacity(run.len() * keyed.len());
            for &f in run {
                anim.eval_part(&part, &mut st, f, &mut slots)?;
                on.extend(keyed.iter().map(|k| slots[k.0] == 0.0));
            }
            Ok(on)
        })
        .collect::<Result<_>>()?;
    let shown = |k: usize, i: usize| rows[k / 256][(k % 256) * keyed.len() + i];
    for (k, out) in out.iter_mut().enumerate() {
        let near = k.saturating_sub(REACH)..(k + REACH + 1).min(frames.len());
        for (i, (_, objects)) in keyed.iter().enumerate() {
            if !shown(k, i) && near.clone().any(|j| shown(j, i)) {
                out.extend_from_slice(objects);
            }
        }
        out.sort_unstable();
        out.dedup();
    }
    Ok(out)
}

fn add_object(s: &mut Scope, scene: &Scene, o: usize) {
    s.objects.push(scene.objects[o].name.clone());
}

/// What object `o` reads besides its own matrix: its Armature modifiers' armatures (every bone), its Hook
/// modifiers' targets (an object, or a bone of an armature).
fn deps(scene: &Scene, ev: &Evaluator, o: usize, s: &mut Scope) -> Result<()> {
    let arm_of = |name: &str| {
        scene.objects.iter().position(|x| x.name == name).filter(|i| ev.layout().armatures.contains(i))
    };
    for m in &scene.objects[o].modifiers {
        match m.kind.as_str() {
            "ARMATURE" => {
                if let Some(id) = m.id("object")?
                    && arm_of(&id.name).is_some()
                {
                    s.armatures.push(id.name.clone());
                }
            }
            "HOOK" => {
                if let Some(id) = m.id("object")? {
                    let sub = m.str("subtarget")?;
                    match arm_of(&id.name) {
                        Some(a) if !sub.is_empty() && scene.objects[a].pose.as_ref().is_some_and(|p| p.bones.iter().any(|b| b.name == sub)) => {
                            s.bones.push((id.name.clone(), sub.to_string()))
                        }
                        _ => {
                            if scene.objects.iter().any(|x| x.name == id.name) {
                                s.objects.push(id.name.clone())
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

impl ShownCuts {
    /// The walk's cuts for `plan` on `ev`'s frames; `None` where a transform driver writes an object's `hide_render`.
    pub fn new(ev: &Evaluator, plan: &Plan) -> Result<Option<ShownCuts>> {
        let scene = ev.scene();
        let anim = ev.anim();
        let driven: std::collections::HashSet<usize> = anim.transform_drivers().iter().map(|d| d.slot).collect();
        for o in &scene.objects {
            let own = Owner { collection: "objects".into(), name: o.name.clone(), embedded: None };
            if anim.slot(&own, "hide_render", 0).is_some_and(|s| driven.contains(&s)) {
                return Ok(None);
            }
        }
        let mut always = Scope { slots: anim.transform_drivers().iter().map(|d| d.slot).collect(), ..Scope::default() };
        let layout = ev.layout();
        let bone_name = |o: usize, b: usize| scene.objects[o].pose.as_ref().map(|p| p.bones[b].name.clone()).unwrap_or_default();
        for (o, ob) in scene.objects.iter().enumerate() {
            if ob.in_scene && (ob.kind == "CAMERA" || ob.kind == "CURVE") {
                add_object(&mut always, scene, o);
                deps(scene, ev, o, &mut always)?;
            }
        }
        for l in &plan.lights {
            add_object(&mut always, scene, l.object);
        }
        for l in &plan.lit_objects {
            add_object(&mut always, scene, l.object);
        }
        for c in &plan.cameras {
            add_object(&mut always, scene, c.object);
        }
        for c in &plan.lit_cameras {
            add_object(&mut always, scene, c.object);
            if let Some(f) = &c.focus {
                add_object(&mut always, scene, f.object);
                if let Some(b) = f.bone {
                    always.bones.push((scene.objects[f.object].name.clone(), bone_name(f.object, b)));
                }
            }
        }
        for p in &plan.points {
            match p.at {
                PointAt::Const(_) | PointAt::Rows(_) => {}
                PointAt::Origin(o) | PointAt::Local { object: o, .. } => add_object(&mut always, scene, o),
                PointAt::Bone { object, bone, .. } => {
                    add_object(&mut always, scene, object);
                    always.bones.push((scene.objects[object].name.clone(), bone_name(object, bone)));
                }
                PointAt::CurvePoint { object, .. } => {
                    add_object(&mut always, scene, object);
                    deps(scene, ev, object, &mut always)?;
                }
            }
        }
        for m in plan.lit_meshes.iter().filter(|m| m.always) {
            add_object(&mut always, scene, m.object);
            deps(scene, ev, m.object, &mut always)?;
        }
        for b in plan.by_frame.iter().filter(|b| b.always) {
            add_object(&mut always, scene, b.object);
            deps(scene, ev, b.object, &mut always)?;
        }
        let mut keyed = Vec::new();
        for (o, ob) in scene.objects.iter().enumerate() {
            if !ob.in_scene {
                continue;
            }
            let mut s = Scope::default();
            add_object(&mut s, scene, o);
            deps(scene, ev, o, &mut s)?;
            keyed.push((o, s));
        }
        let probe = ev.new_frame();
        Ok(Some(ShownCuts {
            always,
            keyed,
            cache: RwLock::new(HashMap::new()),
            saved: probe.matrix_world.clone(),
            bone_counts: layout.armatures.iter().enumerate().map(|(a, _)| probe.bones[a].len()).collect(),
            made: AtomicUsize::new(0),
            frames: AtomicUsize::new(0),
            steps: AtomicUsize::new(0),
            whole: ev.work().0.iter().sum(),
            lean: None,
            lean_cut: OnceLock::new(),
        }))
    }

    /// These cuts for a plan of cameras alone (`Plan::only_cameras`): the frames `full` (the clip search's, which
    /// draws what they show) as [`ShownCuts::new`] cuts them, every other one cut to the plan's cameras and their
    /// focus objects and what those depend on. A camera's matrix is the same in either cut.
    pub fn lean(mut self, scene: &Scene, plan: &Plan, full: std::collections::HashSet<i64>) -> ShownCuts {
        let alone = plan.armatures.is_empty() && plan.nodes.is_empty() && plan.by_frame.is_empty() && plan.shows.is_empty()
            && plan.lit_meshes.is_empty() && plan.points.is_empty() && plan.lights.is_empty() && plan.sockets.is_empty()
            && plan.lit_objects.is_empty();
        let mut s = Scope { slots: if alone { Vec::new() } else { self.always.slots.clone() }, ..Scope::default() };
        let values = plan.tints.iter().map(|t| &t.value).chain(plan.lit_cameras.iter().flat_map(|c| &c.values));
        s.slots.extend(values.filter_map(|v| if let Src::Slot(i) = v { Some(*i) } else { None }));
        let mut read = Vec::new();
        let mut reads = |o: usize| {
            let of = |collection: &str, name: &str| Owner { collection: collection.into(), name: name.into(), embedded: None };
            let o = &scene.objects[o];
            read.push(of("objects", &o.name));
            read.extend(o.data.as_deref().map(|d| of("cameras", d)));
        };
        for c in &plan.cameras {
            add_object(&mut s, scene, c.object);
            reads(c.object);
        }
        for c in &plan.lit_cameras {
            add_object(&mut s, scene, c.object);
            reads(c.object);
            if let Some(f) = &c.focus {
                add_object(&mut s, scene, f.object);
                if let Some(b) = f.bone {
                    let bone = scene.objects[f.object].pose.as_ref().map(|p| p.bones[b].name.clone()).unwrap_or_default();
                    s.bones.push((scene.objects[f.object].name.clone(), bone));
                }
            }
        }
        self.lean = Some(Lean { scope: s, full, read, alone });
        self
    }

    /// The cut of a [`Lean`] walk's other frames.
    fn lean_entry(&self, ev: &Evaluator, l: &Lean) -> Result<Arc<Entry>> {
        if let Some(e) = self.lean_cut.get() {
            return Ok(e.clone());
        }
        let mut scope = l.scope.clone();
        let anim = ev.anim();
        let read = |i: usize| l.read.contains(&ev.scene().anim[i].owner);
        scope.slots.extend(anim.slots().iter().enumerate().filter(|(_, s)| read(s.owner)).map(|s| s.0));
        let e = Arc::new(self.make(ev, scope)?);
        Ok(self.lean_cut.get_or_init(|| e).clone())
    }

    /// The cut of a frame whose `hide_render` is `hide`, the objects `beside` evaluated too.
    fn entry(&self, ev: &Evaluator, hide: &[bool], beside: &[u32]) -> Result<Arc<Entry>> {
        let mut key = vec![0u64; self.keyed.len().div_ceil(64)];
        for (i, (o, _)) in self.keyed.iter().enumerate() {
            if !hide[*o] || beside.binary_search(&(*o as u32)).is_ok() {
                key[i / 64] |= 1 << (i % 64);
            }
        }
        if let Some(e) = self.cache.read().expect("a thread failed").get(&key) {
            return Ok(e.clone());
        }
        let mut scope = self.always.clone();
        for (i, (_, s)) in self.keyed.iter().enumerate() {
            if key[i / 64] >> (i % 64) & 1 == 1 {
                scope.objects.extend_from_slice(&s.objects);
                scope.armatures.extend_from_slice(&s.armatures);
                scope.bones.extend_from_slice(&s.bones);
            }
        }
        let e = Arc::new(self.make(ev, scope)?);
        Ok(self.cache.write().expect("a thread failed").entry(key).or_insert(e).clone())
    }

    /// The cut of `scope` and which matrices it computes.
    fn make(&self, ev: &Evaluator, mut scope: Scope) -> Result<Entry> {
        for v in [&mut scope.objects, &mut scope.armatures] {
            v.sort_unstable();
            v.dedup();
        }
        scope.bones.sort_unstable();
        scope.bones.dedup();
        let cut = ev.cut(&scope)?;
        let objects: Vec<usize> = cut.objects().collect();
        let bones: Vec<(usize, usize)> = cut.bones().collect();
        let mut has_object = vec![false; self.saved.len()];
        for &o in &objects {
            has_object[o] = true;
        }
        let mut has_bone: Vec<Vec<bool>> = self.bone_counts.iter().map(|&n| vec![false; n]).collect();
        for &(a, b) in &bones {
            has_bone[a][b] = true;
        }
        let name = |o: &usize| &ev.scene().objects[*o].name;
        let skins = ev.layout().armatures.iter().map(|o| scope.armatures.binary_search(name(o)).is_ok()).collect();
        self.made.fetch_add(1, Relaxed);
        Ok(Entry { cut, objects, bones, has_object, has_bone, skins })
    }

    /// Frame `frame` into `out`, evaluated as far as it shows; `prev`: the cut this thread's `out` was last evaluated
    /// with (what it computed and this one does not goes back to `new_frame`'s value).
    pub fn frame(
        &self, ev: &Evaluator, st: &mut crate::eval::State, prev: &mut Option<Arc<Entry>>, beside: &[u32], frame: f64, out: &mut Frame,
    ) -> Result<()> {
        let e = match &self.lean {
            Some(l) if !l.full.contains(&(frame as i64)) => {
                let e = self.lean_entry(ev, l)?;
                if l.alone { ev.eval_store_of(&e.cut, st, frame, out)? } else { ev.eval_store(st, frame, out)? }
                e
            }
            _ => {
                ev.eval_store(st, frame, out)?;
                ev.eval_outputs(out)?;
                self.entry(ev, &out.hide_render, beside)?
            }
        };
        if let Some(p) = prev.as_ref()
            && !Arc::ptr_eq(p, &e)
        {
            for &o in &p.objects {
                if !e.has_object[o] {
                    out.matrix_world[o] = self.saved[o];
                }
            }
            for &(a, b) in &p.bones {
                if !e.has_bone[a][b] {
                    out.bones[a][b] = DMat4::IDENTITY;
                }
            }
        }
        self.frames.fetch_add(1, Relaxed);
        self.steps.fetch_add(e.cut.size().0, Relaxed);
        ev.eval_after_store(Some(&e.cut), st, frame, out)?;
        *prev = Some(e);
        Ok(())
    }
}
