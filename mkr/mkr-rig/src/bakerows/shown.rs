//! A frame evaluated only as far as what it draws ([`ShownCuts`]): the walk's frames, cut per frame to the objects
//! and bones the frame can show and what they depend on.
//!
//! On a frame, an object whose `hide_render` is on is not drawn: its rows there are never read (an object's matrix on
//! a frame it is hidden is unspecified; `bakediff` counts such entries apart as "hidden"). A frame is evaluated in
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

use super::plan::{Plan, PointAt};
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
    /// [`ShownCuts::lean`]: the frames evaluated as far as they show; every other frame only as far as the plan's
    /// cameras (their objects and focus) need, through `lean_cut`.
    lean: Option<(Scope, std::collections::HashSet<i64>)>,
    lean_cut: OnceLock<Arc<Entry>>,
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
                PointAt::Const(_) => {}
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
        let mut s = Scope { slots: self.always.slots.clone(), ..Scope::default() };
        for c in &plan.cameras {
            add_object(&mut s, scene, c.object);
        }
        for c in &plan.lit_cameras {
            add_object(&mut s, scene, c.object);
            if let Some(f) = &c.focus {
                add_object(&mut s, scene, f.object);
                if let Some(b) = f.bone {
                    let bone = scene.objects[f.object].pose.as_ref().map(|p| p.bones[b].name.clone()).unwrap_or_default();
                    s.bones.push((scene.objects[f.object].name.clone(), bone));
                }
            }
        }
        self.lean = Some((s, full));
        self
    }

    /// The cut of a frame whose `hide_render` is `hide`.
    fn entry(&self, ev: &Evaluator, hide: &[bool]) -> Result<Arc<Entry>> {
        let mut key = vec![0u64; self.keyed.len().div_ceil(64)];
        for (i, (o, _)) in self.keyed.iter().enumerate() {
            if !hide[*o] {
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
        self.made.fetch_add(1, Relaxed);
        Ok(Entry { cut, objects, bones, has_object, has_bone })
    }

    /// Frame `frame` into `out`, evaluated as far as it shows; `prev`: the cut this thread's `out` was last evaluated
    /// with (what it computed and this one does not goes back to `new_frame`'s value).
    pub fn frame(&self, ev: &Evaluator, st: &mut crate::eval::State, prev: &mut Option<Arc<Entry>>, frame: f64, out: &mut Frame) -> Result<()> {
        ev.eval_store(st, frame, out)?;
        ev.eval_outputs(out)?;
        let e = match &self.lean {
            Some((scope, full)) if !full.contains(&(frame as i64)) => match self.lean_cut.get() {
                Some(e) => e.clone(),
                None => {
                    let e = Arc::new(self.make(ev, scope.clone())?);
                    self.lean_cut.get_or_init(|| e).clone()
                }
            },
            _ => self.entry(ev, &out.hide_render)?,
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
