//! Where a frame's values come from: the [`Frames`] trait, and Blender's truth dump behind it.

use std::collections::HashMap;

use anyhow::{anyhow, bail, Result};

use crate::anim::Animation;
use crate::frame::{Frame, Layout};
use crate::math::{mat4_rows, DMat4};
use crate::scene::Scene;
use std::sync::Arc;

use super::plan::Plan;
use super::shown::{self, ShownCuts};
use crate::truth::Truth;

/// A scene's values on any frame: what the bake's walk reads after each frame change. Shared between threads: frames
/// are asked for in parallel, each thread with its own [`Frame`] (made by `new_frame`) and its own scratch (`state`),
/// both reused frame after frame. The evaluator fits as `Evaluator::new_frame`, `state` and `eval_with`.
pub trait Frames: Sync {
    /// A thread's scratch (the property store's key cursors, the evaluator's per-frame state).
    type State: Send;
    /// What the per-kind lists of a frame are about.
    fn layout(&self) -> &Layout;
    /// A frame with every list at its length.
    fn new_frame(&self) -> Frame;
    fn state(&self) -> Self::State;
    /// The values on Blender frame `frame` into `out`.
    fn frame(&self, state: &mut Self::State, frame: f64, out: &mut Frame) -> Result<()>;
    /// The cuts of `plan`'s frames by what each shows ([`ShownCuts`]); `None`: every frame whole.
    fn shown_cuts(&self, _plan: &Plan) -> Result<Option<ShownCuts>> {
        Ok(None)
    }
    /// Frame `frame` evaluated as far as `cuts` says it shows (`prev`: the thread's last cut).
    fn frame_shown(&self, _cuts: &ShownCuts, state: &mut Self::State, _prev: &mut Option<Arc<shown::Entry>>, frame: f64, out: &mut Frame) -> Result<()> {
        self.frame(state, frame, out)
    }
}

/// Blender's own evaluation (`truth::Truth`) as frames: matrices, bones, `hide_render`, shape keys, cameras and curve
/// points from the dump; the slots (custom properties, node sockets, a camera's depth of field: the dump holds none)
/// from `Animation::eval` on the scene when one is given, else a frame has no slots and a plan that needs one is made
/// without it ([`Plan::from_bake`](super::Plan::from_bake)'s `anim`). Layout: every armature, camera and curve object
/// of the scene in `Scene::objects` order. A scene object the dump does not hold gets NaN matrices and points (never
/// a plausible guess); an in-scene armature, camera, shape-key datablock or curve it lacks is an `Err` when made.
pub struct TruthFrames<'a> {
    truth: &'a Truth,
    anim: Option<&'a Animation<'a>>,
    layout: Layout,
    /// Per scene object: its index in the dump.
    objects: Vec<Option<usize>>,
    /// Per layout armature: the dump's armature, and per scene bone its index there.
    bones: Vec<Option<(usize, Vec<usize>)>>,
    bone_counts: Vec<usize>,
    /// Per scene shape-key datablock: the dump's, and per block its index there.
    keys: Vec<Option<(usize, Vec<usize>)>>,
    key_counts: Vec<usize>,
    cameras: Vec<Option<usize>>,
    curves: Vec<Option<usize>>,
    curve_counts: Vec<usize>,
    /// The dump's frame numbers are `first + i` for every index (a fast lookup), else searched.
    first: Option<f64>,
}

impl<'a> TruthFrames<'a> {
    pub fn new(truth: &'a Truth, scene: &Scene, anim: Option<&'a Animation<'a>>) -> Result<TruthFrames<'a>> {
        let objects = scene.objects.iter().map(|o| truth.object_index(&o.name)).collect();
        let of_kind = |kinds: &[&str]| -> Vec<usize> {
            scene.objects.iter().enumerate().filter(|(_, o)| kinds.contains(&o.kind.as_str())).map(|(i, _)| i).collect()
        };
        let layout = Layout {
            armatures: of_kind(&["ARMATURE"]),
            cameras: of_kind(&["CAMERA"]),
            curves: of_kind(&["CURVE"]),
            influences: Vec::new(),
        };
        let missing = |o: usize, what: &str| -> Result<()> {
            if scene.objects[o].in_scene {
                bail!("truth: the dump has no {what} of '{}'", scene.objects[o].name);
            }
            Ok(())
        };
        let data = |o: usize| -> Result<&str> {
            scene.objects[o].data.as_deref().ok_or_else(|| anyhow!("scene file: object '{}' has no data", scene.objects[o].name))
        };
        let mut bones = Vec::new();
        let mut bone_counts = Vec::new();
        for &o in &layout.armatures {
            let arm = scene.armature(data(o)?)?;
            bone_counts.push(arm.bones.len());
            match truth.armatures.iter().position(|a| a.name == scene.objects[o].name) {
                Some(t) => {
                    let ta = &truth.armatures[t];
                    let map = arm
                        .bones
                        .iter()
                        .map(|b| {
                            ta.bones.iter().position(|n| *n == b.name).ok_or_else(|| {
                                anyhow!("truth: armature '{}' has no bone '{}'", ta.name, b.name)
                            })
                        })
                        .collect::<Result<_>>()?;
                    bones.push(Some((t, map)));
                }
                None => {
                    missing(o, "armature")?;
                    bones.push(None);
                }
            }
        }
        let mut keys = Vec::new();
        let mut key_counts = Vec::new();
        for k in &scene.shape_keys {
            key_counts.push(k.blocks.len());
            match truth.shape_keys.iter().position(|t| t.name == k.name) {
                Some(t) => {
                    let tk = &truth.shape_keys[t];
                    let map = k
                        .blocks
                        .iter()
                        .map(|b| {
                            tk.blocks.iter().position(|n| *n == b.name).ok_or_else(|| {
                                anyhow!("truth: shape keys '{}' have no block '{}'", tk.name, b.name)
                            })
                        })
                        .collect::<Result<_>>()?;
                    keys.push(Some((t, map)));
                }
                None => {
                    let user = k.user.as_ref().map(|u| u.name.as_str()).unwrap_or("");
                    if scene.objects.iter().any(|o| o.in_scene && o.data.as_deref() == Some(user)) {
                        bail!("truth: the dump has no shape keys '{}' (of '{user}')", k.name);
                    }
                    keys.push(None);
                }
            }
        }
        let mut cameras = Vec::new();
        for &o in &layout.cameras {
            let t = truth.cameras.iter().position(|c| c.0 == scene.objects[o].name);
            if t.is_none() {
                missing(o, "camera")?;
            }
            cameras.push(t);
        }
        let mut curves = Vec::new();
        let mut curve_counts = Vec::new();
        for &o in &layout.curves {
            let cu = scene.curve(data(o)?)?;
            let count: usize =
                cu.splines.iter().map(|s| if s.kind == "BEZIER" { 3 * s.bezier_points.len() } else { s.points.len() }).sum();
            curve_counts.push(count);
            let t = truth.curves.iter().position(|c| c.0 == scene.objects[o].name);
            match t {
                Some(t) if truth.curves[t].1.shape[1] != count => bail!(
                    "truth: curve '{}' has {} points in the dump, {count} in the scene file",
                    scene.objects[o].name,
                    truth.curves[t].1.shape[1]
                ),
                None => missing(o, "curve")?,
                _ => {}
            }
            curves.push(t);
        }
        let f = &truth.frames;
        let first = (!f.is_empty() && f.iter().enumerate().all(|(i, &v)| v == f[0] + i as f64)).then(|| f[0]);
        Ok(TruthFrames {
            truth,
            anim,
            layout,
            objects,
            bones,
            bone_counts,
            keys,
            key_counts,
            cameras,
            curves,
            curve_counts,
            first,
        })
    }

    fn index(&self, frame: f64) -> Result<usize> {
        let i = match self.first {
            Some(f0) => {
                let i = frame - f0;
                (i >= 0.0 && i.fract() == 0.0 && (i as usize) < self.truth.frames.len()).then_some(i as usize)
            }
            None => self.truth.frame_index(frame),
        };
        i.ok_or_else(|| anyhow!("truth: the dump has no frame {frame}"))
    }
}

fn mat(v: &[f32]) -> DMat4 {
    let mut m = [0.0; 16];
    for (o, &x) in m.iter_mut().zip(v) {
        *o = x as f64;
    }
    mat4_rows(&m)
}

impl Frames for TruthFrames<'_> {
    type State = Option<crate::anim::State>;

    fn layout(&self) -> &Layout {
        &self.layout
    }

    fn new_frame(&self) -> Frame {
        Frame {
            frame: 0.0,
            matrix_world: vec![DMat4::IDENTITY; self.objects.len()],
            hide_render: vec![false; self.objects.len()],
            bones: self.bone_counts.iter().map(|&n| vec![DMat4::IDENTITY; n]).collect(),
            shape_keys: self.key_counts.iter().map(|&n| vec![0.0; n]).collect(),
            cameras: vec![[0.0; 6]; self.cameras.len()],
            curves: self.curve_counts.iter().map(|&n| vec![[0.0; 4]; n]).collect(),
            influences: Vec::new(),
            slots: vec![0.0; self.anim.map_or(0, Animation::len)],
        }
    }

    fn state(&self) -> Self::State {
        self.anim.map(Animation::state)
    }

    fn frame(&self, state: &mut Self::State, frame: f64, out: &mut Frame) -> Result<()> {
        let f = self.index(frame)?;
        let t = self.truth;
        out.frame = frame;
        let mw = t.matrix_world.frame(f);
        let hr = t.hide_render.frame(f);
        for (i, o) in self.objects.iter().enumerate() {
            match *o {
                Some(j) => {
                    out.matrix_world[i] = mat(&mw[16 * j..16 * j + 16]);
                    out.hide_render[i] = hr[j] != 0.0;
                }
                None => {
                    out.matrix_world[i] = DMat4::NAN;
                    out.hide_render[i] = false;
                }
            }
        }
        for (b, m) in self.bones.iter().zip(&mut out.bones) {
            match b {
                Some((a, map)) => {
                    let src = t.armatures[*a].matrices.frame(f);
                    for (o, &j) in m.iter_mut().zip(map) {
                        *o = mat(&src[16 * j..16 * j + 16]);
                    }
                }
                None => m.fill(DMat4::NAN),
            }
        }
        for (k, v) in self.keys.iter().zip(&mut out.shape_keys) {
            match k {
                Some((s, map)) => {
                    let src = t.shape_keys[*s].values.frame(f);
                    for (o, &j) in v.iter_mut().zip(map) {
                        *o = src[j] as f64;
                    }
                }
                None => v.fill(f64::NAN),
            }
        }
        for (c, o) in self.cameras.iter().zip(&mut out.cameras) {
            match c {
                Some(c) => {
                    for (o, &x) in o.iter_mut().zip(t.cameras[*c].1.frame(f)) {
                        *o = x as f64;
                    }
                }
                None => *o = [f64::NAN; 6],
            }
        }
        for (c, o) in self.curves.iter().zip(&mut out.curves) {
            match c {
                Some(c) => {
                    for (o, p) in o.iter_mut().zip(t.curves[*c].1.frame(f).chunks_exact(4)) {
                        *o = [p[0] as f64, p[1] as f64, p[2] as f64, p[3] as f64];
                    }
                }
                None => o.fill([f64::NAN; 4]),
            }
        }
        if let (Some(anim), Some(st)) = (self.anim, state) {
            anim.eval_with(st, frame, &mut out.slots)?;
        }
        Ok(())
    }
}

/// Every scene object's index by name.
pub(crate) fn object_index(scene: &Scene) -> HashMap<&str, usize> {
    scene.objects.iter().enumerate().map(|(i, o)| (o.name.as_str(), i)).collect()
}

/// The evaluator as frames: its own layout, frames and per-thread state.
#[cfg(feature = "eval")]
impl Frames for crate::eval::Evaluator<'_> {
    type State = crate::eval::State;

    fn layout(&self) -> &Layout {
        crate::eval::Evaluator::layout(self)
    }

    fn new_frame(&self) -> Frame {
        crate::eval::Evaluator::new_frame(self)
    }

    fn state(&self) -> Self::State {
        crate::eval::Evaluator::state(self)
    }

    fn frame(&self, state: &mut Self::State, frame: f64, out: &mut Frame) -> Result<()> {
        self.eval_with(state, frame, out)
    }

    fn shown_cuts(&self, plan: &Plan) -> Result<Option<ShownCuts>> {
        ShownCuts::new(self, plan)
    }

    fn frame_shown(&self, cuts: &ShownCuts, state: &mut Self::State, prev: &mut Option<Arc<shown::Entry>>, frame: f64, out: &mut Frame) -> Result<()> {
        cuts.frame(self, state, prev, frame, out)
    }
}
