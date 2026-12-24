//! The evaluator: every object's `matrix_world` and every pose bone's matrix of a scene on a frame, in dependency
//! order, with the property store (`anim`) and the other outputs (`values`) around them.
//!
//! The order (`eval/order.rs`) has a node per object transform, per pose bone (its matrix from its parent and
//! channels, then its constraint stack), per IK tree (the chains sharing a root bone, solved after their bones'
//! own constraints and after their targets and poles; the bones below a tree wait for it) and per driver that reads a
//! transform (`anim::Animation::transform_drivers`). Edges come from parents (object, bone, `ARMATURE`), constraint
//! targets and subtargets, IK targets and poles, a driver's targets and the slots it reads, and from a driver to
//! every node that reads the slot it writes (a channel, an influence); a cycle is an `Err` naming it. The order is
//! built once in [`Evaluator::new`], stable by node index (objects in scene order, then each armature's bones, then
//! the trees, then the drivers).
//!
//! A frame, as Blender evaluates it:
//! - The property store (`anim`): every slot (its transform drivers left at their stored values).
//! - The nodes in order:
//!   - An object: its basis from its channels under its parent and `matrix_parent_inverse`, formed in Blender's own
//!     32-bit arithmetic (`object::world_matrix_f32`, bit for bit Blender's) and widened exactly, so children chain on
//!     Blender's bits; then its constraints (in 64 bits, from that matrix; their spaces from the 64-bit frames).
//!   - A pose bone, in Blender's own 32-bit arithmetic (`bone::pose_matrix_f32` from the stored 32-bit rest, its
//!     parent's final pose and its basis; bit for bit Blender's): a bone with any constraint (even muted) goes to world
//!     space and back in 32 bits, each active constraint's spaces and blend in 32 bits (`conspace::convert_bone_f32`,
//!     `blend_f32`), the constraint's own maths in 64 bits from and back to 32; a connected bone with constraints gets
//!     its head back where it was before them. `Frame::bones` holds the 32-bit results (IK's rounded to 32 bits).
//!   - A constraint (not muted, influence above 0, valid, with a target where it needs one): the owner's matrix in
//!     its owner space and the target's in its target space (`conspace`; a bone target moved along the bone by
//!     `head_tail`), the constraint's result back in world space, then `conspace::blend` of the owner's world matrix
//!     before and after by the influence. A bone's stack runs in its armature's pose space; going to world space and
//!     back is the armature object's world matrix and its inverse (the same maps in exact arithmetic).
//!     Child Of (`con_more`) and Follow Path (`follow_path`) give the owner's WORLD matrix whatever its owner space
//!     (Follow Path reads the owner and its curve in world space). Follow Path's curve: the path of its first spline
//!     as saved, built once, its `eval_time` and the constraint's `offset_factor` / `offset` read from their slots
//!     (a curve whose points are animated or hooked: `Unsupported`, as are Child Of's `set_inverse_pending` and Limit
//!     Distance's `distance` 0, which Blender sets at a first evaluation).
//!   - An armature in `REST` position: every pose matrix is the bone's rest (`matrix_local`), no constraints, no IK.
//!   - An IK tree (`ik::trees`, built once): solved by `ik::solve` from its bones' poses with every other constraint
//!     of their stacks applied (those after the IK too: the solve's result is final), the targets and poles in
//!     armature space, the influence inside the solve (not blended after it); a goal of influence 0 on a frame
//!     stays in at influence 0. A later tree on the same root starts from an earlier one's result. [`Evaluator::ik_bones`] and
//!     [`Evaluator::ik_objects`] list what IK moves.
//!   - A transform driver: its targets as they stand (`shapes::Target`: an object's world matrix, its parent's
//!     `matrix_world @ matrix_parent_inverse`, its basis and channels; a bone's pose, its parent's, its basis and
//!     channels: a connected bone's location counts in its basis, as `pose_bone.matrix_basis`), into its slot.
//! - The other outputs (`values`: shape keys, influences, `hide_render`, cameras, curve points) from the slots, then
//!   the curves' hooks.
//!
//! A scoped evaluator ([`Evaluator::scoped`], a [`Scope`]) runs only the nodes the scope's objects and bones need
//! (and the transform drivers they or [`Scope::slots`] need) and only the part of the property store they read
//! (`anim::Animation::part`). It does NOT compute, and leaves as the caller's `Frame` holds them: the matrices of
//! objects and bones outside that closure; the slots none of them reads (unless in `Scope::slots`); `hide_render`,
//! shape keys, cameras, curve points (keyed or hooked) and `Frame::influences` (the constraints read their
//! influences from the slots).

mod build;
mod changes;
mod ik;
mod order;
mod still;

use std::sync::Arc;

use anyhow::{Result, anyhow, bail};
use rayon::prelude::*;

use crate::anim::{self, Animation};
use crate::bone::{self, InheritScale, Parent32, ParentTransform32};
use crate::con_copy;
use crate::con_more;
use crate::con_track;
use crate::follow_path;
use crate::conspace::{self, BoneSpaces32, ObjectSpaces, Space};
use crate::frame::{Frame, Layout, Unsupported};
use crate::math::{DMat4, DQuat, DVec3, RotationMode};
use glam::Mat4;
use crate::object::{self, BoneParent, Parent};
use crate::scene::{self, Scene, Val};
use crate::shapes;
use crate::values::Values;

use build::{Arm, BoneNode, Con, ConKind, ObjParent, ObjectNode, RotSrc, Target};
pub use changes::Changes;
pub use still::{Place, Walk};
use order::{DriverDeps, Graph, Reads, Step, Tree};

/// What a scoped evaluator computes: objects' `matrix_world`, armatures' every bone (and their `matrix_world`), single
/// bones; everything they depend on comes with them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Scope {
    pub objects: Vec<String>,
    pub armatures: Vec<String>,
    /// `(armature object, bone)`.
    pub bones: Vec<(String, String)>,
    /// Slots (`Animation::slot`) wanted besides: a scoped frame computes only the slots its matrices read, and these.
    pub slots: Vec<usize>,
}

impl Scope {
    /// From names as the command line gives them, comma-separated: an armature object's name is the armature (all
    /// its bones), another object's name the object, `ARMATURE/BONE` one bone. `Err` for a name that is none.
    pub fn parse(scene: &Scene, names: &str) -> Result<Scope> {
        let mut s = Scope::default();
        for name in names.split(',').map(str::trim).filter(|n| !n.is_empty()) {
            if let Some(o) = scene.objects.iter().find(|o| o.name == name) {
                if o.kind == "ARMATURE" {
                    s.armatures.push(name.to_string());
                } else {
                    s.objects.push(name.to_string());
                }
            } else if let Some((arm, bone)) = name.rsplit_once('/') {
                s.bones.push((arm.to_string(), bone.to_string()));
            } else {
                bail!("scope: no object '{name}' (a bone is ARMATURE/BONE)");
            }
        }
        Ok(s)
    }
}

/// A transform driver's target, resolved.
#[derive(Clone, Copy, Debug)]
enum DriverTarget {
    Object { o: usize, mode: RotationMode },
    Bone { a: usize, b: usize, mode: RotationMode, inherits_fully: bool },
}

struct Driver {
    targets: Vec<DriverTarget>,
    /// Off when a target is not one the evaluator gives (its slot then holds its stored value).
    run: bool,
}

/// A scene's evaluator: built once, then any number of frames, in parallel.
pub struct Evaluator<'a> {
    scene: &'a Scene,
    anim: Animation<'a>,
    values: Arc<Values>,
    layout: Arc<Layout>,
    unsupported: Arc<Vec<Unsupported>>,
    objects: Arc<Vec<ObjectNode>>,
    arms: Arc<Vec<Arm>>,
    trees: Arc<Vec<Tree>>,
    drivers: Arc<Vec<Driver>>,
    graph: Arc<Graph>,
    /// The steps a frame runs: all, or a scope's.
    steps: Arc<Vec<Step>>,
    /// A scope's part of the property store (`None`: the whole store, and the non-matrix outputs).
    part: Arc<Option<anim::Part>>,
    /// Objects outside Blender's depsgraph (their `hide_render` holds as saved) and shape-key datablocks only such
    /// objects use (their blocks hold as saved).
    held_objects: Arc<Vec<usize>>,
    held_keys: Arc<Vec<usize>>,
    /// Per object: its index in `kept` (`u32::MAX`: none).
    kept_of: Arc<Vec<u32>>,
    /// The objects a keyed `hide_viewport` hides on some frames (and nothing evaluated needs).
    kept: Arc<Vec<Kept>>,
    /// Per object: evaluated as its record has it, before the depsgraph's membership; in the scene but outside it
    /// (what [`Evaluator::derive`] decides again from).
    pre_live: Arc<Vec<bool>>,
    outside: Arc<Vec<bool>>,
    /// The scene's first frame: a hidden object's last shown frame is looked for no earlier.
    frame_start: i64,
    /// Per object: its 64-bit basis is read on a frame (its own constraints' spaces, or a constraint's target in its
    /// `LOCAL` space); else its `ObjectSpaces::Free` is not formed.
    basis_read: Arc<Vec<bool>>,
}

/// An object a keyed `hide_viewport` hides on some frames. Blender does not evaluate it on such a frame and keeps
/// whatever its last evaluation left, which depends on the session's history (the frames visited before). We define
/// it as its matrix on the last whole frame at or before this one (from the scene's first frame) where it is shown,
/// else its saved matrix: a function of the frame alone (the bake's rows of a hidden object on a hidden frame are
/// never drawn).
struct Kept {
    object: usize,
    hide: build::Src,
    /// What writes its `hide_viewport`.
    hide_part: anim::Part,
    /// It and what it depends on, and the part of the store they read.
    steps: Vec<Step>,
    part: anim::Part,
}

/// A thread's memory of a kept object: whole frames `(last, checked]` hide it (`last` shown, or none down to the
/// scene's first frame), and its matrix on frame `at`.
#[derive(Clone, Copy)]
struct KeptCache {
    checked: i64,
    last: Option<i64>,
    at: Option<i64>,
    matrix: DMat4,
    space: ObjectSpaces,
}

/// A thread's second, small evaluation (made on first use): kept objects' frames.
struct Aside {
    anim: anim::State,
    /// The `hide_viewport` slots scanned.
    slots: Vec<f64>,
    st: State,
    frame: Frame,
}

/// A part of an evaluator's frame ([`Evaluator::cut`]).
#[derive(Debug, Clone)]
pub struct Cut {
    steps: Vec<Step>,
    part: anim::Part,
    plan: still::Lazy,
}

impl Cut {
    /// How many nodes it runs (objects, bones, IK trees, transform drivers) and of the store (curves, NLA stacks,
    /// drivers).
    pub fn size(&self) -> (usize, (usize, usize, usize)) {
        (self.steps.len(), self.part.size())
    }

    /// The objects whose `matrix_world` it computes.
    pub fn objects(&self) -> impl Iterator<Item = usize> + '_ {
        self.steps.iter().filter_map(|s| if let Step::Object(o) = *s { Some(o) } else { None })
    }

    /// The bones whose matrix it computes: (armature in `Frame::bones`, bone).
    pub fn bones(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.steps.iter().filter_map(|s| if let Step::Bone(a, b) = *s { Some((a, b)) } else { None })
    }
}

/// A thread's scratch: the property store's key cursors and what a frame's later steps read of its earlier ones.
pub struct State {
    anim: anim::State,
    /// Per armature, per bone: the bone's parent transform this frame, in 32 bits (its `LOCAL` space as a target).
    parent_tf: Vec<Vec<ParentTransform32>>,
    /// Per object: its `LOCAL` space this frame.
    obj_space: Vec<ObjectSpaces>,
    /// Per armature: its object's world matrix in 32 bits and its 32-bit inverse (`bone::inverse_f32`) this frame.
    arm32: Vec<(Mat4, Mat4)>,
    /// An IK tree's goals and its result, reused.
    ik_goals: Vec<crate::ik::Goal>,
    ik_poses: Vec<Mat4>,
    /// The IK solver's memory, reused.
    ik: crate::ik::Batch,
    /// A driver's targets, reused.
    targets: Vec<shapes::Target>,
    kept: Vec<KeptCache>,
    aside: Option<Box<Aside>>,
}

impl<'a> Evaluator<'a> {
    /// `strict`: the first `Unsupported` is an `Err` instead.
    pub fn new(scene: &'a Scene, strict: bool) -> Result<Evaluator<'a>> {
        let anim = Animation::new(scene)?;
        let values = Values::new(scene, &anim)?;
        let mut layout = values.layout().clone();
        layout.armatures = build::layout_armatures(scene);
        let built = build::build(scene, &anim, &layout.armatures)?;
        // The store names each transform driver as left to the evaluator: here they run.
        let mut unsupported: Vec<Unsupported> = anim.unsupported().iter().filter(|u| u.why != anim::DEFERRED).cloned().collect();
        unsupported.extend(values.unsupported().iter().cloned());
        unsupported.extend(built.unsupported);
        let outside = built.outside;
        let pre_live = built.pre_live;
        for &o in &layout.armatures {
            if outside[o] {
                unsupported.push(Unsupported {
                    what: format!("armature '{}'", scene.objects[o].name),
                    why: "outside the depsgraph (disabled in viewports): Blender keeps its saved pose, which the scene file \
                          does not hold (its bones are evaluated)"
                        .into(),
                });
            }
        }
        let (held_objects, held_keys) = held(scene, &outside);
        let (objects, arms) = (built.objects, built.arms);
        let trees = order::trees(&arms)?;
        let drivers = Self::drivers(scene, &anim, &layout.armatures, &arms, &mut unsupported);
        let mut ev = Evaluator {
            scene,
            anim,
            values: Arc::new(values),
            layout: Arc::new(layout),
            unsupported: Arc::new(unsupported),
            objects: Arc::new(objects),
            arms: Arc::new(arms),
            trees: Arc::new(trees),
            drivers: Arc::new(drivers),
            graph: Arc::new(Graph::empty()),
            steps: Arc::default(),
            part: Arc::new(None),
            held_objects: Arc::new(held_objects),
            held_keys: Arc::new(held_keys),
            kept_of: Arc::default(),
            kept: Arc::default(),
            pre_live: Arc::new(pre_live),
            outside: Arc::new(outside),
            frame_start: scene.scene.frame_start as i64,
            basis_read: Arc::default(),
        };
        ev.check_trees();
        ev.finish()?;
        if strict {
            if let Some(u) = ev.unsupported.first() {
                bail!("{}: {}", u.what, u.why);
            }
        }
        Ok(ev)
    }

    /// An evaluator of a scope only: [`Evaluator::eval_with`] then computes the scope's matrices (and what they
    /// depend on) and nothing else; every other entry of the `Frame` keeps what it holds. `Err` for a name the scene
    /// does not have.
    pub fn scoped(scene: &'a Scene, strict: bool, scope: &Scope) -> Result<Evaluator<'a>> {
        Self::new(scene, strict)?.scope(scope)
    }

    /// [`Evaluator::scoped`] from this evaluator, without building one: everything but the steps and the store's
    /// part shared (`Arc`), the cut of this evaluator's order (as [`Evaluator::cut`]). Bit for bit the evaluator
    /// `scoped` builds for this evaluator's scene.
    pub fn scope(&self, scope: &Scope) -> Result<Evaluator<'a>> {
        let cut = self.cut(scope)?;
        Ok(Evaluator {
            scene: self.scene,
            anim: self.anim.clone(),
            values: self.values.clone(),
            layout: self.layout.clone(),
            unsupported: self.unsupported.clone(),
            objects: self.objects.clone(),
            arms: self.arms.clone(),
            trees: self.trees.clone(),
            drivers: self.drivers.clone(),
            graph: self.graph.clone(),
            steps: Arc::new(cut.steps),
            part: Arc::new(Some(cut.part)),
            held_objects: self.held_objects.clone(),
            held_keys: self.held_keys.clone(),
            kept_of: self.kept_of.clone(),
            kept: self.kept.clone(),
            pre_live: self.pre_live.clone(),
            outside: self.outside.clone(),
            frame_start: self.frame_start,
            basis_read: self.basis_read.clone(),
        })
    }

    /// This evaluator for `scene`, a later version of its scene (`set_keys`, `Scene::patch`), without building it
    /// again where that is proven to give the evaluator built whole. `None` (the caller builds whole) when the
    /// versions differ in anything but
    /// - F-curves' keys, handles, extrapolation and rounding flags (each curve keeping its path, its other settings
    ///   and whether it has keys): those curves are compiled again in their places of the property store;
    /// - objects' channels (location, rotations, scale, deltas) and saved `matrix_world` (every other field the same,
    ///   and no driver variable naming the object, whose stored value a variable may hold): their nodes' stored
    ///   channels and saved matrices, and their slots' stored values, are read again;
    /// - appended records (empties without data, cameras, actions, F-curves, collections, and the animation data of new
    ///   objects and of old objects that had none: an action at most), objects' collections, the collections and the
    ///   view layers: the new objects'
    ///   nodes are built, their action curves compiled and appended to the store (their slots appended: the slot list
    ///   is the whole build's by key, not by place), the depsgraph's membership is decided again over every object
    ///   and must leave each old one as it was, the values' tables and the order are built again (no old node
    ///   depends on a new one: old records keep their references), and nothing new may be noted; a new name the old
    ///   evaluator noted (a target it did not find) is `None`;
    /// - old objects' parents, constraints and poses (bones' channels, constraints, IK settings; `props` may differ in
    ///   the keys mirroring typed fields): their nodes built again, a changed pose's armature built again (bones whose
    ///   pose bone is unchanged keep their nodes), the store re-reading their stored values, the membership decided
    ///   again (every other object as it was), the IK trees again (noting what the old ones noted), the values'
    ///   tables shared when no object or slot is new and no rebuilt stack a curve names moved, the order again. `None`
    ///   when the old evaluator quoted such an object, a SINGLE_PROP variable names it, or the evaluator is scoped. An
    ///   old object given animation data is built again so (an armature with every bone).
    ///
    /// Records are compared, not trusted: a record replaced by an equal one changes nothing. Shared by `Arc` with
    /// this evaluator: the nodes, the IK trees, the transform drivers, the store's tables, and (with no appended or
    /// regrouped records) the order, the values' tables and the kept objects. A scoped evaluator keeps its steps and
    /// part. Its frames are bit for bit those of the evaluator built whole for `scene` (`tests/scene_patch.rs`).
    pub fn derive<'b>(&self, scene: &'b Scene) -> Option<Evaluator<'b>> {
        self.derive_cuts(scene).map(|(ev, _)| ev)
    }

    /// [`Evaluator::derive`], and whether a [`Cut`] of this evaluator is a cut of the derived one: so unless an old
    /// object's node was built again (its closure may hold new dependencies, its store part new slots).
    pub fn derive_cuts<'b>(&self, scene: &'b Scene) -> Option<(Evaluator<'b>, bool)> {
        fn prefix<T: PartialEq>(a: &[Arc<T>], b: &[Arc<T>]) -> bool {
            a.len() <= b.len() && a.iter().zip(b).all(|(x, y)| Arc::ptr_eq(x, y) || **x == **y)
        }
        fn same<T: PartialEq>(a: &[Arc<T>], b: &[Arc<T>]) -> bool {
            a.len() == b.len() && prefix(a, b)
        }
        // Which camera is the scene's, its markers, the frame it stands on and the texts it keeps (a build's tables) say
        // nothing an evaluator reads, unless a driver names the text.
        fn same_scene(a: &Scene, b: &Scene) -> bool {
            let (old, new) = (&a.scene, &b.scene);
            old == new || {
                let text = |v: Option<&Val>| matches!(v, None | Some(Val::Str(_)));
                let named = |k: &str| {
                    let q = format!("[{}]", crate::values::quote(k));
                    b.anim.iter().flat_map(|a| &a.drivers).flat_map(|d| &d.variables).flat_map(|v| &v.targets).any(|t| t.data_path.contains(&q))
                };
                let mut x = new.clone();
                x.camera.clone_from(&old.camera);
                x.markers.clone_from(&old.markers);
                x.frame_current = old.frame_current;
                let keys: std::collections::BTreeSet<&str> = new.custom.0.keys().chain(old.custom.0.keys()).map(|k| k.as_str()).collect();
                for k in keys {
                    let (is, was) = (new.custom.0.get(k), old.custom.0.get(k));
                    if is != was && text(is) && text(was) && !named(k) {
                        for (to, from) in [(&mut x.custom, &old.custom), (&mut x.custom_defaults, &old.custom_defaults)] {
                            match from.0.get(k) {
                                Some(v) => _ = to.0.set(k, v.clone()),
                                None => _ = to.0.remove(k),
                            }
                        }
                    }
                }
                x == *old
            }
        }
        let old = self.scene;
        if !(same(&old.armatures, &scene.armatures)
            && same(&old.meshes, &scene.meshes)
            && same(&old.shape_keys, &scene.shape_keys)
            && same(&old.curves, &scene.curves)
            && prefix(&old.cameras, &scene.cameras)
            && same(&old.lights, &scene.lights)
            && same(&old.worlds, &scene.worlds)
            && same(&old.materials, &scene.materials)
            && old.actions.len() <= scene.actions.len()
            && prefix(&old.anim, &scene.anim)
            && same_scene(old, scene)
            && old.fcurves.len() <= scene.fcurves.len()
            && old.objects.len() <= scene.objects.len()
            && old.collections.len() <= scene.collections.len())
        {
            return None;
        }
        // Actions given more curves at their ends: (action, how many it had).
        let mut longer: Vec<(&str, usize)> = Vec::new();
        for (a, b) in old.actions.iter().zip(&scene.actions) {
            if Arc::ptr_eq(a, b) || a == b {
                continue;
            }
            let mut x = (**b).clone();
            x.fcurves.clone_from(&a.fcurves);
            if x != **a || !b.fcurves.starts_with(&a.fcurves) {
                return None;
            }
            longer.push((&b.name, a.fcurves.len()));
        }
        // The old animation data that play them; not through strips.
        let mut extended: Vec<(usize, usize)> = Vec::new();
        if !longer.is_empty() {
            for (i, ad) in scene.anim[..old.anim.len()].iter().enumerate() {
                if !ad.nla_tracks.is_empty() {
                    return None;
                }
                if let Some(&(_, n)) = longer.iter().find(|l| ad.action.as_deref() == Some(l.0)) {
                    extended.push((i, n));
                }
            }
        }
        let grown = scene.objects.len() > old.objects.len()
            || scene.anim.len() > old.anim.len()
            || scene.actions.len() > old.actions.len()
            || scene.fcurves.len() > old.fcurves.len()
            || scene.cameras.len() > old.cameras.len()
            || !extended.is_empty();
        let mut regroup = !same(&old.collections, &scene.collections) || !same(&old.view_layers, &scene.view_layers);
        // Old curves: only what `set_keys` writes may differ.
        let mut curves = Vec::new();
        for (i, (a, b)) in old.fcurves.iter().zip(&scene.fcurves).enumerate() {
            if Arc::ptr_eq(a, b) || a == b {
                continue;
            }
            if (a.keys[1] > 0) != (b.keys[1] > 0) {
                return None;
            }
            let mut x = (**b).clone();
            x.keys = a.keys;
            x.ext = a.ext;
            x.own.clone_from(&a.own);
            x.extrapolation.clone_from(&a.extrapolation);
            x.discrete = a.discrete;
            x.integer = a.integer;
            if x != **a {
                return None;
            }
            curves.push(i);
        }
        // Old objects: their channels, saved matrix and collections (`objects`: their stored values read again), or
        // their parent, constraints and pose (`rebuilt`: their nodes and their armatures' built again).
        let quoted = |n: &str| {
            let q = format!("'{n}'");
            self.unsupported.iter().any(|u| u.what.contains(&q) || u.why.contains(&q)) || self.anim.ignored().iter().any(|s| s.contains(&q))
        };
        let mut objects = Vec::new();
        let mut rebuilt = Vec::new();
        let mut arms_of = Vec::new();
        for (o, (a, b)) in old.objects.iter().zip(&scene.objects).enumerate() {
            if Arc::ptr_eq(a, b) || a == b {
                continue;
            }
            // `props` mirrors typed fields: the channels and matrices (read by nothing: a path to a channel reads the
            // typed field, the matrices are not animatable) and the parent's (rebuilt with the node).
            let mut props: Vec<&str> = b.props.0.iter().filter(|(k, v)| a.props.0.get(k) != Some(*v)).map(|(k, _)| k.as_str()).collect();
            props.extend(a.props.0.keys().filter(|k| !b.props.0.contains_key(k)).map(|k| k.as_str()));
            if props.iter().any(|k| !MIRRORED.contains(k) && !PARENT.contains(k)) {
                return None;
            }
            let pose = a.pose != b.pose;
            if pose && !a.pose.as_ref().zip(b.pose.as_ref()).is_some_and(|(p, q)| rebuildable(p, q)) {
                return None;
            }
            let structural = pose
                || a.parent != b.parent
                || a.parent_type != b.parent_type
                || a.parent_bone != b.parent_bone
                || a.parent_vertices != b.parent_vertices
                || a.matrix_parent_inverse != b.matrix_parent_inverse
                || a.constraints != b.constraints;
            let channels = !(a.location == b.location
                && a.rotation_euler == b.rotation_euler
                && a.rotation_quaternion == b.rotation_quaternion
                && a.rotation_axis_angle == b.rotation_axis_angle
                && a.scale == b.scale
                && a.delta_location == b.delta_location
                && a.delta_rotation_euler == b.delta_rotation_euler
                && a.delta_rotation_quaternion == b.delta_rotation_quaternion
                && a.delta_scale == b.delta_scale
                && a.matrix_world == b.matrix_world);
            if a.collections != b.collections {
                regroup = true;
            }
            if !others_same(a, b) {
                return None;
            }
            // A driver variable naming it may hold a stored value of it.
            let vars = scene.anim.iter().flat_map(|ad| &ad.drivers).flat_map(|d| &d.variables);
            let names = |v: &scene::DriverVar| v.targets.iter().any(|t| t.id.as_ref().is_some_and(|id| id.name == b.name));
            if (channels || !props.is_empty()) && vars.clone().any(names) {
                return None;
            }
            if structural {
                // What it noted, or a path of it the store did not find, may be another.
                if vars.filter(|v| v.kind == "SINGLE_PROP").any(names) || quoted(&b.name) {
                    return None;
                }
                if let (true, Some(p), Some(q)) = (pose, &a.pose, &b.pose) {
                    let changed: Vec<bool> = p.bones.iter().zip(&q.bones).map(|(x, y)| x != y).collect();
                    arms_of.push((self.layout.armatures.iter().position(|&x| x == o)?, changed));
                }
                rebuilt.push(o);
            } else if channels {
                objects.push(o);
            }
        }
        // An old object given animation data (its first keys, written after this evaluator was built): its node, and
        // an armature's bones, take their channels' slots when they are built, so they are built again with the
        // slots appended; else they would keep evaluating their stored channels.
        // So are those whose action got more curves: of an armature, the bones these name.
        let given = extended.iter().copied().chain((old.anim.len()..scene.anim.len()).map(|i| (i, 0)));
        for (i, from) in given {
            let ad = &scene.anim[i];
            let vars = scene.anim.iter().flat_map(|ad| &ad.drivers).flat_map(|d| &d.variables);
            let named = |n: &str| {
                vars.clone().filter(|v: &&scene::DriverVar| v.kind == "SINGLE_PROP").any(|v| v.targets.iter().any(|t| t.id.as_ref().is_some_and(|id| id.name == n))) || quoted(n)
            };
            if ad.owner.collection != "objects" || ad.owner.embedded.is_some() {
                if i < old.anim.len() && named(&ad.owner.name) {
                    return None;
                }
                continue;
            }
            let Some(o) = old.objects.iter().position(|x| x.name == ad.owner.name) else { continue };
            if named(&scene.objects[o].name) {
                return None;
            }
            if let Some(p) = &scene.objects[o].pose {
                let keyed: std::collections::HashSet<&str> = scene.action(ad.action.as_deref().unwrap_or("")).map_or_else(
                    |_| Default::default(),
                    |a| a.fcurves[from.min(a.fcurves.len())..].iter().map(|&c| scene.fcurves[c].data_path.as_str()).collect(),
                );
                let hit = |b: &str| {
                    let q = format!("[{}]", crate::values::quote(b));
                    keyed.iter().any(|p| p.contains(&q))
                };
                let changed: Vec<bool> = p.bones.iter().map(|b| hit(&b.name)).collect();
                let a = self.layout.armatures.iter().position(|&x| x == o)?;
                match arms_of.iter_mut().find(|x| x.0 == a) {
                    Some((_, was)) => was.iter_mut().zip(changed).for_each(|(w, c)| *w |= c),
                    None => arms_of.push((a, changed)),
                }
            }
            if !rebuilt.contains(&o) {
                objects.retain(|&x| x != o);
                rebuilt.push(o);
            }
        }
        let owner = |o: &usize| scene.anim.iter().position(|ad| ad.owner.collection == "objects" && ad.owner.embedded.is_none() && ad.owner.name == scene.objects[*o].name);
        let owners: Vec<usize> = objects.iter().chain(&rebuilt).filter_map(owner).collect();
        let mut anim = self.anim.derive(scene, &curves, &owners)?;
        let mut nodes = self.objects.clone();
        if !objects.is_empty() {
            let n = Arc::make_mut(&mut nodes);
            for &o in &objects {
                let ob = &scene.objects[o];
                let mut k = 0;
                for (_, values) in build::object_channels(ob) {
                    for &v in values {
                        n[o].ch[k] = n[o].ch[k].with_value(v);
                        k += 1;
                    }
                }
                n[o].saved = crate::math::mat4_rows(&ob.matrix_world);
            }
        }
        if !(grown || regroup) && rebuilt.is_empty() {
            return Some((Evaluator {
                scene,
                anim,
                values: self.values.clone(),
                layout: self.layout.clone(),
                unsupported: self.unsupported.clone(),
                objects: nodes,
                arms: self.arms.clone(),
                trees: self.trees.clone(),
                drivers: self.drivers.clone(),
                graph: self.graph.clone(),
                steps: self.steps.clone(),
                part: self.part.clone(),
                held_objects: self.held_objects.clone(),
                held_keys: self.held_keys.clone(),
                kept_of: self.kept_of.clone(),
                kept: self.kept.clone(),
                pre_live: self.pre_live.clone(),
                outside: self.outside.clone(),
                frame_start: self.frame_start,
                basis_read: self.basis_read.clone(),
            }, true));
        }
        // A scope's closure may hold a rebuilt node's new dependencies.
        if !rebuilt.is_empty() && self.part.is_some() {
            return None;
        }
        // Appended, regrouped and rebuilt records.
        let new_objects = &scene.objects[old.objects.len()..];
        if new_objects.iter().any(|o| !(o.kind == "EMPTY" && o.data.is_none() || o.kind == "CAMERA") || o.pose.is_some()) {
            return None;
        }
        let names = new_objects.iter().map(|o| &o.name).chain(scene.actions[old.actions.len()..].iter().map(|a| &a.name));
        if names.chain(scene.collections[old.collections.len()..].iter().map(|c| &c.name)).any(|n| quoted(n)) {
            return None;
        }
        let from_slot = anim.len();
        anim.append(scene, old.anim.len(), &extended)?;
        let mut arms = self.arms.clone();
        let armatures = &self.layout.armatures;
        let built =
            build::extend(scene, &anim, armatures, &mut arms, &arms_of, &nodes, &self.pre_live, &self.outside, from_slot, &rebuilt, &owners).ok()??;
        // The values' tables read the objects' kinds, data, `hide_render` and constraint stacks (an animated
        // influence: its constraint's place in its stack, its stored influence), the shape keys, cameras and curves,
        // and the slots: with no new object or slot, and no rebuilt object whose animation names a constraint unless
        // its stacks only grew at their ends (the old evaluator found every named constraint: at the same place,
        // the same record), they are the old ones.
        let grew = |a: &[scene::Constraint], b: &[scene::Constraint]| a.len() <= b.len() && a == &b[..a.len()];
        let reads_stack = |&o: &usize| {
            let (a, b) = (&old.objects[o], &scene.objects[o]);
            let stacks_grew = grew(&a.constraints, &b.constraints)
                && a.pose.as_ref().zip(b.pose.as_ref()).is_none_or(|(p, q)| p.bones.iter().zip(&q.bones).all(|(x, y)| grew(&x.constraints, &y.constraints)));
            !stacks_grew && owner(&o).is_some_and(|ad| paths(scene, &scene.anim[ad]).any(|p| p.contains("constraints[")))
        };
        // New objects alone, that read nothing and that nothing reads, with animation of their own: a cut's cameras.
        let alone = rebuilt.is_empty()
            && extended.is_empty()
            && self.part.is_none()
            && new_objects.iter().all(|o| o.parent.is_none() && o.constraints.is_empty())
            && scene.anim[old.anim.len()..].iter().all(|a| {
                let new = match a.owner.collection.as_str() {
                    "objects" => new_objects.iter().any(|o| o.name == a.owner.name),
                    "cameras" => scene.cameras[old.cameras.len()..].iter().any(|c| c.name == a.owner.name),
                    _ => false,
                };
                new && a.owner.embedded.is_none() && a.drivers.is_empty() && a.nla_tracks.is_empty()
            })
            && built.objects[old.objects.len()..].iter().all(|n| n.hide.is_none());
        let (values, layout) = if !grown && anim.len() == from_slot && !rebuilt.iter().any(reads_stack) {
            (self.values.clone(), self.layout.clone())
        } else {
            let values = if alone { self.values.with_objects(scene, &anim, old.objects.len()) } else { Values::new(scene, &anim) }.ok()?;
            if values.unsupported() != self.values.unsupported() {
                return None;
            }
            let mut layout = values.layout().clone();
            layout.armatures.clone_from(armatures);
            (Arc::new(values), Arc::new(layout))
        };
        // Rebuilt armatures: the trees again, and what the old and the new trees note must be the same.
        let trees = if arms_of.is_empty() {
            self.trees.clone()
        } else {
            let mut was = (*self.trees).clone();
            was.iter_mut().for_each(|t| t.solve = true);
            let (_, noted) = self.trees_noted(old, self.anim.clone(), self.arms.clone(), was);
            let (trees, now) = self.trees_noted(scene, anim.clone(), arms.clone(), order::trees(&arms).ok()?);
            if noted != now {
                return None;
            }
            trees
        };
        let (held_objects, held_keys) = held(scene, &built.outside);
        let mut ev = Evaluator {
            scene,
            anim,
            values,
            layout,
            unsupported: self.unsupported.clone(),
            objects: Arc::new(built.objects),
            arms,
            trees,
            drivers: self.drivers.clone(),
            graph: Arc::new(Graph::empty()),
            steps: Arc::default(),
            part: Arc::new(None),
            held_objects: Arc::new(held_objects),
            held_keys: Arc::new(held_keys),
            kept_of: Arc::default(),
            kept: Arc::default(),
            pre_live: Arc::new(built.pre_live),
            outside: Arc::new(built.outside),
            frame_start: self.frame_start,
            basis_read: Arc::default(),
        };
        if alone {
            let live: Vec<bool> = ev.objects[old.objects.len()..].iter().map(|n| n.live).collect();
            let with = |v: &[u32]| [v, &vec![u32::MAX; live.len()]].concat();
            ev.graph = Arc::new(self.graph.with_objects(&live));
            ev.steps = Arc::new(ev.graph.steps());
            ev.kept_of = Arc::new(with(&self.kept_of));
            ev.kept = self.kept.clone();
            ev.basis_read = Arc::new([&self.basis_read[..], &vec![false; live.len()]].concat());
            return Some((ev, true));
        }
        ev.finish().ok()?;
        if self.part.is_some() {
            ev.steps = self.steps.clone();
            ev.part = self.part.clone();
        }
        Some((ev, rebuilt.is_empty()))
    }

    /// `trees` of the armatures `arms` and what [`Evaluator::check_trees`] notes of them (and turns off).
    fn trees_noted<'s>(&self, scene: &'s Scene, anim: Animation<'s>, arms: Arc<Vec<Arm>>, trees: Vec<Tree>) -> (Arc<Vec<Tree>>, Arc<Vec<Unsupported>>) {
        let mut ev = Evaluator {
            scene,
            anim,
            values: self.values.clone(),
            layout: self.layout.clone(),
            unsupported: Arc::default(),
            objects: self.objects.clone(),
            arms,
            trees: Arc::new(trees),
            drivers: self.drivers.clone(),
            graph: self.graph.clone(),
            steps: self.steps.clone(),
            part: self.part.clone(),
            held_objects: self.held_objects.clone(),
            held_keys: self.held_keys.clone(),
            kept_of: self.kept_of.clone(),
            kept: self.kept.clone(),
            pre_live: self.pre_live.clone(),
            outside: self.outside.clone(),
            frame_start: self.frame_start,
            basis_read: self.basis_read.clone(),
        };
        ev.check_trees();
        (ev.trees, ev.unsupported)
    }

    /// The order and the kept objects, from the nodes.
    fn finish(&mut self) -> Result<()> {
        let reads = self.reads();
        let deps: Vec<DriverDeps> = self
            .anim
            .transform_drivers()
            .iter()
            .zip(self.drivers.iter())
            .map(|(t, d)| DriverDeps {
                slot: t.slot,
                targets: if d.run { d.targets.iter().map(|x| x.target()).collect() } else { Vec::new() },
                reads: t.reads.clone(),
            })
            .collect();
        let r = Reads { objects: &reads.0, bones: &reads.1, trees: &reads.2 };
        self.graph = Arc::new(order::graph(&self.objects, &self.arms, &self.trees, &deps, &r, &|s| self.step_name(s))?);
        self.steps = Arc::new(self.graph.steps());
        let hides: Vec<(usize, build::Src)> = self.objects.iter().enumerate().filter(|(_, n)| n.live).filter_map(|(o, n)| Some((o, n.hide?))).collect();
        let (rank, parts) = (self.graph.ranks(), self.anim.parts());
        let one = |(seen, need): &mut (Vec<bool>, anim::Need), &(object, hide): &(usize, build::Src)| {
            let steps = self.graph.closure_by(&rank, &[object], seen);
            let part = parts.part(self.slots_of(&steps), need);
            Kept { object, hide, hide_part: parts.part(hide.slot(), need), steps, part }
        };
        let kept: Vec<Kept> = hides.par_iter().map_init(Default::default, one).collect();
        let mut kept_of = vec![u32::MAX; self.objects.len()];
        kept.iter().enumerate().for_each(|(i, k)| kept_of[k.object] = i as u32);
        self.kept_of = Arc::new(kept_of);
        self.kept = Arc::new(kept);
        let mut basis_read: Vec<bool> = self.objects.iter().map(|n| !n.constraints.is_empty()).collect();
        let cons = self.objects.iter().flat_map(|n| &n.constraints).chain(self.arms.iter().flat_map(|a| a.bones.iter().flat_map(|b| &b.constraints)));
        for con in cons {
            if let Some(Target::Object(t)) = con.target {
                if con.target_space != Space::World {
                    basis_read[t] = true;
                }
            }
        }
        self.basis_read = Arc::new(basis_read);
        Ok(())
    }

    /// What a scope needs of this evaluator's frame ([`Evaluator::eval_cut`]): the closure of its objects', bones'
    /// and slots' nodes and the part of the property store they read, as [`Evaluator::scoped`] cuts its own. `Err`
    /// for a name the scene does not have.
    pub fn cut(&self, scope: &Scope) -> Result<Cut> {
        let scene = self.scene;
        let object = |name: &str| scene.objects.iter().position(|o| o.name == name).ok_or_else(|| anyhow!("scope: no object '{name}'"));
        let arm = |name: &str| -> Result<usize> {
            let o = object(name)?;
            self.layout.armatures.iter().position(|&x| x == o).ok_or_else(|| anyhow!("scope: '{name}' is not an armature of the scene"))
        };
        let mut wanted = Vec::new();
        for name in &scope.objects {
            wanted.push(object(name)?);
        }
        for name in &scope.armatures {
            let a = arm(name)?;
            wanted.push(self.arms[a].object);
            wanted.extend((0..self.arms[a].bones.len()).map(|b| self.graph.final_bone(a, b)));
        }
        for (name, bone) in &scope.bones {
            let a = arm(name)?;
            let pose = scene.objects[self.arms[a].object].pose.as_ref().unwrap();
            let b = pose.bones.iter().position(|p| &p.name == bone).ok_or_else(|| anyhow!("scope: armature '{name}' has no bone '{bone}'"))?;
            wanted.push(self.graph.final_bone(a, b));
        }
        for &s in &scope.slots {
            if let Some(i) = self.anim.transform_drivers().iter().position(|d| d.slot == s) {
                wanted.push(self.graph.driver(i));
            }
        }
        let steps = self.graph.closure(&wanted);
        let mut slots = self.slots_of(&steps);
        slots.extend_from_slice(&scope.slots);
        Ok(Cut { part: self.anim.part(slots), steps, plan: Default::default() })
    }

    /// A cut of this (whole) evaluator's frame on `frame`: the cut's slots and the matrices of its steps, each as
    /// [`Evaluator::eval_with`] computes it; every other entry of `out` keeps what it holds.
    pub fn eval_cut(&self, cut: &Cut, st: &mut State, frame: f64, out: &mut Frame) -> Result<()> {
        out.frame = frame;
        self.anim.eval_part(&cut.part, &mut st.anim, frame, &mut out.slots)?;
        self.run(st, &cut.steps, frame, out, true)
    }

    /// The slots `steps` read.
    fn slots_of(&self, steps: &[Step]) -> Vec<usize> {
        let mut slots = Vec::new();
        for &s in steps {
            match s {
                Step::Object(_) | Step::Bone(..) | Step::Tree(_) => self.read_by(s, &mut slots),
                Step::Driver(i) => {
                    let d = &self.anim.transform_drivers()[i];
                    slots.push(d.slot);
                    slots.extend_from_slice(&d.reads);
                    for t in &self.drivers[i].targets {
                        // What the target's channels read (its basis and channels are the driver's to read).
                        match *t {
                            DriverTarget::Object { o, .. } => self.read_by(Step::Object(o), &mut slots),
                            DriverTarget::Bone { a, b, .. } => self.read_by(Step::Bone(a, b), &mut slots),
                        }
                    }
                }
            }
        }
        slots
    }

    /// The transform drivers' targets resolved; a target the evaluator does not give is an `Unsupported`.
    fn drivers(scene: &Scene, anim: &Animation, armatures: &[usize], arms: &[Arm], unsupported: &mut Vec<Unsupported>) -> Vec<Driver> {
        let mut out = Vec::new();
        for td in anim.transform_drivers() {
            let mut targets = Vec::new();
            let mut why = None;
            for t in &td.targets {
                let ob = &scene.objects[t.object];
                let r = match t.bone {
                    None => RotationMode::from_blender(&ob.rotation_mode).map(|mode| DriverTarget::Object { o: t.object, mode }),
                    Some(b) => match armatures.iter().position(|&x| x == t.object) {
                        None => Err(anyhow!("a bone of '{}', which is not an armature of the scene", ob.name)),
                        Some(a) => {
                            let pb = &ob.pose.as_ref().unwrap().bones[b];
                            let rest = &arms[a].bones[b].rest;
                            let inherits_fully = rest.inherit_rotation && rest.inherit_scale == InheritScale::Full && rest.local_location;
                            if t.local && !inherits_fully {
                                Err(anyhow!(
                                    "reads bone '{}' in its local space, which does not inherit its parent fully: not implemented",
                                    pb.name
                                ))
                            } else {
                                RotationMode::from_blender(&pb.rotation_mode).map(|mode| DriverTarget::Bone { a, b, mode, inherits_fully })
                            }
                        }
                    },
                };
                match r {
                    Ok(x) => targets.push(x),
                    Err(e) => why = Some(format!("{e:#} (its stored value holds)")),
                }
            }
            if let Some(why) = &why {
                unsupported.push(Unsupported { what: td.what.clone(), why: why.clone() });
            }
            out.push(Driver { targets, run: why.is_none() });
        }
        out
    }

    /// Adds the slots the node of an object, a bone or a tree reads.
    fn read_by(&self, s: Step, v: &mut Vec<usize>) {
        let cons = |cs: &[Con], v: &mut Vec<usize>| {
            for c in cs {
                v.extend(c.influence.slot());
                if let ConKind::FollowPath(f) = &c.kind {
                    v.extend([f.offset_factor, f.offset, f.eval_time].iter().filter_map(|s| s.slot()));
                }
            }
        };
        match s {
            Step::Object(o) => {
                let n = &self.objects[o];
                v.extend(n.ch.iter().chain(&n.hide).filter_map(|s| s.slot()));
                cons(&n.constraints, v);
            }
            Step::Bone(a, b) => {
                let bn = &self.arms[a].bones[b];
                let rot: &[build::Src] = match &bn.rotation {
                    RotSrc::Quaternion(x) | RotSrc::AxisAngle(x) => x,
                    RotSrc::Euler(x, _) => x,
                };
                v.extend(bn.location.iter().chain(rot).chain(&bn.scale).filter_map(|s| s.slot()));
                cons(&bn.constraints, v);
            }
            Step::Tree(t) => {
                let t = &self.trees[t];
                v.extend(t.ik.goals.iter().filter_map(|&(k, _)| self.arms[t.arm].iks[k].influence.slot()));
            }
            Step::Driver(_) => {}
        }
    }

    /// The slots each node reads: per object, per arm and bone, per tree.
    fn reads(&self) -> (Vec<Vec<usize>>, Vec<Vec<Vec<usize>>>, Vec<Vec<usize>>) {
        let of = |s: Step| {
            let mut v = Vec::new();
            self.read_by(s, &mut v);
            v
        };
        (
            (0..self.objects.len()).map(|o| of(Step::Object(o))).collect(),
            self.arms.iter().enumerate().map(|(a, arm)| (0..arm.bones.len()).map(|b| of(Step::Bone(a, b))).collect()).collect(),
            (0..self.trees.len()).map(|t| of(Step::Tree(t))).collect(),
        )
    }

    /// The property store (its slots index `Frame::slots`, the same for a scoped evaluator).
    pub fn anim(&self) -> &Animation<'a> {
        &self.anim
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    pub fn unsupported(&self) -> &[Unsupported] {
        &self.unsupported
    }

    pub fn scene(&self) -> &'a Scene {
        self.scene
    }

    /// Per armature of the layout, per bone: whether IK moves it (a tree's bone, or a bone that depends on a tree).
    pub fn ik_bones(&self) -> &[Vec<bool>] {
        &self.graph.ik_bones
    }

    /// Per scene object: whether IK moves it (it depends on an IK tree).
    pub fn ik_objects(&self) -> &[bool] {
        &self.graph.ik_objects
    }

    /// Of the objects `of`, those a keyed `hide_viewport` has hidden on every frame so far, on the evaluated frame `out`:
    /// where their channels put them. (One that has shown stands where it last did.)
    pub fn place_kept(&self, st: &mut State, of: &[u32], frame: f64, out: &mut Frame) -> Result<()> {
        for &k in of.iter().filter_map(|&o| self.kept_of.get(o as usize)).filter(|&&k| k != u32::MAX) {
            if st.kept[k as usize].last.is_none() {
                self.run(st, &self.kept[k as usize].steps, frame, out, false)?;
            }
        }
        Ok(())
    }

    /// An object its keyed `hide_viewport` hides since the scene's first frame stands where a new object does, at the
    /// origin, until it first shows, whatever its saved matrix. (A build's walks read it there; a hidden collider
    /// then touches nothing.)
    pub fn unshown_as_made(&mut self) {
        self.unshown_at(|_| DMat4::IDENTITY);
    }

    /// The same where its saved matrix says: a saved scene's walk.
    pub fn unshown_as_saved(&mut self) {
        let scene = self.scene;
        self.unshown_at(|o| crate::math::mat4_rows(&scene.objects[o].matrix_world));
    }

    fn unshown_at(&mut self, at: impl Fn(usize) -> DMat4) {
        if self.kept.iter().any(|k| self.objects[k.object].saved != at(k.object)) {
            let objects = Arc::make_mut(&mut self.objects);
            for k in self.kept.iter() {
                objects[k.object].saved = at(k.object);
            }
        }
    }

    /// Whether a frame depends on the frames before it, so that one `Frame` must walk the frames in order: nothing
    /// does today (an object hidden on a frame by its keyed `hide_viewport` keeps its matrix of its last shown frame,
    /// computed from that frame). A rule that kept state from one evaluation to the next (a simulation, a cache that
    /// Blender fills as it plays) would.
    pub fn walks_in_order(&self) -> bool {
        false
    }

    /// Per scene object: whether its matrix is Blender's arithmetic alone (`object::world_matrix_f32`, bit for bit
    /// Blender's): evaluated, no active constraint and not under a bone, up its chain of object parents.
    pub fn exact_objects(&self) -> Vec<bool> {
        let mut exact = vec![false; self.objects.len()];
        for &s in &self.graph_steps_objects() {
            let n = &self.objects[s];
            exact[s] = n.constraints.is_empty()
                && match n.parent {
                    None => true,
                    Some(ObjParent::Object(p)) => exact[p],
                    Some(ObjParent::Bone { .. }) => false,
                };
        }
        exact
    }

    /// Per armature of the layout, per bone: whether its pose is Blender's arithmetic alone (bit for bit Blender's):
    /// no active constraint, not moved by IK, its parent's likewise, its armature object [`Evaluator::exact_objects`].
    pub fn exact_bones(&self) -> Vec<Vec<bool>> {
        let objects = self.exact_objects();
        self.arms
            .iter()
            .enumerate()
            .map(|(a, arm)| {
                let mut exact = vec![false; arm.bones.len()];
                for (b, bn) in arm.bones.iter().enumerate() {
                    exact[b] = objects[arm.object]
                        && bn.constraints.is_empty()
                        && !self.graph.ik_bones[a][b]
                        && bn.parent.is_none_or(|p| exact[p]);
                }
                exact
            })
            .collect()
    }

    /// The evaluated objects in order (parents first).
    fn graph_steps_objects(&self) -> Vec<usize> {
        self.graph.steps().into_iter().filter_map(|s| if let Step::Object(o) = s { Some(o) } else { None }).collect()
    }

    /// How many IK trees the scene has.
    pub fn ik_trees(&self) -> usize {
        self.trees.len()
    }

    /// What a frame runs: (objects, bones, IK trees, transform drivers) of the order, and of the property store
    /// (curves, NLA stacks, drivers) for a scope (`None` for the whole store).
    pub fn work(&self) -> ([usize; 4], Option<(usize, usize, usize)>) {
        let mut n = [0; 4];
        for s in self.steps.iter() {
            n[match s {
                Step::Object(_) => 0,
                Step::Bone(..) => 1,
                Step::Tree(_) => 2,
                Step::Driver(_) => 3,
            }] += 1;
        }
        (n, self.part.as_ref().as_ref().map(|p| p.size()))
    }

    pub fn new_frame(&self) -> Frame {
        let mut f = self.values.new_frame();
        f.matrix_world = self.objects.iter().map(|o| o.saved).collect();
        f.bones = self.arms.iter().map(|a| vec![DMat4::IDENTITY; a.bones.len()]).collect();
        f.slots = (0..self.anim.len()).map(|s| self.anim.stored(s)).collect();
        f
    }

    /// A thread's scratch for [`Evaluator::eval_with`].
    pub fn state(&self) -> State {
        let tf = ParentTransform32 { linear: Mat4::IDENTITY, origin: Mat4::IDENTITY, axis_scale: glam::Vec3::ONE };
        State {
            anim: self.anim.state(),
            parent_tf: self.arms.iter().map(|a| vec![tf; a.bones.len()]).collect(),
            obj_space: self.objects.iter().map(|o| ObjectSpaces::Free(o.saved)).collect(),
            // An armature object outside the depsgraph keeps its saved matrix.
            arm32: self.arms.iter().map(|a| Self::world32(&self.objects[a.object].saved)).collect(),
            ik_goals: Vec::new(),
            ik_poses: Vec::new(),
            ik: Default::default(),
            targets: Vec::new(),
            kept: vec![
                KeptCache { checked: i64::MIN, last: None, at: None, matrix: DMat4::IDENTITY, space: ObjectSpaces::Free(DMat4::IDENTITY) };
                self.kept.len()
            ],
            aside: None,
        }
    }

    /// One frame (a new [`State`] each call: [`Evaluator::eval_with`] keeps one per thread).
    pub fn eval(&self, frame: f64, out: &mut Frame) -> Result<()> {
        self.eval_with(&mut self.state(), frame, out)
    }

    /// One frame (whole, or the scope's), with a thread's scratch. Allocates nothing but what `ik::solve` returns.
    pub fn eval_with(&self, st: &mut State, frame: f64, out: &mut Frame) -> Result<()> {
        self.eval_store(st, frame, out)?;
        self.eval_after_store(None, st, frame, out)
    }

    /// A frame's property store alone into `out.slots` (whole, or the scope's): where [`Evaluator::eval_with`]
    /// begins.
    pub fn eval_store(&self, st: &mut State, frame: f64, out: &mut Frame) -> Result<()> {
        out.frame = frame;
        match &*self.part {
            None => self.anim.eval_with(&mut st.anim, frame, &mut out.slots),
            Some(p) => self.anim.eval_part(p, &mut st.anim, frame, &mut out.slots),
        }
    }

    /// [`Evaluator::eval_store`] as far as a cut reads it; every other slot keeps what `out` holds.
    pub fn eval_store_of(&self, cut: &Cut, st: &mut State, frame: f64, out: &mut Frame) -> Result<()> {
        out.frame = frame;
        self.anim.eval_part(&cut.part, &mut st.anim, frame, &mut out.slots)
    }

    /// The rest of [`Evaluator::eval_with`] after [`Evaluator::eval_store`]: the steps (every one, or `cut`'s: every
    /// other matrix keeps what `out` holds), the outputs that are not matrices ([`Evaluator::eval_outputs`]), the
    /// curves' hooks.
    pub fn eval_after_store(&self, cut: Option<&Cut>, st: &mut State, frame: f64, out: &mut Frame) -> Result<()> {
        let steps: &[Step] = match cut {
            Some(c) => &c.steps,
            None => &self.steps,
        };
        self.run(st, steps, frame, out, true)?;
        if self.part.is_some() {
            return Ok(());
        }
        self.eval_outputs(out)?;
        self.values.hooks(&self.layout.armatures, out)
    }

    /// `hide_render`, shape keys, cameras, influences and the curves' points before their hooks, from `out.slots`
    /// (a transform driver's slot as the steps left it); nothing for a scoped evaluator.
    pub fn eval_outputs(&self, out: &mut Frame) -> Result<()> {
        if self.part.is_some() {
            return Ok(());
        }
        let slots = std::mem::take(&mut out.slots);
        let r = self.values.eval(&slots, out);
        out.slots = slots;
        r?;
        for &o in self.held_objects.iter() {
            out.hide_render[o] = self.scene.objects[o].hide_render;
        }
        for &k in self.held_keys.iter() {
            for (v, b) in out.shape_keys[k].iter_mut().zip(&self.scene.shape_keys[k].blocks) {
                *v = b.value;
            }
        }
        Ok(())
    }

    fn object_channels(&self, n: &ObjectNode, s: &[f64]) -> object::Channels {
        let v = |i: usize| n.ch[i].get(s);
        let v3 = |i: usize| DVec3::new(v(i), v(i + 1), v(i + 2));
        let q = |i: usize| DQuat::from_xyzw(v(i + 1), v(i + 2), v(i + 3), v(i));
        object::Channels {
            location: v3(0),
            rotation_mode: n.mode,
            rotation_euler: v3(3),
            rotation_quaternion: q(6),
            rotation_axis_angle: [v(10), v(11), v(12), v(13)],
            scale: v3(14),
            delta_location: v3(17),
            delta_rotation_euler: v3(20),
            delta_rotation_quaternion: q(23),
            delta_scale: v3(27),
        }
    }

    fn bone_channels(bn: &BoneNode, s: &[f64]) -> bone::Channels {
        let get3 = |x: &[build::Src; 3]| DVec3::new(x[0].get(s), x[1].get(s), x[2].get(s));
        let rotation = match &bn.rotation {
            RotSrc::Quaternion(x) => bone::Rotation::Quaternion([x[0].get(s), x[1].get(s), x[2].get(s), x[3].get(s)]),
            RotSrc::Euler(x, order) => bone::Rotation::Euler(get3(x), *order),
            RotSrc::AxisAngle(x) => bone::Rotation::AxisAngle(x[0].get(s), DVec3::new(x[1].get(s), x[2].get(s), x[3].get(s))),
        };
        bone::Channels { location: get3(&bn.location), rotation, scale: get3(&bn.scale) }
    }
    /// `steps` on `frame` (the slots they read already in `out`); `kept`: hide kept objects on their hidden frames.
    fn run(&self, st: &mut State, steps: &[Step], frame: f64, out: &mut Frame, kept: bool) -> Result<()> {
        for (i, &step) in steps.iter().enumerate() {
            if let Some(&next) = steps.get(i + 2) {
                self.prefetch(next, out);
            }
            self.step(st, step, frame, out, kept)?;
        }
        Ok(())
    }

    #[inline]
    fn step(&self, st: &mut State, step: Step, frame: f64, out: &mut Frame, kept: bool) -> Result<()> {
        match step {
            Step::Object(o) => self.object(st, o, out, kept),
            Step::Bone(a, b) => self.bone(st, a, b, out),
            Step::Tree(t) => self.solve_tree(st, t, out),
            Step::Driver(i) => self.driver(st, i, frame, out),
        }
    }

    /// Asks the cache for a later step's node and what it writes (its memory is read once a frame: from the
    /// last-level cache, else).
    #[inline]
    fn prefetch(&self, step: Step, out: &Frame) {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            let lines = |p: *const u8, bytes: usize| {
                for k in (0..bytes).step_by(64) {
                    // SAFETY: a prefetch is a hint: it reads nothing and faults on nothing.
                    unsafe { _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(k) as *const i8) };
                }
            };
            match step {
                Step::Object(o) => lines((&self.objects[o]) as *const ObjectNode as *const u8, std::mem::size_of::<ObjectNode>()),
                Step::Bone(a, b) => {
                    lines((&self.arms[a].bones[b]) as *const BoneNode as *const u8, std::mem::size_of::<BoneNode>());
                    lines((&out.bones[a][b]) as *const DMat4 as *const u8, std::mem::size_of::<DMat4>());
                }
                _ => {}
            }
        }
    }

    fn aside(&self) -> Box<Aside> {
        Box::new(Aside { anim: self.anim.state(), slots: self.new_frame().slots, st: self.state(), frame: self.new_frame() })
    }

    /// Kept object `k` on a frame that hides it: its matrix on its last shown whole frame (see [`Kept`]).
    fn keep(&self, st: &mut State, k: usize, out: &mut Frame) -> Result<()> {
        let kp = &self.kept[k];
        let o = kp.object;
        let f = out.frame.floor() as i64;
        let aside = st.aside.get_or_insert_with(|| self.aside());
        let c = &mut st.kept[k];
        if f < self.frame_start {
            c.checked = i64::MIN;
            c.last = None;
        } else {
            let shown = |aside: &mut Aside, j: i64| -> Result<bool> {
                self.anim.eval_part(&kp.hide_part, &mut aside.anim, j as f64, &mut aside.slots)?;
                Ok(kp.hide.get(&aside.slots) == 0.0)
            };
            let known = c.checked != i64::MIN && c.last.is_none_or(|m| m <= f);
            if known && f >= c.checked {
                // Frames after those known, upward.
                for j in c.checked + 1..=f {
                    if shown(aside, j)? {
                        c.last = Some(j);
                    }
                }
                c.checked = f;
            } else if !(known && f < c.checked) {
                // Anew, downward.
                c.last = None;
                for j in (self.frame_start..=f).rev() {
                    if shown(aside, j)? {
                        c.last = Some(j);
                        break;
                    }
                }
                c.checked = f;
            }
        }
        match c.last {
            None => {
                c.matrix = self.objects[o].saved;
                c.space = ObjectSpaces::Free(c.matrix);
                c.at = None;
            }
            Some(m) if c.at != Some(m) => {
                aside.frame.frame = m as f64;
                self.anim.eval_part(&kp.part, &mut aside.st.anim, m as f64, &mut aside.frame.slots)?;
                self.run(&mut aside.st, &kp.steps, m as f64, &mut aside.frame, false)?;
                c.matrix = aside.frame.matrix_world[o];
                c.space = aside.st.obj_space[o];
                c.at = Some(m);
            }
            Some(_) => {}
        }
        out.matrix_world[o] = c.matrix;
        st.obj_space[o] = c.space;
        if let Some(a) = self.objects[o].arm {
            st.arm32[a] = Self::world32(&c.matrix);
        }
        Ok(())
    }

    fn object(&self, st: &mut State, o: usize, out: &mut Frame, kept: bool) -> Result<()> {
        let n = &self.objects[o];
        if kept && n.hide.is_some_and(|h| h.get(&out.slots) != 0.0) {
            // Not evaluated on this frame (its keyed `hide_viewport`): its last shown frame's matrix.
            return self.keep(st, self.kept_of[o] as usize, out);
        }
        let ch = self.object_channels(n, &out.slots);
        // The 64-bit basis only where a space reads it (its trigonometry is the object's dearest part).
        let basis = if self.basis_read[o] { object::matrix_basis(&ch) } else { DMat4::IDENTITY };
        let parent = n.parent.map(|p| match p {
            ObjParent::Object(i) => Parent::Object(out.matrix_world[i]),
            ObjParent::Bone { object, arm, bone } => {
                let b = &self.arms[arm].bones[bone];
                Parent::Bone {
                    armature: out.matrix_world[object],
                    bone: BoneParent {
                        matrix: out.bones[arm][bone],
                        length: b.rest.length,
                        use_relative_parent: b.use_relative_parent,
                        matrix_local: b.rest.matrix_local,
                    },
                }
            }
        });
        // The matrix as Blender forms it, bit for bit (its 32-bit arithmetic: `object::world_matrix_f32`), widened
        // exactly, so that children chain on its very bits; the 64-bit frames below are the constraints' spaces.
        let mut m = object::world_matrix_f32(&object::matrix_basis_f32(&ch), parent.as_ref().map(|p| (p, &n.parent_inverse))).as_dmat4();
        let space = match (n.parent, &parent) {
            (Some(p), Some(pm)) => {
                // An object's LOCAL space under a bone is its armature OBJECT's (conspace's measure).
                ObjectSpaces::Parented(match p {
                    ObjParent::Bone { object, .. } => out.matrix_world[object] * n.parent_inverse,
                    ObjParent::Object(_) => object::parent_matrix(pm) * n.parent_inverse,
                })
            }
            _ => ObjectSpaces::Free(basis),
        };
        st.obj_space[o] = space;
        for con in &n.constraints {
            let inf = con.influence.get(&out.slots);
            if inf <= 0.0 {
                continue;
            }
            let target = self.target(st, out, con, None)?;
            let new = if con.owner_space == Space::World && !con.kind.world_result() {
                // Its owner is its world matrix: Blender's 32-bit forms where a kind has one.
                solve32(con, &m.as_mat4(), &target, &out.slots)?.as_dmat4()
            } else {
                let owner = conspace::convert_object(&space, &m, Space::World, con.owner_space)?;
                let res = solve(con, &owner, &target.as_dmat4(), &out.slots)?;
                if con.kind.world_result() { res } else { conspace::convert_object(&space, &res, con.owner_space, Space::World)? }
            };
            m = if inf >= 1.0 { new } else { conspace::blend_f32(&m.as_mat4(), &new.as_mat4(), inf as f32).as_dmat4() };
        }
        out.matrix_world[o] = m;
        if let Some(a) = n.arm {
            st.arm32[a] = Self::world32(&m);
        }
        Ok(())
    }

    /// An armature object's world matrix in 32 bits and its 32-bit inverse.
    fn world32(m: &DMat4) -> (Mat4, Mat4) {
        let w = m.as_mat4();
        (w, bone::inverse_f32(&w))
    }

    /// A pose bone in Blender's own 32-bit arithmetic (bit for bit Blender's where its inputs are): its basis, its
    /// parent transform from the stored 32-bit rest; a bone with any constraint (even muted or at influence 0) goes
    /// to world space and back (`W pose`, then `W⁻¹ ·` the result, `W⁻¹` Blender's 32-bit inverse), each active
    /// constraint's owner and target converted in 32 bits (`conspace::convert_bone_f32`), its own maths in 64 bits
    /// from and back to 32 bits, the blend in 32 bits (`conspace::blend_f32`); a connected bone then gets its
    /// location back. `Frame::bones` holds the 32-bit results widened exactly.
    fn bone(&self, st: &mut State, a: usize, b: usize, out: &mut Frame) -> Result<()> {
        let arm = &self.arms[a];
        let bn = &arm.bones[b];
        let parent_pose = bn.parent.map(|p| out.bones[a][p].as_mat4());
        let parent = bn.parent.zip(parent_pose.as_ref()).map(|(p, pose)| Parent32 { rest: &arm.bones[p].rest32, pose });
        let tf = ParentTransform32::new(&bn.rest32, parent);
        st.parent_tf[a][b] = tf;
        if arm.rest_position {
            out.bones[a][b] = bn.rest.matrix_local;
            return Ok(());
        }
        let basis = bone::matrix_basis_f32(&Self::bone_channels(bn, &out.slots), bn.rest.connected);
        let mut pose = tf.apply(&basis);
        if bn.has_constraints {
            let head = pose.w_axis;
            let (w, wi) = st.arm32[a];
            let spaces = BoneSpaces32 { armature_world: w, armature_world_inverse: wi, rest: bn.rest32.matrix_local, parent: tf };
            let mut world = bone::mul_f32(&w, &pose);
            for con in &bn.constraints {
                let inf = con.influence.get(&out.slots);
                if inf <= 0.0 {
                    continue;
                }
                let owner = conspace::convert_bone_f32(&spaces, None, &world, Space::World, con.owner_space)?;
                let target = self.target(st, out, con, Some(&bn.rest32.matrix_local))?;
                let res = solve32(con, &owner, &target, &out.slots)?;
                let new = if con.kind.world_result() { res } else { conspace::convert_bone_f32(&spaces, None, &res, con.owner_space, Space::World)? };
                world = if inf >= 1.0 { new } else { conspace::blend_f32(&world, &new, inf as f32) };
            }
            pose = bone::mul_f32(&wi, &world);
            if bn.rest.connected {
                pose.w_axis = head;
            }
        }
        out.bones[a][b] = pose.as_dmat4();
        Ok(())
    }

    /// Transform driver `i`: its targets as they stand now, into its slot.
    fn driver(&self, st: &mut State, i: usize, frame: f64, out: &mut Frame) -> Result<()> {
        let d = &self.drivers[i];
        if !d.run {
            return Ok(());
        }
        st.targets.clear();
        for t in &d.targets {
            let x = self.driver_target(&st.obj_space, *t, out);
            st.targets.push(x);
        }
        self.anim.eval_transform_driver(i, &mut st.anim, frame, &st.targets, &mut out.slots)
    }

    /// A transform driver's target as it stands in `out` (`obj_space`: the frame's objects' `LOCAL` spaces).
    fn driver_target(&self, obj_space: &[ObjectSpaces], t: DriverTarget, out: &Frame) -> shapes::Target {
        match t {
            DriverTarget::Object { o, mode } => {
                let c = self.object_channels(&self.objects[o], &out.slots);
                shapes::Target::Object(shapes::ObjectTarget {
                    world: out.matrix_world[o],
                    parent: match obj_space[o] {
                        ObjectSpaces::Parented(p) => Some(p),
                        ObjectSpaces::Free(_) => None,
                    },
                    basis: object::matrix_basis(&c),
                    location: c.location,
                    rotation_mode: mode,
                    euler: c.rotation_euler,
                })
            }
            DriverTarget::Bone { a, b, mode, inherits_fully } => {
                let arm = &self.arms[a];
                let bn = &arm.bones[b];
                let c = Self::bone_channels(bn, &out.slots);
                shapes::Target::Bone(shapes::BoneTarget {
                    armature_world: out.matrix_world[arm.object],
                    pose: out.bones[a][b],
                    rest: bn.rest.matrix_local,
                    parent: bn.parent.map(|p| (out.bones[a][p], arm.bones[p].rest.matrix_local)),
                    basis: bone::matrix_basis(&c, false),
                    location: c.location,
                    rotation_mode: mode,
                    euler: match c.rotation {
                        bone::Rotation::Euler(e, _) => e,
                        _ => DVec3::ZERO,
                    },
                    inherits_fully,
                })
            }
        }
    }

    /// `anim.driver_variables()[i]`'s value on the frame `out` holds when its source is a transform
    /// (`anim::VarSource::Transform`): its targets as the driver step reads them, from the frame's final matrices and
    /// `st` (the thread's state after [`Evaluator::eval_with`] of that frame). A whole evaluator's frame only. `Err`
    /// for another source, or a driver whose targets the evaluator does not give.
    pub fn transform_variable(&self, st: &State, out: &Frame, i: usize) -> Result<f64> {
        let v = self.anim.driver_variables().get(i).ok_or_else(|| anyhow!("no driver variable {i}"))?;
        let anim::VarSource::Transform { driver, var } = v.source else { bail!("driver variable {i} does not read a transform") };
        let d = &self.drivers[driver];
        if !d.run {
            bail!("{}: its targets are not the evaluator's", self.anim.transform_drivers()[driver].what);
        }
        let targets: Vec<shapes::Target> = d.targets.iter().map(|t| self.driver_target(&st.obj_space, *t, out)).collect();
        self.anim.transform_variable_value(driver, var, &targets)
    }

    /// A constraint's target matrix in its target space, in 32 bits (an object's spaces formed in 64 bits, rounded).
    /// `owner_rest`: the owner bone's rest, for `LOCAL_OWNER_ORIENT` (`None` for an object owner).
    fn target(&self, st: &State, out: &Frame, con: &Con, owner_rest: Option<&Mat4>) -> Result<Mat4> {
        let Some(t) = con.target else { return Ok(Mat4::IDENTITY) };
        match t {
            Target::Object(i) => {
                let w = out.matrix_world[i];
                Ok(match con.target_space {
                    Space::World => w,
                    s => conspace::convert_object(&st.obj_space[i], &w, Space::World, s)?,
                }
                .as_mat4())
            }
            Target::Bone { arm, bone, head_tail } => {
                let b = &self.arms[arm].bones[bone];
                // The point along the bone in 32 bits, taken to world space and converted from there (as Blender
                // converts a bone target: a POSE-space target is `W⁻¹ (W t)`).
                let pose = out.bones[arm][bone].as_mat4();
                let t = con_copy::bone_target_at_f32(&pose, b.rest32.length, head_tail as f32, false, 0)?;
                let (w, wi) = st.arm32[arm];
                let spaces = BoneSpaces32 { armature_world: w, armature_world_inverse: wi, rest: b.rest32.matrix_local, parent: st.parent_tf[arm][bone] };
                conspace::convert_bone_f32(&spaces, owner_rest, &bone::mul_f32(&w, &t), Space::World, con.target_space)
            }
        }
    }

    fn step_name(&self, s: Step) -> String {
        match s {
            Step::Object(o) => format!("object '{}'", self.scene.objects[o].name),
            Step::Bone(a, b) => format!(
                "bone '{}' of '{}'",
                self.scene.objects[self.arms[a].object].pose.as_ref().unwrap().bones[b].name,
                self.scene.objects[self.arms[a].object].name
            ),
            Step::Tree(t) => {
                let tree = &self.trees[t];
                format!("the IK tree {t} of {}", self.step_name(Step::Bone(tree.arm, tree.ik.bones[0])))
            }
            Step::Driver(i) => self.anim.transform_drivers()[i].what.clone(),
        }
    }
}

impl DriverTarget {
    /// The node it reads.
    fn target(&self) -> Target {
        match *self {
            DriverTarget::Object { o, .. } => Target::Object(o),
            DriverTarget::Bone { a, b, .. } => Target::Bone { arm: a, bone: b, head_tail: 0.0 },
        }
    }
}

/// A constraint's result at influence 1 from 32-bit matrices, in Blender's own 32-bit arithmetic for the kinds that
/// have it (`con_copy`'s and `con_track`'s `*_f32`), else in 64 bits rounded back.
fn solve32(con: &Con, owner: &Mat4, target: &Mat4, slots: &[f64]) -> Result<Mat4> {
    Ok(match &con.kind {
        ConKind::CopyTransforms(c) => con_copy::copy_transforms_f32(owner, target, c),
        ConKind::CopyRotation(c, order) => con_copy::copy_rotation_f32(owner, target, c, *order),
        ConKind::CopyLocation(c) => con_copy::copy_location_f32(owner, target, c),
        ConKind::Transformation(c, order) => con_copy::transformation_f32(owner, target, c, *order),
        ConKind::LimitRotation(c, order) => con_track::limit_rotation_f32(owner, c, *order)?,
        ConKind::DampedTrack(track) => con_track::damped_track_f32(owner, target.w_axis.truncate(), *track),
        ConKind::LockedTrack(track, lock) => con_track::locked_track_f32(owner, target.w_axis.truncate(), *track, *lock),
        ConKind::TrackTo(track, up, z) => con_track::track_to_f32(owner, target, *track, *up, *z),
        _ => solve(con, &owner.as_dmat4(), &target.as_dmat4(), slots)?.as_mat4(),
    })
}

/// A constraint's result at influence 1: in owner space, or in world space for [`ConKind::world_result`].
fn solve(con: &Con, owner: &DMat4, target: &DMat4, slots: &[f64]) -> Result<DMat4> {
    Ok(match &con.kind {
        ConKind::CopyTransforms(c) => con_copy::copy_transforms(owner, target, c),
        ConKind::CopyRotation(c, order) => con_copy::copy_rotation(owner, target, c, *order),
        ConKind::CopyLocation(c) => con_copy::copy_location(owner, target, c),
        ConKind::Transformation(c, order) => con_copy::transformation(owner, target, c, *order),
        ConKind::LimitRotation(c, order) => con_track::limit_rotation(owner, c, *order)?,
        ConKind::DampedTrack(track) => con_track::damped_track(owner, target.w_axis.truncate(), *track),
        ConKind::LockedTrack(track, lock) => con_track::locked_track(owner, target.w_axis.truncate(), *track, *lock),
        ConKind::TrackTo(track, up, z) => con_track::track_to(owner, target, *track, *up, *z),
        ConKind::ChildOf(c, target_order, owner_order) => con_more::child_of(owner, target, c, *target_order, *owner_order)?,
        ConKind::LimitLocation(c) => con_more::limit_location(owner, c),
        ConKind::LimitScale(c) => con_more::limit_scale(owner, c),
        ConKind::CopyScale(c) => con_more::copy_scale(owner, target, c),
        ConKind::LimitDistance(c) => con_more::limit_distance(owner, target, c)?,
        ConKind::FollowPath(f) => {
            let con = follow_path::FollowPath { offset_factor: f.offset_factor.get(slots), offset: f.offset.get(slots), ..f.con };
            let time = follow_path::PathTime { eval_time: f.eval_time.get(slots), path_duration: f.path_duration, use_path_clamp: f.use_path_clamp };
            follow_path::follow_path(owner, target, f.path.as_ref(), &con, &time)
        }
    })
}

/// An object's `props` that mirror its typed channels and its matrices: read by nothing (a path to a channel reads
/// the typed field; the matrices are not animatable).
const MIRRORED: [&str; 14] = [
    // (its box: the evaluator reads neither)
    "dimensions",
    "bound_box",
    "location",
    "rotation_euler",
    "rotation_quaternion",
    "rotation_axis_angle",
    "scale",
    "delta_location",
    "delta_rotation_euler",
    "delta_rotation_quaternion",
    "delta_scale",
    "matrix_world",
    "matrix_basis",
    "matrix_local",
];

/// An object's `props` that mirror its parent's typed fields (read by its node only).
const PARENT: [&str; 3] = ["parent", "parent_type", "parent_bone"];

/// The paths an animation data's curves and drivers write (its action's, its NLA strips' actions', its drivers').
fn paths<'s>(scene: &'s Scene, ad: &'s scene::AnimData) -> impl Iterator<Item = &'s str> + 's {
    let actions = ad.action.iter().chain(ad.nla_tracks.iter().flat_map(|t| &t.strips).filter_map(|s| s.action.as_ref()));
    let curves = actions.filter_map(|a| scene.action(a).ok()).flat_map(|a| a.fcurves.iter().copied());
    curves.chain(ad.drivers.iter().map(|d| d.fcurve)).map(|c| scene.fcurves[c].data_path.as_str())
}

/// Whether two records of an object are the same in every field [`Evaluator::derive`] does not take apart: all but
/// the channels, the saved matrix, the collections, `props` (compared by the caller), the parent's fields, the
/// constraints and the pose. Every field is named: a new one must be placed here.
fn others_same(a: &scene::Object, b: &scene::Object) -> bool {
    let scene::Object {
        name,
        kind,
        data,
        parent: _,
        parent_type: _,
        parent_bone: _,
        parent_vertices: _,
        in_scene,
        collections: _,
        material_slots,
        rotation_mode,
        location: _,
        rotation_euler: _,
        rotation_quaternion: _,
        rotation_axis_angle: _,
        scale: _,
        delta_location: _,
        delta_rotation_euler: _,
        delta_rotation_quaternion: _,
        delta_scale: _,
        matrix_parent_inverse: _,
        matrix_world: _,
        hide_render,
        hide_viewport,
        constraints: _,
        modifiers,
        pose,
        custom,
        custom_ranges,
        custom_defaults,
        props: _,
    } = a;
    *name == b.name
        && *kind == b.kind
        && *data == b.data
        && *in_scene == b.in_scene
        && *material_slots == b.material_slots
        && *rotation_mode == b.rotation_mode
        && *hide_render == b.hide_render
        && *hide_viewport == b.hide_viewport
        && *modifiers == b.modifiers
        && pose.is_some() == b.pose.is_some()
        && *custom == b.custom
        && *custom_ranges == b.custom_ranges
        && *custom_defaults == b.custom_defaults
}

/// Whether a pose `q` replacing `p` is one [`Evaluator::derive`] builds its armature again for: the same bones by
/// name, with the same rotation modes (what drivers and other constraints' targets read of them) and ID properties
/// (what the store reads of them besides their channels); their channels, constraints and IK settings may differ.
fn rebuildable(p: &scene::Pose, q: &scene::Pose) -> bool {
    p.bones.len() == q.bones.len()
        && p.bones.iter().zip(&q.bones).all(|(a, b)| {
            a.name == b.name
                && a.rotation_mode == b.rotation_mode
                && a.custom == b.custom
                && a.custom_ranges == b.custom_ranges
                && a.custom_defaults == b.custom_defaults
                && a.mmd_bone == b.mmd_bone
        })
}

/// The objects outside the depsgraph (their `hide_render` holds as saved), and the shape-key datablocks only such
/// objects use.
fn held(scene: &Scene, outside: &[bool]) -> (Vec<usize>, Vec<usize>) {
    let held_objects: Vec<usize> = (0..outside.len()).filter(|&o| outside[o]).collect();
    let held_keys = (0..scene.shape_keys.len())
        .filter(|&k| {
            let Some(user) = &scene.shape_keys[k].user else { return false };
            let mut users = scene.objects.iter().enumerate().filter(|(_, o)| o.in_scene && o.data.as_deref() == Some(user.name.as_str()));
            let mut any = false;
            users.all(|(o, _)| {
                any = true;
                outside[o]
            }) && any
        })
        .collect::<Vec<usize>>();
    (held_objects, held_keys)
}
