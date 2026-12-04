//! The evaluator: every object's `matrix_world` and every pose bone's matrix of a scene on a frame, in dependency
//! order, with the property store (`anim`) and the other outputs (`values`) around them.
//!
//! The order (`eval/order.rs`) has a node per object transform, per pose bone (its matrix from its parent and
//! channels, then its constraint stack) and per IK tree (the chains sharing a root bone, solved after their bones'
//! own constraints and after their targets and poles; the bones below a tree wait for it). Edges come from parents
//! (object, bone, `ARMATURE`), constraint targets and subtargets, IK targets and poles; a cycle is an `Err` naming
//! it. The order is built once in [`Evaluator::new`], stable by node index (objects in scene order, then each
//! armature's bones, then the trees).
//!
//! A frame, as Blender evaluates it:
//! - An object: its basis from its channels (`object::matrix_basis`), under its parent (`object::parent_matrix`
//!   times `matrix_parent_inverse`), then its constraints.
//! - A pose bone: `bone::pose_matrix` from its rest, its parent's final pose and its basis, then its constraints;
//!   a connected bone with constraints gets its head back where it was before them.
//! - A constraint (not muted, influence above 0, with a target where it needs one): the owner's matrix in its owner
//!   space and the target's in its target space (`conspace`; a bone target moved along the bone by `head_tail`),
//!   the constraint's result back in world space, then `conspace::blend` of the owner's world matrix before and
//!   after by the influence. A bone's stack runs in its armature's pose space; going to world space and back is the
//!   armature object's world matrix and its inverse (the same maps in exact arithmetic).
//! - An armature in `REST` position: every pose matrix is the bone's rest (`matrix_local`), no constraints, no IK.
//! - An IK tree (`ik::trees`, built once): solved by `ik::solve` from its bones' poses with every other constraint
//!   of their stacks applied (those after the IK too: the solve's result is final), the targets and poles in
//!   armature space, the influence inside the solve (not blended after it); a goal of influence 0 on a frame is left
//!   out. A later tree on the same root starts from an earlier one's result. [`Evaluator::ik_bones`] and
//!   [`Evaluator::ik_objects`] list what IK moves.

mod build;
mod ik;
mod order;

use anyhow::{Result, bail};

use crate::anim::{self, Animation};
use crate::bone::{self, ParentTransform};
use crate::con_copy;
use crate::con_track;
use crate::conspace::{self, BoneSpaces, ObjectSpaces, Space};
use crate::frame::{Frame, Layout, Unsupported};
use crate::math::{DMat4, DQuat, DVec3};
use crate::object::{self, BoneParent, Parent};
use crate::scene::Scene;
use crate::values::Values;

use build::{Arm, Con, ConKind, ObjParent, ObjectNode, RotSrc, Target};
use order::{Step, Tree};

/// A scene's evaluator: built once, then any number of frames, in parallel.
pub struct Evaluator<'a> {
    scene: &'a Scene,
    anim: Animation<'a>,
    values: Values,
    layout: Layout,
    unsupported: Vec<Unsupported>,
    objects: Vec<ObjectNode>,
    arms: Vec<Arm>,
    trees: Vec<Tree>,
    steps: Vec<Step>,
    ik_bones: Vec<Vec<bool>>,
    ik_objects: Vec<bool>,
}

/// A thread's scratch: the property store's key cursors and what a frame's later steps read of its earlier ones.
pub struct State {
    anim: anim::State,
    /// Per armature, per bone: the bone's parent transform this frame (its `LOCAL` space as a target).
    parent_tf: Vec<Vec<ParentTransform>>,
    /// Per object: its `LOCAL` space this frame.
    obj_space: Vec<ObjectSpaces>,
    /// Per armature: the inverse of its object's world matrix this frame.
    arm_inv: Vec<DMat4>,
    /// An IK tree's bones and goals, reused.
    ik_bones: Vec<crate::ik::Bone>,
    ik_goals: Vec<crate::ik::Goal>,
}

impl<'a> Evaluator<'a> {
    /// `strict`: the first `Unsupported` is an `Err` instead.
    pub fn new(scene: &'a Scene, strict: bool) -> Result<Evaluator<'a>> {
        let anim = Animation::new(scene)?;
        let values = Values::new(scene, &anim)?;
        let mut layout = values.layout().clone();
        layout.armatures = build::layout_armatures(scene);
        let built = build::build(scene, &anim, &layout.influences, &layout.armatures)?;
        let mut unsupported: Vec<Unsupported> = anim.unsupported().to_vec();
        unsupported.extend(values.unsupported().iter().cloned());
        unsupported.extend(built.unsupported);
        if !anim.transform_drivers().is_empty() {
            unsupported.push(Unsupported {
                what: format!("{} drivers", anim.transform_drivers().len()),
                why: "a driver variable reading a transform is not given by the evaluator yet".into(),
            });
        }
        let (objects, arms) = (built.objects, built.arms);
        let trees = order::trees(&arms)?;
        let mut ev = Evaluator {
            scene,
            anim,
            values,
            layout,
            unsupported,
            objects,
            arms,
            trees,
            steps: Vec::new(),
            ik_bones: Vec::new(),
            ik_objects: Vec::new(),
        };
        ev.check_trees();
        let ord = order::order(&ev.objects, &ev.arms, &ev.trees, &|s| ev.step_name(s))?;
        ev.steps = ord.steps;
        ev.ik_bones = ord.ik_bones;
        ev.ik_objects = ord.ik_objects;
        if strict {
            if let Some(u) = ev.unsupported.first() {
                bail!("{}: {}", u.what, u.why);
            }
        }
        Ok(ev)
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
        &self.ik_bones
    }

    /// Per scene object: whether IK moves it (it depends on an IK tree).
    pub fn ik_objects(&self) -> &[bool] {
        &self.ik_objects
    }

    /// How many IK trees the scene has.
    pub fn ik_trees(&self) -> usize {
        self.trees.len()
    }

    pub fn new_frame(&self) -> Frame {
        let mut f = self.values.new_frame();
        f.matrix_world = self.objects.iter().map(|o| o.saved).collect();
        f.bones = self.arms.iter().map(|a| vec![DMat4::IDENTITY; a.bones.len()]).collect();
        f.slots = vec![0.0; self.anim.len()];
        f
    }

    /// A thread's scratch for [`Evaluator::eval_with`].
    pub fn state(&self) -> State {
        let tf = ParentTransform { linear: DMat4::IDENTITY, origin: DMat4::IDENTITY, axis_scale: DVec3::ONE };
        State {
            anim: self.anim.state(),
            parent_tf: self.arms.iter().map(|a| vec![tf; a.bones.len()]).collect(),
            obj_space: self.objects.iter().map(|o| ObjectSpaces::Free(o.saved)).collect(),
            arm_inv: vec![DMat4::IDENTITY; self.arms.len()],
            ik_bones: Vec::new(),
            ik_goals: Vec::new(),
        }
    }

    /// One frame, whole (a new [`State`] each call: [`Evaluator::eval_with`] keeps one per thread).
    pub fn eval(&self, frame: f64, out: &mut Frame) -> Result<()> {
        self.eval_with(&mut self.state(), frame, out)
    }

    /// One frame, whole, with a thread's scratch. Allocates nothing but what `ik::solve` returns.
    pub fn eval_with(&self, st: &mut State, frame: f64, out: &mut Frame) -> Result<()> {
        out.frame = frame;
        self.anim.eval_with(&mut st.anim, frame, &mut out.slots)?;
        let slots = std::mem::take(&mut out.slots);
        let r = self.values.eval(&slots, out);
        out.slots = slots;
        r?;
        for &step in &self.steps {
            match step {
                Step::Object(o) => self.object(st, o, out)?,
                Step::Bone(a, b) => self.bone(st, a, b, out)?,
                Step::Tree(t) => self.solve_tree(st, t, out)?,
            }
        }
        self.values.hooks(&self.layout.armatures, out)
    }

    fn object(&self, st: &mut State, o: usize, out: &mut Frame) -> Result<()> {
        let n = &self.objects[o];
        let s = &out.slots;
        let v = |i: usize| n.ch[i].get(s);
        let v3 = |i: usize| DVec3::new(v(i), v(i + 1), v(i + 2));
        let q = |i: usize| DQuat::from_xyzw(v(i + 1), v(i + 2), v(i + 3), v(i));
        let c = object::Channels {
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
        };
        let basis = object::matrix_basis(&c);
        let (mut m, space) = match n.parent {
            None => (basis, ObjectSpaces::Free(basis)),
            Some(p) => {
                let pm = match p {
                    ObjParent::Object(i) => out.matrix_world[i],
                    ObjParent::Bone { object, arm, bone } => {
                        let b = &self.arms[arm].bones[bone];
                        object::parent_matrix(&Parent::Bone {
                            armature: out.matrix_world[object],
                            bone: BoneParent {
                                matrix: out.bones[arm][bone],
                                length: b.rest.length,
                                use_relative_parent: b.use_relative_parent,
                                matrix_local: b.rest.matrix_local,
                            },
                        })
                    }
                };
                let frame = pm * n.parent_inverse;
                // An object's LOCAL space under a bone is its armature OBJECT's (conspace's measure).
                let local = match p {
                    ObjParent::Bone { object, .. } => out.matrix_world[object] * n.parent_inverse,
                    ObjParent::Object(_) => frame,
                };
                (frame * basis, ObjectSpaces::Parented(local))
            }
        };
        st.obj_space[o] = space;
        for con in &n.constraints {
            let inf = con.influence.get(out);
            if inf <= 0.0 {
                continue;
            }
            let owner = conspace::convert_object(&space, &m, Space::World, con.owner_space)?;
            let target = self.target(st, out, con, None)?;
            let res = solve(con, &owner, &target)?;
            let new = conspace::convert_object(&space, &res, con.owner_space, Space::World)?;
            m = conspace::blend(&m, &new, inf);
        }
        out.matrix_world[o] = m;
        if let Some(a) = n.arm {
            st.arm_inv[a] = m.inverse();
        }
        Ok(())
    }

    fn bone(&self, st: &mut State, a: usize, b: usize, out: &mut Frame) -> Result<()> {
        let arm = &self.arms[a];
        let bn = &arm.bones[b];
        let parent = bn.parent.map(|p| bone::Parent { rest: &arm.bones[p].rest.matrix_local, pose: &out.bones[a][p] });
        let tf = ParentTransform::new(&bn.rest, parent);
        st.parent_tf[a][b] = tf;
        if arm.rest_position {
            out.bones[a][b] = bn.rest.matrix_local;
            return Ok(());
        }
        let s = &out.slots;
        let get3 = |x: &[build::Src; 3]| DVec3::new(x[0].get(s), x[1].get(s), x[2].get(s));
        let rotation = match &bn.rotation {
            RotSrc::Quaternion(x) => bone::Rotation::Quaternion([x[0].get(s), x[1].get(s), x[2].get(s), x[3].get(s)]),
            RotSrc::Euler(x, order) => bone::Rotation::Euler(get3(x), *order),
            RotSrc::AxisAngle(x) => bone::Rotation::AxisAngle(x[0].get(s), DVec3::new(x[1].get(s), x[2].get(s), x[3].get(s))),
        };
        let channels = bone::Channels { location: get3(&bn.location), rotation, scale: get3(&bn.scale) };
        let basis = bone::matrix_basis(&channels, bn.rest.connected);
        let mut pose = tf.apply(&basis);
        if bn.has_constraints {
            let head = pose.w_axis;
            let world = out.matrix_world[arm.object];
            let inv = st.arm_inv[a];
            let spaces = BoneSpaces { armature_world: world, rest: bn.rest.matrix_local, parent: tf };
            for con in &bn.constraints {
                let inf = con.influence.get(out);
                if inf <= 0.0 {
                    continue;
                }
                let owner = match con.owner_space {
                    Space::World => world * pose,
                    Space::Pose => pose,
                    s => conspace::convert_bone(&spaces, None, &pose, Space::Pose, s)?,
                };
                let target = self.target(st, out, con, Some(&bn.rest.matrix_local))?;
                let res = solve(con, &owner, &target)?;
                let new = match con.owner_space {
                    Space::World => inv * res,
                    Space::Pose => res,
                    s => conspace::convert_bone(&spaces, None, &res, s, Space::Pose)?,
                };
                pose = if inf >= 1.0 { new } else { inv * conspace::blend(&(world * pose), &(world * new), inf) };
            }
            if bn.rest.connected {
                pose.w_axis = head;
            }
        }
        out.bones[a][b] = pose;
        Ok(())
    }

    /// A constraint's target matrix in its target space. `owner_rest`: the owner bone's rest, for
    /// `LOCAL_OWNER_ORIENT` (`None` for an object owner).
    fn target(&self, st: &State, out: &Frame, con: &Con, owner_rest: Option<&DMat4>) -> Result<DMat4> {
        let Some(t) = con.target else { return Ok(DMat4::IDENTITY) };
        match t {
            Target::Object(i) => {
                let w = out.matrix_world[i];
                match con.target_space {
                    Space::World => Ok(w),
                    s => conspace::convert_object(&st.obj_space[i], &w, Space::World, s),
                }
            }
            Target::Bone { arm, bone, head_tail } => {
                let b = &self.arms[arm].bones[bone];
                let pose = &out.bones[arm][bone];
                let m = if con.kind.tracks() {
                    con_track::bone_target_matrix(pose, b.rest.length, head_tail, false)?
                } else {
                    con_copy::bone_target_at(pose, b.rest.length, head_tail, false, 0)?
                };
                let world = out.matrix_world[self.arms[arm].object];
                match con.target_space {
                    Space::World => Ok(world * m),
                    Space::Pose => Ok(m),
                    s => {
                        let spaces = BoneSpaces { armature_world: world, rest: b.rest.matrix_local, parent: st.parent_tf[arm][bone] };
                        conspace::convert_bone(&spaces, owner_rest, &m, Space::Pose, s)
                    }
                }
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
        }
    }
}

/// A constraint's result, in owner space, at influence 1.
fn solve(con: &Con, owner: &DMat4, target: &DMat4) -> Result<DMat4> {
    Ok(match &con.kind {
        ConKind::CopyTransforms(c) => con_copy::copy_transforms(owner, target, c),
        ConKind::CopyRotation(c, order) => con_copy::copy_rotation(owner, target, c, *order),
        ConKind::CopyLocation(c) => con_copy::copy_location(owner, target, c),
        ConKind::Transformation(c, order) => con_copy::transformation(owner, target, c, *order),
        ConKind::LimitRotation(c, order) => con_track::limit_rotation(owner, c, *order)?,
        ConKind::DampedTrack(track) => con_track::damped_track(owner, target.w_axis.truncate(), *track),
        ConKind::LockedTrack(track, lock) => con_track::locked_track(owner, target.w_axis.truncate(), *track, *lock),
        ConKind::TrackTo(track, up, z) => con_track::track_to(owner, target, *track, *up, *z),
    })
}
