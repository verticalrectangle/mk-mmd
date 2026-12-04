//! Inverse kinematics: a chain of bones brought to a target (and a pole), as Blender's IK constraint solves it
//! (`ik_type = COPY_POSE`, the standard solver). [`trees`] groups an armature's IK constraints into the trees Blender
//! solves, in its order; [`solve`] solves one tree from its bones' poses before IK and gives their poses after.
//!
//! The method is the one Blender's solver is known to use: the Jacobian of the chain ends' positions against the
//! bones' turns about their own axes, stepped by the selectively damped least squares of Buss and Kim (2005), a bone
//! that would leave its limits held there while the step is solved again. Measured against Blender 4.2.3, it also:
//! - works in the frame of the root's parent (its rotation, columns normalised, at the root's head), scaled so that
//!   the tree's bones (lengths and offsets) sum to 1; a goal of each step is at most half the mean extent of its
//!   chain's bones away (the error is cut to that); a step is 80% of the damped one, each singular direction damped
//!   to at most pi/4 times N/M (Buss and Kim's), and the whole step scaled by pi/4 / (pi/4 + its largest turn) when
//!   that is over pi/4; it stops at a step whose largest turn is under 1e-3 rad once 11 iterations are done, or at
//!   `iterations`. Short of convergence its answer is not the exact one: a chain's end stops up to ~0.1 mm short.
//! - picks each bone's joint from its locks, and the joint changes the start pose: all three axes locked, the bone
//!   does not turn and comes out at its REST rotation relative to its parent (its posed rotation, its constraints'
//!   included, is dropped: the bench's locked arm twist bones lose theirs); one axis free, an angle about it read from
//!   the pose as an Euler angle (the other turns dropped); x and z free, a swing (the twist about y dropped); y with x
//!   or z, a bend then a twist about y, the bend axis turned by the twist of the last step taken (none before the
//!   first).
//! - limits a free joint's x and z as the x and z of its swing's quaternion (`sin(angle / 2)` of the limits), both
//!   together as an ellipse when both are limited, and y as its twist; a limit on one axis only of a two-axis swing
//!   does nothing; a joint clamped on x or z is held on both for the rest of the step.
//! - turns the whole tree about its root once, before the iterations, for a pole: so that the root's posed x axis
//!   turned by `pole_angle` about its y (`x cos a + z sin a`) faces the pole across the line from the root to the
//!   goal, and the line from the root to the chain's end lies on the line to the goal; the iterations do not hold
//!   the bend in that plane after. A pole only counts when the tree has a single position goal.
//! - takes the influence into the solve: without a pole, the goal is moved from the end's place before IK toward
//!   the target by the influence and solved for fully; with a pole, each bone's solved turn is slerped from none by
//!   it. An influence of 0 still makes a tree: its goal holds its chain's end where it was (the other chains of the
//!   tree solve around it).
//! - gives a bone's matrix as its matrix relative to its parent's before IK, under its parent's after, turned by the
//!   solve as if its scale were its y scale all round (x and z get theirs back after).
//! - normalises several goals' weights to sum 1; solves a longer chain over a shorter one on the same root as a
//!   tree of its own, after the shorter's, from where the shorter left their shared bones ([`trees`]).
//!
//! How close (tests/ik.rs): synthetic cases (chains of 1 to 4 bones, poles, every lock combination, limits,
//! stiffness, influence, `use_tail` off, scaled bones, trees) within 3e-5 of Blender's matrices, but a hinge knee
//! asked to fold its target onto its hip, which never settles (Blender's answer and ours are two moments of the same
//! swing: 5e-2 apart). The scene's four kinds of chains (one bone, 100 and 50 iterations; a thigh and a limited
//! knee; an upper arm, a locked twist bone and a forearm with a pole), every chain on 22 frames: within 1.4e-4 for
//! armatures within 5 m of the world's origin and 9.5e-5 at 100 m, and up to 4.2e-4 (end 7.9e-5 m) at 400 to 431 m:
//! Blender computes the goal in world space in 32-bit floats (0.03 mm apart there), and the same rig moved 430 m
//! from the origin moves Blender's own answer by up to 4.2e-4. Ours is the solve in armature space, without that.
//!
//! Where Blender's answer itself is sensitive (measured in Blender on the scene): the stopping rule is a threshold, so
//! a solve whose last step's largest turn lands within ~1.5% of 1e-3 rad stops a step earlier or later depending on
//! the last bits. The scene's worst near the origin (a limited knee held still for a while, frames 650.. and
//! 2820..): from Blender's own inputs ours stops one step after Blender (last step 1.0064e-3 and 1.0153e-3 rad):
//! 2.1e-4 and 2.3e-4 at the knee (5.4e-4 at the toe tip it carries); stopped one step earlier, 1.4e-4 and 7.6e-5.
//! The arm with a pole 100 m out (frame 1985): one 32-bit step of the goal there (7.6e-6 m) moves Blender's own
//! forearm by 5.8e-5 and, through the wrist's Copy Rotation, Copy Location and Limit Rotation, its wrist and fingers
//! by 2.5e-3; a 1e-6 m nudge of the leg goal moves Blender's thigh and knee by 1.8e-6 (no amplification there).
//! A limited knee can also stand at a fork between reaching the goal and stopping short of it
//! (`scene_chain2_leg_branch`: from Blender's inputs ours stops short with it, within 7.5e-6): moving its thigh's head
//! by 1e-5 m on one axis turns Blender's own answer by 0.6 (and ours the same way), so a pose 1e-5 off before IK
//! can land on the other branch.
//!
//! Not implemented (an `Err`): stretch (`use_stretch` with a bone's `ik_stretch` > 0), orientation goals
//! (`use_rotation` with `orient_weight` > 0), trees on different root bones sharing bones. iTaSC (`ik_type`) is the
//! caller's to refuse.

use crate::math::{DMat3, DMat4, DQuat, DVec3, DVec4};
use anyhow::{Result, bail, ensure};

/// A bone's IK settings: the pose bone's `lock_ik_x/y/z`, `use_ik_limit_x/y/z`, `ik_min_x/y/z`, `ik_max_x/y/z`
/// (radians), `ik_stiffness_x/y/z` and `ik_stretch`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Joint {
    pub lock: [bool; 3],
    pub limit: [bool; 3],
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub stiffness: [f64; 3],
    pub stretch: f64,
}

/// A bone of an IK tree, its pose before IK.
#[derive(Clone, Copy, Debug)]
pub struct Bone {
    /// The parent's index in the tree's bones (which come parents first); `None` for the tree's root.
    pub parent: Option<usize>,
    /// `bone.matrix_local`: the rest matrix, armature space.
    pub rest: DMat4,
    /// `pose_bone.matrix` before IK (its own constraints, but the IK, applied), armature space.
    pub pose: DMat4,
    /// `bone.length` (rest).
    pub length: f64,
    pub joint: Joint,
}

/// The parent of a tree's root bone (it is not in the tree: IK does not move it).
#[derive(Clone, Copy, Debug)]
pub struct RootParent {
    /// `bone.matrix_local`.
    pub rest: DMat4,
    /// `pose_bone.matrix`, armature space.
    pub pose: DMat4,
}

/// A pole target: where the chain's bend points.
#[derive(Clone, Copy, Debug)]
pub struct Pole {
    /// The pole target's position, armature space.
    pub position: DVec3,
    /// `pole_angle` (radians).
    pub angle: f64,
}

/// One IK constraint of a tree.
#[derive(Clone, Copy, Debug)]
pub struct Goal {
    /// The tree bone whose tail is brought to the target ([`Tree::goals`]).
    pub tip: usize,
    /// The target's position (an object's origin, a bone's head), armature space.
    pub target: DVec3,
    pub pole: Option<Pole>,
    /// `weight` (position).
    pub weight: f64,
    /// The constraint's influence; 0 too (the goal then holds the chain's end where it was before IK).
    pub influence: f64,
    pub use_location: bool,
    pub use_rotation: bool,
    /// `orient_weight` (rotation).
    pub orient_weight: f64,
    pub use_stretch: bool,
}

/// An armature's IK constraint as the tree builder needs it.
#[derive(Clone, Copy, Debug)]
pub struct Constraint {
    /// The owner bone's index in the armature's bones.
    pub owner: usize,
    /// `chain_count`: 0 is up to the armature's root bone.
    pub chain_count: u32,
    pub use_tail: bool,
    pub iterations: u32,
}

/// Bones Blender solves together: IK chains that end on the same root bone, when one branches off another.
#[derive(Clone, Debug, PartialEq)]
pub struct Tree {
    /// The armature's bone indices, parents first (the root first).
    pub bones: Vec<usize>,
    /// Each bone's parent as an index into `bones`; `None` for the root.
    pub parents: Vec<Option<usize>>,
    /// `(constraint index into the builder's input, tip index into bones)`, in the order the constraints were given.
    pub goals: Vec<(usize, usize)>,
    /// The most iterations any of its constraints asks.
    pub iterations: u32,
}

/// The longest chain Blender builds (`chain_count` 0 stops there too).
const MAX_CHAIN: usize = 256;

/// Blender's IK trees for an armature's IK constraints, in the order Blender solves them. `parents[b]` is bone
/// `b`'s parent in the armature. `constraints` are the bones' IK constraints in the armature's pose-bone order
/// (`pose.bones`: a parent before its children), at most one a bone: the first IK constraint of the bone's stack
/// that is not muted and whose target is set (a bone, when the target is an armature). Its influence does not
/// matter here: a constraint at influence 0 stays in its tree, and its goal holds its chain's end where it was
/// before IK ([`Goal::influence`]; measured: dropping it, or building the trees without it, moves the other chains
/// of its tree by radians). A constraint whose chain is empty (`use_tail` off on a root bone) makes no tree.
///
/// A chain joins a tree on its root bone when the tree has a goal off the chain (the chains branch), and the tree
/// then moves after the trees made on that root since; a chain that holds every goal of the trees on its root (it
/// runs through their tips: a longer chain over a shorter one) makes a tree of its own, solved after them, from where
/// they left the bones they share. Trees on different root bones sharing bones are not implemented (an `Err`).
///
/// A tree is solved when its root bone is evaluated: after the root's parent, its targets and its bones' poses
/// before IK. A bone's pose before IK has every constraint of its stack but the IK applied, those after the IK too:
/// the solve's result is final (a Limit Rotation after the IK only shapes where the solve starts). A bone an
/// earlier tree solved starts from that tree's result. The trees' bones' children are evaluated after them.
pub fn trees(parents: &[Option<usize>], constraints: &[Constraint]) -> Result<Vec<Tree>> {
    let mut out: Vec<Tree> = Vec::new();
    // Blender's mark of the bones of the chains met so far (a tree's tip loses it when a later chain is checked)
    let mut marked = vec![false; parents.len()];
    for (ci, c) in constraints.iter().enumerate() {
        ensure!(c.owner < parents.len(), "IK constraint {ci}: owner bone {} is not in the armature", c.owner);
        let tip = if c.use_tail { Some(c.owner) } else { parents[c.owner] };
        let Some(tip) = tip else { continue };
        // the chain, tip first
        let mut chain = vec![tip];
        while chain.len() != c.chain_count as usize && chain.len() < MAX_CHAIN {
            match parents[*chain.last().unwrap()] {
                Some(p) => chain.push(p),
                None => break,
            }
        }
        for &b in &chain {
            marked[b] = true;
        }
        let root = *chain.last().unwrap();
        // the first tree on this root with a goal whose tip is off the chain
        let mut join = None;
        for (ti, t) in out.iter().enumerate().filter(|(_, t)| t.bones[0] == root) {
            let off = t.goals.iter().any(|&(_, g)| !std::mem::replace(&mut marked[t.bones[g]], false));
            if off {
                join = Some(ti);
                break;
            }
        }
        marked[tip] = false;
        let Some(ti) = join else {
            let n = chain.len();
            out.push(Tree {
                bones: chain.iter().rev().copied().collect(),
                parents: (0..n).map(|i| i.checked_sub(1)).collect(),
                goals: vec![(ci, n - 1)],
                iterations: c.iterations,
            });
            continue;
        };
        // the tree the chain joins is solved after the trees made since
        let mut t = out.remove(ti);
        t.iterations = t.iterations.max(c.iterations);
        // the chain's bones already in the tree: a run from the root
        let common = chain.iter().rev().take_while(|b| t.bones.contains(b)).count();
        let rest = &chain[..chain.len() - common];
        if rest.is_empty() {
            // Blender's own choice: a chain the tree holds whole puts its goal on the tree's last bone
            t.goals.push((ci, t.bones.len() - 1));
        } else {
            let first = *rest.last().unwrap();
            let mut parent = t.bones.iter().position(|&b| Some(b) == parents[first]).unwrap_or(common - 1);
            for &b in rest.iter().rev() {
                t.bones.push(b);
                t.parents.push(Some(parent));
                parent = t.bones.len() - 1;
            }
            t.goals.push((ci, t.bones.len() - 1));
        }
        out.push(t);
    }
    for (i, a) in out.iter().enumerate() {
        for b in out[i + 1..].iter().filter(|b| b.bones[0] != a.bones[0]) {
            if let Some(x) = a.bones.iter().find(|x| b.bones.contains(x)) {
                bail!("IK trees on different root bones sharing bone {x} are not implemented");
            }
        }
    }
    Ok(out)
}

/// The pose matrices after IK of a tree's bones (as [`Tree::bones`]), armature space. `root_parent` is the root
/// bone's parent (`None` when the root has none); `iterations` the tree's ([`Tree::iterations`]).
pub fn solve(root_parent: Option<&RootParent>, bones: &[Bone], goals: &[Goal], iterations: u32) -> Result<Vec<DMat4>> {
    Ok(solve_into(root_parent, bones, goals, iterations, &mut Scratch::default())?.to_vec())
}

/// A solver's memory, reused from tree to tree and frame to frame ([`solve_into`]): the segments, the tasks, the
/// Jacobian, the decomposition's matrices and the poses.
#[derive(Default)]
pub struct Scratch {
    segs: Vec<Seg>,
    tasks: Vec<Task>,
    jac: Jacobian,
    svd: Svd,
    out: Vec<DMat4>,
}

/// [`solve`] in `scratch` (the same arithmetic): no allocation once it has grown to the largest tree.
pub fn solve_into<'s>(
    root_parent: Option<&RootParent>,
    bones: &[Bone],
    goals: &[Goal],
    iterations: u32,
    scratch: &'s mut Scratch,
) -> Result<&'s [DMat4]> {
    ensure!(!bones.is_empty(), "an IK tree without bones");
    for (i, b) in bones.iter().enumerate() {
        match b.parent {
            None => ensure!(i == 0, "IK tree bone {i} has no parent but is not the root"),
            Some(p) => ensure!(p < i, "IK tree bone {i}: its parent {p} does not come before it"),
        }
    }
    for g in goals {
        ensure!(g.tip < bones.len(), "IK goal tip {} is not in the tree", g.tip);
        if g.use_rotation && g.orient_weight != 0.0 {
            bail!("IK use_rotation (an orientation goal) is not implemented");
        }
    }
    if goals.iter().any(|g| g.use_stretch) && bones.iter().any(|b| b.joint.stretch > 0.0) {
        bail!("IK stretch (use_stretch with a bone's ik_stretch > 0) is not implemented");
    }
    let segs = std::mem::take(&mut scratch.segs);
    let tasks = std::mem::take(&mut scratch.tasks);
    let mut s = Solver::new(root_parent, bones, goals, segs, tasks);
    s.run(iterations, &mut scratch.jac, &mut scratch.svd);
    s.poses(bones, &mut scratch.out);
    scratch.segs = s.segs;
    scratch.tasks = s.tasks;
    Ok(&scratch.out)
}

// ------------------------------------------------------------------------------------------------- the segments

/// Blender's tiny threshold for "zero" in the solver.
const EPS: f64 = 1e-20;

/// Which way a bone may turn, from its IK locks: a segment of the solver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Every axis locked: the bone does not turn, and comes out at its rest rotation relative to its parent.
    Fixed,
    /// One axis free (0 x, 1 y, 2 z): an angle about it; the start pose's other turns are dropped.
    Hinge(usize),
    /// x and z free: a swing; the start pose's twist about y is dropped.
    Swing,
    /// One of x and z free with y: a bend about it, then a twist about y.
    Elbow(usize),
    /// Every axis free.
    Ball,
}

impl Kind {
    fn of(lock: [bool; 3]) -> Kind {
        match (!lock[0], !lock[1], !lock[2]) {
            (false, false, false) => Kind::Fixed,
            (true, false, false) => Kind::Hinge(0),
            (false, true, false) => Kind::Hinge(1),
            (false, false, true) => Kind::Hinge(2),
            (true, false, true) => Kind::Swing,
            (true, true, false) => Kind::Elbow(0),
            (false, true, true) => Kind::Elbow(2),
            (true, true, true) => Kind::Ball,
        }
    }

    fn dofs(self) -> usize {
        match self {
            Kind::Fixed => 0,
            Kind::Hinge(_) => 1,
            Kind::Swing | Kind::Elbow(_) => 2,
            Kind::Ball => 3,
        }
    }

    /// The bone axis (0 x, 1 y, 2 z) of each degree of freedom.
    fn axis(self, k: usize) -> usize {
        match self {
            Kind::Fixed => unreachable!(),
            Kind::Hinge(a) => a,
            Kind::Swing => [0, 2][k],
            Kind::Elbow(a) => [a, 1][k],
            Kind::Ball => k,
        }
    }
}

/// Element (row, column) of a matrix.
fn el(m: &DMat3, r: usize, c: usize) -> f64 {
    m.col(c)[r]
}

fn rot(axis: usize, angle: f64) -> DMat3 {
    match axis {
        0 => DMat3::from_rotation_x(angle),
        1 => DMat3::from_rotation_y(angle),
        _ => DMat3::from_rotation_z(angle),
    }
}

/// The turn about y of a rotation's swing-twist split (swing first, then the twist).
fn twist(m: &DMat3) -> f64 {
    2.0 * (el(m, 0, 2) - el(m, 2, 0)).atan2(el(m, 0, 0) + el(m, 1, 1) + el(m, 2, 2) + 1.0)
}

/// A rotation without its twist about y.
fn untwist(m: &DMat3) -> DMat3 {
    *m * rot(1, twist(m)).transpose()
}

/// The angle about one axis Blender's hinge reads from a rotation (an Euler decomposition).
fn hinge_angle(m: &DMat3, axis: usize) -> f64 {
    let t = el(m, 0, 0).hypot(el(m, 0, 1));
    if t > 16.0 * EPS {
        match axis {
            0 => (-el(m, 1, 2)).atan2(el(m, 2, 2)),
            1 => (-el(m, 0, 2)).atan2(t),
            _ => (-el(m, 0, 1)).atan2(el(m, 0, 0)),
        }
    } else {
        match axis {
            0 => el(m, 2, 1).atan2(el(m, 1, 1)),
            1 => (-el(m, 0, 2)).atan2(t),
            _ => 0.0,
        }
    }
}

/// The swing of a rotation as the x and z of its quaternion (`sin(angle / 2)` times the axis), and its twist.
fn swing_twist(m: &DMat3) -> (f64, f64, f64) {
    let tau = twist(m);
    let num = 2.0 * (1.0 + el(m, 1, 1));
    if num.abs() < EPS {
        return (0.0, tau, -1.0);
    }
    let k = 1.0 / num.sqrt();
    (el(m, 2, 1) * k, tau, -el(m, 0, 1) * k)
}

/// The rotation of the quaternion (w, sx, 0, sz), w = sqrt(1 - sx² - sz²) (not normalised beyond that).
fn swing(sx: f64, sz: f64) -> DMat3 {
    let s2 = sx * sx + sz * sz;
    let w = if s2 >= 1.0 { 0.0 } else { (1.0 - s2).sqrt() };
    quat_matrix(w, sx, 0.0, sz)
}

fn quat_matrix(w: f64, x: f64, y: f64, z: f64) -> DMat3 {
    let (tx, ty, tz) = (2.0 * x, 2.0 * y, 2.0 * z);
    let (twx, twy, twz) = (tx * w, ty * w, tz * w);
    let (txx, txy, txz) = (tx * x, ty * x, tz * x);
    let (tyy, tyz, tzz) = (ty * y, tz * y, tz * z);
    DMat3::from_cols(
        DVec3::new(1.0 - (tyy + tzz), txy + twz, txz - twy),
        DVec3::new(txy - twz, 1.0 - (txx + tzz), tyz + twx),
        DVec3::new(txz + twy, tyz - twx, 1.0 - (txx + tyy)),
    )
}

/// The rotation vector of a rotation (axis times angle).
fn log(m: &DMat3) -> DVec3 {
    let v = DVec3::new(el(m, 2, 1) - el(m, 1, 2), el(m, 0, 2) - el(m, 2, 0), el(m, 1, 0) - el(m, 0, 1));
    let c = ((el(m, 0, 0) + el(m, 1, 1) + el(m, 2, 2) - 1.0) / 2.0).clamp(-1.0, 1.0).acos();
    let l = v.length();
    if l > EPS { v * (c / l) } else { v }
}

/// The rotation of a rotation vector.
fn exp(v: DVec3) -> DMat3 {
    let theta = v.length();
    if theta < EPS { DMat3::IDENTITY } else { DMat3::from_axis_angle(v / theta, theta) }
}

/// Clamps a swing (x, z) into the ellipse of its limits: `lim_x`, `lim_z` are (low, high) of `sin(angle / 2)`.
/// Returns whether it moved it.
fn clamp_ellipse(sx: &mut f64, sz: &mut f64, lim_x: (f64, f64), lim_z: (f64, f64)) -> bool {
    let (mut x, xl) = if *sx > 0.0 { (*sx, lim_x.1) } else { (-*sx, -lim_x.0) };
    let (mut z, zl) = if *sz > 0.0 { (*sz, lim_z.1) } else { (-*sz, -lim_z.0) };
    if xl.abs() < EPS || zl.abs() < EPS {
        if x <= xl && z <= zl {
            return false;
        }
        x = x.min(xl);
        z = z.min(zl);
    } else {
        let (ix, iz) = (1.0 / (xl * xl), 1.0 / (zl * zl));
        if x * x * ix + z * z * iz <= 1.0 {
            return false;
        }
        if x.abs() < EPS {
            x = 0.0;
            z = zl;
        } else {
            let slope = z / x;
            x = (1.0 / (ix + iz * slope * slope)).sqrt();
            z = slope * x;
        }
    }
    *sx = if *sx > 0.0 { x } else { -x };
    *sz = if *sz > 0.0 { z } else { -z };
    true
}

/// Clamps a value into (low, high); returns whether it moved it.
fn clamp_range(v: &mut f64, lim: (f64, f64)) -> bool {
    if *v > lim.1 {
        *v = lim.1;
        true
    } else if *v < lim.0 {
        *v = lim.0;
        true
    } else {
        false
    }
}

/// A bone as the solver turns it.
#[derive(Clone, Debug)]
struct Seg {
    parent: Option<usize>,
    kind: Kind,
    /// From the parent's tail to this bone's head, in the parent's frame (0 for the root).
    start: DVec3,
    length: f64,
    /// The rest rotation relative to the parent's.
    rest: DMat3,
    /// The pose before IK relative to the rest.
    orig: DMat3,
    /// The current pose relative to the rest, and the one the step proposes.
    basis: DMat3,
    next: DMat3,
    /// Hinge: the angle; elbow: the bend and the twist, and the twist its bend axis was last read at.
    angle: f64,
    twist: f64,
    axis_twist: f64,
    next_angle: f64,
    next_twist: f64,
    /// Limits per bone axis: x and z of a ball or swing in `sin(angle / 2)`, the rest in radians.
    limit: [Option<(f64, f64)>; 3],
    /// Each degree of freedom's weight (1 - stiffness).
    weight: [f64; 3],
    /// The first column of the segment's degrees of freedom in the Jacobian.
    col: usize,
    /// Degrees of freedom held at a limit for the rest of this step, and (ball) the limited values they hold.
    locked: [bool; 3],
    held: [f64; 3],
    /// Solver space: the bone's rotation, head and tail.
    g_rot: DMat3,
    g_head: DVec3,
    g_tail: DVec3,
}

impl Seg {
    fn new(parent: Option<usize>, start: DVec3, rest: DMat3, orig: DMat3, length: f64, joint: &Joint) -> Seg {
        let kind = Kind::of(joint.lock);
        let (mut basis, mut angle, mut tw) = (orig, 0.0, 0.0);
        match kind {
            Kind::Ball => {}
            // Blender's solver drops a fully locked bone's pose: it comes out at rest relative to its parent
            Kind::Fixed => basis = DMat3::IDENTITY,
            Kind::Hinge(1) => {
                angle = twist(&orig);
                basis = rot(1, angle);
            }
            Kind::Hinge(a) => {
                angle = hinge_angle(&orig, a);
                basis = rot(a, angle);
            }
            Kind::Swing => basis = untwist(&orig),
            Kind::Elbow(a) => {
                tw = twist(&orig);
                angle = hinge_angle(&orig, a);
                basis = rot(a, angle) * rot(1, tw);
            }
        }
        let mut limit = [None; 3];
        for ax in 0..3 {
            if !joint.limit[ax] || joint.lock[ax] || joint.min[ax] > joint.max[ax] {
                continue;
            }
            let lo = joint.min[ax].clamp(-std::f64::consts::PI, std::f64::consts::PI);
            let hi = joint.max[ax].clamp(-std::f64::consts::PI, std::f64::consts::PI);
            limit[ax] = Some(match kind {
                Kind::Ball | Kind::Swing if ax != 1 => ((lo * 0.5).sin(), (hi * 0.5).sin()),
                _ => (lo, hi),
            });
        }
        let mut weight = [1.0; 3];
        if kind != Kind::Fixed {
            for (k, w) in weight.iter_mut().enumerate().take(kind.dofs()) {
                *w = 1.0 - joint.stiffness[kind.axis(k)].clamp(0.0, 1.0 - STIFF_EPS);
            }
        }
        Seg {
            parent,
            kind,
            start,
            length,
            rest,
            orig,
            basis,
            next: basis,
            angle,
            twist: tw,
            axis_twist: 0.0,
            next_angle: angle,
            next_twist: tw,
            limit,
            weight,
            col: 0,
            locked: [false; 3],
            held: [0.0; 3],
            g_rot: DMat3::IDENTITY,
            g_head: DVec3::ZERO,
            g_tail: DVec3::ZERO,
        }
    }

    fn extent(&self) -> f64 {
        self.start.length() + self.length
    }

    /// The solver-space axis of degree of freedom `k`.
    fn axis(&self, k: usize) -> DVec3 {
        match self.kind {
            Kind::Elbow(a) if k == 0 => {
                // Blender reads the twist the bend axis turns with at the last step taken: 0 before the first
                let (s, c) = self.axis_twist.sin_cos();
                self.g_rot * if a == 0 { DVec3::new(c, 0.0, s) } else { DVec3::new(-s, 0.0, c) }
            }
            kind => self.g_rot.col(kind.axis(k)),
        }
    }

    /// Proposes the step `dq` (this segment's degrees of freedom), clamped into the limits. Returns the clamped step
    /// as a rotation vector or angles (per degree of freedom) and which degrees of freedom the limits clamped.
    fn propose(&mut self, dq: &[f64]) -> Option<([f64; 3], [bool; 3])> {
        match self.kind {
            Kind::Fixed => None,
            Kind::Hinge(_) => {
                if self.locked[0] {
                    return None;
                }
                self.next_angle = self.angle + dq[0];
                let mut a = self.next_angle;
                let lim = self.limit[self.kind.axis(0)]?;
                if !clamp_range(&mut a, lim) {
                    return None;
                }
                self.next_angle = a;
                Some(([a - self.angle, 0.0, 0.0], [true, false, false]))
            }
            Kind::Elbow(ax) => {
                if self.locked[0] && self.locked[1] {
                    return None;
                }
                let mut delta = [0.0; 3];
                let mut clamp = [false; 3];
                if !self.locked[0] {
                    self.next_angle = self.angle + dq[0];
                    if let Some(lim) = self.limit[ax] {
                        if clamp_range(&mut self.next_angle, lim) {
                            delta[0] = self.next_angle - self.angle;
                            clamp[0] = true;
                        }
                    }
                }
                if !self.locked[1] {
                    self.next_twist = self.twist + dq[1];
                    if let Some(lim) = self.limit[1] {
                        if clamp_range(&mut self.next_twist, lim) {
                            delta[1] = self.next_twist - self.twist;
                            clamp[1] = true;
                        }
                    }
                }
                (clamp[0] || clamp[1]).then_some((delta, clamp))
            }
            Kind::Swing => {
                if self.locked[0] && self.locked[1] {
                    return None;
                }
                self.next = untwist(&(self.basis * exp(DVec3::new(dq[0], 0.0, dq[1]))));
                let (lx, lz) = (self.limit[0], self.limit[2]);
                if lx.is_none() && lz.is_none() {
                    return None;
                }
                // Blender's swing measures its pose against a single limit as if it had no swing at all
                let (mut sx, mut sz) = (0.0, 0.0);
                let clamped = match (lx, lz) {
                    (Some(lx), Some(lz)) => {
                        (sx, _, sz) = swing_twist(&self.next);
                        clamp_ellipse(&mut sx, &mut sz, lx, lz)
                    }
                    (Some(lx), None) => clamp_range(&mut sx, lx),
                    (None, Some(lz)) => clamp_range(&mut sz, lz),
                    (None, None) => false,
                };
                if !clamped {
                    return None;
                }
                self.next = swing(sx, sz);
                let d = log(&(self.basis.transpose() * self.next));
                Some(([d.x, d.z, 0.0], [true, true, false]))
            }
            Kind::Ball => {
                if self.locked.iter().all(|&l| l) {
                    return None;
                }
                self.next = self.basis * exp(DVec3::new(dq[0], dq[1], dq[2]));
                if self.limit.iter().all(Option::is_none) {
                    return None;
                }
                let (mut sx, mut tau, mut sz) = swing_twist(&self.next);
                if self.locked[0] {
                    sx = self.held[0];
                }
                if self.locked[1] {
                    tau = self.held[1];
                }
                if self.locked[2] {
                    sz = self.held[2];
                }
                let mut clamp = [false; 3];
                if let Some(lim) = self.limit[1] {
                    clamp[1] = clamp_range(&mut tau, lim);
                }
                match (self.limit[0], self.limit[2]) {
                    (Some(lx), Some(lz)) => {
                        if clamp_ellipse(&mut sx, &mut sz, lx, lz) {
                            clamp[0] = true;
                            clamp[2] = true;
                        }
                    }
                    (Some(lx), None) => clamp[0] = clamp_range(&mut sx, lx),
                    (None, Some(lz)) => clamp[2] = clamp_range(&mut sz, lz),
                    (None, None) => {}
                }
                if !clamp.iter().any(|&c| c) {
                    if self.locked.iter().any(|&l| l) {
                        self.next = swing(sx, sz) * rot(1, tau);
                    }
                    return None;
                }
                self.next = swing(sx, sz) * rot(1, tau);
                let d = log(&(self.basis.transpose() * self.next));
                if !(self.locked[0] || self.locked[2]) && (clamp[0] || clamp[2]) {
                    self.held[0] = sx;
                    self.held[2] = sz;
                }
                if !self.locked[1] && clamp[1] {
                    self.held[1] = tau;
                }
                Some(([d.x, d.y, d.z], clamp))
            }
        }
    }

    /// The degrees of freedom locking degree of freedom `k` holds (a ball's x and z go together, as a swing's do).
    fn lock_set(&self, k: usize) -> &'static [usize] {
        match (self.kind, k) {
            (Kind::Ball, 1) => &[1],
            (Kind::Ball, _) => &[0, 2],
            (Kind::Swing, _) => &[0, 1],
            (_, 0) => &[0],
            _ => &[1],
        }
    }

    fn apply(&mut self) {
        self.locked = [false; 3];
        match self.kind {
            Kind::Fixed => {}
            Kind::Hinge(a) => {
                self.angle = self.next_angle;
                self.basis = rot(a, self.angle);
            }
            Kind::Elbow(a) => {
                self.angle = self.next_angle;
                self.twist = self.next_twist;
                self.axis_twist = self.twist;
                self.basis = rot(a, self.angle) * rot(1, self.twist);
            }
            Kind::Swing | Kind::Ball => self.basis = self.next,
        }
    }
}

/// Blender caps a stiffness this short of 1.
const STIFF_EPS: f64 = 0.01;
/// The largest turn of a step (radians).
const MAX_STEP: f64 = std::f64::consts::FRAC_PI_4;
/// A step whose largest turn is under this ends the solve, after the first iterations.
const CONVERGED: f64 = 1e-3;
const MIN_ITERATIONS: u32 = 10;
/// The share of the damped least-squares step taken (Blender's: it would rather undershoot than oscillate).
const STEP_SHARE: f64 = 0.8;
/// Singular values at or under this are left out of a step.
const SINGULAR: f64 = 1e-10;

/// A position goal of the solver.
#[derive(Clone, Copy, Debug)]
struct Task {
    tip: usize,
    goal: DVec3,
    weight: f64,
    /// The longest error a step aims at.
    clamp: f64,
}

struct Solver {
    segs: Vec<Seg>,
    tasks: Vec<Task>,
    /// The root's frame in solver space (turned by the pole).
    root_rot: DMat3,
    pole: Option<(usize, DVec3, DVec3, f64)>,
    /// The influence the result is blended by (a tree with a pole), else 1.
    blend: f64,
    dofs: usize,
}

fn normalize_cols(m: DMat3) -> DMat3 {
    DMat3::from_cols(m.x_axis.normalize_or_zero(), m.y_axis.normalize_or_zero(), m.z_axis.normalize_or_zero())
}

fn mat3(m: &DMat4) -> DMat3 {
    DMat3::from_mat4(*m)
}

fn tail(m: &DMat4, length: f64) -> DVec3 {
    m.transform_point3(DVec3::new(0.0, length, 0.0))
}

impl Solver {
    fn new(root_parent: Option<&RootParent>, bones: &[Bone], goals: &[Goal], mut segs: Vec<Seg>, mut tasks: Vec<Task>) -> Solver {
        segs.clear();
        tasks.clear();
        for b in bones {
            let (p_pose, p_rest, p_len) = match b.parent {
                Some(p) => (bones[p].pose, bones[p].rest, Some(bones[p].length)),
                None => match root_parent {
                    Some(rp) => (rp.pose, rp.rest, None),
                    None => (DMat4::IDENTITY, DMat4::IDENTITY, None),
                },
            };
            let r_par = normalize_cols(mat3(&p_pose));
            let r_bone = normalize_cols(mat3(&b.pose));
            let rest = mat3(&p_rest).transpose() * mat3(&b.rest);
            let i_par = r_par.inverse();
            let orig = rest.transpose() * (i_par * r_bone);
            let start = match p_len {
                Some(len) => normalize_cols(i_par) * (b.pose.w_axis.truncate() - tail(&p_pose, len)),
                None => DVec3::ZERO,
            };
            let length = b.length * mat3(&b.pose).y_axis.length();
            segs.push(Seg::new(b.parent, start, rest, orig, length, &b.joint));
        }
        let mut col = 0;
        for s in &mut segs {
            s.col = col;
            col += s.kind.dofs();
        }
        let root_rot = normalize_cols(mat3(&root_parent.map_or(DMat4::IDENTITY, |rp| rp.pose)));
        let origin = bones[0].pose.w_axis.truncate();
        let total: f64 = segs.iter().map(Seg::extent).sum();
        let scale = if total == 0.0 { 1.0 } else { 1.0 / total };
        let inv = root_rot.inverse();
        let local = |p: DVec3| inv * (p - origin) * scale;
        let mut pole = None;
        let mut blend = 1.0;
        for g in goals {
            if !(g.use_location && g.weight != 0.0) {
                continue;
            }
            let mut target = g.target;
            match g.pole {
                Some(p) => {
                    pole = Some((g.tip, local(g.target), local(p.position), p.angle));
                    blend = g.influence;
                }
                None if g.influence != 1.0 => {
                    let tip = tail(&bones[g.tip].pose, bones[g.tip].length);
                    target = target * g.influence + tip * (1.0 - g.influence);
                }
                None => {}
            }
            let (mut ext, mut n, mut s) = (0.0, 0, Some(g.tip));
            while let Some(i) = s {
                ext += segs[i].extent();
                n += 1;
                s = segs[i].parent;
            }
            tasks.push(Task { tip: g.tip, goal: local(target), weight: g.weight, clamp: ext / (2.0 * n as f64) * scale });
        }
        let wsum: f64 = tasks.iter().map(|t| t.weight).sum();
        for t in &mut tasks {
            t.weight /= wsum;
        }
        if tasks.len() > 1 {
            pole = None;
        }
        for s in &mut segs {
            s.start *= scale;
            s.length *= scale;
        }
        Solver { segs, tasks, root_rot: DMat3::IDENTITY, pole, blend, dofs: col }
    }

    /// Places every segment in solver space from the current bases.
    fn place(&mut self) {
        for i in 0..self.segs.len() {
            let (p_rot, p_tail) = match self.segs[i].parent {
                Some(p) => (self.segs[p].g_rot, self.segs[p].g_tail),
                None => (self.root_rot, DVec3::ZERO),
            };
            let s = &mut self.segs[i];
            s.g_head = p_tail + p_rot * s.start;
            s.g_rot = p_rot * s.rest * s.basis;
            s.g_tail = s.g_head + s.g_rot.y_axis * s.length;
        }
    }

    /// Turns the root's frame so the chain's bend lies in the plane of the root, the goal and the pole.
    fn aim_pole(&mut self) {
        let Some((tip, goal, pole, angle)) = self.pole else { return };
        self.place();
        let root = &self.segs[0];
        let dir = (self.segs[tip].g_tail - root.g_head).normalize();
        let up = root.g_rot.x_axis * angle.cos() + root.g_rot.z_axis * angle.sin();
        let pole_dir = (goal - root.g_head).normalize();
        let pole_up = (pole - root.g_head).normalize();
        let frame = |y: DVec3, up: DVec3| {
            let x = y.cross(up).normalize();
            DMat3::from_cols(x, y, x.cross(y))
        };
        let q = frame(pole_dir, pole_up) * frame(dir, up).transpose();
        self.root_rot = q * self.root_rot;
    }

    fn run(&mut self, iterations: u32, jac: &mut Jacobian, svd: &mut Svd) {
        if self.tasks.is_empty() || self.dofs == 0 {
            return;
        }
        self.aim_pole();
        let rows = 3 * self.tasks.len();
        jac.reset(rows, self.dofs);
        for s in &self.segs {
            for k in 0..s.kind.dofs() {
                jac.weight[s.col + k] = s.weight[k];
                jac.weight_sqrt[s.col + k] = s.weight[k].sqrt();
            }
        }
        for it in 0..iterations {
            self.place();
            jac.j.iter_mut().for_each(|x| *x = 0.0);
            for (t, task) in self.tasks.iter().enumerate() {
                let end = self.segs[task.tip].g_tail;
                let mut err = task.goal - end;
                let l = err.length();
                if l > task.clamp {
                    err *= task.clamp / l;
                }
                for r in 0..3 {
                    jac.e[3 * t + r] = err[r] * task.weight;
                }
                let mut s = Some(task.tip);
                while let Some(i) = s {
                    let seg = &self.segs[i];
                    let p = seg.g_head - end;
                    for k in 0..seg.kind.dofs() {
                        let d = p.cross(seg.axis(k) * task.weight) * jac.weight_sqrt[seg.col + k];
                        for r in 0..3 {
                            jac.set(3 * t + r, seg.col + k, d[r]);
                        }
                    }
                    s = seg.parent;
                }
            }
            let mut norm: f64 = 0.0;
            loop {
                jac.invert(svd);
                // clamp into the limits: hold at once what does not move, else the one that moves least
                let mut locked = false;
                let mut least: Option<(usize, usize, f64, [f64; 3])> = None;
                for i in 0..self.segs.len() {
                    let n = self.segs[i].kind.dofs();
                    let col = self.segs[i].col;
                    let mut dq = [0.0; 3];
                    dq[..n].copy_from_slice(&jac.dtheta[col..col + n]);
                    if let Some((delta, clamp)) = self.segs[i].propose(&dq[..n]) {
                        for k in 0..n {
                            if clamp[k] && !self.segs[i].locked[k] {
                                let d = delta[k].abs();
                                if d < EPS {
                                    self.lock(jac, i, k, &delta);
                                    locked = true;
                                } else if least.is_none_or(|l| d < l.2) {
                                    least = Some((i, k, d, delta));
                                }
                            }
                        }
                    }
                }
                if let Some((i, k, d, delta)) = least {
                    self.lock(jac, i, k, &delta);
                    locked = true;
                    norm = norm.max(d);
                }
                if !locked {
                    for s in &mut self.segs {
                        s.apply();
                    }
                    break;
                }
            }
            for s in &mut self.segs {
                s.locked = [false; 3];
            }
            norm = norm.max(jac.dtheta.iter().fold(0.0, |m: f64, x| m.max(x.abs())));
            if norm < CONVERGED && it > MIN_ITERATIONS {
                break;
            }
        }
    }

    fn lock(&mut self, jac: &mut Jacobian, i: usize, k: usize, delta: &[f64; 3]) {
        let seg = &mut self.segs[i];
        for &d in seg.lock_set(k) {
            seg.locked[d] = true;
            jac.lock(seg.col + d, delta[d]);
        }
    }

    /// The bones' pose matrices after the solve, armature space.
    fn poses(&self, bones: &[Bone], out: &mut Vec<DMat4>) {
        out.clear();
        for (i, (b, s)) in bones.iter().zip(&self.segs).enumerate() {
            let mut basis = s.basis;
            if i == 0 && self.pole.is_some() {
                basis = s.rest.transpose() * self.root_rot * s.rest * basis;
            }
            let mut change = s.orig.transpose() * basis;
            if self.blend != 1.0 {
                change = slerp_identity(&change, self.blend);
            }
            // the bone's matrix relative to its parent's before IK, under the parent's after
            let mut m = match b.parent {
                Some(p) => out[p] * bones[p].pose.inverse() * b.pose,
                None => b.pose,
            };
            // turned as if its scale were its y scale all round; x and z get theirs back after
            let size = DVec3::new(m.x_axis.truncate().length(), m.y_axis.truncate().length(), m.z_axis.truncate().length());
            let with_len = |v: DVec4, len: f64| (v.truncate().normalize_or_zero() * len).extend(0.0);
            m.x_axis = with_len(m.x_axis, size.y);
            m.z_axis = with_len(m.z_axis, size.y);
            m *= DMat4::from_mat3(change);
            m.x_axis = with_len(m.x_axis, size.x);
            m.z_axis = with_len(m.z_axis, size.z);
            out.push(m);
        }
    }
}

/// The rotation `t` of the way from the identity to `m`.
fn slerp_identity(m: &DMat3, t: f64) -> DMat3 {
    DMat3::from_quat(DQuat::IDENTITY.slerp(DQuat::from_mat3(m).normalize(), t))
}

// ------------------------------------------------------------------------------------------------- the step

/// The tasks' Jacobian (rows: 3 a position task; columns: the degrees of freedom), the error, and the step the
/// selectively damped least squares of Buss and Kim (2005) takes.
#[derive(Default)]
struct Jacobian {
    rows: usize,
    cols: usize,
    j: Vec<f64>,
    e: Vec<f64>,
    weight: Vec<f64>,
    /// `weight`'s square roots.
    weight_sqrt: Vec<f64>,
    dtheta: Vec<f64>,
    /// `invert`'s columns' sizes and one singular direction's step.
    norms: Vec<f64>,
    tmp: Vec<f64>,
}

/// Fills `v` with `n` copies of `x`, reusing its memory.
fn refill(v: &mut Vec<f64>, n: usize, x: f64) {
    v.clear();
    v.resize(n, x);
}

impl Jacobian {
    /// A `rows` x `cols` Jacobian of zeros, the error 0, the weights 1.
    fn reset(&mut self, rows: usize, cols: usize) {
        self.rows = rows;
        self.cols = cols;
        refill(&mut self.j, rows * cols, 0.0);
        refill(&mut self.e, rows, 0.0);
        refill(&mut self.weight, cols, 1.0);
        refill(&mut self.weight_sqrt, cols, 1.0);
        refill(&mut self.dtheta, cols, 0.0);
        refill(&mut self.norms, cols, 0.0);
        refill(&mut self.tmp, cols, 0.0);
    }

    fn set(&mut self, r: usize, c: usize, v: f64) {
        self.j[r * self.cols + c] = v;
    }

    fn get(&self, r: usize, c: usize) -> f64 {
        self.j[r * self.cols + c]
    }

    /// Holds a degree of freedom at `delta`: its part of the error is taken off and its column cleared.
    fn lock(&mut self, c: usize, delta: f64) {
        for r in 0..self.rows {
            self.e[r] -= self.get(r, c) * delta;
            self.set(r, c, 0.0);
        }
    }

    /// The step: SDLS over the singular vectors of the Jacobian.
    fn invert(&mut self, svd: &mut Svd) {
        let (m, n) = (self.rows, self.cols);
        let transposed = svd.run(&self.j, m, n);
        let (u, sigma, v) = if transposed { (&svd.v, &svd.sigma, &svd.w) } else { (&svd.w, &svd.sigma, &svd.v) };
        let k = sigma.len();
        // each column's size: the sum over tasks of its 3-row blocks' lengths
        for c in 0..n {
            self.norms[c] = (0..m / 3).map(|t| (0..3).map(|r| self.get(3 * t + r, c).powi(2)).sum::<f64>().sqrt()).sum();
        }
        self.dtheta.iter_mut().for_each(|x| *x = 0.0);
        for i in 0..k {
            let s = sigma[i];
            if s <= SINGULAR {
                continue;
            }
            let ui = |r: usize| u[r * k + i];
            let alpha = (0..m).map(|r| ui(r) * self.e[r]).sum::<f64>() / s;
            let big_n: f64 = (0..m / 3).map(|t| (0..3).map(|r| ui(3 * t + r).powi(2)).sum::<f64>().sqrt()).sum();
            let mut big_m = 0.0;
            let mut max_d: f64 = 0.0;
            for c in 0..n {
                let vc = v[c * k + i];
                big_m += vc.abs() * self.norms[c];
                self.tmp[c] = vc * alpha;
                max_d = max_d.max(self.tmp[c].abs() * self.weight_sqrt[c]);
            }
            big_m /= s;
            let gamma = if big_n < big_m { MAX_STEP * big_n / big_m } else { MAX_STEP };
            let damp = if gamma < max_d { gamma / max_d } else { 1.0 };
            for c in 0..n {
                let dd = (damp / self.weight[c]).min(1.0);
                self.dtheta[c] += STEP_SHARE * dd * self.tmp[c];
            }
        }
        let mut max_a: f64 = 0.0;
        for c in 0..n {
            self.dtheta[c] *= self.weight[c];
            max_a = max_a.max(self.dtheta[c].abs());
        }
        if max_a > MAX_STEP {
            let damp = MAX_STEP / (MAX_STEP + max_a);
            self.dtheta.iter_mut().for_each(|x| *x *= damp);
        }
    }
}

/// The thin singular value decomposition of an `m` x `n` row-major matrix, by one-sided Jacobi rotations, in reused
/// memory: `u` (`m` x k), the singular values (k = min(m, n)) and `v` (`n` x k), both row-major.
#[derive(Default)]
struct Svd {
    w: Vec<f64>,
    v: Vec<f64>,
    sigma: Vec<f64>,
}

impl Svd {
    /// Decomposes `a`. `false`: `u` is `w`, `v` is `v`; `true` (`m < n`: the transpose decomposed): `u` is `v`, `v`
    /// is `w`.
    fn run(&mut self, a: &[f64], m: usize, n: usize) -> bool {
        if m < n {
            refill(&mut self.w, n * m, 0.0);
            for r in 0..m {
                for c in 0..n {
                    self.w[c * m + r] = a[r * n + c];
                }
            }
            Self::jacobi(&mut self.w, &mut self.v, &mut self.sigma, n, m);
            true
        } else {
            self.w.clear();
            self.w.extend_from_slice(a);
            Self::jacobi(&mut self.w, &mut self.v, &mut self.sigma, m, n);
            false
        }
    }

    /// `w` (`m` x `n`, `m >= n`) into `u` (in place) and `sigma`; `v` accumulates the turns.
    fn jacobi(w: &mut [f64], v: &mut Vec<f64>, sigma: &mut Vec<f64>, m: usize, n: usize) {
        // columns of w turn until orthogonal; v accumulates the turns
        refill(v, n * n, 0.0);
        for i in 0..n {
            v[i * n + i] = 1.0;
        }
        for _sweep in 0..60 {
            let mut off: f64 = 0.0;
            for p in 0..n {
                for q in p + 1..n {
                    let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, 0.0);
                    for r in 0..m {
                        let (x, y) = (w[r * n + p], w[r * n + q]);
                        alpha += x * x;
                        beta += y * y;
                        gamma += x * y;
                    }
                    if gamma == 0.0 || gamma.abs() <= 1e-15 * (alpha * beta).sqrt() {
                        continue;
                    }
                    off = off.max(gamma.abs() / (alpha * beta).sqrt());
                    let zeta = (beta - alpha) / (2.0 * gamma);
                    let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = c * t;
                    for r in 0..m {
                        let (x, y) = (w[r * n + p], w[r * n + q]);
                        w[r * n + p] = c * x - s * y;
                        w[r * n + q] = s * x + c * y;
                    }
                    for r in 0..n {
                        let (x, y) = (v[r * n + p], v[r * n + q]);
                        v[r * n + p] = c * x - s * y;
                        v[r * n + q] = s * x + c * y;
                    }
                }
            }
            if off <= 1e-15 {
                break;
            }
        }
        refill(sigma, n, 0.0);
        for c in 0..n {
            let len = (0..m).map(|r| w[r * n + c].powi(2)).sum::<f64>().sqrt();
            sigma[c] = len;
            if len > 0.0 {
                for r in 0..m {
                    w[r * n + c] /= len;
                }
            }
        }
    }
}
