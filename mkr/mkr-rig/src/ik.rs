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
//!   tree solve around it); a tree none of whose constraints has influence is not solved (its bones keep their poses
//!   before IK as they are).
//! - gives a bone's matrix as its matrix relative to its parent's before IK (the root's too), under its parent's
//!   after, turned by the solve as if its scale were its y scale all round (x and z get theirs, times the turn's
//!   column lengths, back after).
//! - normalises several goals' weights to sum 1; solves a longer chain over a shorter one on the same root as a
//!   tree of its own, after the shorter's, from where the shorter left their shared bones ([`trees`]).
//!
//! Blender's 32-bit steps around the solve are its own, bit for bit: each bone's turn and offset from its pose and
//! its parent's (`normalize_m3`, `invert_m3_m3`, `mul_m3_m3m3`, the length times the pose's y length), the goals
//! from WORLD space into the root's frame (`invert_m4_m4` of the armature's world matrix times the root's parent's
//! pose, its axes unit, at the root's head), the influence's blends, the stiffness's weight `1 - stiffness`, the
//! solve's scale, and the write-back (`make_dmats`, `where_is_ik_bone`). The solve itself is in 64 bits, as
//! Blender's, bit for bit too: its segments and its SDLS step in their forms; its 3x3 products and inverse summed
//! as Eigen's fixed-size code sums them on Blender's x86-64-v2 build (no fused multiply-add); and Eigen's
//! `JacobiSVD` (column-pivoting Householder QR, two-sided Jacobi sweeps) ported with its vectorised sums.
//!
//! How close: every IK'd bone matrix on every frame bit for bit on five projects (the bench: 3101 frames, 130
//! trees; four others: 46 to 102 trees, members up to 400 m out); a solve step by step, iteration by iteration,
//! bit for bit against Blender's own solver. Synthetic cases (tests/ik.rs: chains of 1 to 4 bones, poles, every
//! lock combination, limits, stiffness, influence, `use_tail` off, scaled bones, trees) within 3e-5 of Blender's
//! matrices (their inputs are rounded to 9 digits), but a hinge knee asked to fold its target onto its hip, which
//! never settles.
//!
//! Not implemented (an `Err`): stretch (`use_stretch` with a bone's `ik_stretch` > 0), orientation goals
//! (`use_rotation` with `orient_weight` > 0), trees on different root bones sharing bones. iTaSC (`ik_type`) is the
//! caller's to refuse.

mod lanes;

use crate::bone::{inverse_f32, mul_f32, quat_as_is_mat3_f32};
use crate::conspace::{normalized_quat_f32, slerp_f32};
use crate::math::{DMat3, DVec3};
use anyhow::{Result, bail, ensure};
use glam::{Mat3, Mat4, Vec3, Vec4};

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

/// A bone of an IK tree, its pose before IK. Blender's numbers: 32-bit.
#[derive(Clone, Copy, Debug)]
pub struct Bone {
    /// The parent's index in the tree's bones (which come parents first); `None` for the tree's root.
    pub parent: Option<usize>,
    /// `bone.matrix`: the rest rotation relative to the parent's.
    pub matrix: Mat3,
    /// `pose_bone.matrix` before IK (its own constraints, but the IK, applied), armature space.
    pub pose: Mat4,
    /// `bone.length` (rest).
    pub length: f32,
    pub joint: Joint,
}

/// The parent of a tree's root bone (it is not in the tree: IK does not move it).
#[derive(Clone, Copy, Debug)]
pub struct RootParent {
    /// `pose_bone.matrix`, armature space.
    pub pose: Mat4,
}

/// A pole target: where the chain's bend points.
#[derive(Clone, Copy, Debug)]
pub struct Pole {
    /// The pole target's position, world space: an object's `matrix_world` translation, a bone's head through its
    /// armature's `matrix_world` (Blender's 32-bit product).
    pub position: Vec3,
    /// `pole_angle` (radians).
    pub angle: f32,
}

/// One IK constraint of a tree.
#[derive(Clone, Copy, Debug)]
pub struct Goal {
    /// The tree bone whose tail is brought to the target ([`Tree::goals`]).
    pub tip: usize,
    /// The target's position, world space (as [`Pole::position`]).
    pub target: Vec3,
    pub pole: Option<Pole>,
    /// `weight` (position).
    pub weight: f32,
    /// The constraint's influence; 0 too (the goal then holds the chain's end where it was before IK).
    pub influence: f32,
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

/// The pose matrices after IK of a tree's bones (as [`Tree::bones`]), armature space. `world` is the armature
/// object's `matrix_world`; `root_parent` the root bone's parent (`None` when the root has none); `iterations` the
/// tree's ([`Tree::iterations`]).
pub fn solve(
    world: &Mat4,
    root_parent: Option<&RootParent>,
    bones: &[Bone],
    goals: &[Goal],
    iterations: u32,
) -> Result<Vec<Mat4>> {
    Ok(solve_into(world, root_parent, bones, goals, iterations, &mut Scratch::default())?.to_vec())
}

/// A solver's memory, reused from tree to tree and frame to frame ([`solve_into`]): the segments, the tasks, the
/// Jacobian, the decomposition's matrices and the poses.
#[derive(Default)]
pub struct Scratch {
    segs: Vec<Seg>,
    tasks: Vec<Task>,
    jac: Jacobian,
    svd: Svd,
    out: Vec<Mat4>,
}

fn check(bones: &[Bone], goals: &[Goal]) -> Result<()> {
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
    Ok(())
}

/// [`solve`] in `scratch` (the same arithmetic): no allocation once it has grown to the largest tree.
pub fn solve_into<'s>(
    world: &Mat4,
    root_parent: Option<&RootParent>,
    bones: &[Bone],
    goals: &[Goal],
    iterations: u32,
    scratch: &'s mut Scratch,
) -> Result<&'s [Mat4]> {
    check(bones, goals)?;
    // Blender skips a tree none of whose constraints has influence: its bones keep their poses before IK, bit for bit
    if goals.iter().all(|g| g.influence == 0.0) {
        scratch.out.clear();
        scratch.out.extend(bones.iter().map(|b| b.pose));
        return Ok(&scratch.out);
    }
    let segs = std::mem::take(&mut scratch.segs);
    let tasks = std::mem::take(&mut scratch.tasks);
    let mut s = Solver::new(world, root_parent, bones, goals, segs, tasks);
    s.run(iterations, &mut scratch.jac, &mut scratch.svd);
    s.poses(root_parent, bones, &mut scratch.out);
    scratch.segs = s.segs;
    scratch.tasks = s.tasks;
    Ok(&scratch.out)
}

/// Trees solved together, none reading another's result: each as [`solve`] solves it, bit for bit, those of one shape
/// four at a time. Kept and cleared, it allocates no more once it has grown.
#[derive(Default)]
pub struct Batch {
    jobs: Vec<Job>,
    used: usize,
    jac: Jacobian,
    svd: Svd,
}

#[derive(Default)]
struct Job {
    solver: Solver,
    bones: Vec<Bone>,
    root: Option<RootParent>,
    iterations: u32,
    /// None of its constraints has influence: its bones keep their poses.
    held: bool,
}

impl Batch {
    pub fn clear(&mut self) {
        self.used = 0;
    }
    /// Adds a tree ([`solve`]'s arguments): it is number 0, 1, ... in the order added.
    pub fn add(&mut self, world: &Mat4, root: Option<RootParent>, bones: impl Iterator<Item = Bone>, goals: &[Goal], iterations: u32) -> Result<()> {
        if self.used == self.jobs.len() {
            self.jobs.push(Job::default());
        }
        let j = &mut self.jobs[self.used];
        j.bones.clear();
        j.bones.extend(bones);
        check(&j.bones, goals)?;
        (j.root, j.iterations) = (root, iterations);
        j.held = goals.iter().all(|g| g.influence == 0.0);
        if !j.held {
            let (segs, tasks) = (std::mem::take(&mut j.solver.segs), std::mem::take(&mut j.solver.tasks));
            j.solver = Solver::new(world, root.as_ref(), &j.bones, goals, segs, tasks);
        }
        self.used += 1;
        Ok(())
    }
    pub fn run(&mut self) {
        let Batch { jobs, used, jac, svd } = self;
        let mut left: Vec<(&mut Solver, u32)> = Vec::with_capacity(*used);
        for j in jobs[..*used].iter_mut().filter(|j| !j.held) {
            #[cfg(target_arch = "x86_64")]
            if lanes::shape(&j.solver).is_some() {
                left.push((&mut j.solver, j.iterations));
                continue;
            }
            j.solver.run(j.iterations, jac, svd);
        }
        #[cfg(target_arch = "x86_64")]
        while let Some(first) = left.pop() {
            let mut group = vec![first];
            let mut i = 0;
            while i < left.len() {
                if lanes::alike(left[i].0, group[0].0) {
                    group.push(left.swap_remove(i));
                } else {
                    i += 1;
                }
            }
            // SAFETY: `shape` found AVX2.
            unsafe {
                match group[0].0.dofs {
                    3 => lanes::run::<3>(&mut group),
                    6 => lanes::run::<6>(&mut group),
                    _ => lanes::run::<9>(&mut group),
                }
            }
        }
    }
    /// Tree `i`'s bones' poses.
    pub fn poses(&self, i: usize, out: &mut Vec<Mat4>) {
        let j = &self.jobs[i];
        if j.held {
            out.clear();
            out.extend(j.bones.iter().map(|b| b.pose));
        } else {
            j.solver.poses(j.root.as_ref(), &j.bones, out);
        }
    }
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

/// A rotation without its twist about y (`RemoveTwist`: `R * T.transpose()`).
fn untwist(m: &DMat3) -> DMat3 {
    emul(m, &rot(1, twist(m)).transpose())
}

/// Eigen's 3x3 matrix times vector as Blender's solver gets it (Eigen 5, SSE packets of two doubles): rows 0 and 1
/// by a packet, `(a0 b0 + a1 b1) + a2 b2`; row 2 by the scalar unroller, `a0 b0 + (a1 b1 + a2 b2)`.
fn emulv(a: &DMat3, v: DVec3) -> DVec3 {
    let (c0, c1, c2) = (a.x_axis, a.y_axis, a.z_axis);
    DVec3::new(
        c0.x * v.x + c1.x * v.y + c2.x * v.z,
        c0.y * v.x + c1.y * v.y + c2.y * v.z,
        c0.z * v.x + (c1.z * v.y + c2.z * v.z),
    )
}

/// Eigen's 3x3 matrix product, each column as [`emulv`] (a transposed left factor sums every row in order, as
/// glam's product does).
fn emul(a: &DMat3, b: &DMat3) -> DMat3 {
    DMat3::from_cols(emulv(a, b.x_axis), emulv(a, b.y_axis), emulv(a, b.z_axis))
}

/// Eigen's 3x3 `inverse()`: the cofactors over the determinant along the first column (summed in order).
fn einv(m: &DMat3) -> DMat3 {
    let cof = |i: usize, j: usize| {
        let (i1, i2, j1, j2) = ((i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3);
        el(m, i1, j1) * el(m, i2, j2) - el(m, i1, j2) * el(m, i2, j1)
    };
    let det = cof(0, 0) * el(m, 0, 0) + cof(1, 0) * el(m, 1, 0) + cof(2, 0) * el(m, 2, 0);
    let invdet = 1.0 / det;
    // inverse(r, c) = cofactor(c, r) / det
    DMat3::from_cols_array_2d(&std::array::from_fn(|c| std::array::from_fn(|r| cof(c, r) * invdet)))
}

/// The angle about one axis Blender's hinge reads from a rotation (an Euler decomposition).
fn hinge_angle(m: &DMat3, axis: usize) -> f64 {
    let t = (el(m, 0, 0) * el(m, 0, 0) + el(m, 0, 1) * el(m, 0, 1)).sqrt();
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

/// The rotation of a rotation vector: Rodrigues' formula as Blender's segments write it out.
fn exp(v: DVec3) -> DMat3 {
    let theta = v.length();
    if theta < EPS {
        return DMat3::IDENTITY;
    }
    let w = v * (1.0 / theta);
    let (s, c) = (theta.sin(), theta.cos());
    let ci = 1.0 - c;
    let (xs, ys, zs) = (w.x * s, w.y * s, w.z * s);
    let (xx, xy, xz) = (w.x * w.x * ci, w.x * w.y * ci, w.x * w.z * ci);
    let (yy, yz, zz) = (w.y * w.y * ci, w.y * w.z * ci, w.z * w.z * ci);
    DMat3::from_cols(
        DVec3::new(c + xx, zs + xy, -ys + xz),
        DVec3::new(-zs + xy, c + yy, xs + yz),
        DVec3::new(ys + xz, -xs + yz, c + zz),
    )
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
                basis = emul(&rot(a, angle), &rot(1, tw));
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
        // Blender's weight is `1 - stiffness` in 32 bits, the stiffness capped at 1 - STIFF_EPS (a negative one
        // leaves the weight 1)
        let mut weight = [1.0; 3];
        if kind != Kind::Fixed {
            for (k, w) in weight.iter_mut().enumerate().take(kind.dofs()) {
                let s = joint.stiffness[kind.axis(k)] as f32;
                if s >= 0.0 {
                    let s = if f64::from(s) > 1.0 - STIFF_EPS { (1.0 - STIFF_EPS) as f32 } else { s };
                    *w = f64::from(1.0 - s);
                }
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
                emulv(&self.g_rot, if a == 0 { DVec3::new(c, 0.0, s) } else { DVec3::new(-s, 0.0, c) })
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
                // Blender's hinge steps to its limit as `angle + (limit - angle)`
                let delta = a - self.angle;
                self.next_angle = self.angle + delta;
                Some(([delta, 0.0, 0.0], [true, false, false]))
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
                self.next = untwist(&emul(&self.basis, &exp(DVec3::new(dq[0], 0.0, dq[1]))));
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
                self.next = emul(&self.basis, &exp(DVec3::new(dq[0], dq[1], dq[2])));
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
                        self.next = emul(&swing(sx, sz), &rot(1, tau));
                    }
                    return None;
                }
                self.next = emul(&swing(sx, sz), &rot(1, tau));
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
                self.basis = emul(&rot(a, self.angle), &rot(1, self.twist));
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

#[derive(Default)]
struct Solver {
    segs: Vec<Seg>,
    tasks: Vec<Task>,
    /// The root's frame in solver space (turned by the pole).
    root_rot: DMat3,
    /// The pole's tip, goal and target (solver space) and angle.
    pole: Option<(usize, DVec3, DVec3, f64)>,
    /// The influence the result is blended by (a tree with a pole), else 1.
    blend: f32,
    dofs: usize,
}

impl Solver {
    fn new(
        world: &Mat4,
        root_parent: Option<&RootParent>,
        bones: &[Bone],
        goals: &[Goal],
        mut segs: Vec<Seg>,
        mut tasks: Vec<Task>,
    ) -> Solver {
        segs.clear();
        tasks.clear();
        // Blender's `execute_posetree`, in 32 bits: each bone's turn relative to its rest under its parent's pose
        // (both rotations' columns made unit), its head's offset from the parent's tail in the parent's frame, its
        // length scaled by its pose's y
        for b in bones {
            let (parent, start) = match b.parent {
                Some(p) => (Some(bones[p].pose), b.pose.w_axis.truncate() - tail32(&bones[p])),
                None => (root_parent.map(|rp| rp.pose), Vec3::ZERO),
            };
            let r_bone = Mat3::from_mat4(b.pose);
            let length = b.length * len32(r_bone.y_axis);
            let r_bone = normalize_m3_32(r_bone);
            let i_par = invert_m3_32(&normalize_m3_32(parent.map_or(Mat3::IDENTITY, Mat3::from_mat4)));
            let basis = mul3_32(&b.matrix.transpose(), &mul3_32(&i_par, &r_bone));
            let start = mul3v_32(&i_par, start);
            segs.push(Seg::new(b.parent, start.as_dvec3(), b.matrix.as_dmat3(), basis.as_dmat3(), f64::from(length), &b.joint));
        }
        let mut col = 0;
        for s in &mut segs {
            s.col = col;
            col += s.kind.dofs();
        }
        // the goals from world space into the frame of the root's parent (its axes unit) at the root's head, in 32 bits
        let mut rootmat = root_parent.map_or(Mat4::IDENTITY, |rp| normalize_m4_32(rp.pose));
        rootmat.w_axis = bones[0].pose.w_axis.truncate().extend(rootmat.w_axis.w);
        let goalinv = inverse_f32(&mul_f32(world, &rootmat));
        let local = |p: Vec3| mul_col32(&goalinv, p.extend(1.0)).truncate();
        let (mut pole, mut blend, mut blended) = (None, 1.0, false);
        for g in goals {
            let mut goal = local(g.target);
            let pole_at = g.pole.map(|p| (local(p.position), p.angle));
            if pole_at.is_some() {
                // a tree with a pole blends the solve's result by the influence, not the goal
                blended = true;
                blend = g.influence;
            }
            if !blended && g.influence != 1.0 {
                // the goal moved from the chain's end before IK toward the target by the influence
                let (fac, mfac) = (g.influence, 1.0 - g.influence);
                let tip = &bones[g.tip];
                let mut end = tip.pose;
                end.w_axis = tail32(tip).extend(end.w_axis.w);
                let w = mul_f32(&mul_f32(&goalinv, world), &end).w_axis;
                goal = Vec3::new(fac * goal.x + mfac * w.x, fac * goal.y + mfac * w.y, fac * goal.z + mfac * w.z);
            }
            if !(g.use_location && g.weight != 0.0) {
                continue;
            }
            if let Some((at, angle)) = pole_at {
                pole = Some((g.tip, goal.as_dvec3(), at.as_dvec3(), f64::from(angle)));
            }
            let (mut ext, mut n, mut s) = (0.0, 0, Some(g.tip));
            while let Some(i) = s {
                ext += segs[i].extent();
                n += 1;
                s = segs[i].parent;
            }
            tasks.push(Task { tip: g.tip, goal: goal.as_dvec3(), weight: f64::from(g.weight), clamp: ext / (2.0 * n as f64) });
        }
        let wsum: f64 = tasks.iter().map(|t| t.weight).sum();
        if wsum.abs() < EPS {
            tasks.clear();
        }
        let rescale = 1.0 / wsum;
        for t in &mut tasks {
            t.weight *= rescale;
        }
        if tasks.len() > 1 {
            pole = None;
        }
        // the solve's scale: the tree's bones (lengths and offsets) sum to 1 (Blender keeps the factor in 32 bits)
        let total: f64 = segs.iter().map(Seg::extent).sum();
        let scale = f64::from((if total == 0.0 { 1.0 } else { 1.0 / total }) as f32);
        for t in &mut tasks {
            t.goal *= scale;
            t.clamp *= scale;
        }
        for s in &mut segs {
            s.start *= scale;
            s.length *= scale;
        }
        if let Some((_, goal, at, _)) = &mut pole {
            *goal *= scale;
            *at *= scale;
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
            s.g_head = p_tail + emulv(&p_rot, s.start);
            s.g_rot = emul(&emul(&p_rot, &s.rest), &s.basis);
            s.g_tail = s.g_head + s.g_rot.y_axis * s.length;
        }
    }

    /// Turns the root's frame so the chain's bend lies in the plane of the root, the goal and the pole: Blender's
    /// "look-at" frames (rows: across, up, back) of the root-to-end line and of the root-to-goal line.
    fn aim_pole(&mut self) {
        let Some((tip, goal, pole, angle)) = self.pole else { return };
        self.place();
        let root = &self.segs[0];
        let dir = unit64(self.segs[tip].g_tail - root.g_head);
        let up = root.g_rot.x_axis * angle.cos() + root.g_rot.z_axis * angle.sin();
        let pole_dir = unit64(goal - root.g_head);
        let pole_up = unit64(pole - root.g_head);
        let rows = |y: DVec3, up: DVec3| {
            let x = unit64(y.cross(up));
            [x, x.cross(y), -y]
        };
        let [a, b, c] = rows(dir, up);
        let [pa, pb, pc] = rows(pole_dir, pole_up);
        // polemat^T * mat
        let q = DMat3::from_cols(pa, pb, pc) * DMat3::from_cols(a, b, c).transpose();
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

    /// The bones' pose matrices after the solve, armature space: Blender's `make_dmats` and `where_is_ik_bone`, in
    /// 32 bits.
    fn poses(&self, root_parent: Option<&RootParent>, bones: &[Bone], out: &mut Vec<Mat4>) {
        out.clear();
        for (i, (b, s)) in bones.iter().zip(&self.segs).enumerate() {
            let mut basis = s.basis;
            if i == 0 && self.pole.is_some() {
                basis = emul(&emul(&emul(&einv(&s.rest), &self.root_rot), &s.rest), &basis);
            }
            let mut change = (s.orig.transpose() * basis).as_mat3();
            if self.blend != 1.0 {
                change = blend_identity32(&change, self.blend);
            }
            // the bone's matrix relative to its parent's before IK (the root's too), under the parent's after
            let parent = match b.parent {
                Some(p) => Some((bones[p].pose, out[p])),
                None => root_parent.map(|rp| (rp.pose, rp.pose)),
            };
            let mut m = match parent {
                Some((before, after)) => mul_f32(&after, &mul_f32(&inverse_f32(&before), &b.pose)),
                None => b.pose,
            };
            // turned as if its scale were its y scale all round; x and z get theirs, and the turn's, back after
            let size = Vec3::new(len32(m.x_axis.truncate()), len32(m.y_axis.truncate()), len32(m.z_axis.truncate()));
            set_length32(&mut m.x_axis, size.y);
            set_length32(&mut m.z_axis, size.y);
            m = mul_f32(&m, &Mat4::from_mat3(change));
            set_length32(&mut m.x_axis, size.x * len32(change.x_axis));
            set_length32(&mut m.z_axis, size.z * len32(change.z_axis));
            out.push(m);
        }
    }
}

/// Blender's `blend_m3_m3m3(identity, m, t)` in 32 bits: the rotation slerped from none, the scale from 1.
fn blend_identity32(m: &Mat3, t: f32) -> Mat3 {
    let (x, sx) = unit_length32(m.x_axis, 1.0);
    let (y, sy) = unit_length32(m.y_axis, 1.0);
    let (z, sz) = unit_length32(m.z_axis, 1.0);
    let (mut rot, mut size) = (Mat3::from_cols(x, y, z), Vec3::new(sx, sy, sz));
    if det32(&rot) < 0.0 {
        rot = rot * -1.0;
        size = -size;
    }
    let q = slerp_f32([1.0, 0.0, 0.0, 0.0], normalized_quat_f32(&rot), t);
    let s = 1.0 - t;
    let size = Vec3::new(s + t * size.x, s + t * size.y, s + t * size.z);
    mul3_32(&quat_as_is_mat3_f32(q), &Mat3::from_diagonal(size))
}

// ------------------------------------------------------------------------------------------------- 32-bit steps
// Blender's float32 vector and matrix steps (`BLI_math`) as its builds compute them, bit for bit.

fn dot32(a: Vec3, b: Vec3) -> f32 {
    (a.x * b.x + a.y * b.y) + a.z * b.z
}

/// `len_v3`.
fn len32(v: Vec3) -> f32 {
    dot32(v, v).sqrt()
}

/// `normalize_v3_v3_length`: `v` at `length` and `v`'s length (zero, and 0, when `v` is about zero).
fn unit_length32(v: Vec3, length: f32) -> (Vec3, f32) {
    let d = dot32(v, v);
    if d > 1.0e-35 {
        let d = d.sqrt();
        (v * (length / d), d)
    } else {
        (Vec3::ZERO, 0.0)
    }
}

/// `normalize_v3_length` on a matrix column (its fourth number kept).
fn set_length32(c: &mut Vec4, length: f32) {
    *c = unit_length32(c.truncate(), length).0.extend(c.w);
}

/// `normalize_m3`.
fn normalize_m3_32(m: Mat3) -> Mat3 {
    Mat3::from_cols(unit_length32(m.x_axis, 1.0).0, unit_length32(m.y_axis, 1.0).0, unit_length32(m.z_axis, 1.0).0)
}

/// `normalize_m4`: the axes unit, each one's fourth number divided by its length.
fn normalize_m4_32(m: Mat4) -> Mat4 {
    let col = |c: Vec4| {
        let (u, len) = unit_length32(c.truncate(), 1.0);
        u.extend(if len != 0.0 { c.w / len } else { c.w })
    };
    Mat4::from_cols(col(m.x_axis), col(m.y_axis), col(m.z_axis), m.w_axis)
}

/// `mul_m3_m3m3`: each entry's three terms summed in order.
fn mul3_32(a: &Mat3, b: &Mat3) -> Mat3 {
    Mat3::from_cols(mul3v_32(a, b.x_axis), mul3v_32(a, b.y_axis), mul3v_32(a, b.z_axis))
}

/// `mul_m3_v3`.
fn mul3v_32(a: &Mat3, v: Vec3) -> Vec3 {
    (a.x_axis * v.x + a.y_axis * v.y) + a.z_axis * v.z
}

/// `determinant_m3_array`.
fn det32(m: &Mat3) -> f32 {
    let m = m.to_cols_array_2d();
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[1][0] * (m[0][1] * m[2][2] - m[0][2] * m[2][1])
        + m[2][0] * (m[0][1] * m[1][2] - m[0][2] * m[1][1])
}

/// `invert_m3_m3`: the adjugate times the determinant's reciprocal.
fn invert_m3_32(a: &Mat3) -> Mat3 {
    let m = a.to_cols_array_2d();
    let mut r = [
        [
            m[1][1] * m[2][2] - m[1][2] * m[2][1],
            -m[0][1] * m[2][2] + m[0][2] * m[2][1],
            m[0][1] * m[1][2] - m[0][2] * m[1][1],
        ],
        [
            -m[1][0] * m[2][2] + m[1][2] * m[2][0],
            m[0][0] * m[2][2] - m[0][2] * m[2][0],
            -m[0][0] * m[1][2] + m[0][2] * m[1][0],
        ],
        [
            m[1][0] * m[2][1] - m[1][1] * m[2][0],
            -m[0][0] * m[2][1] + m[0][1] * m[2][0],
            m[0][0] * m[1][1] - m[0][1] * m[1][0],
        ],
    ];
    let det = det32(a);
    if det != 0.0 {
        let d = 1.0 / det;
        r.iter_mut().flatten().for_each(|x| *x *= d);
    }
    Mat3::from_cols_array_2d(&r)
}

/// A column through a 4x4 matrix as `mul_m4_m4m4` forms it: the four terms summed in pairs.
fn mul_col32(a: &Mat4, c: Vec4) -> Vec4 {
    (a.x_axis * c.x + a.y_axis * c.y) + (a.z_axis * c.z + a.w_axis * c.w)
}

/// A bone's tail before IK: `pose_head + pose_mat[1] * length`.
fn tail32(b: &Bone) -> Vec3 {
    b.pose.w_axis.truncate() + b.pose.y_axis.truncate() * b.length
}

/// Eigen's `normalized` as Blender's solver takes it: zero for a vector of about zero length.
fn unit64(v: DVec3) -> DVec3 {
    let l = v.length();
    if l < EPS { DVec3::ZERO } else { v / l }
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

    /// The step: SDLS over the singular vectors of the Jacobian (`IK_QJacobian::InvertSDLS`, its sums in its order).
    fn invert(&mut self, svd: &mut Svd) {
        let (m, n) = (self.rows, self.cols);
        let transposed = svd.run(&self.j, m, n);
        // column-major: `u` is m x k, `v` is n x k (Blender: `matrixV`/`matrixU` of Jᵀ when it has fewer rows)
        let (u, v) = if transposed { (&svd.v, &svd.u) } else { (&svd.u, &svd.v) };
        let sigma = &svd.sigma;
        // each column's size: the sum over tasks of its 3-row blocks' lengths
        for c in 0..n {
            self.norms[c] = (0..m / 3)
                .map(|t| (0..3).map(|r| self.get(3 * t + r, c).powi(2)).fold(0.0, |a, x| a + x).sqrt())
                .fold(0.0, |a, x| a + x);
        }
        self.dtheta.iter_mut().for_each(|x| *x = 0.0);
        for (i, &s) in sigma.iter().enumerate() {
            if s <= SINGULAR {
                continue;
            }
            let ui = &u[i * m..(i + 1) * m];
            let w_inv = 1.0 / s;
            let alpha = ui.iter().zip(&self.e).fold(0.0, |a, (x, e)| a + x * e) * w_inv;
            let big_n: f64 =
                ui.chunks_exact(3).map(|b| (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt()).fold(0.0, |a, x| a + x);
            let mut big_m = 0.0;
            let mut max_d: f64 = 0.0;
            for c in 0..n {
                let vc = v[i * n + c];
                big_m += vc.abs() * self.norms[c];
                self.tmp[c] = vc * alpha;
                max_d = max_d.max(self.tmp[c].abs() * self.weight_sqrt[c]);
            }
            big_m *= w_inv;
            let mut gamma = MAX_STEP;
            if big_n < big_m {
                gamma *= big_n / big_m;
            }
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

/// Eigen's `JacobiSVD<MatrixXd>(a, ComputeThinU | ComputeThinV)` as Blender's solver runs it (Eigen 5.0, x86-64-v2:
/// SSE packets of two doubles, no fused multiply-add), bit for bit, in reused memory: the matrix scaled by its
/// largest entry; a taller one reduced to its square `R` by a column-pivoting Householder QR (`U` = Q's first
/// columns, `V` the pivots); two-sided 2x2 Jacobi sweeps to 2 ε of the largest diagonal entry; the diagonal made
/// positive and sorted down. All matrices column-major.
#[derive(Default)]
struct Svd {
    /// The scaled matrix, then its QR (R above the diagonal, the reflectors' essential parts below).
    qr: Vec<f64>,
    /// The square matrix the sweeps diagonalise.
    work: Vec<f64>,
    /// `U` (rows x cols) and `V` (cols x cols).
    u: Vec<f64>,
    v: Vec<f64>,
    sigma: Vec<f64>,
    /// The reflectors' factors, the columns' norms (as updated, as last computed), the pivots, the reflectors'
    /// workspace.
    tau: Vec<f64>,
    norms: Vec<f64>,
    norms_direct: Vec<f64>,
    perm: Vec<usize>,
    tmp: Vec<f64>,
}

/// Eigen's 2x2 rotation `(c, s)`: on rows (`applyOnTheLeft`) `x' = c x + s y`, `y' = -s x + c y`.
#[derive(Clone, Copy)]
struct Rot {
    c: f64,
    s: f64,
}

impl Rot {
    fn transpose(self) -> Rot {
        Rot { c: self.c, s: -self.s }
    }

    /// `JacobiRotation::makeJacobi(x, y, z)`: diagonalises the symmetric `[x y; y z]`.
    fn jacobi(x: f64, y: f64, z: f64) -> Rot {
        let deno = 2.0 * y.abs();
        if deno < f64::MIN_POSITIVE {
            return Rot { c: 1.0, s: 0.0 };
        }
        let tau = (x - z) / deno;
        let w = (tau * tau + 1.0).sqrt();
        let t = if tau > 0.0 { 1.0 / (tau + w) } else { 1.0 / (tau - w) };
        let sign_t = if t > 0.0 { 1.0 } else { -1.0 };
        let n = 1.0 / (t * t + 1.0).sqrt();
        Rot { c: n, s: -sign_t * (y / y.abs()) * t.abs() * n }
    }

    /// `internal::apply_rotation_in_the_plane` on `x` and `y` (nothing for the identity).
    fn apply(self, x: &mut f64, y: &mut f64) {
        let (xi, yi) = (*x, *y);
        *x = self.c * xi + self.s * yi;
        *y = -self.s * xi + self.c * yi;
    }

    fn is_identity(self) -> bool {
        self.c == 1.0 && self.s == 0.0
    }

    /// `applyOnTheLeft(p, q, self)` on a column-major `ld`-row matrix of `cols` columns.
    fn rows(self, a: &mut [f64], ld: usize, cols: usize, p: usize, q: usize) {
        if self.is_identity() {
            return;
        }
        for c in 0..cols {
            let (x, y) = (a[c * ld + p], a[c * ld + q]);
            let (mut x2, mut y2) = (x, y);
            self.apply(&mut x2, &mut y2);
            a[c * ld + p] = x2;
            a[c * ld + q] = y2;
        }
    }

    /// `applyOnTheRight(p, q, self)` on a column-major `ld`-row matrix (its columns turn by the transpose).
    fn cols(self, a: &mut [f64], ld: usize, p: usize, q: usize) {
        let j = self.transpose();
        if j.is_identity() {
            return;
        }
        for r in 0..ld {
            let (mut x, mut y) = (a[p * ld + r], a[q * ld + r]);
            j.apply(&mut x, &mut y);
            a[p * ld + r] = x;
            a[q * ld + r] = y;
        }
    }
}

/// `squaredNorm()`: the squares' sum as Eigen's vectorised reduction adds it (two lanes, a second pair of lanes
/// from four entries on, the lanes added, the odd last entry after), plus the zero imaginary part.
fn squared_norm(x: &[f64]) -> f64 {
    let n = x.len();
    let sq = |i: usize| x[i] * x[i];
    let (end2, end) = (n / 4 * 4, n / 2 * 2);
    let mut res;
    if end == 0 {
        res = sq(0);
    } else {
        let mut p0 = [sq(0), sq(1)];
        if end > 2 {
            let mut p1 = [sq(2), sq(3)];
            for i in (4..end2).step_by(4) {
                p0 = [p0[0] + sq(i), p0[1] + sq(i + 1)];
                p1 = [p1[0] + sq(i + 2), p1[1] + sq(i + 3)];
            }
            p0 = [p0[0] + p1[0], p0[1] + p1[1]];
            if end > end2 {
                p0 = [p0[0] + sq(end2), p0[1] + sq(end2 + 1)];
            }
        }
        res = p0[0] + p0[1];
    }
    for i in end.max(1)..n {
        res += sq(i);
    }
    res + 0.0
}

/// `a.dot(b)` (`internal::inner_product_impl`): pairs of lanes in up to four accumulators, folded 3 into 2, 2 into
/// 1, 1 into 0, the lanes added, the odd last entry after.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    let pr = |k: usize| a[k] * b[k];
    if n < 2 {
        return pr(0);
    }
    let packets = n / 2;
    let (end, quad_end) = (packets * 2, n / 8 * 8);
    let rem = (end - quad_end) / 2;
    let pk = |k: usize| [pr(k), pr(k + 1)];
    let acc = |p: [f64; 2], k: usize| [pr(k) + p[0], pr(k + 1) + p[1]];
    let add = |p: [f64; 2], q: [f64; 2]| [p[0] + q[0], p[1] + q[1]];
    let mut p0 = pk(0);
    let mut p1 = if packets >= 2 { pk(2) } else { [0.0; 2] };
    let mut p2 = if packets >= 3 { pk(4) } else { [0.0; 2] };
    if packets >= 4 {
        let mut p3 = pk(6);
        for k in (8..quad_end).step_by(8) {
            p0 = acc(p0, k);
            p1 = acc(p1, k + 2);
            p2 = acc(p2, k + 4);
            p3 = acc(p3, k + 6);
        }
        if rem >= 1 {
            p0 = acc(p0, quad_end);
        }
        if rem >= 2 {
            p1 = acc(p1, quad_end + 2);
        }
        if rem == 3 {
            p2 = acc(p2, quad_end + 4);
        }
        p2 = add(p2, p3);
    }
    if packets >= 3 {
        p1 = add(p1, p2);
    }
    if packets >= 2 {
        p0 = add(p0, p1);
    }
    let mut res = p0[0] + p0[1];
    for k in end..n {
        res += pr(k);
    }
    res
}

/// One entry of Eigen's row-major matrix-vector product (`general_matrix_vector_product`): two lanes from zero,
/// added, the odd last entry after.
fn gemv_entry(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    let end = n / 2 * 2;
    let mut c = [0.0f64; 2];
    for j in (0..end).step_by(2) {
        c = [a[j] * b[j] + c[0], a[j + 1] * b[j + 1] + c[1]];
    }
    let mut cc = c[0] + c[1];
    for j in end..n {
        cc += a[j] * b[j];
    }
    cc
}

/// `applyHouseholderOnTheLeft(essential, tau, tmp)` on the `rows` x `cols` block at row `r0` of the first `cols`
/// columns of the column-major `ld`-row `a`: `H = I - tau v vᵀ`, `v = [1 essential]`.
#[allow(clippy::too_many_arguments)]
fn householder_left(
    a: &mut [f64],
    ld: usize,
    r0: usize,
    rows: usize,
    cols: usize,
    ess: &[f64],
    tau: f64,
    tmp: &mut [f64],
) {
    debug_assert!(rows > 1 && ess.len() == rows - 1);
    if tau == 0.0 {
        return;
    }
    let col = |j: usize| j * ld + r0;
    let tmp = &mut tmp[..cols];
    for (j, t) in tmp.iter_mut().enumerate() {
        let bottom = &a[col(j) + 1..col(j) + rows];
        // a one-column product is a dot product; the product lands on zeros, times 1
        let p = if cols == 1 { dot(ess, bottom) } else { gemv_entry(ess, bottom) };
        *t = 0.0 + p + a[col(j)];
    }
    for (j, t) in tmp.iter().enumerate() {
        a[col(j)] -= tau * t;
        let k = col(j) + 1;
        for (x, e) in a[k..k + ess.len()].iter_mut().zip(ess) {
            *x -= t * (tau * e);
        }
    }
}

/// The index of the first largest of `x`.
fn arg_max(x: &[f64]) -> usize {
    let mut pos = 0;
    for (i, &v) in x.iter().enumerate().skip(1) {
        if v > x[pos] {
            pos = i;
        }
    }
    pos
}

impl Svd {
    /// Decomposes the row-major `m` x `n` `a` as Blender does: `a` itself when `m >= n`, else `aᵀ` (then `true`).
    fn run(&mut self, a: &[f64], m: usize, n: usize) -> bool {
        let transposed = m < n;
        let (rows, cols) = if transposed { (n, m) } else { (m, n) };
        // a's largest size (Eigen returns nothing for one not finite: Blender's Jacobian never is)
        let mut scale = a.iter().fold(0.0f64, |s, x| s.max(x.abs()));
        if scale == 0.0 {
            scale = 1.0;
        }
        // column-major: the transpose of a row-major matrix is its own memory
        refill(&mut self.qr, rows * cols, 0.0);
        if transposed {
            for (q, x) in self.qr.iter_mut().zip(a) {
                *q = x / scale;
            }
        } else {
            for r in 0..rows {
                for c in 0..cols {
                    self.qr[c * rows + r] = a[r * cols + c] / scale;
                }
            }
        }
        refill(&mut self.work, cols * cols, 0.0);
        refill(&mut self.u, rows * cols, 0.0);
        refill(&mut self.v, cols * cols, 0.0);
        if rows == cols {
            self.work.copy_from_slice(&self.qr);
            for i in 0..cols {
                self.u[i * rows + i] = 1.0;
                self.v[i * cols + i] = 1.0;
            }
        } else {
            self.col_piv_qr(rows, cols);
        }
        self.sweeps(rows, cols);
        for x in self.sigma.iter_mut() {
            *x *= scale;
        }
        // sorted down
        for i in 0..cols {
            let pos = i + arg_max(&self.sigma[i..]);
            if self.sigma[pos] == 0.0 {
                break;
            }
            if pos != i {
                self.sigma.swap(i, pos);
                for r in 0..rows {
                    self.u.swap(i * rows + r, pos * rows + r);
                }
                for r in 0..cols {
                    self.v.swap(i * cols + r, pos * cols + r);
                }
            }
        }
        transposed
    }

    /// `qr_preconditioner_impl<ColPivHouseholderQRPreconditioner, PreconditionIfMoreRowsThanCols>`:
    /// `ColPivHouseholderQR::computeInPlace` on `qr`, `work` = R, `u` = Q's first `cols` columns (the reflectors
    /// applied last to first to the identity), `v` = the pivots.
    fn col_piv_qr(&mut self, rows: usize, cols: usize) {
        let qr = &mut self.qr;
        refill(&mut self.tau, cols, 0.0);
        refill(&mut self.tmp, cols, 0.0);
        refill(&mut self.norms, cols, 0.0);
        refill(&mut self.norms_direct, cols, 0.0);
        self.perm.clear();
        self.perm.extend(0..cols);
        for k in 0..cols {
            self.norms_direct[k] = squared_norm(&qr[k * rows..(k + 1) * rows]).sqrt();
            self.norms[k] = self.norms_direct[k];
        }
        let downdate_threshold = f64::EPSILON.sqrt();
        for k in 0..cols {
            let big = k + arg_max(&self.norms[k..]);
            if big != k {
                for r in 0..rows {
                    qr.swap(k * rows + r, big * rows + r);
                }
                self.norms.swap(k, big);
                self.norms_direct.swap(k, big);
                self.perm.swap(k, big);
            }
            // makeHouseholderInPlace on the column's part from the diagonal down
            let (left, right) = qr.split_at_mut((k + 1) * rows);
            let x = &mut left[k * rows + k..];
            let tail_sq = if x.len() == 1 { 0.0 } else { squared_norm(&x[1..]) };
            let c0 = x[0];
            let beta = if tail_sq <= f64::MIN_POSITIVE {
                self.tau[k] = 0.0;
                x[1..].iter_mut().for_each(|e| *e = 0.0);
                c0
            } else {
                let mut beta = (c0 * c0 + tail_sq).sqrt();
                if c0 >= 0.0 {
                    beta = -beta;
                }
                let d = c0 - beta;
                x[1..].iter_mut().for_each(|e| *e /= d);
                self.tau[k] = (beta - c0) / beta;
                beta
            };
            x[0] = beta;
            // the reflection on the columns right of k, from the diagonal down (`right` starts at column k + 1)
            householder_left(right, rows, k, rows - k, cols - k - 1, &x[1..], self.tau[k], &mut self.tmp[k + 1..]);
            for j in k + 1..cols {
                if self.norms[j] != 0.0 {
                    let mut temp = qr[j * rows + k].abs() / self.norms[j];
                    temp = (1.0 + temp) * (1.0 - temp);
                    temp = if temp < 0.0 { 0.0 } else { temp };
                    let ratio = self.norms[j] / self.norms_direct[j];
                    let temp2 = temp * (ratio * ratio);
                    if temp2 <= downdate_threshold {
                        self.norms_direct[j] = squared_norm(&qr[j * rows + k + 1..(j + 1) * rows]).sqrt();
                        self.norms[j] = self.norms_direct[j];
                    } else {
                        self.norms[j] *= temp.sqrt();
                    }
                }
            }
        }
        for c in 0..cols {
            for r in 0..=c {
                self.work[c * cols + r] = qr[c * rows + r];
            }
        }
        // thin U: the identity's first columns, the reflectors applied last to first
        for i in 0..cols {
            self.u[i * rows + i] = 1.0;
        }
        refill(&mut self.tmp, cols, 0.0);
        for k in (0..cols).rev() {
            let ess = &qr[k * rows + k + 1..(k + 1) * rows];
            householder_left(&mut self.u, rows, k, rows - k, cols, ess, self.tau[k], &mut self.tmp);
        }
        for (i, &p) in self.perm.iter().enumerate() {
            self.v[i * cols + p] = 1.0;
        }
    }

    /// The two-sided Jacobi sweeps on `work` (`cols` square), turning `u` and `v` along; then the singular values,
    /// `u`'s columns flipped where the diagonal is negative.
    fn sweeps(&mut self, rows: usize, cols: usize) {
        let n = cols;
        let w = &mut self.work;
        let precision = 2.0 * f64::EPSILON;
        let mut max_diag = (0..n).map(|i| w[i * n + i].abs()).fold(f64::NEG_INFINITY, f64::max);
        let mut finished = false;
        while !finished {
            finished = true;
            for p in 1..n {
                for q in 0..p {
                    let threshold = f64::MIN_POSITIVE.max(precision * max_diag);
                    if w[q * n + p].abs() > threshold || w[p * n + q].abs() > threshold {
                        finished = false;
                        // real_2x2_jacobi_svd
                        let (mut m00, mut m01) = (w[p * n + p], w[q * n + p]);
                        let (mut m10, mut m11) = (w[p * n + q], w[q * n + q]);
                        let t = m00 + m11;
                        let d = m10 - m01;
                        let rot1 = if d.abs() < f64::MIN_POSITIVE {
                            Rot { c: 1.0, s: 0.0 }
                        } else {
                            let u = t / d;
                            let tmp = (1.0 + u * u).sqrt();
                            Rot { c: u / tmp, s: 1.0 / tmp }
                        };
                        if !rot1.is_identity() {
                            rot1.apply(&mut m00, &mut m10);
                            rot1.apply(&mut m01, &mut m11);
                        }
                        let right = Rot::jacobi(m00, m01, m11);
                        let rt = right.transpose();
                        let left = Rot { c: rot1.c * rt.c - rot1.s * rt.s, s: rot1.c * rt.s + rot1.s * rt.c };
                        left.rows(w, n, n, p, q);
                        left.transpose().cols(&mut self.u, rows, p, q);
                        right.cols(w, n, p, q);
                        right.cols(&mut self.v, n, p, q);
                        max_diag = max_diag.max(w[p * n + p].abs().max(w[q * n + q].abs()));
                    }
                }
            }
        }
        refill(&mut self.sigma, n, 0.0);
        for i in 0..n {
            let a = w[i * n + i];
            self.sigma[i] = a.abs();
            if a < 0.0 {
                self.u[i * rows..(i + 1) * rows].iter_mut().for_each(|x| *x = -*x);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Svd;

    /// `Svd` against Eigen's own `JacobiSVD` as Blender's `IK_QJacobian::Invert` calls it, bit for bit:
    /// `tests/data/ik/eigen_jacobi_svd.txt` holds Jacobians (m x n, row-major) and Blender's `m_svd_u` (m x k),
    /// `m_svd_w`, `m_svd_v` (n x k), recorded by `eigen_jacobi_svd.cpp` built against the Eigen Blender 5.2.3 is
    /// built with (5.0.1) and Blender's flags (`g++ -O2 -march=x86-64-v2`): square, tall and wide shapes, one
    /// column, sums of up to 11 entries, zero columns, a rank-deficient one.
    #[test]
    fn jacobi_svd_is_eigens() {
        let hex = |s: &str| f64::from_bits(u64::from_str_radix(s, 16).unwrap());
        let mut svd = Svd::default();
        for (case, line) in include_str!("../tests/data/ik/eigen_jacobi_svd.txt").lines().enumerate() {
            let mut parts = line.split('|');
            let input: Vec<&str> = parts.next().unwrap().split_whitespace().collect();
            let (m, n): (usize, usize) = (input[0].parse().unwrap(), input[1].parse().unwrap());
            let a: Vec<f64> = input[2..].iter().map(|s| hex(s)).collect();
            let want: Vec<Vec<u64>> =
                parts.map(|p| p.split_whitespace().map(|s| hex(s).to_bits()).collect()).collect();
            let transposed = svd.run(&a, m, n);
            let (u, v) = if transposed { (&svd.v, &svd.u) } else { (&svd.u, &svd.v) };
            let k = svd.sigma.len();
            let rows = |x: &[f64], r: usize| (0..r * k).map(|e| x[(e % k) * r + e / k].to_bits()).collect::<Vec<_>>();
            assert_eq!(rows(u, m), want[0], "case {case} ({m} x {n}): U");
            let sigma: Vec<u64> = svd.sigma.iter().map(|x| x.to_bits()).collect();
            assert_eq!(sigma, want[1], "case {case}: singular values");
            assert_eq!(rows(v, n), want[2], "case {case} ({m} x {n}): V");
        }
    }

    /// Chains of every shape the lanes take, and of some they do not, in one batch: each as solved alone.
    #[test]
    fn a_batch_is_each_tree_alone() {
        use super::*;
        let x = std::cell::Cell::new(11u64);
        let r = || {
            x.set(x.get().wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407));
            ((x.get() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        let mut batch = Batch::default();
        for round in 0..40 {
            batch.clear();
            let mut alone = Vec::new();
            for k in 0..14 {
                let shape: &[bool] = [&[true][..], &[true, false, true], &[true, true, true], &[true, true], &[true, false, true, true, false]][(k + round) % 5];
                let turn = |s: f32| glam::Quat::from_euler(glam::EulerRot::XYZ, r() * s, r() * s, r() * s);
                let mut bones: Vec<Bone> = Vec::new();
                let mut at = Mat4::IDENTITY;
                for (i, &free) in shape.iter().enumerate() {
                    let rest = turn(1.0);
                    let length = 0.3 + 0.1 * i as f32;
                    at *= Mat4::from_quat(rest * turn(if k % 3 == 0 { 0.0 } else { 0.8 }));
                    let joint = Joint {
                        lock: [!free; 3],
                        limit: [k == 13; 3],
                        min: [-0.5; 3],
                        max: [0.5; 3],
                        stiffness: [if k % 4 == 1 { 0.3 } else { 0.0 }; 3],
                        stretch: 0.0,
                    };
                    bones.push(Bone { parent: i.checked_sub(1), matrix: Mat3::from_quat(rest), pose: at, length, joint });
                    at *= Mat4::from_translation(Vec3::Y * length);
                }
                let world = Mat4::from_rotation_translation(turn(3.0), Vec3::new(1.0, 2.0, 0.5));
                let target = if k == 5 { (world * at).w_axis.truncate() } else { world.transform_point3(Vec3::new(r(), r(), r())) };
                let pole = (k % 5 == 2).then(|| Pole { position: Vec3::new(r(), r(), r()) * 3.0, angle: 0.3 });
                let goals = [Goal {
                    tip: shape.len() - 1,
                    target,
                    pole,
                    weight: 1.0,
                    influence: [1.0, 0.6, 0.0][(k + round / 3) % 3],
                    use_location: true,
                    use_rotation: false,
                    orient_weight: 0.0,
                    use_stretch: false,
                }];
                let root = (k % 2 == 0).then(|| RootParent { pose: Mat4::from_quat(turn(1.0)) });
                let n = [100, 500, 7][k % 3];
                alone.push(solve(&world, root.as_ref(), &bones, &goals, n).unwrap());
                batch.add(&world, root, bones.iter().copied(), &goals, n).unwrap();
            }
            batch.run();
            let mut out = Vec::new();
            for (i, a) in alone.iter().enumerate() {
                batch.poses(i, &mut out);
                let bits = |m: &[Mat4]| m.iter().flat_map(|m| m.to_cols_array()).map(f32::to_bits).collect::<Vec<_>>();
                assert_eq!(bits(a), bits(&out), "tree {i} of round {round}");
            }
        }
    }
}
