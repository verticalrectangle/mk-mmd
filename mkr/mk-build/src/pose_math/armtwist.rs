//! Arm twist (docs/design.md: Posing, Moves, Checks): how far a forearm turns about its own length (pronation and
//! supination) and an upper arm about its own (humeral rotation), measured one way by the `joint_limits` check, held by
//! the pose stage's arm rig and kept by the moves library's elbow choice. Any frame. Grade B: within 1e-12 degrees
//! of the Python.
//!
//! Both are the swing-twist twist of a bone's posed rotation relative to its parent's, against the rest pose:
//! `D = R_parent P_parent⁻¹ P_child R_child⁻¹` (posed P and rest R rotations, in one frame), its twist about the
//! child's rest axis pointing out along the arm, signed so that + is supination of the forearm and external rotation of
//! the upper arm on either side. The forearm's child is the hand (the wrist bone) and its parent the elbow, so the twist
//! bone's roll and any the wrist adds both count; the upper arm's child is the arm's distal frame (its twist bone, else
//! the arm bone) and its parent the chest, so a rig or a motion that splits the turn between the arm and its twist bone
//! reads the same.
//!
//! MMD rests the arms out, palms down, and the pose stage's arm IK folds the elbow forward from there ([`PREBEND`]): the
//! crease of the elbow faces forward at rest, so the rest roll is the forearm's neutral (mid-prone, the thumb forward)
//! and the humerus's. The arm IK is a hinge ([`hinge`]): its elbow frame is the rest one turned so the rest fold's plane
//! goes to the plane of the shoulder, elbow and wrist, which predicts both twists of an arm the IK poses from where its
//! joints and its hand are ([`twists`]), within about a degree.

use crate::nums::{rotation, unit_or};
use glam::{DMat3, DVec3};

/// Degrees from the rest roll: pronation, supination (a human forearm turns ~80-90 each way from mid-prone; a hand
/// fretting a guitar neck takes ~100).
pub const FOREARM: (f64, f64) = (-90.0, 100.0);
/// Degrees: internal, external rotation of the upper arm (~70-90 each way, depending on how far the arm is raised; a hand
/// behind the back takes ~80 in), the external bound widening as the arm rises above the shoulder ([`upper_limits`]).
pub const UPPER: (f64, f64) = (-95.0, 95.0);
/// Degrees the arm IK folds the forearm toward the front before it solves (the pose stage).
pub const PREBEND: f64 = 20.0;
/// The character's front in its own frame (x its left, y behind it, z up).
pub const FRONT: DVec3 = DVec3::new(0.0, -1.0, 0.0);
/// ... and its down.
pub const DOWN: DVec3 = DVec3::new(0.0, 0.0, -1.0);

/// The left arm's directions at rest: upper arm, forearm, hand, and where the palm faces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RestArm {
    pub upper: DVec3,
    pub fore: DVec3,
    pub dir: DVec3,
    pub palm: DVec3,
}

/// A typical MMD left arm at rest: 30 degrees down, straight, palm down.
pub const REST: RestArm = RestArm {
    upper: DVec3::new(0.866, 0.0, -0.5),
    fore: DVec3::new(0.866, 0.0, -0.5),
    dir: DVec3::new(0.866, 0.0, -0.5),
    palm: DVec3::new(-0.5, 0.0, -0.866),
};

/// An arm the IK poses: shoulder, elbow and wrist, the way the hand points and the way its palm faces, and the elbow's
/// pole for an arm too straight to show its fold (points and directions in the character's frame).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArmPose {
    pub shoulder: DVec3,
    pub elbow: DVec3,
    pub wrist: DVec3,
    pub dir: DVec3,
    pub palm: DVec3,
    pub pole: Option<DVec3>,
}

/// + supination and external rotation, for an axis pointing out along the arm.
#[inline]
fn sign(right: bool) -> f64 {
    if right { 1.0 } else { -1.0 }
}

/// Degrees an upper arm pointing along `upper_dir` (arm head to elbow head) is raised from hanging along `down` (the
/// chest's down: its rest -Z as it stands, [`DOWN`]): 0 hanging, 90 level, 180 overhead.
pub fn elevation(upper_dir: DVec3, down: DVec3) -> f64 {
    unit_or(upper_dir).dot(unit_or(down)).clamp(-1.0, 1.0).acos().to_degrees()
}

/// (lo, hi) degrees of the upper arm's twist at `elev` degrees of [`elevation`]: [`UPPER`], the external bound widened by
/// as much as the arm is raised past level (an arm raised overhead out to the side turns ~90 out on its way up, and
/// swing-twist from the rest reads an arm raised forward overhead near 180).
pub fn upper_limits(elev: f64) -> (f64, f64) {
    (UPPER.0, UPPER.1 + (elev - 90.0).max(0.0))
}

/// The unit quaternion (w, x, y, z), w >= 0, of a rotation matrix (Shepperd's method: from its largest diagonal term).
#[inline]
pub fn quaternion(d: &DMat3) -> [f64; 4] {
    let m = |i: usize, j: usize| d.col(j)[i];
    let tr = m(0, 0) + m(1, 1) + m(2, 2);
    let size = [tr, m(0, 0), m(1, 1), m(2, 2)];
    let k = (1..4).fold(0, |k, i| if size[i] > size[k] { i } else { k });
    let root = |v: f64| 2.0 * v.max(1e-12).sqrt();
    let (wx, wy, wz) = (m(2, 1) - m(1, 2), m(0, 2) - m(2, 0), m(1, 0) - m(0, 1));
    let (xy, xz, yz) = (m(0, 1) + m(1, 0), m(0, 2) + m(2, 0), m(1, 2) + m(2, 1));
    let q = match k {
        0 => {
            let s = root(1.0 + tr);
            [0.25 * s, wx / s, wy / s, wz / s]
        }
        1 => {
            let s = root(1.0 + m(0, 0) - m(1, 1) - m(2, 2));
            [wx / s, 0.25 * s, xy / s, xz / s]
        }
        2 => {
            let s = root(1.0 - m(0, 0) + m(1, 1) - m(2, 2));
            [wy / s, xy / s, 0.25 * s, yz / s]
        }
        _ => {
            let s = root(1.0 - m(0, 0) - m(1, 1) + m(2, 2));
            [wz / s, xz / s, yz / s, 0.25 * s]
        }
    };
    let n = mk_base::exact::norm(&q);
    let n = if q[0] < 0.0 { -n } else { n };
    q.map(|x| x / n)
}

/// Degrees in (-180, 180] that the rotation `d` turns about `axis`, right-handed: the twist of its swing-twist
/// decomposition (`d` = swing . twist, the swing about an axis square to `axis`).
#[inline]
pub fn twist(d: &DMat3, axis: DVec3) -> f64 {
    let [w, x, y, z] = quaternion(d);
    let t = 2.0 * DVec3::new(x, y, z).dot(unit_or(axis)).atan2(w).to_degrees();
    if t <= -180.0 {
        t + 360.0
    } else if t > 180.0 {
        t - 360.0
    } else {
        t
    }
}

/// Degrees a child bone turns about `axis` (its rest axis, out along the arm) relative to its parent, against the rest
/// pose, + supination or external rotation: `posed` and `rest` the (parent, child) rotations, unscaled, in one frame.
pub fn relative_twist(posed: (&DMat3, &DMat3), rest: (&DMat3, &DMat3), axis: DVec3, right: bool) -> f64 {
    let d = *rest.0 * posed.0.transpose() * *posed.1 * rest.1.transpose();
    sign(right) * twist(&d, axis)
}

/// The rotation whose columns are `x`, `y` made square to it, and their cross.
#[inline]
pub fn basis(x: DVec3, y: DVec3) -> DMat3 {
    let x = unit_or(x);
    let y = unit_or(y - y.dot(x) * x);
    DMat3::from_cols(x, y, x.cross(y))
}

/// The elbow's fold axis at rest as the arm IK starts from it (the left arm, the character's frame): the normal of the
/// plane of the rest upper arm and the forearm folded [`PREBEND`] toward the front.
pub fn rest_hinge(rest: &RestArm) -> DVec3 {
    let (u, a) = (unit_or(rest.upper), unit_or(rest.fore));
    let mut fold = a.cross(FRONT);
    if fold.length() < 1e-6 {
        // a forearm pointing straight ahead at rest folds up
        fold = a.cross(DVec3::Z);
    }
    unit_or(u.cross(rotation(unit_or(fold), PREBEND.to_radians()) * a))
}

/// The fold axis of an arm from its shoulder over its elbow to its wrist; for an arm too straight to tell, from the side
/// its `pole` is on (None: the elbow's own side).
#[inline]
pub fn hinge(shoulder: DVec3, elbow: DVec3, wrist: DVec3, pole: Option<DVec3>) -> DVec3 {
    let n = (elbow - shoulder).cross(wrist - elbow);
    let reach = wrist - shoulder;
    match pole {
        Some(p) if !(n.length() > 1e-4 * reach.length().powi(2)) => {
            let sw = unit_or(reach);
            let v = (p - shoulder) - (p - shoulder).dot(sw) * sw;
            unit_or(v.cross(sw))
        }
        _ => unit_or(n),
    }
}

/// A rest arm made ready to read the twists of many posed arms.
#[derive(Clone, Copy, Debug)]
pub struct Reader {
    /// Points and directions of the right arm times this are the left's.
    mirror: DVec3,
    upper: DVec3,
    fore: DVec3,
    upper_back: DMat3,
    fore_back: DMat3,
    hand_back: DMat3,
}

impl Reader {
    /// `rest` is the left arm's; a right arm is mirrored onto it.
    pub fn new(rest: &RestArm, right: bool) -> Self {
        let (upper, fore, h) = (unit_or(rest.upper), unit_or(rest.fore), rest_hinge(rest));
        Reader {
            mirror: DVec3::new(if right { -1.0 } else { 1.0 }, 1.0, 1.0),
            upper,
            fore,
            upper_back: basis(upper, h).transpose(),
            fore_back: basis(fore, h).transpose(),
            hand_back: basis(rest.dir, rest.palm).transpose(),
        }
    }

    /// (forearm, upper arm) twist in degrees, + supination and external rotation.
    #[inline]
    pub fn twists(&self, arm: &ArmPose) -> (f64, f64) {
        let m = self.mirror;
        let (s, e, w) = (arm.shoulder * m, arm.elbow * m, arm.wrist * m);
        let h = hinge(s, e, w, arm.pole.map(|p| p * m));
        let elbow = basis(w - e, h) * self.fore_back;
        let upper = basis(e - s, h) * self.upper_back;
        let hand = basis(arm.dir * m, arm.palm * m) * self.hand_back;
        (-twist(&(elbow.transpose() * hand), self.fore), -twist(&upper, self.upper))
    }
}

/// (forearm, upper arm) twist in degrees (+ supination, external rotation) of an arm an IK poses. The elbow is a hinge:
/// its frame is the rest one turned so the rest fold axis ([`rest_hinge`]) lies along [`hinge`], the upper arm's
/// likewise. Many arms of one rest: one [`Reader`].
pub fn twists(rest: &RestArm, right: bool, arm: &ArmPose) -> (f64, f64) {
    Reader::new(rest, right).twists(arm)
}

/// A rest palm normal `n` (from the index and little fingers' roots about the wrist) facing away from `up`, the
/// armature's own up as it stands in the world: MMD rests the palms down in the armature's frame, whatever way the body
/// lies (decided by the world's z, a body on its back gets its palms turned up).
pub fn palm_down(n: DVec3, up: DVec3) -> DVec3 {
    if n.dot(up) > 0.0 { -n } else { n }
}

/// How far (degrees, >= 0) `value` lies outside `limits` (lo, hi) narrowed by `margin` on each side; 0 inside.
pub fn excess(value: f64, limits: (f64, f64), margin: f64) -> f64 {
    (limits.0 + margin - value).max(value - limits.1 + margin).max(0.0)
}
