//! The arm of a hung figure: its elbow as the arm IK bends it, and its hand going on along the forearm.

use super::Side;
use glam::{DMat3, DVec3};

/// `v` as a unit vector; one of no length stays as it is.
pub(super) fn unit(v: DVec3) -> DVec3 {
    let n = v.length();
    if n > 1e-12 { v / n } else { v }
}

/// The left arm's rest directions (her frame).
#[derive(Clone, Copy, Debug)]
pub struct RestArm {
    pub upper: DVec3,
    pub fore: DVec3,
    pub dir: DVec3,
    pub palm: DVec3,
}

/// The rotation whose columns are `x`, `y` made square to it, and their cross.
fn basis(x: DVec3, y: DVec3) -> DMat3 {
    let x = unit(x);
    let y = unit(y - y.dot(x) * x);
    DMat3::from_cols(x, y, x.cross(y))
}

fn rotation(axis: DVec3, deg: f64) -> DMat3 {
    DMat3::from_axis_angle(unit(axis), deg.to_radians())
}

/// The degrees the arm IK folds the forearm toward the front before it solves.
const PREBEND: f64 = 20.0;

/// The elbow's fold axis at rest as the arm IK starts from it.
fn rest_hinge(rest: &RestArm) -> DVec3 {
    let (u, a) = (unit(rest.upper), unit(rest.fore));
    let fold = a.cross(-DVec3::Y);
    // a forearm pointing straight ahead at rest folds up
    let fold = if fold.length() < 1e-6 { a.cross(DVec3::Z) } else { fold };
    unit(u.cross(rotation(fold, PREBEND) * a))
}

/// The elbow of an arm from shoulder `s` over an upper arm `a` and a forearm `b` m long to wrist `w`, bent toward the pole
/// `p`: the arm IK's answer, as the pose stage's rig gives it.
pub fn two_bone(s: DVec3, w: DVec3, p: DVec3, a: f64, b: f64) -> DVec3 {
    let d = w - s;
    let l = d.length().max((a - b).abs() + 1e-3).min(a + b - 1e-4);
    let u = unit(d);
    let x = (a * a - b * b + l * l) / (2.0 * l);
    let h = (a * a - x * x).max(0.0).sqrt();
    let v = p - s;
    s + x * u + h * unit(v - v.dot(u) * u)
}

/// How a figure's hands go on along their forearms.
pub struct Hands {
    rest: RestArm,
    from: DMat3,
}

impl Hands {
    pub fn new(rest: &RestArm) -> Self {
        Hands { rest: *rest, from: basis(rest.fore, rest_hinge(rest)).transpose() }
    }

    /// The direction and the palm of the hand of an arm posed `s`, `e`, `w` (her frame) going on along its forearm, turned
    /// `supinate` degrees from the forearm's neutral (mid-prone: the palm as the rest pose's, carried round by the elbow's
    /// hinge), + palm up. The right arm is mirrored onto the left's rest.
    pub fn frame(&self, side: Side, s: DVec3, e: DVec3, w: DVec3, supinate: f64) -> (DVec3, DVec3) {
        let m = DVec3::new(side.sign(), 1.0, 1.0);
        let (s, e, w) = (s * m, e * m, w * m);
        let fore = w - e;
        let turned = basis(fore, unit((e - s).cross(fore))) * self.from;
        let r = rotation(fore, -supinate) * turned;
        (r * self.rest.dir * m, r * self.rest.palm * m)
    }
}
