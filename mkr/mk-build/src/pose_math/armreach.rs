//! Where an arm's elbow can be for a wrist placed at `w`, and how straight the wrist can then be: the elbow swings round
//! the shoulder-wrist line ([`circle`]), kept out of the body (not inward of the shoulder) and below the shoulder
//! ([`elbows`]). The pose stage scores grips with it; the wheel grip solver keeps the hand where the forearm can meet it;
//! the move compiler predicts the elbow an arm IK gives ([`pole_elbow`]) to keep a wrist natural, and turns the elbow
//! round the circle to keep the arm's twist in range. Any frame. Grade A for the elbows
//! (the same bits), the wrist's bend within 1e-12 degrees.

use glam::DVec3;

/// Metres: an allowed elbow is at least this far below its shoulder ...
pub const ELBOW_DOWN: f64 = 0.05;
/// ... and not inward of it; degrees: the elbow circle is sampled in these steps.
pub const ELBOW_STEP: f64 = 3.0;
/// Metres: the pose stage's default elbow pole from the shoulder: outward, behind, below.
pub const POLE: [f64; 3] = [0.45, 0.25, 0.30];

/// An arm to place: its shoulder and wrist, the lengths of its upper arm and its forearm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reach {
    pub shoulder: DVec3,
    pub wrist: DVec3,
    pub upper: f64,
    pub fore: f64,
}

impl Reach {
    /// The angle at the shoulder between the upper arm and the line to a wrist `c` away.
    fn shoulder_angle(&self, c: f64) -> f64 {
        let (a, b) = (self.upper, self.fore);
        ((a * a + c * c - b * b) / (2.0 * a * c)).clamp(-1.0, 1.0).acos()
    }

    /// The elbow the arm IK gives with its pole target at `pole`: in the plane of shoulder, wrist and pole, on the pole's
    /// side of the shoulder-wrist line; the straight arm's when the wrist is out of reach.
    pub fn pole_elbow(&self, pole: DVec3) -> DVec3 {
        let s = self.shoulder;
        let sw = self.wrist - s;
        let c = sw.length();
        if c < 1e-9 {
            return s;
        }
        let u = sw / c;
        if c >= self.upper + self.fore {
            return s + self.upper * u;
        }
        let v = (pole - s) - (pole - s).dot(u) * u;
        let n = v.length();
        let v = if n > 1e-9 {
            v / n
        } else {
            let side = u.cross(DVec3::Z);
            side / side.length().max(1e-9)
        };
        let (sin, cos) = self.shoulder_angle(c).sin_cos();
        s + self.upper * (cos * u + sin * v)
    }

    /// (elbow, unit direction) of every elbow the arm can have, `step` degrees apart round the shoulder-wrist line from
    /// the side square to it and `up` (`out` where the line runs along `up`), and for each the direction from that line
    /// toward it (the side its pole is on); the straight arm's for all of them when the wrist is out of reach (the IK
    /// then stretches the arm toward it); none when the wrist is on the shoulder.
    pub fn circle(&self, step: f64, up: DVec3, out: DVec3) -> Vec<(DVec3, DVec3)> {
        let s = self.shoulder;
        let sw = self.wrist - s;
        let c = sw.length();
        if c < 1e-6 {
            return Vec::new();
        }
        let u = sw / c;
        let mut p = u.cross(up);
        if p.length() < 1e-6 {
            p = u.cross(out);
        }
        p /= p.length();
        let q = u.cross(p);
        let straight = c >= self.upper + self.fore;
        let (sin, cos) = self.shoulder_angle(c).sin_cos();
        (0..(360.0 / step).ceil() as usize)
            .map(|i| {
                let (fs, fc) = (i as f64 * step).to_radians().sin_cos();
                let v = fc * p + fs * q;
                (s + self.upper * if straight { u } else { cos * u + sin * v }, v)
            })
            .collect()
    }

    /// Every elbow of [`circle`](Self::circle) that is not inward of the shoulder (along `out`) and at least `down` below
    /// it (along `up`); the straight arm's when the wrist is out of reach; none when none is allowed.
    pub fn elbows(&self, up: DVec3, out: DVec3, step: f64, down: f64) -> Vec<DVec3> {
        let s = self.shoulder;
        let c = (self.wrist - s).length();
        let ok = |e: &DVec3| (*e - s).dot(out) >= 0.0 && (*e - s).dot(up) <= -down;
        if c < 1e-6 {
            Vec::new()
        } else if c >= self.upper + self.fore {
            let e = s + self.upper * (self.wrist - s) / c;
            if ok(&e) { vec![e] } else { Vec::new() }
        } else {
            self.circle(step, up, out).into_iter().map(|(e, _)| e).filter(ok).collect()
        }
    }

    /// (degrees, elbow) of the straightest wrist the allowed elbows give a hand pointing along the unit `hand_dir`; None
    /// when no elbow is allowed.
    pub fn min_bend(&self, up: DVec3, out: DVec3, hand_dir: DVec3) -> Option<(f64, DVec3)> {
        let mut best: Option<(f64, DVec3)> = None;
        for e in self.elbows(up, out, ELBOW_STEP, ELBOW_DOWN) {
            let d = bend(e, self.wrist, hand_dir);
            if best.is_none_or(|b| d < b.0) {
                best = Some((d, e));
            }
        }
        best
    }
}

/// Degrees between the forearm from `elbow` to `wrist` and the hand's unit direction.
#[inline]
pub fn bend(elbow: DVec3, wrist: DVec3, hand_dir: DVec3) -> f64 {
    let d = wrist - elbow;
    (d / d.length()).dot(hand_dir).clamp(-1.0, 1.0).acos().to_degrees()
}
