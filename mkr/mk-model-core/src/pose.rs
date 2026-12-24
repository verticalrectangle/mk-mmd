//! A figure posed by its own weights (the posing half of `model/lab.py`): local rotations about the bones' rest heads,
//! rotation grants, linear blend skinning, and the poses the lab shows.

use crate::part::{Bone, Mesh};
use anyhow::{Context, Result, bail};
use glam::{DMat3, DQuat, DVec3, dvec3};
use mk_base::bonemap;
use mk_geo::num::unit_or;
use rayon::prelude::*;
use std::collections::HashMap;

/// A turn and a move: `p -> turn p + shift`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rigid {
    pub turn: DMat3,
    pub shift: DVec3,
}

impl Rigid {
    pub const REST: Rigid = Rigid { turn: DMat3::IDENTITY, shift: DVec3::ZERO };
}

/// The bones as posing needs them.
#[derive(Clone, Debug)]
pub struct Rig {
    pub heads: Vec<DVec3>,
    pub tails: Vec<DVec3>,
    pub parents: Vec<Option<usize>>,
    /// The bone each takes a share of its rotation from, and the share.
    pub grants: Vec<Option<(usize, f64)>>,
    /// Parents and grant parents before the bones that hang on them.
    order: Vec<usize>,
    /// Semantic name -> bone.
    sem: HashMap<String, usize>,
    names: HashMap<String, usize>,
}

/// A local rotation for some of the bones.
pub type Turns = HashMap<usize, DMat3>;

fn unit(v: DVec3) -> DVec3 {
    unit_or(v, 1e-12)
}

fn about(axis: DVec3, degrees: f64) -> DMat3 {
    DMat3::from_axis_angle(unit(axis), degrees.to_radians())
}

/// The least rotation taking direction `a` onto direction `b`.
fn between(a: DVec3, b: DVec3) -> DMat3 {
    let (a, b) = (unit(a), unit(b));
    let v = a.cross(b);
    let (s, c) = (v.length(), a.dot(b));
    if s >= 1e-9 {
        DMat3::from_axis_angle(v / s, s.atan2(c))
    } else if c > 0.0 {
        DMat3::IDENTITY
    } else {
        about(a.cross(if a.x.abs() < 0.9 { DVec3::X } else { DVec3::Y }), 180.0)
    }
}

/// The angle about `axis` that takes v's part across the axis onto `to`'s (rad).
fn roll(v: DVec3, to: DVec3, axis: DVec3) -> f64 {
    let axis = unit(axis);
    let (p, q) = (v - v.dot(axis) * axis, to - to.dot(axis) * axis);
    if p.length() < 1e-9 || q.length() < 1e-9 {
        return 0.0;
    }
    let (p, q) = (unit(p), unit(q));
    p.cross(q).dot(axis).atan2(p.dot(q))
}

const DIGITS: [(&str, [&str; 4]); 5] = [
    ("thumb", ["thumb0", "thumb1", "thumb2", "thumb_tip"]),
    ("index", ["index1", "index2", "index3", "index_tip"]),
    ("middle", ["middle1", "middle2", "middle3", "middle_tip"]),
    ("ring", ["ring1", "ring2", "ring3", "ring_tip"]),
    ("little", ["little1", "little2", "little3", "little_tip"]),
];
/// Finger curls (degrees at the three joints, + towards the palm; thumb, index, middle, ring, little) and the fingers'
/// spread at the root (degrees about the palm's normal, + towards the little finger).
type Hand = ([[f64; 3]; 5], [f64; 5]);
const HANDS: [(&str, Hand); 4] = [
    ("relaxed", ([[4., 10., 12.], [14., 22., 10.], [16., 24., 12.], [18., 26., 13.], [20., 28., 14.]], [0.; 5])),
    ("curled", ([[8., 25., 30.], [40., 55., 35.], [42., 58., 36.], [44., 60., 38.], [46., 62., 40.]], [0.; 5])),
    ("fist", ([[20., 40., 45.], [80., 95., 60.], [82., 97., 62.], [84., 98., 62.], [86., 100., 62.]], [0.; 5])),
    ("spread", ([[0.; 3]; 5], [0., 10., 0., -8., -18.])),
];
pub const POSES: [&str; 8] = ["rest", "relaxed", "curled", "fist", "spread", "arms_down", "tpose", "sit"];
/// arms_down: the upper arm this far below horizontal.
const ARMS_DOWN: f64 = 75.0;

/// Along the hand, across it towards the little finger, out of the palm.
#[derive(Clone, Copy, Debug)]
pub struct Hold {
    pub along: DVec3,
    pub across: DVec3,
    pub out: DVec3,
}

impl Hold {
    /// The thumb folds over the fingers in a fist: it flexes towards this, not towards the palm.
    fn thumb_to(&self) -> DVec3 {
        unit(self.across + 0.5 * self.out)
    }
}

impl Rig {
    pub fn new(bones: &[Bone]) -> Rig {
        let names: HashMap<&str, usize> = bones.iter().enumerate().map(|(i, b)| (b.name.as_str(), i)).collect();
        let parents: Vec<_> = bones.iter().map(|b| names.get(b.parent.as_str()).copied()).collect();
        let grants: Vec<_> = bones
            .iter()
            .map(|b| b.grant.as_ref().filter(|g| g.rotate).and_then(|g| Some((*names.get(g.parent.as_str())?, g.ratio))))
            .collect();
        let tail = |b: &Bone| names.get(b.tail_bone.as_str()).map(|&t| bones[t].head).or(b.tail).unwrap_or(b.head);
        let own: Vec<&str> = bones.iter().map(|b| b.name.as_str()).collect();
        Rig::of(&own, bones.iter().map(|b| b.head).collect(), bones.iter().map(tail).collect(), parents, grants)
    }

    /// A rig from its columns; of two bones of a name the first goes by it.
    pub fn of<S: AsRef<str>>(
        bones: &[S], heads: Vec<DVec3>, tails: Vec<DVec3>, parents: Vec<Option<usize>>, grants: Vec<Option<(usize, f64)>>,
    ) -> Rig {
        let mut names = HashMap::with_capacity(bones.len());
        for (i, b) in bones.iter().enumerate() {
            names.entry(b.as_ref().to_owned()).or_insert(i);
        }
        let sem = bonemap::build_map(bones.iter().map(|b| (b.as_ref(), b.as_ref()))).into_iter().map(|(s, b)| (s, names[&b])).collect();
        Rig { order: order(&parents, &grants), heads, tails, parents, grants, sem, names }
    }

    /// The bone of a semantic name, its side with it (`wrist.L`).
    pub fn sem(&self, name: &str) -> Option<usize> {
        self.sem.get(name).copied()
    }

    /// Which bones hang from `b` (itself too), those that take their rotation from one of them counted in.
    pub fn subtree(&self, b: usize) -> Vec<bool> {
        let mut out = vec![false; self.heads.len()];
        let mut stack = vec![b];
        while let Some(b) = stack.pop() {
            if !std::mem::replace(&mut out[b], true) {
                stack.extend((0..out.len()).filter(|&i| self.parents[i] == Some(b) || self.grants[i].is_some_and(|g| g.0 == b)));
            }
        }
        out
    }

    pub fn bone(&self, semantic: &str, side: char) -> Option<usize> {
        self.sem.get(&format!("{semantic}.{side}")).copied()
    }

    /// Every bone's transform for the local rotations `turns`; a granted bone adds its share of the other's rotation.
    pub fn matrices(&self, turns: &Turns) -> Vec<Rigid> {
        let mut out = vec![Rigid::REST; self.heads.len()];
        let mut own: Vec<Option<DMat3>> = vec![None; self.heads.len()];
        for &b in &self.order {
            let mut turn = turns.get(&b).copied();
            if let Some((from, share)) = self.grants[b]
                && let Some(r) = own[from]
            {
                let (axis, angle) = DQuat::from_mat3(&r).to_axis_angle();
                // the angle of the shorter way round
                let angle = if angle > std::f64::consts::PI { angle - std::f64::consts::TAU } else { angle };
                let part = DMat3::from_axis_angle(axis, angle * share);
                turn = Some(turn.map_or(part, |t| part * t));
            }
            let base = self.parents[b].map_or(Rigid::REST, |p| out[p]);
            own[b] = turn;
            out[b] = turn.map_or(base, |r| Rigid {
                turn: base.turn * r,
                shift: base.turn * (self.heads[b] - r * self.heads[b]) + base.shift,
            });
        }
        out
    }

    pub fn hold(&self, side: char) -> Option<Hold> {
        let head = |n: &str| self.bone(n, side).map(|b| self.heads[b]);
        let along = unit(head("middle1")? - head("wrist")?);
        let r = head("little1")? - head("index1")?;
        let across = unit(r - r.dot(along) * along);
        let out = if side == 'L' { across.cross(along) } else { along.cross(across) };
        Some(Hold { along, across, out })
    }

    /// A digit's three bones and its four joints; without a bone at its tip the last one's tail.
    fn digit(&self, joints: &[&str; 4], side: char) -> Option<([usize; 3], [DVec3; 4])> {
        let mut at = [0; 3];
        for (at, j) in at.iter_mut().zip(joints) {
            *at = self.bone(j, side)?;
        }
        let tip = self.bone(joints[3], side).map_or(self.tails[at[2]], |b| self.heads[b]);
        let [a, b, c] = at.map(|b| self.heads[b]);
        Some((at, [a, b, c, tip]))
    }

    fn fingers(&self, side: char, (curl, spread): &Hand, out: &mut Turns) -> Result<()> {
        let h = self.hold(side).context("no wrist or knuckle bones")?;
        let sign = if side == 'L' { 1.0 } else { -1.0 };
        for (f, (name, joints)) in DIGITS.iter().enumerate() {
            let Some((bones, p)) = self.digit(joints, side) else { continue };
            let mut dir = h.along;
            for k in 0..3 {
                let d = p[k + 1] - p[k];
                if d.length() > 1e-6 {
                    dir = unit(d);
                }
                let mut r = DMat3::IDENTITY;
                if curl[f][k] != 0.0 {
                    r = about(dir.cross(if *name == "thumb" { h.thumb_to() } else { h.out }), curl[f][k]);
                }
                if k == 0 && spread[f] != 0.0 {
                    r = about(h.out, sign * spread[f]) * r;
                }
                if r != DMat3::IDENTITY {
                    out.insert(bones[k], r);
                }
            }
        }
        Ok(())
    }

    /// The local rotations of a pose, both sides. `arms_down` lowers the upper arms; `tpose` is VRM's T-pose.
    pub fn pose(&self, name: &str) -> Result<Turns> {
        let mut out = Turns::new();
        if name == "rest" {
            return Ok(out);
        }
        for side in ['L', 'R'] {
            let sign = if side == 'L' { 1.0 } else { -1.0 };
            match name {
                "tpose" => self.t_pose(side, sign, &mut out),
                "arms_down" => {
                    let (Some(arm), Some(elbow)) = (self.bone("arm", side), self.bone("elbow", side)) else { continue };
                    let d = self.heads[elbow] - self.heads[arm];
                    let below = (-d.z).atan2(d.x.abs()).to_degrees();
                    out.insert(arm, about(DVec3::Y, sign * (ARMS_DOWN - below)));
                }
                "sit" => {
                    for (bone, degrees) in [("leg", -90.0), ("knee", 90.0)] {
                        out.extend(self.bone(bone, side).map(|b| (b, about(DVec3::X, degrees))));
                    }
                }
                _ => {
                    let Some((_, hand)) = HANDS.iter().find(|h| h.0 == name) else {
                        bail!("no pose '{name}'; poses: {}", POSES.join(", "))
                    };
                    if self.bone("wrist", side).is_some() {
                        self.fingers(side, hand, &mut out)?;
                    }
                }
            }
        }
        Ok(out)
    }

    /// A bone's rotation in model space, its ancestors' included.
    fn turned(&self, bone: Option<usize>, turns: &Turns) -> DMat3 {
        let (mut r, mut at) = (DMat3::IDENTITY, bone);
        while let Some(b) = at {
            if let Some(t) = turns.get(&b) {
                r = *t * r;
            }
            at = self.parents[b];
        }
        r
    }

    /// Turns bone `b`, and what hangs from it, by `r` in model space.
    fn turn(&self, b: usize, r: DMat3, turns: &mut Turns) {
        let p = self.turned(self.parents[b], turns);
        let was = turns.get(&b).copied().unwrap_or(DMat3::IDENTITY);
        turns.insert(b, p.transpose() * r * p * was);
    }

    /// Turns bone `b` so that its direction `d` at rest points along `to`.
    fn aim(&self, b: usize, d: DVec3, to: DVec3, turns: &mut Turns) {
        let now = self.turned(Some(b), turns) * d;
        self.turn(b, between(now, to), turns);
    }

    /// One side of VRM's T-pose: arm, forearm and hand straight out and level, the palm down (the roll it needs goes to the
    /// forearm's twist bone, so the wrist does not wring); the fingers straight along the hand; the thumb level, 45 degrees
    /// forward of it, its nail turned out to face forward and in; the foot turned to point straight forward.
    fn t_pose(&self, side: char, sign: f64, out: &mut Turns) {
        let at = |n: &str| self.bone(n, side);
        let (x, front) = (dvec3(sign, 0.0, 0.0), dvec3(0.0, -1.0, 0.0));
        if let (Some(ankle), Some(toe)) = (at("ankle"), at("toe")) {
            let mut d = self.turned(Some(ankle), out) * (self.heads[toe] - self.heads[ankle]);
            d.z = 0.0;
            if d.length() > 1e-6 {
                self.turn(ankle, between(d, front), out);
            }
        }
        let (Some(arm), Some(elbow)) = (at("arm"), at("elbow")) else { return };
        self.aim(arm, self.heads[elbow] - self.heads[arm], x, out);
        let Some(wrist) = at("wrist") else { return };
        self.aim(elbow, self.heads[wrist] - self.heads[elbow], x, out);
        let Some(h) = self.hold(side) else { return };
        let q = self.turned(Some(wrist), out);
        let by = roll(between(q * h.along, x) * q * h.out, dvec3(0.0, 0.0, -1.0), x);
        if by.to_degrees().abs() > 1e-3 {
            self.turn(at("wrist_twist").unwrap_or(wrist), DMat3::from_axis_angle(x, by), out);
        }
        self.aim(wrist, h.along, x, out);
        for (name, joints) in &DIGITS[1..] {
            debug_assert_ne!(*name, "thumb");
            let Some((bones, p)) = self.digit(joints, side) else { continue };
            for k in (0..3).filter(|&k| (p[k + 1] - p[k]).length() > 1e-6) {
                self.aim(bones[k], p[k + 1] - p[k], x, out);
            }
        }
        if let Some((bones, p)) = self.digit(&DIGITS[0].1, side) {
            let (to, nail) = (unit(x + front), unit(front - x));
            for k in 0..3 {
                if (p[k + 1] - p[k]).length() > 1e-6 {
                    self.aim(bones[k], p[k + 1] - p[k], to, out);
                }
                if k == 0 {
                    let by = roll(-(self.turned(Some(bones[0]), out) * h.thumb_to()), nail, to);
                    self.turn(bones[0], DMat3::from_axis_angle(to, by), out);
                }
            }
        }
    }
}

/// Bones with parents and grant parents first, else in their order; a cycle is left in file order.
fn order(parents: &[Option<usize>], grants: &[Option<(usize, f64)>]) -> Vec<usize> {
    fn visit(i: usize, parents: &[Option<usize>], grants: &[Option<(usize, f64)>], seen: &mut [bool], out: &mut Vec<usize>) {
        if std::mem::replace(&mut seen[i], true) {
            return;
        }
        for j in parents[i].into_iter().chain(grants[i].map(|g| g.0)) {
            visit(j, parents, grants, seen, out);
        }
        out.push(i);
    }
    let (mut seen, mut out) = (vec![false; parents.len()], Vec::with_capacity(parents.len()));
    for i in 0..parents.len() {
        visit(i, parents, grants, &mut seen, &mut out);
    }
    out
}

/// Each vertex's four heaviest bones and their weights (rows sum to one, or to nothing for a vertex on no bone).
#[derive(Clone, Debug, Default)]
pub struct Skin {
    pub bones: Vec<[u32; 4]>,
    pub weights: Vec<[f64; 4]>,
}

impl Skin {
    pub fn new(mesh: &Mesh, rig: &Rig) -> Result<Skin> {
        let n = mesh.verts.len();
        let (mut bones, mut weights) = (vec![[0u32; 4]; n], vec![[0.0f64; 4]; n]);
        for (name, w) in &mesh.weights {
            let b = *rig.names.get(name).with_context(|| format!("{}: weights for a bone {name} that is not there", mesh.name))?;
            for (v, &w) in w.iter().enumerate().filter(|(_, w)| **w > 0.0) {
                // the lightest slot gives way
                let slot = (0..4).rev().min_by(|&i, &j| weights[v][i].total_cmp(&weights[v][j])).unwrap();
                if w > weights[v][slot] {
                    (weights[v][slot], bones[v][slot]) = (w, b as u32);
                }
            }
        }
        for w in &mut weights {
            let sum: f64 = w.iter().sum();
            if sum > 0.0 {
                w.iter_mut().for_each(|w| *w /= sum);
            }
        }
        Ok(Skin { bones, weights })
    }

    /// Linear blend skinning of positions and normals; a vertex on no bone stays.
    pub fn apply(&self, verts: &[DVec3], normals: &[DVec3], bones: &[Rigid]) -> (Vec<DVec3>, Vec<DVec3>) {
        (verts, normals, &self.bones, &self.weights)
            .into_par_iter()
            .with_min_len(2048)
            .map(|(v, n, b, w)| {
                if w.iter().all(|w| *w == 0.0) {
                    return (*v, unit(*n));
                }
                let (mut p, mut m) = (DVec3::ZERO, DVec3::ZERO);
                for (b, w) in b.iter().zip(w).filter(|(_, w)| **w > 0.0) {
                    let r = &bones[*b as usize];
                    p += *w * (r.turn * *v + r.shift);
                    m += *w * (r.turn * *n);
                }
                (p, unit(m))
            })
            .unzip()
    }
}
