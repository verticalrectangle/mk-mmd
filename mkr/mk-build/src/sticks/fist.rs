//! A stick put through the fist that holds it, and the steps a stepped drummer's strikes are drawn on.

use crate::stepped::Window;
use anyhow::{Result, bail};
use glam::DVec3;
use mk_base::np::searchsorted_right;
use mk_base::xf::{Matrix4, Vector3};

/// A closed hand: its fingers' joints from the index to the little finger, in the world.
#[derive(Clone, Debug, Default)]
pub struct Fist {
    pub wrist: DVec3,
    /// The base and middle knuckles of the fingers that have both.
    pub knuckles: Vec<[DVec3; 2]>,
    /// The curled ends of those that have one.
    pub ends: Vec<DVec3>,
}

/// A stick in a fist: its grip and tip in the kit's frame, and its matrix in the world.
#[derive(Clone, Copy, Debug)]
pub struct Held {
    pub grip: DVec3,
    pub tip: DVec3,
    pub place: Matrix4,
}

fn unit(v: DVec3) -> DVec3 {
    v / v.length().max(1e-9)
}

fn mean(p: impl Iterator<Item = DVec3>) -> DVec3 {
    let (s, n) = p.fold((DVec3::ZERO, 0.0), |(s, n), p| (s + p, n + 1.0));
    s / n
}

impl Fist {
    /// Where a stick lies in it, (grip, axis): the grip inside the curl of the fingers, `inset` m from the middle of the line
    /// between the base and middle knuckles toward the curled ends (a finger's half-thickness and the stick's radius: the
    /// fingers close round it instead of through it), the axis out between thumb and index, from straight across the curled
    /// fingers turned `aim` degrees toward the fingers' way along the hand: a drummer's grip.
    pub fn stick(&self, inset: f64, aim: f64) -> Result<(DVec3, DVec3)> {
        let [first, .., last] = &self.knuckles[..] else {
            bail!("no finger joints to hold a stick (index1, index2 and another finger)")
        };
        let (base, middle) = (mean(self.knuckles.iter().map(|k| k[0])), mean(self.knuckles.iter().map(|k| k[1])));
        let mut grip = 0.5 * (base + middle);
        let across = unit(first[1] - last[1]);
        let way = base - self.wrist; // along the hand, square to `across`
        let way = unit(way - way.dot(across) * across);
        let (sin, cos) = aim.to_radians().sin_cos();
        let axis = cos * across + sin * way;
        if inset != 0.0 && !self.ends.is_empty() {
            let along = unit(middle - base);
            let v = mean(self.ends.iter().copied()) - grip;
            let v = v - v.dot(axis) * axis;
            let v = v - v.dot(along) * along;
            if v.length() > 1e-6 {
                grip += inset * v / v.length();
            }
        }
        Ok((grip, axis))
    }

    /// A stick `length` m long whose own axis is `own`, put there; `kit` the kit's root in the world.
    pub fn hold(&self, own: DVec3, length: f64, kit: &Matrix4, inset: f64, aim: f64) -> Result<Held> {
        let (grip, axis) = self.stick(inset, aim)?;
        let Some(kit) = kit.inverted() else { bail!("the kit's root is flat") };
        let turn = Vector3::from(unit(own)).rotation_difference(axis.into()).to_matrix();
        let place = Matrix4::from_translation(grip.into()) * turn.to_4x4();
        let tip = grip + length * axis;
        Ok(Held { grip: (kit * Vector3::from(grip)).into(), tip: (kit * Vector3::from(tip)).into(), place })
    }
}

/// For each of the rising, unbroken `frames` the index of the one whose pose it shows on her stepped `windows`: the last step
/// at or before it, itself outside them.
pub fn held(frames: &[i64], windows: &[Window]) -> Vec<usize> {
    let Some(&first) = frames.first() else { return Vec::new() };
    let mut out: Vec<usize> = (0..frames.len()).collect();
    for w in windows {
        let steps: Vec<f64> = w.steps.iter().map(|s| *s as f64).collect();
        for (o, f) in out.iter_mut().zip(frames).filter(|(_, f)| (w.from..w.to).contains(f)) {
            let k = searchsorted_right(&steps, *f as f64).max(1) - 1;
            *o = (w.steps[k].max(first) - first) as usize;
        }
    }
    out
}
