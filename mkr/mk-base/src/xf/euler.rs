//! `Euler`: three angles about X, Y and Z and the order they turn in.

use super::matrix::{unit_columns, unit_m3_to_euler};
use super::quaternion::mul_64;
use super::{Axis, D3, EulerOrder, Matrix3, PI32, Quaternion, Rotation, TWO_PI32, narrow, turn3};
use crate::exact;
use std::f64::consts::PI;

/// Angles about X, Y, Z in radians, turning in `order`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Euler {
    pub angles: [f32; 3],
    pub order: EulerOrder,
}

impl Default for Euler {
    fn default() -> Self {
        Euler { angles: [0.0; 3], order: EulerOrder::Xyz }
    }
}

/// `e` moved by whole turns towards `old`: an angle more than pi away by the nearest number of turns, then an angle
/// still more than pi away while both others are within pi/2 by one more.
#[inline]
pub(crate) fn compatible(e: &[f32; 3], old: &[f32; 3]) -> [f32; 3] {
    let mut e = *e;
    for i in 0..3 {
        let d = e[i] - old[i];
        if d > PI32 || d < -PI32 {
            let turns = (d.abs() / TWO_PI32 + 0.5).floor() * TWO_PI32;
            e[i] = if d > 0.0 { e[i] - turns } else { e[i] + turns };
        }
    }
    let d: [f32; 3] = std::array::from_fn(|i| e[i] - old[i]);
    let far = |i: usize| f64::from(d[i]).abs();
    std::array::from_fn(|i| {
        if far(i) > PI && far((i + 1) % 3) < PI / 2.0 && far((i + 2) % 3) < PI / 2.0 {
            if d[i] > 0.0 { e[i] - TWO_PI32 } else { e[i] + TWO_PI32 }
        } else {
            e[i]
        }
    })
}

/// In 64 bits: each axis's half-angle turn put on in the order's sequence.
#[inline]
pub(crate) fn to_quat_64(e: &[f32; 3], order: EulerOrder) -> [f64; 4] {
    let mut q = [1.0, 0.0, 0.0, 0.0];
    for i in order.axes() {
        let h = 0.5 * f64::from(e[i]);
        let mut r = [h.cos(), 0.0, 0.0, 0.0];
        r[1 + i] = h.sin();
        q = mul_64(&r, &q);
    }
    q
}

impl Euler {
    pub fn new(angles: [f32; 3], order: EulerOrder) -> Self {
        Euler { angles, order }
    }

    /// The matrix in 64 bits, before Blender's rounding.
    pub(crate) fn m3_64(&self) -> D3 {
        let mut m = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for i in self.order.axes() {
            m = exact::mm(&turn_64(i, f64::from(self.angles[i])), &m);
        }
        m
    }

    pub fn to_matrix(&self) -> Matrix3 {
        self.m3_64().into()
    }

    #[inline]
    pub fn to_quaternion(&self) -> Quaternion {
        to_quat_64(&self.angles, self.order).into()
    }

    /// Moved by whole turns towards `other`'s angles.
    pub fn make_compatible(&mut self, other: &Euler) {
        self.angles = compatible(&self.angles, &other.angles);
    }

    /// Turned by `angle` about one of its own axes.
    pub fn rotate_axis(&mut self, axis: Axis, angle: f64) {
        let m = exact::mm(&self.m3_64(), &turn_64(axis.index(), angle));
        self.angles = unit_m3_to_euler(&narrow(&m), self.order, None);
    }

    /// Turned by `r` from the left, the solution nearest the angles before.
    pub fn rotate(&mut self, r: impl Into<Rotation>) {
        let m = exact::mm(&r.into().unit_m3(), &self.m3_64());
        self.angles = unit_m3_to_euler(&unit_columns(&narrow(&m)), self.order, Some(&self.angles));
    }
}

fn turn_64(i: usize, angle: f64) -> D3 {
    let (s, c) = angle.sin_cos();
    turn3(i, c, s, -s, 0.0, 1.0)
}
