//! The array forms: each element's answer has the bits of the one-value operation of the same name. Arguments are
//! slices of values (`bytemuck::cast_slice` makes them of flat floats); where two or more go together, one of length 1
//! stands for all. Spread over the threads from a few thousand values.

use super::matrix::{Matrix, Matrix3, Matrix4, rotation_m3, unit_columns, unit_m3_to_euler};
use super::{Axis, Euler, EulerOrder, Quaternion, Track, Vector, Vector3};
use rayon::prelude::*;

/// Values one thread takes at a time; fewer in all stay on the caller's thread.
const CHUNK: usize = 4096;

/// `f` of every element.
pub fn map<A: Sync, O: Send>(a: &[A], f: impl Fn(&A) -> O + Sync + Send) -> Vec<O> {
    if a.len() <= CHUNK {
        a.iter().map(f).collect()
    } else {
        a.par_iter().with_min_len(CHUNK / 4).map(f).collect()
    }
}

/// How many answers slices of these lengths give together: the longest, each other as long or of length 1.
fn together(lengths: &[usize]) -> usize {
    let n = if lengths.contains(&0) { 0 } else { lengths.iter().copied().max().unwrap_or(0) };
    assert!(lengths.iter().all(|&k| k == n || k == 1), "slices of {lengths:?} values do not go together");
    n
}

/// `a[i]`, or the one value that stands for all.
#[inline(always)]
fn at<T>(a: &[T], i: usize) -> &T {
    if a.len() == 1 { &a[0] } else { &a[i] }
}

fn count<O: Send>(n: usize, f: impl Fn(usize) -> O + Sync + Send) -> Vec<O> {
    if n <= CHUNK {
        (0..n).map(f).collect()
    } else {
        (0..n).into_par_iter().with_min_len(CHUNK / 4).map(f).collect()
    }
}

/// Matrices on points (w = 1, no divide).
pub fn matvec(m: &[Matrix4], v: &[Vector3]) -> Vec<Vector3> {
    if let [m] = m {
        return map(v, |v| *m * *v);
    }
    count(together(&[m.len(), v.len()]), |i| m[i] * *at(v, i))
}

/// [`matvec`] into storage the caller keeps, as long as the answer.
pub fn matvec_into(m: &[Matrix4], v: &[Vector3], out: &mut [Vector3]) {
    assert_eq!(together(&[m.len(), v.len()]), out.len(), "matvec_into: the answer's length");
    let run = |first: usize, out: &mut [Vector3]| {
        if let [m] = m {
            for (o, v) in out.iter_mut().zip(&v[first..]) {
                *o = *m * *v;
            }
        } else {
            for (i, o) in (first..).zip(out) {
                *o = m[i] * *at(v, i);
            }
        }
    };
    if out.len() <= CHUNK {
        run(0, out);
    } else {
        out.par_chunks_mut(CHUNK).enumerate().for_each(|(k, o)| run(k * CHUNK, o));
    }
}

pub fn matmul<const N: usize>(a: &[Matrix<N>], b: &[Matrix<N>]) -> Vec<Matrix<N>> {
    count(together(&[a.len(), b.len()]), |i| *at(a, i) * *at(b, i))
}

/// Each matrix's columns made unit.
pub fn normalized3(m: &[Matrix3]) -> Vec<Matrix3> {
    map(m, |m| Matrix(unit_columns(&m.0)))
}

/// The inverses; a singular matrix's entries are NaN or infinite.
pub fn inverted<const N: usize>(m: &[Matrix<N>]) -> Vec<Matrix<N>> {
    map(m, |m| m.inverted_or_nan().0)
}

/// Vectors made unit. (Of four components all four count here; `Vector::normalized` keeps a 4D vector's w.)
pub fn normalized<const N: usize>(v: &[Vector<N>]) -> Vec<Vector<N>> {
    map(v, |v| {
        let s = v.length_squared();
        let k = if s > 1e-35 { 1.0 / (s.sqrt() as f32) } else { 0.0 };
        *v * k
    })
}

/// Locations, rotations, scales.
pub fn decompose(m: &[Matrix4]) -> Vec<(Vector3, Quaternion, Vector3)> {
    map(m, Matrix4::decompose)
}

pub fn to_quaternion(m: &[Matrix3]) -> Vec<Quaternion> {
    map(m, Matrix3::to_quaternion)
}

/// Angles in `order`, each nearest its `compat` where given.
pub fn to_euler(m: &[Matrix3], order: EulerOrder, compat: Option<&[[f32; 3]]>) -> Vec<[f32; 3]> {
    let one = |m: &Matrix3, c| unit_m3_to_euler(&unit_columns(&m.0), order, c);
    match compat {
        None => map(m, |m| one(m, None)),
        Some(c) => count(together(&[m.len(), c.len()]), |i| one(at(m, i), Some(at(c, i)))),
    }
}

pub fn quat_mul(a: &[Quaternion], b: &[Quaternion]) -> Vec<Quaternion> {
    count(together(&[a.len(), b.len()]), |i| *at(a, i) * *at(b, i))
}

pub fn quat_vec(q: &[Quaternion], v: &[Vector3]) -> Vec<Vector3> {
    count(together(&[q.len(), v.len()]), |i| *at(q, i) * *at(v, i))
}

pub fn quat_normalized(q: &[Quaternion]) -> Vec<Quaternion> {
    map(q, |q| q.normalized())
}

pub fn quat_inverted(q: &[Quaternion]) -> Vec<Quaternion> {
    map(q, |q| q.inverted())
}

/// As [`Quaternion::slerp`], a factor outside 0..1 going on past the ends.
pub fn quat_slerp(a: &[Quaternion], b: &[Quaternion], t: &[f32]) -> Vec<Quaternion> {
    count(together(&[a.len(), b.len(), t.len()]), |i| at(a, i).slerp_32(*at(b, i), *at(t, i)))
}

/// As [`to_euler`], of quaternions.
pub fn quat_to_euler(q: &[Quaternion], order: EulerOrder, compat: Option<&[[f32; 3]]>) -> Vec<[f32; 3]> {
    let one = |q: &Quaternion, c| unit_m3_to_euler(&q.normalized().m3(), order, c);
    match compat {
        None => map(q, |q| one(q, None)),
        Some(c) => count(together(&[q.len(), c.len()]), |i| one(at(q, i), Some(at(c, i)))),
    }
}

/// The matrices of quaternions as they stand.
pub fn quat_to_mat3(q: &[Quaternion]) -> Vec<Matrix3> {
    map(q, |q| q.to_matrix())
}

pub fn quat_angle(q: &[Quaternion]) -> Vec<f32> {
    map(q, |q| q.angle() as f32)
}

pub fn axis_angle_quat(axis: &[Vector3], angle: &[f32]) -> Vec<Quaternion> {
    count(together(&[axis.len(), angle.len()]), |i| Quaternion::from_axis_angle(*at(axis, i), f64::from(*at(angle, i))))
}

pub fn euler_to_quat(e: &[[f32; 3]], order: EulerOrder) -> Vec<Quaternion> {
    map(e, |e| Euler::new(*e, order).to_quaternion())
}

/// Angles moved by whole turns towards `old`.
pub fn euler_compat(e: &[[f32; 3]], old: &[[f32; 3]]) -> Vec<[f32; 3]> {
    count(together(&[e.len(), old.len()]), |i| super::euler::compatible(at(e, i), at(old, i)))
}

pub fn lerp<const N: usize>(a: &[Vector<N>], b: &[Vector<N>], t: &[f32]) -> Vec<Vector<N>> {
    count(together(&[a.len(), b.len(), t.len()]), |i| at(a, i).lerp(*at(b, i), *at(t, i)))
}

/// The angles between directions; NaN where either is zero.
pub fn angle(a: &[Vector3], b: &[Vector3]) -> Vec<f32> {
    count(together(&[a.len(), b.len()]), |i| at(a, i).angle(*at(b, i)).map_or(f32::NAN, |x| x as f32))
}

pub fn rotation_difference(a: &[Vector3], b: &[Vector3]) -> Vec<Quaternion> {
    count(together(&[a.len(), b.len()]), |i| at(a, i).rotation_difference(*at(b, i)))
}

/// The matrices of turns about axes (`Matrix.Rotation`).
pub fn rotation(axis: &[Vector3], angle: &[f32]) -> Vec<Matrix3> {
    count(together(&[axis.len(), angle.len()]), |i| Matrix(rotation_m3(&at(axis, i).0, *at(angle, i))))
}

/// `Vector::to_track_quat` of each direction; an `up` on the track axis gives the arc alone.
pub fn track_quat(v: &[Vector3], track: Track, up: Axis) -> Vec<Quaternion> {
    map(v, |v| v.track_quat(track, up))
}
