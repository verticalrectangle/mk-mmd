//! Small numbers the body stages share: readers of table values and a few pieces of linear algebra.
//!
//! A project's and a card's tables come as JSON data ([`serde_json::Value`]); a key left out and a `null` read the same.

use anyhow::{Result, anyhow};
use glam::{DMat3, DVec3};
use mk_base::pyjson::Repr;
use serde_json::{Map, Value};

pub(crate) type Table = Map<String, Value>;

/// The value of `key`, None when it is missing or null.
pub(crate) fn have<'a>(t: &'a Table, key: &str) -> Option<&'a Value> {
    t.get(key).filter(|v| !v.is_null())
}

/// Python's truth of a value: not null, false, zero or empty.
pub(crate) fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// The key's value when it is true in Python's sense (`t.get(key) or ...`).
pub(crate) fn full<'a>(t: &'a Table, key: &str) -> Option<&'a Value> {
    t.get(key).filter(|v| truthy(v))
}

/// Python's `float(v)`: a number, a boolean or a number's text.
pub(crate) fn float(v: &Value) -> Result<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::Bool(b) => Some(*b as u8 as f64),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
    .ok_or_else(|| anyhow!("{}: expected a number", v.repr()))
}

/// The number at `key`, else `default`.
pub(crate) fn float_or(t: &Table, key: &str, default: f64) -> Result<f64> {
    t.get(key).map_or(Ok(default), |v| float(v).map_err(|e| anyhow!("{key} = {e}")))
}

/// Python's `int(v)` of a number: toward zero.
pub(crate) fn int(v: &Value) -> Result<i64> {
    v.as_i64().map_or_else(|| float(v).map(|x| x as i64), Ok)
}

/// A whole number that is not a boolean.
pub(crate) fn whole(v: &Value) -> Option<i64> {
    v.as_i64()
}

pub(crate) fn floats(v: &Value) -> Result<Vec<f64>> {
    v.as_array().ok_or_else(|| anyhow!("{}: expected a list of numbers", v.repr()))?.iter().map(float).collect()
}

/// `[x, y, z]`.
pub(crate) fn vec3(v: &Value) -> Result<DVec3> {
    match v.as_array().map(Vec::as_slice) {
        Some([x, y, z]) => Ok(DVec3::new(float(x)?, float(y)?, float(z)?)),
        _ => Err(anyhow!("{}: expected [x, y, z]", v.repr())),
    }
}

pub(crate) fn need<'a>(t: &'a Table, key: &str) -> Result<&'a Value> {
    have(t, key).ok_or_else(|| anyhow!("needs `{key}`"))
}

/// The table's vector at `key`.
pub(crate) fn vec3_at(t: &Table, key: &str) -> Result<DVec3> {
    vec3(need(t, key)?).map_err(|e| anyhow!("{key} = {e}"))
}

/// `v` made one long; a zero vector gives NaN, as numpy's division does.
pub(crate) fn unit(v: DVec3) -> DVec3 {
    v / v.length()
}

/// `v` made one long, a zero vector left as it is.
pub(crate) fn unit_or(v: DVec3) -> DVec3 {
    let n = v.length();
    if n > 1e-12 { v / n } else { v }
}

/// `v` without its part along the unit `axis`.
pub(crate) fn square(v: DVec3, axis: DVec3) -> DVec3 {
    v - v.dot(axis) * axis
}

/// 0..1 eased at both ends.
pub(crate) fn smooth(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// The rotation about the unit `axis` by `angle` radians (right-handed).
pub(crate) fn rotation(a: DVec3, angle: f64) -> DMat3 {
    let k = DMat3::from_cols(DVec3::new(0.0, a.z, -a.y), DVec3::new(-a.z, 0.0, a.x), DVec3::new(a.y, -a.x, 0.0));
    let (s, c) = angle.sin_cos();
    DMat3::IDENTITY + s * k + (1.0 - c) * (k * k)
}

/// `v` turned about the unit `axis` by `angle` radians (right-handed).
pub(crate) fn turned(v: DVec3, axis: DVec3, angle: f64) -> DVec3 {
    let (s, c) = angle.sin_cos();
    v * c + axis.cross(v) * s + axis * axis.dot(v) * (1.0 - c)
}

/// The metres from the first point to each point of a polyline.
pub(crate) fn lengths(p: &[DVec3]) -> Vec<f64> {
    let mut run = 0.0;
    p.iter()
        .enumerate()
        .map(|(i, q)| {
            if i > 0 {
                run += q.distance(p[i - 1]);
            }
            run
        })
        .collect()
}

/// `n` rows' (value, right singular vector) pairs, the largest first: one-sided Jacobi, which turns the three columns
/// about each other until they are square. `u` are the left vectors times their values.
pub(crate) struct Svd {
    pub u: Vec<DVec3>,
    pub s: [f64; 3],
    pub v: [DVec3; 3],
}

pub(crate) fn svd(rows: &[DVec3]) -> Svd {
    let mut a = rows.to_vec();
    let mut v = [DVec3::X, DVec3::Y, DVec3::Z]; // rows of V: v[i][j]
    for _ in 0..60 {
        let mut turned = false;
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let (mut pp, mut qq, mut pq) = (0.0, 0.0, 0.0);
            for r in &a {
                pp += r[p] * r[p];
                qq += r[q] * r[q];
                pq += r[p] * r[q];
            }
            if pq == 0.0 || pq.abs() <= 1e-17 * (pp * qq).sqrt() {
                continue;
            }
            turned = true;
            let z = (qq - pp) / (2.0 * pq);
            let t = z.signum() / (z.abs() + (1.0 + z * z).sqrt());
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = c * t;
            for r in a.iter_mut().chain(v.iter_mut()) {
                (r[p], r[q]) = (c * r[p] - s * r[q], s * r[p] + c * r[q]);
            }
        }
        if !turned {
            break;
        }
    }
    let size: [f64; 3] = std::array::from_fn(|j| a.iter().map(|r| r[j] * r[j]).sum::<f64>().sqrt());
    let mut order = [0, 1, 2];
    order.sort_by(|&i, &j| size[j].total_cmp(&size[i]));
    Svd {
        u: a.iter().map(|r| DVec3::from_array(order.map(|j| r[j]))).collect(),
        s: order.map(|j| size[j]),
        v: order.map(|j| DVec3::new(v[0][j], v[1][j], v[2][j])),
    }
}

/// The rotation nearest `m` (the chordal mean of the two rotations `m` is the sum of). None when `m` is flat in two
/// directions, so no rotation is nearest.
pub(crate) fn nearest_rotation(m: DMat3) -> Option<DMat3> {
    let t = m.transpose();
    let d = svd(&[t.x_axis, t.y_axis, t.z_axis]);
    if d.s[1] <= 1e-9 * d.s[0] {
        return None;
    }
    let u = |j: usize| DVec3::new(d.u[0][j], d.u[1][j], d.u[2][j]) / d.s[j];
    let (u0, u1) = (u(0), u(1));
    // the third left vector square to the two others, on the side that makes a rotation of the product
    let u2 = u0.cross(u1) * d.v[0].cross(d.v[1]).dot(d.v[2]).signum();
    Some(DMat3::from_cols(u0, u1, u2) * DMat3::from_cols(d.v[0], d.v[1], d.v[2]).transpose())
}

/// Solves `a x = b` by elimination with the largest pivot of each column.
pub(crate) fn solve<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N]) -> [f64; N] {
    for k in 0..N {
        let p = (k..N).fold(k, |p, i| if a[i][k].abs() > a[p][k].abs() { i } else { p });
        a.swap(k, p);
        b.swap(k, p);
        for i in k + 1..N {
            let m = a[i][k] / a[k][k];
            for j in k..N {
                a[i][j] -= m * a[k][j];
            }
            b[i] -= m * b[k];
        }
    }
    for k in (0..N).rev() {
        let s = (k + 1..N).fold(b[k], |s, j| s - a[k][j] * b[j]);
        b[k] = s / a[k][k];
    }
    b
}

/// Python's text of a list of names after `sorted`: `['a', 'b']`.
pub(crate) fn unknown_keys<'a>(t: &'a Table, known: &[&str]) -> Vec<&'a str> {
    let mut bad: Vec<&str> = t.keys().map(String::as_str).filter(|k| !known.contains(k)).collect();
    bad.sort_unstable();
    bad
}
