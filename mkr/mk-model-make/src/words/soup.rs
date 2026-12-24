//! Triangles in no order.
//!
//! `t = fans(faces)`: the faces' triangles (m, 3), each face a fan from its first corner.
//! `n = face_sums(verts, faces)`: each face's normal, as long as twice its area; `n = corner_normals(verts, faces)`: for every
//! vertex the sum of those of its faces.
//! `d = signed_distance(points, verts, tris)`: how far each point is from the nearest triangle, negative behind it.
//! `d, q, i = nearest_corners(points, a, b, c)`: the distance to the nearest of the triangles a b c, the point there, its
//! triangle.
//! `r = rises(P, tris, points, clearance)`: seen from the front (along +y), how far each triangle of the vertices P lies at
//! most behind `clearance` before a point that it covers; 0: it covers none, or lies before them all.

use super::*;
use rayon::prelude::*;

pub const WORDS: &[Word] = &[("corner_normals", corner_normals), ("face_sums", face_sums), ("fans", fans), ("nearest_corners", nearest_corners), ("rises", rises), ("signed_distance", signed_distance)];

/// From this many pairs of a point and a triangle on, on all cores.
const MANY: usize = 60_000;

fn fans(c: &Call) -> Res<Value> {
    c.only(&["faces"])?;
    let mut out: Vec<i64> = Vec::new();
    let mut face = Vec::new();
    for f in c.need(0, "faces")?.items()? {
        face.clear();
        for v in f.items()? {
            face.push(v.need_whole("a corner")?);
        }
        for k in 2..face.len() {
            out.extend([face[0], face[k - 1], face[k]]);
        }
    }
    let n = out.len() / 3;
    Ok(Array::ints(out, &[n, 3]).value())
}

/// Hands every face's corners and its normal over.
fn faces_of(c: &Call, mut take: impl FnMut(&[usize], DVec3)) -> Res<()> {
    c.only(&["verts", "faces"])?;
    let verts = points(c, 0, "verts")?;
    let mut face = Vec::new();
    for f in c.need(1, "faces")?.items()? {
        face.clear();
        for v in f.items()? {
            let v = v.need_whole("a corner")?;
            face.push(usize::try_from(v).ok().filter(|v| *v < verts.len()).ok_or_else(|| value_error(format!("faces: there is no vertex {v}")))?);
        }
        let n = match face[..] {
            [a, b, d] => (verts[b] - verts[a]).cross(verts[d] - verts[a]),
            _ => (0..face.len()).map(|i| verts[face[i]].cross(verts[face[(i + 1) % face.len()]])).fold(DVec3::ZERO, |s, n| s + n),
        };
        take(&face, n);
    }
    Ok(())
}

fn face_sums(c: &Call) -> Res<Value> {
    let mut out = Vec::new();
    faces_of(c, |_, n| out.push(n.to_array()))?;
    Ok(of_rows(out))
}

fn corner_normals(c: &Call) -> Res<Value> {
    let mut out = vec![DVec3::ZERO; array(c, 0, "verts")?.shape()[0]];
    faces_of(c, |face, n| face.iter().for_each(|v| out[*v] += n))?;
    Ok(of_rows(out.into_iter().map(|n| n.to_array()).collect()))
}

/// A ball round a triangle: nothing of the triangle is nearer than the ball.
fn ball([a, b, c]: [DVec3; 3]) -> (DVec3, f64) {
    let m = (a + b + c) / 3.0;
    (m, a.distance(m).max(b.distance(m)).max(c.distance(m)))
}

/// The first of the nearest things: how far, which, and what `at` says there.
fn nearest<T, A>(p: DVec3, of: &[T], ball: impl Fn(&T) -> (DVec3, f64), at: impl Fn(&T) -> (f64, A)) -> Option<(f64, usize, A)> {
    let mut best: Option<(f64, usize, A)> = None;
    for (i, t) in of.iter().enumerate() {
        if let Some((d, ..)) = best {
            let (m, r) = ball(t);
            let reach = (d + r) * (1.0 + 1e-9) + 1e-12;
            if p.distance_squared(m) > reach * reach {
                continue;
            }
        }
        let (d, a) = at(t);
        if best.as_ref().is_none_or(|b| d < b.0) {
            best = Some((d, i, a));
        }
    }
    best
}

fn each<T: Send>(p: &[DVec3], n: usize, f: impl Fn(DVec3) -> T + Sync) -> Vec<T> {
    if p.len() * n > MANY { p.par_iter().map(|p| f(*p)).collect() } else { p.iter().map(|p| f(*p)).collect() }
}

fn signed_distance(c: &Call) -> Res<Value> {
    struct Tri {
        ball: (DVec3, f64),
        a: DVec3,
        b: DVec3,
        c: DVec3,
        ab: DVec3,
        ac: DVec3,
        out: DVec3,
        d00: f64,
        d01: f64,
        d11: f64,
        den: f64,
    }
    c.only(&["points", "verts", "tris"])?;
    let (p, verts) = (points(c, 0, "points")?, points(c, 1, "verts")?);
    let tris: Vec<Tri> = triangles(c, 2, "tris", verts.len())?
        .into_iter()
        .filter_map(|t| {
            let [a, b, c] = t.map(|v| verts[v as usize]);
            let (ab, ac) = (b - a, c - a);
            let n = ab.cross(ac);
            let long = n.length();
            let (d00, d01, d11) = (ab.dot(ab), ab.dot(ac), ac.dot(ac));
            (long > 1e-14).then(|| Tri { ball: ball([a, b, c]), a, b, c, ab, ac, out: n / long, d00, d01, d11, den: d00 * d11 - d01 * d01 })
        })
        .collect();
    if tris.is_empty() {
        return Err(value_error("the surface has no triangles"));
    }
    let on = |p: DVec3, t: &Tri| {
        let q = p - (p - t.a).dot(t.out) * t.out;
        let v2 = q - t.a;
        let (d20, d21) = (v2.dot(t.ab), v2.dot(t.ac));
        let v = (t.d11 * d20 - t.d01 * d21) / t.den;
        let w = (t.d00 * d21 - t.d01 * d20) / t.den;
        let mut best = q;
        if !(v >= 0.0 && w >= 0.0 && v + w <= 1.0) {
            let mut near = f64::INFINITY;
            for (a, b) in [(t.a, t.b), (t.b, t.c), (t.c, t.a)] {
                let e = b - a;
                let r = a + ((p - a).dot(e) / e.dot(e).max(1e-18)).clamp(0.0, 1.0) * e;
                let d = (p - r).length();
                if d < near {
                    (near, best) = (d, r);
                }
            }
        }
        ((p - best).length(), best)
    };
    let d = each(&p, tris.len(), |p| {
        let (d, i, q) = nearest(p, &tris, |t| t.ball, |t| on(p, t)).expect("there are triangles");
        if (p - q).dot(tris[i].out) < 0.0 { -d } else { d }
    });
    Ok(of_floats(d))
}

/// The nearest point of a triangle, by which of its corners, edges or inside it lies over.
fn on_corners(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> DVec3 {
    let (ab, ac) = (b - a, c - a);
    let (ap, bp, cp) = (p - a, p - b, p - c);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let den = va + vb + vc;
    let den = if den.abs() < 1e-30 { 1e-30 } else { den };
    a + ab * (vb / den) + ac * (vc / den)
}

fn nearest_corners(c: &Call) -> Res<Value> {
    c.only(&["points", "a", "b", "c"])?;
    let [p, a, b, d] = [points(c, 0, "points")?, points(c, 1, "a")?, points(c, 2, "b")?, points(c, 3, "c")?];
    if a.is_empty() || b.len() != a.len() || d.len() != a.len() {
        return Err(value_error("a triangle has three corners"));
    }
    let tris: Vec<_> = (0..a.len()).map(|i| (ball([a[i], b[i], d[i]]), [a[i], b[i], d[i]])).collect();
    let near = each(&p, tris.len(), |p| {
        nearest(p, &tris, |t| t.0, |(_, [a, b, c])| {
            let q = on_corners(p, *a, *b, *c);
            ((q - p).length(), q)
        })
        .expect("there are triangles")
    });
    Ok(Value::tuple(vec![
        of_floats(near.iter().map(|n| n.0).collect()),
        of_rows(near.iter().map(|n| n.2.to_array()).collect()),
        of_ints(near.iter().map(|n| n.1 as i64).collect()),
    ]))
}

fn rises(c: &Call) -> Res<Value> {
    c.only(&["verts", "tris", "points", "clearance"])?;
    let verts = points(c, 0, "verts")?;
    let (tris, p) = (triangles(c, 1, "tris", verts.len())?, points(c, 2, "points")?);
    let clearance = c.need(3, "clearance")?.need_number("clearance")?;
    let rise = |t: &[u32; 3]| {
        let [a, b, c] = t.map(|v| verts[v as usize]);
        let d = (b.z - c.z) * (a.x - c.x) + (c.x - b.x) * (a.z - c.z);
        if d.abs() < 1e-14 {
            return 0.0;
        }
        let (lo, hi) = (a.min(b).min(c), a.max(b).max(c));
        let mut most = 0f64;
        for p in p.iter().filter(|p| p.x >= lo.x && p.x <= hi.x && p.z >= lo.z && p.z <= hi.z) {
            let w0 = ((b.z - c.z) * (p.x - c.x) + (c.x - b.x) * (p.z - c.z)) / d;
            let w1 = ((c.z - a.z) * (p.x - c.x) + (a.x - c.x) * (p.z - c.z)) / d;
            let w2 = 1.0 - w0 - w1;
            if w0 > 1e-6 && w1 > 1e-6 && w2 > 1e-6 {
                most = most.max(w0 * a.y + w1 * b.y + w2 * c.y - (p.y - clearance));
            }
        }
        most
    };
    Ok(of_floats(if tris.len() * p.len() > MANY { tris.par_iter().map(rise).collect() } else { tris.iter().map(rise).collect() }))
}
