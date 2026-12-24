//! A clip laid on an object of the scene: the widest face of its box, as the camera sees it.

use anyhow::{Result, bail};
use mk_base::pyjson::Repr;
use serde::Deserialize;
use serde_json::{Value, json};

use super::chk::{self, Map};
use super::run::Seen;
use super::{FrameFx, Fx, Point};

/// The corners of an object's box, in the order the scene lists them, by side of x, y, z.
const BOX: [[[usize; 2]; 2]; 2] = [[[0, 1], [3, 2]], [[4, 5], [7, 6]]];
const CORNERS: usize = 8;
/// The box's corners and a point a metre above its first: which way is up.
pub const POINTS: usize = CORNERS + 1;

/// The object a clip lies on, and by how much it is turned there (degrees clockwise, in quarters).
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct On {
    pub object: String,
    pub turn: usize,
}

pub fn check(v: &Value, what: &str) -> Result<Value> {
    if v.is_null() {
        return Ok(Value::Null);
    }
    let mut alone = Map::new();
    alone.insert("object".into(), v.clone());
    let spec = if v.is_string() { Some(&alone) } else { v.as_object() };
    let Some((spec, object)) = spec.and_then(|s| Some((s, s.get("object")?.as_str().filter(|o| !o.is_empty())?))) else {
        bail!("{what}: on = {}: the name of the scene object the clip lies on, or {{object, turn}}", v.repr());
    };
    if let Some(e) = chk::extra(spec, &["object", "turn"]) {
        bail!("{what}: on: unknown keys {e} (known: object, turn)");
    }
    let turn = spec.get("turn").cloned().unwrap_or(json!(0));
    let Some(t) = turn.as_f64().filter(|t| [0.0, 90.0, 180.0, 270.0].contains(t)) else {
        bail!("{what}: on turn = {}: quarter turns clockwise, one of 0, 90, 180, 270", turn.repr());
    };
    if object.contains(['\'', '\\']) {
        bail!("{what}: on = {}: an object name without quotes or backslashes", object.repr());
    }
    Ok(json!({"object": object, "turn": t as i64}))
}

/// The scene points of an object's box, `tail` before their number.
pub fn points(object: &str, tail: &str, out: &mut Vec<Point>) {
    let corner = |k: usize| format!("(lambda o: o.matrix_world @ Vector(o.bound_box[{k}]))(bpy.data.objects['{object}'])");
    out.extend((0..CORNERS).map(|k| Point { tail: format!("{tail}{k}"), expr: corner(k) }));
    out.push(Point { tail: format!("{tail}{CORNERS}"), expr: corner(0) + " + Vector((0.0, 0.0, 1.0))" });
}

/// The map from the frame to the face of the object a clip of `clip` px lies on, from the entry's scene points at `first`;
/// None: the face is not seen.
pub fn face_map(cx: &FrameFx, fx: &Fx, first: usize, frame: i64, clip: [f64; 2], turn: usize) -> Result<Option<[f64; 9]>> {
    let mut pts = [Seen { p: [0.0; 2], depth: 0.0, m: 0.0 }; POINTS];
    for (k, p) in pts.iter_mut().enumerate() {
        *p = cx.seen(fx, first + k, frame)?;
    }
    Ok(homography(&pts, cx.wh(), clip, turn))
}

/// A `Sky`'s and a `Key`'s map onto the object they lie on: one that shows nothing where the face is not seen.
pub fn on_map(cx: &FrameFx, fx: &Fx, first: usize, frame: i64, clip: [f64; 2], turn: usize) -> Result<[f32; 9]> {
    let none = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0];
    Ok(face_map(cx, fx, first, frame, clip, turn)?.unwrap_or(none).map(|v| v as f32))
}

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn unit(a: V3) -> V3 {
    let n = dot(a, a).sqrt();
    if n > 0.0 { a.map(|x| x / n) } else { [0.0; 3] }
}

fn inverse3([[a, b, c], [d, e, f], [g, h, i]]: [V3; 3]) -> Option<[V3; 3]> {
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    Some([
        [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
        [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
        [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det],
    ])
}

/// The frame-to-clip map of the widest face of a box seen as `pts`, halfway through its thinnest side, the clip upright on
/// it before its `turn`.
fn homography(pts: &[Seen; POINTS], [w, h]: [f64; 2], clip: [f64; 2], turn: usize) -> Option<[f64; 9]> {
    if pts.iter().any(|p| !(p.p[0].is_finite() && p.p[1].is_finite() && p.depth.is_finite())) {
        return None;
    }
    let hom = pts.map(|p| [p.p[0] * w * p.depth, p.p[1] * h * p.depth, p.depth]);
    let ahead = pts[..CORNERS].iter().filter(|p| p.depth > 0.0 && p.m > 0.0 && p.m.is_finite());
    let best = ahead.fold(None, |b: Option<&Seen>, p| if b.is_none_or(|b| p.depth > b.depth) { Some(p) } else { b })?;
    let focal = best.m * h * best.depth;
    let cam = hom.map(|q| [(q[0] - w / 2.0 * q[2]) / focal, (q[1] - h / 2.0 * q[2]) / focal, q[2]]);
    let index = |s: [usize; 3]| BOX[s[0]][s[1]][s[2]];
    let edge: [V3; 3] = std::array::from_fn(|k| {
        let mut s = [0; 3];
        s[k] = 1;
        sub(cam[index(s)], cam[0])
    });
    let mut flat = 0;
    for k in 1..3 {
        if dot(edge[k], edge[k]) < dot(edge[flat], edge[flat]) {
            flat = k;
        }
    }
    let (a, b) = [(1, 2), (0, 2), (0, 1)][flat];
    // a corner of the face halfway through the thin side
    let face = |ka: usize, kb: usize, m: &[V3; POINTS]| -> V3 {
        let mut s = [0; 3];
        (s[a], s[b]) = (ka, kb);
        let p = m[index(s)];
        s[flat] = 1;
        let q = m[index(s)];
        std::array::from_fn(|i| (p[i] + q[i]) / 2.0)
    };
    let seen = |m: &[V3; POINTS]| [[face(0, 0, m), face(0, 1, m)], [face(1, 0, m), face(1, 1, m)]];
    let (cc, ch) = (seen(&cam), seen(&hom));
    if ch.iter().flatten().all(|c| c[2] <= 0.0) {
        return None;
    }
    let (ea, eb) = (sub(cc[1][0], cc[0][0]), sub(cc[0][1], cc[0][0]));
    let centre: V3 = std::array::from_fn(|k| (cc[0][0][k] + cc[0][1][k] + cc[1][0][k] + cc[1][1][k]) / 4.0);
    let mut normal = unit(cross(ea, eb));
    if dot(normal, centre) > 0.0 {
        normal = normal.map(|x| -x);
    }
    let mut up = unit(sub(cam[CORNERS], cam[0]));
    if dot(up, normal).abs() > 0.5f64.sqrt() {
        up = centre;
    }
    let lean = dot(up, normal);
    up = unit(sub(up, normal.map(|x| x * lean)));
    let (ua, ub) = (dot(unit(ea), up), dot(unit(eb), up));
    let by_a = ua.abs() >= ub.abs();
    let top = if by_a { ua > 0.0 } else { ub > 0.0 };
    let right = dot(if by_a { eb } else { ea }, cross(up, normal)) > 0.0;
    let at = |t: bool, r: bool| {
        let (t, r) = ((t == top) as usize, (r == right) as usize);
        if by_a { ch[t][r] } else { ch[r][t] }
    };
    let mut quad = [at(true, false), at(true, true), at(false, true), at(false, false)];
    quad.rotate_left(turn / 90);
    let [tl, tr, _, bl] = quad;
    let g = inverse3(std::array::from_fn(|r| [tl[r], tr[r] - tl[r], bl[r] - tl[r]]))?;
    let out: [f64; 9] = std::array::from_fn(|i| match i / 3 {
        0 => g[1][i % 3] * clip[0],
        1 => g[2][i % 3] * clip[1],
        _ => g[0][i % 3],
    });
    let s = out.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
    Some(out.map(|x| x / s))
}
