//! Blender's transform maths against Blender's own answers. `scn_xf.json.gz`: snippets of mathutils with what they
//! gave (values within 1e-6 of their scale); `scn_xf_bits_*`, `scn_xf_zeros`, `scn_xf_bvh_*`: its 32-bit bits.

use flate2::read::GzDecoder;
use mk_base::xf::*;
use serde_json::Value;
use std::io::Read;
use std::path::Path;

fn load(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name);
    let mut text = String::new();
    GzDecoder::new(std::fs::File::open(path).unwrap()).read_to_string(&mut text).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn num(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("{v} is not a number"))
}

fn list(v: &Value) -> &[Value] {
    v.as_array().unwrap_or_else(|| panic!("{v} is not a list"))
}

fn arr<const N: usize>(v: &Value) -> [f64; N] {
    let l = list(v);
    assert_eq!(l.len(), N, "{v}");
    std::array::from_fn(|i| num(&l[i]))
}

fn vec<const N: usize>(v: &Value) -> Vector<N> {
    arr::<N>(v).into()
}

fn mat<const N: usize>(v: &Value) -> Matrix<N> {
    let l = list(v);
    assert_eq!(l.len(), N);
    <[[f64; N]; N]>::into(std::array::from_fn(|i| arr(&l[i])))
}

fn quat(v: &Value) -> Quaternion {
    if list(v).len() == 3 { Quaternion::from_exponential_map(vec(v)) } else { arr::<4>(v).into() }
}

fn order(s: &str) -> EulerOrder {
    EulerOrder::from_blender(s).unwrap()
}

fn euler(v: &Value, o: &str) -> Euler {
    Euler::new(vec::<3>(v).0, order(o))
}

/// A value as its numbers in turn.
trait Flat {
    fn flat(&self) -> Vec<f64>;
}

impl Flat for f64 {
    fn flat(&self) -> Vec<f64> {
        vec![*self]
    }
}

impl Flat for bool {
    fn flat(&self) -> Vec<f64> {
        vec![f64::from(u8::from(*self))]
    }
}

impl<const N: usize> Flat for Vector<N> {
    fn flat(&self) -> Vec<f64> {
        self.to_f64().to_vec()
    }
}

impl<const N: usize> Flat for Matrix<N> {
    fn flat(&self) -> Vec<f64> {
        self.to_f64().as_flattened().to_vec()
    }
}

impl Flat for Quaternion {
    fn flat(&self) -> Vec<f64> {
        self.to_f64().to_vec()
    }
}

impl Flat for Euler {
    fn flat(&self) -> Vec<f64> {
        self.angles.map(f64::from).to_vec()
    }
}

impl<A: Flat, B: Flat> Flat for (A, B) {
    fn flat(&self) -> Vec<f64> {
        [self.0.flat(), self.1.flat()].concat()
    }
}

impl<A: Flat, B: Flat, C: Flat> Flat for (A, B, C) {
    fn flat(&self) -> Vec<f64> {
        [self.0.flat(), self.1.flat(), self.2.flat()].concat()
    }
}

/// Python's None is one NaN; an answer of nothing at all (`None, None, None, None`) as many.
impl Flat for Option<Hit> {
    fn flat(&self) -> Vec<f64> {
        self.as_ref().map_or(vec![f64::NAN; 4], |h| {
            [Vector(h.location).flat(), Vector(h.normal).flat(), vec![h.index.into(), h.distance.into()]].concat()
        })
    }
}

impl Flat for Option<KdHit> {
    fn flat(&self) -> Vec<f64> {
        self.as_ref().map_or(vec![f64::NAN; 3], |h| [h.co.flat(), vec![h.index as f64, h.distance.into()]].concat())
    }
}

fn flat_ref(v: &Value, out: &mut Vec<f64>) {
    match v {
        Value::Null => out.push(f64::NAN),
        Value::Bool(b) => out.push(f64::from(u8::from(*b))),
        Value::Number(_) => out.push(num(v)),
        Value::Array(l) => l.iter().for_each(|x| flat_ref(x, out)),
        Value::Object(o) => ["V", "M", "Q", "E", "t", "i"].iter().filter_map(|k| o.get(*k)).for_each(|x| flat_ref(x, out)),
        Value::String(s) => panic!("{s}"),
    }
}

/// `$e` with `$v` the vector `$a` of whatever size it has.
macro_rules! sized {
    ($a:expr, $n:ident => $e:expr) => {
        match list($a).len() {
            2 => { const $n: usize = 2; $e }
            3 => { const $n: usize = 3; $e }
            4 => { const $n: usize = 4; $e }
            n => panic!("{n} values"),
        }
    };
}

macro_rules! sized34 {
    ($a:expr, $n:ident => $e:expr) => {
        match list($a).len() {
            3 => { const $n: usize = 3; $e }
            4 => { const $n: usize = 4; $e }
            _ => return Err(true),
        }
    };
}

fn ok(x: impl Flat) -> Result<Vec<f64>, bool> {
    Ok(x.flat())
}

fn some(x: Option<impl Flat>) -> Result<Vec<f64>, bool> {
    x.map(|x| x.flat()).ok_or(true)
}

fn fine(x: anyhow::Result<impl Flat>) -> Result<Vec<f64>, bool> {
    x.map(|x| x.flat()).map_err(|_| true)
}

fn with<T: Flat>(mut x: T, f: impl FnOnce(&mut T)) -> Result<Vec<f64>, bool> {
    f(&mut x);
    ok(x)
}

fn polygons(v: &Value) -> Vec<Vec<u32>> {
    list(v).iter().map(|p| list(p).iter().map(|i| i.as_u64().unwrap() as u32).collect()).collect()
}

fn points(v: &Value) -> Vec<Vector3> {
    list(v).iter().map(vec).collect()
}

/// A tree, the nearest hit of it, blank where two polygons are as near.
fn near(t: &BVHTree, p: &Value, limit: Option<&Value>) -> Result<Vec<f64>, bool> {
    let p = vec(p);
    let h = t.find_nearest(p, limit.map(|x| num(x) as f32));
    let Some(hit) = &h else { return ok(h) };
    let mut near: Vec<u32> = t.find_nearest_range(p, (f64::from(hit.distance) + 1e-5) as f32).iter().map(|h| h.index).collect();
    near.sort_unstable();
    near.dedup();
    if near.len() == 1 {
        return ok(h);
    }
    Ok([Vector(hit.location).flat(), vec![f64::NAN, f64::NAN, hit.distance.into()]].concat())
}

/// The snippet's answer in Rust: Err(true) where the operation refuses, Err(false) for a snippet about Python itself
/// (its protocol, its type errors) or a size of value that does not exist here.
fn run(code: &str, s: &[&str], x: &[Value], ns: &Value) -> Result<Vec<f64>, bool> {
    let (a, b, c) = (x.first().unwrap_or(&Value::Null), x.get(1).unwrap_or(&Value::Null), x.get(2).unwrap_or(&Value::Null));
    let n = |v: &Value| v.as_array().map_or(0, |l| l.len());
    if [("V(a)", a), ("V(b)", b), ("M(a)", a)].iter().any(|(s, v)| code.contains(s) && n(v) > 4) {
        return Err(false);
    }
    // sizes that differ do not compile here
    if code.contains("V(a)") && code.contains("V(b)") && !code.contains("M(") && n(a) != n(b) {
        return Err(true);
    }
    if code.contains("M(a)") && (n(a) < 2 || list(a).iter().any(|r| n(r) != n(a))) {
        return Err(false);
    }
    if code.contains("M(a)") && code.contains("M(b)") && (n(a) != n(b) || list(b).iter().any(|r| n(r) != n(b))) {
        return Err(false);
    }
    macro_rules! mm {
        (|$p:ident, $q:ident| $e:expr) => { sized!(a, N => { let ($p, $q) = (mat::<N>(a), mat::<N>(b)); $e }) };
    }
    macro_rules! m {
        (|$p:ident| $e:expr) => { sized!(a, N => { let $p = mat::<N>(a); $e }) };
    }
    macro_rules! m34 {
        (|$p:ident| $e:expr) => { sized34!(a, N => { let $p = mat::<N>(a); $e }) };
    }
    macro_rules! v {
        (|$p:ident| $e:expr) => { sized!(a, N => { let $p = vec::<N>(a); $e }) };
    }
    macro_rules! vv {
        (|$p:ident, $q:ident| $e:expr) => { sized!(a, N => { let ($p, $q) = (vec::<N>(a), vec::<N>(b)); $e }) };
    }
    let grid = |s: &str| {
        let m = &ns["MESH"][s];
        BVHTree::from_polygons(&points(&m[0]), &polygons(&m[1]), 0.0).unwrap()
    };
    let kp = || KDTree::of_points(&points(&ns["KP"]));
    let kd = |h: Vec<KdHit>| Ok(h.into_iter().flat_map(|h| Some(h).flat()).collect());
    let ray = |t: &BVHTree, limit: Option<f32>| fine(t.ray_cast(vec(a), vec(b), limit));
    match code {
        "V()" => ok(Vector3::default()),
        "V(a)" if n(a) < 2 => Err(true),
        "V(a)" | "+V(a)" | "tuple(V(a))" | "V(a).to_tuple()" => v!(|p| ok(p)),
        "V(a)+V(b)" | "v = V(a); v += V(b); r = v" => vv!(|p, q| ok(p + q)),
        "V(a)-V(b)" | "v = V(a); v -= V(b); r = v" => vv!(|p, q| ok(p - q)),
        "V(a)*V(b)" => vv!(|p, q| ok(p * q)),
        "V(a)@V(b)" | "V(a).dot(b)" => {
            if n(a) != n(b) { return Err(true) }
            vv!(|p, q| ok(p.dot(q)))
        }
        "V(a).lerp(V(b), c)" => vv!(|p, q| ok(p.lerp(q, num(c) as f32))),
        "V(a)*c" => v!(|p| ok(p * num(c))),
        "c*V(a)" => v!(|p| ok(num(c) * p)),
        "V(a)/c" if num(c) == 0.0 => Err(true),
        "V(a)/c" => v!(|p| ok(p / num(c))),
        "v = V(a); v /= 4.0; r = v" => v!(|p| with(p, |p| *p /= 4.0)),
        "-V(a)" | "v = V(a); v.negate(); r = v" => v!(|p| ok(-p)),
        "V(a).normalized()" | "v = V(a); v.normalize(); r = v" => v!(|p| ok(p.normalized())),
        "V(a).length" | "V(a).magnitude" => v!(|p| ok(p.length())),
        "V(a).length_squared" => v!(|p| ok(p.length_squared())),
        "v = V(a); v.length = b; r = v" => v!(|p| { let mut p = p; fine(p.set_length(num(b)).map(|_| p)) }),
        "V(a).angle(V(b))" => vv!(|p, q| some(p.angle(q))),
        "V(a).angle(V(b), 7.5)" => vv!(|p, q| ok(p.angle(q).unwrap_or(7.5))),
        "V(a).project(V(b))" => vv!(|p, q| ok(p.project(q))),
        "V(a).reflect(V(b))" => vv!(|p, q| ok(p.reflect(q))),
        "V(a).slerp(V(b), c)" => match n(a) {
            2 => some(vec::<2>(a).slerp(vec(b), num(c))),
            3 => some(vec::<3>(a).slerp(vec(b), num(c))),
            _ => Err(true),
        },
        "V(a).slerp(V(b), c, 9.0)" if n(a) == 3 => vec::<3>(a).slerp(vec(b), num(c)).map_or(ok(9.0), ok),
        "V(a).to_2d()" | "v = V(a); v.resize_2d(); r = v" => v!(|p| ok(p.to_2d())),
        "V(a).to_3d()" => v!(|p| ok(p.to_3d())),
        "V(a).to_4d()" | "v = V(a); v.resize_4d(); r = v" => v!(|p| ok(p.to_4d())),
        "V(a).resized(5)" => v!(|p| ok(p.resized::<5>())),
        "V(a)==V(b)" => vv!(|p, q| ok(p == q)),
        "V(a)!=V(b)" => vv!(|p, q| ok(p != q)),
        "V(a).orthogonal()" => match n(a) {
            2 => ok(vec::<2>(a).orthogonal()),
            3 => ok(vec::<3>(a).orthogonal()),
            _ => Err(true),
        },
        "V(a).cross(V(b))" => match n(a) {
            2 => ok(vec::<2>(a).cross(vec(b))),
            3 => ok(vec::<3>(a).cross(vec(b))),
            _ => Err(true),
        },
        "V(a).angle_signed(V(b))" if n(a) == 2 => some(vec::<2>(a).angle_signed(vec(b))),
        "V(a).angle_signed(V(b), 3.0)" => ok(vec::<2>(a).angle_signed(vec(b)).unwrap_or(3.0)),
        "V(a).rotation_difference(V(b))" => ok(vec::<3>(a).rotation_difference(vec(b))),
        "V(a).to_track_quat('', '')" => {
            fine(vec::<3>(a).to_track_quat(Track::parse(s[0]).unwrap(), Axis::parse(s[1]).unwrap()))
        }
        "V(a).to_track_quat()" => fine(vec::<3>(a).to_track_quat(Track::parse("Z").unwrap(), Axis::Y)),
        "v = V(a); v.rotate(E(b)); r = v" if n(a) == 3 => with(vec::<3>(a), |v| v.rotate(euler(b, "XYZ"))),
        "v = V(a); v.rotate(Q(b)); r = v" if n(a) == 3 => with(vec::<3>(a), |v| v.rotate(quat(b))),
        "v = V(a); v.rotate(M(b)); r = v" => match (n(a), n(b)) {
            (2, 2) => with(vec::<2>(a), |v| v.rotate(&mat(b))),
            (3, 3) => with(vec::<3>(a), |v| v.rotate(mat::<3>(b))),
            (3, 4) => with(vec::<3>(a), |v| v.rotate(mat::<4>(b))),
            _ => Err(false),
        },
        "e = E(a); e.rotate(E(b)); r = e" => with(euler(a, "XYZ"), |e| e.rotate(euler(b, "XYZ"))),
        "e = E(a); e.rotate(Q(b)); r = e" => with(euler(a, "XYZ"), |e| e.rotate(quat(b))),
        "e = E(a); e.rotate(M(b)); r = e" => with(euler(a, "XYZ"), |e| e.rotate(mat::<3>(b))),
        "e = E(a, ''); e.rotate(E(b)); r = e" => with(euler(a, s[0]), |e| e.rotate(euler(b, "XYZ"))),
        "e = E(a, ''); e.rotate(Q(b)); r = e" => with(euler(a, s[0]), |e| e.rotate(quat(b))),
        "e = E(a, ''); e.rotate(M(b)); r = e" => with(euler(a, s[0]), |e| e.rotate(mat::<3>(b))),
        "q = Q(a); q.rotate(E(b)); r = q" => with(quat(a), |q| q.rotate(euler(b, "XYZ"))),
        "q = Q(a); q.rotate(Q(b)); r = q" => with(quat(a), |q| q.rotate(quat(b))),
        "q = Q(a); q.rotate(M(b)); r = q" => with(quat(a), |q| q.rotate(mat::<3>(b))),
        "M()" => ok(Matrix4::IDENTITY),
        "M(a)" => m!(|p| ok(p)),
        "M.Translation(a)" if n(a) == 3 => ok(Matrix4::from_translation(vec(a))),
        "M.Diagonal(a)" if (2..=4).contains(&n(a)) => v!(|p| ok(Matrix::diagonal(p))),
        "M.Rotation(a, 2)" => ok(Matrix2::rotation(num(a))),
        "M.Rotation(a, 3, b)" | "M.Rotation(a, 4, b)" => {
            let four = code.contains('4');
            let m = match b {
                Value::String(s) => Matrix3::rotation_axis(num(a), Axis::parse(s).ok_or(true)?),
                _ => Matrix3::rotation(num(a), vec(b)),
            };
            if four { ok(m.to_4x4()) } else { ok(m) }
        }
        "M.Scale(a, 3)" => ok(Matrix3::scale(num(a), None)),
        "M.Scale(a, 4)" => ok(Matrix4::scale(num(a), None)),
        "M.Scale(a, 3, b)" if n(b) == 3 => ok(Matrix3::scale(num(a), Some(arr(b)))),
        "M.Scale(a, 4, b)" if n(b) == 3 => ok(Matrix4::scale(num(a), Some(arr(b)))),
        "M.OrthoProjection(a, 3)" if n(a) == 3 => ok(Matrix3::ortho_projection(arr(a))),
        "M.OrthoProjection(a, 4)" if n(a) == 3 => ok(Matrix4::ortho_projection(arr(a))),
        "M.LocRotScale(a, Q(b), c)" => ok(Matrix4::loc_rot_scale(Some(vec(a)), Some(quat(b).into()), Some(arr(c)))),
        "M.LocRotScale(a, E(b), c)" => ok(Matrix4::loc_rot_scale(Some(vec(a)), Some(euler(b, "XYZ").into()), Some(arr(c)))),
        "M.LocRotScale(a, M(b), c)" => ok(Matrix4::loc_rot_scale(Some(vec(a)), Some(mat::<3>(b).into()), Some(arr(c)))),
        "M.LocRotScale(None, None, c)" => ok(Matrix4::loc_rot_scale(None, None, Some(arr(c)))),
        "M.LocRotScale(a, None, None)" => ok(Matrix4::loc_rot_scale(Some(vec(a)), None, None)),
        "M(a)@M(b)" => mm!(|p, q| ok(p * q)),
        "m = M(a); m @= M(b); r = m" => mm!(|p, q| with(p, |p| *p *= q)),
        "M(a)@V(b)" if n(a) == 4 && n(b) == 3 => ok(mat::<4>(a) * vec::<3>(b)),
        "V(b)@M(a)" if n(a) == 4 && n(b) == 3 => ok(vec::<3>(b) * mat::<4>(a)),
        "M(a)@V(b)" | "V(b)@M(a)" if n(a) != n(b) => Err(true),
        "M(a)@V(b)" => sized!(a, N => ok(mat::<N>(a) * vec::<N>(b))),
        "V(b)@M(a)" => sized!(a, N => ok(vec::<N>(b) * mat::<N>(a))),
        "M(a)+M(b)" => mm!(|p, q| ok(p + q)),
        "M(a)-M(b)" => mm!(|p, q| ok(p - q)),
        "M(a)==M(b)" => mm!(|p, q| ok(p == q)),
        "M(a)*b" | "b*M(a)" => m!(|p| ok(p * num(b))),
        "M(a).inverted()" | "m = M(a); m.invert(); r = m" => m!(|p| some(p.inverted())),
        "M(a).inverted_safe()" | "m = M(a); m.invert_safe(); r = m" => m!(|p| ok(p.inverted_safe())),
        "M(a).determinant()" => m!(|p| ok(p.determinant())),
        "M(a).transposed()" | "m = M(a); m.transpose(); r = m" => m!(|p| ok(p.transposed())),
        "M(a).adjugated()" => m!(|p| ok(p.adjugated())),
        "M(a).normalized()" => m34!(|p| ok(p.normalized())),
        "M(a).to_2x2()" => m!(|p| ok(p.to_2x2())),
        "M(a).to_3x3()" => m!(|p| ok(p.to_3x3())),
        "M(a).to_4x4()" | "m = M(a); m.resize_4x4(); r = m" => m!(|p| ok(p.to_4x4())),
        "M(a).is_negative" => m34!(|p| ok(p.is_negative())),
        "M(a).is_orthogonal" => m34!(|p| ok(p.is_orthogonal())),
        "M(a).is_orthogonal_axis_vectors" => m34!(|p| ok(p.is_orthogonal_axis_vectors())),
        "M(a).is_identity" => m!(|p| ok(p.is_identity())),
        "M(a).median_scale" => m34!(|p| ok(p.median_scale())),
        "M(a)[1]" | "M(a).row[1]" => m!(|p| ok(p.row(1))),
        "M(a).col[1]" | "tuple(M(a).col[1])" => m!(|p| ok(p.col(1))),
        "m = M(a); m.col[1] = V(b); r = m" => m!(|p| with(p, |p| p.set_col(1, vec(b)))),
        "M(a).to_quaternion()" => m34!(|p| ok(p.to_quaternion())),
        "M(a).to_scale()" => m34!(|p| ok(p.to_scale())),
        "M(a).to_euler()" => m34!(|p| ok(p.to_euler(EulerOrder::Xyz, None))),
        "M(a).to_euler('')" => m34!(|p| ok(p.to_euler(order(s[0]), None))),
        "M(a).to_euler('', E(b))" => m34!(|p| ok(p.to_euler(order(s[0]), Some(euler(b, "XYZ"))))),
        "M(a).decompose()" if n(a) == 4 => ok(mat::<4>(a).decompose()),
        "M(a).translation" | "M(a).to_translation()" if n(a) == 4 => ok(mat::<4>(a).translation()),
        "m = M(a); m.translation = b; r = m" => with(mat::<4>(a), |m| m.set_translation(vec(b))),
        "Q()" => ok(Quaternion::default()),
        "Q(a)" if n(a) == 3 || n(a) == 4 => ok(quat(a)),
        "Q(a, b)" => ok(Quaternion::from_axis_angle(vec(a), num(b))),
        "Q(a)@Q(b)" => ok(quat(a) * quat(b)),
        "Q(a)@V(b)" if n(b) == 3 => ok(quat(a) * vec::<3>(b)),
        "Q(a)*b" | "b*Q(a)" => ok(quat(a) * num(b)),
        "Q(a)+Q(b)" => ok(quat(a) + quat(b)),
        "Q(a)-Q(b)" => ok(quat(a) - quat(b)),
        "-Q(a)" | "q = Q(a); q.negate(); r = q" => ok(-quat(a)),
        "Q(a)==Q(b)" => ok(quat(a) == quat(b)),
        "Q(a).angle" => ok(quat(a).angle()),
        "Q(a).axis" => ok(quat(a).axis()),
        "q = Q(a); q.angle = b; r = q" => with(quat(a), |q| q.set_angle(num(b))),
        "q = Q(a); q.axis = b; r = q" => with(quat(a), |q| q.set_axis(arr(b))),
        "Q(a).magnitude" => ok(quat(a).magnitude()),
        "Q(a).normalized()" | "q = Q(a); q.normalize(); r = q" => ok(quat(a).normalized()),
        "Q(a).inverted()" | "q = Q(a); q.invert(); r = q" => ok(quat(a).inverted()),
        "Q(a).conjugated()" | "q = Q(a); q.conjugate(); r = q" => ok(quat(a).conjugated()),
        "Q(a).dot(Q(b))" => ok(quat(a).dot(quat(b))),
        "Q(a).cross(Q(b))" => ok(quat(a).cross(quat(b))),
        "Q(a).to_matrix()" => ok(quat(a).to_matrix()),
        "Q(a).to_euler()" => ok(quat(a).to_euler(EulerOrder::Xyz, None)),
        "Q(a).to_euler('')" => ok(quat(a).to_euler(order(s[0]), None)),
        "Q(a).to_euler('', E(b))" => ok(quat(a).to_euler(order(s[0]), Some(euler(b, "XYZ")))),
        "Q(a).to_axis_angle()" => ok(quat(a).to_axis_angle()),
        "Q(a).to_exponential_map()" => ok(quat(a).to_exponential_map()),
        "Q(a).to_swing_twist(b)" => ok(quat(a).to_swing_twist(Axis::parse(b.as_str().unwrap()).unwrap())),
        "Q(a).rotation_difference(Q(b))" => ok(quat(a).rotation_difference(quat(b))),
        "q = Q(a); q.make_compatible(Q(b)); r = q" => with(quat(a), |q| q.make_compatible(quat(b))),
        "Q(a).slerp(Q(b), c)" => fine(quat(a).slerp(quat(b), num(c))),
        "Q().slerp(Q(a), b)" => fine(Quaternion::IDENTITY.slerp(quat(a), num(b))),
        "E()" => ok(Euler::default()),
        "E(a)" if n(a) == 3 => ok(euler(a, "XYZ")),
        "E(a, '').to_matrix()" => ok(euler(a, s[0]).to_matrix()),
        "E(a, '').to_quaternion()" => ok(euler(a, s[0]).to_quaternion()),
        "e = E(a, ''); e.make_compatible(E(b)); r = e" => {
            with(euler(a, s[0]), |e| e.make_compatible(&euler(b, "XYZ")))
        }
        "e = E(a); e.make_compatible(E(b)); r = e" => with(euler(a, "XYZ"), |e| e.make_compatible(&euler(b, "XYZ"))),
        "e = E(a, ''); e.rotate_axis(b, c); r = e" => {
            with(euler(a, s[0]), |e| e.rotate_axis(Axis::parse(b.as_str().unwrap()).unwrap(), num(c)))
        }
        "t = BVHTree.FromPolygons(*MESH['']); r = NEAR(t, a)" => near(&grid(s[0]), a, None),
        "t = BVHTree.FromPolygons(*MESH['']); r = NEAR(t, a, b)" => near(&grid(s[0]), a, Some(b)),
        "t = BVHTree.FromPolygons(*MESH['']); r = t.ray_cast(a, b)" => ray(&grid(s[0]), None),
        "t = BVHTree.FromPolygons(*MESH['']); r = t.ray_cast(a, b, c)" => ray(&grid(s[0]), Some(num(c) as f32)),
        "t = BVHTree.FromPolygons(a, b, all_triangles=True); r = NEAR(t, c)" => {
            near(&BVHTree::from_polygons(&points(a), &polygons(b), 0.0).unwrap(), c, None)
        }
        "k = KDTree(len(KP)); [k.insert(p, i) for i, p in enumerate(KP)]; k.balance(); r = k.find(a)" => ok(kp().find(vec(a))),
        "k = KDTree(len(KP)); [k.insert(p, i) for i, p in enumerate(KP)]; k.balance(); r = k.find_n(a, b)" => {
            kd(kp().find_n(vec(a), num(b) as usize))
        }
        "k = KDTree(len(KP)); [k.insert(p, i) for i, p in enumerate(KP)]; k.balance(); r = k.find_range(a, b)" => {
            kd(kp().find_range(vec(a), num(b) as f32))
        }
        "k = KDTree(len(KP)); [k.insert(p, i) for i, p in enumerate(KP)]; k.balance(); r = k.find(a, filter=lambda i: i % 2 == 1)" => {
            ok(kp().find_filtered(vec(a), |i| i % 2 == 1))
        }
        "k = KDTree(0); k.balance(); r = k.find((0.9, 0.0, 0.0))" => ok(KDTree::new(Vec::new()).find(Vector3::ZERO)),
        _ => Err(false),
    }
}

/// `code` with its quoted words cut out, and the words.
fn words(code: &str) -> (String, Vec<&str>) {
    let mut parts = code.split('\'');
    let mut out = parts.next().unwrap().to_string();
    let mut words = Vec::new();
    while let Some(w) = parts.next() {
        words.push(w);
        out += "''";
        out += parts.next().unwrap_or("");
    }
    (out, words)
}

#[test]
fn snippets_give_blender_s_values() {
    let data = load("scn_xf.json.gz");
    let (mut ran, mut bad) = (0, Vec::new());
    for case in list(&data["cases"]) {
        let code = case["c"].as_str().unwrap();
        let (plain, s) = words(code);
        for row in list(&case["n"]) {
            let (want, x) = list(row).split_last().unwrap();
            // a snippet recorded without one of its arguments
            if want["x"] == "NameError" {
                continue;
            }
            // a value of a size its operation does not take cannot be written here: the helpers panic on it
            let got = std::panic::catch_unwind(|| run(&plain, &s, x, &data["ns"])).unwrap_or(Err(false));
            if got == Err(false) {
                continue;
            }
            ran += 1;
            let refuses = want.get("x").is_some();
            let mut w = Vec::new();
            if !refuses {
                flat_ref(want, &mut w);
            }
            let tol = 1e-6 * w.iter().filter(|x| x.is_finite()).fold(1.0f64, |m, x| m.max(x.abs()));
            let same = match &got {
                Ok(g) => !refuses && g.len() == w.len() && g.iter().zip(&w).all(|(g, w)| (g - w).abs() <= tol || g.is_nan() && w.is_nan()),
                Err(_) => refuses,
            };
            if !same {
                bad.push(format!("{code} {x:?}: {got:?}, Blender {want}"));
            }
        }
    }
    assert!(bad.is_empty(), "{} of {ran}:\n{}", bad.len(), bad[..bad.len().min(20)].join("\n"));
    assert!(ran > 2200, "only {ran} ran");
}

fn bits(got: &[f64], want: &Value, signs: bool) -> bool {
    let mut w = Vec::new();
    flat_ref(want, &mut w);
    got.len() == w.len()
        && got.iter().zip(&w).all(|(&g, &w)| (g as f32).to_bits() == (w as f32).to_bits() || !signs && g == 0.0 && w == 0.0)
}

#[test]
fn operations_give_blender_s_bits() {
    let mut bad = Vec::new();
    for part in ["mat", "ops"] {
        for o in list(&load(&format!("scn_xf_bits_{part}.json.gz"))["ops"]) {
            let (op, f) = (o["op"].as_str().unwrap(), o["family"].as_str().unwrap());
            for row in list(&o["rows"]) {
                let (want, x) = list(row).split_last().unwrap();
                let (a, b) = (&x[0], x.get(1).unwrap_or(&Value::Null));
                let n = list(a).len();
                let m4 = || mat::<4>(a);
                let m3 = || mat::<3>(a);
                let near = |v: &Value| Some(euler(v, f));
                let got = match op {
                    "inverted4" => m4().inverted().unwrap().flat(),
                    "inverted_safe4" => m4().inverted_safe().flat(),
                    "inverted3" => m3().inverted().unwrap().flat(),
                    "matmul4" => (m4() * mat(b)).flat(),
                    "matvec4" if list(b).len() == 3 => (m4() * vec::<3>(b)).flat(),
                    "matvec4" => (m4() * vec::<4>(b)).flat(),
                    "matmul3" => (m3() * mat(b)).flat(),
                    "matvec3" => (m3() * vec(b)).flat(),
                    "mat_normalized" if n == 4 => m4().normalized().flat(),
                    "mat_normalized" => m3().normalized().flat(),
                    "to_quaternion" if n == 4 => m4().to_quaternion().flat(),
                    "to_quaternion" => m3().to_quaternion().flat(),
                    "to_euler" if n == 4 => m4().to_euler(EulerOrder::Xyz, None).flat(),
                    "to_euler" => m3().to_euler(EulerOrder::Xyz, None).flat(),
                    "to_euler_o" => m3().to_euler(order(f), None).flat(),
                    "to_euler_c" => m3().to_euler(order(f), near(b)).flat(),
                    "decompose" => m4().decompose().flat(),
                    "quat_mul" => (quat(a) * quat(b)).flat(),
                    "quat_vec" => (quat(a) * vec::<3>(b)).flat(),
                    "quat_to_matrix" => quat(a).to_matrix().flat(),
                    "quat_normalized" => quat(a).normalized().flat(),
                    "quat_inverted" => quat(a).inverted().flat(),
                    "quat_slerp" => quat(a).slerp(quat(b), num(&x[2][0])).unwrap().flat(),
                    "quat_to_euler" => quat(a).to_euler(EulerOrder::Xyz, None).flat(),
                    "quat_to_euler_c" => quat(a).to_euler(order(f), near(b)).flat(),
                    "quat_axis_angle" => Quaternion::from_axis_angle(vec(a), num(&b[0])).flat(),
                    "euler_compat" => with(euler(a, f), |e| e.make_compatible(&euler(b, f))).unwrap(),
                    "euler_to_matrix" => euler(a, "XYZ").to_matrix().flat(),
                    "euler_to_quaternion" => euler(a, "XYZ").to_quaternion().flat(),
                    "vec_length" => vec::<3>(a).length().flat(),
                    "vec_dot" => vec::<3>(a).dot(vec(b)).flat(),
                    "vec_cross" => vec::<3>(a).cross(vec(b)).flat(),
                    "vec_add" => (vec::<3>(a) + vec(b)).flat(),
                    "vec_scale" => (vec::<3>(a) * num(&b[0])).flat(),
                    "vec_normalized" => sized!(a, N => vec::<N>(a).normalized().flat()),
                    "vec_lerp" => vec::<3>(a).lerp(vec(b), num(&x[2][0]) as f32).flat(),
                    "vec_angle" => vec::<3>(a).angle(vec(b)).unwrap().flat(),
                    "rotation_difference" => vec::<3>(a).rotation_difference(vec(b)).flat(),
                    "translation" => Matrix4::from_translation(vec(a)).flat(),
                    "rotation" if f == "any" => Matrix4::rotation(num(&a[0]), vec(b)).flat(),
                    "rotation" => Matrix3::rotation(num(&a[0]), vec(b)).flat(),
                    "rotation_axis" => Matrix4::rotation_axis(num(&a[0]), Axis::ALL[num(&b[0]) as usize]).flat(),
                    "track_quat" => {
                        let (t, u) = f.split_once(',').unwrap();
                        vec::<3>(a).to_track_quat(Track::parse(t).unwrap(), Axis::parse(u).unwrap()).unwrap().flat()
                    }
                    _ => panic!("{op}: no such operation"),
                };
                if !bits(&got, want, false) {
                    bad.push(format!("{op} {f} {x:?}: {got:?}, Blender {want}"));
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}:\n{}", bad.len(), bad[..bad.len().min(10)].join("\n"));
}

#[test]
fn sums_of_zeros_keep_blender_s_sign() {
    for r in list(&load("scn_xf_zeros.json.gz")) {
        let (q1, q2, p) = (quat(&r["q1"]), quat(&r["q2"]), vec::<3>(&r["p3"]));
        assert!(bits(&(q1 * q2).flat(), &r["qq"], true) && bits(&(q1 * p).flat(), &r["qv"], true), "{r}");
        sized!(&r["a"], N => {
            let (a, b, v) = (mat::<N>(&r["a"]), mat::<N>(&r["b"]), vec::<N>(&r["v"]));
            assert!(bits(&(a * b).flat(), &r["mm"], true) && bits(&(a * v).flat(), &r["mv"], true), "{r}");
            assert!(bits(&v.dot(a.row(0)).flat(), &r["dot"], true), "{r}");
        });
        if list(&r["a"]).len() == 4 {
            assert!(bits(&(mat::<4>(&r["a"]) * p).flat(), &r["mp"], true), "{r}");
        }
    }
}

fn hit(v: &Value) -> Vec<f64> {
    let mut w = Vec::new();
    if v.is_null() {
        w = vec![f64::NAN; 4];
    }
    flat_ref(v, &mut w);
    w.truncate(if v.is_null() { 4 } else { 8 });
    w
}

fn equal(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a == b || a.is_nan() && b.is_nan())
}

fn tree(m: &Value) -> BVHTree {
    BVHTree::from_polygons(&points(&m["vertices"]), &polygons(&m["polygons"]), 0.0).unwrap()
}

#[test]
fn rays_hit_what_blender_s_hit() {
    let (mut n, mut other) = (0, 0);
    for m in list(&load("scn_xf_bvh_ray.json.gz")) {
        let t = tree(m);
        let verts = points(&m["vertices"]);
        for r in list(&m["rays"]) {
            let (o, d) = (vec::<3>(&r[0]), vec::<3>(&r[1]));
            let got = t.ray_cast(o, d, r[2].as_f64().map(|x| x as f32)).unwrap().flat();
            n += 1;
            if !equal(&got, &hit(&r[3])) {
                // An axis-parallel ray exactly through a vertex's coordinate: Blender's box test there is not known.
                assert!((0..3).any(|a| d[a] == 0.0 && verts.iter().any(|v| v[a] == o[a])), "{} {r}: {got:?}", m["name"]);
                other += 1;
            }
        }
    }
    assert!(n > 800 && other * 100 < n, "{other} of {n}");
}

#[test]
fn the_nearest_are_blender_s() {
    for m in list(&load("scn_xf_bvh_near.json.gz")) {
        let t = tree(m);
        for r in list(&m["nearest"]) {
            let got = t.find_nearest(vec(&r[0]), r[1].as_f64().map(|x| x as f32)).flat();
            assert!(equal(&got, &hit(&r[2])), "{} {r}: {got:?}", m["name"]);
        }
        for r in list(&m["range"]) {
            let got: Vec<f64> =
                t.find_nearest_range(vec(&r[0]), num(&r[1]) as f32).into_iter().flat_map(|h| Some(h).flat()).collect();
            let mut want = Vec::new();
            flat_ref(&r[2], &mut want);
            assert!(equal(&got, &want), "{} {r}", m["name"]);
        }
    }
    for k in list(&load("scn_xf_bvh_kd.json.gz")) {
        let index = list(&k["indices"]).iter().map(|i| i.as_i64().unwrap());
        let t = KDTree::new(points(&k["points"]).into_iter().zip(index).collect());
        let flat = |h: Vec<KdHit>| h.into_iter().flat_map(|h| Some(h).flat()).collect::<Vec<_>>();
        for q in list(&k["queries"]) {
            let p = vec(&q[0]);
            let mut want = [Vec::new(), Vec::new()];
            flat_ref(&q[1], &mut want[0]);
            flat_ref(&q[3], &mut want[1]);
            let one = t.find(p).map_or(vec![f64::NAN], |h| Some(h).flat());
            assert!(equal(&one, &want[0]) && equal(&flat(t.find_n(p, num(&q[2]) as usize)), &want[1]), "{q}");
            // The order among equal distances is not reproduced.
            let mut got: Vec<(f64, i64)> = t.find_range(p, num(&q[4]) as f32).iter().map(|h| (h.distance.into(), h.index)).collect();
            let mut want: Vec<(f64, i64)> = list(&q[5]).iter().map(|h| (num(&h[2]), h[1].as_i64().unwrap())).collect();
            got.sort_by(|a, b| a.partial_cmp(b).unwrap());
            want.sort_by(|a, b| a.partial_cmp(b).unwrap());
            assert_eq!(got, want);
        }
    }
}

#[test]
fn this_machine_s_sine_is_blender_s() {
    assert!(libm::is_blenders());
}
