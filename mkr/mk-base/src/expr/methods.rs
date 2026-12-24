//! Attributes and methods of the values of the language: vectors and matrices as Blender's `mathutils` has them,
//! strings and lists as Python has them.

use super::value::{Args, Array, Matrix, PyError, Value, Vector, order_name};
use super::Result;
use crate::xf::{self, EulerOrder, Quaternion, Vector3};

/// `$body` with `$n` the size, 2 to 4, as a constant.
macro_rules! sized {
    ($size:expr, $n:ident => $body:expr) => {
        match $size {
            2 => {
                const $n: usize = 2;
                $body
            }
            3 => {
                const $n: usize = 3;
                $body
            }
            _ => {
                const $n: usize = 4;
                $body
            }
        }
    };
}
pub(super) use sized;

const VECTOR: &[&str] = &[
    "copy", "normalized", "dot", "cross", "angle", "angle_signed", "lerp", "slerp", "project", "reflect", "orthogonal",
    "to_2d", "to_3d", "to_4d", "to_tuple", "rotation_difference", "freeze",
];
const MATRIX: &[&str] = &[
    "copy", "inverted", "inverted_safe", "transposed", "adjugated", "normalized", "determinant", "to_2x2", "to_3x3",
    "to_4x4", "to_translation", "to_scale", "to_quaternion", "to_euler", "decompose", "freeze",
];
const QUATERNION: &[&str] = &[
    "copy", "normalized", "inverted", "conjugated", "dot", "cross", "to_matrix", "to_euler", "to_axis_angle",
    "to_exponential_map", "rotation_difference", "slerp", "freeze",
];
const EULER: &[&str] = &["copy", "to_matrix", "to_quaternion", "freeze"];
const STRING: &[&str] = &["startswith", "endswith", "lower", "upper", "strip", "split", "join", "replace"];
const LIST: &[&str] = &["index", "count"];
const DICT: &[&str] = &["get", "keys", "values", "items"];
const ARRAY: &[&str] = &["tolist", "sum", "mean", "min", "max"];

pub(super) fn has(v: &Value, name: &str) -> bool {
    let list = match v {
        Value::Vector(_) => VECTOR,
        Value::Matrix(_) => MATRIX,
        Value::Quaternion(_) => QUATERNION,
        Value::Euler(_) => EULER,
        Value::Str(_) => STRING,
        Value::List(_) | Value::Tuple(_) => LIST,
        Value::Dict(_) => DICT,
        Value::Array(_) => ARRAY,
        _ => return false,
    };
    list.contains(&name)
}

/// A property of a value, or `None`.
pub(super) fn attr(v: &Value, name: &str) -> Result<Option<Value>> {
    let float = |x: f64| Ok(Some(Value::Float(x)));
    match v {
        Value::Vector(v) => {
            if !name.is_empty() && name.len() <= 4 && name.bytes().all(|c| b"xyzw".contains(&c)) {
                let at = |c: u8| b"xyzw".iter().position(|x| *x == c).unwrap_or(0);
                if name.bytes().any(|c| at(c) >= v.n) {
                    return Err(PyError::new(
                        "AttributeError",
                        format!("Vector.{name}: unavailable on {}d vector", v.n),
                    ));
                }
                if name.len() == 1 {
                    return float(v.a[at(name.as_bytes()[0])] as f64);
                }
                let parts: Vec<f64> = name.bytes().map(|c| v.a[at(c)] as f64).collect();
                return Ok(Some(Value::Vector(Vector::from_f64(&parts))));
            }
            match name {
                "length" | "magnitude" => float(sized!(v.n, N => v.sized::<N>().length())),
                "length_squared" => float(sized!(v.n, N => v.sized::<N>().length_squared())),
                _ => Ok(None),
            }
        }
        Value::Matrix(m) => {
            let rows = |by: &dyn Fn(usize) -> Vector| Ok(Some(Value::tuple((0..m.n).map(|i| Value::Vector(by(i))).collect())));
            match name {
                "translation" => Ok(Some(translation(m, "translation")?)),
                "row" => rows(&|i| m.row(i)),
                "col" => rows(&|j| Vector { n: m.n, a: std::array::from_fn(|i| m.m[i][j]) }),
                "median_scale" | "is_negative" if m.n == 2 => {
                    let msg = format!("Matrix.{name}: inappropriate matrix size - expects 3x3 or 4x4 matrix");
                    Err(PyError::new("AttributeError", msg))
                }
                "median_scale" if m.n == 3 => float(m.sized::<3>().median_scale()),
                "median_scale" => float(m.sized::<4>().median_scale()),
                "is_negative" if m.n == 3 => Ok(Some(m.sized::<3>().is_negative().into())),
                "is_negative" => Ok(Some(m.sized::<4>().is_negative().into())),
                "is_identity" => Ok(Some(sized!(m.n, N => m.sized::<N>().is_identity()).into())),
                "is_orthogonal" => Ok(Some(sized!(m.n, N => m.sized::<N>().is_orthogonal()).into())),
                _ => Ok(None),
            }
        }
        Value::Quaternion(q) => match name {
            "w" | "x" | "y" | "z" => float(q.0["wxyz".find(name).unwrap_or(0)] as f64),
            "magnitude" => float(q.magnitude()),
            "angle" => float(q.angle()),
            "axis" => Ok(Some(q.axis().into())),
            _ => Ok(None),
        },
        Value::Euler(e) => match name {
            "x" | "y" | "z" => float(e.angles["xyz".find(name).unwrap_or(0)] as f64),
            "order" => Ok(Some(order_name(e.order).into())),
            _ => Ok(None),
        },
        Value::Array(a) => match name {
            "shape" => Ok(Some(Value::tuple(a.shape.iter().map(|n| Value::Int(*n as i64)).collect()))),
            "size" => Ok(Some(Value::Int(a.data.len() as i64))),
            "ndim" => Ok(Some(Value::Int(a.shape.len() as i64))),
            "T" if a.shape.len() == 2 => {
                let (r, c) = (a.shape[0], a.shape[1]);
                let data = (0..c).flat_map(|j| (0..r).map(move |i| (i, j))).map(|(i, j)| a.data[i * c + j]).collect();
                Ok(Some(Array { shape: vec![c, r], data }.value()))
            }
            "T" => Ok(Some(v.clone())),
            _ => Ok(None),
        },
        Value::Object(o) => o.attr(name),
        _ => Ok(None),
    }
}

fn translation(m: &Matrix, what: &str) -> Result<Value> {
    if m.n != 4 {
        return Err(PyError::new("AttributeError", format!("Matrix.{what}: inappropriate matrix size, must be 4x4")));
    }
    Ok(m.sized::<4>().translation().into())
}

fn order(args: &Args, what: &str) -> Result<EulerOrder> {
    let name = args.text(0, "order", what)?.unwrap_or("XYZ");
    EulerOrder::from_blender(name).map_err(|_| PyError::new("ValueError", format!("{what}(): order '{name}' not found")))
}

/// Calls a method that [`has`] knows.
pub(super) fn call(v: &Value, name: &str, args: &Args) -> Result<Value> {
    match v {
        Value::Vector(a) => vector(a, name, args),
        Value::Matrix(a) => matrix(a, name, args),
        Value::Quaternion(a) => quaternion(*a, name, args),
        Value::Euler(e) => Ok(match name {
            "to_matrix" => e.to_matrix().into(),
            "to_quaternion" => e.to_quaternion().into(),
            _ => v.clone(),
        }),
        Value::Str(s) => string(s, name, args),
        Value::List(a) | Value::Tuple(a) => {
            let x = args.need(0, "value", name)?;
            if name == "count" {
                return Ok(Value::Int(a.iter().filter(|y| y.equals(x)).count() as i64));
            }
            match a.iter().position(|y| y.equals(x)) {
                Some(i) => Ok(Value::Int(i as i64)),
                None => PyError::value(match v {
                    Value::List(_) => format!("{x:?} is not in list"),
                    _ => "tuple.index(x): x not in tuple".to_owned(),
                }),
            }
        }
        Value::Dict(d) => Ok(match name {
            "keys" => Value::list(d.iter().map(|(k, _)| k.clone()).collect()),
            "values" => Value::list(d.iter().map(|(_, v)| v.clone()).collect()),
            "items" => Value::list(d.iter().map(|(k, v)| Value::tuple(vec![k.clone(), v.clone()])).collect()),
            _ => {
                let key = args.need(0, "key", "get")?;
                let hit = d.iter().find(|(k, _)| k.equals(key)).map(|(_, v)| v.clone());
                hit.or_else(|| args.get(1, "default").cloned()).unwrap_or(Value::None)
            }
        }),
        Value::Array(a) => {
            let n = a.data.len() as f64;
            Ok(match name {
                "tolist" => {
                    fn plain(v: &Value) -> Value {
                        match v {
                            Value::Array(a) => Value::list((0..a.shape[0]).map(|i| plain(&a.at(i))).collect()),
                            v => v.clone(),
                        }
                    }
                    plain(v)
                }
                "sum" => Value::Float(a.data.iter().sum()),
                "mean" => Value::Float(a.data.iter().sum::<f64>() / n),
                "min" => Value::Float(a.data.iter().copied().fold(f64::INFINITY, f64::min)),
                _ => Value::Float(a.data.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
            })
        }
        v => PyError::typ(format!("'{}' object is not callable", v.type_name())),
    }
}

/// The other vector of a method, of the same size.
fn other(n: usize, args: &Args, method: &str) -> Result<Vector> {
    let what = format!("Vector.{method}(other), invalid 'other' arg");
    let v = args.need(0, "other", method)?.sequence(&what)?;
    if v.len() != n {
        return PyError::value(format!("{what}: sequence size is {}, expected {n}", v.len()));
    }
    Ok(Vector::from_f64(&v))
}

fn factor(args: &Args, method: &str) -> Result<f64> {
    let v = args.need(1, "factor", method)?;
    v.number().ok_or_else(|| PyError::new("TypeError", format!("{method}(): factor must be a number, not {}", v.type_name())))
}

fn vector(v: &Vector, name: &str, args: &Args) -> Result<Value> {
    let n = v.n;
    let v3 = || {
        if n == 3 { Ok(v.sized::<3>()) } else { PyError::value(format!("Vector.{name}(): expects a vector of size 3")) }
    };
    Ok(match name {
        "normalized" => sized!(n, N => v.sized::<N>().normalized().into()),
        "to_2d" => sized!(n, N => v.sized::<N>().to_2d().into()),
        "to_3d" => sized!(n, N => v.sized::<N>().to_3d().into()),
        "to_4d" => sized!(n, N => v.sized::<N>().to_4d().into()),
        "to_tuple" => {
            let to = args.get(0, "precision").cloned().filter(|p| !p.equals(&Value::Int(-1)));
            let parts = v.parts().iter().map(|x| Value::Float(*x as f64));
            match to {
                None => Value::tuple(parts.collect()),
                Some(p) => Value::tuple(parts.map(|x| super::eval::round(&x, Some(&p))).collect::<Result<_>>()?),
            }
        }
        "dot" => {
            let o = other(n, args, name)?;
            Value::Float(sized!(n, N => v.sized::<N>().dot(o.sized::<N>())))
        }
        "cross" => {
            let o = other(n, args, name)?;
            match n {
                2 => Value::Float(v.sized::<2>().cross(o.sized())),
                3 => v.sized::<3>().cross(o.sized()).into(),
                _ => return PyError::value("Vector must be 2D or 3D"),
            }
        }
        "angle" | "angle_signed" => {
            let o = other(n, args, name)?;
            let got = match (name, n) {
                ("angle", _) => sized!(n, N => v.sized::<N>().angle(o.sized::<N>())),
                (_, 2) => v.sized::<2>().angle_signed(o.sized()),
                _ => return PyError::value("Vector.angle_signed(other): must be 2D"),
            };
            match (got, args.get(1, "fallback")) {
                (Some(a), _) => Value::Float(a),
                (None, Some(f)) => f.clone(),
                (None, None) => {
                    return PyError::value(format!("Vector.{name}(other): zero length vectors have no valid angle"));
                }
            }
        }
        "lerp" => {
            let (o, t) = (other(n, args, name)?, factor(args, name)? as f32);
            sized!(n, N => v.sized::<N>().lerp(o.sized::<N>(), t).into())
        }
        "slerp" => {
            let (o, t) = (other(n, args, name)?, factor(args, name)?);
            let got = match n {
                2 => v.sized::<2>().slerp(o.sized(), t).map(Value::from),
                3 => v.sized::<3>().slerp(o.sized(), t).map(Value::from),
                _ => return PyError::value("Vector.slerp(): only 2D and 3D vectors are supported"),
            };
            match got.or_else(|| args.get(2, "fallback").cloned()) {
                Some(v) => v,
                None if v.parts().iter().all(|x| *x == 0.0) || o.parts().iter().all(|x| *x == 0.0) => {
                    return PyError::value("Vector.slerp(): zero length vectors unsupported");
                }
                None => return PyError::value("Vector.slerp(): opposite vectors unsupported"),
            }
        }
        "project" => {
            let o = other(n, args, name)?;
            sized!(n, N => v.sized::<N>().project(o.sized::<N>()).into())
        }
        "reflect" => {
            let o = other(n, args, name)?;
            sized!(n, N => v.sized::<N>().reflect(o.sized::<N>()).into())
        }
        "orthogonal" => match n {
            2 => v.sized::<2>().orthogonal().into(),
            3 => v.sized::<3>().orthogonal().into(),
            _ => return PyError::value("Vector.orthogonal(): Vector must be 3D or 2D"),
        },
        "rotation_difference" => v3()?.rotation_difference(other(3, args, name)?.sized()).into(),
        _ => Value::Vector(*v),
    })
}

fn matrix(m: &Matrix, name: &str, args: &Args) -> Result<Value> {
    let n = m.n;
    let turns = || {
        if n < 3 {
            return PyError::value(format!("Matrix.{name}(): inappropriate matrix size - expects 3x3 or 4x4 matrix"));
        }
        Ok(m.sized::<3>())
    };
    Ok(match name {
        "inverted" => {
            let got: Option<Value> = sized!(n, N => m.sized::<N>().inverted().map(Value::from));
            match got.or_else(|| args.get(0, "fallback").cloned()) {
                Some(v) => v,
                None => return PyError::value("Matrix.invert(ed): matrix does not have an inverse"),
            }
        }
        "inverted_safe" => sized!(n, N => m.sized::<N>().inverted_safe().into()),
        "transposed" => sized!(n, N => m.sized::<N>().transposed().into()),
        "adjugated" => sized!(n, N => m.sized::<N>().adjugated().into()),
        "normalized" if n == 4 => m.sized::<4>().normalized().into(),
        "normalized" => turns()?.normalized().into(),
        "determinant" => Value::Float(sized!(n, N => m.sized::<N>().determinant())),
        "to_2x2" => sized!(n, N => m.sized::<N>().to_2x2().into()),
        "to_3x3" => sized!(n, N => m.sized::<N>().to_3x3().into()),
        "to_4x4" => sized!(n, N => m.sized::<N>().to_4x4().into()),
        "to_translation" => translation(m, "to_translation()")?,
        "to_scale" => turns()?.to_scale().into(),
        "to_quaternion" => turns()?.to_quaternion().into(),
        "to_euler" => turns()?.to_euler(order(args, "Matrix.to_euler")?, near(args)?).into(),
        "decompose" => {
            if n != 4 {
                return PyError::value("Matrix.decompose(): inappropriate matrix size - expects 4x4 matrix");
            }
            let (l, q, s) = m.sized::<4>().decompose();
            Value::tuple(vec![l.into(), q.into(), s.into()])
        }
        _ => Value::Matrix(*m),
    })
}

/// The euler another is to stay close to.
fn near(args: &Args) -> Result<Option<xf::Euler>> {
    match args.get(1, "euler_compat") {
        None | Some(Value::None) => Ok(None),
        Some(Value::Euler(e)) => Ok(Some(*e)),
        Some(v) => PyError::typ(format!("to_euler() argument 2 must be Euler, not {}", v.type_name())),
    }
}

fn quaternion(q: Quaternion, name: &str, args: &Args) -> Result<Value> {
    let other = || match args.need(0, "other", name)? {
        Value::Quaternion(o) => Ok(*o),
        v => {
            let what = format!("Quaternion.{name}(other), invalid 'other' arg");
            let v = v.sequence(&what)?;
            match v[..] {
                [w, x, y, z] => Ok(Quaternion::from([w, x, y, z])),
                _ => PyError::value(format!("{what}: sequence size is {}, expected 4", v.len())),
            }
        }
    };
    Ok(match name {
        "normalized" => q.normalized().into(),
        "inverted" => q.inverted().into(),
        "conjugated" => q.conjugated().into(),
        "dot" => Value::Float(q.dot(other()?)),
        "cross" => q.cross(other()?).into(),
        "to_matrix" => q.to_matrix().into(),
        "to_euler" => q.to_euler(order(args, "Quaternion.to_euler")?, near(args)?).into(),
        "to_axis_angle" => {
            let (axis, angle): (Vector3, f64) = q.to_axis_angle();
            Value::tuple(vec![axis.into(), Value::Float(angle)])
        }
        "to_exponential_map" => q.to_exponential_map().into(),
        "rotation_difference" => q.rotation_difference(other()?).into(),
        "slerp" => {
            let got = q.slerp(other()?, factor(args, name)?);
            got.map_err(|e| PyError::new("ValueError", e.to_string()))?.into()
        }
        _ => q.into(),
    })
}

fn string(s: &str, name: &str, args: &Args) -> Result<Value> {
    let word = |i: usize, what: &str| {
        let v = args.need(i, what, name)?;
        v.str().ok_or_else(|| PyError::new("TypeError", format!("{name}() argument must be str, not {}", v.type_name())))
    };
    Ok(match name {
        "startswith" | "endswith" => {
            let hit = |p: &str| if name == "startswith" { s.starts_with(p) } else { s.ends_with(p) };
            match args.need(0, "prefix", name)? {
                Value::Tuple(t) => t.iter().filter_map(Value::str).any(hit).into(),
                Value::Str(p) => hit(p).into(),
                v => {
                    return PyError::typ(format!(
                        "{name} first arg must be str or a tuple of str, not {}",
                        v.type_name()
                    ));
                }
            }
        }
        "lower" => s.to_lowercase().into(),
        "upper" => s.to_uppercase().into(),
        "strip" => match args.pos.first() {
            None => s.trim().into(),
            Some(_) => {
                let cut = word(0, "chars")?;
                s.trim_matches(|c| cut.contains(c)).into()
            }
        },
        "split" => {
            let parts: Vec<Value> = match args.pos.first() {
                None => s.split_whitespace().map(Value::from).collect(),
                Some(_) => s.split(word(0, "sep")?).map(Value::from).collect(),
            };
            Value::list(parts)
        }
        "join" => {
            let items = args.need(0, "iterable", name)?.items()?;
            let mut out = String::new();
            for (i, v) in items.iter().enumerate() {
                let Some(w) = v.str() else {
                    let got = v.type_name();
                    return PyError::typ(format!("sequence item {i}: expected str instance, {got} found"));
                };
                out.push_str(if i > 0 { s } else { "" });
                out.push_str(w);
            }
            out.into()
        }
        _ => s.replace(word(0, "old")?, word(1, "new")?).into(),
    })
}
