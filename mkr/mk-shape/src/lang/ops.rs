//! What the operators mean, for everything but a host's things.

use std::cmp::Ordering;
use std::rc::Rc;

use mk_base::np::{py_mod, rint};

use super::array::{Array, FEW, Kind, each, zip};
use super::ast::{Bin, Cmp, Un};
use super::dict::Dict;
use super::error::{Res, error, fail, type_error, value_error};
use super::linalg;
use super::value::Value;

pub fn sign(op: Bin) -> &'static str {
    match op {
        Bin::Add => "+",
        Bin::Sub => "-",
        Bin::Mul => "*",
        Bin::Div => "/",
        Bin::Floor => "//",
        Bin::Mod => "%",
        Bin::Pow => "**",
        Bin::Mat => "@",
        Bin::And => "&",
        Bin::Or => "|",
        Bin::Xor => "^",
        Bin::Shl => "<<",
        Bin::Shr => ">>",
    }
}

fn large() -> Box<super::error::Error> {
    error("OverflowError", "a whole number of more than 64 bits: use floats")
}
fn zero<T>() -> Res<T> {
    fail("ZeroDivisionError", "division by zero")
}

pub fn ints(op: Bin, a: i64, b: i64) -> Res<Value> {
    let whole = |v: Option<i64>| v.map(Value::Int).ok_or_else(large);
    match op {
        Bin::Add => whole(a.checked_add(b)),
        Bin::Sub => whole(a.checked_sub(b)),
        Bin::Mul => whole(a.checked_mul(b)),
        Bin::Div => if b == 0 { zero() } else { Ok(Value::Float(a as f64 / b as f64)) },
        Bin::Floor => if b == 0 { zero() } else { whole(floor(a, b)) },
        Bin::Mod => if b == 0 { zero() } else { Ok(Value::Int(modulo(a, b))) },
        Bin::Pow if b >= 0 => whole(u32::try_from(b).ok().and_then(|b| a.checked_pow(b)).or(match a { 0 | 1 => Some(a), -1 => Some(1 - 2 * (b & 1)), _ => None })),
        Bin::Pow => floats(op, a as f64, b as f64).map(Value::Float),
        Bin::And => Ok(Value::Int(a & b)),
        Bin::Or => Ok(Value::Int(a | b)),
        Bin::Xor => Ok(Value::Int(a ^ b)),
        Bin::Shl => whole(u32::try_from(b).ok().filter(|b| *b < 63).and_then(|b| a.checked_mul(1 << b))),
        Bin::Shr => Ok(Value::Int(a >> b.clamp(0, 63))),
        Bin::Mat => Err(type_error("@ multiplies arrays")),
    }
}
fn floor(a: i64, b: i64) -> Option<i64> {
    let q = a.checked_div(b)?;
    Some(q - (a % b != 0 && (a < 0) != (b < 0)) as i64)
}
fn modulo(a: i64, b: i64) -> i64 {
    let r = a.wrapping_rem(b);
    if r != 0 && (r < 0) != (b < 0) { r + b } else { r }
}
pub fn int_floor(a: i64, b: i64) -> i64 {
    if b == 0 { 0 } else { floor(a, b).unwrap_or(0) }
}
pub fn int_mod(a: i64, b: i64) -> i64 {
    if b == 0 { 0 } else { modulo(a, b) }
}
pub fn float_mod(a: f64, b: f64) -> f64 {
    if b == 0.0 { f64::NAN } else { py_mod(a, b) }
}
/// `a // b` as Python and numpy have it.
pub fn floor_floats(a: f64, b: f64) -> f64 {
    if b == 0.0 {
        return a / b;
    }
    let m = py_mod(a, b);
    let q = (a - m) / b;
    let f = q.floor();
    if q == 0.0 { 0f64.copysign(a / b) } else { f + (q - f > 0.5) as u8 as f64 }
}

pub fn floats(op: Bin, a: f64, b: f64) -> Res<f64> {
    Ok(match op {
        Bin::Add => a + b,
        Bin::Sub => a - b,
        Bin::Mul => a * b,
        Bin::Div => if b == 0.0 { return zero() } else { a / b },
        Bin::Floor => if b == 0.0 { return zero() } else { floor_floats(a, b) },
        Bin::Mod => if b == 0.0 { return zero() } else { py_mod(a, b) },
        Bin::Pow => {
            if a == 0.0 && b < 0.0 {
                return zero();
            }
            if a < 0.0 && b.fract() != 0.0 && b.is_finite() {
                return fail("ValueError", format!("{a} to the power {b} is no real number"));
            }
            power(a, b)
        }
        _ => return Err(type_error(format!("{} is for whole numbers and flags, not floats", sign(op)))),
    })
}
pub fn power(a: f64, b: f64) -> f64 {
    if b == 2.0 { a * a } else { a.powf(b) }
}

fn unfit<T>(op: Bin, a: &Value, b: &Value) -> Res<T> {
    let e = type_error(format!("{} {} {} means nothing", a.said(), sign(op), b.said()));
    Err(match (a, b) {
        (Value::Str(_), Value::Int(_) | Value::Float(_)) | (Value::Int(_) | Value::Float(_), Value::Str(_)) => e.hint("f\"{value}\" puts a value into a text"),
        (Value::Str(_), _) if op == Bin::Mod => e.hint("write an f-string"),
        (Value::List(_) | Value::Tuple(_), _) | (_, Value::List(_) | Value::Tuple(_)) => e.hint("np.array(...) makes numbers of a list"),
        _ => e,
    })
}

/// Points and what is added to them or multiplies them, the commonest sums of a file, without the ways of larger arrays.
/// None: something else, or what may fail.
#[inline]
fn points(op: Bin, a: &Array, b: &Value) -> Option<Value> {
    let (x, n) = a.point()?;
    match b {
        Value::Array(b) => {
            let (y, m) = b.point()?;
            if m == n { each_of(op, x, y, n) } else { None }
        }
        Value::Float(y) => each_of(op, x, [*y; FEW], n),
        Value::Int(y) => each_of(op, x, [*y as f64; FEW], n),
        _ => None,
    }
}
#[inline]
fn scaled(op: Bin, a: f64, b: &Array) -> Option<Value> {
    let (y, n) = b.point()?;
    each_of(op, [a; FEW], y, n)
}
#[inline]
fn each_of(op: Bin, x: [f64; FEW], y: [f64; FEW], n: usize) -> Option<Value> {
    let r: [f64; FEW] = match op {
        Bin::Add => std::array::from_fn(|i| x[i] + y[i]),
        Bin::Sub => std::array::from_fn(|i| x[i] - y[i]),
        Bin::Mul => std::array::from_fn(|i| x[i] * y[i]),
        Bin::Div => std::array::from_fn(|i| x[i] / y[i]),
        _ => return None,
    };
    Some(Array::few(&r[..n], &[n]).into())
}

pub fn binary(op: Bin, a: &Value, b: &Value) -> Res<Value> {
    match (a, b) {
        (Value::Int(a), Value::Int(b)) => return ints(op, *a, *b),
        (Value::Bool(x), Value::Bool(y)) if matches!(op, Bin::And | Bin::Or | Bin::Xor) => {
            return Ok(Value::Bool(match op { Bin::And => x & y, Bin::Or => x | y, _ => x ^ y }));
        }
        (Value::Int(_) | Value::Bool(_), Value::Int(_) | Value::Bool(_)) => return ints(op, a.whole().expect("whole"), b.whole().expect("whole")),
        (Value::Int(_) | Value::Bool(_) | Value::Float(_), Value::Int(_) | Value::Bool(_) | Value::Float(_)) => {
            return floats(op, a.number().expect("a number"), b.number().expect("a number")).map(Value::Float);
        }
        (Value::Array(x), _) if let Some(r) = points(op, x, b) => return Ok(r),
        (Value::Float(x), Value::Array(y)) if let Some(r) = scaled(op, *x, y) => return Ok(r),
        (Value::Array(_), Value::Str(_) | Value::None | Value::Dict(_)) | (Value::Str(_) | Value::None | Value::Dict(_), Value::Array(_)) => return unfit(op, a, b),
        (Value::Array(_), _) | (_, Value::Array(_)) => {
            let (Ok(x), Ok(y)) = (Array::of(a), Array::of(b)) else { return unfit(op, a, b) };
            return arrays(op, &x, &y).map(Array::value);
        }
        _ => {}
    }
    Ok(match (op, a, b) {
        (Bin::Add, Value::Str(a), Value::Str(b)) => format!("{a}{b}").into(),
        (Bin::Add, Value::List(a), Value::List(b)) => {
            let mut v = a.get().clone();
            v.extend_from_slice(&b.get());
            v.into()
        }
        (Bin::Add, Value::Tuple(a), Value::Tuple(b)) => Value::tuple([&a[..], &b[..]].concat()),
        (Bin::Mul, Value::Int(n), v) | (Bin::Mul, v, Value::Int(n)) => return repeat(v, *n).unwrap_or_else(|| unfit(op, a, b)),
        (Bin::Or, Value::Dict(a), Value::Dict(b)) => {
            let mut d = a.get().copy();
            b.get().read_all().iter().try_for_each(|(k, v)| d.set(k.clone(), v.clone()))?;
            d.into()
        }
        (Bin::Sub | Bin::And | Bin::Or | Bin::Xor, Value::Set(a), Value::Set(b)) => sets(op, &a.get(), &b.get()),
        _ => return unfit(op, a, b),
    })
}

/// How long a text or a list may get by repeating.
const LONGEST: usize = 1 << 24;

fn repeat(v: &Value, n: i64) -> Option<Res<Value>> {
    let n = n.max(0) as usize;
    let fits = |len: usize| if len.saturating_mul(n) <= LONGEST { Ok(()) } else { fail("MemoryError", format!("{n} times {len} is too long")) };
    Some(match v {
        Value::Str(s) => fits(s.len()).map(|()| s.repeat(n).into()),
        Value::List(v) => {
            let v = v.get();
            fits(v.len()).map(|()| many(&v, n).into())
        }
        Value::Tuple(v) => fits(v.len()).map(|()| Value::tuple(many(v, n))),
        _ => return None,
    })
}

fn many(v: &[Value], n: usize) -> Vec<Value> {
    std::iter::repeat_n(v, n).flatten().cloned().collect()
}

pub fn sets(op: Bin, a: &Dict, b: &Dict) -> Value {
    let mut out = Dict::default();
    let keep = |out: &mut Dict, from: &Dict, other: &Dict, want: Option<bool>| {
        for k in from.keys() {
            if want.is_none_or(|w| other.has(k) == w) {
                out.set(k.clone(), Value::None).expect("it was a key before");
            }
        }
    };
    match op {
        Bin::Sub => keep(&mut out, a, b, Some(false)),
        Bin::And => keep(&mut out, a, b, Some(true)),
        Bin::Or => {
            keep(&mut out, a, b, None);
            keep(&mut out, b, a, Some(false));
        }
        _ => {
            keep(&mut out, a, b, Some(false));
            keep(&mut out, b, a, Some(false));
        }
    }
    let d: Value = out.into();
    if let Value::Dict(d) = d { Value::Set(d) } else { unreachable!("made above") }
}

/// `a op b` place by place, as numpy: division by zero gives `inf` or `nan`.
pub fn arrays(op: Bin, a: &Array, b: &Array) -> Res<Array> {
    if op == Bin::Mat {
        return linalg::product(a, b);
    }
    let kind = a.kind().max(b.kind());
    match (kind, op) {
        (_, Bin::Div) => zip(a, b, |a: f64, b: f64| a / b),
        (Kind::Bool, Bin::And | Bin::Mul) => zip(a, b, |a: bool, b: bool| a & b),
        (Kind::Bool, Bin::Or | Bin::Add) => zip(a, b, |a: bool, b: bool| a | b),
        (Kind::Bool, Bin::Xor) => zip(a, b, |a: bool, b: bool| a ^ b),
        (Kind::Bool, Bin::Sub) => Err(type_error("flags are not subtracted: use ^ or &~")),
        (Kind::Float, Bin::Add) => zip(a, b, |a: f64, b: f64| a + b),
        (Kind::Float, Bin::Sub) => zip(a, b, |a: f64, b: f64| a - b),
        (Kind::Float, Bin::Mul) => zip(a, b, |a: f64, b: f64| a * b),
        (Kind::Float, Bin::Floor) => zip(a, b, floor_floats),
        (Kind::Float, Bin::Mod) => zip(a, b, float_mod),
        (Kind::Float, Bin::Pow) if b.size() == 1 && b.first().number() == Some(0.5) => zip(a, b, |a: f64, _: f64| a.sqrt()),
        (Kind::Float, Bin::Pow) => zip(a, b, power),
        (Kind::Float, _) => Err(type_error(format!("{} is for whole numbers and flags, not floats", sign(op)))),
        (_, Bin::Add) => zip(a, b, i64::wrapping_add),
        (_, Bin::Sub) => zip(a, b, i64::wrapping_sub),
        (_, Bin::Mul) => zip(a, b, i64::wrapping_mul),
        (_, Bin::Floor) => zip(a, b, int_floor),
        (_, Bin::Mod) => zip(a, b, int_mod),
        (_, Bin::Pow) => {
            if b.to_ints().iter().any(|b| *b < 0) {
                return Err(value_error("whole numbers to a negative power: make them floats first"));
            }
            zip(a, b, |a: i64, b: i64| a.wrapping_pow(b.min(u32::MAX as i64) as u32))
        }
        (_, Bin::And) => zip(a, b, |a: i64, b: i64| a & b),
        (_, Bin::Or) => zip(a, b, |a: i64, b: i64| a | b),
        (_, Bin::Xor) => zip(a, b, |a: i64, b: i64| a ^ b),
        (_, Bin::Shl) => zip(a, b, |a: i64, b: i64| a.wrapping_shl(b as u32)),
        (_, Bin::Shr) => zip(a, b, |a: i64, b: i64| a.wrapping_shr(b as u32)),
        (_, Bin::Mat) => unreachable!("done above"),
    }
}

/// `a op= b`: in place where Python's is (a list, a set, a dict, an array); `None`: the name gets a new value.
pub fn update(op: Bin, a: &Value, b: &Value) -> Res<Option<Value>> {
    match (a, op) {
        (Value::Array(x), _) => {
            let y = Array::of(b).or_else(|_| unfit(op, a, b))?;
            let r = arrays(op, x, &y)?;
            if r.kind() > x.kind() {
                return Err(type_error(format!("{} numbers cannot take {} ones in place: write a = a {} b", x.kind().name(), r.kind().name(), sign(op))));
            }
            super::index::put(x, &r, None)?;
            Ok(None)
        }
        (Value::List(l), Bin::Add) => {
            let more = b.items()?;
            l.change().extend(more);
            Ok(None)
        }
        (Value::Dict(d), Bin::Or) => {
            let Value::Dict(o) = b else { return unfit(op, a, b) };
            let all: Vec<_> = o.get().read_all().iter().cloned().collect();
            let mut d = d.change();
            all.into_iter().try_for_each(|(k, v)| d.set(k, v))?;
            Ok(None)
        }
        (Value::Set(s), Bin::Or | Bin::And | Bin::Sub | Bin::Xor) => {
            let Value::Set(o) = b else { return unfit(op, a, b) };
            let r = sets(op, &s.get(), &o.get());
            if let Value::Set(r) = r {
                let r = r.get().copy();
                *s.change() = r;
            }
            Ok(None)
        }
        _ => binary(op, a, b).map(Some),
    }
}

pub fn unary(op: Un, v: &Value) -> Res<Value> {
    Ok(match (op, v) {
        (Un::Not, v) => Value::Bool(!v.truthy()?),
        (Un::Neg, Value::Int(v)) => Value::Int(v.checked_neg().ok_or_else(large)?),
        (Un::Neg, Value::Float(v)) => Value::Float(-v),
        (Un::Neg, Value::Bool(v)) => Value::Int(-(*v as i64)),
        (Un::Pos, Value::Int(_) | Value::Float(_) | Value::Array(_)) => v.clone(),
        (Un::Pos, Value::Bool(v)) => Value::Int(*v as i64),
        (Un::Invert, Value::Int(v)) => Value::Int(!v),
        (Un::Invert, Value::Bool(v)) => return Ok(Value::Int(!(*v as i64))),
        (Un::Neg, Value::Array(a)) => match a.kind() {
            Kind::Float => each(a, |v: f64| -v),
            Kind::Int => each(a, |v: i64| v.wrapping_neg()),
            Kind::Bool => return Err(type_error("flags have no minus: use ~")),
        }.into(),
        (Un::Invert, Value::Array(a)) => match a.kind() {
            Kind::Bool => each(a, |v: bool| !v),
            Kind::Int => each(a, |v: i64| !v),
            Kind::Float => return Err(type_error("~ is for flags and whole numbers, not floats")),
        }.into(),
        (op, v) => {
            let s = match op { Un::Neg => "-", Un::Pos => "+", _ => "~" };
            let e = type_error(format!("{s} means nothing for {}", v.said()));
            return Err(if let Value::List(_) | Value::Tuple(_) = v { e.hint("np.array(...) makes numbers of a list") } else { e });
        }
    })
}

/// Which of two comes first; `None` when neither (a nan).
pub fn order(a: &Value, b: &Value) -> Res<Option<Ordering>> {
    let lists = |a: &[Value], b: &[Value]| -> Res<Option<Ordering>> {
        for (x, y) in a.iter().zip(b) {
            if !x.equals(y) {
                return order(x, y);
            }
        }
        Ok(Some(a.len().cmp(&b.len())))
    };
    Ok(match (a, b) {
        (Value::Float(a), Value::Float(b)) => a.partial_cmp(b),
        (Value::Int(a), Value::Int(b)) => Some(a.cmp(b)),
        (Value::Str(a), Value::Str(b)) => Some(a.cmp(b)),
        (Value::Tuple(a), Value::Tuple(b)) => lists(a, b)?,
        (Value::List(a), Value::List(b)) => lists(&a.get(), &b.get())?,
        _ => match (a.number(), b.number()) {
            (Some(a), Some(b)) => a.partial_cmp(&b),
            _ => return Err(type_error(format!("{} and {} have no order", a.said(), b.said()))),
        },
    })
}

pub fn compare(op: Cmp, a: &Value, b: &Value) -> Res<Value> {
    let whole = |v: &Value| matches!(v, Value::Array(_)) || matches!(v, Value::Int(_) | Value::Float(_) | Value::Bool(_) | Value::List(_) | Value::Tuple(_));
    if (matches!(a, Value::Array(_)) || matches!(b, Value::Array(_))) && whole(a) && whole(b) && !matches!(op, Cmp::In | Cmp::NotIn | Cmp::Is | Cmp::IsNot) {
        let (x, y) = (Array::of(a)?, Array::of(b)?);
        let ints = x.kind() != Kind::Float && y.kind() != Kind::Float;
        macro_rules! by { ($f:expr) => { if ints { zip(&x, &y, |a: i64, b: i64| $f(&a, &b)) } else { zip(&x, &y, |a: f64, b: f64| $f(&a, &b)) } } }
        return Ok(match op {
            Cmp::Lt => by!(PartialOrd::lt),
            Cmp::Le => by!(PartialOrd::le),
            Cmp::Gt => by!(PartialOrd::gt),
            Cmp::Ge => by!(PartialOrd::ge),
            Cmp::Eq => by!(PartialEq::eq),
            _ => by!(PartialEq::ne),
        }?.value());
    }
    if let (Cmp::Eq | Cmp::Ne, Some(same)) = (op, same_type(a, b)) {
        return Ok(Value::Bool(same? == (op == Cmp::Eq)));
    }
    Ok(Value::Bool(match op {
        Cmp::Eq => a.equals(b),
        Cmp::Ne => !a.equals(b),
        Cmp::Is => a.is(b),
        Cmp::IsNot => !a.is(b),
        Cmp::In => within(a, b)?,
        Cmp::NotIn => !within(a, b)?,
        Cmp::Lt | Cmp::Le | Cmp::Gt | Cmp::Ge if matches!((a, b), (Value::Set(_), Value::Set(_))) => {
            let (Value::Set(a), Value::Set(b)) = (a, b) else { unreachable!("seen above") };
            let (a, b) = (a.get(), b.get());
            let (small, large) = if matches!(op, Cmp::Lt | Cmp::Le) { (&a, &b) } else { (&b, &a) };
            small.keys().all(|k| large.has(k)) && (matches!(op, Cmp::Le | Cmp::Ge) || small.len() < large.len())
        }
        _ => order(a, b)?.is_some_and(|o| match op {
            Cmp::Lt => o.is_lt(),
            Cmp::Le => o.is_le(),
            Cmp::Gt => o.is_gt(),
            _ => o.is_ge(),
        }),
    }))
}

/// What an array may be of: the wide kinds under all their names, or one of the narrow ones, which no array here is.
fn type_of(v: &Value) -> Option<(&str, bool)> {
    let name = match v {
        Value::Native(n) => n.name,
        Value::Str(s) => s,
        _ => return None,
    };
    Some(match name.strip_prefix("np.").unwrap_or(name) {
        "bool" | "bool_" => ("bool", true),
        "int" | "int64" | "intp" => ("int64", true),
        "float" | "float64" | "double" => ("float64", true),
        n @ ("float32" | "float16" | "int32" | "int16" | "int8" | "uint8" | "uint16" | "uint32" | "uint64") => (n, false),
        _ => return None,
    })
}
/// `a.dtype == bool`. Whether it is a narrow kind has no answer here, and a silent no would send a file the wrong way.
fn same_type(a: &Value, b: &Value) -> Option<Res<bool>> {
    if !matches!(a, Value::Native(_)) && !matches!(b, Value::Native(_)) {
        return None;
    }
    let ((x, wide), (y, also)) = (type_of(a)?, type_of(b)?);
    Some(if wide == also {
        Ok(x == y)
    } else {
        Err(type_error(format!("whether something is of {} cannot be told: numbers here are float64, int64 or bool", if wide { y } else { x })))
    })
}

fn within(a: &Value, b: &Value) -> Res<bool> {
    Ok(match b {
        Value::List(_) | Value::Tuple(_) if let Value::Native(_) = a => {
            for x in b.items()? {
                if same_type(a, &x).unwrap_or_else(|| Ok(a.equals(&x)))? {
                    return Ok(true);
                }
            }
            false
        }
        Value::Str(s) => s.contains(a.need_str("what is looked for in a text")?),
        Value::List(v) => v.get().iter().any(|x| x.equals(a)),
        Value::Tuple(v) => v.iter().any(|x| x.equals(a)),
        Value::Dict(d) | Value::Set(d) | Value::Record(d) => d.get().has(a),
        Value::Range(r) => a.number().is_some_and(|x| {
            let i = (x - r[0] as f64) / r[2] as f64;
            i >= 0.0 && i.fract() == 0.0 && (i as usize) < super::value::range_len(r)
        }),
        Value::Array(v) => {
            let x = Array::of(a)?;
            zip(v, &x, |a: f64, b: f64| a == b)?.to_bools().contains(&true)
        }
        Value::Iter(_) => b.items()?.iter().any(|x| x.equals(a)),
        v => return Err(type_error(format!("nothing is in a {}", v.type_name()))),
    })
}

/// Python's `round`: to the even one at a half; whole without `digits`.
pub fn round(v: &Value, digits: Option<i64>) -> Res<Value> {
    Ok(match (v, digits) {
        (Value::Int(_) | Value::Bool(_), None) => Value::Int(v.whole().expect("whole")),
        (Value::Int(x), Some(d)) if d >= 0 => Value::Int(*x),
        (Value::Array(a), d) if a.rank() > 0 => super::np::rounded(a, d.unwrap_or(0) as i32).into(),
        (v, None) => {
            let x = v.need_number("what is rounded")?;
            int_of(rint(x))?
        }
        // the nearest whole number over a power of ten is the answer, unless the number lies too near a half to tell
        (Value::Float(x), Some(d @ 0..=15)) if {
            let y = (x * 10f64.powi(d as i32)).abs();
            y < 1e9 && (y.fract() - 0.5).abs() > 1e-6
        } => {
            let p = 10f64.powi(d as i32);
            Value::Float(((x * p).round() / p).copysign(*x))
        }
        (v, Some(d)) if d >= 0 => Value::Float(mk_base::np::py_round(v.need_number("what is rounded")?, d as usize)),
        (v, Some(d)) => {
            let k = 10f64.powi(-d as i32);
            let x = rint(v.need_number("what is rounded")? / k) * k;
            if matches!(v, Value::Float(_)) { Value::Float(x) } else { int_of(x)? }
        }
    })
}

/// A float without a fraction as a whole number.
pub fn int_of(v: f64) -> Res<Value> {
    if v.is_nan() {
        return fail("ValueError", "nan is no whole number");
    }
    if v.abs() >= 9.2e18 { Err(large()) } else { Ok(Value::Int(v as i64)) }
}

pub fn set_of(items: impl IntoIterator<Item = Value>) -> Res<Value> {
    let mut d = Dict::default();
    items.into_iter().try_for_each(|v| d.set(v, Value::None))?;
    Ok(Value::Set(Rc::new(super::value::Shared::new(d))))
}
