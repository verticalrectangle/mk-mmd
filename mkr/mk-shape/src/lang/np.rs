//! numpy's functions under numpy's names, with numpy's results: sums are added in its order (pairwise along rows), random
//! streams are its streams, kinds follow its rules (`float32` alone is different: numbers rounded to it, held as `f64`).

use std::cmp::Ordering;
use std::rc::Rc;

use mk_base::np;
use mk_base::rng::Rng;

use super::array::{Array, Item, Kind, RANK, axis_of, each, meet, room, said, zip};
use super::ast::{Bin, Cmp};
use super::error::{Res, error, fail, type_error, value_error};
use super::host::{Call, Host};
use super::index::{nonzero, set_array};
use super::later::least;
use super::native::{Native, gcd, named, natives};
use super::value::Value;
use super::vm::Vm;
use super::{linalg, ops};

// ------------------------------------------------------------------------------------------------ reading arguments
fn arr(c: &Call, i: usize, name: &str) -> Res<Rc<Array>> {
    Array::of(c.need(i, name)?)
}
fn whole(c: &Call, i: usize, name: &str, default: i64) -> Res<i64> {
    c.get(i, name).map_or(Ok(default), |v| v.need_whole(name))
}
fn flag(c: &Call, i: usize, name: &str, default: bool) -> Res<bool> {
    c.get(i, name).map_or(Ok(default), Value::truthy)
}
/// An option by its name only.
fn opt<'a>(c: &Call<'a>, name: &str) -> Option<&'a Value> {
    c.get(usize::MAX, name).filter(|v| !v.is_none())
}
fn shape_of(v: &Value) -> Res<Vec<usize>> {
    let v = match v {
        Value::Int(n) => vec![*n],
        v => v.items()?.iter().map(|v| v.need_whole("a size")).collect::<Res<_>>()?,
    };
    if v.len() > RANK {
        return Err(value_error(format!("an array has at most {RANK} dimensions")));
    }
    v.into_iter().map(|n| usize::try_from(n).map_err(|_| value_error("a size is 0 or more"))).collect()
}

/// A kind as `dtype=` gives it: `float`, `np.int32`, `"f4"`.
#[derive(Clone, Copy, PartialEq)]
pub struct Dtype {
    pub kind: Kind,
    /// Rounded to `float32`; bits and sign of a small whole number.
    pub(super) cut: Option<(u32, bool)>,
}
pub fn dtype(v: &Value) -> Res<Dtype> {
    let plain = |kind| Ok(Dtype { kind, cut: None });
    let cut = |kind, bits, signed| Ok(Dtype { kind, cut: Some((bits, signed)) });
    let name = match v {
        Value::Native(n) => n.short(),
        Value::Str(s) => s.trim_start_matches(['<', '>', '=', '|']),
        v => return Err(type_error(format!("{} is no kind of number: float, int, bool", v.said()))),
    };
    match name {
        "float" | "float64" | "f8" | "d" | "double" | "floating" => plain(Kind::Float),
        "int" | "int64" | "i8" | "intp" | "integer" | "uint64" | "u8" if name != "u8" || matches!(v, Value::Str(_)) => plain(Kind::Int),
        "bool" | "bool_" | "?" => plain(Kind::Bool),
        "float32" | "f4" | "float16" => cut(Kind::Float, 32, true),
        "int32" | "i4" | "intc" => cut(Kind::Int, 32, true),
        "int16" | "i2" => cut(Kind::Int, 16, true),
        "int8" | "i1" => cut(Kind::Int, 8, true),
        "uint32" | "u4" => cut(Kind::Int, 32, false),
        "uint16" | "u2" => cut(Kind::Int, 16, false),
        "uint8" | "u1" => cut(Kind::Int, 8, false),
        n => Err(type_error(format!("{n} is no kind of number here: float, int, bool"))),
    }
}
/// `a.astype(kind)`: a copy.
pub fn cast(a: &Array, d: Dtype) -> Array {
    let out = a.cast(d.kind);
    match (d.kind, d.cut) {
        (Kind::Float, Some(_)) => each(&out, |v: f64| v as f32 as f64),
        (Kind::Int, Some((bits, signed))) => each(&out, move |v: i64| {
            let k = 64 - bits;
            if signed { v << k >> k } else { ((v as u64) << k >> k) as i64 }
        }),
        _ => out,
    }
}
fn as_kind(a: Rc<Array>, c: &Call, i: usize) -> Res<Rc<Array>> {
    Ok(match c.get(i, "dtype").filter(|v| !v.is_none()) {
        None => a,
        Some(v) => {
            let d = dtype(v)?;
            if d.cut.is_none() && d.kind == a.kind() { a } else { Rc::new(cast(&a, d)) }
        }
    })
}
fn kind_of(c: &Call, i: usize, default: Kind) -> Res<Dtype> {
    c.get(i, "dtype").filter(|v| !v.is_none()).map_or(Ok(Dtype { kind: default, cut: None }), dtype)
}
fn filled(v: f64, shape: &[usize], d: Dtype) -> Res<Value> {
    let n = room(shape)?;
    Ok(match d.kind {
        Kind::Float => Array::floats(vec![if d.cut.is_some() { v as f32 as f64 } else { v }; n], shape),
        Kind::Int => Array::ints(vec![v as i64; n], shape),
        Kind::Bool => Array::from(vec![v != 0.0; n], shape),
    }.into())
}

// ------------------------------------------------------------------------------------------------ reducing
/// The axes a reduction runs over: `None` is all.
pub(super) fn axes(v: Option<&Value>, rank: usize) -> Res<Option<Vec<usize>>> {
    match v.filter(|v| !v.is_none()) {
        None => Ok(None),
        Some(Value::Tuple(t)) => t.iter().map(|v| axis_of(v.need_whole("axis")?, rank)).collect::<Res<_>>().map(Some),
        Some(v) => Ok(Some(vec![axis_of(v.need_whole("axis")?, rank)?])),
    }
}
/// The array with the axes that go away last and as one: (it, how long a lane is, the shape left).
fn lanes(a: &Array, over: &Option<Vec<usize>>, keep: bool) -> (Array, usize, Vec<usize>) {
    let Some(over) = over else {
        return (a.clone(), a.size(), if keep { vec![1; a.rank()] } else { vec![] });
    };
    let stay: Vec<usize> = (0..a.rank()).filter(|i| !over.contains(i)).collect();
    let n = over.iter().map(|i| a.shape()[*i]).product();
    let left = if keep { (0..a.rank()).map(|i| if over.contains(&i) { 1 } else { a.shape()[i] }).collect() } else { stay.iter().map(|i| a.shape()[*i]).collect() };
    let order: Vec<usize> = stay.into_iter().chain(over.iter().copied()).collect();
    (a.turned(&order), n, left)
}
/// `f` of every lane.
fn reduce<T: Item, R: Item>(a: &Array, over: &Option<Vec<usize>>, keep: bool, f: impl Fn(&[T]) -> R) -> Value {
    let (b, n, shape) = lanes(&a.cast_kind(T::KIND), over, keep);
    let count = shape.iter().product::<usize>();
    let out: Vec<R> = b.read(|v: &[T]| if n == 0 { (0..count).map(|_| f(&[])).collect() } else { v.chunks_exact(n).map(&f).collect() });
    Array::from(out, &shape).value()
}
/// A sum as numpy adds: pairwise along the last axis, one after another along any other.
fn total(a: &Array, over: &Option<Vec<usize>>, keep: bool) -> Value {
    let last = over.as_ref().is_none_or(|o| o.contains(&(a.rank().max(1) - 1)));
    reduce(a, over, keep, |v: &[f64]| if last { np::sum(v) } else { v.iter().fold(0.0, |a, b| a + b) })
}

/// `sum`, `min`, `mean`...: of the function and of the method. `at`: where `axis` is among the arguments.
pub fn reduction(name: &str, a: &Array, c: &Call, at: usize) -> Res<Value> {
    let over = axes(c.get(at, "axis"), a.rank())?;
    let keep = opt(c, "keepdims").map_or(Ok(false), Value::truthy)?;
    let nothing = || value_error(format!("{name} of an empty array"));
    let (_, n, _) = lanes(a, &over, keep);
    let float = a.kind() == Kind::Float;
    Ok(match name {
        "sum" if float => total(a, &over, keep),
        "sum" => reduce(a, &over, keep, |v: &[i64]| v.iter().fold(0i64, |a, b| a.wrapping_add(*b))),
        "prod" if float => reduce(a, &over, keep, |v: &[f64]| v.iter().product::<f64>()),
        "prod" => reduce(a, &over, keep, |v: &[i64]| v.iter().fold(1i64, |a, b| a.wrapping_mul(*b))),
        "any" => reduce(a, &over, keep, |v: &[bool]| v.contains(&true)),
        "all" => reduce(a, &over, keep, |v: &[bool]| !v.contains(&false)),
        "count_nonzero" => reduce(a, &over, keep, |v: &[bool]| v.iter().filter(|b| **b).count() as i64),
        "min" | "max" if let Some(v) = opt(c, "initial") => {
            // one more among those of every lane
            let v = v.need_number("initial")?;
            let better: fn(f64, f64) -> bool = if name == "min" { |a, b| a < b } else { |a, b| a > b };
            let r = reduce(a, &over, keep, |x: &[f64]| x.iter().fold(v, |a, b| if b.is_nan() || (!a.is_nan() && better(*b, a)) { *b } else { a }));
            match r {
                Value::Float(x) if !float => ops::int_of(x)?,
                Value::Array(r) if !float => r.cast(a.kind()).value(),
                r => r,
            }
        }
        "min" | "max" | "ptp" | "argmin" | "argmax" if n == 0 => return Err(nothing()),
        "min" if float => reduce(a, &over, keep, least::<false>),
        "max" if float => reduce(a, &over, keep, least::<true>),
        "min" if a.kind() == Kind::Bool => reduce(a, &over, keep, |v: &[bool]| !v.contains(&false)),
        "max" if a.kind() == Kind::Bool => reduce(a, &over, keep, |v: &[bool]| v.contains(&true)),
        "min" => reduce(a, &over, keep, |v: &[i64]| v.iter().copied().min().expect("not empty")),
        "max" => reduce(a, &over, keep, |v: &[i64]| v.iter().copied().max().expect("not empty")),
        "ptp" if float => reduce(a, &over, keep, |v: &[f64]| least::<true>(v) - least::<false>(v)),
        "ptp" => reduce(a, &over, keep, |v: &[i64]| v.iter().max().expect("not empty") - v.iter().min().expect("not empty")),
        "argmin" => reduce(a, &over, keep, |v: &[f64]| best(v, |a, b| a < b)),
        "argmax" => reduce(a, &over, keep, |v: &[f64]| best(v, |a, b| a > b)),
        "mean" => {
            let s = Array::of(&total(&a.cast_kind(Kind::Float), &over, keep))?;
            each(&s, |v: f64| v / n as f64).value()
        }
        "std" | "var" => {
            let less = opt(c, "ddof").map_or(Ok(0.0), |v| v.need_number("ddof"))?;
            let root = name == "std";
            reduce(a, &over, keep, |v: &[f64]| {
                let m = np::sum(v) / v.len() as f64;
                let d: Vec<f64> = v.iter().map(|x| (x - m) * (x - m)).collect();
                let s = np::sum(&d) / (v.len() as f64 - less);
                if root { s.sqrt() } else { s }
            })
        }
        "median" => reduce(a, &over, keep, np_median),
        "nanmax" => reduce(a, &over, keep, |v: &[f64]| v.iter().copied().fold(f64::NAN, f64::max)),
        "nanmin" => reduce(a, &over, keep, |v: &[f64]| v.iter().copied().fold(f64::NAN, f64::min)),
        "nansum" => reduce(a, &over, keep, |v: &[f64]| np::sum(&kept(v))),
        "nanmean" => reduce(a, &over, keep, |v: &[f64]| np::sum(&kept(v)) / kept(v).len() as f64),
        "nanmedian" => reduce(a, &over, keep, |v: &[f64]| np_median(&kept(v))),
        "nanargmin" => reduce(a, &over, keep, |v: &[f64]| {
            let v: Vec<f64> = v.iter().map(|x| if x.is_nan() { f64::INFINITY } else { *x }).collect();
            best(&v, |a, b| a < b)
        }),
        "nanargmax" => reduce(a, &over, keep, |v: &[f64]| {
            let v: Vec<f64> = v.iter().map(|x| if x.is_nan() { f64::NEG_INFINITY } else { *x }).collect();
            best(&v, |a, b| a > b)
        }),
        _ => return Err(type_error(format!("{name} is not a reduction"))),
    })
}
fn kept(v: &[f64]) -> Vec<f64> {
    v.iter().copied().filter(|x| !x.is_nan()).collect()
}
fn np_median(v: &[f64]) -> f64 {
    if v.is_empty() || v.iter().any(|x| x.is_nan()) { f64::NAN } else { np::median(v) }
}
fn best(v: &[f64], better: fn(f64, f64) -> bool) -> i64 {
    let mut at = 0;
    for (i, x) in v.iter().enumerate().skip(1) {
        if v[at].is_nan() {
            break;
        }
        if x.is_nan() || better(*x, v[at]) {
            at = i;
        }
    }
    at as i64
}

/// `f` over the lanes along an axis, each to a lane of its own length.
fn along<R: Item>(a: &Array, axis: usize, f: impl Fn(&[f64]) -> Vec<R>) -> Array {
    let b = a.cast_kind(Kind::Float).with_last(axis);
    let n = a.shape()[axis];
    let out: Vec<R> = b.read(|v: &[f64]| if n == 0 { vec![] } else { v.chunks_exact(n).flat_map(&f).collect() });
    let mut shape = b.shape().to_vec();
    let lanes: usize = shape[..shape.len() - 1].iter().product();
    *shape.last_mut().expect("it has this axis") = if lanes == 0 { n } else { out.len() / lanes };
    let back: Vec<usize> = (0..a.rank()).map(|i| match i.cmp(&axis) { Ordering::Less => i, Ordering::Equal => a.rank() - 1, Ordering::Greater => i - 1 }).collect();
    Array::from(out, &shape).turned(&back).copy()
}
fn like(a: &Array, out: Array) -> Array {
    if a.kind() == Kind::Float { out } else { out.cast(a.kind()) }
}
/// The one axis an operation runs along; without one the array is flattened.
fn one_axis(c: &Call, at: usize, a: &Rc<Array>, default: Option<i64>) -> Res<(Array, usize)> {
    let v = match c.get(at, "axis") {
        Some(v) if v.is_none() => None,
        Some(v) => Some(v.need_whole("axis")?),
        None => default,
    };
    match v {
        None => Ok((a.reshaped(&[-1])?, 0)),
        Some(v) => Ok(((**a).clone(), a.axis(v)?)),
    }
}

/// `cumsum`, `cumprod`, `sort`, `argsort`: the function and the method.
pub fn sweep(name: &str, a: &Rc<Array>, c: &Call, at: usize) -> Res<Array> {
    let default = if matches!(name, "sort" | "argsort") { Some(-1) } else { None };
    let (b, axis) = one_axis(c, at, a, default)?;
    let run = |start: f64, f: fn(f64, f64) -> f64| {
        let whole = if a.kind() == Kind::Bool { Kind::Int } else { a.kind() };
        along(&b, axis, |v| {
            let mut s = start;
            v.iter().map(|x| { s = f(s, *x); s }).collect::<Vec<f64>>()
        }).cast_kind(whole)
    };
    Ok(match name {
        "cumsum" => run(-0.0, |a, b| a + b),
        "cumprod" => run(1.0, |a, b| a * b),
        "sort" => like(a, along(&b, axis, |v| {
            let mut v = v.to_vec();
            v.sort_by(|a, b| np::order(*a, *b));
            v
        })),
        _ => along(&b, axis, |v| np::argsort(v).into_iter().map(|i| i as i64).collect::<Vec<i64>>()),
    })
}

pub fn rounded(a: &Array, digits: i32) -> Array {
    if a.kind() == Kind::Float { each(a, |v: f64| np::round(v, digits)) } else { a.copy() }
}

// ------------------------------------------------------------------------------------------------ joining
fn many(vm: &mut Vm, host: &mut dyn Host, v: &Value) -> Res<Vec<Rc<Array>>> {
    match v {
        Value::Array(a) if a.rank() > 0 => (0..a.shape()[0]).map(|i| Array::of(&a.row(i))).collect(),
        v => vm.items(host, v)?.iter().map(Array::of).collect(),
    }
}
/// Arrays joined along one of their axes.
pub fn join(parts: &[Rc<Array>], axis: i64) -> Res<Array> {
    let Some(first) = parts.first() else { return Err(value_error("nothing to join")) };
    if first.rank() == 0 {
        return Err(value_error("single numbers are stacked, not joined"));
    }
    let axis = first.axis(axis)?;
    let mut shape = first.shape().to_vec();
    shape[axis] = 0;
    for p in parts {
        let fits = p.rank() == shape.len() && (0..shape.len()).all(|i| i == axis || p.shape()[i] == shape[i]);
        if !fits {
            return Err(value_error(format!("{} does not join {} along axis {axis}", said(p.shape()), said(first.shape()))));
        }
        shape[axis] += p.shape()[axis];
    }
    room(&shape)?;
    let kind = parts.iter().filter(|p| p.size() > 0).map(|p| p.kind()).max().unwrap_or(first.kind());
    fn go<T: Item>(parts: &[Rc<Array>], axis: usize, shape: &[usize]) -> Array {
        let outer: usize = shape[..axis].iter().product();
        let inner: usize = shape[axis + 1..].iter().product();
        let all: Vec<(Vec<T>, usize)> = parts.iter().map(|p| (p.cast_kind(T::KIND).take(), p.shape()[axis] * inner)).collect();
        let mut out = Vec::with_capacity(shape.iter().product());
        for i in 0..outer {
            all.iter().for_each(|(v, n)| out.extend_from_slice(&v[i * n..(i + 1) * n]));
        }
        Array::from(out, shape)
    }
    Ok(match kind {
        Kind::Bool => go::<bool>(parts, axis, &shape),
        Kind::Int => go::<i64>(parts, axis, &shape),
        Kind::Float => go::<f64>(parts, axis, &shape),
    })
}
fn stack(parts: &[Rc<Array>], axis: i64) -> Res<Array> {
    let a = Array::stack(parts)?;
    if parts.is_empty() {
        return Err(value_error("nothing to stack"));
    }
    let axis = axis_of(axis, a.rank())?;
    if axis == 0 {
        return Ok(a);
    }
    let order: Vec<usize> = (1..=axis).chain([0]).chain(axis + 1..a.rank()).collect();
    Ok(a.turned(&order).copy())
}
fn at_least(a: &Rc<Array>, rank: usize) -> Res<Rc<Array>> {
    if a.rank() >= rank {
        return Ok(a.clone());
    }
    let mut shape = vec![1i64; rank - a.rank()];
    shape.extend(a.shape().iter().map(|n| *n as i64));
    a.reshaped(&shape).map(Rc::new)
}
fn columns(parts: &[Rc<Array>]) -> Res<Array> {
    let parts = parts.iter().map(|p| if p.rank() < 2 { p.reshaped(&[-1, 1]).map(Rc::new) } else { Ok(p.clone()) }).collect::<Res<Vec<_>>>()?;
    join(&parts, 1)
}
/// Rows of an array by number.
fn taken(a: &Array, axis: usize, at: &[i64]) -> Res<Array> {
    let mut key = vec![Value::Slice(Rc::new([Value::None, Value::None, Value::None])); axis];
    key.push(Array::ints(at.to_vec(), &[at.len()]).into());
    Array::of(&super::index::array(&Rc::new(a.clone()), &Value::tuple(key))?).map(|a| (*a).clone())
}

/// `np.r_[...]`, `np.c_[...]`, `np.mgrid[...]`.
pub fn bracket(name: &str, key: &Value) -> Res<Value> {
    let keys = if let Value::Tuple(t) = key { t.to_vec() } else { vec![key.clone()] };
    let spread = |s: &[Value; 3]| -> Res<Array> {
        let part = |v: &Value, d: f64| if v.is_none() { Ok(d) } else { v.need_number("a slice's part") };
        let (a, b, st) = (part(&s[0], 0.0)?, part(&s[1], 0.0)?, part(&s[2], 1.0)?);
        let v = np::arange(a, b, st);
        let ints = s.iter().all(|v| matches!(v, Value::Int(_) | Value::None));
        Ok(if ints { Array::ints(v.iter().map(|x| *x as i64).collect(), &[v.len()]) } else { Array::floats(v.clone(), &[v.len()]) })
    };
    let mut parts = Vec::new();
    for k in &keys {
        parts.push(match k {
            Value::Slice(s) => Rc::new(spread(s)?),
            v => at_least(&Array::of(v)?, 1)?,
        });
    }
    match name {
        "np.r_" => join(&parts, 0).map(Value::from),
        "np.c_" => columns(&parts).map(Value::from),
        _ => {
            let g = grid(&parts, true)?;
            let g: Vec<Rc<Array>> = g.into_iter().map(Rc::new).collect();
            if keys.len() == 1 && !matches!(key, Value::Tuple(_)) { Ok((*g[0]).clone().into()) } else { Array::stack(&g).map(Value::from) }
        }
    }
}
fn grid(parts: &[Rc<Array>], ij: bool) -> Res<Vec<Array>> {
    let parts = parts.iter().map(|p| p.reshaped(&[-1])).collect::<Res<Vec<_>>>()?;
    let mut shape: Vec<usize> = parts.iter().map(Array::size).collect();
    let swap = !ij && shape.len() > 1;
    if swap {
        shape.swap(0, 1);
    }
    room(&shape)?;
    parts.iter().enumerate().map(|(i, p)| {
        let i = if swap && i < 2 { 1 - i } else { i };
        let mut own = vec![1i64; shape.len()];
        own[i] = -1;
        Ok(p.reshaped(&own)?.spread(&shape)?.copy())
    }).collect()
}

// ------------------------------------------------------------------------------------------------ two arrays
#[derive(Clone, Copy)]
struct Two {
    f: fn(f64, f64) -> f64,
    /// Whole numbers stay whole.
    whole: bool,
    /// What a reduction of nothing is.
    none: Option<f64>,
}
pub(super) fn top(a: f64, b: f64) -> f64 {
    if a >= b || a.is_nan() { a } else { b }
}
pub(super) fn low(a: f64, b: f64) -> f64 {
    if a <= b || a.is_nan() { a } else { b }
}
fn two_of(name: &str) -> Option<Two> {
    let two = |f, whole, none| Some(Two { f, whole, none });
    match name {
        "maximum" => two(top, true, None),
        "minimum" => two(low, true, None),
        "add" => two(|a, b| a + b, true, Some(0.0)),
        "subtract" => two(|a, b| a - b, true, None),
        "multiply" => two(|a, b| a * b, true, Some(1.0)),
        "gcd" => two(|a, b| gcd(a as i64, b as i64) as f64, true, Some(0.0)),
        "logical_and" => two(|a, b| (a != 0.0 && b != 0.0) as u8 as f64, true, Some(1.0)),
        "logical_or" => two(|a, b| (a != 0.0 || b != 0.0) as u8 as f64, true, Some(0.0)),
        "logical_xor" => two(|a, b| ((a != 0.0) != (b != 0.0)) as u8 as f64, true, Some(0.0)),
        _ => None,
    }
}
fn plain(c: &Call, f: fn(f64, f64) -> f64) -> Res<Value> {
    if let (Some(Value::Float(a)), Some(Value::Float(b))) = (c.args.first(), c.args.get(1)) {
        return Ok(f(*a, *b).into());
    }
    zip(&*arr(c, 0, "x1")?, &*arr(c, 1, "x2")?, f).map(Array::value)
}
fn operator(c: &Call, op: Bin) -> Res<Value> {
    ops::arrays(op, &*arr(c, 0, "x1")?, &*arr(c, 1, "x2")?).map(Array::value)
}
/// `out=` and `where=` of the functions that go place by place: into which array, and which places.
pub fn into(f: &Native, c: &Call, r: Value) -> Res<Value> {
    let (out, only) = (opt(c, "out"), opt(c, "where"));
    if out.is_none() && only.is_none() {
        return Ok(r);
    }
    if REDUCTIONS.iter().any(|n| std::ptr::eq(n, f)) {
        return Err(type_error(format!("{} has no out and no where here", f.name)));
    }
    let r = Array::of(&r)?;
    let into = match out {
        Some(Value::Array(a)) => a.clone(),
        Some(_) => return Err(type_error("out is an array")),
        None => Rc::new(Array::floats(vec![0.0; room(r.shape())?], r.shape()).cast_kind(r.kind())),
    };
    match only {
        None => super::index::put(&into, &r, None)?,
        Some(m) => {
            let shape = into.shape().to_vec();
            let (m, r, old) = (Array::of(m)?.spread(&shape)?.to_bools(), r.spread(&shape)?.to_floats(), into.to_floats());
            let v = m.iter().zip(r.iter().zip(&old)).map(|(m, (r, o))| if *m { *r } else { *o }).collect();
            super::index::put(&into, &Array::floats(v, &shape), None)?;
        }
    }
    Ok(Value::Array(into))
}
fn extreme(c: &Call, name: &str) -> Res<Value> {
    let (a, b) = (arr(c, 0, "x1")?, arr(c, 1, "x2")?);
    if a.kind() == Kind::Float || b.kind() == Kind::Float {
        return zip(&a, &b, if name == "maximum" { top } else { low }).map(Array::value);
    }
    zip(&a, &b, if name == "maximum" { i64::max } else { i64::min }).map(Array::value)
}
fn logic(c: &Call, f: fn(bool, bool) -> bool) -> Res<Value> {
    zip(&*arr(c, 0, "x1")?, &*arr(c, 1, "x2")?, f).map(Array::value)
}
/// `np.add.at`, `np.maximum.reduce`...
fn ufunc(vm: &mut Vm, host: &mut dyn Host, name: &str, how: &str, c: &Call) -> Res<Value> {
    let t = two_of(name).ok_or_else(|| type_error(format!("np.{name} has no {how} here")))?;
    let flags = name.starts_with("logical");
    let finish = |a: &Array, out: Array| if flags { out.cast(Kind::Bool) } else if t.whole { like(a, out) } else { out };
    match how {
        "at" => {
            let Some(Value::Array(a)) = c.args.first() else { return Err(type_error("the first is the array that changes")) };
            set_array(a, c.need(1, "indices")?, &*arr(c, 2, "b")?, Some(t.f))?;
            Ok(Value::None)
        }
        "accumulate" => {
            let a = arr(c, 0, "array")?;
            let axis = a.axis(whole(c, 1, "axis", 0)?)?;
            let out = along(&a, axis, |v| {
                let mut s = v[0];
                std::iter::once(s).chain(v[1..].iter().map(|x| { s = (t.f)(s, *x); s })).collect::<Vec<f64>>()
            });
            Ok(finish(&a, out).into())
        }
        "reduce" => {
            let parts = many(vm, host, c.need(0, "array")?)?;
            let a = Rc::new(Array::stack(&parts)?);
            let over = if c.get(1, "axis").is_some() { axes(c.get(1, "axis"), a.rank())? } else { Some(vec![0]) };
            if lanes(&a, &over, false).1 == 0 && t.none.is_none() {
                return Err(value_error(format!("{name} of nothing")));
            }
            let out = reduce(&a, &over, false, |v: &[f64]| match v.split_first() { None => t.none.expect("seen above"), Some((a, r)) => r.iter().fold(*a, |a, b| (t.f)(a, *b)) });
            Ok(finish(&a, (*Array::of(&out)?).clone()).value())
        }
        "reduceat" => {
            let (a, at) = (arr(c, 0, "array")?, arr(c, 1, "indices")?.to_ints());
            let axis = a.axis(whole(c, 2, "axis", 0)?)?;
            let n = a.shape()[axis] as i64;
            if let Some(i) = at.iter().find(|i| !(0..n).contains(i)) {
                return fail("IndexError", format!("index {i} is outside an axis of {n}"));
            }
            let out = along(&a, axis, |v| (0..at.len()).map(|k| {
                let (i, j) = (at[k] as usize, at.get(k + 1).map_or(v.len(), |j| *j as usize));
                if j <= i { v[i] } else { v[i + 1..j].iter().fold(v[i], |a, b| (t.f)(a, *b)) }
            }).collect::<Vec<f64>>());
            Ok(finish(&a, out).into())
        }
        _ => {
            let (a, b) = (arr(c, 0, "a")?, arr(c, 1, "b")?);
            let mut shape: Vec<i64> = a.shape().iter().map(|n| *n as i64).collect();
            shape.extend(vec![1; b.rank()]);
            let a = a.reshaped(&shape)?;
            Ok(finish(&if a.kind() > b.kind() { a.clone() } else { (*b).clone() }, zip(&a, &b, t.f)?).into())
        }
    }
}

// ------------------------------------------------------------------------------------------------ the rest, one by one
fn linspace(c: &Call) -> Res<Value> {
    let (a, b) = (arr(c, 0, "start")?, arr(c, 1, "stop")?);
    let n = usize::try_from(whole(c, 2, "num", 50)?).map_err(|_| value_error("linspace needs 0 points or more"))?;
    let open = !flag(c, 3, "endpoint", true)?;
    room(&[n])?;
    if a.rank() == 0 && b.rank() == 0 {
        let (a, b) = (a.to_floats()[0], b.to_floats()[0]);
        let v = if open { np::linspace_open(a, b, n) } else { np::linspace(a, b, n) };
        let out: Value = Array::floats(v, &[n]).into();
        if opt(c, "retstep").map_or(Ok(false), Value::truthy)? {
            return Ok(Value::tuple(vec![out, Value::Float((b - a) / (n as f64 - !open as u8 as f64))]));
        }
        return Ok(out);
    }
    let shape = meet(a.shape(), b.shape())?;
    let (a, b) = (a.spread(&shape)?.to_floats(), b.spread(&shape)?.to_floats());
    let mut full = vec![n];
    full.extend_from_slice(&shape);
    room(&full)?;
    let all: Vec<Vec<f64>> = a.iter().zip(&b).map(|(a, b)| if open { np::linspace_open(*a, *b, n) } else { np::linspace(*a, *b, n) }).collect();
    let out = (0..n).flat_map(|i| all.iter().map(move |v| v[i])).collect();
    Ok(Array::floats(out, &full).into())
}
fn arange(c: &Call) -> Res<Value> {
    let n = c.args.len();
    let part = |i: usize, name: &str| c.get(i, name).cloned();
    let (a, b, s) = if n == 1 && opt(c, "stop").is_none() { (None, part(0, "start"), part(2, "step")) } else { (part(0, "start"), part(1, "stop"), part(2, "step")) };
    let (a, b, s) = (a.unwrap_or(Value::Int(0)), b.ok_or_else(|| type_error("arange needs where to stop"))?, s.unwrap_or(Value::Int(1)));
    if s.number() == Some(0.0) {
        return Err(value_error("arange's step is not 0"));
    }
    let out = if let (Value::Int(a), Value::Int(b), Value::Int(s)) = (&a, &b, &s) {
        let n = super::value::range_len(&[*a, *b, *s]);
        room(&[n])?;
        Array::ints((0..n as i64).map(|i| a + i * s).collect(), &[n])
    } else {
        let (a, b, s) = (a.need_number("start")?, b.need_number("stop")?, s.need_number("step")?);
        room(&[((b - a) / s).ceil().max(0.0) as usize])?;
        let v = np::arange(a, b, s);
        let n = v.len();
        Array::floats(v, &[n])
    };
    Ok(as_kind(Rc::new(out), c, 3).map(|a| (*a).clone())?.into())
}
fn full(c: &Call) -> Res<Value> {
    let shape = shape_of(c.need(0, "shape")?)?;
    let v = arr(c, 1, "fill_value")?;
    room(&shape)?;
    let v = as_kind(v, c, 2)?;
    Ok(v.spread(&shape)?.copy().into())
}
fn eye(c: &Call) -> Res<Value> {
    let n = shape_of(c.need(0, "N")?)?[0];
    let m = c.get(1, "M").filter(|v| !v.is_none()).map_or(Ok(n), |v| shape_of(v).map(|s| s[0]))?;
    let k = opt(c, "k").map_or(Ok(0), |v| v.need_whole("k"))?;
    room(&[n, m])?;
    let mut v = vec![0.0; n * m];
    (0..n as i64).filter(|i| (0..m as i64).contains(&(i + k))).for_each(|i| v[i as usize * m + (i + k) as usize] = 1.0);
    let d = kind_of(c, 3, Kind::Float)?;
    Ok(cast(&Array::floats(v, &[n, m]), d).into())
}
fn choose(c: &Call) -> Res<Value> {
    let mask = arr(c, 0, "condition")?;
    if c.args.len() == 1 {
        return Ok(Value::tuple(nonzero(&mask).into_iter().map(Value::from).collect()));
    }
    let (a, b) = (arr(c, 1, "x")?, arr(c, 2, "y")?);
    let shape = meet(&meet(mask.shape(), a.shape())?, b.shape())?;
    room(&shape)?;
    let kind = a.kind().max(b.kind());
    let mask = mask.cast_kind(Kind::Bool).spread(&shape)?;
    fn go<T: Item>(m: &Array, a: &Array, b: &Array, shape: &[usize]) -> Res<Array> {
        let (a, b) = (a.cast_kind(T::KIND).spread(shape)?, b.cast_kind(T::KIND).spread(shape)?);
        let out = m.read(|m: &[bool]| a.read(|a: &[T]| b.read(|b: &[T]| m.iter().zip(a.iter().zip(b)).map(|(m, (a, b))| if *m { *a } else { *b }).collect::<Vec<T>>())));
        Ok(Array::from(out, shape))
    }
    Ok(match kind {
        Kind::Bool => go::<bool>(&mask, &a, &b, &shape),
        Kind::Int => go::<i64>(&mask, &a, &b, &shape),
        Kind::Float => go::<f64>(&mask, &a, &b, &shape),
    }?.value())
}
/// `np.clip` and `a.clip`.
pub fn clip(a: &Array, c: &Call, at: usize) -> Res<Value> {
    let bound = |i: usize, names: [&str; 2]| c.get(at + i, names[0]).or_else(|| c.get(usize::MAX, names[1])).filter(|v| !v.is_none());
    let (lo, hi) = (bound(0, ["a_min", "min"]), bound(1, ["a_max", "max"]));
    if let (Some(lo), Some(hi)) = (lo.and_then(Value::number), hi.and_then(Value::number)) {
        if a.kind() == Kind::Float {
            let r = each(a, |v: f64| low(top(v, lo), hi));
            if let Some(Value::Array(o)) = opt(c, "out") {
                super::index::put(o, &r, None)?;
            }
            return Ok(r.value());
        }
    }
    let mut r = a.clone();
    let ints = |r: &Array, b: &Array| r.kind() != Kind::Float && b.kind() != Kind::Float;
    if let Some(lo) = lo {
        let b = Array::of(lo)?;
        r = if ints(&r, &b) { zip(&r, &b, i64::max)? } else { zip(&r, &b, top)? };
    }
    if let Some(hi) = hi {
        let b = Array::of(hi)?;
        r = if ints(&r, &b) { zip(&r, &b, i64::min)? } else { zip(&r, &b, low)? };
    }
    Ok(r.value())
}
/// The polynomial nearest to points, the highest power first.
fn polyfit(c: &Call) -> Res<Value> {
    let (x, y) = (arr(c, 0, "x")?.to_floats(), arr(c, 1, "y")?);
    let n = usize::try_from(c.need(2, "deg")?.need_whole("deg")?).map_err(|_| value_error("polyfit's degree is 0 or more"))? + 1;
    if y.rank() == 0 || y.shape()[0] != x.len() || x.is_empty() {
        return Err(value_error(format!("polyfit needs a value a place: {} and {}", said(y.shape()), x.len())));
    }
    room(&[x.len(), n])?;
    let mut a: Vec<f64> = x.iter().flat_map(|x| {
        let mut row = vec![1.0; n];
        (0..n - 1).rev().for_each(|k| row[k] = row[k + 1] * x);
        row
    }).collect();
    // columns of one length, as numpy solves it
    let long: Vec<f64> = (0..n).map(|k| a.iter().skip(k).step_by(n).map(|v| v * v).sum::<f64>().sqrt()).collect();
    a.iter_mut().enumerate().for_each(|(i, v)| *v /= long[i % n]);
    let mut all = linalg::least_squares(&Array::floats(a, &[x.len(), n]), &y)?.into_iter();
    let r = all.next().ok_or_else(|| value_error("polyfit found nothing"))?;
    let wide = r.size() / n;
    Ok(Array::floats(r.to_floats().iter().enumerate().map(|(i, v)| v / long[i / wide]).collect(), r.shape()).into())
}
/// The place at or before `x`, looked for from `guess` as numpy does: -1 before the first, the length after the last.
fn beside(x: f64, xp: &[f64], guess: isize) -> isize {
    let n = xp.len();
    if x > xp[n - 1] {
        return n as isize;
    }
    if x < xp[0] {
        return -1;
    }
    if n <= 4 {
        return xp[1..].iter().position(|p| !(x >= *p)).unwrap_or(n - 1) as isize;
    }
    let g = guess.clamp(1, n as isize - 3) as usize;
    let (mut lo, mut hi) = (0, n);
    if x < xp[g] {
        if !(x < xp[g - 1]) {
            return g as isize - 1;
        }
        hi = g - 1;
        if g > 8 && x >= xp[g - 8] {
            lo = g - 8;
        }
    } else {
        if x < xp[g + 1] {
            return g as isize;
        }
        if x < xp[g + 2] {
            return g as isize + 1;
        }
        lo = g + 2;
        if g + 9 < n && x < xp[g + 8] {
            hi = g + 8;
        }
    }
    while lo < hi {
        let m = lo + (hi - lo) / 2;
        if x >= xp[m] { lo = m + 1 } else { hi = m }
    }
    lo as isize - 1
}
/// `np.interp` of one place after another; `left` and `right` are what lies outside.
fn between(xs: &[f64], xp: &[f64], fp: &[f64], left: f64, right: f64) -> Vec<f64> {
    let n = xp.len();
    let mut j = 0;
    xs.iter().map(|&x| {
        if n == 1 {
            return if x < xp[0] { left } else if x > xp[0] { right } else { fp[0] };
        }
        if x.is_nan() {
            return x;
        }
        j = beside(x, xp, j);
        if j < 0 {
            return left;
        }
        let i = j as usize;
        if i == n {
            return right;
        }
        if i == n - 1 || xp[i] == x {
            return fp[i];
        }
        let slope = (fp[i + 1] - fp[i]) / (xp[i + 1] - xp[i]);
        let r = slope * (x - xp[i]) + fp[i];
        if !r.is_nan() {
            return r;
        }
        let r = slope * (x - xp[i + 1]) + fp[i + 1];
        if r.is_nan() && fp[i] == fp[i + 1] { fp[i] } else { r }
    }).collect()
}
fn interp(c: &Call) -> Res<Value> {
    let (x, xp, fp) = (arr(c, 0, "x")?, arr(c, 1, "xp")?.to_floats(), arr(c, 2, "fp")?.to_floats());
    if xp.is_empty() || xp.len() != fp.len() {
        return Err(value_error(format!("interp needs as many values as places: {} and {}", fp.len(), xp.len())));
    }
    let left = c.get(3, "left").filter(|v| !v.is_none()).map(|v| v.need_number("left")).transpose()?;
    let right = c.get(4, "right").filter(|v| !v.is_none()).map(|v| v.need_number("right")).transpose()?;
    if let Some(p) = c.get(5, "period").filter(|v| !v.is_none()) {
        let p = p.need_number("period")?;
        let at: Vec<f64> = xp.iter().map(|v| np::py_mod(*v, p)).collect();
        let order = np::argsort(&at);
        let mut xs: Vec<f64> = order.iter().map(|i| at[*i]).collect();
        let mut fs: Vec<f64> = order.iter().map(|i| fp[*i]).collect();
        let (x0, x1, f0, f1) = (xs[0], xs[xs.len() - 1], fs[0], fs[fs.len() - 1]);
        xs.insert(0, x1 - p);
        xs.push(x0 + p);
        fs.insert(0, f1);
        fs.push(f0);
        let q: Vec<f64> = x.to_floats().iter().map(|v| np::py_mod(*v, p)).collect();
        return Ok(Array::floats(between(&q, &xs, &fs, fs[0], fs[fs.len() - 1]), x.shape()).value());
    }
    let v = between(&x.to_floats(), &xp, &fp, left.unwrap_or(fp[0]), right.unwrap_or(fp[fp.len() - 1]));
    Ok(Array::floats(v, x.shape()).value())
}
fn cross(c: &Call) -> Res<Value> {
    let (a, b) = (arr(c, 0, "a")?, arr(c, 1, "b")?);
    if let (Some(([a, b, c, _], 3)), Some(([x, y, z, _], 3))) = (a.point(), b.point()) {
        return Ok(Array::few(&[b * z - c * y, c * x - a * z, a * y - b * x], &[3]).into());
    }
    let wide = |a: &Array| a.shape().last().copied().unwrap_or(0);
    let (na, nb) = (wide(&a), wide(&b));
    if !matches!((na, nb), (2 | 3, 2 | 3)) {
        return Err(value_error(format!("cross is of points of 2 or 3 numbers, not of {} and {}", said(a.shape()), said(b.shape()))));
    }
    let lead = meet(&a.shape()[..a.rank() - 1], &b.shape()[..b.rank() - 1])?;
    let ints = a.kind() != Kind::Float && b.kind() != Kind::Float;
    let whole = |a: &Array, n: usize| -> Res<Vec<f64>> {
        let mut s = lead.to_vec();
        s.push(n);
        Ok(a.spread(&s)?.to_floats())
    };
    let (x, y) = (whole(&a, na)?, whole(&b, nb)?);
    let rows = x.chunks_exact(na).zip(y.chunks_exact(nb));
    let out = if (na, nb) == (2, 2) {
        Array::floats(rows.map(|(a, b)| a[0] * b[1] - a[1] * b[0]).collect(), &lead)
    } else {
        let z = |v: &[f64]| v.get(2).copied().unwrap_or(0.0);
        let v = rows.flat_map(|(a, b)| [a[1] * z(b) - z(a) * b[1], z(a) * b[0] - a[0] * z(b), a[0] * b[1] - a[1] * b[0]]).collect();
        let mut s = lead.to_vec();
        s.push(3);
        Array::floats(v, &s)
    };
    Ok(if ints { out.cast(Kind::Int) } else { out }.value())
}
fn diff(c: &Call) -> Res<Value> {
    let a = arr(c, 0, "a")?;
    let axis = a.axis(whole(c, 2, "axis", -1)?)?;
    let mut parts = Vec::new();
    for (name, first) in [("prepend", true), ("append", false)] {
        if let Some(v) = opt(c, name) {
            let v = Array::of(v)?;
            let v = if v.rank() == a.rank() { v } else {
                let mut s = a.shape().to_vec();
                s[axis] = 1;
                Rc::new(v.spread(&s)?)
            };
            parts.push((first, v));
        }
    }
    let mut all: Vec<Rc<Array>> = parts.iter().filter(|p| p.0).map(|p| p.1.clone()).collect();
    all.push(a.clone());
    all.extend(parts.iter().filter(|p| !p.0).map(|p| p.1.clone()));
    let mut out = if all.len() > 1 { join(&all, axis as i64)? } else { (*a).clone() };
    for _ in 0..whole(c, 1, "n", 1)? {
        let kind = out.kind();
        let d = along(&out, axis, |v| v.windows(2).map(|w| w[1] - w[0]).collect::<Vec<f64>>());
        out = if kind == Kind::Float { d } else { d.cast(Kind::Int) };
    }
    Ok(out.into())
}
fn gradient(c: &Call) -> Res<Value> {
    let a = arr(c, 0, "f")?;
    let over = axes(opt(c, "axis"), a.rank())?.unwrap_or_else(|| (0..a.rank()).collect());
    let mut out = Vec::new();
    for (k, axis) in over.iter().enumerate() {
        if a.shape()[*axis] < 2 {
            return Err(value_error("gradient needs two points or more along its axis"));
        }
        let by = c.args.get(if c.args.len() == 2 { 1 } else { k + 1 });
        let at = by.map(Array::of).transpose()?;
        out.push(match at {
            Some(x) if x.rank() == 1 => {
                let x = x.to_floats();
                if x.len() != a.shape()[*axis] {
                    return Err(value_error("gradient needs a place for every value"));
                }
                along(&a, *axis, |v| np::gradient_at(v, &x))
            }
            h => {
                let h = h.map_or(1.0, |h| h.to_floats()[0]);
                along(&a, *axis, |v| np::gradient(v, h))
            }
        }.into());
    }
    Ok(if out.len() == 1 { out.remove(0) } else { out.into() })
}
fn unique(c: &Call) -> Res<Value> {
    let a = arr(c, 0, "ar")?;
    let want = [opt(c, "return_index"), opt(c, "return_inverse"), opt(c, "return_counts")];
    let want = want.map(|v| v.is_some_and(|v| v.truthy().unwrap_or(false)));
    let rows = opt(c, "axis").is_some() && a.rank() > 1;
    if rows && a.axis(whole(c, usize::MAX, "axis", 0)?)? != 0 {
        return Err(value_error("unique goes along axis 0 only here"));
    }
    let v = a.to_floats();
    let wide = if rows { a.size() / a.shape()[0].max(1) } else { 1 };
    let n = v.len() / wide.max(1);
    let row = |i: usize| &v[i * wide..(i + 1) * wide];
    let cmp = |a: usize, b: usize| row(a).iter().zip(row(b)).map(|(a, b)| np::order(*a, *b)).find(|o| o.is_ne()).unwrap_or(Ordering::Equal);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| cmp(*a, *b));
    let (mut first, mut counts, mut inverse) = (Vec::new(), Vec::new(), vec![0i64; n]);
    for (k, i) in order.iter().enumerate() {
        if k == 0 || cmp(order[k - 1], *i).is_ne() {
            first.push(*i as i64);
            counts.push(0i64);
        }
        *counts.last_mut().expect("pushed above") += 1;
        inverse[*i] = first.len() as i64 - 1;
    }
    let values = if rows { taken(&a, 0, &first)? } else { taken(&a.reshaped(&[-1])?, 0, &first)? };
    let ints = |v: Vec<i64>| { let n = v.len(); Value::from(Array::ints(v, &[n])) };
    let mut out = vec![Value::from(values)];
    if want[0] {
        out.push(ints(first));
    }
    if want[1] {
        out.push(ints(inverse));
    }
    if want[2] {
        out.push(ints(counts));
    }
    Ok(if out.len() == 1 { out.remove(0) } else { Value::tuple(out) })
}
/// `np.searchsorted` and the method.
pub fn searchsorted(a: &Array, c: &Call, at: usize) -> Res<Value> {
    let v = arr(c, at, "v")?;
    let right = match c.get(at + 1, "side") {
        None => false,
        Some(s) => match s.need_str("side")? { "left" => false, "right" => true, _ => return Err(value_error("side is left or right")) },
    };
    Ok(Array::ints(places(&a.to_floats(), &v.to_floats(), right), v.shape()).value())
}
/// Where each key belongs in `a`. Numpy's own search, which begins a key where the one before ended: in an array that does
/// not rise the place depends on that.
fn places(a: &[f64], keys: &[f64], right: bool) -> Vec<i64> {
    // nan comes last
    let before = |x: f64, k: f64| if right { x <= k || k.is_nan() } else { x < k || k.is_nan() && !x.is_nan() };
    let (mut lo, mut hi) = (0, a.len());
    let mut last = keys.first().copied().unwrap_or(0.0);
    keys.iter().map(|&k| {
        if before(last, k) {
            hi = a.len();
        } else {
            lo = 0;
            hi = (hi + 1).min(a.len());
        }
        last = k;
        while lo < hi {
            let m = lo + (hi - lo) / 2;
            if before(a[m], k) { lo = m + 1 } else { hi = m }
        }
        lo as i64
    }).collect()
}
fn digitize(c: &Call) -> Res<Value> {
    let (x, mut bins, right) = (arr(c, 0, "x")?, arr(c, 1, "bins")?.to_floats(), flag(c, 2, "right", false)?);
    // the first two that differ say which way they go; all the same: up
    let first = bins.windows(2).position(|w| w[0] != w[1]).unwrap_or(0);
    let mut steps = bins[first.min(bins.len())..].windows(2);
    let falls = steps.next().is_some_and(|w| !(w[0] < w[1]) && w[0] != w[1]);
    if steps.any(|w| if falls { w[0] < w[1] } else { w[0] > w[1] }) {
        return Err(value_error("bins must be monotonically increasing or decreasing"));
    }
    if falls {
        bins.reverse();
    }
    let mut out = places(&bins, &x.to_floats(), !right);
    if falls {
        out.iter_mut().for_each(|i| *i = bins.len() as i64 - *i);
    }
    Ok(Array::ints(out, x.shape()).value())
}
fn roll(c: &Call) -> Res<Value> {
    let a = arr(c, 0, "a")?;
    let (by, over) = (c.need(1, "shift")?, c.get(2, "axis").filter(|v| !v.is_none()));
    let Some(over) = over else {
        let flat = Rc::new(a.reshaped(&[-1])?);
        let r = rolled(&flat, by.need_whole("shift")?, 0)?;
        return Ok(r.reshaped(&a.shape().iter().map(|n| *n as i64).collect::<Vec<_>>())?.into());
    };
    let (by, over) = match (by, over) {
        (Value::Tuple(b), Value::Tuple(o)) => (b.to_vec(), o.to_vec()),
        (b, Value::Tuple(o)) => (vec![b.clone(); o.len()], o.to_vec()),
        (b, o) => (vec![b.clone()], vec![o.clone()]),
    };
    let mut out = (*a).clone();
    for (b, o) in by.iter().zip(&over) {
        let axis = a.axis(o.need_whole("axis")?)?;
        out = rolled(&out, b.need_whole("shift")?, axis)?;
    }
    Ok(out.into())
}
fn rolled(a: &Array, by: i64, axis: usize) -> Res<Array> {
    let n = a.shape()[axis] as i64;
    if n == 0 {
        return Ok(a.copy());
    }
    let k = by.rem_euclid(n);
    let part = |from: i64, len: i64| {
        let mut s = a.shape().to_vec();
        s[axis] = len as usize;
        Rc::new(a.view((a.start() as isize + from as isize * a.steps()[axis]) as usize, &s, a.steps()))
    };
    join(&[part(n - k, k), part(0, n - k)], axis as i64)
}
/// Its axes named turned round; all without one.
fn flip(a: &Array, over: Option<Vec<usize>>) -> Array {
    let over = over.unwrap_or_else(|| (0..a.rank()).collect());
    let mut steps = a.steps().to_vec();
    let mut from = a.start() as isize;
    for i in over {
        if a.shape()[i] > 0 {
            from += steps[i] * (a.shape()[i] as isize - 1);
        }
        steps[i] = -steps[i];
    }
    a.view(from as usize, a.shape(), &steps)
}
/// `np.repeat` and the method.
pub fn repeat(a: &Rc<Array>, c: &Call, at: usize) -> Res<Value> {
    let (b, axis) = one_axis(c, at + 1, a, None)?;
    let times = arr(c, at, "repeats")?.to_ints();
    let n = b.shape()[axis];
    if times.len() != 1 && times.len() != n || times.iter().any(|t| *t < 0) {
        return Err(value_error(format!("repeat needs one count or {n}, not {}", times.len())));
    }
    let total = if times.len() == 1 { times[0] as usize * n } else { times.iter().sum::<i64>() as usize };
    room(&[total, b.size() / n.max(1)])?;
    let at: Vec<i64> = (0..n).flat_map(|i| std::iter::repeat_n(i as i64, times[if times.len() == 1 { 0 } else { i }] as usize)).collect();
    Ok(taken(&b, axis, &at)?.into())
}
fn tile(c: &Call) -> Res<Value> {
    let a = arr(c, 0, "A")?;
    let reps = shape_of(c.need(1, "reps")?)?;
    let mut a = at_least(&a, reps.len().max(1))?;
    let lead = a.rank() - reps.len();
    room(&(0..a.rank()).map(|i| a.shape()[i] * if i >= lead { reps[i - lead] } else { 1 }).collect::<Vec<_>>())?;
    for (i, r) in reps.iter().enumerate() {
        if *r == 0 {
            let mut s = a.shape().to_vec();
            s[lead + i] = 0;
            return Ok(Array::floats(vec![], &s).cast(a.kind()).into());
        }
        if *r > 1 {
            a = Rc::new(join(&vec![a.clone(); *r], (lead + i) as i64)?);
        }
    }
    Ok(a.copy().into())
}
fn pad(c: &Call) -> Res<Value> {
    let a = arr(c, 0, "array")?;
    let w = c.need(1, "pad_width")?;
    let w = Array::of(w)?.spread(&[a.rank(), 2])?.to_ints();
    let mode = c.get(2, "mode").map_or(Ok("constant"), |v| v.need_str("mode"))?;
    let fill = opt(c, "constant_values").map_or(Ok(0.0), |v| v.need_number("constant_values"))?;
    let mut out = (*a).clone();
    for axis in 0..a.rank() {
        let (lo, hi) = (w[axis * 2], w[axis * 2 + 1]);
        let n = a.shape()[axis] as i64;
        if lo < 0 || hi < 0 || (n == 0 && mode != "constant") {
            return Err(value_error("pad widths are 0 or more"));
        }
        if lo + hi == 0 {
            continue;
        }
        if mode == "constant" {
            let edge = |k: i64| -> Res<Rc<Array>> {
                let mut s = out.shape().to_vec();
                s[axis] = k as usize;
                let n = room(&s)?;
                Ok(Rc::new(Array::floats(vec![fill; n], &s).cast_kind(a.kind())))
            };
            out = join(&[edge(lo)?, Rc::new(out.clone()), edge(hi)?], axis as i64)?;
            continue;
        }
        let at: Vec<i64> = (-lo..n + hi).map(|i| match mode {
            "edge" => Ok(i.clamp(0, n - 1)),
            "wrap" => Ok(i.rem_euclid(n)),
            "reflect" => {
                let m = (2 * (n - 1)).max(1);
                let k = i.rem_euclid(m);
                Ok(if n == 1 { 0 } else { k.min(m - k) })
            }
            "symmetric" => {
                let k = i.rem_euclid(2 * n);
                Ok(k.min(2 * n - 1 - k))
            }
            m => Err(value_error(format!("pad knows constant, edge, wrap, reflect and symmetric, not {m}"))),
        }).collect::<Res<_>>()?;
        out = taken(&out, axis, &at)?;
    }
    Ok(out.copy().into())
}
fn percentile(c: &Call, of: f64) -> Res<Value> {
    let a = arr(c, 0, "a")?;
    let q = arr(c, 1, "q")?;
    let over = axes(c.get(2, "axis"), a.rank())?;
    if a.size() == 0 {
        return Err(value_error("a percentile of nothing"));
    }
    let all = q.to_floats().iter().map(|q| Array::of(&reduce(&a, &over, false, |v: &[f64]| np::percentile(v, q * of)))).collect::<Res<Vec<_>>>()?;
    Ok(if q.rank() == 0 { (*all[0]).clone().value() } else { Array::stack(&all)?.into() })
}
fn average(c: &Call) -> Res<Value> {
    let a = arr(c, 0, "a")?;
    let Some(w) = opt(c, "weights") else { return reduction("mean", &a, c, 1) };
    let over = axes(c.get(1, "axis"), a.rank())?;
    let mut w = (*Array::of(w)?).clone();
    if w.rank() < a.rank() {
        let axis = over.as_ref().map_or(0, |o| o[0]);
        let mut s = vec![1i64; a.rank()];
        s[axis] = -1;
        w = w.reshaped(&s)?;
    }
    let w = w.spread(a.shape())?;
    let (up, down) = (total(&zip(&a, &w, |a: f64, b: f64| a * b)?, &over, false), total(&w.cast_kind(Kind::Float), &over, false));
    ops::arrays(Bin::Div, &*Array::of(&up)?, &*Array::of(&down)?).map(Array::value)
}
fn bincount(c: &Call) -> Res<Value> {
    let at = arr(c, 0, "x")?.to_ints();
    if at.iter().any(|i| *i < 0) {
        return Err(value_error("bincount counts numbers of 0 or more"));
    }
    let n = at.iter().max().map_or(0, |m| *m as usize + 1).max(whole(c, 2, "minlength", 0)?.max(0) as usize);
    room(&[n])?;
    match c.get(1, "weights").filter(|v| !v.is_none()) {
        None => {
            let mut out = vec![0i64; n];
            at.iter().for_each(|i| out[*i as usize] += 1);
            Ok(Array::ints(out, &[n]).into())
        }
        Some(w) => {
            let w = w.numbers("weights")?;
            if w.len() != at.len() {
                return Err(value_error("bincount needs a weight for every number"));
            }
            let mut out = vec![0.0; n];
            at.iter().zip(w).for_each(|(i, w)| out[*i as usize] += w);
            Ok(Array::floats(out, &[n]).into())
        }
    }
}
fn sizes(c: &Call, i: usize, name: &str, a: &Array) -> Res<Vec<i64>> {
    // np.split(a, 3) or np.split(a, [2, 5])
    let n = a.shape()[a.axis(whole(c, 2, "axis", 0)?)?] as i64;
    match c.need(i, name)? {
        Value::Int(k) if *k > 0 => Ok((1..*k).map(|j| { let (q, r) = (n / k, n % k); j * q + j.min(r) }).collect()),
        v => Ok(v.numbers(name)?.iter().map(|x| *x as i64).collect()),
    }
}
fn split(c: &Call) -> Res<Value> {
    let a = arr(c, 0, "ary")?;
    let axis = a.axis(whole(c, 2, "axis", 0)?)?;
    let n = a.shape()[axis] as i64;
    let mut cuts = sizes(c, 1, "indices_or_sections", &a)?;
    cuts.push(n);
    let mut from = 0;
    Ok(cuts.into_iter().map(|to| {
        let to = to.clamp(from, n);
        let mut s = a.shape().to_vec();
        s[axis] = (to - from) as usize;
        let v = a.view((a.start() as isize + from as isize * a.steps()[axis]) as usize, &s, a.steps());
        from = to;
        v.into()
    }).collect::<Vec<Value>>().into())
}
fn near(a: &Array, b: &Array, c: &Call, at: usize) -> Res<Array> {
    let (r, t) = (c.number(at, "rtol", 1e-5)?, c.number(at + 1, "atol", 1e-8)?);
    zip(a, b, move |a: f64, b: f64| a == b || (a - b).abs() <= t + r * b.abs())
}
fn moved(c: &Call) -> Res<Value> {
    let a = arr(c, 0, "a")?;
    let list = |v: &Value| -> Res<Vec<usize>> { axes(Some(v), a.rank()).map(Option::unwrap_or_default) };
    let (from, to) = (list(c.need(1, "source")?)?, list(c.need(2, "destination")?)?);
    let mut order: Vec<usize> = (0..a.rank()).filter(|i| !from.contains(i)).collect();
    let mut pairs: Vec<(usize, usize)> = to.into_iter().zip(from).collect();
    pairs.sort_unstable();
    pairs.into_iter().for_each(|(t, f)| order.insert(t.min(order.len()), f));
    Ok(a.turned(&order).into())
}
/// `np.transpose` and `a.transpose`: `order` empty turns all round.
pub fn transpose(a: &Array, order: Option<&Value>) -> Res<Value> {
    let order = match order.filter(|v| !v.is_none()) {
        None => (0..a.rank()).rev().collect::<Vec<_>>(),
        Some(v) => v.numbers("axes")?.iter().map(|i| a.axis(*i as i64)).collect::<Res<_>>()?,
    };
    let mut seen = order.clone();
    seen.sort_unstable();
    if seen != (0..a.rank()).collect::<Vec<_>>() {
        return Err(value_error("every axis is named once"));
    }
    Ok(a.turned(&order).into())
}
pub fn squeeze(a: &Array, axis: Option<&Value>) -> Res<Value> {
    let over = axes(axis, a.rank())?;
    let stay: Vec<usize> = (0..a.rank()).filter(|i| match &over { Some(o) => !o.contains(i), None => a.shape()[*i] != 1 }).collect();
    if over.is_some_and(|o| o.iter().any(|i| a.shape()[*i] != 1)) {
        return Err(value_error("only an axis of one goes away"));
    }
    Ok(a.turned(&stay).value())
}
fn expand(c: &Call) -> Res<Value> {
    let a = arr(c, 0, "a")?;
    let over = axes(Some(c.need(1, "axis")?), a.rank() + 1)?.unwrap_or_default();
    let mut shape: Vec<i64> = a.shape().iter().map(|n| *n as i64).collect();
    over.iter().for_each(|i| shape.insert(*i, 1));
    Ok(a.reshaped(&shape)?.into())
}
fn lexsort(vm: &mut Vm, host: &mut dyn Host, c: &Call) -> Res<Value> {
    let keys: Vec<Vec<f64>> = many(vm, host, c.need(0, "keys")?)?.iter().map(|k| k.to_floats()).collect();
    let n = keys.first().map_or(0, Vec::len);
    let mut order: Vec<i64> = (0..n as i64).collect();
    order.sort_by(|a, b| keys.iter().rev().map(|k| np::order(k[*a as usize], k[*b as usize])).find(|o| o.is_ne()).unwrap_or(Ordering::Equal));
    Ok(Array::ints(order, &[n]).into())
}
fn histogram(c: &Call) -> Res<Value> {
    let v = arr(c, 0, "a")?.to_floats();
    let edges = match c.get(1, "bins") {
        Some(Value::Array(_) | Value::List(_) | Value::Tuple(_)) => c.need(1, "bins")?.numbers("bins")?,
        b => {
            let n = b.map_or(Ok(10), |v| v.need_whole("bins"))?.max(1) as usize;
            let [lo, hi] = match c.get(2, "range").filter(|v| !v.is_none()) {
                Some(r) => r.point("range")?,
                None if v.is_empty() => [0.0, 1.0],
                None => [least::<false>(&v), least::<true>(&v)],
            };
            np::linspace(lo, if hi == lo { lo + 1.0 } else { hi }, n + 1)
        }
    };
    let n = edges.len().saturating_sub(1);
    let mut out = vec![0i64; n];
    for x in v {
        if n > 0 && x >= edges[0] && x <= edges[n] {
            out[(np::searchsorted_right(&edges, x) - 1).min(n - 1)] += 1;
        }
    }
    Ok(Value::tuple(vec![Array::ints(out, &[n]).into(), Array::floats(edges, &[n + 1]).into()]))
}
fn sets(c: &Call, keep: fn(bool, bool) -> bool) -> Res<Value> {
    let (a, b) = (arr(c, 0, "ar1")?, arr(c, 1, "ar2")?);
    let (x, y) = (np::unique(&a.to_floats()), np::unique(&b.to_floats()));
    let all = np::unique(&[&x[..], &y[..]].concat());
    let has = |v: &[f64], k: f64| v.binary_search_by(|x| np::order(*x, k)).is_ok();
    let out: Vec<f64> = all.into_iter().filter(|k| keep(has(&x, *k), has(&y, *k))).collect();
    let n = out.len();
    Ok(Array::floats(out, &[n]).cast_kind(a.kind().max(b.kind())).into())
}
fn triangle(c: &Call, upper: bool) -> Res<Value> {
    let a = arr(c, 0, "m")?;
    let k = whole(c, 1, "k", 0)?;
    let &[n, m] = a.shape() else { return Err(value_error("a table of rows and columns is wanted")) };
    let v = a.to_floats();
    let out = (0..n * m).map(|i| { let d = (i % m) as i64 - (i / m) as i64; if (upper && d >= k) || (!upper && d <= k) { v[i] } else { 0.0 } }).collect();
    Ok(like(&a, Array::floats(out, &[n, m])).into())
}
fn triangle_places(c: &Call, upper: bool) -> Res<Value> {
    let n = c.need(0, "n")?.need_whole("n")?;
    let k = whole(c, 1, "k", 0)?;
    room(&[n.max(0) as usize; 2])?;
    let at: Vec<(i64, i64)> = (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).filter(|(i, j)| if upper { j - i >= k } else { j - i <= k }).collect();
    Ok(Value::tuple(vec![Array::ints(at.iter().map(|p| p.0).collect(), &[at.len()]).into(), Array::ints(at.iter().map(|p| p.1).collect(), &[at.len()]).into()]))
}
fn diag(c: &Call) -> Res<Value> {
    let a = arr(c, 0, "v")?;
    let k = whole(c, 1, "k", 0)?;
    if a.rank() == 1 {
        let n = a.size() + k.unsigned_abs() as usize;
        room(&[n, n])?;
        let mut out = vec![0.0; n * n];
        for (i, v) in a.to_floats().into_iter().enumerate() {
            out[(i + (-k).max(0) as usize) * n + i + k.max(0) as usize] = v;
        }
        return Ok(like(&a, Array::floats(out, &[n, n])).into());
    }
    diagonal(&a, k).map(Value::from)
}
/// The numbers of a table whose column is their row plus k.
pub fn diagonal(a: &Array, k: i64) -> Res<Array> {
    if a.rank() < 2 {
        return Err(value_error("a table of rows and columns is wanted"));
    }
    let (n, m) = (a.shape()[0] as i64, a.shape()[1] as i64);
    let (i, j) = ((-k).max(0), k.max(0));
    let len = (n - i).min(m - j).max(0) as usize;
    let from = a.start() as isize + if len > 0 { i as isize * a.steps()[0] + j as isize * a.steps()[1] } else { 0 };
    let mut shape = a.shape()[2..].to_vec();
    let mut steps = a.steps()[2..].to_vec();
    shape.push(len);
    steps.push(a.steps()[0] + a.steps()[1]);
    Ok(a.view(from as usize, &shape, &steps))
}
fn random(c: &Call) -> Res<Value> {
    let Some(seed) = c.get(0, "seed").filter(|v| !v.is_none()) else {
        return Err(type_error("a random stream has a seed, so a shape is the same every time: np.random.default_rng(7)"));
    };
    let bad = || value_error("a seed is a whole number of 0 or more, or a list of them");
    Ok(match seed {
        Value::List(_) | Value::Tuple(_) | Value::Array(_) => {
            let v = Array::of(seed)?;
            let v = v.to_ints().into_iter().map(|x| u64::try_from(x).map_err(|_| bad())).collect::<Res<Vec<u64>>>()?;
            Rng::new(&v[..]).into()
        }
        v => Rng::new(u64::try_from(v.whole().ok_or_else(bad)?).map_err(|_| bad())?).into(),
    })
}
fn insert(c: &Call) -> Res<Value> {
    let a = arr(c, 0, "arr")?;
    let v = arr(c, 2, "values")?;
    let (b, axis) = one_axis(c, 3, &a, None)?;
    let n = b.shape()[axis] as i64;
    let at = arr(c, 1, "obj")?;
    let single = at.rank() == 0;
    let mut at: Vec<i64> = at.to_ints().iter().map(|i| if *i < 0 { i + n } else { *i }).collect();
    if at.iter().any(|i| !(0..=n).contains(i)) {
        return fail("IndexError", format!("a place to insert is outside an axis of {n}"));
    }
    let mut s = b.shape().to_vec();
    s[axis] = if single && v.rank() == b.rank() { v.shape()[axis] } else { at.len().max(if v.rank() > 0 && b.rank() == 1 { v.size() } else { 1 }) };
    if at.len() == 1 && s[axis] > 1 {
        at = vec![at[0]; s[axis]];
    }
    let v = Rc::new(v.spread(&s)?);
    let mut order: Vec<usize> = (0..at.len()).collect();
    order.sort_by_key(|i| at[*i]);
    let all = join(&[Rc::new(b.clone()), v], axis as i64)?;
    let mut pick: Vec<i64> = Vec::with_capacity(n as usize + at.len());
    let mut next = order.into_iter().peekable();
    for i in 0..=n {
        while let Some(k) = next.next_if(|k| at[*k] == i) {
            pick.push(n + k as i64);
        }
        if i < n {
            pick.push(i);
        }
    }
    Ok(taken(&all, axis, &pick)?.into())
}
fn delete(c: &Call) -> Res<Value> {
    let a = arr(c, 0, "arr")?;
    let (b, axis) = one_axis(c, 2, &a, None)?;
    let n = b.shape()[axis] as i64;
    let gone = match c.need(1, "obj")? {
        Value::Slice(s) => { let (f, m, st) = super::index::slice(s, n as usize)?; (0..m as i64).map(|i| f + i * st).collect() }
        v => Array::of(v)?.to_ints(),
    };
    let gone: Vec<i64> = gone.iter().map(|i| if *i < 0 { i + n } else { *i }).collect();
    Ok(taken(&b, axis, &(0..n).filter(|i| !gone.contains(i)).collect::<Vec<_>>())?.into())
}

/// Calls another native by its name.
pub fn call(name: &str, vm: &mut Vm, host: &mut dyn Host, c: &Call) -> Res<Value> {
    match named(name) {
        Some(Value::Native(n)) => (n.run)(vm, host, c),
        _ => Err(error("NameError", format!("there is no {name}"))),
    }
}

macro_rules! red { ($($name:literal => $of:literal),*) => { [$(Native::new($name, |_, _, c| reduction($of, &*arr(c, 0, "a")?, c, 1))),*] } }
macro_rules! cast_to { ($name:literal) => { |_, _, c| { let d = dtype(&named($name).expect("in the list"))?; Ok(cast(&*arr(c, 0, "x")?, d).value()) } } }
macro_rules! uf { ($name:literal, $how:literal) => { |vm, host, c| ufunc(vm, host, $name, $how, c) } }
macro_rules! cmp { ($op:ident) => { |_, _, c| ops::compare(Cmp::$op, &Value::Array(arr(c, 0, "x1")?), &Value::Array(arr(c, 1, "x2")?)).map(|v| match v { Value::Array(a) => (*a).clone().value(), v => v }) } }

static REDUCTIONS: [Native; 24] = red! {
    "np.sum" => "sum", "np.mean" => "mean", "np.std" => "std", "np.var" => "var", "np.min" => "min", "np.max" => "max", "np.amin" => "min", "np.amax" => "max",
    "np.prod" => "prod", "np.any" => "any", "np.all" => "all", "np.ptp" => "ptp", "np.argmin" => "argmin", "np.argmax" => "argmax", "np.median" => "median",
    "np.count_nonzero" => "count_nonzero", "np.nanmax" => "nanmax", "np.nanmin" => "nanmin", "np.nansum" => "nansum", "np.nanmean" => "nanmean",
    "np.nanmedian" => "nanmedian", "np.nanargmax" => "nanargmax", "np.nanargmin" => "nanargmin", "np.product" => "prod"
};

static MORE: &[Native] = natives! {
    // making
    "np.array" => |_, _, c| { let a = as_kind(arr(c, 0, "object")?, c, 1)?; Ok(if matches!(c.args.first(), Some(Value::Array(b)) if Rc::ptr_eq(&a, b)) && opt(c, "copy").is_none_or(|v| v.truthy().unwrap_or(true)) { a.copy().into() } else { Value::Array(a) }) },
    "np.asarray" => |_, _, c| Ok(Value::Array(as_kind(arr(c, 0, "a")?, c, 1)?)),
    "np.asanyarray" => |_, _, c| Ok(Value::Array(as_kind(arr(c, 0, "a")?, c, 1)?)),
    "np.ascontiguousarray" => |_, _, c| { let a = as_kind(arr(c, 0, "a")?, c, 1)?; Ok(if a.is_flat() { Value::Array(a) } else { a.copy().into() }) },
    "np.copy" => |_, _, c| Ok(arr(c, 0, "a")?.copy().into()),
    "np.zeros" => |_, _, c| filled(0.0, &shape_of(c.need(0, "shape")?)?, kind_of(c, 1, Kind::Float)?),
    "np.ones" => |_, _, c| filled(1.0, &shape_of(c.need(0, "shape")?)?, kind_of(c, 1, Kind::Float)?),
    "np.empty" => |_, _, c| filled(0.0, &shape_of(c.need(0, "shape")?)?, kind_of(c, 1, Kind::Float)?),
    "np.full" => |_, _, c| full(c),
    "np.zeros_like" => |_, _, c| { let a = arr(c, 0, "a")?; filled(0.0, a.shape(), kind_of(c, 1, a.kind())?) },
    "np.ones_like" => |_, _, c| { let a = arr(c, 0, "a")?; filled(1.0, a.shape(), kind_of(c, 1, a.kind())?) },
    "np.empty_like" => |_, _, c| { let a = arr(c, 0, "a")?; filled(0.0, a.shape(), kind_of(c, 1, a.kind())?) },
    "np.full_like" => |_, _, c| { let (a, v) = (arr(c, 0, "a")?, arr(c, 1, "fill_value")?); let d = kind_of(c, 2, a.kind())?; Ok(cast(&v.spread(a.shape())?, d).into()) },
    "np.eye" => |_, _, c| eye(c),
    "np.identity" => |_, _, c| eye(c),
    "np.arange" => |_, _, c| arange(c),
    "np.linspace" => |_, _, c| linspace(c),
    "np.logspace" => |_, _, c| { let v = linspace(c)?; let b = opt(c, "base").map_or(Ok(10.0), |v| v.need_number("base"))?; Ok(each(&*Array::of(&v)?, |x: f64| f64::powf(b, x)).into()) },
    "np.geomspace" => |_, _, c| {
        let (a, b) = (c.need(0, "start")?.need_number("start")?, c.need(1, "stop")?.need_number("stop")?);
        if a * b <= 0.0 { return Err(value_error("geomspace goes between numbers of one sign, not 0")); }
        let n = whole(c, 2, "num", 50)?.max(0) as usize;
        let mut v: Vec<f64> = np::linspace(a.abs().log10(), b.abs().log10(), n).iter().map(|x| a.signum() * 10f64.powf(*x)).collect();
        if n > 1 { v[0] = a; v[n - 1] = b; }
        Ok(Array::floats(v, &[n]).into())
    },
    "np.meshgrid" => |_, _, c| { let ij = opt(c, "indexing").map_or(Ok("xy"), |v| v.need_str("indexing"))? == "ij"; let p = c.args.iter().map(Array::of).collect::<Res<Vec<_>>>()?; Ok(grid(&p, ij)?.into_iter().map(Value::from).collect::<Vec<_>>()).map(Value::tuple) },
    "np.indices" => |_, _, c| { let p: Vec<Rc<Array>> = shape_of(c.need(0, "dimensions")?)?.iter().map(|n| Rc::new(Array::ints((0..*n as i64).collect(), &[*n]))).collect(); let g: Vec<Rc<Array>> = grid(&p, true)?.into_iter().map(Rc::new).collect(); Array::stack(&g).map(Value::from) },
    "np.r_" => |_, _, _| Err(type_error("np.r_ takes square brackets: np.r_[0, a, 1]")),
    "np.c_" => |_, _, _| Err(type_error("np.c_ takes square brackets: np.c_[x, y]")),
    "np.mgrid" => |_, _, _| Err(type_error("np.mgrid takes square brackets: np.mgrid[0:3, 0:4]")),
    // kinds
    "np.float64" => cast_to!("np.float64"), "np.float32" => cast_to!("np.float32"), "np.int64" => cast_to!("np.int64"), "np.int32" => cast_to!("np.int32"),
    "np.int16" => cast_to!("np.int16"), "np.int8" => cast_to!("np.int8"), "np.uint8" => cast_to!("np.uint8"), "np.uint16" => cast_to!("np.uint16"),
    "np.uint32" => cast_to!("np.uint32"), "np.uint64" => cast_to!("np.uint64"), "np.intp" => cast_to!("np.intp"), "np.bool_" => cast_to!("np.bool_"),
    "np.floating" => |_, _, _| Err(type_error("np.floating is a type to ask for, not to make")),
    "np.integer" => |_, _, _| Err(type_error("np.integer is a type to ask for, not to make")),
    "np.ndarray" => |_, _, _| Err(type_error("np.array makes an array")),
    // joining, shaping
    "np.stack" => |vm, host, c| { let p = many(vm, host, c.need(0, "arrays")?)?; stack(&p, whole(c, 1, "axis", 0)?).map(Value::from) },
    "np.concatenate" => |vm, host, c| { let p = many(vm, host, c.need(0, "arrays")?)?; match c.get(1, "axis") { Some(v) if v.is_none() => { let p = p.iter().map(|a| a.reshaped(&[-1]).map(Rc::new)).collect::<Res<Vec<_>>>()?; join(&p, 0) } v => join(&p, v.map_or(Ok(0), |v| v.need_whole("axis"))?) }.map(Value::from) },
    "np.vstack" => |vm, host, c| { let p = many(vm, host, c.need(0, "tup")?)?.iter().map(|a| at_least(a, 2)).collect::<Res<Vec<_>>>()?; join(&p, 0).map(Value::from) },
    "np.hstack" => |vm, host, c| { let p = many(vm, host, c.need(0, "tup")?)?.iter().map(|a| at_least(a, 1)).collect::<Res<Vec<_>>>()?; let axis = (p.first().is_some_and(|a| a.rank() > 1)) as i64; join(&p, axis).map(Value::from) },
    "np.dstack" => |vm, host, c| { let p = many(vm, host, c.need(0, "tup")?)?.iter().map(|a| { let a = at_least(a, 2)?; if a.rank() == 2 { a.reshaped(&[a.shape()[0] as i64, a.shape()[1] as i64, 1]).map(Rc::new) } else { Ok(a) } }).collect::<Res<Vec<_>>>()?; join(&p, 2).map(Value::from) },
    "np.column_stack" => |vm, host, c| { let p = many(vm, host, c.need(0, "tup")?)?; columns(&p).map(Value::from) },
    "np.append" => |_, _, c| { let (a, b) = (arr(c, 0, "arr")?, arr(c, 1, "values")?); match c.get(2, "axis").filter(|v| !v.is_none()) { None => join(&[Rc::new(a.reshaped(&[-1])?), Rc::new(b.reshaped(&[-1])?)], 0), Some(v) => join(&[a, b], v.need_whole("axis")?) }.map(Value::from) },
    "np.insert" => |_, _, c| insert(c),
    "np.delete" => |_, _, c| delete(c),
    "np.tile" => |_, _, c| tile(c),
    "np.repeat" => |_, _, c| repeat(&arr(c, 0, "a")?, c, 1),
    "np.roll" => |_, _, c| roll(c),
    "np.flip" => |_, _, c| { let a = arr(c, 0, "m")?; let o = axes(c.get(1, "axis"), a.rank())?; Ok(flip(&a, o).into()) },
    "np.flipud" => |_, _, c| { let a = arr(c, 0, "m")?; let k = a.axis(0)?; Ok(flip(&a, Some(vec![k])).into()) },
    "np.fliplr" => |_, _, c| { let a = arr(c, 0, "m")?; let k = a.axis(1)?; Ok(flip(&a, Some(vec![k])).into()) },
    "np.rot90" => |_, _, c| { let a = arr(c, 0, "m")?; a.axis(1)?; let t = |a: &Array| { let mut o: Vec<usize> = (0..a.rank()).collect(); o.swap(0, 1); a.turned(&o) }; Ok(match whole(c, 1, "k", 1)?.rem_euclid(4) { 0 => (*a).clone(), 1 => t(&flip(&a, Some(vec![1]))), 2 => flip(&a, Some(vec![0, 1])), _ => flip(&t(&a), Some(vec![1])) }.into()) },
    "np.split" => |_, _, c| split(c),
    "np.array_split" => |_, _, c| split(c),
    "np.broadcast" => |_, _, c| {
        let mut s: Vec<usize> = Vec::new();
        for v in c.args {
            s = meet(&s, Array::of(v)?.shape())?.to_vec();
        }
        let mut d = super::dict::Dict::default();
        d.set("shape".into(), Value::tuple(s.iter().map(|n| (*n).into()).collect()))?;
        d.set("ndim".into(), s.len().into())?;
        d.set("size".into(), s.iter().product::<usize>().into())?;
        Ok(super::sweep::record(d))
    },
    "np.broadcast_to" => |_, _, c| { let s = shape_of(c.need(1, "shape")?)?; Ok(arr(c, 0, "array")?.spread(&s)?.into()) },
    "np.broadcast_arrays" => |_, _, c| { let p = c.args.iter().map(Array::of).collect::<Res<Vec<_>>>()?; let s = p.iter().try_fold(super::array::Shape::of(&[]), |s, a| meet(&s, a.shape()))?; Ok(p.iter().map(|a| a.spread(&s).map(Value::from)).collect::<Res<Vec<_>>>()?.into()) },
    "np.expand_dims" => |_, _, c| expand(c),
    "np.squeeze" => |_, _, c| squeeze(&*arr(c, 0, "a")?, c.get(1, "axis")),
    "np.atleast_1d" => |_, _, c| at_least(&arr(c, 0, "a")?, 1).map(Value::Array),
    "np.atleast_2d" => |_, _, c| at_least(&arr(c, 0, "a")?, 2).map(Value::Array),
    "np.reshape" => |_, _, c| { let s = c.need(1, "shape")?; let s: Vec<i64> = if let Value::Int(n) = s { vec![*n] } else { s.items()?.iter().map(|v| v.need_whole("a size")).collect::<Res<_>>()? }; Ok(arr(c, 0, "a")?.reshaped(&s)?.into()) },
    "np.ravel" => |_, _, c| Ok(arr(c, 0, "a")?.raveled().into()),
    "np.transpose" => |_, _, c| transpose(&*arr(c, 0, "a")?, c.get(1, "axes")),
    "np.swapaxes" => |_, _, c| { let a = arr(c, 0, "a")?; let mut o: Vec<usize> = (0..a.rank()).collect(); o.swap(a.axis(whole(c, 1, "axis1", 0)?)?, a.axis(whole(c, 2, "axis2", 1)?)?); Ok(a.turned(&o).into()) },
    "np.moveaxis" => |_, _, c| moved(c),
    "np.pad" => |_, _, c| pad(c),
    "np.shape" => |_, _, c| Ok(Value::tuple(arr(c, 0, "a")?.shape().iter().map(|n| (*n).into()).collect())),
    "np.ndim" => |_, _, c| Ok(arr(c, 0, "a")?.rank().into()),
    "np.size" => |_, _, c| { let a = arr(c, 0, "a")?; Ok(match c.get(1, "axis") { Some(v) => a.shape()[a.axis(v.need_whole("axis")?)?], None => a.size() }.into()) },
    "np.isscalar" => |_, _, c| Ok(matches!(c.need(0, "element")?, Value::Int(_) | Value::Float(_) | Value::Bool(_) | Value::Str(_)).into()),
    // choosing, ordering
    "np.where" => |_, _, c| choose(c),
    "np.clip" => |_, _, c| clip(&*arr(c, 0, "a")?, c, 1),
    "np.take" => |_, _, c| { let a = arr(c, 0, "a")?; let i = arr(c, 1, "indices")?; let (b, axis) = one_axis(c, 2, &a, None)?; let mut k = vec![Value::Slice(Rc::new([Value::None, Value::None, Value::None])); axis]; k.push(Value::Array(i)); super::index::array(&Rc::new(b), &Value::tuple(k)) },
    "np.nonzero" => |_, _, c| Ok(Value::tuple(nonzero(&*arr(c, 0, "a")?).into_iter().map(Value::from).collect())),
    "np.argwhere" => |_, _, c| { let p: Vec<Rc<Array>> = nonzero(&*arr(c, 0, "a")?).into_iter().map(Rc::new).collect(); columns(&p).map(Value::from) },
    "np.flatnonzero" => |_, _, c| { let v = arr(c, 0, "a")?.to_bools(); let at: Vec<i64> = (0..v.len()).filter(|i| v[*i]).map(|i| i as i64).collect(); let n = at.len(); Ok(Array::ints(at, &[n]).into()) },
    "np.searchsorted" => |_, _, c| searchsorted(&*arr(c, 0, "a")?, c, 1),
    "np.digitize" => |_, _, c| digitize(c),
    "np.unique" => |_, _, c| unique(c),
    "np.sort" => |_, _, c| sweep("sort", &arr(c, 0, "a")?, c, 1).map(Value::from),
    "np.argsort" => |_, _, c| sweep("argsort", &arr(c, 0, "a")?, c, 1).map(Value::from),
    "np.lexsort" => |vm, host, c| lexsort(vm, host, c),
    "np.isin" => |_, _, c| { let b = np::unique(&arr(c, 1, "test_elements")?.to_floats()); let no = opt(c, "invert").map_or(Ok(false), Value::truthy)?; Ok(each(&*arr(c, 0, "element")?, |x: f64| b.binary_search_by(|k| np::order(*k, x)).is_ok() != no).value()) },
    "np.intersect1d" => |_, _, c| sets(c, |a, b| a && b),
    "np.union1d" => |_, _, c| sets(c, |_, _| true),
    "np.setdiff1d" => |_, _, c| sets(c, |a, b| a && !b),
    "np.unravel_index" => |_, _, c| { let i = arr(c, 0, "indices")?; let s = shape_of(c.need(1, "shape")?)?; let mut step = s.iter().product::<usize>() as i64; Ok(Value::tuple(s.iter().map(|n| { step /= (*n as i64).max(1); let (k, n) = (step.max(1), *n as i64); each(&i, move |i: i64| i / k % n).value() }).collect())) },
    // counting, summing
    "np.cumsum" => |_, _, c| sweep("cumsum", &arr(c, 0, "a")?, c, 1).map(Value::from),
    "np.cumprod" => |_, _, c| sweep("cumprod", &arr(c, 0, "a")?, c, 1).map(Value::from),
    "np.bincount" => |_, _, c| bincount(c),
    "np.histogram" => |_, _, c| histogram(c),
    "np.percentile" => |_, _, c| percentile(c, 1.0),
    "np.quantile" => |_, _, c| percentile(c, 100.0),
    "np.average" => |_, _, c| average(c),
    "np.trace" => |_, _, c| { let d = diagonal(&*arr(c, 0, "a")?, 0)?; reduction("sum", &d, &Call { args: &[], named: &[], at: c.at }, 0) },
    "np.trapezoid" => |_, _, c| { let y = arr(c, 0, "y")?.to_floats(); let x = c.get(1, "x").filter(|v| !v.is_none()).map_or_else(|| Ok((0..y.len()).map(|i| i as f64).collect()), |v| v.numbers("x"))?; if x.len() != y.len() { return Err(value_error("as many places as values are wanted")); } Ok(np::trapezoid(&y, &x).into()) },
    "np.trapz" => |vm, host, c| call("np.trapezoid", vm, host, c),
    "np.diff" => |_, _, c| diff(c),
    "np.gradient" => |_, _, c| gradient(c),
    "np.interp" => |_, _, c| interp(c),
    "np.convolve" => |_, _, c| { let (a, v) = (arr(c, 0, "a")?.to_floats(), arr(c, 1, "v")?.to_floats()); if a.is_empty() || v.is_empty() { return Err(value_error("convolve needs numbers on both sides")); } let m = match c.get(2, "mode").map_or(Ok("full"), |v| v.need_str("mode"))? { "full" => np::Mode::Full, "same" => np::Mode::Same, "valid" => np::Mode::Valid, m => return Err(value_error(format!("convolve's mode is full, same or valid, not {m}"))) }; let r = np::convolve(&a, &v, m); let n = r.len(); Ok(Array::floats(r, &[n]).into()) },
    "np.round" => |_, _, c| Ok(rounded(&*arr(c, 0, "a")?, whole(c, 1, "decimals", 0)? as i32).value()),
    "np.around" => |_, _, c| Ok(rounded(&*arr(c, 0, "a")?, whole(c, 1, "decimals", 0)? as i32).value()),
    "np.nan_to_num" => |_, _, c| { let n = opt(c, "nan").map_or(Ok(0.0), |v| v.need_number("nan"))?; Ok(each(&*arr(c, 0, "x")?, |v: f64| if v.is_nan() { n } else { v.clamp(f64::MIN, f64::MAX) }).value()) },
    "np.array_equal" => |_, _, c| { let (a, b) = (arr(c, 0, "a1")?, arr(c, 1, "a2")?); Ok(a.same(&b).into()) },
    "np.isclose" => |_, _, c| near(&*arr(c, 0, "a")?, &*arr(c, 1, "b")?, c, 2).map(Array::value),
    "np.allclose" => |_, _, c| Ok((!near(&*arr(c, 0, "a")?, &*arr(c, 1, "b")?, c, 2)?.to_bools().contains(&false)).into()),
    "np.triu" => |_, _, c| triangle(c, true), "np.tril" => |_, _, c| triangle(c, false),
    "np.triu_indices" => |_, _, c| triangle_places(c, true), "np.tril_indices" => |_, _, c| triangle_places(c, false),
    "np.diag" => |_, _, c| diag(c),
    "np.hanning" => |_, _, c| { let n = whole(c, 0, "M", 1)?.max(0) as usize; room(&[n])?; Ok(Array::floats((0..n).map(|i| if n == 1 { 1.0 } else { 0.5 + 0.5 * (std::f64::consts::PI * (2.0 * i as f64 + 1.0 - n as f64) / (n as f64 - 1.0)).cos() }).collect(), &[n]).into()) },
    // products
    "np.dot" => |_, _, c| linalg::dot(&*arr(c, 0, "a")?, &*arr(c, 1, "b")?).map(Array::value),
    "np.vdot" => |_, _, c| linalg::dot(&arr(c, 0, "a")?.reshaped(&[-1])?, &arr(c, 1, "b")?.reshaped(&[-1])?).map(Array::value),
    "np.inner" => |_, _, c| linalg::dot(&*arr(c, 0, "a")?, &{ let b = arr(c, 1, "b")?; if b.rank() > 1 { let mut o: Vec<usize> = (0..b.rank()).collect(); o.swap(b.rank() - 1, b.rank() - 2); b.turned(&o) } else { (*b).clone() } }).map(Array::value),
    "np.matmul" => |_, _, c| linalg::product(&*arr(c, 0, "a")?, &*arr(c, 1, "b")?).map(Array::value),
    "np.outer" => |_, _, c| { let (a, b) = (arr(c, 0, "a")?.reshaped(&[-1, 1])?, arr(c, 1, "b")?.reshaped(&[1, -1])?); ops::arrays(Bin::Mul, &a, &b).map(Value::from) },
    "np.cross" => |_, _, c| cross(c),
    "np.einsum" => |_, _, c| { let v = c.args.iter().skip(1).map(Array::of).collect::<Res<Vec<_>>>()?; linalg::einsum(c.need(0, "subscripts")?.need_str("subscripts")?, &v).map(Array::value) },
    "np.linalg.norm" => |_, _, c| { let a = arr(c, 0, "x")?; if let (Some((v, n)), true) = (a.point(), c.args.len() == 1 && c.named.is_empty()) { return Ok((v[..n].iter().fold(-0.0, |s, v| s + v * v) + 0.0).sqrt().into()); } let over = axes(c.get(2, "axis"), a.rank())?; if c.get(1, "ord").is_some_and(|v| !v.is_none() && v.number() != Some(2.0)) { return Err(value_error("the norm here is the length: no other ord")); } let keep = flag(c, 3, "keepdims", false)?; let s = total(&each(&a, |v: f64| v * v), &over, keep); Ok(each(&*Array::of(&s)?, |v: f64| v.sqrt()).value()) },
    "np.linalg.inv" => |_, _, c| linalg::inverse(&*arr(c, 0, "a")?).map(Value::from),
    "np.linalg.det" => |_, _, c| linalg::determinant(&*arr(c, 0, "a")?).map(Array::value),
    "np.linalg.solve" => |_, _, c| linalg::solve(&*arr(c, 0, "a")?, &*arr(c, 1, "b")?).map(Value::from),
    "np.linalg.svd" => |_, _, c| linalg::svd(&*arr(c, 0, "a")?, flag(c, 1, "full_matrices", true)?).map(|[u, s, v]| Value::tuple(vec![u.into(), s.into(), v.into()])),
    "np.linalg.eigh" => |_, _, c| linalg::eigh(&*arr(c, 0, "a")?).map(|[w, v]| Value::tuple(vec![w.into(), v.into()])),
    "np.linalg.matrix_rank" => |_, _, c| {
        let a = arr(c, 0, "A")?;
        let [_, s, _] = linalg::svd(&a, false)?;
        let s = s.to_floats();
        let most = s.iter().fold(0.0, |a: f64, b| a.max(*b));
        let tol = opt(c, "tol").or(c.args.get(1)).map_or(Ok(most * *a.shape().iter().max().unwrap_or(&0) as f64 * f64::EPSILON), |v| v.need_number("tol"))?;
        Ok(s.iter().filter(|s| **s > tol).count().into())
    },
    "np.linalg.pinv" => |_, _, c| linalg::pseudo(&*arr(c, 0, "a")?).map(Value::from),
    "np.linalg.lstsq" => |_, _, c| linalg::least_squares(&*arr(c, 0, "a")?, &*arr(c, 1, "b")?).map(|v| Value::tuple(v.into_iter().map(Value::from).collect())),
    "np.polyfit" => |_, _, c| polyfit(c),
    "np.polyval" => |_, _, c| {
        let (p, x) = (arr(c, 0, "p")?.to_floats(), arr(c, 1, "x")?);
        Ok(each(&x, |x: f64| p.iter().fold(0.0, |y, p| y * x + p)).value())
    },
    // two arrays
    "np.maximum" => |_, _, c| extreme(c, "maximum"), "np.minimum" => |_, _, c| extreme(c, "minimum"),
    "np.fmax" => |_, _, c| plain(c, f64::max), "np.fmin" => |_, _, c| plain(c, f64::min),
    "np.add" => |_, _, c| operator(c, Bin::Add), "np.subtract" => |_, _, c| operator(c, Bin::Sub), "np.multiply" => |_, _, c| operator(c, Bin::Mul),
    "np.divide" => |_, _, c| operator(c, Bin::Div), "np.true_divide" => |_, _, c| operator(c, Bin::Div), "np.floor_divide" => |_, _, c| operator(c, Bin::Floor),
    "np.power" => |_, _, c| operator(c, Bin::Pow), "np.mod" => |_, _, c| operator(c, Bin::Mod), "np.remainder" => |_, _, c| operator(c, Bin::Mod),
    "np.bitwise_and" => |_, _, c| operator(c, Bin::And), "np.bitwise_or" => |_, _, c| operator(c, Bin::Or), "np.bitwise_xor" => |_, _, c| operator(c, Bin::Xor),
    "np.fmod" => |_, _, c| plain(c, |a, b| a % b), "np.arctan2" => |_, _, c| plain(c, f64::atan2), "np.hypot" => |_, _, c| plain(c, f64::hypot),
    "np.copysign" => |_, _, c| plain(c, f64::copysign),
    "np.logical_and" => |_, _, c| logic(c, |a, b| a && b), "np.logical_or" => |_, _, c| logic(c, |a, b| a || b), "np.logical_xor" => |_, _, c| logic(c, |a, b| a != b),
    "np.equal" => cmp!(Eq), "np.not_equal" => cmp!(Ne), "np.less" => cmp!(Lt), "np.less_equal" => cmp!(Le), "np.greater" => cmp!(Gt), "np.greater_equal" => cmp!(Ge),
    "np.gcd" => |_, _, c| zip(&*arr(c, 0, "x1")?, &*arr(c, 1, "x2")?, gcd).map(Array::value), "np.gcd.reduce" => uf!("gcd", "reduce"),
    "np.add.at" => uf!("add", "at"), "np.subtract.at" => uf!("subtract", "at"), "np.maximum.at" => uf!("maximum", "at"), "np.minimum.at" => uf!("minimum", "at"),
    "np.multiply.at" => uf!("multiply", "at"), "np.logical_or.at" => uf!("logical_or", "at"),
    "np.add.reduce" => uf!("add", "reduce"), "np.multiply.reduce" => uf!("multiply", "reduce"), "np.maximum.reduce" => uf!("maximum", "reduce"),
    "np.minimum.reduce" => uf!("minimum", "reduce"), "np.logical_and.reduce" => uf!("logical_and", "reduce"), "np.logical_or.reduce" => uf!("logical_or", "reduce"),
    "np.add.accumulate" => uf!("add", "accumulate"), "np.maximum.accumulate" => uf!("maximum", "accumulate"), "np.minimum.accumulate" => uf!("minimum", "accumulate"),
    "np.multiply.accumulate" => uf!("multiply", "accumulate"), "np.logical_xor.accumulate" => uf!("logical_xor", "accumulate"),
    "np.add.reduceat" => uf!("add", "reduceat"), "np.maximum.reduceat" => uf!("maximum", "reduceat"), "np.minimum.reduceat" => uf!("minimum", "reduceat"),
    "np.add.outer" => uf!("add", "outer"), "np.subtract.outer" => uf!("subtract", "outer"), "np.multiply.outer" => uf!("multiply", "outer"),
    "np.maximum.outer" => uf!("maximum", "outer"), "np.minimum.outer" => uf!("minimum", "outer"),
    // one array, whole numbers kept
    "np.abs" => |_, _, c| { let a = arr(c, 0, "x")?; Ok(match a.kind() { Kind::Float => each(&a, f64::abs), Kind::Int => each(&a, i64::wrapping_abs), Kind::Bool => a.copy() }.value()) },
    "np.absolute" => |vm, host, c| call("np.abs", vm, host, c),
    "np.negative" => |_, _, c| { let a = arr(c, 0, "x")?; ops::unary(super::ast::Un::Neg, &(*a).clone().value()) },
    "np.sign" => |_, _, c| { let a = arr(c, 0, "x")?; Ok(match a.kind() { Kind::Float => each(&a, |v: f64| if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { v * 0.0 }), _ => each(&a, i64::signum) }.value()) },
    "np.square" => |_, _, c| { let a = arr(c, 0, "x")?; ops::arrays(Bin::Mul, &a, &a).map(Array::value) },
    "np.logical_not" => |_, _, c| Ok(each(&*arr(c, 0, "x")?, |v: bool| !v).value()),
    "np.isfinite" => |_, _, c| Ok(each(&*arr(c, 0, "x")?, f64::is_finite).value()),
    "np.isnan" => |_, _, c| Ok(each(&*arr(c, 0, "x")?, f64::is_nan).value()),
    "np.isinf" => |_, _, c| Ok(each(&*arr(c, 0, "x")?, f64::is_infinite).value()),
    "np.random.default_rng" => |_, _, c| random(c),
};

macro_rules! ones { ($($name:literal => $f:expr),* $(,)?) => { &[$(Native {
    name: $name, run: |_, _, c| { let f: fn(f64) -> f64 = $f; Ok(each(&*arr(c, 0, "x")?, f).value()) }, one: Some($f),
}),*] } }
pub static ONES: &[Native] = ones! {
    "np.sin" => f64::sin, "np.cos" => f64::cos, "np.tan" => f64::tan, "np.arcsin" => f64::asin, "np.arccos" => f64::acos, "np.arctan" => f64::atan,
    "np.sinh" => f64::sinh, "np.cosh" => f64::cosh, "np.tanh" => f64::tanh, "np.exp" => f64::exp, "np.exp2" => f64::exp2, "np.expm1" => f64::exp_m1,
    "np.log" => f64::ln, "np.log2" => f64::log2, "np.log10" => f64::log10, "np.log1p" => f64::ln_1p, "np.sqrt" => f64::sqrt, "np.cbrt" => f64::cbrt,
    "np.floor" => f64::floor, "np.ceil" => f64::ceil, "np.trunc" => f64::trunc, "np.rint" => np::rint, "np.reciprocal" => |x| 1.0 / x,
    "np.radians" => |x| x * (std::f64::consts::PI / 180.0), "np.deg2rad" => |x| x * (std::f64::consts::PI / 180.0),
    "np.degrees" => |x| x * (180.0 / std::f64::consts::PI), "np.rad2deg" => |x| x * (180.0 / std::f64::consts::PI),
};

pub static ALL: std::sync::LazyLock<Vec<&'static Native>> = std::sync::LazyLock::new(|| REDUCTIONS.iter().chain(MORE).collect());
