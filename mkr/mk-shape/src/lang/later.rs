//! Sums over large arrays, put off until the whole expression is known and then done in one go: `(a - b) ** 2 + c` runs a
//! few hundred places at a time through all its steps, so nothing but the result is ever as long as the arrays, and the
//! numbers stay in the nearest memory. Every number is what step after step would have given: the same operations in the
//! same order on each place.
//!
//! [`Value::Later`] is such a sum. It lives inside one expression only: [`super::vm::Vm::part`] gives it, everything else
//! asks for the array ([`Later::done`]). What an operand could change (a call of the file's functions) waits until it is done.

use std::cell::Ref;
use std::rc::Rc;

use mk_base::np;

use super::array::{Array, Data, Item, Kind, RANK, Shape, fresh, meet, room};
use super::ast::{Bin, Cmp, Name, Un};
use super::error::Res;
use super::native::Native;
use super::np::{Dtype, axes, dtype, low, top};
use super::ops::{floor_floats, float_mod, int_floor, int_mod, power};
use super::value::Value;
use super::words::Word;

/// From so many places on a sum is put off.
pub const LARGE: usize = 1024;
/// So many places go through all steps at a time.
const LOT: usize = 512;

pub struct Later {
    shape: Shape,
    kind: Kind,
    op: Op,
}
impl std::fmt::Debug for Later {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "a sum of {}", super::array::said(&self.shape))
    }
}

type Of = Rc<Later>;

enum Op {
    /// Spread over the shape.
    Array(Array),
    Float(f64),
    Int(i64),
    Flag(bool),
    Float1(Float1, Of),
    Float2(Float2, Of, Of),
    Int1(Int1, Of),
    Int2(Bin, Of, Of),
    Flag2(Bin, Of, Of),
    Not(Of),
    Compare(Cmp, Of, Of),
    Test(fn(f64) -> bool, Of),
    /// `np.where`
    Pick(Of, Of, Of),
    /// The same numbers as this one's kind.
    Cast(Of),
    /// One number out of every so many.
    Fold(Fold, usize, Of),
}
#[derive(Clone, Copy)]
enum Float1 {
    Neg,
    Abs,
    Sqrt,
    Square,
    Floor,
    Ceil,
    /// Rounded to 32 bits.
    Cut,
    By(fn(f64) -> f64),
}
#[derive(Clone, Copy)]
enum Float2 {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
    By(fn(f64, f64) -> f64),
}
#[derive(Clone, Copy)]
enum Int1 {
    Neg,
    Abs,
    Not,
}
#[derive(Clone, Copy)]
enum Fold {
    /// numpy's, pairwise.
    Sum,
    Least,
    Most,
    Whole,
    Any,
    All,
}

// ------------------------------------------------------------------------------------------------ making
/// An operand; `None`: neither a number nor an array.
fn of(v: &Value) -> Option<Of> {
    Some(match v {
        Value::Later(l) => l.clone(),
        Value::Array(a) => Rc::new(Later { shape: Shape::of(a.shape()), kind: a.kind(), op: Op::Array((**a).clone()) }),
        Value::Float(x) => Rc::new(Later { shape: Shape::of(&[]), kind: Kind::Float, op: Op::Float(*x) }),
        Value::Int(x) => Rc::new(Later { shape: Shape::of(&[]), kind: Kind::Int, op: Op::Int(*x) }),
        Value::Bool(x) => Rc::new(Later { shape: Shape::of(&[]), kind: Kind::Bool, op: Op::Flag(*x) }),
        _ => return None,
    })
}
fn is_large(v: &Value) -> bool {
    match v {
        Value::Later(_) => true,
        Value::Array(a) => a.size() >= LARGE,
        _ => false,
    }
}
fn made(shape: Shape, kind: Kind, op: Op) -> Value {
    Value::Later(Rc::new(Later { shape, kind, op }))
}
impl Later {
    /// Itself over a larger shape. A sum that would be done again for every row is done first.
    fn over(self: &Of, shape: &Shape) -> Res<Of> {
        let a = match &self.op {
            Op::Float(_) | Op::Int(_) | Op::Flag(_) => return Ok(self.clone()),
            _ if self.size() == shape.iter().product::<usize>() && !matches!(self.op, Op::Array(_)) => return Ok(self.clone()),
            Op::Array(a) => a.spread(shape)?,
            _ => self.done()?.spread(shape)?,
        };
        Ok(Rc::new(Later { shape: *shape, kind: self.kind, op: Op::Array(a) }))
    }
    fn size(&self) -> usize {
        self.shape.iter().product()
    }
    fn single(&self) -> Option<f64> {
        match &self.op {
            Op::Float(x) => Some(*x),
            Op::Int(x) => Some(*x as f64),
            Op::Array(a) if a.size() == 1 => a.first().number(),
            _ => None,
        }
    }
}

/// Two operands over the shape they meet in; `None`: it is small.
fn pair(a: &Of, b: &Of) -> Res<Option<(Shape, Of, Of)>> {
    let shape = meet(&a.shape, &b.shape)?;
    if shape.iter().product::<usize>() < LARGE {
        return Ok(None);
    }
    Ok(Some((shape, a.over(&shape)?, b.over(&shape)?)))
}
/// `f` of two operands, whose result is of `kind`; `None`: it is no work for this file.
fn two(a: &Of, b: &Of, kind: Kind, f: impl FnOnce(Of, Of) -> Op) -> Option<Res<Value>> {
    match pair(a, b) {
        Err(e) => Some(Err(e)),
        Ok(None) => None,
        Ok(Some((shape, a, b))) => Some(Ok(made(shape, kind, f(a, b)))),
    }
}
fn one(a: &Of, kind: Kind, f: impl FnOnce(Of) -> Op) -> Option<Res<Value>> {
    (a.size() >= LARGE).then(|| Ok(made(a.shape, kind, f(a.clone()))))
}

/// `a op b` put off; `None`: it is small, or done elsewhere. What is refused is refused there too.
pub fn binary(op: Bin, a: &Value, b: &Value) -> Option<Res<Value>> {
    if !is_large(a) && !is_large(b) && !matches!((a, b), (Value::Array(a), Value::Array(b)) if a.size().saturating_mul(b.size()) >= LARGE) {
        return None;
    }
    let (a, b) = (of(a)?, of(b)?);
    let kind = a.kind.max(b.kind);
    let float = |f: Float2| two(&a, &b, Kind::Float, |a, b| Op::Float2(f, a, b));
    match (kind, op) {
        (_, Bin::Mat) => None,
        (_, Bin::Div) => float(Float2::Div),
        (Kind::Bool, Bin::And | Bin::Mul) => two(&a, &b, kind, |a, b| Op::Flag2(Bin::And, a, b)),
        (Kind::Bool, Bin::Or | Bin::Add) => two(&a, &b, kind, |a, b| Op::Flag2(Bin::Or, a, b)),
        (Kind::Bool, Bin::Xor) => two(&a, &b, kind, |a, b| Op::Flag2(Bin::Xor, a, b)),
        (Kind::Bool, _) => None,
        (Kind::Float, Bin::Add) => float(Float2::Add),
        (Kind::Float, Bin::Sub) => float(Float2::Sub),
        (Kind::Float, Bin::Mul) => float(Float2::Mul),
        (Kind::Float, Bin::Floor) => float(Float2::By(floor_floats)),
        (Kind::Float, Bin::Mod) => float(Float2::By(float_mod)),
        (Kind::Float, Bin::Pow) => match b.single() {
            Some(2.0) if b.shape.is_empty() => one(&a, Kind::Float, |a| Op::Float1(Float1::Square, a)),
            Some(0.5) if b.shape.is_empty() => one(&a, Kind::Float, |a| Op::Float1(Float1::Sqrt, a)),
            Some(0.5) => None,
            _ => float(Float2::By(power)),
        },
        (Kind::Float, _) | (Kind::Int, Bin::Pow) => None,
        (Kind::Int, op) => two(&a, &b, kind, |a, b| Op::Int2(op, a, b)),
    }
}
pub fn compare(op: Cmp, a: &Value, b: &Value) -> Option<Res<Value>> {
    if !is_large(a) && !is_large(b) || matches!(op, Cmp::In | Cmp::NotIn | Cmp::Is | Cmp::IsNot) {
        return None;
    }
    two(&of(a)?, &of(b)?, Kind::Bool, |a, b| Op::Compare(op, a, b))
}
pub fn unary(op: Un, a: &Value) -> Option<Res<Value>> {
    if !is_large(a) {
        return None;
    }
    let a = of(a)?;
    match (op, a.kind) {
        (Un::Neg, Kind::Float) => one(&a, Kind::Float, |a| Op::Float1(Float1::Neg, a)),
        (Un::Neg, Kind::Int) => one(&a, Kind::Int, |a| Op::Int1(Int1::Neg, a)),
        (Un::Invert, Kind::Int) => one(&a, Kind::Int, |a| Op::Int1(Int1::Not, a)),
        (Un::Invert, Kind::Bool) => one(&a, Kind::Bool, Op::Not),
        _ => None,
    }
}
fn cast(a: &Of, d: Dtype) -> Option<Res<Value>> {
    match (d.kind, d.cut) {
        (kind, None) if kind == a.kind => one(a, kind, Op::Cast),
        // a float outside a whole number's range, nan among them, is cut as `as` cuts
        (kind, None) => one(a, kind, Op::Cast),
        (Kind::Float, Some(_)) => one(a, Kind::Float, |a| Op::Float1(Float1::Cut, a)),
        _ => None,
    }
}

/// Whether [`call`] knows a function: it changes nothing.
pub fn is_known(n: &Native) -> bool {
    n.name.strip_prefix("np.").is_some_and(|n| matches!(
        n,
        "add" | "subtract" | "multiply" | "divide" | "true_divide" | "power" | "mod" | "remainder" | "minimum" | "maximum" | "hypot" | "arctan2" | "logical_and"
            | "logical_or" | "logical_not" | "isnan" | "isfinite" | "negative" | "square" | "abs" | "absolute" | "clip" | "where" | "asarray" | "sum" | "min"
            | "max" | "amin" | "amax" | "mean" | "any" | "all" | "linalg.norm" | "array" | "arange" | "linspace" | "zeros" | "ones" | "full" | "dot" | "cross" | "stack"
    ))
}

/// A function of numpy that goes place by place, or that folds the last axis, put off.
pub fn call(n: &Native, args: &[Value], named: &[(Name, Value)]) -> Option<Res<Value>> {
    if !args.iter().any(is_large) {
        return None;
    }
    let name = n.name.strip_prefix("np.")?;
    if let Some(r) = fold(name, args, named, 1) {
        return Some(r);
    }
    if name == "linalg.norm" {
        if named.iter().any(|n| !matches!(&*n.0, "axis" | "keepdims")) || args.len() != 1 {
            return None;
        }
        let a = of(&args[0])?;
        let square = match one(&a, Kind::Float, |a| Op::Float1(Float1::Square, a))? { Ok(v) => v, Err(e) => return Some(Err(e)) };
        let sum = match fold("sum", &[square], named, usize::MAX)? { Ok(v) => v, Err(e) => return Some(Err(e)) };
        return Some(match &sum {
            Value::Later(l) => Ok(made(l.shape, Kind::Float, Op::Float1(Float1::Sqrt, l.clone()))),
            Value::Float(x) => Ok(x.sqrt().into()),
            v => Array::of(v).map(|a| super::array::each(&a, f64::sqrt).into()),
        });
    }
    if !named.is_empty() {
        return None;
    }
    let float2 = |f| two(&of(&args[0])?, &of(&args[1])?, Kind::Float, |a, b| Op::Float2(f, a, b));
    match (name, args) {
        ("add", [a, b]) => binary(Bin::Add, a, b),
        ("subtract", [a, b]) => binary(Bin::Sub, a, b),
        ("multiply", [a, b]) => binary(Bin::Mul, a, b),
        ("divide" | "true_divide", [a, b]) => binary(Bin::Div, a, b),
        ("power", [a, b]) => binary(Bin::Pow, a, b),
        ("mod" | "remainder", [a, b]) => binary(Bin::Mod, a, b),
        ("minimum" | "maximum", [a, b]) if of(a)?.kind == Kind::Float || of(b)?.kind == Kind::Float => float2(if name == "minimum" { Float2::Min } else { Float2::Max }),
        ("hypot", [_, _]) => float2(Float2::By(f64::hypot)),
        ("arctan2", [_, _]) => float2(Float2::By(f64::atan2)),
        ("logical_and" | "logical_or", [a, b]) => {
            let (a, b) = (flags(&of(a)?), flags(&of(b)?));
            two(&a, &b, Kind::Bool, |a, b| Op::Flag2(if name == "logical_and" { Bin::And } else { Bin::Or }, a, b))
        }
        ("logical_not", [a]) => one(&flags(&of(a)?), Kind::Bool, Op::Not),
        ("isnan", [a]) => one(&of(a)?, Kind::Bool, |a| Op::Test(f64::is_nan, a)),
        ("isfinite", [a]) => one(&of(a)?, Kind::Bool, |a| Op::Test(f64::is_finite, a)),
        ("negative", [a]) => unary(Un::Neg, a),
        ("square", [a]) if of(a)?.kind == Kind::Float => one(&of(a)?, Kind::Float, |a| Op::Float1(Float1::Square, a)),
        ("abs" | "absolute", [a]) => {
            let a = of(a)?;
            match a.kind {
                Kind::Float => one(&a, Kind::Float, |a| Op::Float1(Float1::Abs, a)),
                Kind::Int => one(&a, Kind::Int, |a| Op::Int1(Int1::Abs, a)),
                Kind::Bool => None,
            }
        }
        ("clip", [a, lo, hi]) => clip(&of(a)?, lo, hi),
        ("where", [m, a, b]) => {
            let (m, a, b) = (flags(&of(m)?), of(a)?, of(b)?);
            let kind = a.kind.max(b.kind);
            let shape = match meet(&m.shape, &a.shape).and_then(|s| meet(&s, &b.shape)) { Ok(s) => s, Err(e) => return Some(Err(e)) };
            if shape.iter().product::<usize>() < LARGE {
                return None;
            }
            Some((|| Ok(made(shape, kind, Op::Pick(m.over(&shape)?, a.over(&shape)?, b.over(&shape)?))))())
        }
        ("asarray" | "asanyarray", [a, d]) => cast_to(&of(a)?, d),
        (_, [a]) => {
            let f = match name {
                "sqrt" => Float1::Sqrt,
                "floor" => Float1::Floor,
                "ceil" => Float1::Ceil,
                _ => Float1::By(n.one?),
            };
            one(&of(a)?, Kind::Float, |a| Op::Float1(f, a))
        }
        _ => None,
    }
}
fn cast_to(a: &Of, d: &Value) -> Option<Res<Value>> {
    match dtype(d) {
        // the same array when it is of the kind already: its own numbers, not new ones
        Ok(d) if d.kind == a.kind && !matches!(a.op, Op::Array(_)) && d.cut.is_none() => Some(Ok(Value::Later(a.clone()))),
        Ok(d) if d.kind != a.kind || d.cut.is_some() => cast(a, d),
        _ => None,
    }
}
fn flags(a: &Of) -> Of {
    if a.kind == Kind::Bool { a.clone() } else { Rc::new(Later { shape: a.shape, kind: Kind::Bool, op: Op::Cast(a.clone()) }) }
}
fn clip(a: &Of, lo: &Value, hi: &Value) -> Option<Res<Value>> {
    let (Value::Float(_) | Value::Int(_), Value::Float(_) | Value::Int(_), Kind::Float) = (lo, hi, a.kind) else { return None };
    let (lo, hi) = (of(&Value::Float(lo.number()?))?, of(&Value::Float(hi.number()?))?);
    let r = match one(a, Kind::Float, |a| Op::Float2(Float2::Max, a, lo))? { Ok(Value::Later(l)) => l, r => return Some(r) };
    one(&r, Kind::Float, |a| Op::Float2(Float2::Min, a, hi))
}

/// A method of an array, put off.
pub fn method(a: &Value, w: Word, name: &str, args: &[Value], named: &[(Name, Value)]) -> Option<Res<Value>> {
    if !is_large(a) {
        return None;
    }
    match (w, args) {
        (Word::sum | Word::min | Word::max | Word::mean | Word::any | Word::all, _) => {
            let mut all = vec![a.clone()];
            all.extend_from_slice(args);
            fold(name, &all, named, 1)
        }
        (Word::astype, [d]) if named.is_empty() => match dtype(d) {
            Ok(d) => cast(&of(a)?, d),
            Err(_) => None,
        },
        (Word::clip, [lo, hi]) if named.is_empty() => clip(&of(a)?, lo, hi),
        _ => None,
    }
}
/// `sum`, `min`... over the last axis or over everything. `at`: where the axis is among the arguments.
fn fold(name: &str, args: &[Value], named: &[(Name, Value)], at: usize) -> Option<Res<Value>> {
    if !matches!(name, "sum" | "min" | "max" | "amin" | "amax" | "mean" | "any" | "all") || args.len() > at.saturating_add(1) {
        return None;
    }
    let mut axis = args.get(at);
    let mut keep = false;
    for (n, v) in named {
        match (&**n, v) {
            ("axis", v) if axis.is_none() => axis = Some(v),
            ("keepdims", Value::Bool(k)) => keep = *k,
            _ => return None,
        }
    }
    let a = of(&args[0])?;
    let rank = a.shape.len();
    let over = axes(axis, rank).ok()?;
    let (n, kept) = match over.as_deref() {
        None => (a.size(), 0),
        Some([k]) if k + 1 == rank => (a.shape[*k], rank - 1),
        _ => return None,
    };
    if n == 0 || a.size() < LARGE {
        return None;
    }
    let mut shape = Shape::of(&a.shape[..kept]);
    if keep {
        (kept..rank).for_each(|_| shape.push(1));
    }
    let (kind, f) = match (name, a.kind) {
        ("sum", Kind::Float) | ("mean", _) => (Kind::Float, Fold::Sum),
        ("sum", _) => (Kind::Int, Fold::Whole),
        ("min" | "amin", Kind::Float) => (Kind::Float, Fold::Least),
        ("max" | "amax", Kind::Float) => (Kind::Float, Fold::Most),
        ("any", _) => (Kind::Bool, Fold::Any),
        ("all", _) => (Kind::Bool, Fold::All),
        _ => return None,
    };
    let mut r = Later { shape, kind, op: Op::Fold(f, n, a) };
    if name == "mean" {
        let by = of(&Value::Float(n as f64))?;
        r = Later { shape, kind, op: Op::Float2(Float2::Div, Rc::new(r), by) };
    }
    Some(if r.size() < LARGE { r.done().map(Array::value) } else { Ok(Value::Later(Rc::new(r))) })
}

// ------------------------------------------------------------------------------------------------ doing
impl Later {
    /// The array it is.
    pub fn done(&self) -> Res<Array> {
        room(&self.shape)?;
        let mut arrays = Vec::new();
        self.arrays(&mut arrays);
        let held: Vec<Ref<Data>> = arrays.iter().map(|a| a.held()).collect();
        let step = self.step(&mut arrays.iter().zip(&held).map(|(a, d)| (*a, &**d)));
        Ok(match self.kind {
            Kind::Float => self.run::<f64>(&step),
            Kind::Int => self.run::<i64>(&step),
            Kind::Bool => self.run::<bool>(&step),
        })
    }
    fn run<T: Lane>(&self, step: &Step) -> Array {
        let mut out: Vec<T> = fresh(self.size());
        let mut spare = Spare::default();
        for (i, o) in out.chunks_mut(LOT).enumerate() {
            T::read(step, i * LOT, o, &mut spare);
        }
        Array::from(out, &self.shape)
    }
    fn arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        match &self.op {
            Op::Array(a) => out.push(a),
            Op::Float(_) | Op::Int(_) | Op::Flag(_) => {}
            Op::Float1(_, a) | Op::Int1(_, a) | Op::Not(a) | Op::Test(_, a) | Op::Cast(a) | Op::Fold(_, _, a) => a.arrays(out),
            Op::Float2(_, a, b) | Op::Int2(_, a, b) | Op::Flag2(_, a, b) | Op::Compare(_, a, b) => {
                a.arrays(out);
                b.arrays(out);
            }
            Op::Pick(a, b, c) => {
                a.arrays(out);
                b.arrays(out);
                c.arrays(out);
            }
        }
    }
    fn step<'a>(&self, arrays: &mut dyn Iterator<Item = (&'a Array, &'a Data)>) -> Step<'a> {
        let mut to = |a: &Of| Box::new(a.step(arrays));
        match &self.op {
            Op::Array(_) => {
                let (a, d) = arrays.next().expect("gathered in this order");
                let lie = Lie::of(a);
                match (d, lie.dims.is_empty()) {
                    (Data::Float(v), true) => Step::Float(v[lie.from]),
                    (Data::Int(v), true) => Step::Int(v[lie.from]),
                    (Data::Bool(v), true) => Step::Flag(v[lie.from]),
                    (Data::Float(v), false) => Step::Floats(v, lie),
                    (Data::Int(v), false) => Step::Ints(v, lie),
                    (Data::Bool(v), false) => Step::Flags(v, lie),
                }
            }
            Op::Float(x) => Step::Float(*x),
            Op::Int(x) => Step::Int(*x),
            Op::Flag(x) => Step::Flag(*x),
            Op::Float1(f, a) => Step::Float1(*f, to(a)),
            Op::Float2(f, a, b) => Step::Float2(*f, to(a), to(b)),
            Op::Int1(f, a) => Step::Int1(*f, to(a)),
            Op::Int2(f, a, b) => Step::Int2(*f, to(a), to(b)),
            Op::Flag2(f, a, b) => Step::Flag2(*f, to(a), to(b)),
            Op::Not(a) => Step::Not(to(a)),
            Op::Compare(f, a, b) => Step::Compare(*f, a.kind == Kind::Float || b.kind == Kind::Float, to(a), to(b)),
            Op::Test(f, a) => Step::Test(*f, to(a)),
            Op::Pick(m, a, b) => Step::Pick(self.kind, to(m), to(a), to(b)),
            // every read casts
            Op::Cast(a) if self.kind == Kind::Bool => Step::NotZero(a.kind, to(a)),
            Op::Cast(a) if self.kind == Kind::Int => Step::Whole(to(a)),
            Op::Cast(a) => a.step(arrays),
            Op::Fold(f, n, a) => Step::Fold(*f, *n, to(a)),
        }
    }
}

/// How an array's numbers lie, its dimensions joined where they can be: how many and how far apart, the last quickest.
struct Lie {
    from: usize,
    dims: Vec<(usize, isize)>,
}
impl Lie {
    fn of(a: &Array) -> Lie {
        let mut dims: Vec<(usize, isize)> = Vec::with_capacity(RANK);
        for (n, s) in a.shape().iter().copied().zip(a.steps().iter().copied()).filter(|d| d.0 != 1) {
            match dims.last_mut() {
                Some(d) if d.1 == s * n as isize => *d = (d.0 * n, s),
                _ => dims.push((n, s)),
            }
        }
        if dims.iter().all(|d| d.1 == 0) {
            dims.clear();
        }
        Lie { from: a.start(), dims }
    }
    fn direct<'a, T>(&self, v: &'a [T], at: usize, n: usize) -> Option<&'a [T]> {
        (self.dims.len() == 1 && self.dims[0].1 == 1).then(|| &v[self.from + at..self.from + at + n])
    }
    /// The numbers from place `at` on.
    fn read<T: Copy>(&self, v: &[T], at: usize, out: &mut [T]) {
        let k = self.dims.len() - 1;
        let mut i = [0usize; RANK];
        let mut rest = at;
        let mut from = self.from as isize;
        for d in (0..=k).rev() {
            let (n, s) = self.dims[d];
            i[d] = rest % n;
            rest /= n;
            from += s * i[d] as isize;
        }
        let (n, s) = self.dims[k];
        let mut done = 0;
        while done < out.len() {
            let m = (n - i[k]).min(out.len() - done);
            let o = &mut out[done..done + m];
            match s {
                0 => o.fill(v[from as usize]),
                1 if m < 16 => o.iter_mut().zip(&v[from as usize..]).for_each(|(o, x)| *o = *x),
                1 => o.copy_from_slice(&v[from as usize..from as usize + m]),
                s => o.iter_mut().enumerate().for_each(|(j, o)| *o = v[(from + j as isize * s) as usize]),
            }
            done += m;
            from += s * m as isize;
            i[k] += m;
            // a row that comes again and again is copied from what is written
            if k > 0 && self.dims[k - 1].1 == 0 && m == n {
                let more = ((self.dims[k - 1].0 - 1 - i[k - 1]) * n).min(out.len() - done) / n;
                let mut have = 1;
                while have <= more {
                    let next = have.min(more + 1 - have);
                    out.copy_within(done - n..done - n + next * n, done - n + have * n);
                    have += next;
                }
                done += more * n;
                i[k - 1] += more;
            }
            let mut d = k;
            while i[d] == self.dims[d].0 && d > 0 {
                from -= self.dims[d].1 * self.dims[d].0 as isize;
                i[d] = 0;
                d -= 1;
                i[d] += 1;
                from += self.dims[d].1;
            }
        }
    }
}

/// A [`Later`] with the numbers it reads at hand.
enum Step<'a> {
    Floats(&'a [f64], Lie),
    Ints(&'a [i64], Lie),
    Flags(&'a [bool], Lie),
    Float(f64),
    Int(i64),
    Flag(bool),
    Float1(Float1, Box<Step<'a>>),
    Float2(Float2, Box<Step<'a>>, Box<Step<'a>>),
    Int1(Int1, Box<Step<'a>>),
    Int2(Bin, Box<Step<'a>>, Box<Step<'a>>),
    Flag2(Bin, Box<Step<'a>>, Box<Step<'a>>),
    Not(Box<Step<'a>>),
    /// By floats, or by whole numbers.
    Compare(Cmp, bool, Box<Step<'a>>, Box<Step<'a>>),
    Test(fn(f64) -> bool, Box<Step<'a>>),
    Pick(Kind, Box<Step<'a>>, Box<Step<'a>>, Box<Step<'a>>),
    NotZero(Kind, Box<Step<'a>>),
    Whole(Box<Step<'a>>),
    Fold(Fold, usize, Box<Step<'a>>),
}
impl Step<'_> {
    fn kind(&self) -> Kind {
        match self {
            Step::Floats(..) | Step::Float(_) | Step::Float1(..) | Step::Float2(..) | Step::Fold(Fold::Sum | Fold::Least | Fold::Most, ..) => Kind::Float,
            Step::Ints(..) | Step::Int(_) | Step::Int1(..) | Step::Int2(..) | Step::Whole(_) | Step::Fold(Fold::Whole, ..) => Kind::Int,
            Step::Pick(k, ..) => *k,
            _ => Kind::Bool,
        }
    }
}

/// Room for a few hundred numbers, used again and again.
#[derive(Default)]
struct Spare {
    floats: Vec<Vec<f64>>,
    ints: Vec<Vec<i64>>,
    flags: Vec<Vec<bool>>,
}

/// A kind of number as the steps read it.
trait Lane: Item {
    /// The numbers from place `at` on, whatever kind the step gives.
    fn read(step: &Step, at: usize, out: &mut [Self], spare: &mut Spare);
    /// Those of an array that lie ready.
    fn direct<'a>(step: &Step<'a>, at: usize, n: usize) -> Option<&'a [Self]>;
    fn single(step: &Step) -> Option<Self>;
    fn spare(s: &mut Spare) -> &mut Vec<Vec<Self>>;
}
fn lent<T: Lane>(s: &mut Spare) -> Vec<T> {
    T::spare(s).pop().unwrap_or_else(|| vec![T::default(); LOT])
}
/// `f` of the numbers a step gives, where they lie if they lie ready.
fn seen<T: Lane, R>(step: &Step, at: usize, n: usize, spare: &mut Spare, f: impl FnOnce(&[T], &mut Spare) -> R) -> R {
    if let Some(v) = T::direct(step, at, n) {
        return f(v, spare);
    }
    let mut v = lent::<T>(spare);
    T::read(step, at, &mut v[..n], spare);
    let r = f(&v[..n], spare);
    T::spare(spare).push(v);
    r
}
/// An operand's numbers, or the one it is everywhere.
enum In<'a, T> {
    Many(&'a [T]),
    One(T),
}
/// `f` of what a step gives. The loops themselves are small functions of their own, one an operation: a compiler that sees
/// all operations within all others takes minutes for them.
fn to1<A: Lane, R>(a: &Step, at: usize, out: &mut [R], spare: &mut Spare, f: &dyn Fn(&[A], &mut [R])) {
    seen::<A, _>(a, at, out.len(), spare, |a, _| f(a, out));
}
fn to2<A: Lane, R>(a: &Step, b: &Step, at: usize, out: &mut [R], spare: &mut Spare, f: &dyn Fn(In<A>, In<A>, &mut [R])) {
    match (A::single(a), A::single(b)) {
        (Some(a), Some(b)) => f(In::One(a), In::One(b), out),
        (None, Some(b)) => seen::<A, _>(a, at, out.len(), spare, |a, _| f(In::Many(a), In::One(b), out)),
        (Some(a), None) => seen::<A, _>(b, at, out.len(), spare, |b, _| f(In::One(a), In::Many(b), out)),
        _ => seen::<A, _>(a, at, out.len(), spare, |a, spare| seen::<A, _>(b, at, a.len(), spare, |b, _| f(In::Many(a), In::Many(b), out))),
    }
}
fn picked<T: Lane>(m: &Step, a: &Step, b: &Step, at: usize, out: &mut [T], spare: &mut Spare) {
    let n = out.len();
    seen::<bool, _>(m, at, n, spare, |m, spare| seen::<T, _>(a, at, n, spare, |a, spare| seen::<T, _>(b, at, n, spare, |b, _| {
        for (o, (m, (a, b))) in out.iter_mut().zip(m.iter().zip(a.iter().zip(b))) {
            *o = if *m { *a } else { *b };
        }
    })));
}
/// `f` of every lane of `n`, all of it at once; for longer ones `g` goes on from what it gave for the numbers before.
fn folded<A: Lane, R: Copy>(a: &Step, n: usize, at: usize, out: &mut [R], spare: &mut Spare, f: &dyn Fn(&[A]) -> R, g: &dyn Fn(R, &[A]) -> R) {
    if n <= LOT {
        let mut o = out;
        let mut at = at * n;
        while !o.is_empty() {
            let m = (LOT / n).min(o.len());
            let (now, rest) = o.split_at_mut(m);
            seen::<A, _>(a, at, m * n, spare, |v, _| now.iter_mut().zip(v.chunks_exact(n)).for_each(|(o, v)| *o = f(v)));
            o = rest;
            at += m * n;
        }
        return;
    }
    for (i, o) in out.iter_mut().enumerate() {
        let from = (at + i) * n;
        let mut r = seen::<A, _>(a, from, LOT, spare, |v, _| f(v));
        let mut k = LOT;
        while k < n {
            let m = LOT.min(n - k);
            r = seen::<A, _>(a, from + k, m, spare, |v, _| g(r, v));
            k += m;
        }
        *o = r;
    }
}
/// Sums of two or three, as of points' coordinates.
fn short_sums<const N: usize>(a: &Step, at: usize, out: &mut [f64], spare: &mut Spare) {
    let (mut o, mut at) = (out, at * N);
    while !o.is_empty() {
        let m = (LOT / N).min(o.len());
        let (now, rest) = o.split_at_mut(m);
        seen::<f64, _>(a, at, m * N, spare, |v, _| now.iter_mut().zip(v.as_chunks::<N>().0).for_each(|(o, v)| *o = v.iter().fold(-0.0, |s, v| s + v) + 0.0));
        o = rest;
        at += m * N;
    }
}
/// [`np::sum`] of a lane too long to read at once.
fn long_sum(a: &Step, at: usize, n: usize, spare: &mut Spare) -> f64 {
    if n <= LOT {
        return seen::<f64, _>(a, at, n, spare, |v, _| np::sum(v));
    }
    let half = n / 2 - (n / 2) % 8;
    long_sum(a, at, half, spare) + long_sum(a, at + half, n - half, spare)
}

impl Lane for f64 {
    fn read(step: &Step, at: usize, out: &mut [f64], spare: &mut Spare) {
        match step {
            Step::Floats(v, l) => l.read(v, at, out),
            Step::Float(x) => out.fill(*x),
            Step::Int(x) => out.fill(*x as f64),
            Step::Flag(x) => out.fill(*x as u8 as f64),
            Step::Float1(f, a) => match *f {
                Float1::Neg => to1(a, at, out, spare, &|a, o| map1(a, o, |x: f64| -x)),
                Float1::Abs => to1(a, at, out, spare, &|a, o| map1(a, o, f64::abs)),
                Float1::Sqrt => to1(a, at, out, spare, &|a, o| map1(a, o, f64::sqrt)),
                Float1::Square => to1(a, at, out, spare, &|a, o| map1(a, o, |x: f64| x * x)),
                Float1::Floor => to1(a, at, out, spare, &|a, o| map1(a, o, f64::floor)),
                Float1::Ceil => to1(a, at, out, spare, &|a, o| map1(a, o, f64::ceil)),
                Float1::Cut => to1(a, at, out, spare, &|a, o| map1(a, o, |x: f64| x as f32 as f64)),
                Float1::By(f) => to1(a, at, out, spare, &|a, o| map1(a, o, f)),
            },
            Step::Float2(f, a, b) => match *f {
                Float2::Add => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, |a: f64, b: f64| a + b)),
                Float2::Sub => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, |a: f64, b: f64| a - b)),
                Float2::Mul => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, |a: f64, b: f64| a * b)),
                Float2::Div => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, |a: f64, b: f64| a / b)),
                Float2::Max => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, top)),
                Float2::Min => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, low)),
                Float2::By(f) => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, f)),
            },
            Step::Pick(Kind::Float, m, a, b) => picked(m, a, b, at, out, spare),
            Step::Fold(Fold::Sum, n, a) if *n > LOT => out.iter_mut().enumerate().for_each(|(i, o)| *o = long_sum(a, (at + i) * n, *n, spare)),
            Step::Fold(Fold::Sum, 2, a) => short_sums::<2>(a, at, out, spare),
            Step::Fold(Fold::Sum, 3, a) => short_sums::<3>(a, at, out, spare),
            Step::Fold(Fold::Sum, n, a) => folded(a, *n, at, out, spare, &np::sum, &|r, _| r),
            Step::Fold(Fold::Least, n, a) => folded(a, *n, at, out, spare, &least::<false>, &|r, v| least_from::<false>(r, v)),
            Step::Fold(Fold::Most, n, a) => folded(a, *n, at, out, spare, &least::<true>, &|r, v| least_from::<true>(r, v)),
            s if s.kind() == Kind::Int => to1(s, at, out, spare, &|a, o| map1(a, o, |x: i64| x as f64)),
            s => to1(s, at, out, spare, &|a, o| map1(a, o, |x: bool| x as u8 as f64)),
        }
    }
    fn direct<'a>(step: &Step<'a>, at: usize, n: usize) -> Option<&'a [f64]> {
        if let Step::Floats(v, l) = step { l.direct(v, at, n) } else { None }
    }
    fn single(step: &Step) -> Option<f64> {
        match step {
            Step::Float(x) => Some(*x),
            Step::Int(x) => Some(*x as f64),
            Step::Flag(x) => Some(*x as u8 as f64),
            _ => None,
        }
    }
    fn spare(s: &mut Spare) -> &mut Vec<Vec<f64>> {
        &mut s.floats
    }
}
impl Lane for i64 {
    fn read(step: &Step, at: usize, out: &mut [i64], spare: &mut Spare) {
        match step {
            Step::Ints(v, l) => l.read(v, at, out),
            Step::Int(x) => out.fill(*x),
            Step::Flag(x) => out.fill(*x as i64),
            Step::Float(x) => out.fill(*x as i64),
            Step::Int1(f, a) => match f {
                Int1::Neg => to1(a, at, out, spare, &|a, o| map1(a, o, i64::wrapping_neg)),
                Int1::Abs => to1(a, at, out, spare, &|a, o| map1(a, o, i64::wrapping_abs)),
                Int1::Not => to1(a, at, out, spare, &|a, o| map1(a, o, |x: i64| !x)),
            },
            Step::Int2(f, a, b) => match f {
                Bin::Add => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, i64::wrapping_add)),
                Bin::Sub => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, i64::wrapping_sub)),
                Bin::Mul => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, i64::wrapping_mul)),
                Bin::Floor => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, int_floor)),
                Bin::Mod => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, int_mod)),
                Bin::And => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, |a: i64, b: i64| a & b)),
                Bin::Or => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, |a: i64, b: i64| a | b)),
                Bin::Xor => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, |a: i64, b: i64| a ^ b)),
                Bin::Shl => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, |a: i64, b: i64| a.wrapping_shl(b as u32))),
                Bin::Shr => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, |a: i64, b: i64| a.wrapping_shr(b as u32))),
                Bin::Div | Bin::Pow | Bin::Mat => unreachable!("not put off for whole numbers"),
            },
            Step::Whole(a) => i64::read(a, at, out, spare),
            Step::Pick(Kind::Int, m, a, b) => picked(m, a, b, at, out, spare),
            Step::Fold(Fold::Whole, n, a) => {
                let go = |s: i64, v: &[i64]| v.iter().fold(s, |a, b| a.wrapping_add(*b));
                folded(a, *n, at, out, spare, &|v| go(0, v), &go);
            }
            s if s.kind() == Kind::Float => to1(s, at, out, spare, &|a, o| map1(a, o, |x: f64| x as i64)),
            s => to1(s, at, out, spare, &|a, o| map1(a, o, |x: bool| x as i64)),
        }
    }
    fn direct<'a>(step: &Step<'a>, at: usize, n: usize) -> Option<&'a [i64]> {
        if let Step::Ints(v, l) = step { l.direct(v, at, n) } else { None }
    }
    fn single(step: &Step) -> Option<i64> {
        match step {
            Step::Int(x) => Some(*x),
            Step::Flag(x) => Some(*x as i64),
            _ => None,
        }
    }
    fn spare(s: &mut Spare) -> &mut Vec<Vec<i64>> {
        &mut s.ints
    }
}
impl Lane for bool {
    fn read(step: &Step, at: usize, out: &mut [bool], spare: &mut Spare) {
        match step {
            Step::Flags(v, l) => l.read(v, at, out),
            Step::Flag(x) => out.fill(*x),
            Step::Int(x) => out.fill(*x != 0),
            Step::Float(x) => out.fill(*x != 0.0),
            Step::Flag2(f, a, b) => match f {
                Bin::And => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, |a: bool, b: bool| a & b)),
                Bin::Or => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, |a: bool, b: bool| a | b)),
                _ => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, |a: bool, b: bool| a ^ b)),
            },
            Step::Not(a) => to1(a, at, out, spare, &|a, o| map1(a, o, |x: bool| !x)),
            Step::Compare(f, true, a, b) => match f {
                Cmp::Lt => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, |a: f64, b: f64| a < b)),
                Cmp::Le => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, |a: f64, b: f64| a <= b)),
                Cmp::Gt => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, |a: f64, b: f64| a > b)),
                Cmp::Ge => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, |a: f64, b: f64| a >= b)),
                Cmp::Eq => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, |a: f64, b: f64| a == b)),
                _ => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, |a: f64, b: f64| a != b)),
            },
            Step::Compare(f, false, a, b) => match f {
                Cmp::Lt => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, |a: i64, b: i64| a < b)),
                Cmp::Le => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, |a: i64, b: i64| a <= b)),
                Cmp::Gt => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, |a: i64, b: i64| a > b)),
                Cmp::Ge => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, |a: i64, b: i64| a >= b)),
                Cmp::Eq => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, |a: i64, b: i64| a == b)),
                _ => to2(a, b, at, out, spare, &|a, b, o| map2(a, b, o, |a: i64, b: i64| a != b)),
            },
            Step::Test(f, a) => to1(a, at, out, spare, &|a, o| map1(a, o, *f)),
            Step::NotZero(Kind::Float, a) => to1(a, at, out, spare, &|a, o| map1(a, o, |x: f64| x != 0.0)),
            Step::NotZero(Kind::Int, a) => to1(a, at, out, spare, &|a, o| map1(a, o, |x: i64| x != 0)),
            Step::NotZero(Kind::Bool, a) => bool::read(a, at, out, spare),
            Step::Pick(Kind::Bool, m, a, b) => picked(m, a, b, at, out, spare),
            Step::Fold(Fold::Any, n, a) => folded(a, *n, at, out, spare, &|v: &[bool]| v.contains(&true), &|r, v| r || v.contains(&true)),
            Step::Fold(_, n, a) if step.kind() == Kind::Bool => folded(a, *n, at, out, spare, &|v: &[bool]| !v.contains(&false), &|r, v| r && !v.contains(&false)),
            s if s.kind() == Kind::Float => to1(s, at, out, spare, &|a, o| map1(a, o, |x: f64| x != 0.0)),
            s => to1(s, at, out, spare, &|a, o| map1(a, o, |x: i64| x != 0)),
        }
    }
    fn direct<'a>(step: &Step<'a>, at: usize, n: usize) -> Option<&'a [bool]> {
        if let Step::Flags(v, l) = step { l.direct(v, at, n) } else { None }
    }
    fn single(step: &Step) -> Option<bool> {
        if let Step::Flag(x) = step { Some(*x) } else { None }
    }
    fn spare(s: &mut Spare) -> &mut Vec<Vec<bool>> {
        &mut s.flags
    }
}

/// The least number (`MOST`: the greatest) as numpy finds it: the first of equal ones, a nan if there is one.
pub fn least<const MOST: bool>(v: &[f64]) -> f64 {
    least_from::<MOST>(v[0], &v[1..])
}
fn least_from<const MOST: bool>(first: f64, v: &[f64]) -> f64 {
    let slow = || v.iter().fold(first, |a, b| if b.is_nan() || (!a.is_nan() && if MOST { *b > a } else { *b < a }) { *b } else { a });
    if v.len() < 16 {
        return slow();
    }
    let r = wide(|| {
        let better = |a: f64, b: f64| if MOST { if b > a { b } else { a } } else if b < a { b } else { a };
        let mut most = [first; 8];
        let mut odd = 0u64;
        let (lots, rest) = v.as_chunks::<8>();
        for l in lots {
            for (m, x) in most.iter_mut().zip(l) {
                *m = better(*m, *x);
                odd |= (x.is_nan()) as u64;
            }
        }
        let r = rest.iter().chain(&most[1..]).fold(most[0], |a, b| better(a, *b));
        if odd != 0 || rest.iter().any(|x| x.is_nan()) || first.is_nan() { f64::NAN } else { r }
    });
    // which of 0.0 and -0.0 came first, and which nan, only the order tells
    if r == 0.0 || r.is_nan() { slow() } else { r }
}

// ------------------------------------------------------------------------------------------------ the loops
/// Runs a loop with the processor's wide registers where it has them. The operations stay the same ones: a wider register
/// adds more numbers at a time, it adds none differently, and nothing is contracted.
#[inline(always)]
pub fn wide<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        fn go<R>(f: impl FnOnce() -> R) -> R {
            f()
        }
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the processor has what `go` is compiled for, as was asked just now
            return unsafe { go(f) };
        }
    }
    f()
}
fn map1<A: Copy, R>(a: &[A], out: &mut [R], f: impl Fn(A) -> R) {
    wide(
        #[inline(always)]
        || out.iter_mut().zip(a).for_each(|(o, a)| *o = f(*a)),
    );
}
fn map2<A: Copy, R: Copy>(a: In<A>, b: In<A>, out: &mut [R], f: impl Fn(A, A) -> R) {
    match (a, b) {
        (In::Many(a), In::Many(b)) => wide(
            #[inline(always)]
            || out.iter_mut().zip(a.iter().zip(b)).for_each(|(o, (a, b))| *o = f(*a, *b)),
        ),
        (In::Many(a), In::One(b)) => map1(a, out, |a| f(a, b)),
        (In::One(a), In::Many(b)) => map1(b, out, |b| f(a, b)),
        (In::One(a), In::One(b)) => out.fill(f(a, b)),
    }
}
