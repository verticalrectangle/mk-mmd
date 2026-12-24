//! `value[key]`, read and written: lists, texts and dicts as Python's, arrays as numpy's (slices are views; lists of
//! places and flags pick copies).

use std::rc::Rc;

use super::array::{Array, Item, Kind, RANK, Shape, Steps, room, said, write};
use super::error::{Res, error, fail, type_error, value_error};
use super::native::REST;
use super::value::{Value, range_len};

fn place(i: i64, n: usize, what: impl std::fmt::Display) -> Res<usize> {
    let k = if i < 0 { i + n as i64 } else { i };
    if (0..n as i64).contains(&k) { Ok(k as usize) } else { fail("IndexError", format!("index {i} is outside {what} of {n}")) }
}

/// The first place, how many and the step of a slice over `n` things.
pub fn slice(s: &[Value; 3], n: usize) -> Res<(i64, usize, i64)> {
    let part = |v: &Value| -> Res<Option<i64>> { if v.is_none() { Ok(None) } else { v.need_whole("a slice's part").map(Some) } };
    let step = part(&s[2])?.unwrap_or(1);
    if step == 0 {
        return fail("ValueError", "a slice's step is not 0");
    }
    let n = n as i64;
    let held = |v: i64| {
        let v = if v < 0 { v + n } else { v };
        if step > 0 { v.clamp(0, n) } else { v.clamp(-1, n - 1) }
    };
    let from = part(&s[0])?.map_or(if step > 0 { 0 } else { n - 1 }, held);
    let to = part(&s[1])?.map_or(if step > 0 { n } else { -1 }, held);
    Ok((from, range_len(&[from, to, step]), step))
}

fn sliced(v: &[Value], s: &[Value; 3]) -> Res<Vec<Value>> {
    let (from, n, step) = slice(s, v.len())?;
    Ok((0..n as i64).map(|i| v[(from + i * step) as usize].clone()).collect())
}

pub fn get(of: &Value, key: &Value) -> Res<Value> {
    match (of, key) {
        (Value::List(v), Value::Int(i)) => {
            let v = v.get();
            Ok(v[place(*i, v.len(), "a list")?].clone())
        }
        (Value::Tuple(v), Value::Int(i)) => Ok(v[place(*i, v.len(), "a tuple")?].clone()),
        (Value::Dict(d), k) => match d.get().get(k) {
            Some(v) => Ok(v.clone()),
            None => {
                let e = error("KeyError", format!("{} is not among the keys", k.repr()));
                Err(match k.str() {
                    Some(s) => e.nearest(s, d.get().keys().filter_map(Value::str)),
                    None => e,
                })
            }
        },
        (Value::Record(d), Value::Int(i)) => {
            let d = d.get();
            let at = place(*i, d.len(), "a record")?;
            Ok(d.values().nth(at).expect("placed above").clone())
        }
        (Value::Record(_), Value::Slice(s)) => Ok(Value::tuple(sliced(&of.items()?, s)?)),
        (Value::List(v), Value::Slice(s)) => Ok(sliced(&v.get(), s)?.into()),
        (Value::Tuple(v), Value::Slice(s)) => Ok(Value::tuple(sliced(v, s)?)),
        (Value::Array(a), k) => array(a, k),
        // numpy's numbers are plain ones here: x[..., None] makes one an array
        (Value::Int(_) | Value::Float(_) | Value::Bool(_), Value::Tuple(_) | Value::None) => array(&Array::of(of)?, key),
        (Value::Str(s), Value::Slice(k)) if s.is_ascii() && k[2].is_none() => {
            let (from, n, _) = slice(k, s.len())?;
            Ok(s[from as usize..from as usize + n].into())
        }
        (Value::Str(s), Value::Slice(k)) => {
            let c: Vec<char> = s.chars().collect();
            let (from, n, step) = slice(k, c.len())?;
            Ok((0..n as i64).map(|i| c[(from + i * step) as usize]).collect::<String>().into())
        }
        (Value::Range(r), Value::Slice(k)) => {
            let (from, n, step) = slice(k, range_len(r))?;
            let (a, s) = (r[0] + from * r[2], r[2] * step);
            Ok(Value::Range(Rc::new([a, a + n as i64 * s, s])))
        }
        (Value::List(_) | Value::Tuple(_) | Value::Str(_) | Value::Range(_), k) => {
            let Some(i) = k.whole() else {
                return Err(type_error(format!("a {}'s index is a whole number, not {}", of.type_name(), k.said())));
            };
            match of {
                Value::Str(s) => {
                    let i = place(i, s.chars().count(), "a text")?;
                    Ok(s.chars().nth(i).expect("inside").to_string().into())
                }
                Value::Range(r) => Ok(Value::Int(r[0] + r[2] * place(i, range_len(r), "a range")? as i64)),
                _ => get(of, &Value::Int(i)),
            }
        }
        _ => Err(type_error(format!("a {} has no items", of.type_name()))),
    }
}

pub fn set(of: &Value, key: &Value, v: Value) -> Res<()> {
    match (of, key) {
        (Value::List(l), Value::Slice(s)) => {
            let new = v.items()?;
            let (from, n, step) = slice(s, l.get().len())?;
            if step == 1 {
                l.change().splice(from as usize..from as usize + n, new);
                return Ok(());
            }
            if new.len() != n {
                return Err(value_error(format!("{} values for {n} places", new.len())));
            }
            let mut l = l.change();
            new.into_iter().enumerate().for_each(|(i, v)| l[(from + i as i64 * step) as usize] = v);
            Ok(())
        }
        (Value::List(l), k) => {
            let i = place(k.need_whole("a list's index")?, l.get().len(), "a list")?;
            l.change()[i] = v;
            Ok(())
        }
        (Value::Dict(d), k) => d.change().set(k.clone(), v),
        (Value::Array(a), k) => set_array(a, k, &*Array::of(&v)?, None),
        (Value::Tuple(_) | Value::Str(_), _) => Err(type_error(format!("a {} cannot change: make a new one", of.type_name()))),
        _ => Err(type_error(format!("a {} has no items to set", of.type_name()))),
    }
}

pub fn delete(of: &Value, key: &Value) -> Res<()> {
    match of {
        Value::Dict(d) => d.change().take(key).map(|_| ()).ok_or_else(|| error("KeyError", format!("{} is not among the keys", key.repr()))),
        Value::List(l) => {
            if let Value::Slice(s) = key {
                let (from, n, step) = slice(s, l.get().len())?;
                let gone: Vec<i64> = (0..n as i64).map(|i| from + i * step).collect();
                let mut i = -1;
                l.change().retain(|_| {
                    i += 1;
                    !gone.contains(&i)
                });
                return Ok(());
            }
            let i = place(key.need_whole("a list's index")?, l.get().len(), "a list")?;
            l.change().remove(i);
            Ok(())
        }
        v => Err(type_error(format!("nothing can be taken out of a {}", v.type_name()))),
    }
}

// ------------------------------------------------------------------------------------------------ arrays
/// A key of an array made plain: the view its whole numbers and slices leave, and what picks places from it.
struct Picked {
    view: Array,
    /// (dimension of the view, places along it): lists of places, spread over one shape.
    lists: Vec<(usize, Vec<i64>)>,
    /// The shape of the lists.
    shape: Shape,
    /// Where the picked places' dimensions go.
    at: usize,
}

fn pick(a: &Array, key: &Value) -> Res<Picked> {
    let one = std::slice::from_ref(key);
    let keys: &[Value] = if let Value::Tuple(t) = key { t } else { one };
    let mut taken = 0; // the dimensions the key speaks of
    for k in keys {
        taken += match k {
            Value::None => 0,
            Value::Native(n) if std::ptr::eq(*n, &REST) => 0,
            Value::Array(b) if b.kind() == Kind::Bool => b.rank(),
            Value::List(_) => match Array::of(k)? {
                b if b.kind() == Kind::Bool => b.rank(),
                _ => 1,
            },
            _ => 1,
        };
    }
    if taken > a.rank() {
        return fail("IndexError", format!("{taken} indices for an array of {}", said(a.shape())));
    }
    let mut from = a.start() as isize;
    let (mut shape, mut steps) = (Shape::of(&[]), Steps::of(&[]));
    let mut lists: Vec<(usize, Rc<Array>)> = Vec::new();
    let mut apart = false; // lists with something between them
    let mut last_list: Option<usize> = None;
    let mut dim = 0;
    let full = |s: &Shape| if s.len() == RANK { fail("IndexError", format!("an array has at most {RANK} dimensions")) } else { Ok(()) };
    let keep = |dim: &mut usize, shape: &mut Shape, steps: &mut Steps| -> Res<()> {
        full(shape)?;
        shape.push(a.shape()[*dim]);
        steps.push(a.steps()[*dim]);
        *dim += 1;
        Ok(())
    };
    let mut rest = false;
    for (i, k) in keys.iter().enumerate() {
        match k {
            Value::Int(v) => {
                let n = a.shape()[dim];
                let p = place(*v, n, format_args!("axis {dim}"))?;
                from += a.steps()[dim] * p as isize;
                dim += 1;
            }
            Value::Slice(s) => {
                let n = a.shape()[dim];
                let (f, m, step) = slice(s, n)?;
                if m > 0 {
                    from += a.steps()[dim] * f as isize;
                }
                full(&shape)?;
                shape.push(m);
                steps.push(a.steps()[dim] * step as isize);
                dim += 1;
            }
            Value::None => {
                full(&shape)?;
                shape.push(1);
                steps.push(0);
            }
            Value::Native(n) if std::ptr::eq(*n, &REST) => {
                if std::mem::replace(&mut rest, true) {
                    return fail("IndexError", "`...` stands once in an index");
                }
                for _ in 0..a.rank() - taken {
                    keep(&mut dim, &mut shape, &mut steps)?;
                }
            }
            k => {
                let b = Array::of(k).map_err(|_| type_error(format!("an array's index is numbers, slices or flags, not {}", k.said())))?;
                let parts: Vec<Rc<Array>> = match b.kind() {
                    Kind::Bool => {
                        if b.shape() != &a.shape()[dim..dim + b.rank()] {
                            return fail("IndexError", format!("flags of {} for places of {}", said(b.shape()), said(&a.shape()[dim..dim + b.rank()])));
                        }
                        nonzero(&b).into_iter().map(Rc::new).collect()
                    }
                    Kind::Int => vec![b],
                    Kind::Float if b.size() == 0 => vec![Rc::new(b.cast(Kind::Int))],
                    Kind::Float => return Err(type_error("places are whole numbers: .astype(int)")),
                };
                apart |= last_list.is_some_and(|l| l + 1 != i);
                last_list = Some(i);
                for p in parts {
                    lists.push((shape.len(), p));
                    keep(&mut dim, &mut shape, &mut steps)?;
                }
            }
        }
    }
    while dim < a.rank() {
        keep(&mut dim, &mut shape, &mut steps)?;
    }
    let view = a.view(from.max(0) as usize, &shape, &steps);
    // a whole number beside lists is a list of one
    let mut meet = Shape::of(&[]);
    for (_, l) in &lists {
        meet = super::array::meet(&meet, l.shape()).map_err(|e| error("IndexError", e.message))?;
    }
    let at = if apart { 0 } else { lists.first().map_or(0, |l| l.0) };
    let lists = lists.into_iter().map(|(d, l)| {
        let n = view.shape()[d];
        let v = l.spread(&meet)?.take::<i64>();
        let v = v.into_iter().map(|i| place(i, n, format_args!("axis {d}")).map(|p| p as i64)).collect::<Res<Vec<_>>>()?;
        Ok((d, v))
    }).collect::<Res<Vec<_>>>()?;
    Ok(Picked { view, lists, shape: meet, at })
}

impl Picked {
    /// The offsets of the picked places, the view's other dimensions and the shape that comes out.
    fn offsets(&self) -> (Vec<isize>, Vec<usize>, Shape) {
        let n: usize = self.shape.iter().product();
        let mut off = vec![self.view.start() as isize; n];
        for (d, l) in &self.lists {
            let s = self.view.steps()[*d];
            off.iter_mut().zip(l).for_each(|(o, i)| *o += s * *i as isize);
        }
        let others: Vec<usize> = (0..self.view.rank()).filter(|d| !self.lists.iter().any(|l| l.0 == *d)).collect();
        let before = others.iter().filter(|d| **d < self.at).count();
        let mut out = Shape::of(&[]);
        others[..before].iter().for_each(|d| out.push(self.view.shape()[*d]));
        self.shape.iter().for_each(|n| out.push(*n));
        others[before..].iter().for_each(|d| out.push(self.view.shape()[*d]));
        (off, others, out)
    }
    /// The view of all other dimensions, at offset 0, and how many of them come before the picked ones.
    fn rest(&self, others: &[usize]) -> (Vec<usize>, Vec<isize>, usize) {
        let before = others.iter().filter(|d| **d < self.at).count();
        (others.iter().map(|d| self.view.shape()[*d]).collect(), others.iter().map(|d| self.view.steps()[*d]).collect(), before)
    }
}

/// Every place the picked and the other dimensions name, in the order of the result.
fn places(p: &Picked) -> Res<(Vec<usize>, Shape)> {
    let (off, others, out) = p.offsets();
    if out.len() > RANK {
        return fail("IndexError", format!("an array has at most {RANK} dimensions"));
    }
    room(&out)?;
    let (shape, steps, before) = p.rest(&others);
    let mut lead = Vec::new();
    super::array::runs(&shape[..before], [0], [&steps[..before]], |[o], n, [s]| lead.extend((0..n as isize).map(|i| o as isize + i * s)));
    let mut tail = Vec::new();
    super::array::runs(&shape[before..], [0], [&steps[before..]], |[o], n, [s]| tail.extend((0..n as isize).map(|i| o as isize + i * s)));
    let mut all = Vec::with_capacity(lead.len() * off.len() * tail.len());
    for a in &lead {
        for b in &off {
            all.extend(tail.iter().map(|c| (a + b + c) as usize));
        }
    }
    Ok((all, out))
}

pub fn array(a: &Rc<Array>, key: &Value) -> Res<Value> {
    if let (Value::Int(i), true) = (key, a.rank() > 0) {
        return Ok(a.row(place(*i, a.shape()[0], "an array")?));
    }
    let p = pick(a, key)?;
    if p.lists.is_empty() {
        return Ok(if p.view.rank() == 0 { p.view.first() } else { p.view.into() });
    }
    let (at, shape) = places(&p)?;
    fn take<T: Item>(a: &Array, at: &[usize], shape: &[usize]) -> Array {
        Array::from(a.with(|d| {
            let v = T::all(d);
            at.iter().map(|i| v[*i]).collect::<Vec<T>>()
        }), shape)
    }
    Ok(match a.kind() {
        Kind::Bool => take::<bool>(a, &at, &shape),
        Kind::Int => take::<i64>(a, &at, &shape),
        Kind::Float => take::<f64>(a, &at, &shape),
    }.into())
}

/// How a value is put into a place that has one.
pub type Join = fn(f64, f64) -> f64;

/// `a[key] = v`, or `a[key] = join(a[key], v)` place after place (a place named twice takes both).
pub fn set_array(a: &Array, key: &Value, v: &Array, join: Option<Join>) -> Res<()> {
    let p = pick(a, key)?;
    if p.lists.is_empty() {
        return put(&p.view, v, join);
    }
    let (at, shape) = places(&p)?;
    let v = v.cast_kind(a.kind());
    let v = if v.shares(a) { v.copy() } else { v };
    let v = v.spread(&shape).map_err(|_| value_error(format!("{} does not fit into {}", said(v.shape()), said(&shape))))?;
    fn go<T: Item>(a: &Array, at: &[usize], v: &Array, f: impl Fn(T, T) -> T) {
        let v = v.take::<T>();
        a.change(|d| {
            let d = T::all_mut(d);
            at.iter().zip(v).for_each(|(i, v)| d[*i] = f(d[*i], v));
        });
    }
    match (a.kind(), join) {
        (Kind::Bool, _) => go::<bool>(a, &at, &v, |_, v| v),
        (Kind::Int, None) => go::<i64>(a, &at, &v, |_, v| v),
        (Kind::Int, Some(f)) => go::<i64>(a, &at, &v, |a, b| f(a as f64, b as f64) as i64),
        (Kind::Float, None) => go::<f64>(a, &at, &v, |_, v| v),
        (Kind::Float, Some(f)) => go::<f64>(a, &at, &v, f),
    }
    Ok(())
}

/// `v` written over every place of `a`.
pub fn put(a: &Array, v: &Array, join: Option<Join>) -> Res<()> {
    match (a.kind(), join) {
        (Kind::Bool, _) => write::<bool>(a, v, |_, v| v),
        (Kind::Int, None) => write::<i64>(a, v, |_, v| v),
        (Kind::Int, Some(f)) => write::<i64>(a, v, move |a, b| f(a as f64, b as f64) as i64),
        (Kind::Float, None) => write::<f64>(a, v, |_, v| v),
        (Kind::Float, Some(f)) => write::<f64>(a, v, f),
    }
}

/// The places that are not 0, an array a dimension.
pub fn nonzero(a: &Array) -> Vec<Array> {
    let flags = a.to_bools();
    let shape = a.shape();
    let hits: Vec<usize> = (0..flags.len()).filter(|i| flags[*i]).collect();
    let mut step = flags.len().max(1);
    shape.iter().map(|n| {
        step /= (*n).max(1);
        Array::ints(hits.iter().map(|h| (h / step % n) as i64).collect(), &[hits.len()])
    }).collect()
}
