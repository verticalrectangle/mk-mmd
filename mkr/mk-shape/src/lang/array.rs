//! Arrays of any rank: numpy's meaning, views and all (a slice of an array is the same numbers, so writing to it writes
//! to the array). An array holds `f64`, `i64` or flags.

use std::cell::{Cell, Ref, RefCell};
use std::rc::Rc;
use std::thread::LocalKey;

use mk_base::pyjson;

use super::error::{Res, error, fail, type_error, value_error};
use super::value::{Owner, Value};

/// The most dimensions an array may have.
pub const RANK: usize = 8;

/// What an array holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    Bool,
    Int,
    Float,
}
impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Bool => "bool",
            Kind::Int => "int64",
            Kind::Float => "float64",
        }
    }
}

/// So many numbers lie in the array itself: a point needs no room of its own.
pub const FEW: usize = 4;

#[derive(Clone, Debug)]
pub enum Nums<T> {
    Few(u8, [T; FEW]),
    Many(Vec<T>),
}
impl<T: Copy + Default> Nums<T> {
    fn few(v: &[T]) -> Nums<T> {
        let mut few = [T::default(); FEW];
        few[..v.len()].copy_from_slice(v);
        Nums::Few(v.len() as u8, few)
    }
}
impl<T: Copy + Default> From<Vec<T>> for Nums<T> {
    fn from(v: Vec<T>) -> Nums<T> {
        if v.len() <= FEW { Nums::few(&v) } else { Nums::Many(v) }
    }
}
impl<T> std::ops::Deref for Nums<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        match self {
            Nums::Few(n, v) => &v[..*n as usize],
            Nums::Many(v) => v,
        }
    }
}
impl<T> std::ops::DerefMut for Nums<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        match self {
            Nums::Few(n, v) => &mut v[..*n as usize],
            Nums::Many(v) => v,
        }
    }
}

#[derive(Clone, Debug)]
pub enum Data {
    Bool(Nums<bool>),
    Int(Nums<i64>),
    Float(Nums<f64>),
}
impl Data {
    pub fn kind(&self) -> Kind {
        match self {
            Data::Bool(_) => Kind::Bool,
            Data::Int(_) => Kind::Int,
            Data::Float(_) => Kind::Float,
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Data::Bool(v) => v.len(),
            Data::Int(v) => v.len(),
            Data::Float(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn bytes(&self) -> usize {
        self.len() * if self.kind() == Kind::Bool { 1 } else { 8 }
    }
}

thread_local! {
    /// Bytes the arrays of this thread hold, and the most they may ([`super::Budget::memory`]).
    pub(super) static HELD: Cell<usize> = const { Cell::new(0) };
    pub(super) static MOST: Cell<usize> = const { Cell::new(usize::MAX) };
}

/// The numbers several views share.
#[derive(Debug)]
struct Buffer {
    owner: Owner,
    data: RefCell<Data>,
    bytes: usize,
}
impl Drop for Buffer {
    fn drop(&mut self) {
        let _ = HELD.try_with(|h| h.set(h.get().saturating_sub(self.bytes)));
        if self.bytes >= WORTH {
            match std::mem::replace(self.data.get_mut(), Data::Bool(Nums::Few(0, [false; FEW]))) {
                Data::Bool(Nums::Many(v)) => keep(v),
                Data::Int(Nums::Many(v)) => keep(v),
                Data::Float(Nums::Many(v)) => keep(v),
                _ => {}
            }
        }
    }
}

// Memory straight from the system is cleared page by page before it is written: for large arrays that takes longer than the
// sums. So the room of the last few large ones is used again.
/// Bytes from which room is worth keeping.
const WORTH: usize = 1 << 15;
/// So many of a kind, and none larger than so many bytes.
const KEPT: usize = 6;
const LARGEST: usize = 1 << 25;

fn keep<T: Item>(v: Vec<T>) {
    if v.len() * size_of::<T>() <= LARGEST {
        // a thread that ends may have none left
        let _ = T::kept().try_with(|k| {
            let mut k = k.borrow_mut();
            if k.len() == KEPT {
                k.remove(0);
            }
            k.push(v);
        });
    }
}
/// Room for `n` numbers, all to be written: what stands in it means nothing.
pub(super) fn fresh<T: Item>(n: usize) -> Vec<T> {
    if n * size_of::<T>() >= WORTH {
        let old = T::kept().with_borrow_mut(|k| k.iter().rposition(|v| v.len() >= n && v.len() / 4 <= n).map(|i| k.remove(i)));
        if let Some(mut v) = old {
            v.truncate(n);
            return v;
        }
    }
    vec![T::default(); n]
}

/// Room for so many numbers, or an error: ask before making an array whose size a file chose.
pub fn room(shape: &[usize]) -> Res<usize> {
    let n = shape.iter().try_fold(1usize, |a, b| a.checked_mul(*b)).filter(|n| *n < usize::MAX / 16);
    match n {
        Some(n) if HELD.get().saturating_add(n * 8) <= MOST.get() => Ok(n),
        _ => fail("MemoryError", format!("an array of {} is more than this file may hold", said(shape))),
    }
}
/// `120 x 3`
pub fn said(shape: &[usize]) -> String {
    if shape.is_empty() { "one number".into() } else { shape.iter().map(usize::to_string).collect::<Vec<_>>().join(" x ") }
}

/// Sizes or steps of the dimensions.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Dims<T> {
    n: u8,
    d: [T; RANK],
}
impl<T: Copy + Default> Dims<T> {
    pub fn of(v: &[T]) -> Dims<T> {
        let mut d = [T::default(); RANK];
        d[..v.len()].copy_from_slice(v);
        Dims { n: v.len() as u8, d }
    }
    pub fn push(&mut self, v: T) {
        self.d[self.n as usize] = v;
        self.n += 1;
    }
}
impl<T> std::ops::Deref for Dims<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.d[..self.n as usize]
    }
}
impl<T> std::ops::DerefMut for Dims<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.d[..self.n as usize]
    }
}
impl<T: std::fmt::Debug> std::fmt::Debug for Dims<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.d[..self.n as usize].fmt(f)
    }
}

pub type Shape = Dims<usize>;
pub type Steps = Dims<isize>;

/// The steps of an array whose numbers lie row after row.
fn rows(shape: &[usize]) -> Steps {
    let mut s = Steps::of(&[0isize; RANK][..shape.len()]);
    let mut step = 1;
    for i in (0..shape.len()).rev() {
        s[i] = step;
        step *= shape[i] as isize;
    }
    s
}

#[derive(Clone, Debug)]
pub struct Array {
    buf: Rc<Buffer>,
    from: usize,
    shape: Shape,
    steps: Steps,
}

/// An element type.
pub trait Item: Copy + Default + PartialEq + 'static {
    const KIND: Kind;
    fn all(d: &Data) -> &[Self];
    fn all_mut(d: &mut Data) -> &mut [Self];
    fn data(v: Nums<Self>) -> Data;
    fn value(self) -> Value;
    /// Room of arrays that are gone.
    fn kept() -> &'static LocalKey<RefCell<Vec<Vec<Self>>>>;
}
macro_rules! item { ($t:ty, $k:ident) => {
    impl Item for $t {
        const KIND: Kind = Kind::$k;
        fn all(d: &Data) -> &[$t] { if let Data::$k(v) = d { v } else { unreachable!("asked for its own kind") } }
        fn all_mut(d: &mut Data) -> &mut [$t] { if let Data::$k(v) = d { v } else { unreachable!("asked for its own kind") } }
        fn data(v: Nums<$t>) -> Data { Data::$k(v) }
        fn value(self) -> Value { Value::$k(self) }
        fn kept() -> &'static LocalKey<RefCell<Vec<Vec<$t>>>> {
            thread_local! { static KEPT: RefCell<Vec<Vec<$t>>> = const { RefCell::new(Vec::new()) } }
            &KEPT
        }
    }
} }
item!(bool, Bool);
item!(i64, Int);
item!(f64, Float);

/// Walks every place of `shape` in order, `n` step lists at a time; `f` gets the offsets of a run along the last
/// dimension, its length and its steps.
pub fn runs<const N: usize>(shape: &[usize], from: [usize; N], steps: [&[isize]; N], mut f: impl FnMut([usize; N], usize, [isize; N])) {
    let Some((&last, outer)) = shape.split_last() else {
        return f(from, 1, [0; N]);
    };
    if shape.contains(&0) {
        return;
    }
    let along = steps.map(|s| s[outer.len()]);
    let mut at = [0usize; RANK];
    let mut off = from.map(|o| o as isize);
    loop {
        f(off.map(|o| o as usize), last, along);
        let mut d = outer.len();
        loop {
            if d == 0 {
                return;
            }
            d -= 1;
            at[d] += 1;
            (0..N).for_each(|k| off[k] += steps[k][d]);
            if at[d] < outer[d] {
                break;
            }
            at[d] = 0;
            (0..N).for_each(|k| off[k] -= steps[k][d] * outer[d] as isize);
        }
    }
}

/// The shape two shapes meet in.
pub fn meet(a: &[usize], b: &[usize]) -> Res<Shape> {
    let n = a.len().max(b.len());
    let mut out = Shape::of(&[1usize; RANK][..n]);
    for i in 0..n {
        let x = if i + a.len() >= n { a[i + a.len() - n] } else { 1 };
        let y = if i + b.len() >= n { b[i + b.len() - n] } else { 1 };
        out[i] = match (x, y) {
            (x, y) if x == y => x,
            (1, y) => y,
            (x, 1) => x,
            _ => return fail("ValueError", format!("arrays of {} and {} do not fit each other", said(a), said(b))),
        };
    }
    Ok(out)
}

impl Array {
    // ---------------------------------------------------------------------------------------- making
    pub fn new(data: Data, shape: &[usize]) -> Array {
        assert_eq!(data.len(), shape.iter().product::<usize>(), "an array of another size than its numbers");
        assert!(shape.len() <= RANK, "an array of more than {RANK} dimensions");
        let bytes = data.bytes();
        HELD.set(HELD.get() + bytes);
        Array { buf: Rc::new(Buffer { owner: Owner::default(), data: RefCell::new(data), bytes }), from: 0, shape: Shape::of(shape), steps: rows(shape) }
    }
    pub fn from<T: Item>(v: Vec<T>, shape: &[usize]) -> Array {
        Array::new(T::data(v.into()), shape)
    }
    pub fn floats(v: Vec<f64>, shape: &[usize]) -> Array {
        Array::from(v, shape)
    }
    pub fn ints(v: Vec<i64>, shape: &[usize]) -> Array {
        Array::from(v, shape)
    }
    /// Of [`FEW`] numbers at most.
    #[inline]
    pub fn few<T: Item>(v: &[T], shape: &[usize]) -> Array {
        Array::new(T::data(Nums::few(v)), shape)
    }
    /// A list of a few floats, and how many: a point.
    #[inline]
    pub fn point(&self) -> Option<([f64; FEW], usize)> {
        let n = if self.shape.len() == 1 && self.shape[0] <= FEW { self.shape[0] } else { return None };
        let d = self.buf.data.borrow();
        let Data::Float(v) = &*d else { return None };
        let mut out = [0.0; FEW];
        if self.steps[0] == 1 {
            out[..n].copy_from_slice(&v[self.from..self.from + n]);
        } else {
            (0..n).for_each(|i| out[i] = v[(self.from as isize + i as isize * self.steps[0]) as usize]);
        }
        Some((out, n))
    }
    /// Rows of points.
    pub fn points<const N: usize>(v: &[[f64; N]]) -> Array {
        Array::floats(v.as_flattened().to_vec(), &[v.len(), N])
    }
    /// `np.asarray(v)`: numbers, and lists of lists of them, all of one shape.
    pub fn of(v: &Value) -> Res<Rc<Array>> {
        Ok(match v {
            Value::Array(a) => return Ok(a.clone()),
            Value::Float(x) => Rc::new(Array::few(&[*x], &[])),
            Value::Int(x) => Rc::new(Array::few(&[*x], &[])),
            Value::Bool(x) => Rc::new(Array::few(&[*x], &[])),
            Value::List(l) => Rc::new(Array::gather(&l.get())?),
            Value::Tuple(t) => Rc::new(Array::gather(t)?),
            Value::Range(_) | Value::Iter(_) => Rc::new(Array::gather(&v.items()?)?),
            v => return Err(type_error(format!("an array is made of numbers, not of {}", v.said()))),
        })
    }
    fn gather(v: &[Value]) -> Res<Array> {
        // the common case first: a list of plain numbers
        if v.iter().all(|x| matches!(x, Value::Float(_) | Value::Int(_))) {
            if (1..=FEW).contains(&v.len()) && v.iter().any(|x| matches!(x, Value::Float(_))) {
                let few: [f64; FEW] = std::array::from_fn(|i| v.get(i).and_then(Value::number).unwrap_or(0.0));
                return Ok(Array::few(&few[..v.len()], &[v.len()]));
            }
            room(&[v.len()])?;
            return Ok(if v.is_empty() || v.iter().any(|x| matches!(x, Value::Float(_))) {
                Array::floats(v.iter().map(|x| x.number().expect("seen above")).collect(), &[v.len()])
            } else {
                Array::ints(v.iter().map(|x| x.whole().expect("seen above")).collect(), &[v.len()])
            });
        }
        // rows of plain numbers, without an array for each
        let mut flat: Vec<f64> = Vec::new();
        let (mut width, mut whole, mut plain) = (None, true, true);
        for row in v {
            let mut put = |r: &[Value]| {
                let n = r.len();
                let ok = *width.get_or_insert(n) == n && r.iter().all(|x| matches!(x, Value::Float(_) | Value::Int(_)));
                if ok {
                    whole &= r.iter().all(|x| matches!(x, Value::Int(i) if i.unsigned_abs() < 1 << 53));
                    flat.extend(r.iter().map(|x| x.number().expect("seen above")));
                }
                ok
            };
            plain = match row {
                Value::Tuple(t) => put(t),
                Value::List(l) => put(&l.get()),
                _ => false,
            };
            if !plain {
                break;
            }
        }
        if let (true, Some(w)) = (plain, width) {
            room(&[v.len(), w])?;
            let shape = [v.len(), w];
            return Ok(if whole && w > 0 { Array::ints(flat.iter().map(|x| *x as i64).collect(), &shape) } else { Array::floats(flat, &shape) });
        }
        let parts = v.iter().map(Array::of).collect::<Res<Vec<_>>>()?;
        Array::stack(&parts)
    }
    /// Arrays of one shape as the rows of one.
    pub fn stack(parts: &[Rc<Array>]) -> Res<Array> {
        let inner = parts.first().map_or(Shape::of(&[]), |p| p.shape);
        if let Some((i, p)) = parts.iter().enumerate().find(|p| p.1.shape != inner) {
            return fail("ValueError", format!("the rows of an array are of one shape: row 0 is {}, row {i} is {}", said(&inner), said(&p.shape)));
        }
        if inner.len() == RANK {
            return fail("ValueError", format!("an array has at most {RANK} dimensions"));
        }
        let mut shape = Shape::of(&[parts.len()]);
        inner.iter().for_each(|n| shape.push(*n));
        room(&shape)?;
        let kind = parts.iter().map(|p| p.kind()).max().unwrap_or(Kind::Float);
        fn all<T: Item>(parts: &[Rc<Array>], shape: &[usize]) -> Array {
            let mut out: Vec<T> = Vec::with_capacity(shape.iter().product());
            parts.iter().for_each(|p| p.cast_kind(T::KIND).put_into(&mut out));
            Array::from(out, shape)
        }
        Ok(match kind {
            Kind::Bool => all::<bool>(parts, &shape),
            Kind::Int => all::<i64>(parts, &shape),
            Kind::Float => all::<f64>(parts, &shape),
        })
    }

    // ---------------------------------------------------------------------------------------- what it is
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn steps(&self) -> &[isize] {
        &self.steps
    }
    pub fn start(&self) -> usize {
        self.from
    }
    pub fn rank(&self) -> usize {
        self.shape.len()
    }
    pub fn size(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn kind(&self) -> Kind {
        self.buf.data.borrow().kind()
    }
    /// Its numbers lie one after another.
    pub fn is_flat(&self) -> bool {
        let mut step = 1;
        for i in (0..self.rank()).rev() {
            if self.shape[i] != 1 && self.steps[i] != step {
                return false;
            }
            step *= self.shape[i] as isize;
        }
        true
    }
    pub fn shares(&self, o: &Array) -> bool {
        Rc::ptr_eq(&self.buf, &o.buf)
    }

    // ---------------------------------------------------------------------------------------- reading
    /// Everything the views share, by its kind.
    pub fn with<R>(&self, f: impl FnOnce(&Data) -> R) -> R {
        f(&self.buf.data.borrow())
    }
    pub(super) fn held(&self) -> Ref<'_, Data> {
        self.buf.data.borrow()
    }
    /// Changes the shared numbers; the statement that made them is tied to the one that runs.
    pub(super) fn change<R>(&self, f: impl FnOnce(&mut Data) -> R) -> R {
        self.buf.owner.touch();
        f(&mut self.buf.data.borrow_mut())
    }
    fn put_into<T: Item>(&self, out: &mut Vec<T>) {
        self.with(|d| {
            let v = T::all(d);
            if self.is_flat() {
                out.extend_from_slice(&v[self.from..self.from + self.size()]);
                return;
            }
            runs(&self.shape, [self.from], [&self.steps], |[o], n, [s]| {
                out.extend((0..n as isize).map(|i| v[(o as isize + i * s) as usize]));
            });
        });
    }
    /// Its elements in order; it must hold this kind.
    pub fn take<T: Item>(&self) -> Vec<T> {
        let mut out = Vec::with_capacity(self.size());
        self.put_into(&mut out);
        out
    }
    /// The elements in order without a copy where they already lie so.
    pub fn read<T: Item, R>(&self, f: impl FnOnce(&[T]) -> R) -> R {
        if self.is_flat() { self.with(|d| f(&T::all(d)[self.from..self.from + self.size()])) } else { f(&self.take::<T>()) }
    }
    pub fn to_floats(&self) -> Vec<f64> {
        match self.kind() {
            Kind::Float => self.take(),
            Kind::Int => self.read(|v: &[i64]| v.iter().map(|x| *x as f64).collect()),
            Kind::Bool => self.read(|v: &[bool]| v.iter().map(|x| *x as u8 as f64).collect()),
        }
    }
    /// Whole numbers; a fraction is cut off.
    pub fn to_ints(&self) -> Vec<i64> {
        match self.kind() {
            Kind::Float => self.read(|v: &[f64]| v.iter().map(|x| *x as i64).collect()),
            Kind::Int => self.take(),
            Kind::Bool => self.read(|v: &[bool]| v.iter().map(|x| *x as i64).collect()),
        }
    }
    /// Which are not 0.
    pub fn to_bools(&self) -> Vec<bool> {
        match self.kind() {
            Kind::Float => self.read(|v: &[f64]| v.iter().map(|x| *x != 0.0).collect()),
            Kind::Int => self.read(|v: &[i64]| v.iter().map(|x| *x != 0).collect()),
            Kind::Bool => self.take(),
        }
    }
    /// The first element.
    pub fn first(&self) -> Value {
        self.at(self.from)
    }
    /// The element at a place of the shared numbers, not of this view: [`Array::row`] counts in the view.
    fn at(&self, i: usize) -> Value {
        self.with(|d| match d {
            Data::Bool(v) => Value::Bool(v[i]),
            Data::Int(v) => Value::Int(v[i]),
            Data::Float(v) => Value::Float(v[i]),
        })
    }
    /// Row i: a view, or the number of a flat list.
    pub fn row(&self, i: usize) -> Value {
        let from = (self.from as isize + self.steps[0] * i as isize) as usize;
        if self.rank() == 1 {
            return self.at(from);
        }
        self.view(from, &self.shape[1..], &self.steps[1..]).into()
    }
    /// The same numbers seen another way.
    pub fn view(&self, from: usize, shape: &[usize], steps: &[isize]) -> Array {
        Array { buf: self.buf.clone(), from, shape: Shape::of(shape), steps: Steps::of(steps) }
    }
    /// A number when it has no dimensions, else itself: what numpy's functions give.
    pub fn value(self) -> Value {
        if self.rank() == 0 { self.first() } else { self.into() }
    }
    pub fn same(&self, o: &Array) -> bool {
        self.shape == o.shape && if self.kind() == Kind::Int && o.kind() == Kind::Int { self.to_ints() == o.to_ints() } else { self.to_floats() == o.to_floats() }
    }

    // ---------------------------------------------------------------------------------------- another form
    pub fn copy(&self) -> Array {
        match self.kind() {
            Kind::Bool => Array::from(self.take::<bool>(), &self.shape),
            Kind::Int => Array::from(self.take::<i64>(), &self.shape),
            Kind::Float => Array::from(self.take::<f64>(), &self.shape),
        }
    }
    /// Itself, or its numbers as another kind.
    pub fn cast_kind(&self, k: Kind) -> Array {
        if self.kind() == k { self.clone() } else { self.cast(k) }
    }
    /// A copy of another kind.
    pub fn cast(&self, k: Kind) -> Array {
        match k {
            Kind::Bool => Array::from(self.to_bools(), &self.shape),
            Kind::Int => Array::from(self.to_ints(), &self.shape),
            Kind::Float => Array::from(self.to_floats(), &self.shape),
        }
    }
    /// The same numbers in order in another shape; one size may be -1.
    pub fn reshaped(&self, shape: &[i64]) -> Res<Array> {
        let n = self.size();
        let known: i64 = shape.iter().filter(|s| **s >= 0).product();
        let free = shape.iter().filter(|s| **s < 0).count();
        let fits = free <= 1 && shape.len() <= RANK && if free == 1 { known > 0 && n as i64 % known == 0 } else { known == n as i64 };
        if !fits {
            let want = shape.iter().map(i64::to_string).collect::<Vec<_>>().join(" x ");
            return Err(value_error(format!("{n} numbers ({}) cannot be {want}", said(&self.shape))));
        }
        let shape: Vec<usize> = shape.iter().map(|s| if *s < 0 { n / known as usize } else { *s as usize }).collect();
        if let Some(steps) = if self.is_flat() { Some(rows(&shape)) } else { self.resteps(&shape) } {
            return Ok(self.view(self.from, &shape, &steps));
        }
        let base = self.copy();
        Ok(base.view(base.from, &shape, &rows(&shape)))
    }
    /// The steps that show the same numbers in another shape, where there are such: whoever writes to `a[..., :3].reshape(-1, 3)`
    /// writes to `a`.
    fn resteps(&self, shape: &[usize]) -> Option<Steps> {
        let old: Vec<(usize, isize)> = self.shape.iter().copied().zip(self.steps.iter().copied()).filter(|d| d.0 != 1).collect();
        if self.size() == 0 {
            return Some(rows(shape));
        }
        let mut steps = Steps::of(&[0isize; RANK][..shape.len()]);
        let (mut i, mut k) = (0, 0);
        while i < old.len() && k < shape.len() {
            // the fewest dimensions of both that hold equally many
            let (mut j, mut l) = (i + 1, k + 1);
            let (mut a, mut b) = (old[i].0, shape[k]);
            while a != b {
                if b < a {
                    b *= shape[l];
                    l += 1;
                } else {
                    a *= old[j].0;
                    j += 1;
                }
            }
            if (i..j - 1).any(|d| old[d].1 != old[d + 1].0 as isize * old[d + 1].1) {
                return None;
            }
            let mut step = old[j - 1].1;
            for d in (k..l).rev() {
                steps[d] = step;
                step *= shape[d] as isize;
            }
            (i, k) = (j, l);
        }
        Some(steps)
    }
    /// numpy's `ravel`: its own numbers where they lie in a row, else a copy.
    pub fn raveled(&self) -> Array {
        let base = if self.is_flat() { self.clone() } else { self.copy() };
        let n = base.size();
        base.view(base.from, &[n], &[1])
    }
    /// Seen in a larger shape, its single rows repeated.
    pub fn spread(&self, shape: &[usize]) -> Res<Array> {
        let lead = shape.len().checked_sub(self.rank()).ok_or_else(|| self.unfit(shape))?;
        let mut steps = Steps::of(&[0isize; RANK][..shape.len()]);
        for i in 0..self.rank() {
            match (self.shape[i], shape[lead + i]) {
                (a, b) if a == b => steps[lead + i] = self.steps[i],
                (1, _) => {}
                _ => return Err(self.unfit(shape)),
            }
        }
        Ok(self.view(self.from, shape, &steps))
    }
    fn unfit(&self, shape: &[usize]) -> Box<super::error::Error> {
        value_error(format!("an array of {} does not spread over {}", said(&self.shape), said(shape)))
    }
    /// Its dimensions in another order.
    pub fn turned(&self, order: &[usize]) -> Array {
        let shape: Vec<usize> = order.iter().map(|i| self.shape[*i]).collect();
        let steps: Vec<isize> = order.iter().map(|i| self.steps[*i]).collect();
        self.view(self.from, &shape, &steps)
    }
    /// The dimension meant by a number that may count from the end.
    pub fn axis(&self, a: i64) -> Res<usize> {
        axis_of(a, self.rank())
    }
    /// With dimension `a` last.
    pub fn with_last(&self, a: usize) -> Array {
        let order: Vec<usize> = (0..self.rank()).filter(|i| *i != a).chain([a]).collect();
        self.turned(&order)
    }

    // ---------------------------------------------------------------------------------------- as text
    /// `array([[0, 1], [2, 3]])`
    pub fn repr(&self) -> String {
        fn put(a: &Array, from: usize, d: usize, out: &mut String) {
            if d == a.rank() {
                match a.at(from) {
                    // numpy writes 1. for 1.0
                    Value::Float(v) if v.fract() == 0.0 && v.abs() < 1e16 => out.push_str(&format!("{v:.0}.")),
                    Value::Float(v) => out.push_str(&pyjson::float(v)),
                    v => out.push_str(&v.repr()),
                }
                return;
            }
            out.push('[');
            let n = a.shape[d];
            for i in 0..n {
                if i > 0 {
                    out.push_str(", ");
                }
                if a.size() > 1000 && n > 6 && i == 3 {
                    out.push_str("...");
                } else if !(a.size() > 1000 && n > 6 && i > 3 && i < n - 3) {
                    put(a, (from as isize + a.steps[d] * i as isize) as usize, d + 1, out);
                } else {
                    out.truncate(out.len() - 2);
                }
            }
            out.push(']');
        }
        let mut out = String::from("array(");
        put(self, self.from, 0, &mut out);
        out.push(')');
        out
    }
}

pub fn axis_of(a: i64, rank: usize) -> Res<usize> {
    let i = if a < 0 { a + rank as i64 } else { a };
    if (0..rank as i64).contains(&i) { Ok(i as usize) } else { Err(error("AxisError", format!("there is no axis {a}: the array has {rank}"))) }
}

/// Numbers of one kind out of an array, an element at a time, spread over a shape: `f(a)` for every place, in order.
pub fn each<A: Item, R: Item>(a: &Array, mut f: impl FnMut(A) -> R) -> Array {
    let a = a.cast_kind(A::KIND);
    let out = a.read(|v: &[A]| v.iter().map(|x| f(*x)).collect::<Vec<R>>());
    Array::from(out, a.shape())
}

/// `f(a, b)` for every place of the shape two arrays meet in.
pub fn zip<A: Item, B: Item, R: Item>(a: &Array, b: &Array, f: impl Fn(A, B) -> R) -> Res<Array> {
    let shape = meet(a.shape(), b.shape())?;
    let n = room(&shape)?;
    let (a, b) = (a.cast_kind(A::KIND).spread(&shape)?, b.cast_kind(B::KIND).spread(&shape)?);
    let mut out: Vec<R> = Vec::with_capacity(n);
    a.with(|x| {
        b.with(|y| {
            let (x, y) = (A::all(x), B::all(y));
            runs(&shape, [a.from, b.from], [&a.steps, &b.steps], |[i, j], n, s| match s {
                [1, 1] => out.extend(x[i..i + n].iter().zip(&y[j..j + n]).map(|(a, b)| f(*a, *b))),
                [1, 0] => {
                    let b = y[j];
                    out.extend(x[i..i + n].iter().map(|a| f(*a, b)));
                }
                [0, 1] => {
                    let a = x[i];
                    out.extend(y[j..j + n].iter().map(|b| f(a, *b)));
                }
                [s, t] => out.extend((0..n as isize).map(|k| f(x[(i as isize + k * s) as usize], y[(j as isize + k * t) as usize]))),
            });
        });
    });
    Ok(Array::from(out, &shape))
}

/// Writes `from`, spread over `to`, into `to`'s places through `f(old, new)`.
pub fn write<T: Item>(to: &Array, from: &Array, f: impl Fn(T, T) -> T) -> Res<()> {
    let from = from.cast_kind(T::KIND);
    // the same numbers on both sides: read them all first
    let from = if from.shares(to) { from.copy() } else { from };
    let from = from.spread(to.shape()).map_err(|_| value_error(format!("{} does not fit into {}", said(from.shape()), said(to.shape()))))?;
    to.change(|d| {
        from.with(|s| {
            let (d, s) = (T::all_mut(d), T::all(s));
            runs(to.shape(), [to.from, from.from], [&to.steps, &from.steps], |[i, j], n, [si, sj]| {
                if (si, sj) == (1, 1) {
                    d[i..i + n].iter_mut().zip(&s[j..j + n]).for_each(|(a, b)| *a = f(*a, *b));
                } else {
                    for k in 0..n as isize {
                        let a = &mut d[(i as isize + k * si) as usize];
                        *a = f(*a, s[(j as isize + k * sj) as usize]);
                    }
                }
            });
        });
    });
    Ok(())
}
