//! Functions that only compute, run as typed code. A function called again and again, that works with numbers and points
//! and changes nothing (`smoothstep`, a frame along a stem, a leaf's bend), is compiled for the types it was called with:
//! numbers lie in registers instead of in values, a point is a few of them, what it calls is part of it.
//!
//! **Nothing in a file says so, and nothing it gives changes**: the operations are the interpreter's, in its order. Whatever
//! the code is not made for (another type, a division by zero, an index outside) ends it before it gave anything, and
//! since the function changes nothing the interpreter simply runs it from its start, errors and all.
//!
//! What a function reads from outside (names around it, fields of a record, entries of a dict) is read anew at each call,
//! once, with its type looked at.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use super::array::{Array, FEW, Kind as Of};
use super::ast::*;
use super::engine::Globals;
use super::native::Native;
use super::ops;
use super::value::{Func, Value};
use super::vm::Vm;
use super::words::Word;

/// So many calls before a function is worth it.
const OFTEN: u32 = 24;
/// Codes a function may have, each for other types.
const CODES: usize = 3;
const LONGEST: usize = 6000;
const DEEPEST: usize = 12;

/// What a definition knows of its code.
#[derive(Default)]
pub struct Quick {
    calls: Cell<u32>,
    /// Calls that no code was made for.
    missed: Cell<u32>,
    off: Cell<bool>,
    codes: RefCell<Vec<Rc<Code>>>,
}
impl std::fmt::Debug for Quick {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} codes", self.codes.borrow().len())
    }
}
impl Quick {
    #[inline]
    pub fn is_ready(&self) -> bool {
        if self.off.get() {
            return false;
        }
        let n = self.calls.get() + 1;
        self.calls.set(n);
        n >= OFTEN
    }
}

/// What a statement knows of the typed code that begins with it.
#[derive(Default)]
pub struct Stretch {
    calls: Cell<u32>,
    missed: Cell<u32>,
    off: Cell<bool>,
    codes: RefCell<Vec<Rc<(Code, usize)>>>,
}
impl Clone for Stretch {
    fn clone(&self) -> Stretch {
        Stretch::default()
    }
}
impl std::fmt::Debug for Stretch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} codes", self.codes.borrow().len())
    }
}
impl Stretch {
    #[inline]
    pub fn is_ready(&self) -> bool {
        if self.off.get() {
            return false;
        }
        let n = self.calls.get() + 1;
        self.calls.set(n);
        n >= OFTEN
    }
}
/// How a stretch of statements ends.
pub enum End {
    Next,
    Break,
    Continue,
    Return(Value),
}

/// Runs the first statements of a block that only compute and give names of the function their values: how many they were,
/// and how they ended. Nothing is written before all of them are done, so where the code is not made for something the
/// interpreter begins with the first of them. `None`: it has to.
pub fn stretch(vm: &mut Vm, body: &[Stmt]) -> Option<(usize, End)> {
    let s = &body[0].stretch;
    if !vm.may_skip() {
        return None;
    }
    let mut i = 0;
    loop {
        let code = match s.codes.borrow().get(i) {
            Some(c) => c.clone(),
            None => break,
        };
        i += 1;
        if let Some(e) = code.0.run_stretch(vm) {
            return Some((code.1, e));
        }
    }
    let missed = s.missed.get() + 1;
    s.missed.set(missed);
    if i < CODES && (i == 0 || missed > 8) {
        s.missed.set(0);
        match Maker::stretch(vm, body) {
            Some(c) => {
                let c = Rc::new(c);
                s.codes.borrow_mut().push(c.clone());
                return c.0.run_stretch(vm).map(|e| (c.1, e));
            }
            // for these types it cannot be; there may be others, but asking costs
            None => s.off.set(true),
        }
    } else if missed > 64 && missed > s.calls.get() / 4 {
        s.off.set(true);
    }
    None
}

/// Runs a function whose arguments lie in its slots; `None`: the interpreter has to.
pub fn call(vm: &mut Vm, f: &Rc<Func>, base: usize) -> Option<Value> {
    let q = &f.def.quick;
    if !vm.may_skip() {
        return None;
    }
    let mut i = 0;
    loop {
        let code = match q.codes.borrow().get(i) {
            Some(c) => c.clone(),
            None => break,
        };
        i += 1;
        if let Some(v) = code.run(vm, f, base) {
            return Some(v);
        }
    }
    let missed = q.missed.get() + 1;
    q.missed.set(missed);
    if i < CODES && (i == 0 || missed > 8) {
        q.missed.set(0);
        match Maker::make(vm, f, base) {
            Some(c) => {
                let c = Rc::new(c);
                q.codes.borrow_mut().push(c.clone());
                return c.run(vm, f, base);
            }
            None => q.off.set(true),
        }
    } else if missed > 64 && missed > q.calls.get() / 4 {
        q.off.set(true);
    }
    None
}

// ------------------------------------------------------------------------------------------------ the code
/// A register: of floats, of whole numbers, of things.
type R = u16;

#[derive(Clone, Copy, Debug)]
enum Op {
    Move(R, R),
    Add(R, R, R),
    Sub(R, R, R),
    Mul(R, R, R),
    Div(R, R, R),
    Neg(R, R),
    Abs(R, R),
    Square(R, R),
    /// Of less than 0 it is an error.
    Root(R, R),
    One(u8, R, R),
    Two(u8, R, R, R),
    /// What may fail: a power, `//`, `%`.
    Slow(Bin, R, R, R),
    /// Python's: the first of equal ones.
    Min(R, R, R),
    Max(R, R, R),
    MoveInt(R, R),
    AddInt(R, R, R),
    SubInt(R, R, R),
    MulInt(R, R, R),
    SlowInt(Bin, R, R, R),
    NegInt(R, R),
    AbsInt(R, R),
    MinInt(R, R, R),
    MaxInt(R, R, R),
    /// A whole number as a float, and back.
    Float(R, R),
    Trunc(R, R),
    Floor(R, R),
    Ceil(R, R),
    MoveAll(u8, R, R),
    Fill(u8, R, R),
    AddAll(u8, R, R, R),
    SubAll(u8, R, R, R),
    MulAll(u8, R, R, R),
    DivAll(u8, R, R, R),
    NegAll(u8, R, R),
    /// By one number.
    Scale(u8, R, R, R),
    Cross(R, R, R),
    Dot(u8, R, R, R),
    Length(u8, R, R),
    Unit(u8, R, R),
    Test(Cmp, R, R, R),
    TestInt(Cmp, R, R, R),
    Not(R, R),
    Jump(R),
    /// Where a whole number is not 0, or is.
    If(R, R),
    Unless(R, R),
    /// Where two floats stand so, or do not (a nan never does).
    IfTest(Cmp, R, R, R),
    UnlessTest(Cmp, R, R, R),
    IfInt(Cmp, R, R, R),
    UnlessInt(Cmp, R, R, R),
    Load(R),
    /// The nearest whole number, of two as near the even one.
    Near(R, R),
    /// A turn of a loop.
    Turn,
    Give(R),
}

/// Where something read lies.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Root {
    Argument(u16),
    /// Of the function in a register: a name it brought along, a default.
    Captured(R, u16),
    Default(R, u16),
    Global(R),
    Thing(R),
}
#[derive(Clone, Debug)]
enum Key {
    Itself,
    /// A field of a record, an entry of a dict.
    Field(Name),
    Entry(Value),
    /// A place in a list, a tuple, an array.
    Place(i64),
    /// The same, the place being in a register.
    At(R),
    /// An entry of a dict, or `None`: `d.get(key)`.
    Asked(Value),
    /// `len(x)`
    Count,
}
/// What it has to be, and where it goes.
#[derive(Clone, Debug)]
enum To {
    Float(R),
    Int(R),
    Flag(R),
    Point(u8, R),
    None,
    Thing(R),
    Func(R, Rc<Def>),
    Native(&'static Native),
}
struct Load {
    root: Root,
    key: Key,
    to: To,
}

/// What it gives, out of registers.
enum Out {
    None,
    Float(R),
    Int(R),
    Flag(R),
    Point(u8, R),
    Tuple(Vec<Out>),
    /// What stands in the code: a text.
    Lit(Value),
}
/// An end of the code.
enum Exit {
    Value(Out),
    /// Of a stretch: the names it gave, each with a register that says whether it did (none: always), and what comes then.
    Names(Vec<(u16, Option<R>, Out)>, fn() -> End),
}

struct Code {
    ops: Vec<Op>,
    loads: Vec<Load>,
    outs: Vec<Exit>,
    /// `@cached` functions whose one result it reads: where the function lies, and the register for what it gave.
    kept: Vec<(R, R)>,
    /// Registers that begin at 0.
    flags: Vec<R>,
    ones: Vec<fn(f64) -> f64>,
    twos: Vec<fn(f64, f64) -> f64>,
    /// The files' names it reads.
    globals: Vec<(Rc<Globals>, u32)>,
    registers: RefCell<Registers>,
}
struct Registers {
    floats: Vec<f64>,
    ints: Vec<i64>,
    things: Vec<Value>,
}

fn holds<T: PartialOrd>(c: Cmp, a: T, b: T) -> bool {
    match c {
        Cmp::Lt => a < b,
        Cmp::Le => a <= b,
        Cmp::Gt => a > b,
        Cmp::Ge => a >= b,
        Cmp::Eq => a == b,
        _ => a != b,
    }
}

impl Code {
    fn run(&self, vm: &mut Vm, f: &Rc<Func>, base: usize) -> Option<Value> {
        let mut r = self.registers.try_borrow_mut().ok()?;
        r.things[0] = Value::Func(f.clone());
        let Exit::Value(out) = &self.outs[self.start(vm, &mut r, base)? as usize] else { unreachable!("a function gives a value") };
        Some(out.value(&r.floats, &r.ints))
    }
    fn run_stretch(&self, vm: &mut Vm) -> Option<End> {
        let (base, f) = vm.running();
        let mut r = self.registers.try_borrow_mut().ok()?;
        r.things[0] = f.map_or(Value::None, Value::Func);
        let out = self.start(vm, &mut r, base)?;
        Some(match &self.outs[out as usize] {
            Exit::Value(v) => End::Return(v.value(&r.floats, &r.ints)),
            Exit::Names(names, end) => {
                for (slot, when, v) in names {
                    if when.is_none_or(|w| r.ints[w as usize] != 0) {
                        vm.put_slot(base + *slot as usize, v.value(&r.floats, &r.ints));
                    }
                }
                end()
            }
        })
    }
    fn start(&self, vm: &mut Vm, r: &mut Registers, base: usize) -> Option<R> {
        for (g, slot) in &self.globals {
            vm.note_global(g, *slot);
        }
        for (g, d) in &self.kept {
            let (g, slot) = &self.globals[*g as usize];
            let Value::Func(f) = g.get(*slot)? else { return None };
            r.things[*d as usize] = vm.kept_alone(f.cache.as_ref()?)?;
        }
        self.flags.iter().for_each(|f| r.ints[*f as usize] = 0);
        let mut turns = 0;
        let out = self.go(r, vm.slots(base), &mut turns);
        r.things.iter_mut().for_each(|t| *t = Value::None);
        vm.took(turns)?;
        out
    }

    fn go(&self, r: &mut Registers, args: &[Value], turns: &mut u64) -> Option<R> {
        let Registers { floats: f, ints: n, things } = r;
        let mut at = 0usize;
        macro_rules! f { ($i:expr) => { f[$i as usize] } }
        macro_rules! n { ($i:expr) => { n[$i as usize] } }
        // `k` numbers of `a` and `b` into `d`; a register is never half another's
        macro_rules! all { ($k:expr, $d:expr, $($a:ident),+ => $e:expr) => { for i in 0..$k as usize { $(let $a = f[$a as usize + i];)+ f[$d as usize + i] = $e; } } }
        loop {
            let op = self.ops[at];
            at += 1;
            match op {
                Op::Move(d, a) => f!(d) = f!(a),
                Op::Add(d, a, b) => f!(d) = f!(a) + f!(b),
                Op::Sub(d, a, b) => f!(d) = f!(a) - f!(b),
                Op::Mul(d, a, b) => f!(d) = f!(a) * f!(b),
                Op::Div(d, a, b) => {
                    if f!(b) == 0.0 {
                        return None;
                    }
                    f!(d) = f!(a) / f!(b);
                }
                Op::Neg(d, a) => f!(d) = -f!(a),
                Op::Abs(d, a) => f!(d) = f!(a).abs(),
                Op::Square(d, a) => f!(d) = f!(a) * f!(a),
                Op::Root(d, a) => {
                    if f!(a) < 0.0 {
                        return None;
                    }
                    f!(d) = f!(a).sqrt();
                }
                Op::One(k, d, a) => f!(d) = self.ones[k as usize](f!(a)),
                Op::Two(k, d, a, b) => f!(d) = self.twos[k as usize](f!(a), f!(b)),
                Op::Slow(op, d, a, b) => f!(d) = ops::floats(op, f!(a), f!(b)).ok()?,
                Op::Min(d, a, b) => f!(d) = if f!(b) < f!(a) { f!(b) } else { f!(a) },
                Op::Max(d, a, b) => f!(d) = if f!(b) > f!(a) { f!(b) } else { f!(a) },
                Op::MoveInt(d, a) => n!(d) = n!(a),
                Op::AddInt(d, a, b) => n!(d) = n!(a).checked_add(n!(b))?,
                Op::SubInt(d, a, b) => n!(d) = n!(a).checked_sub(n!(b))?,
                Op::MulInt(d, a, b) => n!(d) = n!(a).checked_mul(n!(b))?,
                Op::SlowInt(op, d, a, b) => match ops::ints(op, n!(a), n!(b)).ok()? {
                    Value::Int(v) => n!(d) = v,
                    _ => return None,
                },
                Op::NegInt(d, a) => n!(d) = n!(a).checked_neg()?,
                Op::AbsInt(d, a) => n!(d) = n!(a).checked_abs()?,
                Op::MinInt(d, a, b) => n!(d) = n!(a).min(n!(b)),
                Op::MaxInt(d, a, b) => n!(d) = n!(a).max(n!(b)),
                Op::Float(d, a) => f!(d) = n!(a) as f64,
                Op::Trunc(d, a) => n!(d) = whole(f!(a).trunc())?,
                Op::Floor(d, a) => n!(d) = whole(f!(a).floor())?,
                Op::Ceil(d, a) => n!(d) = whole(f!(a).ceil())?,
                Op::Near(d, a) => n!(d) = whole(mk_base::np::rint(f!(a)))?,
                Op::MoveAll(k, d, a) => all!(k, d, a => a),
                Op::Fill(k, d, a) => {
                    let a = f!(a);
                    (0..k as usize).for_each(|i| f[d as usize + i] = a);
                }
                Op::AddAll(k, d, a, b) => all!(k, d, a, b => a + b),
                Op::SubAll(k, d, a, b) => all!(k, d, a, b => a - b),
                Op::MulAll(k, d, a, b) => all!(k, d, a, b => a * b),
                Op::DivAll(k, d, a, b) => all!(k, d, a, b => a / b),
                Op::NegAll(k, d, a) => all!(k, d, a => -a),
                Op::Scale(k, d, a, s) => {
                    let s = f!(s);
                    all!(k, d, a => a * s);
                }
                Op::Cross(d, a, b) => {
                    let ([a, b, c], [x, y, z]) = ([f!(a), f!(a + 1), f!(a + 2)], [f!(b), f!(b + 1), f!(b + 2)]);
                    (f!(d), f!(d + 1), f!(d + 2)) = (b * z - c * y, c * x - a * z, a * y - b * x);
                }
                Op::Dot(k, d, a, b) => {
                    let mut s = 0.0;
                    (0..k as usize).for_each(|i| s += f[a as usize + i] * f[b as usize + i]);
                    f!(d) = s;
                }
                Op::Length(k, d, a) => {
                    let mut s = 0.0;
                    (0..k as usize).for_each(|i| s += f[a as usize + i] * f[a as usize + i]);
                    f!(d) = s.sqrt();
                }
                Op::Unit(k, d, a) => {
                    let mut s = 0.0;
                    (0..k as usize).for_each(|i| s += f[a as usize + i] * f[a as usize + i]);
                    let l = s.sqrt();
                    all!(k, d, a => if l > 0.0 { a / l } else { 0.0 });
                }
                Op::Test(c, d, a, b) => n!(d) = holds(c, f!(a), f!(b)) as i64,
                Op::TestInt(c, d, a, b) => n!(d) = holds(c, n!(a), n!(b)) as i64,
                Op::Not(d, a) => n!(d) = (n!(a) == 0) as i64,
                Op::Jump(to) => at = to as usize,
                Op::If(a, to) => if n!(a) != 0 { at = to as usize },
                Op::Unless(a, to) => if n!(a) == 0 { at = to as usize },
                Op::IfTest(c, a, b, to) => if holds(c, f!(a), f!(b)) { at = to as usize },
                Op::UnlessTest(c, a, b, to) => if !holds(c, f!(a), f!(b)) { at = to as usize },
                Op::IfInt(c, a, b, to) => if holds(c, n!(a), n!(b)) { at = to as usize },
                Op::UnlessInt(c, a, b, to) => if !holds(c, n!(a), n!(b)) { at = to as usize },
                Op::Load(k) => {
                    let l = &self.loads[k as usize];
                    let place;
                    let key = if let Key::At(i) = l.key {
                        place = Key::Place(n!(i));
                        &place
                    } else {
                        &l.key
                    };
                    let v = fetch(&l.root, key, args, &self.globals, things)?;
                    match (&l.to, v) {
                        (To::Float(d), Value::Float(v)) => f!(*d) = v,
                        (To::Int(d), Value::Int(v)) => n!(*d) = v,
                        (To::Flag(d), Value::Bool(v)) => n!(*d) = v as i64,
                        (To::Point(k, d), Value::Array(a)) => {
                            let (v, m) = a.point()?;
                            if m != *k as usize {
                                return None;
                            }
                            f[*d as usize..*d as usize + m].copy_from_slice(&v[..m]);
                        }
                        (To::None, Value::None) => {}
                        (To::Thing(d), v @ (Value::Record(_) | Value::Dict(_) | Value::List(_) | Value::Tuple(_) | Value::Array(_))) => things[*d as usize] = v,
                        (To::Func(d, def), Value::Func(g)) if Rc::ptr_eq(def, &g.def) => things[*d as usize] = Value::Func(g),
                        (To::Native(a), Value::Native(b)) if std::ptr::eq(*a, b) => {}
                        _ => return None,
                    }
                }
                Op::Turn => {
                    *turns += 1;
                    // a loop without an end is the interpreter's to stop
                    if *turns > 1 << 24 {
                        return None;
                    }
                }
                Op::Give(k) => return Some(k),
            }
        }
    }
}
fn whole(v: f64) -> Option<i64> {
    // nan is no whole number either
    (v.abs() < 9.2e18).then_some(v as i64)
}

impl Out {
    fn value(&self, f: &[f64], n: &[i64]) -> Value {
        match self {
            Out::None => Value::None,
            Out::Float(r) => Value::Float(f[*r as usize]),
            Out::Int(r) => Value::Int(n[*r as usize]),
            Out::Flag(r) => Value::Bool(n[*r as usize] != 0),
            Out::Point(k, r) => Array::few(&f[*r as usize..*r as usize + *k as usize], &[*k as usize]).into(),
            Out::Lit(v) => v.clone(),
            Out::Tuple(v) => Value::tuple(v.iter().map(|o| o.value(f, n)).collect()),
        }
    }
}

/// Reads one thing; `None`: it is not there, or asking for it would do something.
fn fetch(root: &Root, key: &Key, args: &[Value], globals: &[(Rc<Globals>, u32)], things: &[Value]) -> Option<Value> {
    let func = |r: &R| if let Value::Func(f) = &things[*r as usize] { Some(f) } else { None };
    let held;
    let of = match root {
        Root::Argument(i) => &args[*i as usize],
        Root::Thing(r) => &things[*r as usize],
        Root::Default(r, i) => &func(r)?.defaults[*i as usize],
        Root::Captured(r, i) => {
            held = func(r)?.captured[*i as usize].borrow().clone();
            &held
        }
        Root::Global(g) => {
            let (g, slot) = &globals[*g as usize];
            held = g.get(*slot)?;
            &held
        }
    };
    let of = if let Value::Cell(c) = of { &*c.borrow() } else { of };
    let place = |i: i64, n: usize| {
        let k = if i < 0 { i + n as i64 } else { i };
        (0..n as i64).contains(&k).then_some(k as usize)
    };
    match (key, of) {
        (Key::Itself, v) => Some(v.clone()),
        (Key::Field(n), Value::Record(r)) => r.get().named(n).cloned(),
        (Key::Entry(k), Value::Dict(d)) => {
            let d = d.get();
            if d.watch.is_some() { None } else { d.quiet(k).cloned() }
        }
        (Key::Asked(k), Value::Dict(d)) => {
            let d = d.get();
            if d.watch.is_some() { None } else { Some(d.quiet(k).cloned().unwrap_or(Value::None)) }
        }
        (Key::Count, Value::List(_) | Value::Tuple(_) | Value::Array(_) | Value::Dict(_)) => of.length().ok().map(Value::from),
        (Key::Place(i), Value::Tuple(t)) => Some(t[place(*i, t.len())?].clone()),
        (Key::Place(i), Value::List(l)) => {
            let l = l.get();
            Some(l[place(*i, l.len())?].clone())
        }
        (Key::Place(i), Value::Array(a)) if a.rank() > 0 => Some(a.row(place(*i, a.shape()[0])?)),
        _ => None,
    }
}

// ------------------------------------------------------------------------------------------------ making it
/// What an expression is, as far as it is known beforehand.
#[derive(Clone, Debug)]
enum Ty {
    Float(R),
    /// A float here, but in Python it may be a whole number (`max(x, 1)`): good for sums with floats, not to be given.
    Loose(R),
    Int(R),
    Flag(R),
    /// `true`: made here, so it may be given; else it is another's.
    Point(u8, R, bool),
    Lit(Value),
    Tuple(Vec<Ty>),
    Thing(R),
    Func(R, Rc<Def>),
    Native(&'static Native),
}

/// Jumps to be told where to.
enum Jumps {
    Always,
    At(Vec<usize>),
}

/// A function's body being compiled: the outermost, or one that is called in it.
struct Frame {
    /// None: the outermost of a file.
    def: Option<Rc<Def>>,
    /// The function itself, in a register of things.
    func: R,
    globals: Rc<Globals>,
    names: Vec<Option<Ty>>,
    /// Arguments not read yet.
    waiting: Vec<bool>,
    /// Where a name's numbers lie once and for all, by its type.
    homes: HashMap<(u16, u8), R>,
    /// What its `return`s give, and the jumps to its end; the outermost gives at once.
    gives: Option<Ty>,
    ends: Vec<usize>,
    /// By loop: the jumps out of it and to its next turn.
    loops: Vec<(Vec<usize>, Vec<usize>)>,
}

struct Maker<'a> {
    args: &'a [Value],
    ops: Vec<Op>,
    loads: Vec<Load>,
    outs: Vec<Exit>,
    kept: Vec<(R, R)>,
    flags: Vec<R>,
    ones: Vec<fn(f64) -> f64>,
    twos: Vec<fn(f64, f64) -> f64>,
    globals: Vec<(Rc<Globals>, u32)>,
    floats: Vec<f64>,
    ints: Vec<i64>,
    /// What the things are now: their fields say what types to expect.
    things: Vec<Value>,
    /// What was read before, on every way here.
    read: Vec<(Root, String, Ty)>,
    frames: Vec<Frame>,
    /// Nothing before this place is changed any more: a jump goes there.
    fixed: usize,
    /// Registers of names: they change.
    homes: Vec<(u8, R)>,
    /// Of a stretch: the names it gives values, and those it may, with what says whether it did.
    gives: Option<Names>,
    /// Whether what is compiled may not be reached: within an `if`, a loop.
    deep: usize,
}
#[derive(Clone, Default)]
struct Names {
    surely: Vec<u16>,
    maybe: Vec<(u16, R, Ty)>,
}

fn kind_of(t: &Ty) -> Option<u8> {
    Some(match t {
        Ty::Float(_) => 0,
        Ty::Int(_) => 1,
        Ty::Flag(_) => 2,
        Ty::Loose(_) => 3,
        Ty::Point(n, ..) => 10 + n,
        _ => return None,
    })
}
fn alike(a: &Ty, b: &Ty) -> bool {
    match (a, b) {
        (Ty::Float(a), Ty::Float(b)) | (Ty::Int(a), Ty::Int(b)) | (Ty::Flag(a), Ty::Flag(b)) | (Ty::Loose(a), Ty::Loose(b)) | (Ty::Thing(a), Ty::Thing(b)) => a == b,
        (Ty::Point(n, a, _), Ty::Point(m, b, _)) => n == m && a == b,
        (Ty::Lit(a), Ty::Lit(b)) => a.is(b) && a.type_name() == b.type_name(),
        (Ty::Tuple(a), Ty::Tuple(b)) => a.len() == b.len() && a.iter().zip(b).all(|(a, b)| alike(a, b)),
        (Ty::Func(a, _), Ty::Func(b, _)) => a == b,
        (Ty::Native(a), Ty::Native(b)) => std::ptr::eq(*a, *b),
        _ => false,
    }
}

impl<'a> Maker<'a> {
    fn new(args: &'a [Value], func: Value) -> Maker<'a> {
        Maker {
            args, ops: Vec::new(), loads: Vec::new(), outs: Vec::new(), kept: Vec::new(), flags: Vec::new(), ones: Vec::new(), twos: Vec::new(), globals: Vec::new(), floats: Vec::new(),
            ints: Vec::new(), things: vec![func], read: Vec::new(), frames: Vec::new(), fixed: 0, homes: Vec::new(), gives: None, deep: 0,
        }
    }
    fn code(self) -> Option<Code> {
        if self.ops.len() > LONGEST || self.floats.len().max(self.ints.len()) > R::MAX as usize - 8 {
            return None;
        }
        let things = vec![Value::None; self.things.len()];
        Some(Code {
            ops: self.ops, loads: self.loads, outs: self.outs, kept: self.kept, flags: self.flags, ones: self.ones, twos: self.twos, globals: self.globals,
            registers: RefCell::new(Registers { floats: self.floats, ints: self.ints, things }),
        })
    }

    /// As many of these statements as only compute, and how many they are.
    fn stretch(vm: &Vm, body: &[Stmt]) -> Option<(Code, usize)> {
        let (base, f) = vm.running();
        let args = vm.slots(base);
        let globals = f.as_ref().map_or_else(|| vm.globals.clone(), |f| f.globals.clone());
        let mut m = Maker::new(args, f.map_or(Value::None, Value::Func));
        let n = args.len();
        m.frames.push(Frame { def: None, func: 0, globals, names: vec![None; n], waiting: vec![true; n], homes: HashMap::new(), gives: None, ends: Vec::new(), loops: Vec::new() });
        m.gives = Some(Names::default());
        let mut done = 0;
        let mut on = true;
        // up to here all is well: jumps, reads and names as they were
        let mut good = None;
        for s in body {
            m.fixed = m.ops.len();
            let was = (m.ops.len(), m.loads.len(), m.outs.len(), m.kept.len(), m.read.len());
            let f = m.frame();
            let names = (f.names.clone(), f.waiting.clone());
            let gives = m.gives.clone();
            let went = m.stmt(s).filter(|_| m.names_given().is_some());
            match went {
                Some(goes) => {
                    done += 1;
                    on = goes;
                    good = Some(());
                    if !goes {
                        break;
                    }
                }
                None => {
                    m.frames.truncate(1);
                    m.deep = 0;
                    m.ops.truncate(was.0);
                    m.loads.truncate(was.1);
                    m.outs.truncate(was.2);
                    m.kept.truncate(was.3);
                    m.read.truncate(was.4);
                    m.gives = gives;
                    let f = m.frame();
                    (f.names, f.waiting) = names;
                    f.loops.clear();
                    f.ends.clear();
                    break;
                }
            }
        }
        good?;
        if on {
            let names = m.names_given()?;
            m.outs.push(Exit::Names(names, || End::Next));
            m.ops.push(Op::Give(m.outs.len() as R - 1));
        }
        // what the interpreter does as quickly
        let work = m.ops.iter().filter(|o| !matches!(o, Op::Load(_) | Op::Move(..) | Op::MoveInt(..) | Op::MoveAll(..) | Op::Give(_))).count();
        if work < 3 {
            return None;
        }
        m.code().map(|c| (c, done))
    }
    /// The names a stretch gave so far, out of registers; `None`: one of them is another's thing.
    fn names_given(&self) -> Option<Vec<(u16, Option<R>, Out)>> {
        let gives = self.gives.as_ref()?;
        let names = &self.frames[0].names;
        let mut points = Vec::new();
        let mut all = Vec::new();
        for s in &gives.surely {
            match &names[*s as usize] {
                Some(t) => all.push((*s, None, out(t, &mut points)?)),
                None => {
                    let mut m = gives.maybe.iter().filter(|m| m.0 == *s);
                    let (_, flag, t) = m.next()?;
                    if m.next().is_some() {
                        return None;
                    }
                    all.push((*s, Some(*flag), out(t, &mut points)?));
                }
            }
        }
        points.sort_unstable();
        points.windows(2).all(|w| w[0] != w[1]).then_some(all)
    }

    fn make(vm: &Vm, f: &Rc<Func>, base: usize) -> Option<Code> {
        let mut m = Maker::new(vm.slots(base), Value::Func(f.clone()));
        let def = f.def.clone();
        if !def.plain || def.cached || !def.cells.is_empty() {
            return None;
        }
        let (n, k) = (def.locals.len(), def.params.len());
        m.frames.push(Frame {
            def: Some(def.clone()), func: 0, globals: f.globals.clone(), names: vec![None; n], waiting: (0..n).map(|i| i < k).collect(), homes: HashMap::new(), gives: None, ends: Vec::new(), loops: Vec::new(),
        });
        if m.block(&def.body)? {
            m.outs.push(Exit::Value(Out::None));
            m.ops.push(Op::Give(m.outs.len() as R - 1));
        }
        m.code()
    }

    // ---------------------------------------------------------------------------------------- registers
    fn frame(&mut self) -> &mut Frame {
        self.frames.last_mut().expect("one at least")
    }
    fn floats(&mut self, n: u8) -> R {
        let r = self.floats.len();
        self.floats.resize(r + n as usize, 0.0);
        r as R
    }
    fn int(&mut self) -> R {
        self.ints.push(0);
        self.ints.len() as R - 1
    }
    /// A number that stands in the code.
    fn number(&mut self, v: f64) -> R {
        // its own register: nothing writes there
        self.floats.push(v);
        self.floats.len() as R - 1
    }
    fn whole(&mut self, v: i64) -> R {
        self.ints.push(v);
        self.ints.len() as R - 1
    }
    fn put(&mut self, op: Op) {
        self.ops.push(op);
    }
    fn here(&mut self) -> R {
        self.fixed = self.ops.len();
        self.ops.len() as R
    }
    fn land(&mut self, at: &[usize]) {
        let to = self.here();
        for i in at {
            match &mut self.ops[*i] {
                Op::Jump(t) | Op::If(_, t) | Op::Unless(_, t) | Op::IfTest(_, _, _, t) | Op::UnlessTest(_, _, _, t) | Op::IfInt(_, _, _, t) | Op::UnlessInt(_, _, _, t) => *t = to,
                o => unreachable!("{o:?} is no jump"),
            }
        }
    }
    /// As a float.
    fn float(&mut self, t: &Ty) -> Option<R> {
        Some(match t {
            Ty::Float(r) | Ty::Loose(r) => *r,
            Ty::Int(r) => {
                let d = self.floats(1);
                self.put(Op::Float(d, *r));
                d
            }
            Ty::Lit(Value::Float(v)) => self.number(*v),
            Ty::Lit(Value::Int(v)) => self.number(*v as f64),
            _ => return None,
        })
    }
    fn as_int(&mut self, t: &Ty) -> Option<R> {
        Some(match t {
            Ty::Int(r) => *r,
            Ty::Lit(Value::Int(v)) => self.whole(*v),
            _ => return None,
        })
    }
    /// A number in a register of its type.
    fn settled(&mut self, t: Ty) -> Ty {
        match t {
            Ty::Lit(Value::Float(v)) => Ty::Float(self.number(v)),
            Ty::Lit(Value::Int(v)) => Ty::Int(self.whole(v)),
            Ty::Lit(Value::Bool(v)) => Ty::Flag(self.whole(v as i64)),
            Ty::Tuple(v) => Ty::Tuple(v.into_iter().map(|t| self.settled(t)).collect()),
            t => t,
        }
    }
    /// Copies a value into registers of the same type.
    fn copy(&mut self, from: &Ty, to: &Ty) -> Option<()> {
        // the step before may write there at once
        if self.ops.len() > self.fixed {
            let own = |r: &R, k: u8| !self.homes.contains(&(k, *r));
            let done = match (self.ops.last_mut(), from, to) {
                (Some(op), Ty::Float(a) | Ty::Loose(a), Ty::Float(b) | Ty::Loose(b)) if own(a, 0) => aim(op, *a, *b, 0),
                (Some(op), Ty::Point(n, a, _), Ty::Point(_, b, _)) if own(a, 0) => aim(op, *a, *b, *n),
                _ => false,
            };
            if done {
                return Some(());
            }
        }
        match (from, to) {
            (Ty::Float(a) | Ty::Loose(a), Ty::Float(b) | Ty::Loose(b)) => self.put(Op::Move(*b, *a)),
            (Ty::Int(a), Ty::Int(b)) | (Ty::Flag(a), Ty::Flag(b)) => self.put(Op::MoveInt(*b, *a)),
            (Ty::Point(n, a, _), Ty::Point(m, b, _)) if n == m => self.put(Op::MoveAll(*n, *b, *a)),
            (Ty::Tuple(a), Ty::Tuple(b)) if a.len() == b.len() => {
                self.fixed = self.ops.len();
                for (a, b) in a.iter().zip(b) {
                    self.copy(a, b)?;
                    self.fixed = self.ops.len();
                }
            }
            (a, b) if alike(a, b) => {}
            _ => return None,
        }
        Some(())
    }
    /// Registers of its own for a value of this type.
    fn room(&mut self, t: &Ty) -> Ty {
        match t {
            Ty::Float(_) => Ty::Float(self.floats(1)),
            Ty::Loose(_) => Ty::Loose(self.floats(1)),
            Ty::Int(_) => Ty::Int(self.int()),
            Ty::Flag(_) => Ty::Flag(self.int()),
            Ty::Point(n, _, fresh) => Ty::Point(*n, self.floats(*n), *fresh),
            Ty::Tuple(v) => Ty::Tuple(v.iter().map(|t| self.room(t)).collect()),
            t => t.clone(),
        }
    }

    // ---------------------------------------------------------------------------------------- reading
    fn load(&mut self, root: Root, key: Key) -> Option<Ty> {
        let name = format!("{key:?}");
        // what stands in a register may have changed
        let again = !matches!(key, Key::At(_));
        if let Some(r) = self.read.iter().find(|r| again && r.0 == root && r.1 == name) {
            return Some(r.2.clone());
        }
        let sample = Key::Place(0);
        let v = fetch(&root, if let Key::At(_) = key { &sample } else { &key }, self.args, &self.globals, &self.things)?;
        let (to, ty) = match v {
            Value::Float(_) => {
                let r = self.floats(1);
                (To::Float(r), Ty::Float(r))
            }
            Value::Int(_) => {
                let r = self.int();
                (To::Int(r), Ty::Int(r))
            }
            Value::Bool(_) => {
                let r = self.int();
                (To::Flag(r), Ty::Flag(r))
            }
            Value::None => (To::None, Ty::Lit(Value::None)),
            Value::Native(n) => (To::Native(n), Ty::Native(n)),
            Value::Array(ref a) if a.kind() == Of::Float && a.rank() == 1 && (1..=FEW).contains(&a.size()) => {
                let n = a.size() as u8;
                let r = self.floats(n);
                (To::Point(n, r), Ty::Point(n, r, false))
            }
            Value::Func(ref f) => {
                let (r, def) = (self.things.len() as R, f.def.clone());
                self.things.push(v.clone());
                (To::Func(r, def.clone()), Ty::Func(r, def))
            }
            Value::Record(_) | Value::Dict(_) | Value::List(_) | Value::Tuple(_) | Value::Array(_) => {
                let r = self.things.len() as R;
                self.things.push(v);
                (To::Thing(r), Ty::Thing(r))
            }
            _ => return None,
        };
        self.loads.push(Load { root: root.clone(), key, to });
        self.put(Op::Load(self.loads.len() as R - 1));
        if again {
            self.read.push((root, name, ty.clone()));
        }
        Some(ty)
    }
    fn name(&mut self, v: Var) -> Option<Ty> {
        let func = self.frame().func;
        match v {
            Var::Local(s) => {
                if self.frame().waiting[s as usize] {
                    return self.load(Root::Argument(s), Key::Itself);
                }
                self.frame().names[s as usize].clone()
            }
            Var::Captured(i) => self.load(Root::Captured(func, i), Key::Itself),
            Var::Global(s) => {
                let g = self.frame().globals.clone();
                let i = match self.globals.iter().position(|x| Rc::ptr_eq(&x.0, &g) && x.1 == s) {
                    Some(i) => i,
                    None => {
                        self.globals.push((g, s));
                        self.globals.len() - 1
                    }
                };
                self.load(Root::Global(i as R), Key::Itself)
            }
        }
    }
    fn set(&mut self, slot: u16, t: Ty) -> Option<()> {
        let t = self.settled(t);
        if self.frames.len() == 1 && self.gives.is_some() {
            // a name an inner function shares is not this one's alone
            if let Some(Value::Cell(_)) = self.args.get(slot as usize) {
                return None;
            }
            let unknown = self.frame().names[slot as usize].is_none();
            let gives = self.gives.as_mut()?;
            if !gives.surely.contains(&slot) {
                gives.surely.push(slot);
            }
            if self.deep > 0 && unknown {
                self.set_home(slot, t.clone())?;
                let own = self.frame().names[slot as usize].clone()?;
                let known = self.gives.as_ref()?.maybe.iter().find(|m| m.0 == slot && alike(&m.2, &own)).map(|m| m.1);
                let flag = match known {
                    Some(f) => f,
                    None => {
                        let f = self.int();
                        self.flags.push(f);
                        self.gives.as_mut()?.maybe.push((slot, f, own));
                        f
                    }
                };
                let one = self.whole(1);
                self.put(Op::MoveInt(flag, one));
                self.fixed = self.ops.len();
                return Some(());
            }
        }
        self.set_home(slot, t)
    }
    fn set_home(&mut self, slot: u16, t: Ty) -> Option<()> {
        self.frame().waiting[slot as usize] = false;
        let Some(kind) = kind_of(&t) else {
            // its parts may be names' own registers, which change
            let kept = if let Ty::Tuple(_) = t {
                let own = self.room(&t);
                self.copy(&t, &own)?;
                own
            } else {
                t
            };
            self.frame().names[slot as usize] = Some(kept);
            return Some(());
        };
        let home = match self.frame().homes.get(&(slot, kind)) {
            Some(r) => match &t {
                Ty::Float(_) => Ty::Float(*r),
                Ty::Loose(_) => Ty::Loose(*r),
                Ty::Int(_) => Ty::Int(*r),
                Ty::Flag(_) => Ty::Flag(*r),
                Ty::Point(n, _, fresh) => Ty::Point(*n, *r, *fresh),
                _ => unreachable!("it has a kind"),
            },
            None => {
                let own = self.room(&t);
                let (bank, r, n) = match &own {
                    Ty::Float(r) | Ty::Loose(r) => (0, *r, 1),
                    Ty::Int(r) | Ty::Flag(r) => (1, *r, 1),
                    Ty::Point(n, r, _) => (0, *r, *n),
                    _ => unreachable!("it has a kind"),
                };
                (0..n as R).for_each(|i| self.homes.push((bank, r + i)));
                self.frame().homes.insert((slot, kind), r);
                own
            }
        };
        self.copy(&t, &home)?;
        self.frame().names[slot as usize] = Some(home);
        Some(())
    }

    // ---------------------------------------------------------------------------------------- statements
    /// Whether what comes after it is reached.
    fn block(&mut self, body: &[Stmt]) -> Option<bool> {
        for s in body {
            if !self.stmt(s)? {
                return Some(false);
            }
        }
        Some(true)
    }
    fn stmt(&mut self, s: &Stmt) -> Option<bool> {
        if self.ops.len() > LONGEST {
            return None;
        }
        match &s.kind {
            Do::Expr(Expr { kind: Kind::Const(_), .. }) | Do::Pass => {}
            Do::Assign(targets, e) => {
                let [t] = &targets[..] else { return None };
                let v = self.expr(e)?;
                // two names of one point: what is given of it would not be one thing any more
                let v = if let (Kind::Name(..), Ty::Point(n, r, _)) = (&e.kind, &v) { Ty::Point(*n, *r, false) } else { v };
                self.assign(t, v)?;
            }
            Do::Update(Target::Name(Var::Local(s), ..), op, e) => {
                let (a, b) = (self.name(Var::Local(*s))?, self.expr(e)?);
                if matches!(a, Ty::Point(..) | Ty::Tuple(_) | Ty::Thing(_)) || matches!(b, Ty::Point(..) | Ty::Tuple(_) | Ty::Thing(_)) {
                    return None;
                }
                let v = self.binary(*op, a, b)?;
                self.set(*s, v)?;
            }
            Do::Return(e) => {
                let v = match e {
                    Some(e) => self.expr(e)?,
                    None => Ty::Lit(Value::None),
                };
                self.give(v)?;
                return Some(false);
            }
            Do::If(test, a, b) => {
                // arguments one way changes are read on both
                let mut changed = Vec::new();
                assigned(a, &mut changed);
                assigned(b, &mut changed);
                for s in changed {
                    // one without a value yet stays so where it gets none
                    if self.frame().waiting[s as usize] {
                        if let Some(t) = self.name(Var::Local(s)) {
                            self.fixed = self.ops.len();
                            self.set(s, t)?;
                        }
                    }
                }
                // the second half of an `and` may not have been read where the other way begins
                let before = self.read.len();
                let half = matches!(&bare(test).kind, Kind::Bool(..) | Kind::Unary(..));
                let to_else = self.jump(test, false)?;
                if let Jumps::Always = to_else {
                    return self.block(b);
                }
                let Jumps::At(to_else) = to_else else { unreachable!("asked above") };
                if to_else.is_empty() {
                    return self.block(a);
                }
                let read = if half { before } else { self.read.len() };
                let (names, waiting) = (self.frame().names.clone(), self.frame().waiting.clone());
                self.deep += 1;
                let on = self.block(a)?;
                let mut to_end = Vec::new();
                if on && !b.is_empty() {
                    self.put(Op::Jump(0));
                    to_end.push(self.ops.len() - 1);
                }
                self.read.truncate(read);
                let f = self.frame();
                let (then, waited) = (std::mem::replace(&mut f.names, names), std::mem::replace(&mut f.waiting, waiting));
                self.land(&to_else);
                let other = self.block(b)?;
                self.deep -= 1;
                self.read.truncate(read);
                self.land(&to_end);
                match (on, other) {
                    (false, false) => return Some(false),
                    (true, false) => {
                        let f = self.frame();
                        (f.names, f.waiting) = (then, waited);
                    }
                    (false, true) => {}
                    (true, true) => {
                        let f = self.frame();
                        for (i, (a, wa)) in then.into_iter().zip(waited).enumerate() {
                            if f.waiting[i] && wa {
                                continue;
                            }
                            f.names[i] = match (a, f.names[i].take()) {
                                (Some(Ty::Point(n, r, x)), Some(Ty::Point(m, q, y))) if n == m && r == q => Some(Ty::Point(n, r, x && y)),
                                (Some(a), Some(b)) if alike(&a, &b) && !f.waiting[i] && !wa => Some(a),
                                _ => None,
                            };
                            f.waiting[i] = false;
                        }
                    }
                }
            }
            Do::For(l, body, other) if other.is_empty() && l.tests.is_empty() => {
                let (Target::Name(Var::Local(slot), ..), Kind::Call(c)) = (&l.target, &l.over.kind) else { return None };
                let Kind::Const(Value::Native(n)) = &c.func.kind else { return None };
                if n.name != "range" || !c.named.is_empty() || c.spread || !(1..=3).contains(&c.args.len()) {
                    return None;
                }
                let mut r = Vec::new();
                for a in &c.args {
                    let t = self.expr(a)?;
                    r.push(self.as_int(&t)?);
                }
                let step = if let Some(e) = c.args.get(2) {
                    let Kind::Const(Value::Int(s)) = &e.kind else { return None };
                    if *s == 0 {
                        return None;
                    }
                    *s
                } else {
                    1
                };
                let (from, to) = if r.len() == 1 { (self.whole(0), r[0]) } else { (r[0], r[1]) };
                // counted by itself: the file may change its own name for it
                let (i, end) = (self.int(), self.int());
                self.put(Op::MoveInt(end, to));
                self.put(Op::MoveInt(i, from));
                let by = self.whole(step);
                self.looped(body, |m| {
                    m.put(Op::UnlessInt(if step > 0 { Cmp::Lt } else { Cmp::Gt }, i, end, 0));
                    let out = m.ops.len() - 1;
                    m.set(*slot, Ty::Int(i))?;
                    Some(vec![out])
                }, |m| m.put(Op::AddInt(i, i, by)), &[*slot])?;
            }
            Do::While(test, body, other) if other.is_empty() => {
                self.looped(body, |m| match m.jump(test, false)? {
                    Jumps::Always => None,
                    Jumps::At(v) => Some(v),
                }, |_| (), &[])?;
            }
            Do::Break | Do::Continue if self.frames.len() == 1 && self.gives.is_some() && self.frame().loops.is_empty() => {
                // of the loop around the stretch
                let names = self.names_given()?;
                self.outs.push(Exit::Names(names, if matches!(s.kind, Do::Break) { || End::Break } else { || End::Continue }));
                self.put(Op::Give(self.outs.len() as R - 1));
                return Some(false);
            }
            Do::Break => {
                self.put(Op::Jump(0));
                let at = self.ops.len() - 1;
                self.frame().loops.last_mut()?.0.push(at);
                return Some(false);
            }
            Do::Continue => {
                self.put(Op::Jump(0));
                let at = self.ops.len() - 1;
                self.frame().loops.last_mut()?.1.push(at);
                return Some(false);
            }
            _ => return None,
        }
        Some(true)
    }
    /// `head` gives the jumps out of the loop, `next` readies the turn after.
    fn looped(&mut self, body: &[Stmt], head: impl FnOnce(&mut Self) -> Option<Vec<usize>>, next: impl FnOnce(&mut Self), more: &[u16]) -> Option<()> {
        let mut changed = more.to_vec();
        assigned(body, &mut changed);
        // arguments it changes are read before it
        for s in &changed {
            if self.frame().waiting[*s as usize] {
                if let Some(t) = self.name(Var::Local(*s)) {
                    self.fixed = self.ops.len();
                    self.set(*s, t)?;
                }
            }
        }
        // a name has one type all through it
        let before: Vec<Option<Ty>> = changed.iter().map(|s| self.frame().names[*s as usize].clone()).collect();
        let (waiting, read) = (self.frame().waiting.clone(), self.read.len());
        let top = self.here();
        self.put(Op::Turn);
        let mut out = head(self)?;
        self.frame().loops.push((Vec::new(), Vec::new()));
        self.deep += 1;
        let on = self.block(body)?;
        self.deep -= 1;
        let (breaks, goes) = self.frame().loops.pop().expect("pushed above");
        // where it goes on from the middle a name has to be what it is at the end
        let steady = |m: &mut Self| changed.iter().zip(&before).all(|(s, b)| match (b, &m.frame().names[*s as usize]) {
            (Some(b), Some(n)) => alike(b, n),
            (Some(_), None) => false,
            (None, _) => true,
        });
        if on && !steady(self) || !goes.is_empty() && !on {
            return None;
        }
        self.land(&goes);
        next(self);
        self.put(Op::Jump(top));
        out.extend(breaks);
        self.land(&out);
        self.read.truncate(read);
        let f = self.frame();
        f.waiting = waiting;
        for (s, b) in changed.iter().zip(before) {
            f.names[*s as usize] = b;
        }
        Some(())
    }
    fn assign(&mut self, t: &Target, v: Ty) -> Option<()> {
        match t {
            Target::Name(Var::Local(s), ..) => self.set(*s, v),
            Target::Tuple(parts, None, _) => {
                let v: Vec<Ty> = match v {
                    Ty::Tuple(v) => v,
                    Ty::Point(n, r, _) => (0..n as R).map(|i| Ty::Float(r + i)).collect(),
                    Ty::Thing(r) => (0..parts.len() as i64).map(|i| self.load(Root::Thing(r), Key::Place(i))).collect::<Option<_>>()?,
                    _ => return None,
                };
                if v.len() != parts.len() {
                    return None;
                }
                // `x, y = y, x`: all are read before one is written
                let v = Ty::Tuple(v);
                let v = self.settled(v);
                let own = self.room(&v);
                self.copy(&v, &own)?;
                let Ty::Tuple(own) = own else { unreachable!("made above") };
                parts.iter().zip(own).try_for_each(|(p, v)| {
                    self.fixed = self.ops.len();
                    self.assign(p, v)
                })
            }
            _ => None,
        }
    }
    fn give(&mut self, v: Ty) -> Option<()> {
        let v = self.settled(v);
        if self.frames.len() == 1 {
            let mut points = Vec::new();
            let out = out(&v, &mut points)?;
            points.sort_unstable();
            if points.windows(2).any(|w| w[0] == w[1]) {
                return None;
            }
            self.outs.push(Exit::Value(out));
            self.put(Op::Give(self.outs.len() as R - 1));
            return Some(());
        }
        match self.frame().gives.clone() {
            None => {
                let own = self.room(&v);
                self.copy(&v, &own)?;
                self.frame().gives = Some(own);
            }
            Some(own) => {
                self.copy(&v, &own)?;
                if let Some(old) = &mut self.frame().gives {
                    stale(old, &v);
                }
            }
        }
        self.put(Op::Jump(0));
        let at = self.ops.len() - 1;
        self.frame().ends.push(at);
        Some(())
    }

    // ---------------------------------------------------------------------------------------- tests
    /// Jumps where the truth of `e` is `when`.
    fn jump(&mut self, e: &Expr, when: bool) -> Option<Jumps> {
        match &e.kind {
            Kind::Plain(e, _) => return self.jump(e, when),
            Kind::Unary(Un::Not, a) => return self.jump(a, !when),
            // `a and b` is false where either is; `a or b` true
            Kind::Bool(all, v) if *all != when => {
                let mut at = Vec::new();
                for e in v {
                    match self.jump(e, when)? {
                        Jumps::Always => {
                            if at.is_empty() {
                                return Some(Jumps::Always);
                            }
                            self.put(Op::Jump(0));
                            at.push(self.ops.len() - 1);
                            return Some(Jumps::At(at));
                        }
                        Jumps::At(v) => at.extend(v),
                    }
                }
                return Some(Jumps::At(at));
            }
            Kind::Bool(_, v) => {
                let (last, first) = v.split_last()?;
                let read = self.read.len();
                let mut past = Vec::new();
                for e in first {
                    match self.jump(e, !when)? {
                        Jumps::Always => {
                            self.land(&past);
                            self.read.truncate(read);
                            return Some(Jumps::At(Vec::new()));
                        }
                        Jumps::At(v) => past.extend(v),
                    }
                }
                let r = self.jump(last, when)?;
                let r = match r {
                    Jumps::Always if !past.is_empty() => {
                        self.put(Op::Jump(0));
                        Jumps::At(vec![self.ops.len() - 1])
                    }
                    r => r,
                };
                self.land(&past);
                self.read.truncate(read);
                return Some(r);
            }
            Kind::Compare(a, rest) => {
                if let [(op, b)] = &rest[..] && !matches!(op, Cmp::In | Cmp::NotIn) {
                    let (a, b) = (self.expr(a)?, self.expr(b)?);
                    match self.test(*op, &a, &b)? {
                        Tested::Known(k) => return Some(if k == when { Jumps::Always } else { Jumps::At(Vec::new()) }),
                        Tested::Floats(a, b) => self.put(if when { Op::IfTest(*op, a, b, 0) } else { Op::UnlessTest(*op, a, b, 0) }),
                        Tested::Ints(a, b) => self.put(if when { Op::IfInt(*op, a, b, 0) } else { Op::UnlessInt(*op, a, b, 0) }),
                    }
                    return Some(Jumps::At(vec![self.ops.len() - 1]));
                }
            }
            _ => {}
        }
        let t = self.expr(e)?;
        let known = |k: bool| Some(if k == when { Jumps::Always } else { Jumps::At(Vec::new()) });
        match t {
            Ty::Lit(v) => return known(v.truthy().ok()?),
            Ty::Tuple(v) => return known(!v.is_empty()),
            Ty::Func(..) | Ty::Native(_) => return known(true),
            Ty::Int(r) | Ty::Flag(r) => self.put(if when { Op::If(r, 0) } else { Op::Unless(r, 0) }),
            Ty::Float(r) | Ty::Loose(r) => {
                let zero = self.number(0.0);
                self.put(if when { Op::IfTest(Cmp::Ne, r, zero, 0) } else { Op::UnlessTest(Cmp::Ne, r, zero, 0) });
            }
            Ty::Point(..) | Ty::Thing(_) => return None,
        }
        Some(Jumps::At(vec![self.ops.len() - 1]))
    }
    fn test(&mut self, op: Cmp, a: &Ty, b: &Ty) -> Option<Tested> {
        let none = |t: &Ty| matches!(t, Ty::Lit(Value::None));
        if matches!(op, Cmp::Is | Cmp::IsNot) {
            // only for `is None`: whether two numbers are one is no question for a file
            return (none(a) || none(b)).then_some(Tested::Known((none(a) && none(b)) == (op == Cmp::Is)));
        }
        if matches!(op, Cmp::In | Cmp::NotIn) {
            return None;
        }
        if let (Ty::Lit(a), Ty::Lit(b)) = (a, b) {
            return ops::compare(op, a, b).ok()?.truthy().ok().map(Tested::Known);
        }
        if let (Ty::Int(_) | Ty::Lit(Value::Int(_)), Ty::Int(_) | Ty::Lit(Value::Int(_))) = (a, b) {
            return Some(Tested::Ints(self.as_int(a)?, self.as_int(b)?));
        }
        Some(Tested::Floats(self.float(a)?, self.float(b)?))
    }

    // ---------------------------------------------------------------------------------------- expressions
    fn expr(&mut self, e: &Expr) -> Option<Ty> {
        match &e.kind {
            Kind::Plain(e, _) => self.expr(e),
            Kind::Const(v @ (Value::Float(_) | Value::Int(_) | Value::Bool(_) | Value::None | Value::Str(_))) => Some(Ty::Lit(v.clone())),
            Kind::Const(Value::Native(n)) => Some(Ty::Native(n)),
            Kind::Name(v, _) => self.name(*v),
            Kind::Tuple(v) => v.iter().map(|e| self.held(e)).collect::<Option<_>>().map(Ty::Tuple),
            Kind::Unary(op, a) => {
                let a = self.expr(a)?;
                match (op, a) {
                    (Un::Not, Ty::Lit(v)) => Some(Ty::Lit((!v.truthy().ok()?).into())),
                    (Un::Not, Ty::Int(r) | Ty::Flag(r)) => {
                        let d = self.int();
                        self.put(Op::Not(d, r));
                        Some(Ty::Flag(d))
                    }
                    (Un::Neg | Un::Pos, Ty::Lit(v @ (Value::Int(_) | Value::Float(_)))) => ops::unary(*op, &v).ok().map(Ty::Lit),
                    (Un::Neg, Ty::Float(r)) => Some(Ty::Float(self.one(r, Op::Neg))),
                    (Un::Neg, Ty::Loose(r)) => Some(Ty::Loose(self.one(r, Op::Neg))),
                    (Un::Neg, Ty::Int(r)) => {
                        let d = self.int();
                        self.put(Op::NegInt(d, r));
                        Some(Ty::Int(d))
                    }
                    (Un::Neg, Ty::Point(n, r, _)) => {
                        let d = self.floats(n);
                        self.put(Op::NegAll(n, d, r));
                        Some(Ty::Point(n, d, true))
                    }
                    (Un::Pos, t @ (Ty::Float(_) | Ty::Int(_))) => Some(t),
                    _ => None,
                }
            }
            Kind::Binary(op, b) => {
                let a = self.held(&b[0])?;
                let b = self.expr(&b[1])?;
                self.binary(*op, a, b)
            }
            Kind::Compare(a, rest) => {
                let [(op, b)] = &rest[..] else {
                    // a < b <= c: each asked, for asking changes nothing
                    let mut x = self.expr(a)?;
                    let mut all: Option<R> = None;
                    for (op, b) in &rest[..] {
                        let y = self.expr(b)?;
                        let d = self.int();
                        match self.test(*op, &x, &y)? {
                            Tested::Known(k) => {
                                let k = self.whole(k as i64);
                                self.put(Op::MoveInt(d, k));
                            }
                            Tested::Floats(a, b) => self.put(Op::Test(*op, d, a, b)),
                            Tested::Ints(a, b) => self.put(Op::TestInt(*op, d, a, b)),
                        }
                        all = Some(match all {
                            None => d,
                            Some(a) => {
                                let e = self.int();
                                self.put(Op::MinInt(e, a, d));
                                e
                            }
                        });
                        x = y;
                    }
                    return all.map(Ty::Flag);
                };
                let (a, b) = (self.expr(a)?, self.expr(b)?);
                if let (Cmp::In | Cmp::NotIn, Ty::Tuple(v)) = (op, &b) {
                    let mut all = self.whole(0);
                    for t in v {
                        let d = self.int();
                        match self.test(Cmp::Eq, &a, t)? {
                            Tested::Known(k) => {
                                let k = self.whole(k as i64);
                                self.put(Op::MoveInt(d, k));
                            }
                            Tested::Floats(a, b) => self.put(Op::Test(Cmp::Eq, d, a, b)),
                            Tested::Ints(a, b) => self.put(Op::TestInt(Cmp::Eq, d, a, b)),
                        }
                        let e = self.int();
                        self.put(Op::MaxInt(e, all, d));
                        all = e;
                    }
                    if *op == Cmp::NotIn {
                        let d = self.int();
                        self.put(Op::Not(d, all));
                        all = d;
                    }
                    return Some(Ty::Flag(all));
                }
                let d = self.int();
                match self.test(*op, &a, &b)? {
                    Tested::Known(k) => return Some(Ty::Lit(k.into())),
                    Tested::Floats(a, b) => self.put(Op::Test(*op, d, a, b)),
                    Tested::Ints(a, b) => self.put(Op::TestInt(*op, d, a, b)),
                }
                Some(Ty::Flag(d))
            }
            // `a or b`: the first where it counts as true
            Kind::Bool(all, v) => {
                let [a, b] = &v[..] else { return None };
                let a = self.expr(a)?;
                let a = self.settled(a);
                let own = self.room(&a);
                self.copy(&a, &own)?;
                let to_end = match own {
                    Ty::Float(r) => {
                        let zero = self.number(0.0);
                        if *all { Op::UnlessTest(Cmp::Ne, r, zero, 0) } else { Op::IfTest(Cmp::Ne, r, zero, 0) }
                    }
                    Ty::Int(r) | Ty::Flag(r) => if *all { Op::Unless(r, 0) } else { Op::If(r, 0) },
                    _ => return None,
                };
                self.put(to_end);
                let at = self.ops.len() - 1;
                self.fixed = self.ops.len();
                let read = self.read.len();
                let b = self.expr(b)?;
                let b = self.settled(b);
                if kind_of(&b) != kind_of(&own) {
                    return None;
                }
                self.copy(&b, &own)?;
                self.read.truncate(read);
                self.land(&[at]);
                Some(own)
            }
            Kind::If(b) => {
                let before = self.read.len();
                let half = matches!(&bare(&b[1]).kind, Kind::Bool(..) | Kind::Unary(..));
                let to_else = match self.jump(&b[1], false)? {
                    Jumps::Always => return self.expr(&b[2]),
                    Jumps::At(v) if v.is_empty() => return self.expr(&b[0]),
                    Jumps::At(v) => v,
                };
                let read = if half { before } else { self.read.len() };
                let a = self.expr(&b[0])?;
                let a = self.settled(a);
                let own = self.room(&a);
                self.copy(&a, &own)?;
                self.put(Op::Jump(0));
                let at = self.ops.len() - 1;
                self.read.truncate(read);
                self.land(&to_else);
                let b = self.expr(&b[2])?;
                let b = self.settled(b);
                if kind_of(&own).is_some() && kind_of(&b) != kind_of(&own) {
                    return None;
                }
                self.copy(&b, &own)?;
                self.read.truncate(read);
                self.land(&[at]);
                let mut own = own;
                stale(&mut own, &b);
                Some(own)
            }
            Kind::Attr(of, w, n) => {
                let of = self.expr(of)?;
                match of {
                    Ty::Thing(r) => match &self.things[r as usize] {
                        Value::Record(_) => self.load(Root::Thing(r), Key::Field(n.clone())),
                        _ => None,
                    },
                    Ty::Point(k, r, _) => {
                        if let Some(i) = [Word::at_x, Word::at_y, Word::at_z, Word::at_w].iter().position(|x| x == w) {
                            return (k >= 2 && i < k as usize).then(|| Ty::Float(r + i as R));
                        }
                        if *w == Word::length && k >= 2 {
                            let d = self.floats(1);
                            self.put(Op::Length(k, d, r));
                            return Some(Ty::Float(d));
                        }
                        None
                    }
                    _ => None,
                }
            }
            Kind::Item(b) => {
                let (of, key) = (self.expr(&b[0])?, self.expr(&b[1]));
                match (of, key) {
                    (Ty::Point(n, r, _), Some(Ty::Lit(Value::Int(i)))) => {
                        let i = if i < 0 { i + n as i64 } else { i };
                        (0..n as i64).contains(&i).then(|| Ty::Float(r + i as R))
                    }
                    (Ty::Tuple(v), Some(Ty::Lit(Value::Int(i)))) => {
                        let i = if i < 0 { i + v.len() as i64 } else { i };
                        v.get(usize::try_from(i).ok()?).cloned()
                    }
                    (Ty::Thing(r), Some(Ty::Lit(Value::Int(i)))) if !matches!(self.things[r as usize], Value::Dict(_) | Value::Record(_)) => self.load(Root::Thing(r), Key::Place(i)),
                    (Ty::Thing(r), Some(Ty::Int(i))) if !matches!(self.things[r as usize], Value::Dict(_) | Value::Record(_)) => self.load(Root::Thing(r), Key::At(i)),
                    (Ty::Thing(r), Some(Ty::Lit(k @ Value::Str(_)))) if matches!(self.things[r as usize], Value::Dict(_)) => self.load(Root::Thing(r), Key::Entry(k)),
                    _ => None,
                }
            }
            Kind::Call(c) => self.call(c),
            _ => None,
        }
    }
    /// An operand that is kept while the next one is found: no name changes in between, so it stays where it is.
    fn held(&mut self, e: &Expr) -> Option<Ty> {
        self.expr(e)
    }
    fn one(&mut self, a: R, f: impl FnOnce(R, R) -> Op) -> R {
        let d = self.floats(1);
        self.put(f(d, a));
        d
    }
    fn binary(&mut self, op: Bin, a: Ty, b: Ty) -> Option<Ty> {
        if let (Ty::Lit(a), Ty::Lit(b)) = (&a, &b) {
            return ops::binary(op, a, b).ok().filter(|v| matches!(v, Value::Int(_) | Value::Float(_))).map(Ty::Lit);
        }
        // points
        let point = |t: &Ty| if let Ty::Point(n, ..) = t { Some(*n) } else { None };
        if let Some(n) = point(&a).or(point(&b)) {
            let d = self.floats(n);
            if let (Bin::Mul, Some(_), None) | (Bin::Mul, None, Some(_)) = (op, point(&a), point(&b)) {
                let (p, s) = if point(&a).is_some() { (&a, &b) } else { (&b, &a) };
                let (Ty::Point(_, p, _), s) = (p, self.float(s)?) else { return None };
                self.put(Op::Scale(n, d, *p, s));
                return Some(Ty::Point(n, d, true));
            }
            let mut all = |t: &Ty| match t {
                Ty::Point(m, r, _) => (*m == n).then_some(*r),
                t => {
                    let s = self.float(t)?;
                    let r = self.floats(n);
                    self.put(Op::Fill(n, r, s));
                    Some(r)
                }
            };
            let (a, b) = (all(&a)?, all(&b)?);
            self.put(match op {
                Bin::Add => Op::AddAll(n, d, a, b),
                Bin::Sub => Op::SubAll(n, d, a, b),
                Bin::Mul => Op::MulAll(n, d, a, b),
                Bin::Div => Op::DivAll(n, d, a, b),
                Bin::Mat => {
                    self.put(Op::Dot(n, d, a, b));
                    return Some(Ty::Float(d));
                }
                _ => return None,
            });
            return Some(Ty::Point(n, d, true));
        }
        let int = |t: &Ty| matches!(t, Ty::Int(_) | Ty::Lit(Value::Int(_)));
        if int(&a) && int(&b) && op != Bin::Div {
            if op == Bin::Pow && !matches!(b, Ty::Lit(Value::Int(0..))) {
                return None;
            }
            let (a, b, d) = (self.as_int(&a)?, self.as_int(&b)?, self.int());
            self.put(match op {
                Bin::Add => Op::AddInt(d, a, b),
                Bin::Sub => Op::SubInt(d, a, b),
                Bin::Mul => Op::MulInt(d, a, b),
                Bin::Mat => return None,
                op => Op::SlowInt(op, d, a, b),
            });
            return Some(Ty::Int(d));
        }
        let loose = |t: &Ty| matches!(t, Ty::Loose(_));
        // where neither is surely a float the sum may be a whole number
        let unsure = (loose(&a) && (loose(&b) || int(&b))) || (loose(&b) && int(&a));
        if unsure && !matches!(op, Bin::Add | Bin::Sub | Bin::Mul | Bin::Div) {
            return None;
        }
        let two = matches!(b, Ty::Lit(Value::Int(2))) || matches!(b, Ty::Lit(Value::Float(2.0)));
        let x = self.float(&a)?;
        if op == Bin::Pow && two && !unsure {
            return Some(Ty::Float(self.one(x, Op::Square)));
        }
        let y = self.float(&b)?;
        let d = self.floats(1);
        self.put(match op {
            Bin::Add => Op::Add(d, x, y),
            Bin::Sub => Op::Sub(d, x, y),
            Bin::Mul => Op::Mul(d, x, y),
            Bin::Div => Op::Div(d, x, y),
            Bin::Pow | Bin::Floor | Bin::Mod => Op::Slow(op, d, x, y),
            _ => return None,
        });
        Some(if unsure && op != Bin::Div { Ty::Loose(d) } else { Ty::Float(d) })
    }

    // ---------------------------------------------------------------------------------------- calls
    fn call(&mut self, c: &Call) -> Option<Ty> {
        if c.spread {
            return None;
        }
        if let Kind::Attr(of, w, _) = &c.func.kind {
            // d.get(key), d.get(key, default)
            if let (Word::get, [Expr { kind: Kind::Const(k @ Value::Str(_)), .. }, more @ ..], true) = (*w, &c.args[..], c.named.is_empty() && c.args.len() < 3) {
                let Ty::Thing(r) = self.expr(of)? else { return None };
                if !matches!(self.things[r as usize], Value::Dict(_)) {
                    return None;
                }
                let v = self.load(Root::Thing(r), Key::Asked(k.clone()))?;
                return match (v, more) {
                    (Ty::Lit(Value::None), [d]) => self.expr(d),
                    (v, _) => Some(v),
                };
            }
            if let Some(Ty::Point(n, r, _)) = self.point_of(of)? {
                return self.method(n, r, *w, c);
            }
        }
        match self.expr(&c.func)? {
            Ty::Func(r, def) => self.inner(r, def, c),
            Ty::Native(n) => self.native(n, c),
            _ => None,
        }
    }
    /// What a method is asked of, where that is a point. The outer `None`: it cannot be compiled.
    fn point_of(&mut self, e: &Expr) -> Option<Option<Ty>> {
        // anything else is read again as the function it is: once more changes nothing
        self.expr(e).map(|t| matches!(t, Ty::Point(..)).then_some(t))
    }
    fn method(&mut self, n: u8, r: R, w: Word, c: &Call) -> Option<Ty> {
        if !c.named.is_empty() || n < 2 {
            return None;
        }
        match (w, &c.args[..]) {
            (Word::normalized, []) => {
                let d = self.floats(n);
                self.put(Op::Unit(n, d, r));
                Some(Ty::Point(n, d, true))
            }
            (Word::copy, []) => {
                let d = self.floats(n);
                self.put(Op::MoveAll(n, d, r));
                Some(Ty::Point(n, d, true))
            }
            (Word::dot | Word::cross, [b]) => {
                let Ty::Point(m, b, _) = self.expr(b)? else { return None };
                if m != n {
                    return None;
                }
                if w == Word::dot {
                    let d = self.floats(1);
                    self.put(Op::Dot(n, d, r, b));
                    return Some(Ty::Float(d));
                }
                if n != 3 {
                    return None;
                }
                let d = self.floats(3);
                self.put(Op::Cross(d, r, b));
                Some(Ty::Point(3, d, true))
            }
            (Word::lerp, [b, t]) => {
                let Ty::Point(m, b, _) = self.expr(b)? else { return None };
                let t = self.expr(t)?;
                let t = self.float(&t)?;
                if m != n {
                    return None;
                }
                let (one, left) = (self.number(1.0), self.floats(1));
                self.put(Op::Sub(left, one, t));
                let (x, y, d) = (self.floats(n), self.floats(n), self.floats(n));
                self.put(Op::Scale(n, x, r, left));
                self.put(Op::Scale(n, y, b, t));
                self.put(Op::AddAll(n, d, x, y));
                Some(Ty::Point(n, d, true))
            }
            _ => None,
        }
    }
    /// A function of the file, in the middle of this one.
    fn inner(&mut self, func: R, def: Rc<Def>, c: &Call) -> Option<Ty> {
        // one result, kept: a table
        if def.cached && def.params.is_empty() && c.args.is_empty() && c.named.is_empty() {
            let g = self.loads.iter().find_map(|l| match (&l.root, &l.to) {
                (Root::Global(g), To::Func(r, _)) if *r == func => Some(*g),
                _ => None,
            })?;
            if let Some(k) = self.kept.iter().find(|k| k.0 == g) {
                return Some(Ty::Thing(k.1));
            }
            let Value::Func(f) = &self.things[func as usize] else { return None };
            let v = f.cache.as_ref()?.borrow().alone()?;
            if !matches!(v, Value::List(_) | Value::Tuple(_) | Value::Dict(_) | Value::Record(_) | Value::Array(_)) {
                return None;
            }
            self.things.push(v);
            let d = self.things.len() as R - 1;
            self.kept.push((g, d));
            return Some(Ty::Thing(d));
        }
        if !def.plain || def.cached || def.class || !def.cells.is_empty() || self.frames.len() > DEEPEST || self.frames.iter().any(|f| f.def.as_ref().is_some_and(|d| Rc::ptr_eq(d, &def))) || c.args.len() > def.params.len() {
            return None;
        }
        let mut given: Vec<Option<Ty>> = vec![None; def.params.len()];
        for (g, e) in given.iter_mut().zip(&c.args) {
            *g = Some(self.held(e)?);
        }
        for (n, e) in &c.named {
            let i = def.params.iter().position(|p| Some(&p.name) == n.as_ref())?;
            let v = self.held(e)?;
            if given[i].replace(v).is_some() {
                return None;
            }
        }
        let Value::Func(f) = &self.things[func as usize] else { return None };
        let globals = f.globals.clone();
        let mut defaults = 0;
        for (g, p) in given.iter_mut().zip(&def.params) {
            let own = p.default.is_some().then(|| {
                defaults += 1;
                defaults - 1
            });
            if g.is_none() {
                *g = Some(self.load(Root::Default(func, own?), Key::Itself)?);
            }
        }
        let n = def.locals.len();
        self.frames.push(Frame { def: Some(def.clone()), func, globals, names: vec![None; n], waiting: vec![false; n], homes: HashMap::new(), gives: None, ends: Vec::new(), loops: Vec::new() });
        let mut changed = Vec::new();
        assigned(&def.body, &mut changed);
        for (i, g) in given.into_iter().enumerate() {
            let g = self.settled(g?);
            // one it never changes stays where the caller has it
            if changed.contains(&(i as u16)) {
                self.fixed = self.ops.len();
                self.set(i as u16, g)?;
            } else {
                let g = if let Ty::Point(n, r, _) = g { Ty::Point(n, r, false) } else { g };
                self.frame().names[i] = Some(g);
            }
        }
        // a turn of the budget, as a call of the interpreter's is
        self.put(Op::Turn);
        self.fixed = self.ops.len();
        let read = self.read.len();
        // a last `return` needs no way to the end
        let (last, first) = def.body.split_last()?;
        let mut on = true;
        for s in first {
            on = on && self.stmt(s)?;
        }
        let v = match (&last.kind, on) {
            (Do::Return(Some(e)), true) if self.frame().ends.is_empty() => Some(self.expr(e)?),
            (_, true) => {
                if self.stmt(last)? {
                    self.give(Ty::Lit(Value::None))?;
                }
                None
            }
            (_, false) => None,
        };
        let f = self.frames.pop().expect("pushed above");
        Some(match v {
            Some(v) => v,
            None => {
                self.land(&f.ends);
                // what is read on one way only is not read on the other
                self.read.truncate(read);
                f.gives?
            }
        })
    }
    fn native(&mut self, n: &'static Native, c: &Call) -> Option<Ty> {
        if !c.named.is_empty() {
            return None;
        }
        // np.array([x, y, z])
        if let ("np.array", [Kind::List(v) | Kind::Tuple(v)]) = (n.name, &c.args.iter().map(|a| &bare(a).kind).collect::<Vec<_>>()[..]) {
            if !(1..=FEW).contains(&v.len()) {
                return None;
            }
            let v: Vec<Ty> = v.iter().map(|e| self.held(e)).collect::<Option<_>>()?;
            if !v.iter().any(|t| matches!(t, Ty::Float(_) | Ty::Lit(Value::Float(_)))) || v.iter().any(|t| matches!(t, Ty::Flag(_) | Ty::Lit(Value::Bool(_)))) {
                return None;
            }
            let from: Vec<R> = v.iter().map(|t| self.float(t)).collect::<Option<_>>()?;
            let d = self.floats(v.len() as u8);
            from.into_iter().enumerate().for_each(|(i, a)| self.put(Op::Move(d + i as R, a)));
            self.fixed = self.ops.len();
            return Some(Ty::Point(v.len() as u8, d, true));
        }
        let a: Vec<Ty> = c.args.iter().map(|e| self.held(e)).collect::<Option<_>>()?;
        if let ("len", [t]) = (n.name, &a[..]) {
            return match t {
                Ty::Thing(r) => self.load(Root::Thing(*r), Key::Count),
                Ty::Tuple(v) => Some(Ty::Lit(Value::Int(v.len() as i64))),
                Ty::Point(n, ..) => Some(Ty::Lit(Value::Int(*n as i64))),
                _ => None,
            };
        }
        let sure = |t: &Ty| matches!(t, Ty::Float(_) | Ty::Lit(Value::Float(_)));
        let int = |t: &Ty| matches!(t, Ty::Int(_) | Ty::Lit(Value::Int(_)));
        let number = |t: &Ty| matches!(t, Ty::Float(_) | Ty::Loose(_) | Ty::Int(_) | Ty::Lit(Value::Float(_) | Value::Int(_)));
        if !a.iter().all(number) {
            if let ("np.linalg.norm", [Ty::Point(n, r, _)]) = (n.name, &a[..]) {
                let d = self.floats(1);
                self.put(Op::Length(*n, d, *r));
                return Some(Ty::Float(d));
            }
            return None;
        }
        match (n.name, &a[..]) {
            ("abs" | "np.abs", [t]) if int(t) => {
                let (a, d) = (self.as_int(t)?, self.int());
                self.put(Op::AbsInt(d, a));
                Some(Ty::Int(d))
            }
            ("abs" | "np.abs" | "math.fabs", [t]) if sure(t) => {
                let a = self.float(t)?;
                Some(Ty::Float(self.one(a, Op::Abs)))
            }
            ("min" | "max", [first, rest @ ..]) if !rest.is_empty() => {
                let least = n.name == "min";
                if a.iter().all(int) {
                    let mut r = self.as_int(first)?;
                    for t in rest {
                        let (b, d) = (self.as_int(t)?, self.int());
                        self.put(if least { Op::MinInt(d, r, b) } else { Op::MaxInt(d, r, b) });
                        r = d;
                    }
                    return Some(Ty::Int(r));
                }
                let mut r = self.float(first)?;
                for t in rest {
                    let (b, d) = (self.float(t)?, self.floats(1));
                    self.put(if least { Op::Min(d, r, b) } else { Op::Max(d, r, b) });
                    r = d;
                }
                Some(if a.iter().all(sure) { Ty::Float(r) } else { Ty::Loose(r) })
            }
            ("float" | "np.float64", [t]) => self.float(t).map(Ty::Float),
            ("int", [t]) if int(t) => self.as_int(t).map(Ty::Int),
            ("int" | "math.trunc", [t]) => self.to_int(t, Op::Trunc),
            ("round", [t]) if int(t) => self.as_int(t).map(Ty::Int),
            ("round", [t]) => self.to_int(t, Op::Near),
            ("math.floor" | "math.ceil", [t]) if int(t) => self.as_int(t).map(Ty::Int),
            ("math.floor", [t]) => self.to_int(t, Op::Floor),
            ("math.ceil", [t]) => self.to_int(t, Op::Ceil),
            ("math.sqrt", [t]) => {
                let a = self.float(t)?;
                Some(Ty::Float(self.one(a, Op::Root)))
            }
            ("math.atan2", [_, _]) => self.two(&a, f64::atan2),
            ("math.hypot", [_, _]) => self.two(&a, f64::hypot),
            ("math.copysign", [_, _]) => self.two(&a, f64::copysign),
            // of a whole number too: they give floats
            (_, [t]) if n.one.is_some() && (sure(t) || n.name.starts_with("math.")) => {
                let (f, a) = (n.one?, self.float(t)?);
                let k = match self.ones.iter().position(|g| std::ptr::fn_addr_eq(*g, f)) {
                    Some(k) => k,
                    None => {
                        self.ones.push(f);
                        self.ones.len() - 1
                    }
                };
                let k = u8::try_from(k).ok()?;
                Some(Ty::Float(self.one(a, |d, a| Op::One(k, d, a))))
            }
            _ => None,
        }
    }
    fn to_int(&mut self, t: &Ty, f: fn(R, R) -> Op) -> Option<Ty> {
        let (a, d) = (self.float(t)?, self.int());
        self.put(f(d, a));
        Some(Ty::Int(d))
    }
    fn two(&mut self, a: &[Ty], f: fn(f64, f64) -> f64) -> Option<Ty> {
        let (x, y) = (self.float(&a[0])?, self.float(&a[1])?);
        let k = match self.twos.iter().position(|g| std::ptr::fn_addr_eq(*g, f)) {
            Some(k) => k,
            None => {
                self.twos.push(f);
                self.twos.len() - 1
            }
        };
        let d = self.floats(1);
        self.put(Op::Two(u8::try_from(k).ok()?, d, x, y));
        Some(Ty::Float(d))
    }
}
/// Without its mark.
fn bare(e: &Expr) -> &Expr {
    if let Kind::Plain(e, _) = &e.kind { e } else { e }
}
enum Tested {
    Known(bool),
    Floats(R, R),
    Ints(R, R),
}

/// Lets a step write to `to` what it would write to `from`; false: it writes something else. `n`: a point of so many.
fn aim(op: &mut Op, from: R, to: R, n: u8) -> bool {
    let d = match (op, n) {
        (Op::Add(d, ..) | Op::Sub(d, ..) | Op::Mul(d, ..) | Op::Div(d, ..) | Op::Neg(d, _) | Op::Abs(d, _) | Op::Square(d, _) | Op::Root(d, _) | Op::One(_, d, _) | Op::Two(_, d, ..) | Op::Slow(_, d, ..) | Op::Min(d, ..) | Op::Max(d, ..) | Op::Float(d, _) | Op::Dot(_, d, ..), 0) => d,
        // reads a number at a time, so it may write where it reads
        (Op::AddAll(k, d, ..) | Op::SubAll(k, d, ..) | Op::MulAll(k, d, ..) | Op::DivAll(k, d, ..) | Op::NegAll(k, d, _) | Op::Scale(k, d, ..), n) if *k == n => d,
        (Op::Cross(d, ..), 3) => d,
        _ => return false,
    };
    if *d != from {
        return false;
    }
    *d = to;
    true
}
/// A point one way of a value does not make itself is not its own any more.
fn stale(t: &mut Ty, other: &Ty) {
    match (t, other) {
        (Ty::Point(_, _, fresh), Ty::Point(_, _, false)) => *fresh = false,
        (Ty::Tuple(a), Ty::Tuple(b)) => a.iter_mut().zip(b).for_each(|(a, b)| stale(a, b)),
        _ => {}
    }
}
/// What is given; `None`: it is another's thing, or not known well enough.
fn out(t: &Ty, points: &mut Vec<R>) -> Option<Out> {
    Some(match t {
        Ty::Float(r) => Out::Float(*r),
        Ty::Int(r) => Out::Int(*r),
        Ty::Flag(r) => Out::Flag(*r),
        Ty::Point(n, r, true) => {
            points.push(*r);
            Out::Point(*n, *r)
        }
        Ty::Lit(Value::None) => Out::None,
        Ty::Lit(v @ Value::Str(_)) => Out::Lit(v.clone()),
        Ty::Tuple(v) => Out::Tuple(v.iter().map(|t| out(t, points)).collect::<Option<_>>()?),
        _ => return None,
    })
}
/// The names a body gives.
fn assigned(body: &[Stmt], to: &mut Vec<u16>) {
    fn target(t: &Target, to: &mut Vec<u16>) {
        match t {
            Target::Name(Var::Local(s), ..) if !to.contains(s) => to.push(*s),
            Target::Tuple(v, ..) => v.iter().for_each(|t| target(t, to)),
            _ => {}
        }
    }
    for s in body {
        match &s.kind {
            Do::Assign(t, _) => t.iter().for_each(|t| target(t, to)),
            Do::Update(t, ..) => target(t, to),
            Do::If(_, a, b) => {
                assigned(a, to);
                assigned(b, to);
            }
            Do::For(l, a, b) => {
                target(&l.target, to);
                assigned(a, to);
                assigned(b, to);
            }
            Do::While(_, a, b) => {
                assigned(a, to);
                assigned(b, to);
            }
            _ => {}
        }
    }
}
