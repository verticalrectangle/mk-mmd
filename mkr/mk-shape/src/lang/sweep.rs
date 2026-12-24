//! Frees what only holds itself: a function kept in the record it speaks of, an inner function that calls itself, a
//! file's names and its functions. Counting alone would keep those for good, and every edit would add to them.
//!
//! Everything that can close such a ring is noted when it is made (records, the shared names of inner functions, the
//! names of a file). A sweep goes through all they reach, counts the holders it meets, and what has holders beyond
//! those is alive, with all it reaches. The rest is emptied.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::{Rc, Weak};

use super::array::HELD;
use super::classes::Class;
use super::dict::Dict;
use super::engine::Globals;
use super::value::{Shared, Value};

enum Made {
    Cell(Weak<RefCell<Value>>),
    Record(Weak<Shared<Dict>>),
    Names(Weak<Globals>),
}
impl Made {
    fn stands(&self) -> bool {
        match self {
            Made::Cell(w) => w.strong_count() > 0,
            Made::Record(w) => w.strong_count() > 0,
            Made::Names(w) => w.strong_count() > 0,
        }
    }
}

/// So many things, or bytes in arrays, before a sweep is worth it.
const FEW: usize = 1 << 16;
const SMALL: usize = 64 << 20;

thread_local! {
    static MADE: RefCell<Vec<Made>> = const { RefCell::new(Vec::new()) };
    /// Where the list is looked through again for things that are gone.
    static FULL: Cell<usize> = const { Cell::new(FEW) };
    /// Things and bytes the last sweep left.
    static LEFT: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
}

fn note(m: Made) {
    MADE.with_borrow_mut(|v| {
        if v.len() >= FULL.get() {
            v.retain(Made::stands);
            FULL.set(FEW.max(2 * v.len()));
        }
        v.push(m);
    });
}
/// A name an inner function shares.
pub fn cell(v: Value) -> Value {
    let c = Rc::new(RefCell::new(v));
    note(Made::Cell(Rc::downgrade(&c)));
    Value::Cell(c)
}
pub fn record(d: Dict) -> Value {
    let r = Rc::new(Shared::new(d));
    note(Made::Record(Rc::downgrade(&r)));
    Value::Record(r)
}
pub fn names(g: &Rc<Globals>) {
    note(Made::Names(Rc::downgrade(g)));
}

enum Node {
    Value(Value),
    Names(Rc<Globals>),
}

/// Which thing a value is and how many hold it; `None`: it holds nothing that could lead back.
fn holder(v: &Value) -> Option<(*const (), usize)> {
    fn of<T: ?Sized>(r: &Rc<T>) -> Option<(*const (), usize)> {
        Some((Rc::as_ptr(r).cast(), Rc::strong_count(r)))
    }
    match v {
        Value::Tuple(r) => of(r),
        Value::List(r) => of(r),
        Value::Dict(r) | Value::Set(r) | Value::Record(r) => of(r),
        Value::Slice(r) => of(r),
        Value::Func(r) => of(r),
        Value::Bound(r) => of(r),
        Value::Class(r) => of(r),
        Value::Method(r) => of(r),
        Value::Iter(r) => of(r),
        Value::Module(r) => of(r),
        Value::Cell(r) => of(r),
        _ => None,
    }
}

#[derive(Default)]
struct Sweep {
    at: HashMap<*const (), usize>,
    /// Each thing with the holders not met yet, this list's own aside.
    nodes: Vec<(Node, usize)>,
}
impl Sweep {
    fn value(&mut self, v: &Value) -> Option<usize> {
        let (p, held) = holder(v)?;
        Some(*self.at.entry(p).or_insert_with(|| {
            self.nodes.push((Node::Value(v.clone()), held));
            self.nodes.len() - 1
        }))
    }
    fn cell(&mut self, c: &Rc<RefCell<Value>>, held: usize) -> usize {
        *self.at.entry(Rc::as_ptr(c).cast()).or_insert_with(|| {
            self.nodes.push((Node::Value(Value::Cell(c.clone())), held));
            self.nodes.len() - 1
        })
    }
    fn class(&mut self, c: &Rc<Class>) -> usize {
        *self.at.entry(Rc::as_ptr(c).cast()).or_insert_with(|| {
            // counted before this list holds it too
            let held = Rc::strong_count(c);
            self.nodes.push((Node::Value(Value::Class(c.clone())), held));
            self.nodes.len() - 1
        })
    }
    fn names(&mut self, g: &Rc<Globals>) -> usize {
        *self.at.entry(Rc::as_ptr(g).cast()).or_insert_with(|| {
            self.nodes.push((Node::Names(g.clone()), Rc::strong_count(g)));
            self.nodes.len() - 1
        })
    }
    /// The things a thing holds, once for each time it does.
    fn inside(&mut self, i: usize, out: &mut Vec<usize>) {
        let node = match &self.nodes[i].0 {
            Node::Value(v) => Node::Value(v.clone()),
            Node::Names(g) => Node::Names(g.clone()),
        };
        match &node {
            Node::Names(g) => g.each(&mut |v| out.extend(self.value(v))),
            Node::Value(v) => match v {
                Value::Tuple(t) => t.iter().for_each(|v| out.extend(self.value(v))),
                Value::List(l) => l.get().iter().for_each(|v| out.extend(self.value(v))),
                Value::Dict(d) | Value::Set(d) | Value::Record(d) => {
                    let d = d.get();
                    for (k, v) in d.iter() {
                        out.extend(self.value(k));
                        out.extend(self.value(v));
                    }
                    out.extend(d.missing.as_ref().and_then(|v| self.value(v)));
                    out.extend(d.class().map(|c| self.class(c)));
                }
                Value::Class(c) => {
                    out.extend(self.value(&c.names));
                    out.extend(c.base.as_ref().and_then(|b| self.value(b)));
                }
                Value::Method(m) => {
                    out.extend(self.value(&m.0));
                    out.extend(self.value(&m.1));
                }
                Value::Slice(s) => s.iter().for_each(|v| out.extend(self.value(v))),
                Value::Bound(b) => out.extend(self.value(&b.0)),
                Value::Iter(v) => v.borrow().as_slice().iter().for_each(|v| out.extend(self.value(v))),
                Value::Cell(c) => out.extend(self.value(&c.borrow())),
                Value::Func(f) => {
                    f.defaults.iter().for_each(|v| out.extend(self.value(v)));
                    for c in &f.captured {
                        let i = self.cell(c, Rc::strong_count(c));
                        out.push(i);
                    }
                    if let Some(c) = &f.cache {
                        c.borrow().values().for_each(|v| out.extend(self.value(v)));
                    }
                    out.push(self.names(&f.globals));
                }
                Value::Module(m) => out.push(self.names(&m.globals)),
                _ => {}
            },
        }
    }
}

/// Before a run: a sweep if much has come since the last.
pub fn maybe() {
    let (things, bytes) = LEFT.get();
    if MADE.with_borrow(Vec::len) > 2 * things + FEW || HELD.get() > bytes + bytes / 2 + SMALL {
        now();
    }
}

pub fn now() {
    let mut s = Sweep::default();
    // looked at outside the list, so that nothing is noted or freed while it is borrowed
    let made = MADE.take();
    for m in &made {
        match m {
            Made::Cell(w) => w.upgrade().map(|c| {
                s.cell(&c, Rc::strong_count(&c) - 1);
            }),
            Made::Record(w) => w.upgrade().map(|r| {
                let held = Rc::strong_count(&r) - 1;
                s.at.entry(Rc::as_ptr(&r).cast()).or_insert_with(|| {
                    s.nodes.push((Node::Value(Value::Record(r)), held));
                    s.nodes.len() - 1
                });
            }),
            Made::Names(w) => w.upgrade().map(|g| {
                let held = Rc::strong_count(&g) - 1;
                s.at.entry(Rc::as_ptr(&g).cast()).or_insert_with(|| {
                    s.nodes.push((Node::Names(g), held));
                    s.nodes.len() - 1
                });
            }),
        };
    }
    let (mut i, mut inside) = (0, Vec::new());
    // what each holds, one after the other, and where its part of the list begins
    let mut from = Vec::new();
    while i < s.nodes.len() {
        from.push(inside.len());
        s.inside(i, &mut inside);
        i += 1;
    }
    from.push(inside.len());
    for i in &inside {
        s.nodes[*i].1 -= 1;
    }
    let mut alive: Vec<bool> = s.nodes.iter().map(|n| n.1 > 0).collect();
    let mut open: Vec<usize> = (0..alive.len()).filter(|i| alive[*i]).collect();
    while let Some(i) = open.pop() {
        for j in &inside[from[i]..from[i + 1]] {
            if !std::mem::replace(&mut alive[*j], true) {
                open.push(*j);
            }
        }
    }
    let mut gone = Vec::new();
    for (n, _) in s.nodes.iter().zip(&alive).filter(|n| !n.1).map(|n| n.0) {
        match n {
            Node::Value(Value::Cell(c)) => gone.push(c.take()),
            Node::Value(Value::Record(r)) => gone.push(Value::from(std::mem::take(&mut *r.quietly()))),
            Node::Names(g) => gone.extend(g.empty()),
            Node::Value(_) => {}
        }
    }
    drop(s);
    drop(gone);
    let made: Vec<Made> = made.into_iter().filter(Made::stands).collect();
    LEFT.set((made.len(), HELD.get()));
    FULL.set(FEW.max(2 * made.len()));
    MADE.set(made);
}
