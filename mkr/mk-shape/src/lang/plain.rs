//! Expressions that only read: names, numbers, places in lists and tuples, fields, entries, and sums and comparisons of
//! those. They are marked once when the file is read ([`Kind::Plain`]), and run without the ways everything else needs: no
//! error is made on the way, what is only looked into is not copied. Where one is not what this is made for (an array, a
//! number missing from a dict), it has done nothing yet, and [`Vm::eval`] runs it from its start.

use super::ast::*;
use super::ops;
use super::value::Value;
use super::vm::{Vm, quick};

// ------------------------------------------------------------------------------------------------ marking
/// Marks the largest plain expressions of a block, those of its functions too.
pub fn mark(body: &mut [Stmt]) {
    for s in body {
        match &mut s.kind {
            Do::Expr(e) | Do::Return(Some(e)) | Do::Raise(Some((_, Some(e)))) => within(e),
            Do::Assign(t, e) => {
                t.iter_mut().for_each(target);
                within(e);
            }
            Do::Update(t, _, e) => {
                target(t);
                within(e);
            }
            Do::For(l, a, b) => {
                within(&mut l.over);
                target(&mut l.target);
                mark(a);
                mark(b);
            }
            Do::While(e, a, b) | Do::If(e, a, b) => {
                within(e);
                mark(a);
                mark(b);
            }
            Do::Def(_, _, def) => inner(def),
            Do::Assert(e, m) => {
                within(e);
                m.iter_mut().for_each(within);
            }
            Do::Finally(a, b) => {
                mark(a);
                mark(b);
            }
            Do::Try(a, catches, b) => {
                mark(a);
                catches.iter_mut().for_each(|c| mark(&mut c.body));
                mark(b);
            }
            _ => {}
        }
    }
}
fn inner(def: &mut std::rc::Rc<Def>) {
    let def = std::rc::Rc::get_mut(def).expect("nobody else holds a tree that is being made ready");
    def.params.iter_mut().filter_map(|p| p.default.as_mut()).for_each(within);
    mark(&mut def.body);
}
fn target(t: &mut Target) {
    match t {
        Target::Name(..) => {}
        // the first is what is written to
        Target::Item(b, _) => {
            parts(&mut b[0]);
            within(&mut b[1]);
        }
        Target::Attr(e, ..) => parts(e),
        Target::Tuple(v, ..) => v.iter_mut().for_each(target),
    }
}
fn is_plain(e: &Expr) -> bool {
    match &e.kind {
        Kind::Const(v) => matches!(v, Value::Float(_) | Value::Int(_) | Value::Bool(_) | Value::Str(_) | Value::None),
        Kind::Name(..) => true,
        Kind::Attr(of, ..) => is_plain(of),
        Kind::Unary(op, a) => matches!(op, Un::Neg | Un::Not) && is_plain(a),
        Kind::Binary(op, b) => *op != Bin::Mat && b.iter().all(is_plain),
        Kind::Item(b) => b.iter().all(is_plain),
        Kind::If(b) => b.iter().all(is_plain),
        Kind::Compare(a, rest) => rest.len() == 1 && !matches!(rest[0].0, Cmp::In | Cmp::NotIn) && is_plain(a) && is_plain(&rest[0].1),
        Kind::Bool(_, v) | Kind::Tuple(v) | Kind::List(v) => v.iter().all(is_plain),
        Kind::Comp(c) => match &c.loops[..] {
            [l] if c.kind == Gathers::List => {
                matches!(l.target, Target::Name(..)) && (counted(&l.over).is_some() || is_plain(&l.over)) && l.tests.iter().all(is_plain) && is_plain(&c.value)
            }
            _ => false,
        },
        _ => false,
    }
}
/// The ends of `range(n)` and `range(from, to)`, where they are plain.
fn counted(e: &Expr) -> Option<&[Expr]> {
    match &e.kind {
        Kind::Call(c) => match &c.func.kind {
            Kind::Const(Value::Native(n)) if n.name == "range" && c.named.is_empty() && matches!(c.args.len(), 1 | 2) && c.args.iter().all(is_plain) => Some(&c.args),
            _ => None,
        },
        _ => None,
    }
}
fn within(e: &mut Expr) {
    let holds = matches!(e.kind, Kind::Tuple(_) | Kind::List(_) | Kind::Comp(_));
    let some = holds || matches!(e.kind, Kind::Unary(..) | Kind::Binary(..) | Kind::Item(_) | Kind::If(_) | Kind::Compare(..) | Kind::Bool(..));
    if some && is_plain(e) {
        // what is in it stays marked: it may have to be run the long way for one of its parts
        if holds {
            parts(e);
        }
        let own = std::mem::replace(&mut e.kind, Kind::Const(Value::None));
        e.kind = Kind::Plain(Box::new(Expr { at: e.at, kind: own }), Tries::default());
        return;
    }
    parts(e);
}
fn parts(e: &mut Expr) {
    match &mut e.kind {
        Kind::Const(_) | Kind::Name(..) | Kind::Plain(..) => {}
        Kind::Unary(_, a) | Kind::Attr(a, ..) | Kind::Star(a) | Kind::Walrus(_, _, a) => within(a),
        Kind::Binary(_, b) | Kind::Item(b) => b.iter_mut().for_each(within),
        Kind::If(b) => b.iter_mut().for_each(within),
        Kind::Bool(_, v) | Kind::Tuple(v) | Kind::List(v) | Kind::Set(v) => v.iter_mut().for_each(within),
        Kind::Compare(a, rest) => {
            within(a);
            rest.iter_mut().for_each(|r| within(&mut r.1));
        }
        Kind::Call(c) => {
            within(&mut c.func);
            c.args.iter_mut().for_each(within);
            c.named.iter_mut().for_each(|n| within(&mut n.1));
        }
        Kind::Slice(v) => v.iter_mut().flatten().for_each(within),
        Kind::Dict(v) => v.iter_mut().for_each(|(k, v)| {
            k.iter_mut().for_each(within);
            within(v);
        }),
        Kind::Lambda(def) => inner(def),
        Kind::Comp(c) => {
            c.key.iter_mut().for_each(within);
            within(&mut c.value);
            for l in &mut c.loops {
                within(&mut l.over);
                target(&mut l.target);
                l.tests.iter_mut().for_each(within);
            }
        }
        Kind::Join(parts) => {
            for p in parts {
                if let Part::Value(e, _, format) = p {
                    within(e);
                    format.iter_mut().for_each(|e| within(e));
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ running
/// A value, numbers without a call.
#[inline(always)]
fn same(v: &Value) -> Value {
    match v {
        Value::Float(x) => Value::Float(*x),
        Value::Int(x) => Value::Int(*x),
        v => v.clone(),
    }
}
/// What stands in `v` under `k`, given to `f`; `None`: nothing, or not found this way.
#[inline]
fn entry(v: &Value, k: &Value, f: &mut dyn FnMut(&Value) -> Option<Value>) -> Option<Value> {
    let place = |i: i64, n: usize| {
        let k = if i < 0 { i + n as i64 } else { i };
        if (0..n as i64).contains(&k) { Some(k as usize) } else { None }
    };
    match (v, k) {
        (Value::Tuple(t), Value::Int(i)) => f(&t[place(*i, t.len())?]),
        (Value::List(l), Value::Int(i)) => {
            let l = l.get();
            f(&l[place(*i, l.len())?])
        }
        // one that makes what is missing, or tells what is read of it, is asked once: by the long way
        (Value::Dict(d), k) => {
            let d = d.get();
            if d.missing.is_some() || d.watch.is_some() { None } else { f(d.quiet(k)?) }
        }
        (Value::Array(a), Value::Int(i)) if a.rank() == 1 => f(&a.row(place(*i, a.shape()[0])?)),
        _ => None,
    }
}

impl Vm {
    /// The value of a [`Kind::Plain`] expression; `None`: it has to be run the long way.
    pub(super) fn plain(&mut self, e: &Expr) -> Option<Value> {
        match &e.kind {
            Kind::Plain(e, _) => self.plain(e),
            Kind::Tuple(v) => self.row(v).map(Value::tuple),
            Kind::List(v) => self.row(v).map(Value::from),
            Kind::Comp(c) => self.listed(c),
            Kind::Const(v) => Some(same(v)),
            Kind::Name(v, _) => match v {
                Var::Local(s) => match self.local(*s) {
                    Value::Unset => None,
                    Value::Cell(c) => match &*c.borrow() {
                        Value::Unset => None,
                        v => Some(same(v)),
                    },
                    v => Some(same(v)),
                },
                Var::Captured(i) => match &*self.captured(*i)?.borrow() {
                    Value::Unset => None,
                    v => Some(same(v)),
                },
                Var::Global(s) => self.known(*s),
            },
            Kind::Binary(op, b) => {
                let x = self.plain(&b[0])?;
                let y = self.plain(&b[1])?;
                match quick(*op, &x, &y) {
                    Some(v) => Some(v),
                    None => match (&x, &y) {
                        (Value::Int(a), Value::Int(b)) => ops::ints(*op, *a, *b).ok(),
                        (Value::Float(a), Value::Float(b)) => ops::floats(*op, *a, *b).ok().map(Value::Float),
                        (Value::Float(a), Value::Int(b)) => ops::floats(*op, *a, *b as f64).ok().map(Value::Float),
                        _ => None,
                    },
                }
            }
            Kind::Item(b) => {
                let k = self.plain(&b[1])?;
                self.lent(&b[0], &mut |v| entry(v, &k, &mut |v| Some(same(v))))
            }
            Kind::Attr(..) => self.lent(e, &mut |v| Some(same(v))),
            Kind::Compare(a, rest) => {
                let x = self.plain(a)?;
                let (op, b) = &rest[0];
                let y = self.plain(b)?;
                Some(Value::Bool(match (&x, &y) {
                    (Value::Int(a), Value::Int(b)) => holds(*op, a, b)?,
                    (Value::Float(a), Value::Float(b)) => holds(*op, a, b)?,
                    (Value::Int(a), Value::Float(b)) => holds(*op, &(*a as f64), b)?,
                    (Value::Float(a), Value::Int(b)) => holds(*op, a, &(*b as f64))?,
                    (Value::Str(a), Value::Str(b)) if matches!(op, Cmp::Eq | Cmp::Ne) => (a == b) == (*op == Cmp::Eq),
                    (a, b) if matches!(op, Cmp::Is | Cmp::IsNot) => a.is(b) == (*op == Cmp::Is),
                    _ => return None,
                }))
            }
            Kind::Unary(op, a) => match (op, self.plain(a)?) {
                (Un::Neg, Value::Float(v)) => Some(Value::Float(-v)),
                (Un::Neg, Value::Int(v)) => v.checked_neg().map(Value::Int),
                (Un::Not, v) => truth(&v).map(|t| Value::Bool(!t)),
                _ => None,
            },
            Kind::If(b) => {
                let t = truth(&self.plain(&b[1])?)?;
                self.plain(&b[if t { 0 } else { 2 }])
            }
            Kind::Bool(all, v) => {
                let (last, first) = v.split_last()?;
                for e in first {
                    let x = self.plain(e)?;
                    if truth(&x)? != *all {
                        return Some(x);
                    }
                }
                self.plain(last)
            }
            _ => None,
        }
    }
    fn row(&mut self, v: &[Expr]) -> Option<Vec<Value>> {
        let mut out = Vec::with_capacity(v.len());
        for e in v {
            out.push(self.plain(e)?);
        }
        Some(out)
    }
    /// A list made in one loop over a range, a list or a tuple.
    fn listed(&mut self, c: &Comp) -> Option<Value> {
        let l = &c.loops[0];
        let Target::Name(name, ..) = &l.target else { return None };
        self.fresh(c);
        let mut out = Vec::new();
        if let Some(ends) = counted(&l.over) {
            let mut end = |e: &Expr| if let Value::Int(i) = self.plain(e)? { Some(i) } else { None };
            let (from, to) = match ends {
                [to] => (0, end(to)?),
                [from, to] => (end(from)?, end(to)?),
                _ => return None,
            };
            for i in from..to {
                self.element(c, *name, Value::Int(i), &mut out)?;
            }
        } else {
            match self.plain(&l.over)? {
                Value::Tuple(t) => {
                    for x in t.iter() {
                        self.element(c, *name, same(x), &mut out)?;
                    }
                }
                // nothing in here writes to it
                Value::List(v) => {
                    for x in v.get().iter() {
                        self.element(c, *name, same(x), &mut out)?;
                    }
                }
                _ => return None,
            }
        }
        Some(out.into())
    }
    #[inline]
    fn element(&mut self, c: &Comp, name: Var, x: Value, out: &mut Vec<Value>) -> Option<()> {
        self.tick().ok()?;
        self.write(name, x);
        for t in &c.loops[0].tests {
            if !truth(&self.plain(t)?)? {
                return Some(());
            }
        }
        out.push(self.plain(&c.value)?);
        Some(())
    }
    /// Gives `f` a value where it lies.
    fn lent(&mut self, e: &Expr, f: &mut dyn FnMut(&Value) -> Option<Value>) -> Option<Value> {
        match &e.kind {
            Kind::Name(Var::Local(s), _) => match self.local(*s) {
                Value::Cell(c) => f(&c.borrow()),
                v => f(v),
            },
            Kind::Name(Var::Captured(i), _) => f(&self.captured(*i)?.borrow()),
            Kind::Item(b) => {
                let k = self.plain(&b[1])?;
                self.lent(&b[0], &mut |v| entry(v, &k, f))
            }
            Kind::Attr(of, _, n) => self.lent(of, &mut |v| match v {
                Value::Record(r) => f(r.get().named(n)?),
                _ => None,
            }),
            _ => {
                let v = self.plain(e)?;
                f(&v)
            }
        }
    }
}
/// Whether it counts as true, where that asks nothing of the file.
fn truth(v: &Value) -> Option<bool> {
    match v {
        Value::Record(_) | Value::Array(_) | Value::Host(_) | Value::Iter(_) | Value::Unset => None,
        v => v.truthy().ok(),
    }
}
fn holds<T: PartialOrd>(op: Cmp, a: &T, b: &T) -> Option<bool> {
    Some(match op {
        Cmp::Lt => a < b,
        Cmp::Le => a <= b,
        Cmp::Gt => a > b,
        Cmp::Ge => a >= b,
        Cmp::Eq => a == b,
        Cmp::Ne => a != b,
        _ => return None,
    })
}
