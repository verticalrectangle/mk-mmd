//! Binds every name of a piece to its place: a slot of the frame, something an inner function brings along, a name of
//! the file, or one of the language's own.

use std::rc::Rc;

use super::ast::*;
use super::error::{Error, Res, error};
use super::native;
use super::value::Value;

/// What a piece's names came to.
#[derive(Default)]
pub struct Bound {
    /// The slots its comprehensions need at the top.
    pub locals: Box<[Name]>,
    pub cells: Box<[u16]>,
    /// The names of the language it uses: void when the file takes one of them for its own.
    pub natives: Vec<Name>,
}

/// A frame of the file being bound: a function's, or the top's.
#[derive(Default)]
struct Frame {
    locals: Vec<Name>,
    cells: Vec<u16>,
    captures: Vec<(Name, Var)>,
    /// A class's body.
    class: bool,
    /// Names in sight, the innermost last.
    seen: Vec<(Name, u16)>,
}

struct Binder<'a> {
    piece: &'a Rc<Piece>,
    /// Slot of a name of the file.
    global: &'a mut dyn FnMut(&Name) -> u32,
    /// The names the file gives somewhere at its top.
    own: &'a dyn Fn(&str) -> bool,
    frames: Vec<Frame>,
    natives: Vec<Name>,
    /// What a `param` within the expression is called.
    naming: Option<Name>,
}

pub fn bind(piece: &Rc<Piece>, body: &mut [Stmt], own: &dyn Fn(&str) -> bool, global: &mut dyn FnMut(&Name) -> u32) -> Res<Bound> {
    let mut b = Binder { piece, global, own, frames: vec![Frame::default()], natives: Vec::new(), naming: None };
    b.block(body)?;
    super::plain::mark(body);
    let top = b.frames.pop().expect("pushed above");
    Ok(Bound { locals: top.locals.into(), cells: top.cells.into(), natives: b.natives })
}

/// The names a block gives, not those inside its functions and comprehensions.
pub fn given(body: &[Stmt], out: &mut Vec<Name>) {
    fn put(n: &Name, out: &mut Vec<Name>) {
        if !out.contains(n) {
            out.push(n.clone());
        }
    }
    fn target(t: &Target, out: &mut Vec<Name>) {
        match t {
            Target::Name(_, n, _) => put(n, out),
            Target::Tuple(v, ..) => v.iter().for_each(|t| target(t, out)),
            Target::Item(b, _) => b.iter().for_each(|e| expr(e, out)),
            Target::Attr(e, ..) => expr(e, out),
        }
    }
    /// `:=` gives its name to the function around, from inside a comprehension too.
    fn expr(e: &Expr, out: &mut Vec<Name>) {
        if let Kind::Walrus(_, n, _) = &e.kind {
            put(n, out);
        }
        children(e, &mut |c| expr(c, out));
    }
    for s in body {
        match &s.kind {
            Do::Expr(e) | Do::Return(Some(e)) => expr(e, out),
            Do::Assign(t, e) => {
                expr(e, out);
                t.iter().for_each(|t| target(t, out));
            }
            Do::Update(t, _, e) => {
                expr(e, out);
                target(t, out);
            }
            Do::For(l, a, b) => {
                expr(&l.over, out);
                target(&l.target, out);
                given(a, out);
                given(b, out);
            }
            Do::While(e, a, b) | Do::If(e, a, b) => {
                expr(e, out);
                given(a, out);
                given(b, out);
            }
            Do::Def(_, n, _) | Do::Import(_, _, n) => put(n, out),
            Do::ImportNames(_, names) => names.iter().for_each(|n| put(&n.2, out)),
            Do::Finally(a, b) => {
                given(a, out);
                given(b, out);
            }
            Do::Try(a, catches, b) => {
                given(a, out);
                for c in catches {
                    if let Some((_, n)) = &c.bind {
                        put(n, out);
                    }
                    given(&c.body, out);
                }
                given(b, out);
            }
            Do::Assert(e, m) => {
                expr(e, out);
                m.iter().for_each(|e| expr(e, out));
            }
            Do::Raise(Some((_, Some(e)))) => expr(e, out),
            _ => {}
        }
    }
}

/// The names an assignment gives.
enum Names {
    Each(Vec<Option<Name>>),
    One(Option<Name>),
}
impl Names {
    fn one(self) -> Option<Name> {
        if let Names::One(n) = self { n } else { None }
    }
}
fn named(t: &[Target]) -> Names {
    let name = |t: &Target| if let Target::Name(_, n, _) = t { Some(n.clone()) } else { None };
    match t {
        [Target::Tuple(v, None, _)] => Names::Each(v.iter().map(name).collect()),
        t => Names::One(t.last().and_then(name)),
    }
}
/// The names of a text's params, and where the value of each stands in it.
pub fn params(text: &str) -> Res<Vec<(String, std::ops::Range<usize>)>> {
    fn look(e: &Expr, naming: &mut Option<Name>, out: &mut Vec<(String, std::ops::Range<usize>)>) {
        if let Kind::Call(c) = &e.kind
            && matches!(&c.func.kind, Kind::Name(_, n) if &**n == "param")
        {
            let by = |n: &str| c.named.iter().find(|m| m.0.as_deref() == Some(n)).map(|m| &m.1);
            let own = by("name").or(c.args.get(4)).map(|e| if let Kind::Const(Value::Str(s)) = &e.kind { Some(s.to_string()) } else { None });
            let name = own.unwrap_or_else(|| naming.take().map(|n| n.to_string()));
            if let (Some(n), Some(v)) = (name, c.args.first().or_else(|| by("default"))) {
                out.push((n, v.at.from as usize..v.at.to as usize));
            }
        }
        children(e, &mut |e| look(e, naming, out));
    }
    fn block(body: &[Stmt], out: &mut Vec<(String, std::ops::Range<usize>)>) {
        for s in body {
            match &s.kind {
                Do::Assign(t, e) => match (named(t), &e.kind) {
                    (Names::Each(names), Kind::Tuple(v)) if names.len() == v.len() => names.into_iter().zip(v.iter()).for_each(|(mut n, e)| look(e, &mut n, out)),
                    (n, _) => look(e, &mut n.one(), out),
                },
                Do::Expr(e) | Do::Return(Some(e)) | Do::Update(_, _, e) => look(e, &mut None, out),
                Do::For(_, a, b) | Do::Finally(a, b) => [a, b].into_iter().for_each(|b| block(b, out)),
                Do::While(e, a, b) | Do::If(e, a, b) => {
                    look(e, &mut None, out);
                    [a, b].into_iter().for_each(|b| block(b, out));
                }
                Do::Def(_, _, def) => block(&def.body, out),
                _ => {}
            }
        }
    }
    let piece = Rc::new(Piece { file: "".into(), text: text.into(), line: 1.into() });
    let mut out = Vec::new();
    block(&super::parse::piece(&piece)?, &mut out);
    Ok(out)
}

/// Every expression directly inside one, but a lambda's.
pub fn children<'a>(e: &'a Expr, f: &mut dyn FnMut(&'a Expr)) {
    match &e.kind {
        Kind::Const(_) | Kind::Name(..) | Kind::Lambda(_) => {}
        Kind::Unary(_, a) | Kind::Attr(a, ..) | Kind::Star(a) | Kind::Walrus(_, _, a) | Kind::Plain(a, _) => f(a),
        Kind::Binary(_, b) | Kind::Item(b) => b.iter().for_each(f),
        Kind::If(b) => b.iter().for_each(f),
        Kind::Bool(_, v) | Kind::Tuple(v) | Kind::List(v) | Kind::Set(v) => v.iter().for_each(f),
        Kind::Compare(a, rest) => {
            f(a);
            rest.iter().for_each(|r| f(&r.1));
        }
        Kind::Call(c) => {
            f(&c.func);
            c.args.iter().for_each(&mut *f);
            c.named.iter().for_each(|n| f(&n.1));
        }
        Kind::Slice(v) => v.iter().flatten().for_each(f),
        Kind::Dict(v) => v.iter().for_each(|(k, v)| {
            k.iter().for_each(&mut *f);
            f(v);
        }),
        Kind::Comp(c) => {
            c.key.iter().for_each(&mut *f);
            f(&c.value);
            for l in &c.loops {
                f(&l.over);
                l.tests.iter().for_each(&mut *f);
            }
        }
        Kind::Join(parts) => {
            for p in parts {
                if let Part::Value(e, _, format) = p {
                    f(e);
                    format.iter().for_each(|e| f(e));
                }
            }
        }
    }
}

impl Binder<'_> {
    fn no<T>(&self, message: impl Into<String>, at: Span, wrong: &str, names: Vec<&str>) -> Res<T> {
        let mut e: Box<Error> = error("NameError", message).nearest(wrong, names);
        e.place(self.piece, at, "");
        Err(e)
    }
    fn local(&mut self, i: usize, n: &Name) -> Option<Var> {
        // what stands in a class's body is not seen from the functions in it
        if !self.frames[i].class || i + 1 == self.frames.len() {
            if let Some(s) = self.frames[i].seen.iter().rfind(|s| s.0 == *n) {
                return Some(Var::Local(s.1));
            }
        }
        let outer = self.local(i.checked_sub(1)?, n)?;
        if let Var::Local(s) = outer {
            let cells = &mut self.frames[i - 1].cells;
            if !cells.contains(&s) {
                cells.push(s);
            }
        }
        let captures = &mut self.frames[i].captures;
        let at = captures.iter().position(|c| c.1 == outer).unwrap_or_else(|| {
            captures.push((n.clone(), outer));
            captures.len() - 1
        });
        Some(Var::Captured(at as u16))
    }
    fn var(&mut self, n: &Name) -> Var {
        self.local(self.frames.len() - 1, n).unwrap_or_else(|| Var::Global((self.global)(n)))
    }
    /// The place of a name that is given a value here. In a class's body it is in sight from here on only: `D = D` takes the
    /// file's `D` for the class's.
    fn gives(&mut self, n: &Name) -> Var {
        let f = self.frames.last_mut().expect("never empty");
        if f.class && !f.seen.iter().any(|s| s.0 == *n) {
            if let Some(i) = f.locals.iter().position(|l| l == n) {
                f.seen.push((n.clone(), i as u16));
            }
        }
        self.var(n)
    }
    fn slot(&mut self, n: &Name) -> u16 {
        let f = self.frames.last_mut().expect("never empty");
        f.locals.push(n.clone());
        f.locals.len() as u16 - 1
    }

    fn block(&mut self, body: &mut [Stmt]) -> Res<()> {
        body.iter_mut().try_for_each(|s| self.stmt(s))
    }
    fn stmt(&mut self, s: &mut Stmt) -> Res<()> {
        match &mut s.kind {
            Do::Expr(e) | Do::Return(Some(e)) => self.expr(e),
            Do::Assign(t, e) => {
                match (named(t), &mut e.kind) {
                    (Names::Each(names), Kind::Tuple(v)) if names.len() == v.len() => {
                        for (n, e) in names.into_iter().zip(v.iter_mut()) {
                            self.naming = n;
                            self.expr(e)?;
                        }
                    }
                    (n, _) => {
                        self.naming = n.one();
                        self.expr(e)?;
                    }
                }
                self.naming = None;
                t.iter_mut().try_for_each(|t| self.target(t))
            }
            Do::Update(t, _, e) => {
                self.expr(e)?;
                self.target(t)
            }
            Do::For(l, a, b) => {
                self.expr(&mut l.over)?;
                self.target(&mut l.target)?;
                self.block(a)?;
                self.block(b)
            }
            Do::While(e, a, b) | Do::If(e, a, b) => {
                self.expr(e)?;
                self.block(a)?;
                self.block(b)
            }
            Do::Def(v, n, def) => {
                *v = self.gives(n);
                self.def(def)
            }
            Do::Outer(names) => {
                let (i, at) = (self.frames.len() - 1, s.at);
                match names.iter().find(|n| self.local(i, n).is_none_or(|v| matches!(v, Var::Local(_)))) {
                    Some(n) => {
                        let e = format!("{n} is no name of a function around this one (`nonlocal` stands at the start of the function)");
                        self.no(e, at, "", vec![])
                    }
                    None => Ok(()),
                }
            }
            Do::Import(_, v, n) => {
                *v = self.gives(n);
                Ok(())
            }
            Do::ImportNames(_, names) => {
                names.iter_mut().for_each(|(_, v, n)| *v = self.gives(n));
                Ok(())
            }
            Do::Del(t) => t.iter_mut().try_for_each(|t| self.target(t)),
            Do::Raise(Some((_, Some(e)))) => self.expr(e),
            Do::Assert(e, m) => {
                self.expr(e)?;
                m.iter_mut().try_for_each(|e| self.expr(e))
            }
            Do::Finally(a, b) => {
                self.block(a)?;
                self.block(b)
            }
            Do::Try(a, catches, b) => {
                self.block(a)?;
                for c in catches {
                    if let Some((v, n)) = &mut c.bind {
                        *v = self.gives(n);
                    }
                    self.block(&mut c.body)?;
                }
                self.block(b)
            }
            _ => Ok(()),
        }
    }
    fn target(&mut self, t: &mut Target) -> Res<()> {
        match t {
            Target::Name(v, n, _) => {
                *v = self.gives(n);
                Ok(())
            }
            Target::Item(b, _) => b.iter_mut().try_for_each(|e| self.expr(e)),
            Target::Attr(e, ..) => self.expr(e),
            Target::Tuple(v, ..) => v.iter_mut().try_for_each(|t| self.target(t)),
        }
    }

    fn def(&mut self, def: &mut Rc<Def>) -> Res<()> {
        let def = Rc::get_mut(def).expect("nobody else holds a tree that is being bound");
        // defaults belong to the frame the function is made in
        for p in &mut def.params {
            p.default.iter_mut().try_for_each(|e| self.expr(e))?;
        }
        let mut names: Vec<Name> = def.params.iter().map(|p| p.name.clone()).collect();
        given(&def.body, &mut names);
        for s in &def.body {
            if let Do::Outer(outer) = &s.kind {
                names.retain(|n| !outer.contains(n));
            }
        }
        let seen = if def.class { Vec::new() } else { names.iter().enumerate().map(|(i, n)| (n.clone(), i as u16)).collect() };
        self.frames.push(Frame { locals: names, seen, class: def.class, ..Frame::default() });
        let done = self.block(&mut def.body);
        let f = self.frames.pop().expect("pushed above");
        done?;
        (def.locals, def.cells, def.captures) = (f.locals.into(), f.cells.into(), f.captures.into());
        Ok(())
    }

    /// `np.linalg.norm` as the language's own function, or a mistake; `None` when it is no such thing.
    fn own_module(&mut self, e: &Expr) -> Res<Option<Value>> {
        let mut path = Vec::new();
        let mut at = e;
        while let Kind::Attr(of, _, n) = &at.kind {
            path.push(n.clone());
            at = of;
        }
        let Kind::Name(_, root) = &at.kind else { return Ok(None) };
        if native::root(root).is_none() || &**root == "numpy" || path.is_empty() || (self.own)(root) || self.local(self.frames.len() - 1, root).is_some() {
            return Ok(None);
        }
        // the longest path that is a name of the language: np.pi, np.add.at
        path.reverse();
        let full = format!("{root}.{}", path.join("."));
        if let Some(v) = native::named(&full) {
            return Ok(Some(v));
        }
        if path.len() > 1 && (native::named(&format!("{root}.{}", path[..path.len() - 1].join("."))).is_some()) {
            return Ok(None);
        }
        if native::is_group(&full) {
            return self.no(format!("{full} is a group of functions, not a value"), e.at, "", vec![]);
        }
        let names = native::names().filter_map(|n| n.strip_prefix(&**root)?.strip_prefix('.')).collect();
        self.no(format!("there is no {full} here"), e.at, &path.join("."), names)
    }

    fn expr(&mut self, e: &mut Expr) -> Res<()> {
        if let Kind::Attr(..) = e.kind {
            if let Some(v) = self.own_module(e)? {
                self.natives.push(if matches!(&e.kind, Kind::Attr(..)) { root(e) } else { "np".into() });
                e.kind = Kind::Const(v);
                return Ok(());
            }
        }
        match &mut e.kind {
            Kind::Const(_) => {}
            Kind::Name(v, n) => {
                *v = self.var(n);
                if matches!(v, Var::Global(_)) && !(self.own)(n) {
                    if let Some(native) = native::named(n) {
                        self.natives.push(n.clone());
                        e.kind = Kind::Const(native);
                    } else if matches!(&**n, "np" | "math") {
                        return self.no(format!("{n} is a group of functions, not a value: {n}.sin"), e.at, "", vec![]);
                    }
                }
            }
            Kind::Unary(_, a) | Kind::Attr(a, ..) | Kind::Star(a) | Kind::Plain(a, _) => self.expr(a)?,
            Kind::Binary(_, b) | Kind::Item(b) => b.iter_mut().try_for_each(|e| self.expr(e))?,
            Kind::If(b) => b.iter_mut().try_for_each(|e| self.expr(e))?,
            Kind::Bool(_, v) | Kind::Tuple(v) | Kind::List(v) | Kind::Set(v) => v.iter_mut().try_for_each(|e| self.expr(e))?,
            Kind::Compare(a, rest) => {
                self.expr(a)?;
                rest.iter_mut().try_for_each(|r| self.expr(&mut r.1))?;
            }
            Kind::Call(c) => {
                self.expr(&mut c.func)?;
                if matches!(&c.func.kind, Kind::Const(Value::Native(n)) if n.name == "param") && !c.named.iter().any(|n| n.0.as_deref() == Some("name")) && c.args.len() < 5
                    && let Some(n) = self.naming.take()
                {
                    let word = Expr { at: c.func.at, kind: Kind::Const(Value::from(&*n)) };
                    c.named = c.named.iter().cloned().chain([(Some("name".into()), word)]).collect();
                }
                c.args.iter_mut().try_for_each(|e| self.expr(e))?;
                c.named.iter_mut().try_for_each(|n| self.expr(&mut n.1))?;
            }
            Kind::Slice(v) => v.iter_mut().flatten().try_for_each(|e| self.expr(e))?,
            Kind::Dict(v) => {
                for (k, v) in v {
                    k.iter_mut().try_for_each(|e| self.expr(e))?;
                    self.expr(v)?;
                }
            }
            Kind::Lambda(def) => self.def(def)?,
            Kind::Walrus(v, n, a) => {
                self.expr(a)?;
                *v = self.var(n);
            }
            Kind::Join(parts) => {
                for p in parts {
                    if let Part::Value(e, _, format) = p {
                        self.expr(e)?;
                        format.iter_mut().try_for_each(|e| self.expr(e))?;
                    }
                }
            }
            Kind::Comp(c) => {
                let frame = self.frames.len() - 1;
                let before = self.frames[frame].seen.len();
                c.first = self.frames[frame].locals.len() as u16;
                for l in &mut c.loops {
                    self.expr(&mut l.over)?;
                    self.own_target(&mut l.target)?;
                    l.tests.iter_mut().try_for_each(|e| self.expr(e))?;
                }
                c.key.iter_mut().try_for_each(|e| self.expr(e))?;
                self.expr(&mut c.value)?;
                c.slots = self.frames[frame].locals.len() as u16 - c.first;
                self.frames[frame].seen.truncate(before);
            }
        }
        Ok(())
    }
    /// A comprehension's names are its own.
    fn own_target(&mut self, t: &mut Target) -> Res<()> {
        match t {
            Target::Name(v, n, _) => {
                let s = self.slot(n);
                self.frames.last_mut().expect("never empty").seen.push((n.clone(), s));
                *v = Var::Local(s);
                Ok(())
            }
            Target::Tuple(v, ..) => v.iter_mut().try_for_each(|t| self.own_target(t)),
            t => self.target(t),
        }
    }
}

fn root(e: &Expr) -> Name {
    match &e.kind {
        Kind::Attr(a, ..) => root(a),
        Kind::Name(_, n) => n.clone(),
        _ => "np".into(),
    }
}
