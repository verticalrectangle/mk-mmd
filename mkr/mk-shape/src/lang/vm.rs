//! Running the tree: names are slots of one stack, so nothing is looked up by its text.

use std::cell::RefCell;
use std::rc::Rc;
use std::time::Instant;

use mk_base::expr::{Value as Plain, python};

use super::ast::*;
use super::bind::children;
use super::cache::Hangs;
use super::classes::{Reach, method};
use super::dict::Dict;
use super::engine::{self, Globals, Shelf};
use super::error::{Error, Res, error, fail, type_error, value_error};
use super::host::{At, Call as Given, Host};
use super::value::{Func, Handle, Value, range_len};
use super::words::Word;
use super::{index, later, methods, native, np, ops, sweep, typed};

/// How deep functions may call each other.
const DEEPEST: u32 = 200;

/// How a statement ends.
enum Flow {
    Next,
    Break,
    Continue,
    Return(Value),
}

/// The running file. A host gets it to call the file's functions ([`Vm::call`]).
pub struct Vm {
    stack: Vec<Value>,
    /// Where the running function's slots start.
    base: usize,
    func: Option<Rc<Func>>,
    pub(super) globals: Rc<Globals>,
    pub(super) piece: Rc<Piece>,
    /// The running top-level statement's number.
    pub(super) step: u64,
    /// The name the value being made will have.
    naming: Option<Name>,
    /// Who waits for the run is told the word it hangs in.
    pub(super) watch: Option<super::watch::Watch>,
    caught: Option<Box<Error>>,
    depth: u32,
    pub(super) left: u64,
    pub(super) until: Option<Instant>,
    /// What the running statement did that its keeping hangs on.
    pub(super) noted: Noted,
    pub(super) shelf: Shelf,
    /// What a `@cached` function being run reads.
    pub(super) watched: Option<Hangs>,
    /// How often the host was asked for something.
    pub(super) asked: u64,
}

#[derive(Default)]
pub(super) struct Noted {
    /// Names of the file it read: slot and version.
    pub reads: Vec<(u32, u64)>,
    /// What the host said a name is.
    pub constants: Vec<(Name, Value)>,
    pub params: Vec<engine::Param>,
    pub printed: Vec<String>,
    pub imports: Vec<(Name, u64)>,
}

/// A few values without a heap: the arguments of most calls.
#[derive(Default)]
struct Few {
    n: usize,
    few: [Value; 3],
    more: Vec<Value>,
}
impl Few {
    #[inline]
    fn push(&mut self, v: Value) {
        if self.more.is_empty() && self.n < 3 {
            self.few[self.n] = v;
            self.n += 1;
        } else {
            if self.more.is_empty() {
                self.more.reserve(8);
                self.more.extend(self.few.iter_mut().map(std::mem::take));
            }
            self.more.push(v);
        }
    }
    /// Does what is still to do ([`Value::Later`]).
    fn finish(&mut self) -> Res<()> {
        let all = if self.more.is_empty() { &mut self.few[..self.n] } else { &mut self.more[..] };
        for v in all {
            if let Value::Later(l) = v {
                *v = l.done()?.into();
            }
        }
        Ok(())
    }
    #[inline]
    fn all(&self) -> &[Value] {
        if self.more.is_empty() { &self.few[..self.n] } else { &self.more }
    }
}

impl Vm {
    pub(super) fn new() -> Vm {
        let globals = Rc::new(Globals::default());
        let piece = Rc::new(Piece { file: "".into(), text: "".into(), line: 1.into() });
        Vm {
            stack: Vec::with_capacity(256), base: 0, func: None, globals, piece, step: 0, naming: None, watch: None, caught: None, depth: 0, left: u64::MAX,
            until: None, noted: Noted::default(), shelf: Shelf::default(), watched: None, asked: 0,
        }
    }

    // ---------------------------------------------------------------------------------------- for hosts
    /// Calls a function of the file, or of the language.
    pub fn call(&mut self, host: &mut dyn Host, f: &Value, args: &[Value]) -> Res<Value> {
        self.call_named(host, f, args, &[])
    }
    pub fn call_named(&mut self, host: &mut dyn Host, f: &Value, args: &[Value], named: &[(Name, Value)]) -> Res<Value> {
        let piece = self.piece.clone();
        self.apply(host, f, args, named, &piece, Span::default(), None)
    }
    /// Everything in a value, a host's thing too.
    pub fn items(&mut self, host: &mut dyn Host, v: &Value) -> Res<Vec<Value>> {
        match v {
            Value::Host(h) => host.items(h),
            Value::Record(_) if let Some(f) = own(v, "__iter__") => {
                let given = self.call(host, &f, &[])?;
                self.items(host, &given)
            }
            v => v.items(),
        }
    }
    /// `len(v)`, by a record's own `__len__` where it has one.
    pub fn length(&mut self, host: &mut dyn Host, v: &Value) -> Res<usize> {
        match v {
            Value::Host(_) => self.items(host, v).map(|v| v.len()),
            Value::Record(_) if let Some(f) = own(v, "__len__") => {
                let n = self.call(host, &f, &[])?.need_whole("what __len__ gives")?;
                usize::try_from(n).map_err(|_| value_error("__len__ gave less than 0"))
            }
            v => v.length(),
        }
    }
    /// Whether `v` counts as true, by a record's own `__bool__` or `__len__` where it has one.
    pub fn truthy(&mut self, host: &mut dyn Host, v: &Value) -> Res<bool> {
        if let Value::Record(_) = v {
            if let Some(f) = own(v, "__bool__") {
                return self.call(host, &f, &[])?.truthy();
            }
            if own(v, "__len__").is_some() {
                return Ok(self.length(host, v)? > 0);
            }
        }
        v.truthy()
    }
    fn compare(&mut self, host: &mut dyn Host, op: Cmp, a: &Value, b: &Value) -> Res<Value> {
        if let (Cmp::In | Cmp::NotIn, Value::Record(_)) = (op, b) {
            let has = if let Some(f) = own(b, "__contains__") {
                let said = self.call(host, &f, std::slice::from_ref(a))?;
                Some(self.truthy(host, &said)?)
            } else if own(b, "__iter__").is_some() {
                Some(self.items(host, b)?.iter().any(|x| x.equals(a)))
            } else {
                None
            };
            if let Some(has) = has {
                return Ok(Value::Bool(has == matches!(op, Cmp::In)));
            }
        }
        let by = match op {
            Cmp::Eq | Cmp::Ne => "__eq__",
            Cmp::Lt => "__lt__",
            Cmp::Le => "__le__",
            Cmp::Gt => "__gt__",
            Cmp::Ge => "__ge__",
            _ => "",
        };
        if let Some(f) = own(a, by) {
            let said = self.call(host, &f, std::slice::from_ref(b))?;
            return if op == Cmp::Ne { Ok(Value::Bool(!self.truthy(host, &said)?)) } else { Ok(said) };
        }
        compared(op, a, b)
    }
    /// `str(v)`, or `repr(v)`, by an object's own word for it.
    pub fn text(&mut self, host: &mut dyn Host, v: &Value, exact: bool) -> Res<Value> {
        let f = own(v, "__str__").filter(|_| !exact).or_else(|| own(v, "__repr__"));
        match f {
            Some(f) => self.call(host, &f, &[]),
            None => Ok(if exact { v.repr() } else { v.text() }.into()),
        }
    }
    /// `print` of the file.
    pub fn print(&mut self, text: String) {
        self.noted.printed.push(text);
    }
    /// One turn of work, against the budget: for a host that loops on the file's behalf.
    #[inline]
    pub fn tick(&mut self) -> Res<()> {
        self.left = self.left.wrapping_sub(1);
        if self.left & 0x3ff == 0 || self.left > 1 << 62 { self.spent() } else { Ok(()) }
    }
    #[cold]
    fn spent(&mut self) -> Res<()> {
        if self.left == 0 || self.left > 1 << 62 {
            self.left = 0;
            return fail("BudgetError", "the file takes more steps than it may: a loop that never ends?");
        }
        if self.until.is_some_and(|t| Instant::now() > t) {
            return fail("BudgetError", "the file runs longer than it may, and was stopped here");
        }
        Ok(())
    }

    // ---------------------------------------------------------------------------------------- for typed code
    /// Nothing listens to what each step reads.
    pub(super) fn may_skip(&self) -> bool {
        self.watched.is_none()
    }
    pub(super) fn slots(&self, base: usize) -> &[Value] {
        &self.stack[base..]
    }
    /// The slots of the running function, and that function.
    pub(super) fn running(&self) -> (usize, Option<Rc<Func>>) {
        (self.base, self.func.clone())
    }
    pub(super) fn put_slot(&mut self, at: usize, v: Value) {
        self.stack[at] = v;
    }
    pub(super) fn note_global(&mut self, g: &Rc<Globals>, slot: u32) {
        if let Some(version) = g.note(slot, self.step) {
            if Rc::ptr_eq(g, &self.shelf.home) {
                self.noted.reads.push((slot, version));
            }
        }
    }
    /// So many turns of the budget are used; `None`: it is over, which the interpreter says.
    pub(super) fn took(&mut self, turns: u64) -> Option<()> {
        if self.left <= turns {
            return None;
        }
        self.left -= turns;
        self.tick().ok()
    }

    // ---------------------------------------------------------------------------------------- names
    /// A name the running function brought along.
    pub(super) fn captured(&self, i: u16) -> Option<&Rc<RefCell<Value>>> {
        self.func.as_ref()?.captured.get(i as usize)
    }
    /// A name of the file that has a value, read as [`Vm::global`] reads it.
    pub(super) fn known(&mut self, slot: u32) -> Option<Value> {
        if self.globals.is_unset(slot) {
            return None;
        }
        let (v, version) = self.globals.read(slot, self.step);
        if let Some(r) = &mut self.watched {
            r.read(&self.globals, slot);
        }
        if let Some(version) = version {
            if Rc::ptr_eq(&self.globals, &self.shelf.home) {
                self.noted.reads.push((slot, version));
            }
        }
        v
    }
    #[inline]
    pub(super) fn local(&self, s: u16) -> &Value {
        &self.stack[self.base + s as usize]
    }
    #[inline]
    fn read(&mut self, host: &mut dyn Host, v: Var, name: &Name) -> Res<Value> {
        let got = match v {
            Var::Local(s) => match self.local(s) {
                Value::Cell(c) => c.borrow().clone(),
                v => v.clone(),
            },
            Var::Captured(i) => self.func.as_ref().expect("only a function captures").captured[i as usize].borrow().clone(),
            Var::Global(s) => return self.global(host, s, name),
        };
        if let Value::Unset = got {
            return fail("NameError", format!("{name} has no value yet"));
        }
        Ok(got)
    }
    #[inline]
    fn global(&mut self, host: &mut dyn Host, slot: u32, name: &Name) -> Res<Value> {
        let (v, version) = self.globals.read(slot, self.step);
        if let Some(r) = &mut self.watched {
            r.read(&self.globals, slot);
        }
        if let Some(version) = version {
            // a function of an imported file reads names of its own file: the import stands for those
            if Rc::ptr_eq(&self.globals, &self.shelf.home) {
                self.noted.reads.push((slot, version));
            }
        }
        match v {
            Some(v) => Ok(v),
            None => self.foreign(host, name),
        }
    }
    /// A name the file never gave: the host's, or a mistake.
    #[cold]
    fn foreign(&mut self, host: &mut dyn Host, name: &Name) -> Res<Value> {
        if let Some(v) = host.constant(name) {
            if let Some(r) = &mut self.watched {
                r.constant(name, &v);
            }
            if !self.noted.constants.iter().any(|c| c.0 == *name) {
                self.noted.constants.push((name.clone(), v.clone()));
            }
            return Ok(v);
        }
        if host.functions().contains(&&**name) {
            return fail("TypeError", format!("{name} is called: {name}(...)"));
        }
        if let Some(v) = native::named(name) {
            return Ok(v);
        }
        let mut all: Vec<String> = self.globals.given().iter().map(|n| n.to_string()).collect();
        if let Some(f) = &self.func {
            all.extend(f.def.locals.iter().map(|n| n.to_string()));
        }
        all.extend(host.functions().iter().map(|n| n.to_string()));
        all.extend(native::names().filter(|n| !n.contains('.')).map(str::to_owned));
        let e = error("NameError", format!("{name} is not defined"));
        let modules = ["np", "math"].iter().find(|m| native::named(&format!("{m}.{name}")).is_some());
        Err(match modules {
            Some(m) => e.hint(format!("{m}.{name}")),
            None => e.nearest(name, all.iter().map(String::as_str)),
        })
    }
    #[inline]
    pub(super) fn write(&mut self, v: Var, x: Value) {
        match v {
            Var::Local(s) => match &mut self.stack[self.base + s as usize] {
                Value::Cell(c) => *c.borrow_mut() = x,
                slot => *slot = x,
            },
            Var::Captured(i) => *self.func.as_ref().expect("only a function captures").captured[i as usize].borrow_mut() = x,
            Var::Global(s) => self.globals.write(s, Some(x), self.step),
        }
    }

    // ---------------------------------------------------------------------------------------- statements
    /// Runs a piece at the top of its file.
    pub(super) fn top(&mut self, host: &mut dyn Host, body: &[Stmt], locals: usize, cells: &[u16]) -> Res<()> {
        let base = self.stack.len();
        let before = std::mem::replace(&mut self.base, base);
        let func = self.func.take();
        self.stack.resize(base + locals, Value::Unset);
        for s in cells {
            self.stack[base + *s as usize] = sweep::cell(Value::Unset);
        }
        let r = self.block(host, body);
        self.stack.truncate(base);
        (self.base, self.func) = (before, func);
        match r? {
            Flow::Return(_) => fail("SyntaxError", "`return` stands in a function"),
            Flow::Break | Flow::Continue => fail("SyntaxError", "`break` and `continue` stand in a loop"),
            Flow::Next => Ok(()),
        }
    }

    fn block(&mut self, host: &mut dyn Host, body: &[Stmt]) -> Res<Flow> {
        let mut i = 0;
        while let Some(s) = body.get(i) {
            if s.stretch.is_ready() {
                if let Some((n, flow)) = typed::stretch(self, &body[i..]) {
                    match flow {
                        typed::End::Next => i += n,
                        typed::End::Break => return Ok(Flow::Break),
                        typed::End::Continue => return Ok(Flow::Continue),
                        typed::End::Return(v) => return Ok(Flow::Return(v)),
                    }
                    continue;
                }
            }
            i += 1;
            match self.stood(host, s) {
                Ok(Flow::Next) => {}
                Ok(f) => return Ok(f),
                Err(mut e) => {
                    if e.at.is_empty() {
                        self.explain(&mut e, s.at, &[]);
                    }
                    return Err(e);
                }
            }
        }
        Ok(Flow::Next)
    }

    /// Runs a statement; one who watches the run knows which.
    #[inline]
    fn stood(&mut self, host: &mut dyn Host, s: &Stmt) -> Res<Flow> {
        if self.watch.is_none() {
            return self.stmt(host, s);
        }
        let before = self.watch.as_ref().map(|w| w.enter(&self.piece, s.at));
        let r = self.stmt(host, s);
        self.out(before);
        r
    }
    fn stmt(&mut self, host: &mut dyn Host, s: &Stmt) -> Res<Flow> {
        match &s.kind {
            Do::Expr(e) => {
                self.eval(host, e)?;
            }
            Do::Assign(targets, e) => {
                if let ([Target::Name(Var::Local(s), ..)], Kind::Binary(..) | Kind::Plain(..)) = (&targets[..], &e.kind) {
                    let v = self.eval(host, e)?;
                    self.write(Var::Local(*s), v);
                    return Ok(Flow::Next);
                }
                if let (Kind::Call(_), Some(Target::Name(_, n, _))) = (&e.kind, targets.last()) {
                    self.naming = Some(n.clone());
                }
                let v = self.eval(host, e)?;
                let (last, first) = targets.split_last().expect("an assignment has a target");
                for t in first {
                    self.assign(host, t, v.clone())?;
                }
                self.assign(host, last, v)?;
            }
            Do::Update(t, op, e) => self.update(host, t, *op, e)?,
            Do::If(test, a, b) => {
                let yes = self.truth(host, test)?;
                return self.block(host, if yes { a } else { b });
            }
            Do::For(l, body, other) => return self.repeat(host, l, body, other),
            Do::While(test, body, other) => {
                while self.truth(host, test)? {
                    self.tick()?;
                    match self.block(host, body)? {
                        Flow::Break => return Ok(Flow::Next),
                        Flow::Return(v) => return Ok(Flow::Return(v)),
                        _ => {}
                    }
                }
                return self.block(host, other);
            }
            Do::Return(e) => {
                return Ok(Flow::Return(match e {
                    Some(e) => self.eval(host, e)?,
                    None => Value::None,
                }));
            }
            Do::Break => return Ok(Flow::Break),
            Do::Continue => return Ok(Flow::Continue),
            Do::Pass | Do::Outer(_) => {}
            Do::Def(v, _, def) => {
                let f = self.function(host, def)?;
                self.write(*v, f);
            }
            Do::Del(targets) => {
                for t in targets {
                    match t {
                        Target::Name(v, n, _) => {
                            self.read(host, *v, n)?;
                            match v {
                                Var::Global(s) => self.globals.write(*s, None, self.step),
                                v => self.write(*v, Value::Unset),
                            }
                        }
                        Target::Item(b, _) => {
                            let (of, key) = (self.eval(host, &b[0])?, self.eval(host, &b[1])?);
                            index::delete(&of, &key)?;
                        }
                        _ => return fail("SyntaxError", "this cannot be deleted"),
                    }
                }
            }
            Do::Raise(None) => return Err(self.caught.clone().unwrap_or_else(|| error("RuntimeError", "nothing was caught that could be raised again"))),
            Do::Raise(Some((kind, Some(made)))) if kind.is_empty() => {
                let e = self.eval(host, made)?;
                return Err(match &e {
                    Value::Native(n) if n.name.ends_with("Error") => error(n.name, ""),
                    Value::Record(r) if let (Some(k), Some(m)) = (r.get().named("kind").and_then(Value::str), r.get().named("message")) => error(k, m.text()),
                    v => type_error(format!("an error is raised, ValueError(text), not {}", v.said())),
                });
            }
            Do::Raise(Some((kind, message))) => {
                let text = message.as_ref().map(|e| self.eval(host, e)).transpose()?.map_or_else(String::new, |v| v.text());
                return Err(error(kind, text));
            }
            Do::Assert(test, message) => {
                if !self.truth(host, test)? {
                    let text = match message {
                        Some(e) => self.eval(host, e)?.text(),
                        None => format!("{} does not hold", self.piece.source(test.at)),
                    };
                    let mut e = error("AssertionError", text);
                    self.explain(&mut e, test.at, &[test]);
                    return Err(e);
                }
            }
            Do::Try(body, catches, other) => return self.attempt(host, body, catches, other),
            Do::Finally(body, end) => {
                let r = self.block(host, body);
                if matches!(&r, Err(e) if matches!(&*e.kind, "BudgetError" | "MemoryError")) {
                    return r;
                }
                return match self.block(host, end)? {
                    Flow::Next => r,
                    f => Ok(f),
                };
            }
            Do::Import(module, v, _) => {
                let m = self.import(host, module)?;
                self.write(*v, Value::Module(m));
            }
            Do::ImportNames(module, names) => {
                if let Some(root) = native::root(module) {
                    for (n, v, _) in names {
                        let f = native::named(&format!("{root}.{n}")).ok_or_else(|| error("ImportError", format!("there is no {root}.{n} here")))?;
                        self.write(*v, f);
                    }
                    return Ok(Flow::Next);
                }
                let m = self.import(host, module)?;
                for (n, v, _) in names {
                    let x = m.globals.named(n).ok_or_else(|| {
                        let all = m.globals.given();
                        error("ImportError", format!("{module} gives no {n}")).nearest(n, all.iter().map(|n| &**n))
                    })?;
                    self.write(*v, x);
                }
            }
        }
        Ok(Flow::Next)
    }

    fn attempt(&mut self, host: &mut dyn Host, body: &[Stmt], catches: &[Catch], other: &[Stmt]) -> Res<Flow> {
        let e = match self.block(host, body) {
            Ok(Flow::Next) => return self.block(host, other),
            Ok(f) => return Ok(f),
            Err(e) if matches!(&*e.kind, "BudgetError" | "MemoryError") => return Err(e),
            Err(e) => e,
        };
        self.naming = None;
        let fits = |n: &str| {
            n == &*e.kind
                || match n {
                    "Exception" | "BaseException" => true,
                    "ArithmeticError" => matches!(&*e.kind, "ZeroDivisionError" | "OverflowError"),
                    "LookupError" => matches!(&*e.kind, "KeyError" | "IndexError"),
                    "ValueError" => matches!(&*e.kind, "AxisError"),
                    _ => false,
                }
        };
        for c in catches {
            if c.names.is_empty() || c.names.iter().any(|n| fits(n)) {
                if let Some((v, _)) = &c.bind {
                    self.write(*v, e.message.as_str().into());
                }
                let before = self.caught.replace(e);
                let r = self.block(host, &c.body);
                self.caught = before;
                return r;
            }
        }
        Err(e)
    }

    fn repeat(&mut self, host: &mut dyn Host, l: &Loop, body: &[Stmt], other: &[Stmt]) -> Res<Flow> {
        let mut out = None;
        self.over(host, l, |vm, host| {
            Ok(match vm.block(host, body)? {
                Flow::Break => {
                    out = Some(Flow::Next);
                    false
                }
                Flow::Return(v) => {
                    out = Some(Flow::Return(v));
                    false
                }
                _ => true,
            })
        })?;
        match out {
            Some(f) => Ok(f),
            None => self.block(host, other),
        }
    }
    /// `f` for every turn of a loop, its names given, until it says no.
    fn over(&mut self, host: &mut dyn Host, l: &Loop, mut f: impl FnMut(&mut Vm, &mut dyn Host) -> Res<bool>) -> Res<()> {
        // `for i, v in enumerate(x)` and `for a, b in zip(x, y)`: each to its name, no pair is made
        if let (Target::Tuple(names, None, _), Kind::Call(c)) = (&l.target, &l.over.kind) {
            if let (Kind::Const(Value::Native(n)), true, false) = (&c.func.kind, c.named.is_empty(), c.args.iter().any(|a| matches!(a.kind, Kind::Star(_)))) {
                let counts = n.name == "enumerate" && names.len() == 2 && c.args.len() == 1;
                if counts || n.name == "zip" && names.len() == c.args.len() {
                    let mut sides = Vec::with_capacity(c.args.len());
                    for a in &c.args {
                        let v = self.eval(host, a)?;
                        sides.push(self.items(host, &v).map_err(|e| self.explained(e, a.at, &[a]))?.into_iter());
                    }
                    let turns = sides.iter().map(ExactSizeIterator::len).min().unwrap_or(0);
                    for i in 0..turns {
                        self.tick()?;
                        if counts {
                            self.assign(host, &names[0], i.into())?;
                        }
                        for (name, s) in names[counts as usize..].iter().zip(&mut sides) {
                            self.assign(host, name, s.next().expect("counted above"))?;
                        }
                        if !f(self, host)? {
                            break;
                        }
                    }
                    return Ok(());
                }
            }
        }
        let over = self.eval(host, &l.over)?;
        self.each(host, &over, |vm, host, v| {
            vm.assign(host, &l.target, v)?;
            f(vm, host)
        })
    }
    /// `f` for everything in a value until it says no.
    fn each(&mut self, host: &mut dyn Host, over: &Value, mut f: impl FnMut(&mut Vm, &mut dyn Host, Value) -> Res<bool>) -> Res<()> {
        match over {
            Value::Range(r) => {
                for i in 0..range_len(r) as i64 {
                    self.tick()?;
                    if !f(self, host, Value::Int(r[0] + i * r[2]))? {
                        break;
                    }
                }
            }
            // a list may grow while it is gone through
            Value::List(v) => {
                let mut i = 0;
                loop {
                    let Some(x) = v.get().get(i).cloned() else { break };
                    self.tick()?;
                    if !f(self, host, x)? {
                        break;
                    }
                    i += 1;
                }
            }
            Value::Iter(v) => loop {
                let Some(x) = v.borrow_mut().next() else { break };
                self.tick()?;
                if !f(self, host, x)? {
                    break;
                }
            },
            v => {
                for x in self.items(host, v)? {
                    self.tick()?;
                    if !f(self, host, x)? {
                        break;
                    }
                }
            }
        }
        Ok(())
    }

    /// What `base[...] = v` stores into. An array that a host's thing gives is made for the asking, so it goes back to
    /// that attribute afterwards: `mesh.points[0] = p`.
    fn base(&mut self, host: &mut dyn Host, e: &Expr) -> Res<(Value, Option<(Rc<Handle>, Name)>)> {
        if let Kind::Attr(of, _, name) = &e.kind {
            let x = self.eval(host, of)?;
            let v = self.attribute(host, &x, name).map_err(|x| self.explained(x, e.at, &[of]))?;
            return Ok(match (x, v) {
                (Value::Host(h), v @ Value::Array(_)) => (v, Some((h, name.clone()))),
                (_, v) => (v, None),
            });
        }
        Ok((self.eval(host, e)?, None))
    }
    fn assign(&mut self, host: &mut dyn Host, t: &Target, v: Value) -> Res<()> {
        match t {
            Target::Name(var, ..) => {
                self.write(*var, v);
                Ok(())
            }
            Target::Item(b, at) => {
                let (of, from) = self.base(host, &b[0])?;
                let key = self.eval(host, &b[1])?;
                let r = self.set_item(host, &of, &key, v);
                r.and_then(|()| from.map_or(Ok(()), |(h, n)| host.set_attr(&h, &n, of))).map_err(|e| self.explained(e, *at, &[&b[0], &b[1]]))
            }
            Target::Attr(of, name, at) => {
                let x = self.eval(host, of)?;
                let r = self.set_attribute(host, &x, name, v);
                r.map_err(|e| self.explained(e, *at, &[]))
            }
            Target::Tuple(parts, rest, at) => {
                let all = match &v {
                    Value::Tuple(t) if t.len() == parts.len() && rest.is_none() => {
                        for (p, x) in parts.iter().zip(t.iter()) {
                            self.assign(host, p, x.clone())?;
                        }
                        return Ok(());
                    }
                    v => self.items(host, v).map_err(|e| self.explained(e, *at, &[]))?,
                };
                let fits = if rest.is_some() { all.len() + 1 >= parts.len() } else { all.len() == parts.len() };
                if !fits {
                    let e = value_error(format!("{} values for {}{} names", all.len(), if rest.is_some() { "at least " } else { "" }, parts.len() - rest.is_some() as usize));
                    return Err(self.explained(e, *at, &[]));
                }
                let more = all.len() + 1 - parts.len();
                let mut all = all.into_iter();
                for (i, p) in parts.iter().enumerate() {
                    let x = if *rest == Some(i) { all.by_ref().take(more).collect::<Vec<_>>().into() } else { all.next().expect("counted above") };
                    self.assign(host, p, x)?;
                }
                Ok(())
            }
        }
    }

    fn update(&mut self, host: &mut dyn Host, t: &Target, op: Bin, e: &Expr) -> Res<()> {
        let join = |vm: &mut Vm, host: &mut dyn Host, old: &Value, new: &Value| -> Res<Option<Value>> {
            if let (Value::Float(a), Value::Float(b)) = (old, new) {
                return ops::floats(op, *a, *b).map(|v| Some(Value::Float(v)));
            }
            if matches!(old, Value::Host(_)) || matches!(new, Value::Host(_)) {
                return vm.binary(host, op, old, new).map(Some);
            }
            ops::update(op, old, new)
        };
        match t {
            Target::Name(v, n, at) => {
                let new = self.eval(host, e)?;
                if let Var::Local(s) = v {
                    let slot = &mut self.stack[self.base + *s as usize];
                    if let Some(r) = quick(op, slot, &new) {
                        *slot = r;
                        return Ok(());
                    }
                }
                let old = self.read(host, *v, n)?;
                if let Some(x) = join(self, host, &old, &new).map_err(|x| self.explained(x, Span { from: at.from, to: e.at.to }, &[e]))? {
                    drop(old);
                    self.write(*v, x);
                } else if let Var::Global(s) = v {
                    // the name's thing is changed, and this statement gave it
                    self.globals.write(*s, Some(old), self.step);
                }
            }
            Target::Item(b, at) => {
                let (of, from) = self.base(host, &b[0])?;
                let key = self.eval(host, &b[1])?;
                let new = self.eval(host, e)?;
                let whole = Span { from: at.from, to: e.at.to };
                let old = self.item(host, &of, &key).map_err(|x| self.explained(x, *at, &[&b[0], &b[1]]))?;
                // a view of an array takes it in place; anything else is put back
                let x = join(self, host, &old, &new).map_err(|x| self.explained(x, whole, &[e]))?;
                let x = match (&of, x) {
                    (Value::Array(_), None) if from.is_some() || !is_view(&key) => old,
                    (_, None) => return Ok(()),
                    (_, Some(x)) => x,
                };
                let r = self.set_item(host, &of, &key, x);
                r.and_then(|()| from.map_or(Ok(()), |(h, n)| host.set_attr(&h, &n, of))).map_err(|e| self.explained(e, whole, &[&b[0], &b[1]]))?;
            }
            Target::Attr(of, name, _) => {
                let x = self.eval(host, of)?;
                let new = self.eval(host, e)?;
                let old = self.attribute(host, &x, name)?;
                // an array changed in place is put back all the same where the host gave a copy of its own
                let v = join(self, host, &old, &new)?.or_else(|| matches!(x, Value::Host(_)).then_some(old));
                if let Some(v) = v {
                    self.set_attribute(host, &x, name, v)?;
                }
            }
            Target::Tuple(..) => return Err(error("SyntaxError", "one thing at a time is changed in place")),
        }
        Ok(())
    }

    // ---------------------------------------------------------------------------------------- expressions
    fn truth(&mut self, host: &mut dyn Host, e: &Expr) -> Res<bool> {
        match self.eval(host, e)? {
            Value::Bool(b) => Ok(b),
            v => self.truthy(host, &v).map_err(|x| self.explained(x, e.at, &[e])),
        }
    }

    #[inline]
    pub(super) fn eval(&mut self, host: &mut dyn Host, e: &Expr) -> Res<Value> {
        // the cheap ones here, everything else beside
        match &e.kind {
            Kind::Const(v) => return Ok(v.clone()),
            Kind::Name(Var::Local(s), _) => match self.local(*s) {
                Value::Cell(_) | Value::Unset => {}
                v => return Ok(v.clone()),
            },
            Kind::Plain(e, tries) => {
                if tries.worth() {
                    if let Some(v) = self.plain(e) {
                        tries.went();
                        return Ok(v);
                    }
                }
                return self.eval(host, e);
            }
            _ => {}
        }
        match self.compute(host, e) {
            Ok(Value::Later(l)) => self.settled(&l, e),
            Ok(v) => Ok(v),
            Err(x) => Err(self.explained(x, e.at, &[e])),
        }
    }
    /// An operand: as [`Vm::eval`], but a sum over a large array may still be to do ([`Value::Later`]).
    #[inline]
    fn part(&mut self, host: &mut dyn Host, e: &Expr) -> Res<Value> {
        if let Kind::Plain(e, tries) = &e.kind {
            if tries.worth() {
                if let Some(v) = self.plain(e) {
                    tries.went();
                    return Ok(v);
                }
            }
            return self.part(host, e);
        }
        self.compute(host, e).map_err(|x| self.explained(x, e.at, &[e]))
    }
    #[cold]
    fn settled(&self, l: &later::Later, e: &Expr) -> Res<Value> {
        l.done().map(Value::from).map_err(|x| self.explained(x, e.at, &[e]))
    }
    /// The next operand, `before` being the one before it: what is still to do is done first if this one could change it.
    fn beside(&mut self, host: &mut dyn Host, before: &mut Value, e: &Expr) -> Res<Value> {
        if let Value::Later(l) = before {
            if !self.is_quiet(e) {
                *before = l.done()?.into();
            }
        }
        self.part(host, e)
    }
    /// Whether an expression surely changes nothing: names, numbers, sums, numpy's functions. Asked before large sums only.
    fn is_quiet(&self, e: &Expr) -> bool {
        // what a record does in a sum is the file's own
        let plain = |v: &Value| !matches!(v, Value::Record(_) | Value::Host(_) | Value::Class(_) | Value::Iter(_));
        let all = |v: &[Expr]| v.iter().all(|e| self.is_quiet(e));
        match &e.kind {
            Kind::Plain(e, _) => self.is_quiet(e),
            Kind::Const(_) => true,
            Kind::Name(..) | Kind::Attr(..) if self.lies(e).is_some() => self.lies(e).as_ref().is_some_and(plain),
            Kind::Attr(of, w, _) => matches!(w, Word::T | Word::shape | Word::size | Word::ndim) && self.is_quiet(of),
            Kind::Unary(_, a) => self.is_quiet(a),
            Kind::Binary(_, b) => all(&b[..]),
            Kind::Compare(a, rest) => self.is_quiet(a) && rest.iter().all(|r| self.is_quiet(&r.1)),
            Kind::Tuple(v) | Kind::List(v) => all(v),
            Kind::Slice(p) => p.iter().flatten().all(|e| self.is_quiet(e)),
            Kind::Item(b) => all(&b[..]) && match self.lies(&b[0]) {
                Some(Value::Array(_)) => true,
                Some(Value::Tuple(t)) => t.len() < 16 && t.iter().all(plain),
                Some(Value::List(l)) => l.get().len() < 16 && l.get().iter().all(plain),
                _ => false,
            },
            Kind::Call(c) => all(&c.args) && c.named.iter().all(|n| n.0.as_ref().is_some_and(|n| &**n != "out") && self.is_quiet(&n.1)) && match &c.func.kind {
                Kind::Const(Value::Native(n)) => n.one.is_some() || matches!(n.name, "abs" | "float" | "int" | "len") || later::is_known(n),
                Kind::Attr(of, Word::sum | Word::mean | Word::min | Word::max | Word::any | Word::all | Word::astype | Word::reshape | Word::copy | Word::clip, _) => {
                    matches!(self.lies(of), Some(Value::Array(_)))
                }
                _ => false,
            },
            _ => false,
        }
    }
    /// The value of a name, or of what a record holds under one, as it lies there.
    fn lies(&self, e: &Expr) -> Option<Value> {
        match &e.kind {
            Kind::Name(Var::Local(s), _) => Some(match self.local(*s) {
                Value::Cell(c) => c.borrow().clone(),
                v => v.clone(),
            }),
            Kind::Name(Var::Captured(i), _) => Some(self.func.as_ref()?.captured[*i as usize].borrow().clone()),
            Kind::Name(Var::Global(s), _) => self.globals.get(*s),
            Kind::Attr(of, _, n) => match self.lies(of)? {
                Value::Record(r) => r.get().named(n).cloned(),
                _ => None,
            },
            _ => None,
        }
    }

    /// The value of an expression, or the sum that gives it ([`Value::Later`]).
    fn compute(&mut self, host: &mut dyn Host, e: &Expr) -> Res<Value> {
        match &e.kind {
            Kind::Plain(e, _) => self.compute(host, e),
            Kind::Const(v) => Ok(v.clone()),
            Kind::Name(v, n) => self.read(host, *v, n),
            Kind::Binary(op, b) => {
                // numbers that lie ready are not copied out first
                let x = match self.ready(&b[0]) {
                    Some(x) => {
                        if let Some(r) = self.ready(&b[1]).and_then(|y| quick(*op, x, y)) {
                            return Ok(r);
                        }
                        x.clone()
                    }
                    None => self.part(host, &b[0])?,
                };
                if let Some(r) = self.ready(&b[1]).and_then(|y| quick(*op, &x, y)) {
                    return Ok(r);
                }
                let mut x = x;
                let y = self.beside(host, &mut x, &b[1])?;
                if let Some(r) = quick(*op, &x, &y) {
                    return Ok(r);
                }
                if let (Value::Array(_) | Value::Later(_), _) | (_, Value::Array(_) | Value::Later(_)) = (&x, &y) {
                    if let Some(r) = later::binary(*op, &x, &y) {
                        return r;
                    }
                }
                self.binary(host, *op, &finished(x)?, &finished(y)?)
            }
            Kind::Unary(op, a) => {
                let v = self.part(host, a)?;
                if let (Value::Array(_) | Value::Later(_), Some(r)) = (&v, later::unary(*op, &v)) {
                    return r;
                }
                let v = finished(v)?;
                if let (Un::Neg, Some(f)) = (op, own(&v, "__neg__")) {
                    return self.call(host, &f, &[]);
                }
                if let (Un::Not, Value::Record(_)) = (op, &v) {
                    return Ok(Value::Bool(!self.truthy(host, &v)?));
                }
                if let (Un::Neg, Value::Float(v)) = (op, &v) { Ok(Value::Float(-v)) } else { ops::unary(*op, &v) }
            }
            Kind::Item(b) => {
                let of = match (&b[0].kind, &b[1].kind) {
                    (Kind::Const(Value::Native(n)), _) if matches!(n.name, "np.r_" | "np.c_" | "np.mgrid") => {
                        let key = self.eval(host, &b[1])?;
                        return np::bracket(n.name, &key);
                    }
                    _ => self.eval(host, &b[0])?,
                };
                let key = self.eval(host, &b[1])?;
                self.item(host, &of, &key)
            }
            Kind::Call(c) => self.call_expr(host, c, e.at),
            Kind::Attr(of, w, n) => {
                let v = self.eval(host, of)?;
                self.attr(host, &v, *w, n)
            }
            Kind::Bool(all, v) => {
                let (last, first) = v.split_last().expect("two or more");
                for e in first {
                    let x = self.eval(host, e)?;
                    if self.truthy(host, &x)? != *all {
                        return Ok(x);
                    }
                }
                self.eval(host, last)
            }
            Kind::Compare(a, rest) => {
                if let (Some(x), [(op, b)]) = (self.ready(a), &rest[..]) {
                    match self.ready(b) {
                        // it may say itself what is in it
                        Some(Value::Record(_)) | None => {}
                        Some(y) if !matches!(x, Value::Record(_)) => return compared(*op, x, y),
                        Some(_) => {}
                    }
                }
                if let [(op, b)] = &rest[..] {
                    let mut x = self.part(host, a)?;
                    let y = self.beside(host, &mut x, b)?;
                    if let (Value::Array(_) | Value::Later(_), _) | (_, Value::Array(_) | Value::Later(_)) = (&x, &y) {
                        if let Some(r) = later::compare(*op, &x, &y) {
                            return r;
                        }
                    }
                    return self.compare(host, *op, &finished(x)?, &finished(y)?);
                }
                let mut x = self.eval(host, a)?;
                for (i, (op, b)) in rest.iter().enumerate() {
                    let y = self.eval(host, b)?;
                    let r = self.compare(host, *op, &x, &y)?;
                    if i + 1 == rest.len() {
                        return Ok(r);
                    }
                    if !r.truthy()? {
                        return Ok(r);
                    }
                    x = y;
                }
                unreachable!("a comparison has two sides")
            }
            Kind::If(b) => {
                let k = if self.truth(host, &b[1])? { 0 } else { 2 };
                self.eval(host, &b[k])
            }
            Kind::Tuple(v) => self.many(host, v).map(Value::tuple),
            Kind::List(v) => self.many(host, v).map(Value::from),
            Kind::Set(v) => ops::set_of(self.many(host, v)?),
            Kind::Dict(v) => {
                let mut d = Dict::default();
                for (k, v) in v {
                    match k {
                        Some(k) => {
                            let k = self.eval(host, k)?;
                            d.set(k, self.eval(host, v)?)?;
                        }
                        None => match self.eval(host, v)? {
                            Value::Dict(o) => o.get().read_all().iter().try_for_each(|(k, v)| d.set(k.clone(), v.clone()))?,
                            v => return Err(type_error(format!("** spreads a dict, not a {}", v.type_name()))),
                        },
                    }
                }
                Ok(d.into())
            }
            Kind::Slice(p) => {
                let mut part = |e: &Option<Expr>| e.as_ref().map_or(Ok(Value::None), |e| self.eval(host, e));
                Ok(Value::Slice(Rc::new([part(&p[0])?, part(&p[1])?, part(&p[2])?])))
            }
            Kind::Lambda(def) => self.function(host, def),
            Kind::Comp(c) => self.gather(host, c),
            Kind::Join(parts) => self.join(host, parts),
            Kind::Walrus(v, _, a) => {
                let x = self.eval(host, a)?;
                self.write(*v, x.clone());
                Ok(x)
            }
            Kind::Star(_) => fail("SyntaxError", "a `*` stands in a call or a list"),
        }
    }
    /// The value of a constant or of a function's own name, where it lies.
    #[inline(always)]
    fn ready<'a>(&'a self, e: &'a Expr) -> Option<&'a Value> {
        match &e.kind {
            Kind::Const(v) => Some(v),
            Kind::Name(Var::Local(s), _) => match self.local(*s) {
                Value::Cell(_) | Value::Unset => None,
                v => Some(v),
            },
            _ => None,
        }
    }
    fn many(&mut self, host: &mut dyn Host, v: &[Expr]) -> Res<Vec<Value>> {
        let mut out = Vec::with_capacity(v.len());
        for e in v {
            if let Kind::Star(inner) = &e.kind {
                let x = self.eval(host, inner)?;
                out.extend(self.items(host, &x)?);
            } else {
                out.push(self.eval(host, e)?);
            }
        }
        Ok(out)
    }

    pub(super) fn binary(&mut self, host: &mut dyn Host, op: Bin, a: &Value, b: &Value) -> Res<Value> {
        let foreign = matches!(a, Value::Host(_)) || matches!(b, Value::Host(_));
        if foreign {
            if let Some(v) = host.binary(op, a, b)? {
                return Ok(v);
            }
        }
        // a record that says what `+` means for it: record(__add__=..., __radd__=...)
        for (on, other, names) in [(a, b, own_names(op).0), (b, a, own_names(op).1)] {
            if let Some(f) = own(on, names) {
                return self.call(host, &f, std::slice::from_ref(other));
            }
        }
        ops::binary(op, a, b)
    }
    fn item(&mut self, host: &mut dyn Host, of: &Value, key: &Value) -> Res<Value> {
        match of {
            Value::Host(h) => host.item(h, key),
            Value::Record(_) if let Some(f) = own(of, "__getitem__") => self.call(host, &f, std::slice::from_ref(key)),
            Value::Dict(d) if d.get().missing.is_some() && !d.get().has(key) => {
                if super::classes::counts(&d.get()) {
                    return Ok(Value::Int(0));
                }
                let make = d.get().missing.clone().expect("asked above");
                let v = self.call(host, &make, &[])?;
                d.change().set(key.clone(), v.clone())?;
                Ok(v)
            }
            of => index::get(of, key),
        }
    }
    fn set_item(&mut self, host: &mut dyn Host, of: &Value, key: &Value, v: Value) -> Res<()> {
        match of {
            Value::Host(h) => host.set_item(h, key, v),
            Value::Record(_) if let Some(f) = own(of, "__setitem__") => self.call(host, &f, &[key.clone(), v]).map(drop),
            of => index::set(of, key, v),
        }
    }
    /// `value.name`
    pub fn attribute(&mut self, host: &mut dyn Host, of: &Value, name: &str) -> Res<Value> {
        self.attr(host, of, Word::of(name), &name.into())
    }
    /// `value.name = v`
    pub fn set_attribute(&mut self, host: &mut dyn Host, of: &Value, name: &str, v: Value) -> Res<()> {
        match of {
            Value::Host(h) => host.set_attr(h, name, v),
            Value::Record(d) => d.change().set(name.into(), v),
            Value::Class(c) => c.names().change().set(name.into(), v),
            Value::Array(a) if let Some(i) = methods::axis(a, Word::of(name)) => index::set(of, &Value::Int(i as i64), v),
            of => Err(error("AttributeError", format!("{name} of a {} cannot be set", of.type_name()))),
        }
    }
    fn attr(&mut self, host: &mut dyn Host, of: &Value, w: Word, name: &Name) -> Res<Value> {
        match of {
            Value::Host(h) => {
                self.asked += 1;
                match host.attr(h, name)? {
                    Some(v) => Ok(v),
                    // one of its methods, to be called later
                    None if host.members(h).contains(&&**name) => Ok(Value::Bound(Rc::new((of.clone(), w, name.clone())))),
                    None => Err(lacks(host, h, name)),
                }
            }
            Value::Module(m) => m.globals.named(name).ok_or_else(|| {
                let all = m.globals.given();
                error("AttributeError", format!("{} gives no {name}", m.name)).nearest(name, all.iter().map(|n| &**n))
            }),
            Value::Record(d) => {
                let d = d.get();
                if let (None, Some(base)) = (d.named(name), d.named(super::more::BASE)) {
                    let base = base.clone();
                    drop(d);
                    return self.attr(host, &base, w, name);
                }
                if let Some(v) = d.named(name) {
                    return Ok(v.clone());
                }
                if let Some(c) = d.class().cloned() {
                    drop(d);
                    return self.of_class(host, of, &c, name).unwrap_or_else(|| {
                        let Value::Record(d) = of else { unreachable!("matched above") };
                        let (d, own) = (d.get(), c.all_names());
                        let all = d.keys().filter_map(Value::str).chain(own.iter().map(|n| &**n));
                        Err(error("AttributeError", format!("a {} has no {name}", c.name)).nearest(name, all))
                    });
                }
                Err(error("AttributeError", format!("the record has no {name}")).nearest(name, d.keys().filter_map(Value::str)))
            }
            Value::Class(c) => self.of_class(host, of, c, name).unwrap_or_else(|| {
                let own = c.all_names();
                Err(error("AttributeError", format!("{} has no {name}", c.name)).nearest(name, own.iter().map(|n| &**n)))
            }),
            _ => {
                if let Some(v) = methods::attr(of, w) {
                    return Ok(v);
                }
                // dict.fromkeys
                if let Some(v) = under(of, name) {
                    return Ok(v);
                }
                if methods::known(of).contains(&&**name) {
                    return Ok(Value::Bound(Rc::new((of.clone(), w, name.clone()))));
                }
                let e = methods::missing(of, name);
                // a dict written as an object: d.width
                Err(match of {
                    Value::Dict(d) if d.get().named(name).is_some() => e.hint(format!("[{name:?}] reads a dict")),
                    _ => e,
                })
            }
        }
    }

    // ---------------------------------------------------------------------------------------- calls
    fn call_expr(&mut self, host: &mut dyn Host, c: &Call, at: Span) -> Res<Value> {
        let naming = self.naming.take();
        self.tick()?;
        // any(...) and all(...) stop at the first that settles it, next(...) at the first
        if let (Kind::Const(Value::Native(n)), [Expr { kind: Kind::Comp(g), .. }, more @ ..]) = (&c.func.kind, &c.args[..]) {
            if g.kind == Gathers::Generator && matches!(n.name, "any" | "all" | "next") {
                return self.early(host, n.name, g, more);
            }
        }
        let mut method = if let Kind::Attr(of, w, n) = &c.func.kind { Some((self.part(host, of)?, *w, n)) } else { None };
        if let Some((of @ Value::Later(_), w, _)) = &mut method {
            // a sum that goes on through what is asked of it, or one that is wanted now
            let goes = matches!(w, Word::sum | Word::min | Word::max | Word::mean | Word::any | Word::all | Word::astype | Word::clip);
            if !goes || !c.args.iter().chain(c.named.iter().map(|n| &n.1)).all(|e| self.is_quiet(e)) {
                *of = finished(std::mem::take(of))?;
            }
        }
        // a function of the host is no value: its name is enough
        let mut foreign: Option<&Name> = None;
        // a plain method of an object: its function, with the object before the arguments
        let mut me = None;
        if let Some((of @ Value::Record(r), _, n)) = &method {
            let r = r.get();
            if let Some((f, Reach::Object)) = r.class().filter(|_| r.named(n).is_none()).and_then(|c| c.find(n)) {
                if let Value::Func(_) = f {
                    me = Some((of.clone(), f));
                }
            }
        }
        let method = if me.is_some() { None } else { method };
        let mut args = Few::default();
        let func = match (&method, &c.func.kind) {
            _ if let Some((of, f)) = me.take() => {
                args.push(of);
                f
            }
            (Some(_), _) => Value::None,
            (None, Kind::Name(Var::Global(s), n)) if self.globals.is_unset(*s) && host.functions().contains(&&**n) => {
                let version = self.globals.read(*s, self.step).1;
                if let (Some(v), true) = (version, Rc::ptr_eq(&self.globals, &self.shelf.home)) {
                    self.noted.reads.push((*s, v));
                }
                foreign = Some(n);
                Value::None
            }
            (None, _) => self.eval(host, &c.func)?,
        };
        if let (Value::Func(f), true) = (&func, c.named.is_empty() && args.all().is_empty()) {
            if let Some(r) = self.direct(host, f, c, at) {
                return r;
            }
        }
        let numpy = matches!(func, Value::Native(_));
        for e in &c.args {
            if let Kind::Star(inner) = &e.kind {
                let v = self.eval(host, inner)?;
                self.items(host, &v)?.into_iter().for_each(|v| args.push(v));
            } else if numpy {
                if args.all().iter().any(|v| matches!(v, Value::Later(_))) && !self.is_quiet(e) {
                    args.finish()?;
                }
                let v = self.part(host, e)?;
                args.push(v);
            } else {
                args.push(self.eval(host, e)?);
            }
        }
        if !c.named.iter().all(|n| matches!(n.1.kind, Kind::Const(_))) {
            args.finish()?;
        }
        let mut named: Vec<(Name, Value)> = Vec::new();
        for (n, e) in &c.named {
            let v = self.eval(host, e)?;
            match (n, v) {
                (Some(n), v) => named.push((n.clone(), v)),
                (None, Value::Dict(d)) => {
                    for (k, v) in d.get().read_all().iter() {
                        named.push((k.need_str("a name after **")?.into(), v.clone()));
                    }
                }
                (None, v) => return Err(type_error(format!("** spreads a dict, not a {}", v.type_name()))),
            }
        }
        if let Value::Native(n) = &func {
            if let (Some(f), [Value::Float(x)]) = (n.one, args.all()) {
                return Ok(Value::Float(f(*x)));
            }
        }
        match (&func, &method) {
            (Value::Native(n), _) => {
                if let Some(r) = later::call(n, args.all(), &named) {
                    return r;
                }
                args.finish()?;
            }
            (_, Some((of @ (Value::Array(_) | Value::Later(_)), w, n))) => {
                if let Some(r) = later::method(of, *w, n, args.all(), &named) {
                    return r;
                }
            }
            _ => {}
        }
        let method = method.map(|(of, w, n)| finished(of).map(|of| (of, w, n))).transpose()?;
        let piece = self.piece.clone();
        let place = At { piece: &piece, span: at, step: self.step, name: naming.as_deref() };
        let given = Given { args: args.all(), named: &named, at: place };
        if let Some(n) = foreign {
            let n = n.clone();
            self.asked += 1;
            let before = self.watch.as_ref().map(|w| w.enter(&piece, at));
            let r = host.call(self, &n, &given);
            self.out(before);
            return r;
        }
        // what a record has not, the host's thing under it does
        let method = method.map(|(of, w, n)| match &of {
            Value::Record(r) => {
                let r = r.get();
                let base = if r.named(n).is_none() { r.named(super::more::BASE).cloned() } else { None };
                drop(r);
                (base.unwrap_or(of), w, n)
            }
            _ => (of, w, n),
        });
        match method {
            None => self.apply(host, &func, given.args, given.named, &piece, at, naming.as_deref()),
            Some((of, w, n)) => match &of {
                Value::Host(h) => match self.ask(host, h, n, &given)? {
                    Some(v) => Ok(v),
                    None => {
                        let f = host.attr(h, n)?.ok_or_else(|| lacks(host, h, n))?;
                        self.apply(host, &f, given.args, given.named, &piece, at, naming.as_deref())
                    }
                },
                Value::Module(_) | Value::Record(_) | Value::Class(_) | Value::Native(_) => {
                    let f = self.attr(host, &of, w, n)?;
                    self.apply(host, &f, given.args, given.named, &piece, at, naming.as_deref())
                }
                _ => methods::call(self, host, &of, w, n, &given),
            },
        }
    }

    #[expect(clippy::too_many_arguments, reason = "a call and its place")]
    fn apply(&mut self, host: &mut dyn Host, f: &Value, args: &[Value], named: &[(Name, Value)], piece: &Rc<Piece>, at: Span, name: Option<&str>) -> Res<Value> {
        let given = |step| Given { args, named, at: At { piece, span: at, step, name } };
        match f {
            Value::Func(f) => self.enter(host, f, args, named).map_err(|mut e| {
                if !e.at.is_empty() && at != Span::default() {
                    let within = self.func.as_ref().map_or("", |f| &*f.def.name).to_owned();
                    if e.at.len() < 12 {
                        e.place(piece, at, &within);
                    }
                }
                e
            }),
            Value::Native(n) if named.is_empty() || !n.name.starts_with("np.") => (n.run)(self, host, &given(self.step)),
            Value::Native(n) => {
                let c = given(self.step);
                let before = self.watch.as_ref().map(|w| w.enter(c.at.piece, c.at.span));
                let r = (n.run)(self, host, &c);
                self.out(before);
                let r = r?;
                np::into(n, &c, r)
            }
            Value::Bound(b) if let Value::Host(h) = &b.0 => self.ask(host, h, &b.2, &given(self.step))?.ok_or_else(|| lacks(host, h, &b.2)),
            Value::Bound(b) => methods::call(self, host, &b.0, b.1, &b.2, &given(self.step)),
            Value::Class(c) => self.object(host, c, args, named).map_err(|mut e| {
                if e.at.is_empty() && at != Span::default() {
                    e.place(piece, at, "");
                }
                e
            }),
            Value::Method(m) => {
                let args: Vec<Value> = std::iter::once(m.0.clone()).chain(args.iter().cloned()).collect();
                self.apply(host, &m.1, &args, named, piece, at, name)
            }
            Value::Record(_) if let Some(call) = own(f, "__call__") => self.apply(host, &call, args, named, piece, at, name),
            Value::Module(m) => Err(type_error(format!("{} is a file, not a function: {}.name(...)", m.name, m.name))),
            v => Err(type_error(format!("{} is no function", v.said()))),
        }
    }

    fn out(&self, before: Option<super::watch::Before>) {
        if let (Some(w), Some(b)) = (&self.watch, before) {
            w.back(b);
        }
    }
    /// A method of a host's thing. What it did stands for one call only, unless it did nothing ([`Host::answers`]).
    fn ask(&mut self, host: &mut dyn Host, of: &Handle, name: &str, c: &Given) -> Res<Option<Value>> {
        let before = self.watch.as_ref().map(|w| w.enter(c.at.piece, c.at.span));
        let r = host.method(self, of, name, c);
        self.out(before);
        let r = r?;
        let kept = self.watched.is_some() && host.answers(of, name)
            && !c.args.iter().chain(c.named.iter().map(|n| &n.1)).chain(&r).any(super::cache::holds_things);
        self.asked += !kept as u64;
        Ok(r)
    }
    fn enter(&mut self, host: &mut dyn Host, f: &Rc<Func>, args: &[Value], named: &[(Name, Value)]) -> Res<Value> {
        if let Some(cache) = &f.cache {
            return self.kept_or(host, cache, args, named, |vm, host| vm.run_func(host, f, args, named));
        }
        self.run_func(host, f, args, named)
    }
    fn run_func(&mut self, host: &mut dyn Host, f: &Rc<Func>, args: &[Value], named: &[(Name, Value)]) -> Res<Value> {
        let def = &f.def;
        if self.depth >= DEEPEST {
            return fail("RecursionError", format!("{} calls itself more than {DEEPEST} deep", def.name));
        }
        let base = self.stack.len();
        self.stack.resize(base + def.locals.len(), Value::Unset);
        if let Err(e) = self.bind(f, base, args, named) {
            self.stack.truncate(base);
            return Err(e);
        }
        if def.plain && def.quick.is_ready() {
            if let Some(v) = typed::call(self, f, base) {
                self.stack.truncate(base);
                return Ok(v);
            }
        }
        self.body(host, f, base)
    }
    /// A plain call of a plain function, its arguments put where it reads them; `None`: it is another kind of call.
    fn direct(&mut self, host: &mut dyn Host, f: &Rc<Func>, c: &Call, at: Span) -> Option<Res<Value>> {
        let def = &f.def;
        let (given, wanted) = (c.args.len(), def.params.len());
        let bare = wanted - f.defaults.len().min(wanted);
        if f.cache.is_some() || given > wanted || given < bare || self.depth >= DEEPEST
            || !def.plain || c.spread
        {
            return None;
        }
        let base = self.stack.len();
        for e in &c.args {
            match self.eval(host, e) {
                Ok(v) => self.stack.push(v),
                Err(e) => {
                    self.stack.truncate(base);
                    return Some(Err(e));
                }
            }
        }
        self.stack.extend_from_slice(&f.defaults[given - bare..]);
        if def.quick.is_ready() {
            if let Some(v) = typed::call(self, f, base) {
                self.stack.truncate(base);
                return Some(Ok(v));
            }
        }
        self.stack.resize(base + def.locals.len(), Value::Unset);
        Some(self.body(host, f, base).map_err(|mut e| {
            if !e.at.is_empty() && e.at.len() < 12 {
                let within = self.func.as_ref().map_or("", |f| &*f.def.name).to_owned();
                e.place(&self.piece, at, &within);
            }
            e
        }))
    }
    /// Runs a function whose arguments lie in its slots, from `base` on.
    fn body(&mut self, host: &mut dyn Host, f: &Rc<Func>, base: usize) -> Res<Value> {
        let def = &f.def;
        for s in &def.cells {
            let slot = &mut self.stack[base + *s as usize];
            let v = std::mem::take(slot);
            *slot = sweep::cell(v);
        }
        let before = (
            std::mem::replace(&mut self.base, base), self.func.replace(f.clone()), std::mem::replace(&mut self.globals, f.globals.clone()),
            std::mem::replace(&mut self.piece, def.piece.clone()),
        );
        self.depth += 1;
        // a lambda and a function of one line: no block to go through
        let r = match &def.body[..] {
            [Stmt { kind: Do::Return(Some(e)), .. }] => self.eval(host, e).map(Flow::Return),
            body => self.block(host, body),
        };
        self.depth -= 1;
        (self.base, self.func, self.globals, self.piece) = before;
        self.stack.truncate(base);
        match r? {
            Flow::Return(v) => Ok(v),
            Flow::Next => Ok(Value::None),
            _ => fail("SyntaxError", "`break` and `continue` stand in a loop"),
        }
    }

    /// Arguments to the slots of a function's parameters.
    fn bind(&mut self, f: &Func, base: usize, args: &[Value], named: &[(Name, Value)]) -> Res<()> {
        let def = &f.def;
        let slots = &mut self.stack[base..];
        let plain = def.params.iter().take_while(|p| p.takes == Takes::One).count();
        for (slot, v) in slots.iter_mut().zip(args).take(plain) {
            *slot = v.clone();
        }
        let rest = def.params.iter().position(|p| p.takes == Takes::Rest);
        if args.len() > plain && rest.is_none() {
            let e = type_error(format!("{} takes {plain} arguments, {} are given", def.name, args.len()));
            return Err(e.hint(format!("{}({})", def.name, signature(def))));
        }
        if let Some(i) = rest {
            slots[i] = Value::tuple(args.get(plain..).unwrap_or(&[]).to_vec());
        }
        let more = def.params.iter().position(|p| p.takes == Takes::RestNamed);
        let mut extra = Dict::default();
        for (n, v) in named {
            match def.params.iter().position(|p| p.name == *n && matches!(p.takes, Takes::One | Takes::Named)) {
                Some(i) if !matches!(slots[i], Value::Unset) => return Err(type_error(format!("{}: {n} is given twice", def.name))),
                Some(i) => slots[i] = v.clone(),
                None if more.is_some() => extra.set((&**n).into(), v.clone())?,
                None => {
                    let e = type_error(format!("{} has no parameter {n}: {}({})", def.name, def.name, signature(def)));
                    return Err(e.nearest(n, def.params.iter().map(|p| &*p.name)));
                }
            }
        }
        if let Some(i) = more {
            slots[i] = extra.into();
        }
        let mut defaults = f.defaults.iter();
        for (i, p) in def.params.iter().enumerate() {
            let d = if p.default.is_some() { defaults.next() } else { None };
            if let Value::Unset = slots[i] {
                match d {
                    Some(d) => slots[i] = d.clone(),
                    None => return Err(type_error(format!("{} needs {}: {}({})", def.name, p.name, def.name, signature(def)))),
                }
            }
        }
        Ok(())
    }

    fn function(&mut self, host: &mut dyn Host, def: &Rc<Def>) -> Res<Value> {
        let defaults = def.params.iter().filter_map(|p| p.default.as_ref()).map(|e| self.eval(host, e)).collect::<Res<Vec<_>>>()?;
        let captured = def.captures.iter().map(|(_, v)| match v {
            Var::Local(s) => match self.local(*s) {
                Value::Cell(c) => c.clone(),
                _ => unreachable!("a shared slot holds a cell"),
            },
            Var::Captured(i) => self.func.as_ref().expect("only a function captures").captured[*i as usize].clone(),
            Var::Global(_) => unreachable!("names of the file are not captured"),
        }).collect();
        let cache = match (def.cached, def.captures.first()) {
            (false, _) => None,
            (true, None) => Some(RefCell::default()),
            (true, Some((n, _))) => return fail("SyntaxError", format!("{} cannot be @cached: it reads {n} of the function around it", def.name)),
        };
        Ok(Value::Func(Rc::new(Func { def: def.clone(), defaults, captured, globals: self.globals.clone(), cache })))
    }

    // ---------------------------------------------------------------------------------------- comprehensions
    pub(super) fn fresh(&mut self, c: &Comp) {
        for i in 0..c.slots as usize {
            let slot = &mut self.stack[self.base + c.first as usize + i];
            *slot = if let Value::Cell(_) = slot { sweep::cell(Value::Unset) } else { Value::Unset };
        }
    }
    fn gather(&mut self, host: &mut dyn Host, c: &Comp) -> Res<Value> {
        self.fresh(c);
        let mut out = Vec::new();
        let mut keyed = Dict::default();
        self.turn(host, c, 0, &mut |vm, host| {
            match &c.key {
                Some(k) => {
                    let k = vm.eval(host, k)?;
                    keyed.set(k, vm.eval(host, &c.value)?)?;
                }
                None => out.push(vm.eval(host, &c.value)?),
            }
            Ok(true)
        })?;
        Ok(match c.kind {
            Gathers::List => out.into(),
            Gathers::Generator => Value::iter_of(out),
            Gathers::Set => ops::set_of(out)?,
            Gathers::Dict => keyed.into(),
        })
    }
    fn turn(&mut self, host: &mut dyn Host, c: &Comp, i: usize, f: &mut dyn FnMut(&mut Vm, &mut dyn Host) -> Res<bool>) -> Res<bool> {
        let Some(l) = c.loops.get(i) else { return f(self, host) };
        let mut on = true;
        self.over(host, l, |vm, host| {
            for t in &l.tests {
                if !vm.truth(host, t)? {
                    return Ok(true);
                }
            }
            on = vm.turn(host, c, i + 1, f)?;
            Ok(on)
        }).map_err(|e| if e.at.is_empty() { self.explained(e, l.over.at, &[&l.over]) } else { e })?;
        Ok(on)
    }
    fn early(&mut self, host: &mut dyn Host, name: &str, c: &Comp, more: &[Expr]) -> Res<Value> {
        self.fresh(c);
        let mut got = None;
        self.turn(host, c, 0, &mut |vm, host| {
            let v = vm.eval(host, &c.value)?;
            let settles = match name {
                "next" => true,
                "any" => vm.truthy(host, &v)?,
                _ => !vm.truthy(host, &v)?,
            };
            if settles {
                got = Some(v);
            }
            Ok(!settles)
        })?;
        match (name, got) {
            ("any", got) => Ok(got.is_some().into()),
            ("all", got) => Ok(got.is_none().into()),
            (_, Some(v)) => Ok(v),
            (_, None) => match more.first() {
                Some(e) => self.eval(host, e),
                None => fail("StopIteration", "nothing fits: next(..., default) says what then"),
            },
        }
    }

    fn join(&mut self, host: &mut dyn Host, parts: &[Part]) -> Res<Value> {
        let mut out = String::new();
        for p in parts {
            match p {
                Part::Text(t) => out.push_str(t),
                Part::Value(e, conversion, format) => {
                    let v = self.eval(host, e)?;
                    let v = match v {
                        Value::Record(_) => self.text(host, &v, conversion.is_some_and(|c| c != 's'))?,
                        v if conversion.is_some_and(|c| c != 's') => v.repr().into(),
                        v => v,
                    };
                    let Some(f) = format else {
                        out.push_str(&v.text());
                        continue;
                    };
                    let f = self.eval(host, f)?;
                    let plain = match &v {
                        Value::Bool(b) => Plain::Bool(*b),
                        Value::Int(i) => Plain::Int(*i),
                        Value::Float(x) => Plain::Float(*x),
                        Value::Array(a) if a.size() == 1 => Plain::Float(v.number().expect("one number")),
                        v => Plain::from(v.text()),
                    };
                    let f = f.str().expect("a format is a text");
                    if let (Plain::Float(x), Some(d)) = (&plain, f.strip_suffix('g').and_then(|f| f.strip_prefix('.')).and_then(|d| d.parse::<usize>().ok())) {
                        out.push_str(&general(*x, d));
                        continue;
                    }
                    if let Some(text) = in_base(f, &plain) {
                        out.push_str(&text);
                        continue;
                    }
                    out.push_str(&python::formatted(&plain, f).map_err(|e| value_error(format!("{e}")))?);
                }
            }
        }
        Ok(out.into())
    }

    // ---------------------------------------------------------------------------------------- mistakes
    /// Puts the place and the values the expression read into an error that has none yet.
    #[cold]
    fn explained(&self, mut e: Box<Error>, at: Span, read: &[&Expr]) -> Box<Error> {
        if e.at.is_empty() {
            self.explain(&mut e, at, read);
        }
        e
    }
    fn explain(&self, e: &mut Error, at: Span, read: &[&Expr]) {
        let within = self.func.as_ref().map_or("", |f| &*f.def.name);
        e.place(&self.piece, at, within);
        fn names<'a>(e: &'a Expr, out: &mut Vec<(&'a Name, Var)>) {
            if let Kind::Name(v, n) = &e.kind {
                if !out.iter().any(|x| x.0 == n) {
                    out.push((n, *v));
                }
            }
            children(e, &mut |c| names(c, out));
        }
        let mut all = Vec::new();
        read.iter().for_each(|e| names(e, &mut all));
        for (n, v) in all.into_iter().take(6) {
            let v = match v {
                Var::Local(s) => match self.local(s) {
                    Value::Cell(c) => c.borrow().clone(),
                    v => v.clone(),
                },
                Var::Captured(i) => self.func.as_ref().map_or(Value::Unset, |f| f.captured[i as usize].borrow().clone()),
                Var::Global(s) => self.globals.get(s).unwrap_or(Value::Unset),
            };
            if !matches!(v, Value::Unset | Value::Func(_) | Value::Native(_) | Value::Module(_)) {
                e.values.push((n.to_string(), v.short()));
            }
        }
    }
}

/// A sum that is not done yet, done.
#[inline]
fn finished(v: Value) -> Res<Value> {
    if let Value::Later(l) = &v { l.done().map(Value::from) } else { Ok(v) }
}

/// Whether what a key takes out of an array is a view of it.
fn is_view(key: &Value) -> bool {
    let one = |v: &Value| matches!(v, Value::Int(_) | Value::Slice(_) | Value::None | Value::Native(_));
    match key {
        Value::Tuple(t) => t.iter().all(one),
        v => one(v),
    }
}

/// A function of the language that stands under another: `dict.fromkeys`.
fn under(of: &Value, name: &str) -> Option<Value> {
    let Value::Native(n) = of else { return None };
    native::named(&format!("{}.{name}", n.name))
}
/// What a record says itself under `name` (`__getitem__`, `__len__`, ...), or the one it is made from.
fn own(v: &Value, name: &str) -> Option<Value> {
    let Value::Record(r) = v else { return None };
    let r = r.get();
    if let Some(f) = r.named(name) {
        return Some(f.clone());
    }
    if let Some(c) = r.class() {
        return c.find(name).map(|(f, _)| method(v, f));
    }
    own(r.named(super::more::BASE)?, name)
}
fn compared(op: Cmp, a: &Value, b: &Value) -> Res<Value> {
    match (a, b) {
        (Value::Float(a), Value::Float(b)) => Ok(Value::Bool(match op {
            Cmp::Lt => a < b,
            Cmp::Le => a <= b,
            Cmp::Gt => a > b,
            Cmp::Ge => a >= b,
            Cmp::Eq => a == b,
            Cmp::Ne => a != b,
            _ => return ops::compare(op, &Value::Float(*a), &Value::Float(*b)),
        })),
        (Value::Int(a), Value::Int(b)) => Ok(Value::Bool(match op {
            Cmp::Lt => a < b,
            Cmp::Le => a <= b,
            Cmp::Gt => a > b,
            Cmp::Ge => a >= b,
            Cmp::Eq | Cmp::Is => a == b,
            Cmp::Ne | Cmp::IsNot => a != b,
            _ => return ops::compare(op, &Value::Int(*a), &Value::Int(*b)),
        })),
        _ => ops::compare(op, a, b),
    }
}

fn lacks(host: &dyn Host, h: &Handle, name: &str) -> Box<Error> {
    error("AttributeError", format!("a {} has no {name}", h.kind)).nearest(name, host.members(h))
}

/// `a, b=2, *rest`
fn signature(def: &Def) -> String {
    let part = |p: &Param| match (p.takes, &p.default) {
        (Takes::Rest, _) => format!("*{}", p.name),
        (Takes::RestNamed, _) => format!("**{}", p.name),
        (_, Some(d)) => format!("{}={}", p.name, def.piece.source(d.at)),
        _ => p.name.to_string(),
    };
    def.params.iter().map(part).collect::<Vec<_>>().join(", ")
}

/// Python's `f"{x:.3g}"`.
fn general(x: f64, digits: usize) -> String {
    let d = digits.max(1);
    if x == 0.0 || !x.is_finite() {
        return if x == 0.0 { "0".into() } else { mk_base::pyjson::float(x) };
    }
    let s = format!("{x:.*e}", d - 1);
    let (m, e) = s.split_once('e').expect("written so");
    let e: i32 = e.parse().expect("written so");
    let trim = |s: String| if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_owned() } else { s };
    if e < -4 || e >= d as i32 {
        format!("{}e{}{:02}", trim(m.to_owned()), if e < 0 { '-' } else { '+' }, e.abs())
    } else {
        trim(format!("{x:.*}", (d as i32 - 1 - e).max(0) as usize))
    }
}

/// `02x`, `08b`, `o`: a whole number in another base.
fn in_base(format: &str, v: &Plain) -> Option<String> {
    let Plain::Int(v) = v else { return None };
    let (width, base) = format.split_at_checked(format.len().checked_sub(1)?)?;
    let n = v.unsigned_abs();
    let digits = match base {
        "x" => format!("{n:x}"),
        "X" => format!("{n:X}"),
        "o" => format!("{n:o}"),
        "b" => format!("{n:b}"),
        _ => return None,
    };
    let sign = if *v < 0 { "-" } else { "" };
    let zeros = width.starts_with('0');
    let width: usize = if width.is_empty() { 0 } else { width.parse().ok().filter(|w| *w < 1000)? };
    let lack = width.saturating_sub(sign.len() + digits.len());
    Some(if zeros { format!("{sign}{}{digits}", "0".repeat(lack)) } else { format!("{}{sign}{digits}", " ".repeat(lack)) })
}

/// The commonest sums of two numbers; `None`: whatever else, and what may fail.
#[inline(always)]
pub(super) fn quick(op: Bin, a: &Value, b: &Value) -> Option<Value> {
    let (a, b) = match (a, b) {
        (Value::Float(a), Value::Float(b)) => (*a, *b),
        (Value::Int(a), Value::Int(b)) => {
            return match op {
                Bin::Add => a.checked_add(*b),
                Bin::Sub => a.checked_sub(*b),
                Bin::Mul => a.checked_mul(*b),
                _ => None,
            }.map(Value::Int);
        }
        (Value::Float(a), Value::Int(b)) => (*a, *b as f64),
        (Value::Int(a), Value::Float(b)) => (*a as f64, *b),
        _ => return None,
    };
    Some(Value::Float(match op {
        Bin::Add => a + b,
        Bin::Sub => a - b,
        Bin::Mul => a * b,
        Bin::Div if b != 0.0 => a / b,
        _ => return None,
    }))
}

/// What a record calls its part in a sum: on the left, on the right.
fn own_names(op: Bin) -> (&'static str, &'static str) {
    match op {
        Bin::Add => ("__add__", "__radd__"),
        Bin::Sub => ("__sub__", "__rsub__"),
        Bin::Mul => ("__mul__", "__rmul__"),
        Bin::Div => ("__truediv__", "__rtruediv__"),
        Bin::Floor => ("__floordiv__", "__rfloordiv__"),
        Bin::Mod => ("__mod__", "__rmod__"),
        Bin::Pow => ("__pow__", "__rpow__"),
        Bin::Mat => ("__matmul__", "__rmatmul__"),
        _ => ("", ""),
    }
}
