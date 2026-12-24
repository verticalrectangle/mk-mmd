//! A file as its top-level statements, each kept with what it came from, so that a run after an edit does only what the
//! edit reaches.
//!
//! A statement stands when its text is the same, every name of the file it read is of the version it read, and the host's
//! constants (`t`), the parameters and the imported files it used are what they were. A name's version is the number of
//! the statement run that gave it; a plain number or text that comes out the same keeps its version, so an edit that
//! changes nothing further down stops there. A statement whose things a later one changed (an `append`, a draw from a
//! random stream) stands only together with everything up to that one.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::time::{Duration, Instant};

use super::array;
use super::ast::{Do, Expr, Kind, Name, Piece, Stmt};
use super::bind::{bind, given};
use super::error::{Error, Res, error, fail, type_error, value_error};
use super::host::{Call, Host};
use super::value::{Module, Value, running};
use super::vm::{Noted, Vm};
use super::{lex, native, parse, sweep};

/// What one run may take.
#[derive(Clone, Copy, Debug)]
pub struct Budget {
    /// Calls and turns of loops.
    pub steps: u64,
    /// By the clock, for one who waits for an answer. A build has none: a busy machine is no fault of the file, and the steps
    /// end a loop that never ends.
    pub time: Option<Duration>,
    /// Bytes in arrays, what is kept from before among them.
    pub memory: usize,
}
impl Default for Budget {
    fn default() -> Budget {
        Budget { steps: 50_000_000, time: None, memory: 2 << 30 }
    }
}

/// `height = param(0.095, 0.06, 0.14, "rim above the table")`
#[derive(Clone, Debug)]
pub struct Param {
    pub name: Name,
    /// What it is in this run: given, or the default.
    pub value: Value,
    pub default: Value,
    pub low: Option<f64>,
    pub high: Option<f64>,
    pub note: String,
}

/// A top-level statement of a run.
#[derive(Clone, Debug)]
pub struct Step {
    /// Its number: what [`super::At::step`] says while it runs. It has a new one each time it runs.
    pub id: u64,
    /// The first name it gives.
    pub name: Option<Name>,
    pub line: u32,
    /// It ran now; else it stands from before.
    pub ran: bool,
    /// The time it took when it ran.
    pub took: Duration,
}

/// What a run gives.
#[derive(Debug)]
pub struct Run {
    /// The text at the top of the file.
    pub doc: Option<String>,
    /// Every top-level name in the order it was first given, with its last value.
    pub names: Vec<(Name, Value)>,
    pub steps: Vec<Step>,
    pub params: Vec<Param>,
    /// Lines of `print`.
    pub printed: Vec<String>,
    /// Turns of the budget it took.
    pub spent: u64,
    /// By name: the constants of the host its value hangs on, through whatever.
    hangs: HashMap<Name, Rc<Vec<Name>>>,
}
impl Run {
    pub fn name(&self, name: &str) -> Option<&Value> {
        self.names.iter().find(|n| &*n.0 == name).map(|n| &n.1)
    }
    /// Whether a name's value hangs on one of the host's constants: `run.reads("body", "t")` says that it moves.
    pub fn reads(&self, name: &str, constant: &str) -> bool {
        self.hangs.get(name).is_some_and(|h| h.iter().any(|c| &**c == constant))
    }
}

/// The names of a file. A slot, once given to a name, is that name's for good.
#[derive(Default)]
pub struct Globals {
    names: RefCell<Vec<Name>>,
    index: RefCell<HashMap<Name, u32>>,
    slots: RefCell<Vec<Slot>>,
}
#[derive(Default)]
struct Slot {
    value: Option<Value>,
    /// The step that gave it; 0: none did.
    version: u64,
    /// The last step that read it, so it is noted once.
    seen: u64,
}
impl std::fmt::Debug for Globals {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} names", self.names.borrow().len())
    }
}
impl Globals {
    /// Every value it holds.
    pub(super) fn each(&self, f: &mut dyn FnMut(&Value)) {
        self.slots.borrow().iter().filter_map(|s| s.value.as_ref()).for_each(f);
    }
    /// Takes every value out.
    pub(super) fn empty(&self) -> Vec<Value> {
        self.slots.borrow_mut().iter_mut().filter_map(|s| s.value.take()).collect()
    }
    fn slot(&self, n: &Name) -> u32 {
        if let Some(s) = self.index.borrow().get(n) {
            return *s;
        }
        let s = self.names.borrow().len() as u32;
        self.names.borrow_mut().push(n.clone());
        self.slots.borrow_mut().push(Slot::default());
        self.index.borrow_mut().insert(n.clone(), s);
        s
    }
    pub fn get(&self, slot: u32) -> Option<Value> {
        self.slots.borrow()[slot as usize].value.clone()
    }
    pub fn named(&self, n: &str) -> Option<Value> {
        self.get(*self.index.borrow().get(n)?)
    }
    /// The name of a slot.
    pub fn name(&self, slot: u32) -> Name {
        self.names.borrow()[slot as usize].clone()
    }
    /// The names that have a value.
    pub fn given(&self) -> Vec<Name> {
        self.names.borrow().iter().zip(self.slots.borrow().iter()).filter(|x| x.1.value.is_some()).map(|x| x.0.clone()).collect()
    }
    pub(super) fn is_unset(&self, slot: u32) -> bool {
        self.slots.borrow()[slot as usize].value.is_none()
    }
    /// The value, and its version when this step reads it for the first time and did not give it itself.
    #[inline]
    pub(super) fn read(&self, slot: u32, step: u64) -> (Option<Value>, Option<u64>) {
        let s = &mut self.slots.borrow_mut()[slot as usize];
        let first = s.seen != step && s.version != step;
        s.seen = step;
        (s.value.clone(), first.then_some(s.version))
    }
    /// A name is read elsewhere: its version, as [`Globals::read`] gives it.
    pub(super) fn note(&self, slot: u32, step: u64) -> Option<u64> {
        let s = &mut self.slots.borrow_mut()[slot as usize];
        let first = s.seen != step && s.version != step;
        s.seen = step;
        first.then_some(s.version)
    }
    #[inline]
    pub(super) fn write(&self, slot: u32, v: Option<Value>, step: u64) {
        let s = &mut self.slots.borrow_mut()[slot as usize];
        s.version = step;
        // outside the borrow: dropping a value may be long
        let old = std::mem::replace(&mut s.value, v);
        drop(old);
    }
    pub(super) fn version(&self, slot: u32) -> u64 {
        self.slots.borrow()[slot as usize].version
    }
}

/// A statement kept from the run before.
struct Kept {
    piece: Rc<Piece>,
    body: Rc<Tree>,
    step: u64,
    noted: Noted,
    /// What it gave: slot, version, value.
    gave: Vec<(u32, u64, Option<Value>)>,
    /// The statements that changed things it made.
    ties: Vec<u64>,
    /// The host's constants it hangs on, through whatever.
    hangs: Rc<Vec<Name>>,
    took: Duration,
}

/// A piece ready to run.
struct Tree {
    body: Vec<Stmt>,
    locals: usize,
    cells: Box<[u16]>,
    /// Names of the language it uses.
    natives: Vec<Name>,
    /// Names it gives.
    gives: Vec<Name>,
}

/// A file as it was run last.
#[derive(Default)]
struct File {
    globals: Rc<Globals>,
    kept: Vec<Kept>,
    /// Goes up whenever one of its statements ran: what an import hangs on.
    version: u64,
    /// The names it gives anywhere at its top.
    own: Rc<Vec<Name>>,
}

/// Every file of an engine, and what one run needs beside the stack.
#[derive(Default)]
pub(super) struct Shelf {
    files: HashMap<String, File>,
    /// The names of the file whose statement runs.
    pub home: Rc<Globals>,
    params: Vec<(String, Value)>,
    next: u64,
    /// Files being run, the outermost first; those done in this run.
    open: Vec<String>,
    done: Vec<(String, Rc<Module>, u64)>,
}
impl Shelf {
    /// The files are about to go: their names are looked at in the next sweep.
    fn names_go(&self) {
        self.files.values().for_each(|f| sweep::names(&f.globals));
    }
}

pub struct Engine {
    vm: Vm,
    pub budget: Budget,
}
impl Default for Engine {
    fn default() -> Engine {
        Engine::new()
    }
}

impl Engine {
    pub fn new() -> Engine {
        Engine { vm: Vm::new(), budget: Budget::default() }
    }
    /// Runs a file: what stands from the last run of the same `name` is not run again. After a mistake the statements
    /// before it stand, so the next run goes on from there.
    pub fn run(&mut self, source: &str, name: &str, params: &[(String, Value)], host: &mut dyn Host) -> Res<Run> {
        sweep::maybe();
        let vm = &mut self.vm;
        vm.left = self.budget.steps.min(1 << 61);
        vm.until = self.budget.time.map(|t| Instant::now() + t);
        vm.watch = self.budget.time.and_then(super::watch::Watch::new);
        array::MOST.set(self.budget.memory);
        vm.shelf.params = params.to_vec();
        vm.shelf.done.clear();
        vm.shelf.open.clear();
        let r = vm.file(host, source, name);
        vm.watch = None;
        array::MOST.set(usize::MAX);
        let steps = self.budget.steps.min(1 << 61);
        let (mut run, _) = r?;
        run.spent = steps - vm.left;
        for (p, _) in params {
            if !run.params.iter().any(|q| *q.name == **p) {
                let e = error("ParamError", format!("{name} has no parameter {p}"));
                return Err(e.nearest(p, run.params.iter().map(|q| &*q.name)));
            }
        }
        Ok(run)
    }
    /// Drops everything kept.
    pub fn forget(&mut self) {
        self.vm.shelf.names_go();
        self.vm = Vm::new();
        sweep::now();
    }
}
impl Drop for Engine {
    fn drop(&mut self) {
        self.forget();
    }
}

/// Whether two values are plain and the same, so that what read one need not run for the other.
fn unchanged(a: &Option<Value>, b: &Option<Value>) -> bool {
    fn plain(v: &Value) -> bool {
        match v {
            Value::None | Value::Bool(_) | Value::Int(_) | Value::Float(_) | Value::Str(_) => true,
            Value::Tuple(t) => t.iter().all(plain),
            _ => false,
        }
    }
    fn same(a: &Value, b: &Value) -> bool {
        match (a, b) {
            (Value::Tuple(a), Value::Tuple(b)) => a.len() == b.len() && a.iter().zip(b.iter()).all(|(a, b)| same(a, b)),
            _ => std::mem::discriminant(a) == std::mem::discriminant(b) && a.is(b),
        }
    }
    matches!((a, b), (Some(a), Some(b)) if plain(a) && plain(b) && same(a, b))
}

fn same_input(a: &Value, b: &Value) -> bool {
    a.is(b) || matches!((a, b), (Value::Host(_), Value::Host(_))) && a.equals(b) || unchanged(&Some(a.clone()), &Some(b.clone()))
}

impl Vm {
    /// `param(default, low, high, note)`: the value given for its name, or the default.
    pub(super) fn param(&mut self, c: &Call) -> Res<Value> {
        c.only(&["default", "low", "high", "note", "name"])?;
        let own = c.get(4, "name").map(|v| v.need_str("name")).transpose()?;
        let name: Name = own.or(c.at.name).ok_or_else(|| {
            type_error("a param needs a name to be set by, and one line names one: height = param(0.1, 0.05, 0.2), or param(0.1, 0.05, 0.2, name=\"height\")")
        })?.into();
        if own.is_some() && self.noted.params.iter().any(|p| p.name == name) {
            return Err(value_error(format!("two params are called {name}: give each a line or a name=... of its own")));
        }
        let default = c.need(0, "default")?.clone();
        let edge = |i: usize, n: &str| c.get(i, n).filter(|v| !v.is_none()).map(|v| v.need_number(n)).transpose();
        let note = c.get(3, "note").map_or(Ok(""), |v| v.need_str("note"))?.to_owned();
        let (low, high) = (edge(1, "low")?, edge(2, "high")?);
        let given = self.shelf.params.iter().find(|p| p.0 == *name).map(|p| p.1.clone());
        // a whole number given for a float is one
        let value = match (given, &default) {
            (Some(Value::Int(v)), Value::Float(_)) => Value::Float(v as f64),
            (Some(v), _) => v,
            (None, d) => d.clone(),
        };
        if let Some(v) = value.number() {
            if low.is_some_and(|l| v < l) || high.is_some_and(|h| v > h) {
                return Err(value_error(format!(
                    "{name} = {} is outside {} to {}", value.repr(), low.map_or("-inf".into(), |v| Value::Float(v).repr()), high.map_or("inf".into(), |v| Value::Float(v).repr())
                )));
            }
        }
        self.noted.params.push(Param { name, value: value.clone(), default, low, high, note });
        Ok(value)
    }

    /// Another file as a value, run when it was not yet in this run.
    pub(super) fn import(&mut self, host: &mut dyn Host, name: &Name) -> Res<Rc<Module>> {
        let (m, version) = self.module(host, name)?;
        self.noted.imports.push((name.clone(), version));
        Ok(m)
    }
    fn module(&mut self, host: &mut dyn Host, name: &str) -> Res<(Rc<Module>, u64)> {
        let Some((source, file)) = host.source(name) else {
            return fail("ImportError", format!("there is no shape file {name}"));
        };
        if let Some(d) = self.shelf.done.iter().find(|d| d.0 == file) {
            return Ok((d.1.clone(), d.2));
        }
        if self.shelf.open.contains(&file) {
            return fail("ImportError", format!("{file} imports itself: {}", self.shelf.open.join(" -> ")));
        }
        // the file of the importing statement waits
        let noted = std::mem::take(&mut self.noted);
        let before = (self.step, self.globals.clone(), self.piece.clone(), self.shelf.home.clone());
        let tied = running(before.0);
        // its parameters are its own: those of the run are the main file's
        let params = std::mem::take(&mut self.shelf.params);
        let r = self.file(host, &source, &file);
        self.shelf.params = params;
        self.noted = noted;
        (self.step, self.globals, self.piece, self.shelf.home) = before;
        running(self.step);
        self.tie(&tied);
        r?;
        let f = &self.shelf.files[&file];
        let m = Rc::new(Module { name: name.into(), globals: f.globals.clone() });
        let version = f.version;
        self.shelf.done.push((file, m.clone(), version));
        Ok((m, version))
    }

    /// Notes that the running statement changed what these made.
    fn tie(&mut self, made: &[u64]) {
        if made.is_empty() {
            return;
        }
        let step = self.step;
        for f in self.shelf.files.values_mut() {
            for k in f.kept.iter_mut().filter(|k| made.contains(&k.step) && k.step != step) {
                if !k.ties.contains(&step) {
                    k.ties.push(step);
                }
            }
        }
    }

    fn file(&mut self, host: &mut dyn Host, source: &str, name: &str) -> Res<(Run, u64)> {
        self.shelf.open.push(name.to_owned());
        let mut f = self.shelf.files.remove(name).unwrap_or_default();
        let r = self.pieces(host, source, name, &mut f);
        self.shelf.files.insert(name.to_owned(), f);
        self.shelf.open.pop();
        r
    }

    fn pieces(&mut self, host: &mut dyn Host, source: &str, name: &str, f: &mut File) -> Res<(Run, u64)> {
        let file: Rc<str> = name.into();
        let spots = lex::pieces(source);
        let mut old: Vec<Option<Kept>> = std::mem::take(&mut f.kept).into_iter().map(Some).collect();
        // statements with the text of one from before, in order
        let mut by_text: HashMap<Rc<str>, Vec<usize>> = HashMap::with_capacity(old.len());
        for (i, k) in old.iter().enumerate().rev() {
            let k = k.as_ref().expect("all are there yet");
            by_text.entry((&*k.piece.text).into()).or_default().push(i);
        }
        let mut last = 0;
        let mut match_of: Vec<Option<usize>> = spots.iter().map(|(a, b, _)| {
            let all = by_text.get_mut(&source[*a..*b])?;
            while let Some(i) = all.pop() {
                if i >= last {
                    last = i + 1;
                    return Some(i);
                }
            }
            None
        }).collect();

        // the trees of the new ones: a mistake in the writing shows before anything runs
        let back = |f: &mut File, old: Vec<Option<Kept>>| f.kept = old.into_iter().flatten().collect();
        let mut fresh: Vec<Option<(Rc<Piece>, Vec<Stmt>)>> = Vec::with_capacity(spots.len());
        for (m, (a, b, line)) in match_of.iter().zip(&spots) {
            fresh.push(if m.is_none() {
                let piece = Rc::new(Piece { file: file.clone(), text: source[*a..*b].into(), line: (*line).into() });
                match parse::piece(&piece) {
                    Ok(body) => Some((piece, body)),
                    Err(e) => {
                        back(f, old);
                        return Err(e);
                    }
                }
            } else {
                None
            });
        }
        // the names the file gives: one it takes from the language binds anew what used the language's
        let mut own: Vec<Name> = Vec::new();
        for (m, x) in match_of.iter().zip(&fresh) {
            match (m, x) {
                (Some(i), _) => own.extend(old[*i].as_ref().expect("matched once").body.gives.iter().cloned()),
                (_, Some((_, body))) => given(body, &mut own),
                _ => {}
            }
        }
        own.sort_unstable();
        own.dedup();
        if own != *f.own {
            for (k, m) in match_of.iter_mut().enumerate() {
                let Some(i) = *m else { continue };
                let body = &old[i].as_ref().expect("matched once").body;
                let changed = |n: &Name| own.binary_search(n).is_ok() != f.own.binary_search(n).is_ok();
                let speaks = body.natives.iter().any(|n| own.binary_search(n).is_ok()) || body.gives.iter().any(|n| changed(n) && native::named(n).is_some());
                let shadowed = f.own.iter().any(|n| own.binary_search(n).is_err() && native::named(n).is_some());
                if speaks || shadowed {
                    let (a, b, line) = spots[k];
                    let piece = Rc::new(Piece { file: file.clone(), text: source[a..b].into(), line: line.into() });
                    fresh[k] = Some((piece.clone(), parse::piece(&piece)?));
                    *m = None;
                }
            }
        }
        f.own = Rc::new(own);
        let (own, globals) = (f.own.clone(), f.globals.clone());
        let mut trees: Vec<Option<(Rc<Piece>, Rc<Tree>)>> = Vec::with_capacity(spots.len());
        for x in fresh {
            trees.push(match x {
                None => None,
                Some((piece, mut body)) => {
                    let mut gives = Vec::new();
                    given(&body, &mut gives);
                    match bind(&piece, &mut body, &|n| own.binary_search_by(|o| (**o).cmp(n)).is_ok(), &mut |n| globals.slot(n)) {
                        Ok(b) => Some((piece, Rc::new(Tree { body, locals: b.locals.len(), cells: b.cells, natives: b.natives, gives }))),
                        Err(e) => {
                            back(f, old);
                            return Err(e);
                        }
                    }
                }
            });
        }

        let forced = self.forced(host, &match_of, &old, &trees, &globals);
        // what is gone, and what will run again: the host forgets it first
        let mut stays = vec![false; old.len()];
        match_of.iter().flatten().for_each(|i| stays[*i] = true);
        for (k, stays) in old.iter().zip(&stays) {
            if !stays {
                host.void(k.as_ref().expect("all are there yet").step);
            }
        }

        // from the top: every name is unset, statements that stand give theirs back
        globals.slots.borrow_mut().iter_mut().for_each(|s| *s = Slot::default());
        let home = std::mem::replace(&mut self.shelf.home, globals.clone());
        let before = (std::mem::replace(&mut self.globals, globals.clone()), self.piece.clone());
        let mut run = Run {
            doc: None, names: Vec::new(), steps: Vec::with_capacity(spots.len()), params: Vec::new(), printed: Vec::new(), spent: 0, hangs: HashMap::new(),
        };
        let mut ran = false;
        let mut failed = None;
        for (k, (_, _, line)) in spots.iter().enumerate() {
            let kept = match_of[k].and_then(|i| old[i].take());
            if let Some(mut x) = kept {
                if !forced[k] && self.stands(host, &x, &globals)? {
                    x.piece.line.set(*line);
                    x.gave.iter().for_each(|(s, version, v)| {
                        let mut slots = globals.slots.borrow_mut();
                        let slot = &mut slots[*s as usize];
                        (slot.value, slot.version) = (v.clone(), *version);
                    });
                    host.stands(x.step);
                    self.put(&mut run, &x, &globals, false);
                    f.kept.push(x);
                    continue;
                }
                // run again: the tree is the same
                host.void(x.step);
                x.piece.line.set(*line);
                trees[k] = Some((x.piece.clone(), x.body.clone()));
                x.ties.clear();
                match self.one(host, x.piece.clone(), x.body.clone(), &globals, Some(&x), f) {
                    Ok(x) => {
                        self.put(&mut run, &x, &globals, true);
                        f.kept.push(x);
                        ran = true;
                    }
                    Err(e) => failed = Some(e),
                }
            } else {
                let (piece, tree) = trees[k].take().expect("a new statement has a tree");
                // an edited statement: what it gave before is what the one of the same name gave
                let was = old.iter().flatten().find(|o| o.gave.iter().any(|g| tree.gives.iter().any(|n| globals.slot(n) == g.0)));
                match self.one(host, piece, tree, &globals, was, f) {
                    Ok(x) => {
                        self.put(&mut run, &x, &globals, true);
                        f.kept.push(x);
                        ran = true;
                    }
                    Err(e) => failed = Some(e),
                }
            }
            if failed.is_some() {
                break;
            }
        }
        ran |= stays.contains(&false);
        self.shelf.home = home;
        (self.globals, self.piece) = before;
        if ran || failed.is_some() {
            self.shelf.next += 1;
            f.version = self.shelf.next;
        }
        if let Some(e) = failed {
            // what comes after the mistake waits for the next run
            f.kept.extend(old.into_iter().flatten());
            return Err(e);
        }
        run.doc = f.kept.first().and_then(|k| match &k.body.body[..] {
            [Stmt { kind: Do::Expr(Expr { kind: Kind::Const(Value::Str(s)), .. }), .. }, ..] => Some(s.to_string()),
            _ => None,
        });
        run.names.retain_mut(|(n, v)| match globals.named(n) {
            Some(now) => {
                *v = now;
                true
            }
            None => false,
        });
        Ok((run, f.version))
    }

    /// Which statements must run again though they look the same: those whose things a later statement changed that does
    /// not stand itself, or that have a statement to run between them and that change.
    fn forced(&mut self, host: &mut dyn Host, match_of: &[Option<usize>], old: &[Option<Kept>], trees: &[Option<(Rc<Piece>, Rc<Tree>)>], globals: &Globals) -> Vec<bool> {
        let n = match_of.len();
        let kept = |k: usize| match_of[k].map(|i| old[i].as_ref().expect("matched once"));
        let mut forced = vec![false; n];
        if (0..n).all(|k| kept(k).is_none_or(|x| x.ties.is_empty())) {
            return forced;
        }
        loop {
            // versions as they will be: a statement that runs gives new ones
            let mut now: Vec<u64> = vec![0; globals.names.borrow().len()];
            let mut stands = vec![false; n];
            for k in 0..n {
                match kept(k) {
                    Some(x) if !forced[k] && x.noted.reads.iter().all(|(s, v)| now[*s as usize] == *v) && self.inputs(host, x) => {
                        stands[k] = true;
                        x.gave.iter().for_each(|(s, v, _)| now[*s as usize] = *v);
                    }
                    Some(x) => x.gave.iter().for_each(|(s, ..)| now[*s as usize] = u64::MAX),
                    None => {
                        let t = &trees[k].as_ref().expect("a new statement has a tree").1;
                        t.gives.iter().for_each(|n| now[globals.slot(n) as usize] = u64::MAX);
                    }
                }
            }
            let mut more = false;
            for k in 0..n {
                let Some(x) = kept(k).filter(|x| stands[k] && !x.ties.is_empty()) else { continue };
                let end = x.ties.iter().map(|t| (k + 1..n).find(|j| kept(*j).is_some_and(|y| y.step == *t))).try_fold(k, |a, j| Some(a.max(j?)));
                if end.is_none_or(|e| (k..=e).any(|j| !stands[j])) {
                    forced[k] = true;
                    more = true;
                }
            }
            if !more {
                return forced;
            }
        }
    }

    /// Whether what came from outside the file is what it was: the host's constants and the parameters.
    fn inputs(&mut self, host: &mut dyn Host, x: &Kept) -> bool {
        x.noted.constants.iter().all(|(n, v)| host.constant(n).is_some_and(|w| same_input(v, &w)))
            && x.noted.params.iter().all(|p| {
                let now = self.shelf.params.iter().find(|q| *q.0 == *p.name).map_or(&p.default, |q| &q.1);
                same_input(&p.value, now) || (p.value.number().is_some() && p.value.number() == now.number())
            })
    }
    fn stands(&mut self, host: &mut dyn Host, x: &Kept, globals: &Globals) -> Res<bool> {
        if !x.noted.reads.iter().all(|(s, v)| globals.version(*s) == *v) || !self.inputs(host, x) {
            return Ok(false);
        }
        for (n, v) in &x.noted.imports {
            if self.module(host, n)?.1 != *v {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Runs one statement.
    fn one(&mut self, host: &mut dyn Host, piece: Rc<Piece>, tree: Rc<Tree>, globals: &Rc<Globals>, before: Option<&Kept>, f: &mut File) -> Res<Kept> {
        self.shelf.next += 1;
        let step = self.shelf.next;
        self.step = step;
        self.piece = piece.clone();
        self.noted = Noted::default();
        running(step);
        host.begin(step);
        // a name it may leave alone: what it gives hangs on the one before
        let from = Instant::now();
        let r = self.top(host, &tree.body, tree.locals, &tree.cells);
        let took = from.elapsed();
        let changed = running(step);
        for k in f.kept.iter_mut().filter(|k| changed.contains(&k.step)) {
            k.ties.push(step);
        }
        self.tie(&changed);
        r.map_err(|mut e: Box<Error>| {
            if e.at.is_empty() {
                e.place(&piece, tree.body.first().map_or(Default::default(), |s| s.at), "");
            }
            e
        })?;
        let mut gave = Vec::with_capacity(tree.gives.len());
        for n in &tree.gives {
            let s = globals.slot(n);
            let mut slots = globals.slots.borrow_mut();
            let slot = &mut slots[s as usize];
            if slot.version != step {
                // not given this time (a branch not taken): it hangs on whoever gave it
                self.noted.reads.push((s, slot.version));
                continue;
            }
            if let Some((_, version, v)) = before.and_then(|b| b.gave.iter().find(|g| g.0 == s)) {
                if unchanged(v, &slot.value) {
                    slot.version = *version;
                }
            }
            gave.push((s, slot.version, slot.value.clone()));
        }
        let mut hangs: Vec<Name> = self.noted.constants.iter().map(|c| c.0.clone()).collect();
        for (s, v) in &self.noted.reads {
            if let Some(k) = f.kept.iter().rev().find(|k| k.gave.iter().any(|g| g.0 == *s && g.1 == *v)) {
                hangs.extend(k.hangs.iter().cloned());
            }
        }
        hangs.sort_unstable();
        hangs.dedup();
        Ok(Kept { piece, body: tree, step, noted: std::mem::take(&mut self.noted), gave, ties: Vec::new(), hangs: Rc::new(hangs), took })
    }

    fn put(&self, run: &mut Run, x: &Kept, globals: &Globals, ran: bool) {
        for (s, ..) in &x.gave {
            let n = globals.name(*s);
            if !run.names.iter().any(|m| m.0 == n) {
                run.names.push((n.clone(), Value::None));
            }
            run.hangs.insert(n, x.hangs.clone());
        }
        run.params.extend(x.noted.params.iter().cloned());
        run.printed.extend(x.noted.printed.iter().cloned());
        run.steps.push(Step { id: x.step, name: x.gave.first().map(|g| globals.name(g.0)), line: x.piece.line.get(), ran, took: x.took });
    }
}
