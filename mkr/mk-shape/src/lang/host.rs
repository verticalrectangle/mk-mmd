//! What the language asks of the program it is part of: every name that is not the language's own (`lathe`, `paint`,
//! `use`), what its things can do, other files, and which statements' doings still stand.

use super::ast::{Bin, Piece, Span};
use super::error::{Res, fail, type_error};
use super::value::{Handle, Value};
use super::vm::Vm;

/// A call as it was written: what was given, and where.
pub struct Call<'a> {
    pub args: &'a [Value],
    pub named: &'a [(super::ast::Name, Value)],
    pub at: At<'a>,
}

/// The place of a call in its file.
#[derive(Clone, Copy)]
pub struct At<'a> {
    pub piece: &'a Piece,
    pub span: Span,
    /// The top-level statement it belongs to ([`Host::begin`]).
    pub step: u64,
    /// The name the statement gives its value to (`body = lathe(...)`): the form's name.
    pub name: Option<&'a str>,
}
impl At<'_> {
    /// The call's own source: `gap(handle, body) > 0.02`.
    pub fn source(&self) -> &str {
        self.piece.source(self.span)
    }
    /// Line and column, from 1.
    pub fn place(&self) -> (u32, u32) {
        self.piece.place(self.span)
    }
}

impl<'a> Call<'a> {
    /// The argument at a place or of a name.
    pub fn get(&self, i: usize, name: &str) -> Option<&'a Value> {
        self.args.get(i).or_else(|| self.named.iter().find(|n| &*n.0 == name).map(|n| &n.1))
    }
    pub fn need(&self, i: usize, name: &str) -> Res<&'a Value> {
        self.get(i, name).ok_or_else(|| type_error(format!("{name} is missing")))
    }
    pub fn number(&self, i: usize, name: &str, default: f64) -> Res<f64> {
        self.get(i, name).map_or(Ok(default), |v| v.need_number(name))
    }
    /// Refuses more arguments than `names`, and a name that is none of them, offering the nearest.
    pub fn only(&self, names: &[&str]) -> Res<()> {
        if self.args.len() > names.len() {
            return fail("TypeError", format!("{} given, at most {} taken: {}", self.args.len(), names.len(), names.join(", ")));
        }
        for (n, _) in self.named {
            match names.iter().position(|k| *k == &**n) {
                None => return Err(type_error(format!("no argument is called {n}; there are {}", names.join(", "))).nearest(n, names.iter().copied())),
                Some(i) if i < self.args.len() => return fail("TypeError", format!("{n} is given twice")),
                _ => {}
            }
        }
        Ok(())
    }
}

/// The program around the language. Only [`Host::call`] and [`Host::functions`] are needed to say anything at all.
///
/// A statement of the file that no edit reached is not run again: what it did through the host must stand. So the host
/// keeps what a call did (a paint, a check, a relation) under the statement's number ([`At::step`]) and is told of each
/// statement, in the file's order, whether it begins anew or stands.
pub trait Host {
    /// Every function the host has: a call to one of them comes to [`Host::call`], any other name is an error that offers
    /// the nearest.
    fn functions(&self) -> &[&str];
    /// `lathe(profile, wall=0.004)`. Give the run back to call a function the file handed over: `vm.call(self, f, &args)`.
    fn call(&mut self, vm: &mut Vm, name: &str, call: &Call) -> Res<Value>;
    /// A name that is no function: `t`.
    fn constant(&mut self, _name: &str) -> Option<Value> {
        None
    }

    /// `form.middle`: `None` when it has none of that name ([`Host::members`] are offered).
    fn attr(&mut self, _of: &Handle, _name: &str) -> Res<Option<Value>> {
        Ok(None)
    }
    fn members(&self, _of: &Handle) -> Vec<&str> {
        Vec::new()
    }
    /// `form.side(0)`: `None` when it has no such method (then its attribute is called).
    fn method(&mut self, _vm: &mut Vm, _of: &Handle, _name: &str, _call: &Call) -> Res<Option<Value>> {
        Ok(None)
    }
    /// Whether `of.name(...)` only answers: the same arguments give the same, and nothing is done. A `@cached` function may
    /// ask such things and be kept, as long as no thing of the host's goes in or comes out.
    fn answers(&self, _of: &Handle, _name: &str) -> bool {
        false
    }
    /// `form.middle = ...`
    fn set_attr(&mut self, of: &Handle, name: &str, _v: Value) -> Res<()> {
        fail("AttributeError", format!("{name} of a {} cannot be set", of.kind))
    }
    /// `a + b` where either is a host's.
    fn binary(&mut self, _op: Bin, _a: &Value, _b: &Value) -> Res<Option<Value>> {
        Ok(None)
    }
    /// `form[0]`
    fn item(&mut self, of: &Handle, _key: &Value) -> Res<Value> {
        fail("TypeError", format!("a {} has no items", of.kind))
    }
    /// `form["part"] = ...`
    fn set_item(&mut self, of: &Handle, _key: &Value, _v: Value) -> Res<()> {
        fail("TypeError", format!("a {} has no items to set", of.kind))
    }
    fn items(&mut self, of: &Handle) -> Res<Vec<Value>> {
        fail("TypeError", format!("a {} cannot be gone through", of.kind))
    }

    /// The source of an imported file by the name in `import mug`, and the file's name for messages.
    fn source(&mut self, _name: &str) -> Option<(String, String)> {
        None
    }

    // The statements of imported files are told of too, before the statement that imports them; a number is never used twice.
    /// A statement is about to run under a new number.
    fn begin(&mut self, _step: u64) {}
    /// A statement was not run again: what it did stands, here in the order.
    fn stands(&mut self, _step: u64) {}
    /// What this statement did is void: it was edited, or what it read changed.
    fn void(&mut self, _step: u64) {}
}

/// No host: the language alone.
pub struct Bare;
impl Host for Bare {
    fn functions(&self) -> &[&str] {
        &[]
    }
    fn call(&mut self, _: &mut Vm, name: &str, _: &Call) -> Res<Value> {
        fail("NameError", format!("{name} is not defined"))
    }
}
