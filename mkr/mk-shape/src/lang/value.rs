//! The values of a shape file. A value is two words, cheap to copy; what can change (a list, a dict, a set, an array, a
//! random stream) is shared, as in Python. Values stay on the thread of their engine: for several threads give each its
//! own [`super::Engine`].

use std::any::Any;
use std::cell::{Cell, Ref, RefCell, RefMut};
use std::fmt::Write;
use std::rc::Rc;
use std::sync::Arc;

use mk_base::pyjson;
use mk_base::rng::Rng;

use super::cache::Cache;
use super::more::Old;

use super::array::Array;
use super::ast::{Def, Name};
use super::classes::{Class, class_of};
use super::dict::Dict;
use super::engine::Globals;
use super::error::{Res, fail, type_error};
use super::later::Later;
use super::native::Native;
use super::words::Word;

#[derive(Clone, Default)]
pub enum Value {
    #[default]
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Rc<Box<str>>),
    Tuple(Rc<Vec<Value>>),
    List(Rc<Shared<Vec<Value>>>),
    Dict(Rc<Shared<Dict>>),
    /// A set: a dict whose values are `None`, in the order things came in.
    Set(Rc<Shared<Dict>>),
    /// `record(a=1)`: names and values.
    Record(Rc<Shared<Dict>>),
    /// Start, stop, step.
    Range(Rc<[i64; 3]>),
    Slice(Rc<[Value; 3]>),
    Array(Rc<Array>),
    Func(Rc<Func>),
    Native(&'static Native),
    /// A method taken off its value: `out.append`.
    Bound(Rc<(Value, Word, Name)>),
    Class(Rc<Class>),
    /// A function of a class with the object, or the class, it goes with.
    Method(Rc<(Value, Value)>),
    /// What `iter`, `zip`, `enumerate`... give: read once.
    Iter(Rc<RefCell<std::vec::IntoIter<Value>>>),
    /// An imported shape file.
    Module(Rc<Module>),
    Rng(Rc<Shared<Rng>>),
    /// A stream of numpy's old kind or of Python's `random`.
    Old(Rc<Shared<Old>>),
    /// Something of the host's: a form, a material, an object.
    Host(Rc<Handle>),
    /// A slot an inner function shares. Never the value of a name.
    Cell(Rc<RefCell<Value>>),
    /// A sum over a large array that is not done yet. Lives inside one expression only.
    Later(Rc<Later>),
    /// A slot nothing was put in yet. Never the value of a name.
    Unset,
}

// ------------------------------------------------------------------------------------------------ what can change
thread_local! {
    /// The top-level statement that is running.
    static NOW: Cell<u64> = const { Cell::new(0) };
    /// The statements whose things the running one changed.
    static CHANGED: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

/// Says which statement runs from here on, and gives what the one before changed of others'.
pub(super) fn running(step: u64) -> Vec<u64> {
    NOW.set(step);
    CHANGED.take()
}

/// Which top-level statement made a thing, so that a change by a later one ties the two together: neither is kept
/// without the other.
#[derive(Debug)]
pub struct Owner(Cell<u64>);

impl Default for Owner {
    fn default() -> Owner {
        Owner(Cell::new(NOW.get()))
    }
}
impl Owner {
    /// Call before changing the thing.
    #[inline]
    pub fn touch(&self) {
        let made = self.0.get();
        if made != NOW.get() {
            CHANGED.with_borrow_mut(|c| {
                if !c.contains(&made) {
                    c.push(made);
                }
            });
        }
    }
}

/// A thing several names can hold and change.
#[derive(Debug, Default)]
pub struct Shared<T> {
    owner: Owner,
    data: RefCell<T>,
}
impl<T> Shared<T> {
    pub fn new(data: T) -> Shared<T> {
        Shared { owner: Owner::default(), data: RefCell::new(data) }
    }
    #[inline]
    pub fn get(&self) -> Ref<'_, T> {
        self.data.borrow()
    }
    /// To change it without tying statements together: it is about to go.
    pub(super) fn quietly(&self) -> RefMut<'_, T> {
        self.data.borrow_mut()
    }
    #[inline]
    pub fn change(&self) -> RefMut<'_, T> {
        self.owner.touch();
        self.data.borrow_mut()
    }
}

/// A host's thing. The host makes it ([`Handle::new`]) and knows it again by its number or its data.
#[derive(Debug)]
pub struct Handle {
    /// `form`, `material`: how messages and `repr` call it.
    pub kind: &'static str,
    pub id: u64,
    pub data: Arc<dyn Any + Send + Sync>,
    owner: Owner,
}
impl Handle {
    pub fn new(kind: &'static str, id: u64, data: Arc<dyn Any + Send + Sync>) -> Handle {
        Handle { kind, id, data, owner: Owner::default() }
    }
    pub fn of<T: Any>(&self) -> Option<&T> {
        self.data.downcast_ref()
    }
    /// The host changes the thing itself (`attach` moves a form): say so first, or an edit may keep what no longer holds.
    pub fn changes(&self) {
        self.owner.touch();
    }
}

/// A function of the file: its definition and what it brought along.
#[derive(Debug)]
pub struct Func {
    pub def: Rc<Def>,
    /// The defaults, one a parameter that has one, in order.
    pub defaults: Vec<Value>,
    /// One a name in [`Def::captures`].
    pub captured: Vec<Rc<RefCell<Value>>>,
    pub globals: Rc<Globals>,
    /// What a `@cached` function gave.
    pub(super) cache: Option<RefCell<Cache>>,
}
impl Func {
    /// A name of an outer function as it stands now.
    pub fn captured(&self, name: &str) -> Option<Value> {
        let i = self.def.captures.iter().position(|c| &*c.0 == name)?;
        Some(self.captured[i].borrow().clone())
    }
    /// A top-level name of its file.
    pub fn global(&self, slot: u32) -> Option<Value> {
        self.globals.get(slot)
    }
}

#[derive(Debug)]
pub struct Module {
    pub name: Name,
    pub globals: Rc<Globals>,
}

// ------------------------------------------------------------------------------------------------ making
macro_rules! from { ($($t:ty => |$v:ident| $e:expr),* $(,)?) => { $(
    impl From<$t> for Value { fn from($v: $t) -> Value { $e } }
)* } }
from! {
    bool => |v| Value::Bool(v),
    i64 => |v| Value::Int(v),
    usize => |v| Value::Int(v as i64),
    f64 => |v| Value::Float(v),
    &str => |v| Value::Str(Rc::new(v.into())),
    String => |v| Value::Str(Rc::new(v.into())),
    Vec<Value> => |v| Value::List(Rc::new(Shared::new(v))),
    Dict => |v| Value::Dict(Rc::new(Shared::new(v))),
    Array => |v| Value::Array(Rc::new(v)),
    Handle => |v| Value::Host(Rc::new(v)),
    Rng => |v| Value::Rng(Rc::new(Shared::new(v))),
}

impl Value {
    pub fn tuple(v: Vec<Value>) -> Value {
        Value::Tuple(Rc::new(v))
    }
    pub(super) fn iter_of(v: Vec<Value>) -> Value {
        Value::Iter(Rc::new(RefCell::new(v.into_iter())))
    }

    pub fn type_name(&self) -> &str {
        match self {
            Value::None => "NoneType",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Str(_) => "str",
            Value::Tuple(_) => "tuple",
            Value::List(_) => "list",
            Value::Dict(_) => "dict",
            Value::Set(_) => "set",
            Value::Record(_) => "record",
            Value::Range(_) => "range",
            Value::Slice(_) => "slice",
            Value::Array(_) => "array",
            Value::Func(_) => "function",
            Value::Native(_) | Value::Bound(_) => "builtin function",
            Value::Class(_) => "class",
            Value::Method(_) => "method",
            Value::Iter(_) => "iterator",
            Value::Module(_) => "module",
            Value::Rng(_) | Value::Old(_) => "random stream",
            Value::Host(h) => h.kind,
            Value::Later(_) => "array",
            Value::Cell(_) | Value::Unset => "nothing",
        }
    }

    // -------------------------------------------------------------------------------------------- reading
    /// A number; a flag is 0 or 1, an array of one number that number.
    pub fn number(&self) -> Option<f64> {
        match self {
            Value::Float(v) => Some(*v),
            Value::Int(v) => Some(*v as f64),
            Value::Bool(v) => Some(*v as u8 as f64),
            Value::Array(a) if a.size() == 1 => a.first().number(),
            _ => None,
        }
    }
    pub fn whole(&self) -> Option<i64> {
        match self {
            Value::Int(v) => Some(*v),
            Value::Bool(v) => Some(*v as i64),
            Value::Array(a) if a.size() == 1 => a.first().whole(),
            _ => None,
        }
    }
    pub fn str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn is_none(&self) -> bool {
        matches!(self, Value::None)
    }
    pub fn need_number(&self, what: &str) -> Res<f64> {
        self.number().ok_or_else(|| type_error(format!("{what} is a number, not {}", self.said())))
    }
    pub fn need_whole(&self, what: &str) -> Res<i64> {
        self.whole().ok_or_else(|| type_error(format!("{what} is a whole number, not {}", self.said())))
    }
    pub fn need_str(&self, what: &str) -> Res<&str> {
        self.str().ok_or_else(|| type_error(format!("{what} is a text, not {}", self.said())))
    }
    /// Type and value, for a message.
    pub fn said(&self) -> String {
        format!("{} {}", self.type_name(), self.short())
    }

    pub fn truthy(&self) -> Res<bool> {
        Ok(match self {
            Value::None => false,
            Value::Bool(v) => *v,
            Value::Int(v) => *v != 0,
            Value::Float(v) => *v != 0.0,
            Value::Str(s) => !s.is_empty(),
            Value::Tuple(v) => !v.is_empty(),
            Value::List(v) => !v.get().is_empty(),
            Value::Dict(v) | Value::Set(v) => !v.get().is_empty(),
            Value::Range(r) => range_len(r) > 0,
            Value::Array(a) => match a.size() {
                1 => a.first().truthy()?,
                n => return fail("ValueError", format!("whether an array of {n} is true is not one answer: use .any() or .all()")),
            },
            _ => true,
        })
    }

    pub fn length(&self) -> Res<usize> {
        Ok(match self {
            Value::Str(s) => s.chars().count(),
            Value::Tuple(v) => v.len(),
            Value::List(v) => v.get().len(),
            Value::Dict(v) | Value::Set(v) | Value::Record(v) => v.get().len(),
            Value::Range(r) => range_len(r),
            Value::Array(a) if a.rank() > 0 => a.shape()[0],
            v => return Err(type_error(format!("a {} has no length", v.type_name()))),
        })
    }

    /// Everything in it, in order (a dict's keys). Not a host's thing: ask the host.
    pub fn items(&self) -> Res<Vec<Value>> {
        Ok(match self {
            Value::Tuple(v) => v.to_vec(),
            Value::List(v) => v.get().clone(),
            Value::Dict(v) | Value::Set(v) => v.get().read_all().keys().cloned().collect(),
            Value::Record(v) => v.get().values().cloned().collect(),
            Value::Str(s) => s.chars().map(|c| Value::from(c.encode_utf8(&mut [0; 4]) as &str)).collect(),
            Value::Range(r) => (0..super::array::room(&[range_len(r)])? as i64).map(|i| Value::Int(r[0] + i * r[2])).collect(),
            Value::Array(a) if a.rank() > 0 => (0..a.shape()[0]).map(|i| a.row(i)).collect(),
            Value::Iter(i) => i.borrow_mut().by_ref().collect(),
            v => return Err(type_error(format!("a {} cannot be gone through", v.type_name()))),
        })
    }

    /// Numbers out of a list, a tuple or an array.
    pub fn numbers(&self, what: &str) -> Res<Vec<f64>> {
        match self {
            Value::Array(a) => Ok(a.to_floats()),
            Value::Tuple(_) | Value::List(_) | Value::Range(_) | Value::Iter(_) => self.items()?.iter().map(|v| v.need_number(what)).collect(),
            v => Err(type_error(format!("{what} is a list of numbers, not {}", v.said()))),
        }
    }
    /// So many numbers: a point, a size.
    pub fn point<const N: usize>(&self, what: &str) -> Res<[f64; N]> {
        let v = self.numbers(what)?;
        v.try_into().map_err(|v: Vec<f64>| type_error(format!("{what} is {N} numbers, not {}", v.len())))
    }
    /// Rows of so many numbers: points, faces.
    pub fn rows<const N: usize>(&self, what: &str) -> Res<Vec<[f64; N]>> {
        let a = Array::of(self)?;
        let s = a.shape();
        if s.len() != 2 || s[1] != N {
            return Err(type_error(format!("{what} is rows of {N} numbers, not {}", self.said())));
        }
        Ok(a.to_floats().as_chunks::<N>().0.to_vec())
    }

    // -------------------------------------------------------------------------------------------- comparing
    pub fn is(&self, o: &Value) -> bool {
        match (self, o) {
            (Value::None, Value::None) => true,
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Float(a), Value::Float(b)) => a.to_bits() == b.to_bits(),
            (Value::Str(a), Value::Str(b)) => a == b,
            (Value::Tuple(a), Value::Tuple(b)) => Rc::ptr_eq(a, b),
            (Value::List(a), Value::List(b)) => Rc::ptr_eq(a, b),
            (Value::Dict(a), Value::Dict(b)) | (Value::Set(a), Value::Set(b)) | (Value::Record(a), Value::Record(b)) => Rc::ptr_eq(a, b),
            (Value::Array(a), Value::Array(b)) => Rc::ptr_eq(a, b),
            (Value::Func(a), Value::Func(b)) => Rc::ptr_eq(a, b),
            (Value::Class(a), Value::Class(b)) => Rc::ptr_eq(a, b),
            (Value::Native(a), Value::Native(b)) => std::ptr::eq(*a, *b),
            (Value::Rng(a), Value::Rng(b)) => Rc::ptr_eq(a, b),
            (Value::Old(a), Value::Old(b)) => Rc::ptr_eq(a, b),
            // the host may make a new handle each time it is asked: its number says which thing it is
            (Value::Host(a), Value::Host(b)) => a.kind == b.kind && a.id == b.id,
            (Value::Module(a), Value::Module(b)) => Rc::ptr_eq(a, b),
            _ => false,
        }
    }
    /// `==` as one answer.
    pub fn equals(&self, o: &Value) -> bool {
        let all = |a: &[Value], b: &[Value]| a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.equals(b));
        match (self, o) {
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Int(_) | Value::Float(_) | Value::Bool(_), Value::Int(_) | Value::Float(_) | Value::Bool(_)) => self.number() == o.number(),
            (Value::Tuple(a), Value::Tuple(b)) => all(a, b),
            (Value::List(a), Value::List(b)) => Rc::ptr_eq(a, b) || all(&a.get(), &b.get()),
            (Value::Method(a), Value::Method(b)) => a.0.is(&b.0) && a.1.is(&b.1),
            (Value::Record(_), Value::Record(_)) if self.is(o) => true,
            (Value::Record(_), Value::Record(_)) if class_of(self).is_some_and(|c| !c.same) || !same_class(self, o) => false,
            (Value::Dict(a), Value::Dict(b)) | (Value::Set(a), Value::Set(b)) | (Value::Record(a), Value::Record(b)) => {
                let (a, b) = (a.get(), b.get());
                if let Some(fields) = a.class().and_then(|c| c.fields.as_ref()) {
                    return fields.iter().all(|f| matches!((a.named(f), b.named(f)), (Some(v), Some(w)) if v.equals(w)));
                }
                a.len() == b.len() && a.iter().all(|(k, v)| b.quiet(k).is_some_and(|w| v.equals(w)))
            }
            (Value::Range(a), Value::Range(b)) => a == b,
            (Value::Array(a), Value::Array(b)) => a.same(b),
            _ => self.is(o),
        }
    }

    // -------------------------------------------------------------------------------------------- as text
    /// Python's `str(value)`.
    pub fn text(&self) -> String {
        match self {
            Value::Str(s) => s.to_string(),
            v => v.repr(),
        }
    }
    /// Python's `repr(value)`.
    pub fn repr(&self) -> String {
        let mut out = String::new();
        self.put(&mut out);
        out
    }
    /// [`Value::repr`] cut to a line.
    pub fn short(&self) -> String {
        let r = match self {
            Value::Array(a) if a.size() > 12 => format!("of {} {}", a.shape().iter().map(usize::to_string).collect::<Vec<_>>().join(" x "), a.kind().name()),
            v => v.repr(),
        };
        let r = r.replace('\n', " ");
        if r.chars().count() <= 80 { r } else { r.chars().take(77).chain("...".chars()).collect() }
    }
    fn put(&self, out: &mut String) {
        let many = |out: &mut String, v: &[Value]| {
            for (i, v) in v.iter().enumerate() {
                out.push_str(if i > 0 { ", " } else { "" });
                v.put(out);
            }
        };
        match self {
            Value::None => out.push_str("None"),
            Value::Bool(v) => out.push_str(if *v { "True" } else { "False" }),
            Value::Int(v) => write!(out, "{v}").expect("a string takes text"),
            Value::Float(v) => out.push_str(&pyjson::float(*v)),
            Value::Str(s) => out.push_str(&pyjson::Repr::repr(&***s)),
            Value::Tuple(v) => {
                out.push('(');
                many(out, v);
                out.push_str(if v.len() == 1 { ",)" } else { ")" });
            }
            Value::List(v) => {
                out.push('[');
                match v.data.try_borrow() {
                    Ok(v) => many(out, &v),
                    Err(_) => out.push_str("..."),
                }
                out.push(']');
            }
            Value::Dict(d) => {
                out.push('{');
                for (i, (k, v)) in d.get().iter().enumerate() {
                    out.push_str(if i > 0 { ", " } else { "" });
                    k.put(out);
                    out.push_str(": ");
                    v.put(out);
                }
                out.push('}');
            }
            Value::Record(d) if let Some(c) = d.get().class().filter(|c| c.fields.is_none()) => write!(out, "<{} object>", c.name).expect("a string takes text"),
            Value::Record(d) => {
                out.push_str(d.get().class().map_or("record", |c| &c.name));
                out.push('(');
                let d = d.get();
                let fields = d.class().and_then(|c| c.fields.as_ref());
                let shown = d.iter().filter(|(k, _)| fields.is_none_or(|f| f.iter().any(|f| Some(&**f) == k.str())));
                for (i, (k, v)) in shown.enumerate() {
                    out.push_str(if i > 0 { ", " } else { "" });
                    out.push_str(k.str().unwrap_or_default());
                    out.push('=');
                    v.put(out);
                }
                out.push(')');
            }
            Value::Set(d) if d.get().is_empty() => out.push_str("set()"),
            Value::Set(d) => {
                out.push('{');
                many(out, &d.get().keys().cloned().collect::<Vec<_>>());
                out.push('}');
            }
            Value::Range(r) if r[2] == 1 => write!(out, "range({}, {})", r[0], r[1]).expect("a string takes text"),
            Value::Range(r) => write!(out, "range({}, {}, {})", r[0], r[1], r[2]).expect("a string takes text"),
            Value::Array(a) => out.push_str(&a.repr()),
            Value::Func(f) => write!(out, "<function {}>", f.def.name).expect("a string takes text"),
            Value::Class(c) => write!(out, "<class {}>", c.name).expect("a string takes text"),
            Value::Native(n) => write!(out, "<function {}>", n.name).expect("a string takes text"),
            Value::Bound(b) => write!(out, "<method {} of a {}>", b.2, b.0.type_name()).expect("a string takes text"),
            Value::Module(m) => write!(out, "<shape file {}>", m.name).expect("a string takes text"),
            Value::Host(h) => write!(out, "<{} {}>", h.kind, h.id).expect("a string takes text"),
            v => write!(out, "<{}>", v.type_name()).expect("a string takes text"),
        }
    }

    /// Plain data as JSON; a function or a host's thing is its `repr`.
    pub fn to_json(&self) -> serde_json::Value {
        use serde_json::Value as J;
        match self {
            Value::None => J::Null,
            Value::Bool(v) => (*v).into(),
            Value::Int(v) => (*v).into(),
            Value::Float(v) => (*v).into(),
            Value::Str(s) => (***s).into(),
            Value::Dict(d) | Value::Record(d) => J::Object(d.get().iter().map(|(k, v)| (k.text(), v.to_json())).collect()),
            Value::Array(a) if a.rank() == 0 => a.first().to_json(),
            Value::Tuple(_) | Value::List(_) | Value::Set(_) | Value::Range(_) | Value::Array(_) => {
                self.items().unwrap_or_default().iter().map(Value::to_json).collect()
            }
            v => v.repr().into(),
        }
    }
    pub fn from_json(v: &serde_json::Value) -> Value {
        use serde_json::Value as J;
        match v {
            J::Null => Value::None,
            J::Bool(b) => (*b).into(),
            J::Number(n) => n.as_i64().map_or_else(|| Value::Float(n.as_f64().unwrap_or(f64::NAN)), Value::Int),
            J::String(s) => s.as_str().into(),
            J::Array(a) => a.iter().map(Value::from_json).collect::<Vec<_>>().into(),
            J::Object(o) => {
                let mut d = Dict::default();
                for (k, v) in o {
                    d.set(k.as_str().into(), Value::from_json(v)).expect("a text is a key");
                }
                d.into()
            }
        }
    }
}

impl std::fmt::Debug for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.short())
    }
}

fn same_class(a: &Value, b: &Value) -> bool {
    match (class_of(a), class_of(b)) {
        (Some(a), Some(b)) => Rc::ptr_eq(&a, &b),
        (a, b) => a.is_none() && b.is_none(),
    }
}

pub(super) fn range_len(r: &[i64; 3]) -> usize {
    let [a, b, s] = *r;
    let n = if s > 0 { (b as i128 - a as i128 + s as i128 - 1) / s as i128 } else { (a as i128 - b as i128 - s as i128 - 1) / -(s as i128) };
    n.max(0) as usize
}
