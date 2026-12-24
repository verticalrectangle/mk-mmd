//! Classes. An object is a record whose [`Dict`] knows its class: its own fields lie in it, what it has not it finds in the
//! class and in those the class stands on. The body of a `class` is a function that runs once and gives its names; the
//! functions in it do not see them, as in Python.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use super::ast::{Bin, Name};
use super::dict::Dict;
use super::error::{Res, error, type_error};
use super::host::{Call, Host};
use super::native::{Native, natives};
use super::ops;
use super::sweep;
use super::value::{Shared, Value};
use super::vm::Vm;

/// How a function of a class is reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reach {
    /// With the object before its arguments.
    Object,
    Static,
    /// With the class before them.
    Class,
    /// Called by its name alone.
    Property,
}

#[derive(Debug)]
pub struct Class {
    pub name: Name,
    /// A [`Value::Class`].
    pub base: Option<Value>,
    /// What stands in its body: a [`Value::Record`].
    pub names: Value,
    /// Those that are not reached as a plain method is.
    reach: Box<[(Name, Reach)]>,
    /// The fields of a `@dataclass` or a named tuple, its base's first.
    pub fields: Option<Box<[Name]>>,
    /// Two of it with the same fields are equal.
    pub same: bool,
}
impl Class {
    pub fn base(&self) -> Option<&Rc<Class>> {
        match &self.base {
            Some(Value::Class(c)) => Some(c),
            _ => None,
        }
    }
    pub fn names(&self) -> &Shared<Dict> {
        let Value::Record(r) = &self.names else { unreachable!("made with a record") };
        r
    }
    /// What it or the nearest under it has by this name.
    pub fn find(&self, name: &str) -> Option<(Value, Reach)> {
        if let Some(v) = self.names().get().named(name) {
            let reach = self.reach.iter().find(|r| &*r.0 == name).map_or(Reach::Object, |r| r.1);
            return Some((v.clone(), reach));
        }
        self.base()?.find(name)
    }
    pub fn stands_on(self: &Rc<Class>, other: &Rc<Class>) -> bool {
        Rc::ptr_eq(self, other) || self.base().is_some_and(|b| b.stands_on(other))
    }
    pub fn all_names(&self) -> Vec<String> {
        let mut all: Vec<String> = self.names().get().keys().filter_map(Value::str).map(str::to_owned).collect();
        all.extend(self.base().into_iter().flat_map(|b| b.all_names()));
        all
    }
}

/// The class of an object.
pub fn class_of(v: &Value) -> Option<Rc<Class>> {
    match v {
        Value::Record(r) => r.get().class().cloned(),
        _ => None,
    }
}
/// `f` with `me` before its arguments.
pub fn method(me: &Value, f: Value) -> Value {
    Value::Method(Rc::new((me.clone(), f)))
}

impl Vm {
    /// `of.name` as the class has it; `of` is the object, or the class itself.
    pub(super) fn of_class(&mut self, host: &mut dyn Host, of: &Value, class: &Rc<Class>, name: &str) -> Option<Res<Value>> {
        let object = matches!(of, Value::Record(_));
        let (v, reach) = match (name, class.find(name)) {
            (_, Some(f)) => f,
            ("__class__", None) if object => return Some(Ok(Value::Class(class.clone()))),
            ("__name__", None) if !object => return Some(Ok((&*class.name).into())),
            _ => return None,
        };
        Some(match (reach, &v) {
            (Reach::Object, Value::Func(_)) if object => Ok(method(of, v)),
            (Reach::Class, _) => Ok(method(&if object { Value::Class(class.clone()) } else { of.clone() }, v)),
            (Reach::Property, _) if object => self.call(host, &v, std::slice::from_ref(of)),
            _ => Ok(v),
        })
    }

    /// `C(...)`
    pub(super) fn object(&mut self, host: &mut dyn Host, class: &Rc<Class>, args: &[Value], named: &[(Name, Value)]) -> Res<Value> {
        let me = sweep::record(Dict::of_class(class.clone()));
        if let Some((init, _)) = class.find("__init__") {
            let args: Vec<Value> = std::iter::once(me.clone()).chain(args.iter().cloned()).collect();
            self.call_named(host, &init, &args, named)?;
            return Ok(me);
        }
        let Some(fields) = &class.fields else {
            if args.is_empty() && named.is_empty() {
                return Ok(me);
            }
            return Err(type_error(format!("{}() takes nothing: it has no __init__", class.name)));
        };
        if args.len() > fields.len() {
            return Err(type_error(format!("{} takes {} arguments, {} are given", class.name, fields.len(), args.len())).hint(fields.join(", ")));
        }
        if let Some((n, _)) = named.iter().find(|n| !fields.contains(&n.0)) {
            return Err(type_error(format!("{} has no field {n}", class.name)).nearest(n, fields.iter().map(|n| &**n)));
        }
        let Value::Record(r) = &me else { unreachable!("just made") };
        for (i, f) in fields.iter().enumerate() {
            let said = named.iter().find(|n| n.0 == *f).map(|n| &n.1);
            let v = match (args.get(i), said, class.find(f)) {
                (Some(_), Some(_), _) => return Err(type_error(format!("{}: {f} is given twice", class.name))),
                (Some(v), ..) | (None, Some(v), _) => v.clone(),
                (None, None, Some((Value::Method(m), _))) if matches!(&m.0, Value::Native(n) if std::ptr::eq(*n, &FACTORY)) => self.call(host, &m.1, &[])?,
                (None, None, Some((v, _))) => v,
                _ => return Err(type_error(format!("{} needs {f}: {}({})", class.name, class.name, fields.join(", ")))),
            };
            r.change().set((&**f).into(), v)?;
        }
        if let Some((post, _)) = class.find("__post_init__") {
            self.call(host, &post, std::slice::from_ref(&me))?;
        }
        Ok(me)
    }
}

/// Marks a field's `default_factory`.
static FACTORY: Native = Native::new("field", |_, _, _| Err(type_error("field() stands in a @dataclass")));

/// The class out of its parts, as the parser hands them over: name, base, body, fields (or None), how its functions are reached,
/// whether equal fields are enough.
pub static MAKE: Native = Native::new("class", |vm, host, c| {
    let [name, base, body, fields, reach, same] = c.args else { return Err(type_error("a class of six parts")) };
    let name: Name = name.need_str("name")?.into();
    let under = match base {
        Value::None => None,
        Value::Class(b) => Some(b.clone()),
        v => return Err(type_error(format!("{name} cannot stand on {}: only on another class", v.said()))),
    };
    let Value::Dict(d) = vm.call(host, body, &[])? else { return Err(type_error("a class body gives its names")) };
    let names = sweep::record(d.get().copy());
    let before = under.iter().find_map(|b| b.fields.clone());
    let fields = match fields {
        Value::None => before,
        f => {
            let mut all = before.map_or(Vec::new(), |b| b.into_vec());
            for f in f.items()? {
                let f: Name = f.need_str("a field")?.into();
                if !all.contains(&f) {
                    all.push(f);
                }
            }
            Some(all.into())
        }
    };
    let reach = reach.items()?.iter().map(|r| {
        let r = r.items()?;
        let how = match r[1].need_str("reach")? {
            "staticmethod" => Reach::Static,
            "classmethod" => Reach::Class,
            _ => Reach::Property,
        };
        Ok((r[0].need_str("name")?.into(), how))
    }).collect::<Res<_>>()?;
    Ok(Value::Class(Rc::new(Class { name, base: Some(base.clone()).filter(|b| !b.is_none()), names, reach, fields, same: same.truthy()? || under.is_some_and(|b| b.same) })))
});

/// `super().name` in a method: base, self, name.
pub static SUPER: Native = Native::new("super", |vm, host, c| {
    let (base, me, name) = (c.need(0, "base")?, c.need(1, "self")?, c.need(2, "name")?.need_str("name")?);
    let Value::Class(base) = base else { return Err(type_error("super() stands in a class that stands on another")) };
    match (vm.of_class(host, me, base, name), name) {
        (Some(v), _) => v,
        // object's own: nothing to do
        (None, "__init__" | "__post_init__") => Ok(Value::Native(&NOTHING)),
        _ => Err(error("AttributeError", format!("{} has no {name}", base.name))),
    }
});
static NOTHING: Native = Native::new("__init__", |_, _, _| Ok(Value::None));

/// `yield v` and `yield from v`, into the list the function gives at its end.
pub static YIELD: Native = Native::new("yield", |_, _, c| {
    let Value::List(out) = c.need(0, "out")? else { return Err(type_error("yield fills a list")) };
    out.change().push(c.need(1, "value")?.clone());
    Ok(Value::None)
});
pub static YIELD_FROM: Native = Native::new("yield from", |vm, host, c| {
    let more = vm.items(host, c.need(1, "values")?)?;
    let Value::List(out) = c.need(0, "out")? else { return Err(type_error("yield fills a list")) };
    out.change().extend(more);
    Ok(Value::None)
});
pub static YIELDED: Native = Native::new("iter", |vm, host, c| vm.items(host, c.need(0, "of")?).map(Value::iter_of));

/// A field's default: `field(default=3)`, `field(default_factory=list)`.
pub static FIELD: Native = Native::new("field", |_, _, c| match (c.get(usize::MAX, "default_factory"), c.get(usize::MAX, "default")) {
    (Some(f), None) => Ok(method(&Value::Native(&FACTORY), f.clone())),
    (None, Some(v)) => Ok(v.clone()),
    _ => Err(type_error("field(default=...) or field(default_factory=...): a field without one needs no field()")),
});

fn replace(vm: &mut Vm, host: &mut dyn Host, c: &Call) -> Res<Value> {
    let of = c.need(0, "of")?;
    let (Some(class), Value::Record(r)) = (class_of(of), of) else { return Err(type_error(format!("replace takes an object of a @dataclass, not {}", of.said()))) };
    let Some(fields) = &class.fields else { return Err(type_error(format!("{} is no @dataclass", class.name))) };
    let mut named = c.named.to_vec();
    for f in fields {
        if !named.iter().any(|n| n.0 == *f) {
            named.push((f.clone(), r.get().named(f).cloned().unwrap_or_default()));
        }
    }
    vm.object(host, &class, &[], &named)
}

/// `dataclasses.fields(C)`: records with a `name` each.
fn fields(c: &Call) -> Res<Value> {
    let of = c.need(0, "of")?;
    let class = if let Value::Class(k) = of { Some(k.clone()) } else { class_of(of) };
    let Some(all) = class.as_ref().and_then(|k| k.fields.as_ref()) else { return Err(type_error(format!("fields of a @dataclass, not of {}", of.said()))) };
    all.iter().map(|n| {
        let mut d = Dict::default();
        d.set("name".into(), (&**n).into())?;
        Ok(sweep::record(d))
    }).collect::<Res<_>>().map(Value::tuple)
}

/// `namedtuple("P", "x y", defaults=(0,))`
fn named_tuple(c: &Call) -> Res<Value> {
    let name: Name = c.need(0, "typename")?.need_str("typename")?.into();
    let fields: Vec<Name> = match c.need(1, "field_names")? {
        Value::Str(s) => s.split([' ', ',']).filter(|s| !s.is_empty()).map(Into::into).collect(),
        v => v.items()?.iter().map(|v| v.need_str("a field").map(Into::into)).collect::<Res<_>>()?,
    };
    let mut d = Dict::default();
    let given = c.get(usize::MAX, "defaults").map_or(Ok(Vec::new()), Value::items)?;
    for (f, v) in fields.iter().rev().zip(given.into_iter().rev()) {
        d.set((&**f).into(), v)?;
    }
    Ok(Value::Class(Rc::new(Class { name, base: None, names: sweep::record(d), reach: Box::default(), fields: Some(fields.into()), same: true })))
}

/// `copy.deepcopy(v)`: everything in it anew, what is in it twice twice the same.
fn deep(v: &Value, seen: &RefCell<HashMap<*const (), Value>>) -> Res<Value> {
    let at: *const () = match v {
        Value::List(r) => Rc::as_ptr(r).cast(),
        Value::Dict(r) | Value::Set(r) | Value::Record(r) => Rc::as_ptr(r).cast(),
        Value::Array(r) => Rc::as_ptr(r).cast(),
        Value::Tuple(t) => return t.iter().map(|v| deep(v, seen)).collect::<Res<Vec<_>>>().map(Value::tuple),
        v => return Ok(v.clone()),
    };
    if let Some(v) = seen.borrow().get(&at) {
        return Ok(v.clone());
    }
    let note = |v: &Value| drop(seen.borrow_mut().insert(at, v.clone()));
    Ok(match v {
        Value::List(l) => {
            let new = Value::from(Vec::new());
            note(&new);
            let Value::List(to) = &new else { unreachable!("a list") };
            for v in l.get().iter() {
                let v = deep(v, seen)?;
                to.change().push(v);
            }
            new
        }
        Value::Dict(d) | Value::Set(d) | Value::Record(d) => {
            let empty = Dict { watch: d.get().watch.clone(), ..d.get().bare() };
            let new = match v {
                Value::Dict(_) => Value::from(empty),
                Value::Set(_) => Value::Set(Rc::new(Shared::new(empty))),
                _ => sweep::record(empty),
            };
            note(&new);
            let (Value::Dict(to) | Value::Set(to) | Value::Record(to)) = &new else { unreachable!("one of them") };
            for (k, v) in d.get().iter() {
                let v = deep(v, seen)?;
                to.change().set(k.clone(), v)?;
            }
            new
        }
        Value::Array(a) => {
            let new = a.copy().value();
            note(&new);
            new
        }
        v => v.clone(),
    })
}
fn shallow(v: &Value) -> Value {
    match v {
        Value::List(l) => l.get().clone().into(),
        Value::Dict(d) => d.get().copy().into(),
        Value::Set(d) => Value::Set(Rc::new(Shared::new(d.get().copy()))),
        Value::Record(d) => sweep::record(d.get().copy()),
        Value::Array(a) => a.copy().value(),
        v => v.clone(),
    }
}
fn as_dict(v: &Value) -> Res<Value> {
    Ok(match v {
        Value::Record(r) => {
            let mut d = Dict::default();
            for (k, v) in r.get().iter() {
                d.set(k.clone(), as_dict(v)?)?;
            }
            d.into()
        }
        Value::List(l) => l.get().iter().map(as_dict).collect::<Res<Vec<_>>>()?.into(),
        Value::Tuple(t) => Value::tuple(t.iter().map(as_dict).collect::<Res<_>>()?),
        v => v.clone(),
    })
}
fn default_dict(vm: &mut Vm, host: &mut dyn Host, c: &Call) -> Res<Value> {
    let mut d = Dict::default();
    if let Some(from) = c.get(1, "of") {
        match from {
            Value::Dict(o) => d = o.get().copy(),
            v => for p in vm.items(host, v)? {
                let [k, v] = &p.items()?[..] else { return Err(type_error("a dict is made of pairs")) };
                d.set(k.clone(), v.clone())?;
            },
        }
    }
    d.missing = c.get(0, "default_factory").filter(|v| !v.is_none()).cloned();
    Ok(d.into())
}
/// Marks a `Counter`: what is not in it counts 0, and stays out.
static COUNTS: Native = Native::new("Counter", |_, _, _| Ok(Value::Int(0)));
pub fn counts(d: &Dict) -> bool {
    matches!(&d.missing, Some(Value::Native(n)) if std::ptr::eq(*n, &COUNTS))
}
/// Adds what a Counter is given, `sign` times: numbers by their keys, or things one by one.
pub fn count(vm: &mut Vm, host: &mut dyn Host, to: &Shared<Dict>, c: &Call, sign: i64) -> Res<()> {
    let one = Value::Int(sign);
    let mut more: Vec<(Value, Value)> = Vec::new();
    match c.args.first() {
        Some(Value::Dict(d)) => more.extend(d.get().read_all().iter().cloned()),
        Some(v) if !v.is_none() => more.extend(vm.items(host, v)?.into_iter().map(|v| (v, Value::Int(1)))),
        _ => {}
    }
    more.extend(c.named.iter().map(|(k, v)| ((&**k).into(), v.clone())));
    for (k, n) in more {
        let n = ops::binary(Bin::Mul, &n, &one)?;
        let had = to.get().get(&k).cloned().unwrap_or(Value::Int(0));
        to.change().set(k, ops::binary(Bin::Add, &had, &n)?)?;
    }
    Ok(())
}
fn counter(vm: &mut Vm, host: &mut dyn Host, c: &Call) -> Res<Value> {
    let d = Rc::new(Shared::new(Dict { missing: Some(Value::Native(&COUNTS)), ..Dict::default() }));
    count(vm, host, &d, c, 1)?;
    Ok(Value::Dict(d))
}

/// `functools.partial(f, *args, **named)`
fn partial(c: &Call) -> Res<Value> {
    let f = c.args.first().ok_or_else(|| type_error("partial takes a function"))?;
    let mut named = Dict::default();
    c.named.iter().try_for_each(|(k, v)| named.set((&**k).into(), v.clone()))?;
    Ok(method(&Value::tuple(vec![f.clone(), Value::tuple(c.args[1..].to_vec()), named.into()]), Value::Native(&PARTIAL)))
}
static PARTIAL: Native = Native::new("partial", |vm, host, c| {
    let Some(Value::Tuple(t)) = c.args.first() else { return Err(type_error("partial takes a function")) };
    let args: Vec<Value> = t[1].items()?.into_iter().chain(c.args[1..].iter().cloned()).collect();
    let mut named = c.named.to_vec();
    if let Value::Dict(d) = &t[2] {
        for (k, v) in d.get().iter() {
            let k: Name = k.need_str("a name")?.into();
            if !named.iter().any(|n| n.0 == k) {
                named.push((k, v.clone()));
            }
        }
    }
    vm.call_named(host, &t[0], &args, &named)
});
fn repeat(c: &Call) -> Res<Value> {
    let Some(n) = c.get(1, "times") else { return Err(type_error("repeat(x, times): an endless one does not exist here")) };
    Ok(Value::iter_of(vec![c.need(0, "object")?.clone(); n.need_whole("times")?.max(0) as usize]))
}

fn type_of(c: &Call) -> Res<Value> {
    let v = c.need(0, "x")?;
    if let Some(k) = class_of(v) {
        return Ok(Value::Class(k));
    }
    let name = match v {
        Value::Bool(_) => "bool",
        Value::Int(_) => "int",
        Value::Float(_) => "float",
        Value::Str(_) => "str",
        Value::List(_) => "list",
        Value::Tuple(_) => "tuple",
        Value::Dict(_) => "dict",
        Value::Set(_) => "set",
        v => return Err(type_error(format!("type() of {}: isinstance asks that", v.said()))),
    };
    Ok(super::native::named(name).expect("one of the language's"))
}

fn space(c: &Call) -> Res<Value> {
    if !c.args.is_empty() {
        return Err(type_error("SimpleNamespace(a=1): its values have names"));
    }
    let mut d = Dict::default();
    c.named.iter().try_for_each(|(k, v)| d.set((&**k).into(), v.clone()))?;
    Ok(sweep::record(d))
}

pub static ALL: &[Native] = natives! {
    "replace" => replace, "dataclasses.replace" => replace,
    "asdict" => |_, _, c| as_dict(c.need(0, "of")?), "dataclasses.asdict" => |_, _, c| as_dict(c.need(0, "of")?),
    "fields" => |_, _, c| fields(c), "dataclasses.fields" => |_, _, c| fields(c),
    "vars" => |_, _, c| match c.need(0, "of")? { Value::Record(r) => Ok(r.get().plain().into()), v => Err(type_error(format!("vars of an object, not {}", v.said()))) },
    "namedtuple" => |_, _, c| named_tuple(c), "collections.namedtuple" => |_, _, c| named_tuple(c),
    "defaultdict" => default_dict, "collections.defaultdict" => default_dict,
    "deepcopy" => |_, _, c| deep(c.need(0, "x")?, &RefCell::default()), "copy.deepcopy" => |_, _, c| deep(c.need(0, "x")?, &RefCell::default()),
    "copy.copy" => |_, _, c| c.need(0, "x").map(shallow),
    "Counter" => counter, "collections.Counter" => counter,
    "partial" => |_, _, c| partial(c), "functools.partial" => |_, _, c| partial(c),
    "repeat" => |_, _, c| repeat(c), "itertools.repeat" => |_, _, c| repeat(c),
    "itertools.chain.from_iterable" => |vm, host, c| {
        let mut out = Vec::new();
        for v in vm.items(host, c.need(0, "iterable")?)? {
            out.extend(vm.items(host, &v)?);
        }
        Ok(Value::iter_of(out))
    },
    "type" => |_, _, c| type_of(c),
    "SimpleNamespace" => |_, _, c| space(c), "types.SimpleNamespace" => |_, _, c| space(c),
};
