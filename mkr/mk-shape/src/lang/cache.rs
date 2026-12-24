//! `@cached`: what a function gave for the same arguments, for as long as all it read is what it was.
//!
//! What it gave belongs to all who asked: it is not to be changed. A function that asks the host for anything (a form, a
//! paint) runs every time, for what that did belongs to the statement that ran; plain answers ([`Host::answers`]) aside.

use std::cell::RefCell;
use std::rc::{Rc, Weak};

use super::ast::Name;
use super::dict::{Dict, hashable};
use super::engine::Globals;
use super::error::Res;
use super::host::Host;
use super::value::Value;
use super::vm::Vm;

/// So many results before all are dropped.
const MOST: usize = 4096;

/// The names and constants a call read, of whatever files.
#[derive(Default, Clone, Debug)]
pub struct Hangs {
    reads: Vec<(Weak<Globals>, u32, u64)>,
    constants: Vec<(Name, Value)>,
}
impl Hangs {
    pub fn read(&mut self, globals: &Rc<Globals>, slot: u32) {
        if !self.reads.iter().any(|r| r.1 == slot && std::ptr::eq(r.0.as_ptr(), Rc::as_ptr(globals))) {
            self.reads.push((Rc::downgrade(globals), slot, globals.version(slot)));
        }
    }
    pub fn constant(&mut self, name: &Name, v: &Value) {
        if !self.constants.iter().any(|c| c.0 == *name) {
            self.constants.push((name.clone(), v.clone()));
        }
    }
    fn stands(&self, host: &mut dyn Host) -> bool {
        self.reads.iter().all(|(g, slot, version)| g.upgrade().is_some_and(|g| g.version(*slot) == *version))
            && self.constants.iter().all(|(n, v)| host.constant(n).is_some_and(|w| w.equals(v)))
    }
}

#[derive(Default, Debug)]
pub struct Cache {
    /// Arguments -> which of `gave`.
    at: Dict,
    gave: Vec<(Value, Hangs)>,
}
impl Cache {
    /// What the function gave without arguments.
    pub fn alone(&self) -> Option<Value> {
        let i = self.at.get(&Value::tuple(vec![Value::Int(0)]))?.whole()?;
        Some(self.gave[i as usize].0.clone())
    }
    pub fn values(&self) -> impl Iterator<Item = &Value> {
        self.gave.iter().map(|g| &g.0).chain(self.at.keys())
    }
}

/// Whether a thing of the host's is in it.
pub fn holds_things(v: &Value) -> bool {
    match v {
        Value::Host(_) => true,
        Value::Tuple(v) => v.iter().any(holds_things),
        Value::List(v) => v.get().iter().any(holds_things),
        Value::Dict(d) | Value::Record(d) => d.get().values().any(holds_things),
        _ => false,
    }
}

impl Vm {
    pub(super) fn kept_or(
        &mut self, host: &mut dyn Host, cache: &RefCell<Cache>, args: &[Value], named: &[(Name, Value)], run: impl FnOnce(&mut Vm, &mut dyn Host) -> Res<Value>,
    ) -> Res<Value> {
        let key = Value::tuple(args.iter().cloned().chain(named.iter().flat_map(|(n, v)| [(&**n).into(), v.clone()])).chain([args.len().into()]).collect());
        if hashable(&key).is_err() {
            return run(self, host);
        }
        let known = {
            let c = cache.borrow();
            c.at.get(&key).and_then(Value::whole).map(|i| c.gave[i as usize].clone())
        };
        if let Some((v, hangs)) = known {
            if hangs.stands(host) {
                self.hang(&hangs);
                return Ok(v);
            }
        }
        let (around, asked) = (self.watched.replace(Hangs::default()), self.asked);
        let r = run(self, host);
        let hangs = std::mem::replace(&mut self.watched, around).expect("put there above");
        if let Some(w) = &mut self.watched {
            w.add(&hangs);
        }
        let v = r?;
        if self.asked == asked {
            let mut c = cache.borrow_mut();
            if c.gave.len() >= MOST {
                *c = Cache::default();
            }
            let i = c.gave.len();
            c.at.set(key, i.into())?;
            c.gave.push((v.clone(), hangs));
        }
        Ok(v)
    }
    /// What a `@cached` function without arguments gave, where that stands and hangs on nothing of the host's.
    pub(super) fn kept_alone(&mut self, cache: &RefCell<Cache>) -> Option<Value> {
        let (v, hangs) = {
            let c = cache.borrow();
            let i = c.at.get(&Value::tuple(vec![Value::Int(0)]))?.whole()?;
            c.gave[i as usize].clone()
        };
        let stands = hangs.constants.is_empty() && hangs.reads.iter().all(|(g, slot, version)| g.upgrade().is_some_and(|g| g.version(*slot) == *version));
        stands.then(|| {
            self.hang(&hangs);
            v
        })
    }
    /// The running statement hangs on what a kept result hung on.
    fn hang(&mut self, h: &Hangs) {
        for (g, slot, _) in &h.reads {
            if std::ptr::eq(g.as_ptr(), Rc::as_ptr(&self.shelf.home)) {
                if let (_, Some(version)) = self.shelf.home.read(*slot, self.step) {
                    self.noted.reads.push((*slot, version));
                }
            }
        }
        for (n, v) in &h.constants {
            if !self.noted.constants.iter().any(|c| c.0 == *n) {
                self.noted.constants.push((n.clone(), v.clone()));
            }
        }
        if let Some(w) = &mut self.watched {
            w.add(h);
        }
    }
}
impl Hangs {
    fn add(&mut self, o: &Hangs) {
        for r in &o.reads {
            if !self.reads.iter().any(|s| s.1 == r.1 && s.0.ptr_eq(&r.0)) {
                self.reads.push(r.clone());
            }
        }
        o.constants.iter().for_each(|(n, v)| self.constant(n, v));
    }
}
