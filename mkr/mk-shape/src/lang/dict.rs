//! A dict that keeps the order things came in, as Python's. Small ones are searched, large ones hashed.

use std::cell::Cell;
use std::rc::Rc;

use super::classes::Class;
use super::error::{Res, type_error};
use super::value::Value;

/// From this many entries on the keys are hashed.
const HASHED: usize = 9;

#[derive(Debug, Default)]
pub struct Dict {
    pub(super) entries: Vec<(Value, Value)>,
    pub(super) index: Option<Box<Index>>,
    /// Of an object: its class.
    pub(super) of: Option<Rc<Class>>,
    /// Of a `defaultdict`: what makes the value of a key that is not there.
    pub missing: Option<Value>,
    /// Who is told what is read of it. A copy has none; a deep copy keeps it.
    pub watch: Option<Rc<dyn Watch>>,
}

/// Told what a file reads of a dict: a program can warn of keys no one asks for, and knows what a result hangs on.
///
/// `d[k]`, `get`, `in`, `setdefault` and `pop` tell the key, found or not, before they answer; whatever goes through all of it
/// (`for`, `keys`, `values`, `items`, `list(d)`, a copy, `{**d}`, `f(**d)`, `update(d)`, `a | d`) tells so once. Its length, its truth,
/// `==` and printing tell nothing, and so do [`Dict::iter`], [`Dict::named`] and [`Dict::entries`]: they are the program's own.
pub trait Watch: std::any::Any + std::fmt::Debug {
    fn key(&self, k: &Value);
    fn all(&self);
}

/// Where the keys of a large dict are: the entries' numbers by their hashes, each at the first free place from its own on.
#[derive(Clone, Debug)]
pub(super) struct Index {
    /// A power of two of them, at most half in use.
    places: Vec<u32>,
    /// By entry.
    hashes: Vec<u64>,
}
const FREE: u32 = u32::MAX;
impl Index {
    fn of(hashes: Vec<u64>) -> Index {
        let mut i = Index { places: vec![FREE; (4 * hashes.len()).next_power_of_two()], hashes };
        (0..i.hashes.len()).for_each(|e| i.put(e));
        i
    }
    fn put(&mut self, entry: usize) {
        let most = self.places.len() - 1;
        let mut at = self.hashes[entry] as usize & most;
        while self.places[at] != FREE {
            at = (at + 1) & most;
        }
        self.places[at] = entry as u32;
    }
    fn push(&mut self, hash: u64) {
        self.hashes.push(hash);
        if 2 * self.hashes.len() > self.places.len() {
            *self = Index::of(std::mem::take(&mut self.hashes));
        } else {
            self.put(self.hashes.len() - 1);
        }
    }
    #[inline]
    fn find(&self, hash: u64, is: impl Fn(usize) -> bool) -> Option<usize> {
        let most = self.places.len() - 1;
        let mut at = hash as usize & most;
        while self.places[at] != FREE {
            let e = self.places[at] as usize;
            if self.hashes[e] == hash && is(e) {
                return Some(e);
            }
            at = (at + 1) & most;
        }
        None
    }
}

/// A quick mix; a shape file has no one to fear who picks its keys.
#[derive(Default)]
struct Mix(u64);
impl Mix {
    #[inline]
    fn word(&mut self, w: u64) {
        // both halves of the product: a float's low bits are mostly zero, and so are those of its product
        let r = (self.0.rotate_left(5) ^ w) as u128 * 0x9e37_79b9_7f4a_7c15_u128;
        self.0 = r as u64 ^ (r >> 64) as u64;
    }
    fn text(&mut self, s: &str) {
        let (lots, rest) = s.as_bytes().as_chunks::<8>();
        lots.iter().for_each(|b| self.word(u64::from_le_bytes(*b)));
        self.word(rest.iter().fold(rest.len() as u64, |a, b| a << 8 | *b as u64));
    }
    fn done(self) -> u64 {
        self.0
    }
}

thread_local! {
    /// Where a name of the source was found last, by its address: the next record or dict asked for it mostly has it there.
    static SEEN: [Cell<u32>; 512] = const { [const { Cell::new(0) }; 512] };
}

pub fn hashable(v: &Value) -> Res<()> {
    match v {
        Value::Tuple(t) => t.iter().try_for_each(hashable),
        Value::Record(r) if r.get().of.is_some() => Ok(()),
        Value::List(_) | Value::Dict(_) | Value::Set(_) | Value::Record(_) | Value::Array(_) | Value::Slice(_) => {
            Err(type_error(format!("a {} cannot be a key: it can change (use a tuple)", v.type_name())))
        }
        _ => Ok(()),
    }
}

fn feed(v: &Value, h: &mut Mix) {
    match v {
        Value::Str(s) => h.text(s),
        Value::Tuple(t) => {
            h.word(t.len() as u64);
            t.iter().for_each(|v| feed(v, h));
        }
        Value::Host(x) => h.word(x.id),
        Value::Record(r) if let Some(c) = r.get().class() => {
            if c.same {
                c.fields.iter().flatten().filter_map(|f| r.get().named(f).cloned()).for_each(|v| feed(&v, h));
            } else {
                h.word(Rc::as_ptr(r).addr() as u64);
            }
        }
        // equal numbers are one key whatever their type
        v => h.word(v.number().map_or(2, |x| (x + 0.0).to_bits())),
    }
}

impl Dict {
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn of_class(c: Rc<Class>) -> Dict {
        Dict { of: Some(c), ..Dict::default() }
    }
    pub fn class(&self) -> Option<&Rc<Class>> {
        self.of.as_ref()
    }
    /// An empty one of its class.
    pub fn bare(&self) -> Dict {
        Dict { of: self.of.clone(), missing: self.missing.clone(), ..Dict::default() }
    }
    /// What is in it, as a dict of no class.
    pub fn plain(&self) -> Dict {
        Dict { of: None, missing: None, ..self.copy() }
    }
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &(Value, Value)> + DoubleEndedIterator {
        self.entries.iter()
    }
    pub fn keys(&self) -> impl ExactSizeIterator<Item = &Value> {
        self.entries.iter().map(|e| &e.0)
    }
    pub fn values(&self) -> impl ExactSizeIterator<Item = &Value> {
        self.entries.iter().map(|e| &e.1)
    }

    fn hash(k: &Value) -> u64 {
        let mut h = Mix::default();
        feed(k, &mut h);
        h.done()
    }
    #[inline]
    fn place(&self, k: &Value) -> Option<usize> {
        if let Value::Str(s) = k {
            return self.named_at(s);
        }
        match &self.index {
            Some(i) => i.find(Dict::hash(k), |e| self.entries[e].0.equals(k)),
            None => self.entries.iter().position(|e| e.0.equals(k)),
        }
    }
    #[inline]
    fn named_at(&self, k: &str) -> Option<usize> {
        let is = |e: &(Value, Value)| matches!(&e.0, Value::Str(s) if ***s == *k);
        SEEN.with(|seen| {
            let seen = &seen[k.as_ptr().addr() >> 4 & 511];
            let at = seen.get() as usize;
            if self.entries.get(at).is_some_and(is) {
                return Some(at);
            }
            let at = match &self.index {
                Some(i) => {
                    let mut h = Mix::default();
                    h.text(k);
                    i.find(h.done(), |e| is(&self.entries[e]))
                }
                None => self.entries.iter().position(is),
            }?;
            seen.set(at as u32);
            Some(at)
        })
    }
    #[inline]
    pub fn get(&self, k: &Value) -> Option<&Value> {
        self.asked(k);
        self.quiet(k)
    }
    #[inline]
    fn asked(&self, k: &Value) {
        if let Some(w) = &self.watch {
            w.key(k);
        }
    }
    /// All of it is about to be read.
    #[inline]
    pub fn read_all(&self) -> &Dict {
        if let Some(w) = &self.watch {
            w.all();
        }
        self
    }
    /// What is in it, in order; no one is told.
    pub fn entries(&self) -> &[(Value, Value)] {
        &self.entries
    }
    /// [`Dict::get`], and no one is told.
    #[inline]
    pub fn quiet(&self, k: &Value) -> Option<&Value> {
        self.place(k).map(|i| &self.entries[i].1)
    }
    /// The entry of a text.
    #[inline]
    pub fn named(&self, k: &str) -> Option<&Value> {
        self.named_at(k).map(|i| &self.entries[i].1)
    }
    pub fn has(&self, k: &Value) -> bool {
        self.asked(k);
        self.place(k).is_some()
    }
    /// A key that can change is an error.
    pub fn set(&mut self, k: Value, v: Value) -> Res<()> {
        if let Some(i) = self.place(&k) {
            self.entries[i].1 = v;
            return Ok(());
        }
        hashable(&k)?;
        if let Some(i) = &mut self.index {
            i.push(Dict::hash(&k));
        }
        self.entries.push((k, v));
        if self.index.is_none() && self.entries.len() >= HASHED {
            self.reindex();
        }
        Ok(())
    }
    fn reindex(&mut self) {
        self.index = (self.entries.len() >= HASHED).then(|| Box::new(Index::of(self.entries.iter().map(|e| Dict::hash(&e.0)).collect())));
    }
    pub fn take(&mut self, k: &Value) -> Option<Value> {
        self.asked(k);
        let i = self.place(k)?;
        let v = self.entries.remove(i).1;
        self.reindex();
        Some(v)
    }
    pub fn take_last(&mut self) -> Option<(Value, Value)> {
        self.read_all();
        let e = self.entries.pop();
        self.reindex();
        e
    }
    pub fn clear(&mut self) {
        *self = Dict { watch: self.watch.take(), ..self.bare() };
    }
    pub fn copy(&self) -> Dict {
        self.read_all();
        Dict { entries: self.entries.clone(), index: self.index.clone(), ..self.bare() }
    }
}
