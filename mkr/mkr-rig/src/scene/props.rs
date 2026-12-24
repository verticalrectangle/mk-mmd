//! Open-ended values: ID properties and the RNA properties no typed field holds. A bag is one shared list, so a
//! record is cloned without copying them; names are interned once a process.

use std::cell::RefCell;
use std::collections::HashSet;
use std::fmt;
use std::sync::{Arc, LazyLock, RwLock};

use serde::de::{Deserialize, Deserializer, Error, MapAccess, SeqAccess, Visitor};
use serde::ser::{Serialize, SerializeMap, Serializer};

use super::IdRef;

/// A property's name, interned: equal names are the same pointer.
#[derive(Clone, Copy)]
pub struct Key(&'static str);

impl Key {
    /// The interned `name` (kept for the life of the process: names are Blender's and the stages', a few thousand).
    pub fn new(name: &str) -> Key {
        // Each thread's own copy first: records are read on every core.
        thread_local!(static MINE: RefCell<HashSet<&'static str>> = RefCell::default());
        MINE.with_borrow_mut(|mine| {
            if let Some(&k) = mine.get(name) {
                return Key(k);
            }
            let k = Key::shared(name);
            mine.insert(k.0);
            k
        })
    }
    fn shared(name: &str) -> Key {
        static NAMES: LazyLock<RwLock<HashSet<&'static str>>> = LazyLock::new(Default::default);
        if let Some(&k) = NAMES.read().unwrap_or_else(|e| e.into_inner()).get(name) {
            return Key(k);
        }
        let mut names = NAMES.write().unwrap_or_else(|e| e.into_inner());
        if let Some(&k) = names.get(name) {
            return Key(k);
        }
        let k: &'static str = Box::leak(name.into());
        names.insert(k);
        Key(k)
    }
    pub fn as_str(&self) -> &'static str {
        self.0
    }
}
impl std::ops::Deref for Key {
    type Target = str;
    fn deref(&self) -> &str {
        self.0
    }
}
impl PartialEq for Key {
    fn eq(&self, o: &Key) -> bool {
        std::ptr::eq(self.0, o.0)
    }
}
impl Eq for Key {}
impl fmt::Debug for Key {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.0, f)
    }
}

/// One open-ended value.
#[derive(Clone, Default)]
pub enum Val {
    #[default]
    Null,
    Bool(bool),
    Int(i64),
    /// Never written as an integer. The file holds a non-finite one as `"inf"`, `"-inf"`, `"nan"`.
    Num(f64),
    Str(Arc<str>),
    List(Arc<[Val]>),
    /// A datablock.
    Id(Arc<IdRef>),
    Map(Bag),
}

/// Values by name, in the order they were written. Cloning shares the list; writing copies it when it is shared.
#[derive(Clone, Default)]
pub struct Bag(Option<Arc<Vec<(Key, Val)>>>);

impl Bag {
    pub fn new() -> Bag {
        Bag(None)
    }
    fn items(&self) -> &[(Key, Val)] {
        self.0.as_deref().map_or(&[], |v| v)
    }
    pub fn len(&self) -> usize {
        self.items().len()
    }
    pub fn is_empty(&self) -> bool {
        self.items().is_empty()
    }
    pub fn get(&self, key: &str) -> Option<&Val> {
        self.items().iter().find(|(k, _)| k.0 == key).map(|(_, v)| v)
    }
    pub fn contains_key(&self, key: &str) -> bool {
        self.get(key).is_some()
    }
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = (&Key, &Val)> + ExactSizeIterator {
        self.items().iter().map(|(k, v)| (k, v))
    }
    pub fn keys(&self) -> impl Iterator<Item = &Key> {
        self.items().iter().map(|(k, _)| k)
    }
    /// The list to write to (this bag's own from then on).
    fn own(&mut self) -> &mut Vec<(Key, Val)> {
        Arc::make_mut(self.0.get_or_insert_default())
    }
    /// Sets `key`, in its place when it is there; the value it had.
    pub fn insert(&mut self, key: &str, v: Val) -> Option<Val> {
        match self.items().iter().position(|(k, _)| k.0 == key) {
            Some(i) => Some(std::mem::replace(&mut self.own()[i].1, v)),
            None => {
                self.own().push((Key::new(key), v));
                None
            }
        }
    }
    /// [`Bag::insert`] of anything a value is made from.
    pub fn set(&mut self, key: &str, v: impl Into<Val>) {
        self.insert(key, v.into());
    }
    pub fn get_mut(&mut self, key: &str) -> Option<&mut Val> {
        let i = self.items().iter().position(|(k, _)| k.0 == key)?;
        Some(&mut self.own()[i].1)
    }
    pub fn remove(&mut self, key: &str) -> Option<Val> {
        let i = self.items().iter().position(|(k, _)| k.0 == key)?;
        Some(self.own().remove(i).1)
    }
    /// Whether [`Bag::refer`] would change it.
    pub fn refers(&self, f: &dyn Fn(&IdRef) -> Refer) -> bool {
        self.items().iter().any(|(_, v)| v.refers(f))
    }
    /// Every datablock named in it, nested ones too, changed as `f` says; copied only when one changes.
    pub fn refer(&mut self, f: &dyn Fn(&IdRef) -> Refer) {
        for i in 0..self.len() {
            if self.items()[i].1.refers(f) {
                self.own()[i].1.refer(f);
            }
        }
    }
    /// Every datablock named in it, nested ones too.
    pub fn each_ref<'a>(&'a self, f: &mut dyn FnMut(&'a IdRef)) {
        self.items().iter().for_each(|(_, v)| v.each_ref(f));
    }
}

/// What becomes of a reference to a datablock.
#[derive(Debug, Clone, PartialEq)]
pub enum Refer {
    Keep,
    Name(String),
    /// It is gone: the value is empty.
    Clear,
}

impl PartialEq for Bag {
    /// The same values by name, in any order.
    fn eq(&self, o: &Bag) -> bool {
        match (&self.0, &o.0) {
            (Some(a), Some(b)) if Arc::ptr_eq(a, b) => true,
            _ => {
                let (a, b) = (self.items(), o.items());
                a.len() == b.len()
                    && a.iter().zip(b).enumerate().all(|(i, ((k, v), (l, w)))| {
                        if k == l { v == w } else { b.iter().find(|x| x.0 == a[i].0).is_some_and(|x| x.1 == *v) }
                    })
            }
        }
    }
}

impl<'a> FromIterator<(&'a str, Val)> for Bag {
    fn from_iter<I: IntoIterator<Item = (&'a str, Val)>>(it: I) -> Bag {
        let v: Vec<_> = it.into_iter().map(|(k, v)| (Key::new(k), v)).collect();
        Bag((!v.is_empty()).then(|| Arc::new(v)))
    }
}
impl fmt::Debug for Bag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

impl Val {
    pub fn is_null(&self) -> bool {
        matches!(self, Val::Null)
    }
    pub fn as_bool(&self) -> Option<bool> {
        if let Val::Bool(b) = self { Some(*b) } else { None }
    }
    pub fn as_i64(&self) -> Option<i64> {
        if let Val::Int(i) = self { Some(*i) } else { None }
    }
    pub fn as_u64(&self) -> Option<u64> {
        self.as_i64().and_then(|i| i.try_into().ok())
    }
    /// A number (an integer too; not a boolean).
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Val::Int(i) => Some(*i as f64),
            Val::Num(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Val::Str(s) = self { Some(s) } else { None }
    }
    pub fn as_array(&self) -> Option<&[Val]> {
        if let Val::List(a) = self { Some(a) } else { None }
    }
    pub fn as_map(&self) -> Option<&Bag> {
        if let Val::Map(m) = self { Some(m) } else { None }
    }
    /// The datablock it is.
    pub fn as_id(&self) -> Option<&IdRef> {
        if let Val::Id(i) = self { Some(i) } else { None }
    }
    /// A nested value by name.
    pub fn get(&self, key: &str) -> Option<&Val> {
        self.as_map()?.get(key)
    }
    /// The value as JSON (the file's form).
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(self).expect("a value is JSON")
    }
    fn refers(&self, f: &dyn Fn(&IdRef) -> Refer) -> bool {
        match self {
            Val::Id(i) => f(i) != Refer::Keep,
            Val::List(a) => a.iter().any(|v| v.refers(f)),
            Val::Map(m) => m.refers(f),
            _ => false,
        }
    }
    fn refer(&mut self, f: &dyn Fn(&IdRef) -> Refer) {
        match self {
            Val::Id(i) => match f(i) {
                Refer::Keep => {}
                Refer::Name(n) => Arc::make_mut(i).name = n,
                Refer::Clear => *self = Val::Null,
            },
            Val::List(a) => Arc::make_mut(a).iter_mut().for_each(|x| x.refer(f)),
            Val::Map(m) => m.refer(f),
            _ => {}
        }
    }
    fn each_ref<'a>(&'a self, f: &mut dyn FnMut(&'a IdRef)) {
        match self {
            Val::Id(i) => f(i),
            Val::List(a) => a.iter().for_each(|v| v.each_ref(f)),
            Val::Map(m) => m.each_ref(f),
            _ => {}
        }
    }
}

impl PartialEq for Val {
    fn eq(&self, o: &Val) -> bool {
        match (self, o) {
            (Val::Null, Val::Null) => true,
            (Val::Bool(a), Val::Bool(b)) => a == b,
            (Val::Int(a), Val::Int(b)) => a == b,
            (Val::Num(a), Val::Num(b)) => a == b || (a.is_nan() && b.is_nan()),
            (Val::Str(a), Val::Str(b)) => a == b,
            (Val::List(a), Val::List(b)) => Arc::ptr_eq(a, b) || a == b,
            (Val::Id(a), Val::Id(b)) => a == b,
            (Val::Map(a), Val::Map(b)) => a == b,
            _ => false,
        }
    }
}
impl fmt::Display for Val {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&serde_json::to_string(self).map_err(|_| fmt::Error)?)
    }
}
impl fmt::Debug for Val {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

macro_rules! from {
    ($($t:ty => |$v:ident| $e:expr),* $(,)?) => { $(impl From<$t> for Val { fn from($v: $t) -> Val { $e } })* };
}
from!(
    bool => |v| Val::Bool(v),
    i32 => |v| Val::Int(v as i64),
    i64 => |v| Val::Int(v),
    usize => |v| Val::Int(v as i64),
    f64 => |v| Val::Num(v),
    f32 => |v| Val::Num(v as f64),
    &str => |v| Val::Str(v.into()),
    String => |v| Val::Str(v.into()),
    IdRef => |v| Val::Id(Arc::new(v)),
    Bag => |v| Val::Map(v),
    Vec<Val> => |v| Val::List(v.into()),
    &[f64] => |v| Val::List(v.iter().map(|&x| Val::Num(x)).collect()),
    &[f32] => |v| Val::List(v.iter().map(|&x| Val::Num(x as f64)).collect()),
);
impl<const N: usize> From<[f64; N]> for Val {
    fn from(v: [f64; N]) -> Val {
        v[..].into()
    }
}
impl<const N: usize> From<[f32; N]> for Val {
    fn from(v: [f32; N]) -> Val {
        v[..].into()
    }
}
impl From<&serde_json::Value> for Val {
    fn from(v: &serde_json::Value) -> Val {
        Val::deserialize(v).unwrap_or_default()
    }
}
impl From<serde_json::Value> for Val {
    fn from(v: serde_json::Value) -> Val {
        (&v).into()
    }
}

impl Serialize for Bag {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut m = s.serialize_map(Some(self.len()))?;
        for (k, v) in self.items() {
            m.serialize_entry(k.0, v)?;
        }
        m.end()
    }
}
/// A float in the file's form.
pub fn float<S: Serializer>(v: &f64, s: S) -> Result<S::Ok, S::Error> {
    match v {
        v if v.is_finite() => s.serialize_f64(*v),
        v if v.is_nan() => s.serialize_str("nan"),
        v if *v > 0.0 => s.serialize_str("inf"),
        _ => s.serialize_str("-inf"),
    }
}
impl Serialize for Val {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Val::Null => s.serialize_unit(),
            Val::Bool(b) => s.serialize_bool(*b),
            Val::Int(i) => s.serialize_i64(*i),
            Val::Num(v) => float(v, s),
            Val::Str(v) => s.serialize_str(v),
            Val::List(a) => s.collect_seq(a.iter()),
            Val::Id(i) => i.serialize(s),
            Val::Map(m) => m.serialize(s),
        }
    }
}

struct Vis;
impl<'de> Visitor<'de> for Vis {
    type Value = Val;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a value")
    }
    fn visit_unit<E>(self) -> Result<Val, E> {
        Ok(Val::Null)
    }
    fn visit_bool<E>(self, v: bool) -> Result<Val, E> {
        Ok(Val::Bool(v))
    }
    fn visit_i64<E>(self, v: i64) -> Result<Val, E> {
        Ok(Val::Int(v))
    }
    fn visit_u64<E: Error>(self, v: u64) -> Result<Val, E> {
        i64::try_from(v).map(Val::Int).map_err(|_| E::custom(format!("integer {v} does not fit 64 bits")))
    }
    fn visit_f64<E>(self, v: f64) -> Result<Val, E> {
        Ok(Val::Num(v))
    }
    fn visit_str<E>(self, v: &str) -> Result<Val, E> {
        Ok(match v {
            "inf" => Val::Num(f64::INFINITY),
            "-inf" => Val::Num(f64::NEG_INFINITY),
            "nan" => Val::Num(f64::NAN),
            _ => Val::Str(v.into()),
        })
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<Val, A::Error> {
        let mut v = Vec::with_capacity(a.size_hint().unwrap_or(4));
        while let Some(x) = a.next_element::<Val>()? {
            v.push(x);
        }
        Ok(Val::List(v.into()))
    }
    fn visit_map<A: MapAccess<'de>>(self, a: A) -> Result<Val, A::Error> {
        let b = bag(a)?;
        // A datablock: `id_type` and `name`, nothing else but a library.
        let s = |k: &str| b.get(k).and_then(Val::as_str).map(String::from);
        if let (Some(id_type), Some(name)) = (s("id_type"), s("name"))
            && b.len() == 2 + b.contains_key("library") as usize
        {
            return Ok(Val::Id(Arc::new(IdRef { id_type, name, library: s("library") })));
        }
        Ok(Val::Map(b))
    }
}
fn bag<'de, A: MapAccess<'de>>(mut a: A) -> Result<Bag, A::Error> {
    let mut v: Vec<(Key, Val)> = Vec::with_capacity(a.size_hint().unwrap_or(8));
    while let Some(k) = a.next_key::<Key>()? {
        v.push((k, a.next_value()?));
    }
    v.shrink_to_fit();
    Ok(Bag((!v.is_empty()).then(|| Arc::new(v))))
}
impl<'de> Deserialize<'de> for Key {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Key, D::Error> {
        struct K;
        impl Visitor<'_> for K {
            type Value = Key;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a name")
            }
            fn visit_str<E>(self, v: &str) -> Result<Key, E> {
                Ok(Key::new(v))
            }
        }
        d.deserialize_str(K)
    }
}
impl<'de> Deserialize<'de> for Val {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Val, D::Error> {
        d.deserialize_any(Vis)
    }
}
impl<'de> Deserialize<'de> for Bag {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Bag, D::Error> {
        struct B;
        impl<'de> Visitor<'de> for B {
            type Value = Bag;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("values by name")
            }
            fn visit_map<A: MapAccess<'de>>(self, a: A) -> Result<Bag, A::Error> {
                bag(a)
            }
        }
        d.deserialize_map(B)
    }
}

/// A value against its JSON form.
impl PartialEq<serde_json::Value> for Val {
    fn eq(&self, o: &serde_json::Value) -> bool {
        *self == Val::from(o)
    }
}
