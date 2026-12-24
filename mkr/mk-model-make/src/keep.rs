//! What a part tells the ones after it (`Part.info`) as bytes, for the part cache: numbers, texts, lists, dicts, arrays and
//! objects of the files' own classes. A value named twice is kept once.

use mk_shape::lang::array::{Array, Kind};
use mk_shape::lang::classes::Class;
use mk_shape::lang::dict::Dict;
use mk_shape::lang::value::Shared;
use mk_shape::lang::Value;
use std::collections::HashMap;
use std::rc::Rc;

/// Goes with every change of what is written here.
const VERSION: u8 = 1;

#[derive(Default)]
struct Out {
    to: Vec<u8>,
    /// Lists, dicts, objects and arrays written already, by where they are, and their numbers.
    seen: HashMap<*const u8, u32>,
}

impl Out {
    fn n(&mut self, n: usize) {
        self.to.extend((n as u32).to_le_bytes());
    }

    fn text(&mut self, s: &str) {
        self.n(s.len());
        self.to.extend(s.as_bytes());
    }

    fn all<'a>(&mut self, tag: u8, v: impl ExactSizeIterator<Item = &'a Value>) -> Option<()> {
        self.to.push(tag);
        self.n(v.len());
        v.into_iter().try_for_each(|v| self.value(v))
    }

    fn pairs(&mut self, d: &Dict) -> Option<()> {
        self.n(d.len());
        d.iter().try_for_each(|(k, v)| {
            self.value(k)?;
            self.value(v)
        })
    }

    /// None for what does not go into a file: a function, a thing of the host.
    fn value(&mut self, v: &Value) -> Option<()> {
        let at = match v {
            Value::List(r) => Some(Rc::as_ptr(r).cast()),
            Value::Dict(r) | Value::Set(r) | Value::Record(r) => Some(Rc::as_ptr(r).cast()),
            Value::Array(r) => Some(Rc::as_ptr(r).cast()),
            _ => None,
        };
        if let Some(at) = at {
            if let Some(&i) = self.seen.get(&at) {
                self.to.push(b'=');
                self.n(i as usize);
                return Some(());
            }
            self.seen.insert(at, self.seen.len() as u32);
        }
        match v {
            Value::None => self.to.push(b'N'),
            Value::Bool(b) => self.to.extend([b'B', *b as u8]),
            Value::Int(v) => {
                self.to.push(b'I');
                self.to.extend(v.to_le_bytes());
            }
            Value::Float(v) => {
                self.to.push(b'F');
                self.to.extend(v.to_le_bytes());
            }
            Value::Str(s) => {
                self.to.push(b'S');
                self.text(s);
            }
            Value::Tuple(t) => self.all(b'T', t.iter())?,
            Value::List(l) => self.all(b'L', l.get().iter())?,
            Value::Set(s) => self.all(b'E', s.get().keys())?,
            Value::Dict(d) => {
                if d.get().missing.is_some() {
                    return None;
                }
                self.to.push(b'D');
                self.pairs(&d.get())?;
            }
            Value::Record(d) => {
                let d = d.get();
                self.to.push(b'O');
                self.text(&d.class()?.name);
                self.pairs(&d)?;
            }
            Value::Array(a) => {
                self.to.push(b'A');
                self.n(a.rank());
                a.shape().iter().for_each(|n| self.n(*n));
                match a.kind() {
                    Kind::Float => {
                        self.to.push(b'f');
                        self.to.extend(a.to_floats().iter().flat_map(|v| v.to_le_bytes()));
                    }
                    Kind::Int => {
                        self.to.push(b'i');
                        self.to.extend(a.to_ints().iter().flat_map(|v| v.to_le_bytes()));
                    }
                    Kind::Bool => {
                        self.to.push(b'b');
                        self.to.extend(a.to_bools().iter().map(|v| *v as u8));
                    }
                }
            }
            _ => return None,
        }
        Some(())
    }
}

/// None where something in it does not go into a file.
pub fn write(v: &Value) -> Option<Vec<u8>> {
    let mut out = Out { to: vec![VERSION], ..Default::default() };
    out.value(v)?;
    Some(out.to)
}

struct In<'a> {
    from: &'a [u8],
    seen: Vec<Option<Value>>,
    classes: &'a [Rc<Class>],
}

impl In<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        let (head, rest) = self.from.split_at_checked(n)?;
        self.from = rest;
        Some(head)
    }

    fn n(&mut self) -> Option<usize> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?) as usize)
    }

    fn eight(&mut self) -> Option<[u8; 8]> {
        self.take(8)?.try_into().ok()
    }

    fn text(&mut self) -> Option<String> {
        let n = self.n()?;
        Some(std::str::from_utf8(self.take(n)?).ok()?.to_owned())
    }

    fn all(&mut self) -> Option<Vec<Value>> {
        (0..self.n()?).map(|_| self.value()).collect()
    }

    fn pairs(&mut self, mut d: Dict) -> Option<Dict> {
        for _ in 0..self.n()? {
            let k = self.value()?;
            d.set(k, self.value()?).ok()?;
        }
        Some(d)
    }

    fn value(&mut self) -> Option<Value> {
        let tag = self.take(1)?[0];
        let mine = self.seen.len();
        if b"LDEOA".contains(&tag) {
            self.seen.push(None);
        }
        let v: Value = match tag {
            b'N' => Value::None,
            b'B' => Value::Bool(self.take(1)?[0] != 0),
            b'I' => Value::Int(i64::from_le_bytes(self.eight()?)),
            b'F' => Value::Float(f64::from_le_bytes(self.eight()?)),
            b'S' => self.text()?.as_str().into(),
            b'T' => Value::tuple(self.all()?),
            b'L' => self.all()?.into(),
            b'E' => {
                let mut d = Dict::default();
                self.all()?.into_iter().try_for_each(|k| d.set(k, Value::None)).ok()?;
                Value::Set(Rc::new(Shared::new(d)))
            }
            b'D' => self.pairs(Dict::default())?.into(),
            b'O' => {
                let name = self.text()?;
                let class = self.classes.iter().find(|c| *c.name == *name)?.clone();
                Value::Record(Rc::new(Shared::new(self.pairs(Dict::of_class(class))?)))
            }
            b'A' => {
                let rank = self.n()?;
                let shape: Vec<usize> = (0..rank).map(|_| self.n()).collect::<Option<_>>()?;
                let n = shape.iter().try_fold(1usize, |n, s| n.checked_mul(*s))?;
                match self.take(1)?[0] {
                    b'b' => Array::from(self.take(n)?.iter().map(|b| *b != 0).collect::<Vec<bool>>(), &shape).value(),
                    k => {
                        let v = self.take(n.checked_mul(8)?)?.as_chunks::<8>().0;
                        if k == b'i' {
                            Array::ints(v.iter().map(|b| i64::from_le_bytes(*b)).collect(), &shape).value()
                        } else {
                            Array::floats(v.iter().map(|b| f64::from_le_bytes(*b)).collect(), &shape).value()
                        }
                    }
                }
            }
            b'=' => {
                let i = self.n()?;
                return self.seen.get(i)?.clone();
            }
            _ => return None,
        };
        if let Some(s) = self.seen.get_mut(mine) {
            *s = Some(v.clone());
        }
        Some(v)
    }
}

/// What [`write`] kept; `classes` are those its objects may be of. None for what it did not write.
pub fn read(from: &[u8], classes: &[Rc<Class>]) -> Option<Value> {
    let mut r = In { from, seen: Vec::new(), classes };
    (r.take(1)?[0] == VERSION).then(|| r.value()).flatten()
}
