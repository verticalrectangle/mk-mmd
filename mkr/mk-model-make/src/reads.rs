//! What the parts read of the spec: a part made before is given back while that is unchanged, and the author's keys that no
//! part read are named.

use mk_model_core::reads::Reads;
use mk_model_core::spec::{Source, Spec};
use mk_shape::lang::dict::Watch;
use mk_shape::lang::{Call, Dict, Res, Value};
use std::any::Any;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use toml::Table;

type Path = Vec<String>;
/// What the part being made has read so far.
pub type Noted = Rc<RefCell<Reads>>;

/// The watcher of one table of the spec, or of a table merged from some.
#[derive(Debug)]
struct Watched {
    reads: Noted,
    /// Where in the spec each value comes from; a maker's own defaults come from nowhere.
    paths: HashMap<String, Path>,
    /// The spec's tables it stands for, the one that wins first.
    of: Vec<Path>,
}

impl Watch for Watched {
    fn key(&self, k: &Value) {
        let Some(k) = k.str() else { return };
        let from = self.paths.get(k);
        let mut reads = self.reads.borrow_mut();
        if let Some(p) = from {
            reads.seen.insert(p.clone());
        }
        // the tables above the one that set it (all: none set it)
        for t in &self.of {
            let p = under(t, k);
            if Some(&p) == from {
                break;
            }
            reads.missed.insert(p);
        }
    }

    fn all(&self) {
        let mut reads = self.reads.borrow_mut();
        reads.seen.extend(self.paths.values().cloned());
        reads.listed.extend(self.of.iter().cloned());
    }
}

fn under(table: &[String], key: &str) -> Path {
    table.iter().cloned().chain([key.to_owned()]).collect()
}

/// The spec's tables as the parts see them, every read noted.
pub fn watched(t: &Table, reads: &Noted) -> Value {
    fn fill(t: &Table, at: Path, reads: &Noted) -> Value {
        let mut d = Dict::default();
        let mut paths = HashMap::new();
        for (k, v) in t {
            let p = under(&at, k);
            let v = match v {
                toml::Value::Table(t) => fill(t, p.clone(), reads),
                v => crate::value::toml(v),
            };
            d.set(k.as_str().into(), v).expect("a text is a key");
            paths.insert(k.clone(), p);
        }
        d.watch = Some(Rc::new(Watched { reads: reads.clone(), paths, of: vec![at] }));
        d.into()
    }
    fill(t, Vec::new(), reads)
}

/// `merged(a, b)`: `b` over `a` (None: nothing), tables key by key; a new dict. Reading a key of it that came from the spec is
/// noted, and one that the spec's tables under it do not set is noted as missed there.
pub fn merged(c: &Call) -> Res<Value> {
    c.only(&["a", "b"])?;
    Ok(merge(c.need(0, "a")?, c.need(1, "b")?))
}

fn copied(v: &Value) -> Value {
    match v {
        Value::Dict(_) => merge(v, &Value::None),
        Value::List(l) => l.get().iter().map(copied).collect::<Vec<_>>().into(),
        v => v.clone(),
    }
}

fn merge(a: &Value, b: &Value) -> Value {
    let mut out = Dict::default();
    let (mut paths, mut of, mut reads) = (HashMap::new(), Vec::new(), None);
    for v in [b, a] {
        let Value::Dict(d) = v else { continue };
        let d = d.get();
        if let Some(w) = d.watch.as_deref().and_then(|w| (w as &dyn Any).downcast_ref::<Watched>()) {
            reads = reads.or_else(|| Some(w.reads.clone()));
            for t in &w.of {
                if !of.contains(t) {
                    of.push(t.clone());
                }
            }
        }
    }
    for (v, over) in [(a, false), (b, true)] {
        let Value::Dict(d) = v else { continue };
        let d = d.get();
        let from = d.watch.as_deref().and_then(|w| (w as &dyn Any).downcast_ref::<Watched>());
        for (k, v) in d.entries() {
            let now = match (out.get(k), v) {
                (Some(was @ Value::Dict(_)), Value::Dict(_)) if over => merge(was, v),
                _ => copied(v),
            };
            out.set(k.clone(), now).expect("it was a key");
            if let Some(k) = k.str() {
                match from.and_then(|w| w.paths.get(k)) {
                    Some(p) => paths.insert(k.to_owned(), p.clone()),
                    None => paths.remove(k),
                };
            }
        }
    }
    if let Some(reads) = reads {
        out.watch = Some(Rc::new(Watched { reads, paths, of }));
    }
    out.into()
}

/// The spec's keys that no part read, a line a top-level table. Only the author's own count: a base keeps keys for what a
/// character may switch on. `tables`: only these.
pub fn unread(spec: &Spec, reads: &Reads, tables: Option<&[String]>) -> Vec<String> {
    let mut touched = HashSet::new();
    for p in &reads.seen {
        (1..p.len()).for_each(|n| _ = touched.insert(&p[..n]));
    }
    struct Walk<'a> {
        spec: &'a Spec,
        reads: &'a Reads,
        touched: HashSet<&'a [String]>,
        out: Vec<(Path, usize)>,
    }
    impl Walk<'_> {
        fn mine(&self, p: &[String]) -> bool {
            !matches!(self.spec.from.get(p), Some(Source::Base { .. }))
        }
        fn leaves(&self, t: &Table, at: &Path) -> usize {
            let one = |(k, v): (&String, &toml::Value)| match v {
                toml::Value::Table(t) => self.leaves(t, &under(at, k)),
                _ => self.mine(&under(at, k)) as usize,
            };
            t.iter().map(one).sum()
        }
        fn table(&mut self, t: &Table, at: &Path, skip: &dyn Fn(&str) -> bool) {
            for (k, v) in t.iter().filter(|e| !skip(e.0)) {
                let p = under(at, k);
                match v {
                    toml::Value::Table(t) if self.touched.contains(&p[..]) || (!t.is_empty() && t.values().all(toml::Value::is_table)) => {
                        self.table(t, &p, &|_| false)
                    }
                    toml::Value::Table(t) => match self.leaves(t, &p) {
                        0 => {}
                        n => self.out.push((p, n)),
                    },
                    _ if !self.reads.seen.contains(&p) && self.mine(&p) => self.out.push((p, 0)),
                    _ => {}
                }
            }
        }
    }
    let mut w = Walk { spec, reads, touched, out: Vec::new() };
    // the command line reads these two itself
    w.table(&spec.tab, &Vec::new(), &|k| k == "model" || k == "vrm" || tables.is_some_and(|t| !t.iter().any(|t| t == k)));
    let mut lines: Vec<(String, Vec<String>)> = Vec::new();
    for (p, n) in w.out {
        let said: Vec<_> = p.iter().map(|k| if k.contains('.') { format!("\"{k}\"") } else { k.clone() }).collect();
        let said = if n > 0 { format!("{} (table, {n} keys)", said.join(".")) } else { said.join(".") };
        match lines.iter_mut().find(|l| l.0 == p[0]) {
            Some(l) => l.1.push(said),
            None => lines.push((p[0].clone(), vec![said])),
        }
    }
    let line = |l: Vec<String>| {
        format!("[spec] WARNING {}: never read by any part (misspelt, in the wrong table, or for something switched off?)", l.join(", "))
    };
    lines.into_iter().map(|l| line(l.1)).collect()
}
