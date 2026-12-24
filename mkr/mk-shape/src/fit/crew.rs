//! Threads that each keep the file warm: an engine runs again only what a parameter reaches.
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use glam::{DMat3, Vec3};
use mk_geo::poly::Poly;
use serde_json::Value as Json;

use super::line::Lines;
use crate::eyes::body::Body;
use crate::eyes::{Item, Look, Placed, rigid};
use crate::host::source::Source;
use crate::host::{Bench, Thing};

type Work = Box<dyn FnOnce(&mut Worker) + Send>;

pub struct Crew {
    to: Vec<Sender<Work>>,
    threads: Vec<JoinHandle<()>>,
    /// Things that were made, by a run of the file or without one.
    pub tries: Arc<AtomicUsize>,
    /// Runs of the file.
    pub runs: Arc<AtomicUsize>,
    shared: Arc<RwLock<Orders>>,
}
/// What holds for all threads.
#[derive(Clone, Default)]
struct Orders {
    /// When the search ends.
    until: Option<Instant>,
    lines: Option<Arc<Lines>>,
}

pub struct Worker {
    source: Source,
    /// The file without its checks, which often cost more than the thing; none: it has none.
    light: Option<Source>,
    bench: Option<Bench>,
    whole: Option<Bench>,
    eyes: Quick,
    tries: Arc<AtomicUsize>,
    runs: Arc<AtomicUsize>,
    orders: Orders,
    last: Option<(Vec<(String, Json)>, Made)>,
    /// The run the last thing was made from ([`Lines::under`]).
    under: Option<(Vec<(String, Json)>, Made)>,
    /// A thing that stays as it is, whatever the values: only cameras are looked for.
    still: Option<Made>,
}

/// Looks at one file's things, one after another: a form whose faces are the last one's has only its points measured.
#[derive(Default)]
struct Quick {
    last: Vec<(Arc<Poly>, DMat3, Arc<Body>)>,
    /// By place: it is round all the others.
    backdrop: Vec<bool>,
}
impl Quick {
    fn look(&mut self, items: &[Item]) -> Look {
        if self.last.len() != items.len() {
            self.last.clear();
            self.backdrop = crate::eyes::Eyes::default().look(items).forms.iter().map(|f| f.backdrop).collect();
        }
        let mut forms = Vec::with_capacity(items.len());
        for (k, i) in items.iter().enumerate() {
            let turn = if rigid(&i.turn) { i.turn } else { DMat3::IDENTITY };
            // a scaled or mirrored form is a shape of its own
            let own = if turn == i.turn { DMat3::IDENTITY } else { i.turn };
            let known = self.last.get(k);
            let body = match known {
                Some((m, o, b)) if *o == own && Arc::ptr_eq(m, &i.mesh) => b.clone(),
                _ => {
                    let same = known.filter(|(m, o, _)| m.faces == i.mesh.faces && o.determinant() * own.determinant() > 0.0);
                    let quick = same.and_then(|x| {
                        if own == DMat3::IDENTITY { x.2.moved(&i.mesh.v) } else { x.2.moved(&i.mesh.v.iter().map(|p| own * *p).collect::<Vec<_>>()) }
                    });
                    let body = quick.unwrap_or_else(|| {
                        if own == DMat3::IDENTITY {
                            return Body::new(&i.mesh);
                        }
                        let mut m = (*i.mesh).clone();
                        m.v.iter_mut().for_each(|p| *p = own * *p);
                        if own.determinant() < 0.0 {
                            m.reverse_faces();
                        }
                        Body::new(&m)
                    });
                    let new = (i.mesh.clone(), own, Arc::new(body));
                    let b = new.2.clone();
                    if k < self.last.len() { self.last[k] = new } else { self.last.push(new) }
                    b
                }
            };
            let at = turn * body.centre + i.at;
            let (lo, hi) = if turn == DMat3::IDENTITY {
                (body.lo, body.hi)
            } else {
                let r = turn.as_mat3();
                body.v.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(l, h), p| (l.min(r * *p), h.max(r * *p)))
            };
            let (lo, hi) = if body.v.is_empty() { (at, at) } else { (at + lo.as_dvec3(), at + hi.as_dvec3()) };
            forms.push(Placed {
                name: i.name.clone(), parent: i.parent.clone(), roles: Vec::new(), joints: Vec::new(), filler: i.filler, body, key: [0; 32], turn,
                at, lo, hi, backdrop: self.backdrop[k],
            });
        }
        Look { forms }
    }
}

/// The thing for some values.
#[derive(Clone)]
pub struct Made {
    pub look: Arc<Look>,
    pub thing: Arc<Thing>,
}

/// The text with its top-level `check(...)` statements blanked, the lines as they were. None: it has none.
fn unchecked(text: &str) -> Option<String> {
    let (mut out, mut any) = (String::with_capacity(text.len()), false);
    let mut deep = 0i32;
    for line in text.split_inclusive('\n') {
        if deep > 0 || line.strip_prefix("check").is_some_and(|r| r.trim_start().starts_with('(')) {
            any = true;
            let mut quote = None;
            for c in line.chars() {
                match (quote, c) {
                    (Some(q), c) if c == q => quote = None,
                    (Some(_), _) => {}
                    (None, '"' | '\'') => quote = Some(c),
                    (None, '#') => break,
                    (None, '(' | '[' | '{') => deep += 1,
                    (None, ')' | ']' | '}') => deep -= 1,
                    _ => {}
                }
            }
            out.push('\n');
        } else {
            out.push_str(line);
        }
    }
    any.then_some(out)
}

#[test]
fn checks_are_left_out_whole() {
    let t = "a = 1\ncheck(a > 0,\n  \"(it\")\nchecked = 2\ncheck (a)\nb = 3\n";
    assert_eq!(unchecked(t).unwrap(), "a = 1\n\n\nchecked = 2\n\nb = 3\n");
    assert_eq!(unchecked("a = check(1)\n"), None);
}

impl Worker {
    /// The checks that do not hold for some values; a file that fails breaks them all.
    pub fn broken(&mut self, sets: &[(String, Json)]) -> Vec<String> {
        // where they held all over the ranges they are asked again at the end
        if self.light.is_none() || self.orders.lines.as_ref().is_some_and(|l| l.holds) {
            return Vec::new();
        }
        let run = catch_unwind(AssertUnwindSafe(|| {
            if self.whole.is_none() {
                self.whole = Some(self.source.bench()?);
            }
            let bench = self.whole.as_mut().expect("made");
            let made = bench.run(&self.source.text, &self.source.file, sets, 0.0).map_err(|e| anyhow!("{e}"))?;
            anyhow::Ok(made.thing.checks.iter().filter(|c| !c.holds).map(|c| c.says.clone()).collect())
        }));
        match run {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => vec![format!("{e:#}")],
            Err(_) => {
                self.whole = None;
                vec!["the checks stopped mk with these values".into()]
            }
        }
    }
    pub fn make(&mut self, sets: &[(String, Json)]) -> Result<Made> {
        if let Some(m) = &self.still {
            return Ok(m.clone());
        }
        if let Some((s, m)) = &self.last
            && s == sets
        {
            return Ok(m.clone());
        }
        self.tries.fetch_add(1, Ordering::Relaxed);
        if let Some(lines) = self.orders.lines.clone() {
            let under = lines.under(sets);
            let from = if lines.all {
                Some(lines.base().clone())
            } else if let Some((s, m)) = self.under.as_ref().filter(|u| u.0 == under) {
                let _ = s;
                Some(m.clone())
            } else {
                let m = self.run(&under).ok();
                self.under = m.clone().map(|m| (under, m));
                m
            };
            if let Some(made) = from.and_then(|m| lines.over(&m, sets)) {
                self.last = Some((sets.to_vec(), made.clone()));
                return Ok(made);
            }
        }
        let made = self.run(sets)?;
        self.last = Some((sets.to_vec(), made.clone()));
        Ok(made)
    }
    /// The search is over: what is at hand is the answer.
    pub fn late(&self) -> bool {
        self.orders.until.is_some_and(|t| Instant::now() > t)
    }
    /// The thing by a run of the whole file, and whether its checks hold.
    pub fn run_whole(&mut self, sets: &[(String, Json)]) -> Result<(Made, bool)> {
        if self.light.is_none() {
            return self.run(sets).map(|m| (m, true));
        }
        self.runs.fetch_add(1, Ordering::Relaxed);
        catch_unwind(AssertUnwindSafe(|| {
            if self.whole.is_none() {
                self.whole = Some(self.source.bench()?);
            }
            let bench = self.whole.as_mut().expect("made");
            let made = bench.run(&self.source.text, &self.source.file, sets, 0.0).map_err(|e| anyhow!("{e}"))?;
            let holds = made.thing.checks.iter().all(|c| c.holds);
            let look = Quick::default().look(&made.thing.items());
            anyhow::Ok((Made { look: Arc::new(look), thing: Arc::new(made.thing) }, holds))
        }))
        .unwrap_or_else(|_| {
            self.whole = None;
            Err(anyhow!("the shape stopped mk with these values"))
        })
    }
    fn run(&mut self, sets: &[(String, Json)]) -> Result<Made> {
        self.runs.fetch_add(1, Ordering::Relaxed);
        if self.bench.is_none() {
            self.bench = Some(self.source.bench()?);
        }
        let (bench, eyes, source) = (self.bench.as_mut().expect("made"), &mut self.eyes, self.light.as_ref().unwrap_or(&self.source));
        catch_unwind(AssertUnwindSafe(|| {
            let made = bench.run(&source.text, &source.file, sets, 0.0).map_err(|e| anyhow!("{e}"))?;
            let look = eyes.look(&made.thing.items());
            Ok(Made { look: Arc::new(look), thing: Arc::new(made.thing) })
        }))
        .unwrap_or_else(|_| {
            (self.bench, self.eyes) = (None, Quick::default());
            Err(anyhow!("the shape stopped mk with these values"))
        })
    }
}

impl Crew {
    pub fn new(source: &Source, n: usize) -> Result<Crew> {
        Crew::with(source, None, n)
    }
    /// Threads that all look at one thing.
    pub fn still(source: &Source, made: Made, n: usize) -> Result<Crew> {
        Crew::with(source, Some(made), n)
    }
    fn with(source: &Source, still: Option<Made>, n: usize) -> Result<Crew> {
        let (tries, runs) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let (mut to, mut threads) = (Vec::new(), Vec::new());
        for _ in 0..n {
            let (tx, rx) = channel::<Work>();
            let (source, tries, runs, still) = (source.clone(), tries.clone(), runs.clone(), still.clone());
            let go = move || {
                // what is parallel within a try stays on this thread: the tries are what runs side by side
                let Ok(_alone) = rayon::ThreadPoolBuilder::new().num_threads(1).use_current_thread().build() else { return };
                let light = if still.is_some() { None } else { unchecked(&source.text).map(|text| Source { text, ..source.clone() }) };
                let mut w = Worker { source, light, bench: None, whole: None, eyes: Quick::default(), tries, runs, orders: Orders::default(), last: None, under: None, still };
                rx.iter().for_each(|f| f(&mut w));
            };
            threads.push(std::thread::Builder::new().stack_size(32 << 20).spawn(go)?);
            to.push(tx);
        }
        Ok(Crew { to, threads, tries, runs, shared: Arc::default() })
    }
    /// The search ends then.
    pub fn until(&self, t: Instant) {
        self.shared.write().expect("no thread stops within").until = Some(t);
    }
    pub fn late(&self) -> bool {
        self.shared.read().expect("no thread stops within").until.is_some_and(|t| Instant::now() > t)
    }
    /// Things are made by these from here on; none: by the file.
    pub fn follow(&self, lines: Option<Lines>) {
        self.shared.write().expect("no thread stops within").lines = lines.map(Arc::new);
    }
    pub fn follows(&self) -> bool {
        self.shared.read().expect("no thread stops within").lines.is_some()
    }
    /// What a try takes on each thread while all are busy, the file warm: a parameter moved a little, the thing made.
    pub fn each(&self, sets: impl Fn(usize) -> Vec<(String, Json)> + Send + Sync + 'static) -> Duration {
        let n = self.to.len();
        let mut took: Vec<Duration> = self.map(n, move |w, i| {
            let _ = w.make(&sets(0));
            let from = Instant::now();
            let _ = w.make(&sets(i + 1));
            from.elapsed()
        });
        took.sort();
        took[n / 2]
    }

    /// `f` of 0..n over all threads, in order.
    pub fn map<T: Send + 'static>(&self, n: usize, f: impl Fn(&mut Worker, usize) -> T + Send + Sync + 'static) -> Vec<T> {
        let (f, next, out) = (Arc::new(f), Arc::new(AtomicUsize::new(0)), Arc::new(Mutex::new(Vec::with_capacity(n))));
        let (done, wait) = channel::<()>();
        for tx in &self.to[..n.min(self.to.len())] {
            let (f, next, out, done) = (f.clone(), next.clone(), out.clone(), done.clone());
            let orders = self.shared.clone();
            let work: Work = Box::new(move |w| {
                w.orders = orders.read().expect("no thread stops within").clone();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let r = f(w, i);
                    out.lock().expect("no thread stops within").push((i, r));
                }
                drop(done);
            });
            tx.send(work).expect("the threads live as long as the crew");
        }
        drop(done);
        let _ = wait.recv();
        let mut v = std::mem::take(&mut *out.lock().expect("no thread stops within"));
        v.sort_by_key(|x| x.0);
        assert_eq!(v.len(), n, "a try stopped its thread");
        v.into_iter().map(|x| x.1).collect()
    }
}
impl Drop for Crew {
    fn drop(&mut self) {
        self.to.clear();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}
