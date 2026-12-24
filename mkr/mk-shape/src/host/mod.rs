//! A shape file as a thing: what its statements make and say ([`Shape`], the language's host), the thing that comes out
//! ([`Thing`]), and what is done with it.
//!
//! | File | What |
//! |---|---|
//! | [`words`] | every function a file has, with what it takes |
//! | `calls` | those functions, and what forms and spots answer to |
//! | [`bench`] | a file kept warm: run, run again, reported |
//! | `motion` | a thing over time: what moves, what bends, what changes its look |
//! | [`part`] | a thing as a part of a scene (`mk-kit`) |
//! | `scene` | words for a file that says objects, keys and materials itself |
//! | [`source`] | `library:mug`, `shapes/mug.shape`, `import mug`: which text that is |
//! | [`draw`] | a quick picture of a thing |
//! | [`cli`], [`mcp`] | `mk shape`, and the server for agents |
//!
//! A statement that no edit reaches does not run again. So nothing a statement does is written into the thing: it is kept
//! as a [`Deed`] under the statement's number, and [`Shape::thing`] goes through the deeds that stand, in the file's order.

pub mod bench;
mod bones;
mod cafe_set;
mod calls;
mod cars;
pub mod cli;
pub mod draw;
mod fog;
mod geo;
mod house;
mod loft;
pub mod maker;
mod makers;
mod room;
pub mod mcp;
mod motion;
mod nearest;
mod night;
pub mod part;
mod picture;
mod plane;
mod poly;
mod scene;
pub mod source;
pub mod words;

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use glam::{DVec3, DVec4};
use mk_mat::cafe_colors::Colors;
use serde_json::{Map, Value as Json};

use crate::eyes::{Check, Eyes};
use crate::formula::Formula;
use crate::forms::{Anchor, Form};
use crate::lang::ast::Bin;
use crate::lang::{Call, Handle, Host, Res, Value, Vm, error, type_error, value_error};

pub use bench::Bench;

/// What the forms' own errors become in a file.
pub(crate) fn plain<T>(r: anyhow::Result<T>) -> Res<T> {
    r.map_err(|e| value_error(format!("{e:#}")))
}

/// A verb of the kit refuses what it is given by a panic: a file's mistake, not the program's.
fn guarded<T>(f: impl FnOnce() -> Res<T>) -> Res<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|p| {
        let said = p.downcast_ref::<String>().map(String::as_str).or_else(|| p.downcast_ref::<&str>().copied());
        Err(value_error(said.unwrap_or("the kit refused this")))
    })
}

/// A form as a file holds it: the name stays the same while relations move what it stands for.
pub struct Slot {
    pub id: u64,
    /// What it is called where no top-level name holds it.
    hint: String,
    now: Mutex<Now>,
}
struct Now {
    form: Form,
    /// Counts its changes.
    turn: u32,
    /// The form with its paints on, for the turn and the paints it was made with.
    painted: Option<(u32, Vec<(u64, u16)>, Form)>,
}

impl Slot {
    fn lock(&self) -> MutexGuard<'_, Now> {
        self.now.lock().unwrap_or_else(|e| e.into_inner())
    }
    pub fn form(&self) -> Form {
        self.lock().form.clone()
    }
    fn set(&self, form: Form) {
        let mut n = self.lock();
        (n.form, n.turn) = (form, n.turn + 1);
    }
}

/// A spot of a form, kept in the form's own frame: it goes along when the form is moved.
pub struct Spot {
    of: Arc<Slot>,
    own: Anchor,
}
impl Spot {
    fn new(of: &Arc<Slot>, at: Anchor) -> Spot {
        let back = of.lock().form.place.inverse();
        Spot { of: of.clone(), own: Anchor { at: back.point(at.at), out: back.dir(at.out), up: back.dir(at.up), size: at.size } }
    }
    /// Where it is now.
    pub fn now(&self) -> Anchor {
        let (p, a) = (self.of.lock().form.place, self.own);
        Anchor { at: p.point(a.at), out: p.dir(a.out), up: p.dir(a.up), size: a.size }
    }
}

/// A number or a colour of a look: the same all over, or by the point.
#[derive(Clone, Debug)]
pub enum Ink {
    Flat(DVec4),
    By(Arc<Formula>),
}
impl Ink {
    /// Its value at a point: a number is all of its parts.
    pub fn at(&self, p: DVec3, n: DVec3, t: f64) -> DVec4 {
        match self {
            Ink::Flat(v) => *v,
            Ink::By(f) => {
                let r = crate::formula::cpu::Loop::new(f).at(&inputs(f, p, n, t));
                if r.len() >= 3 { DVec4::new(r[0], r[1], r[2], 1.0) } else { DVec4::splat(r[0]) }
            }
        }
    }
}

/// The numbers a formula reads, in its order. A thing has no uv of its own here.
fn inputs(f: &Formula, p: DVec3, n: DVec3, t: f64) -> Vec<f64> {
    f.inputs.iter().map(|i| match i.split_once('.') {
        Some(("p", k)) => p[k.parse::<usize>().unwrap_or(0).min(2)],
        Some(("n", k)) => n[k.parse::<usize>().unwrap_or(0).min(2)],
        None if i == "t" => t,
        _ => 0.0,
    }).collect()
}

/// The looks a paint can have, as `paint` names them.
pub const INKS: [&str; 10] = ["base", "rough", "metal", "coat", "emit", "glow", "alpha", "glass", "sheen", "bump"];

/// One `paint(...)`.
#[derive(Clone)]
pub struct Paint {
    /// The number of its faces' material in every mesh; 0 is what nobody painted.
    pub number: u16,
    pub name: String,
    pub inks: [Option<Ink>; INKS.len()],
    /// Only the faces where this is not 0.
    pub on: Option<Arc<Formula>>,
    of: Vec<Arc<Slot>>,
}
impl Paint {
    pub fn ink(&self, name: &str) -> Option<&Ink> {
        self.inks[INKS.iter().position(|i| *i == name).expect("one of INKS")].as_ref()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Lamp {
    pub name: String,
    /// `point`, `spot`, `area`, `sun`.
    pub kind: String,
    pub at: DVec3,
    /// The way it shines.
    pub to: DVec3,
    pub energy: f64,
    pub colour: DVec3,
    pub size: f64,
    pub angle: f64,
}

/// What a statement did beside giving values.
enum Deed {
    Made(Arc<Slot>),
    /// Something new was made from this one: it is no longer part of the thing.
    Took(u64),
    /// A copy was made of this one: it is shown where a name holds it.
    Copied(u64),
    /// A form was made from one this statement painted: the faces carry the paint's number.
    Used(u64),
    Paint(Paint),
    Smooth(Vec<u64>, f64),
    Named(u64, String),
    Use(String, Json),
    Card(Map<String, Json>),
    Collider(Arc<Slot>, f64),
    Lamp(Lamp),
    Check(Check),
    /// It read the time.
    Timed,
}

/// The host of a shape file.
pub struct Shape {
    pub colors: Colors,
    /// The time the file is run at, seconds.
    pub t: f64,
    /// Where `import` looks: see [`source`].
    pub home: source::Home,
    /// The part being made, while a file runs that is to be one: `scene` writes in it.
    pub kit: Option<mk_kit::Kit>,
    /// The file made something in the kit.
    pub(crate) direct: bool,
    /// Further constants: `slots`, for files that read the table their prop was given.
    pub given: HashMap<String, Json>,
    eyes: Eyes,
    now: u64,
    deeds: HashMap<u64, Vec<Deed>>,
    /// The statements that stand, in the file's order.
    order: Vec<u64>,
    /// What the running statement measured, for a check that fails: source and value.
    measured: Vec<(String, String)>,
    paints: u16,
}

static NEXT: AtomicU64 = AtomicU64::new(1);

impl Shape {
    pub fn new(colors: Colors, home: source::Home) -> Shape {
        Shape {
            colors, t: 0.0, home, kit: None, direct: false, given: HashMap::new(), eyes: Eyes::default(), now: 0, deeds: HashMap::new(), order: Vec::new(),
            measured: Vec::new(), paints: 0,
        }
    }

    /// Before a run: the engine names the statements that stand anew.
    fn start(&mut self) {
        self.order.clear();
    }
    /// Forgets every statement.
    fn forget(&mut self) {
        self.order.clear();
        self.deeds.clear();
        self.paints = 0;
    }
    /// Whether a form still carries a paint whose statement has run anew: then everything has to.
    fn stale(&self) -> bool {
        let stand: HashSet<u64> = self.order.iter().copied().collect();
        self.paints > u16::MAX / 2
            || self.standing().any(|d| matches!(d, Deed::Used(s) if !stand.contains(s)))
    }

    fn standing(&self) -> impl Iterator<Item = &Deed> {
        self.order.iter().filter_map(|s| self.deeds.get(s)).flatten()
    }
    fn did(&mut self, d: Deed) {
        self.deeds.entry(self.now).or_default().push(d);
    }

    /// A new form, as the file holds it.
    fn made(&mut self, form: Form, hint: &str) -> Value {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let slot = Arc::new(Slot { id, hint: hint.into(), now: Mutex::new(Now { form, turn: 0, painted: None }) });
        self.did(Deed::Made(slot.clone()));
        Handle::new("form", id, slot).into()
    }
    fn spot(&self, of: &Arc<Slot>, at: Anchor) -> Value {
        Handle::new("spot", NEXT.fetch_add(1, Ordering::Relaxed), Arc::new(Spot::new(of, at))).into()
    }

    /// The form with the paints it has so far, for something made from it.
    fn taken(&mut self, slot: &Arc<Slot>) -> Form {
        let on: Vec<(u64, &Paint)> = self.paints_of(slot.id);
        let steps: Vec<u64> = on.iter().map(|p| p.0).collect();
        let form = dress(slot, &on);
        self.did(Deed::Took(slot.id));
        steps.into_iter().for_each(|s| self.did(Deed::Used(s)));
        form
    }
    fn paints_of(&self, id: u64) -> Vec<(u64, &Paint)> {
        let all = self.order.iter().filter_map(|s| Some((*s, self.deeds.get(s)?)));
        all.flat_map(|(s, d)| d.iter().filter_map(move |d| match d {
            Deed::Paint(p) if p.of.iter().any(|f| f.id == id) => Some((s, p)),
            _ => None,
        })).collect()
    }

    /// The colour of a name, of `#rrggbb` or of the thing's own role, linear.
    pub fn colour(&self, name: &str) -> anyhow::Result<[f64; 3]> {
        mk_base::palette::linear(&self.colors.hex(name)?)
    }

    /// What the statements that stand make together; `names` are the file's top-level names in order.
    pub fn thing<'a>(&self, name: &str, names: impl IntoIterator<Item = (&'a str, &'a Value)>) -> Thing {
        let (mut all, mut taken, mut copied) = (Vec::new(), HashSet::new(), HashSet::new());
        let mut called: HashMap<u64, String> = HashMap::new();
        let mut angles: HashMap<u64, f64> = HashMap::new();
        let mut paints: HashMap<u64, Vec<(u64, &Paint)>> = HashMap::new();
        let mut out = Thing { name: name.into(), t: self.t, ..Default::default() };
        for s in &self.order {
            for d in self.deeds.get(s).into_iter().flatten() {
                match d {
                    Deed::Made(f) => all.push(f),
                    Deed::Took(id) => { taken.insert(*id); },
                    Deed::Copied(id) => { copied.insert(*id); },
                    Deed::Used(_) => {}
                    Deed::Paint(p) => {
                        p.of.iter().for_each(|f| paints.entry(f.id).or_default().push((*s, p)));
                        out.paints.push(p.clone());
                    }
                    Deed::Smooth(of, a) => of.iter().for_each(|id| { angles.insert(*id, *a); }),
                    Deed::Named(id, n) => { called.insert(*id, n.clone()); },
                    Deed::Use(kind, v) => {
                        let all = out.uses.entry(kind.clone()).or_insert_with(|| Json::Array(Vec::new()));
                        all.as_array_mut().expect("a list of entries").push(v.clone());
                    }
                    Deed::Card(m) => out.card.extend(m.clone()),
                    Deed::Collider(f, r) => {
                        taken.insert(f.id);
                        out.colliders.push((f.form(), *r));
                    }
                    Deed::Lamp(l) => out.lamps.push(l.clone()),
                    Deed::Check(c) => out.checks.push(c.clone()),
                    Deed::Timed => out.timed = true,
                }
            }
        }

        // names of the file, in its order; the entries of a list or a dict by their place in it
        let mut order: Vec<u64> = Vec::new();
        let mut give = |id: u64, name: String| {
            if !order.contains(&id) {
                called.entry(id).or_insert(name);
                order.push(id);
            }
        };
        fn walk(v: &Value, name: String, give: &mut dyn FnMut(u64, String)) {
            match v {
                Value::Host(h) if h.kind == "form" => give(h.id, name),
                Value::List(_) | Value::Tuple(_) => {
                    let v = v.items().unwrap_or_default();
                    v.iter().enumerate().for_each(|(i, v)| walk(v, format!("{name}{}", i + 1), give));
                }
                Value::Dict(d) => d.get().iter().for_each(|(k, v)| walk(v, format!("{name}_{}", k.text()), give)),
                _ => {}
            }
        }
        names.into_iter().for_each(|(n, v)| walk(v, n.to_owned(), &mut give));

        let by: HashMap<u64, &Arc<Slot>> = all.iter().map(|f| (f.id, *f)).collect();
        let held: HashSet<u64> = order.iter().copied().collect();
        let mut show: Vec<&Arc<Slot>> = order.iter().filter(|id| !taken.contains(id)).filter_map(|id| by.get(id).copied()).collect();
        show.extend(all.iter().filter(|f| !held.contains(&f.id) && !taken.contains(&f.id) && !copied.contains(&f.id)));
        let mut used: HashMap<String, usize> = HashMap::new();
        for slot in show {
            let base = called.get(&slot.id).unwrap_or(&slot.hint);
            let n = used.entry(base.clone()).or_insert(0);
            *n += 1;
            let name = if *n == 1 { base.clone() } else { format!("{base}{n}") };
            let form = dress(slot, paints.get(&slot.id).map_or(&[], Vec::as_slice)).named(name);
            out.angles.push(angles.get(&slot.id).copied().unwrap_or(SMOOTH));
            out.forms.push(form);
        }
        out
    }
}

/// Edges sharper than this many degrees are shaded sharp.
const SMOOTH: f64 = 35.0;

/// A form with its paints on.
fn dress(slot: &Slot, paints: &[(u64, &Paint)]) -> Form {
    let mut now = slot.lock();
    if paints.is_empty() {
        return now.form.clone();
    }
    let on: Vec<(u64, u16)> = paints.iter().map(|(s, p)| (*s, p.number)).collect();
    if let Some((turn, of, f)) = &now.painted
        && *turn == now.turn
        && *of == on
    {
        return f.clone();
    }
    let mut f = now.form.clone();
    for (_, p) in paints {
        f = match &p.on {
            None => f.painted(p.number),
            Some(w) => {
                let (run, back) = (crate::formula::cpu::Loop::new(w), f.place.inverse());
                f.painted_where(p.number, &mut |c, n| run.at(&inputs(w, back.point(c), back.dir(n), 0.0))[0] != 0.0)
            }
        };
    }
    now.painted = Some((now.turn, on, f.clone()));
    f
}

/// What a file makes, at one time.
#[derive(Clone, Default)]
pub struct Thing {
    pub name: String,
    pub t: f64,
    pub forms: Vec<Form>,
    /// Of each form: edges sharper than that many degrees are shaded sharp.
    pub angles: Vec<f64>,
    pub paints: Vec<Paint>,
    pub lamps: Vec<Lamp>,
    /// A form and how round its edges are taken.
    pub colliders: Vec<(Form, f64)>,
    /// `use`: entries by kind.
    pub uses: Map<String, Json>,
    pub card: Map<String, Json>,
    pub checks: Vec<Check>,
    /// Something of it is made from the time.
    pub timed: bool,
}

impl Thing {
    /// The materials' names by their numbers.
    pub fn roles(&self) -> Vec<String> {
        let most = self.paints.iter().map(|p| p.number).max().unwrap_or(0);
        let mut out = vec![String::new(); most as usize + 1];
        self.paints.iter().for_each(|p| out[p.number as usize].clone_from(&p.name));
        out
    }
    pub fn items(&self) -> Vec<crate::eyes::Item> {
        crate::eyes::items(&self.forms, &self.roles())
    }
}

impl Host for Shape {
    fn functions(&self) -> &[&str] {
        &words::NAMES
    }
    fn call(&mut self, vm: &mut Vm, name: &str, call: &Call) -> Res<Value> {
        match maker::call(name, call)? {
            Some(v) => Ok(v),
            None => self.word(vm, name, call),
        }
    }
    fn constant(&mut self, name: &str) -> Option<Value> {
        if name == "t" {
            self.did(Deed::Timed);
            return Some(Value::Float(self.t));
        }
        self.given.get(name).map(calls::value).or_else(|| self.scene_constant(name))
    }

    fn attr(&mut self, of: &Handle, name: &str) -> Res<Option<Value>> {
        if let Some(v) = maker::attr(of, name) {
            return Ok(Some(v));
        }
        match self.attribute(of, name)? {
            None => guarded(|| self.scene_attr(of, name)),
            v => Ok(v),
        }
    }
    fn members(&self, of: &Handle) -> Vec<&str> {
        match of.kind {
            "form" | "spot" => calls::members(of),
            nearest::KIND | picture::KIND => maker::members(of).to_vec(),
            k => Shape::scene_members(k).to_vec(),
        }
    }
    fn method(&mut self, vm: &mut Vm, of: &Handle, name: &str, call: &Call) -> Res<Option<Value>> {
        if let Some(v) = maker::method(of, name, call)? {
            return Ok(Some(v));
        }
        match self.answer(of, name, call)? {
            None => guarded(|| self.scene_method(vm, of, name, call)),
            v => Ok(v),
        }
    }
    fn answers(&self, of: &Handle, _: &str) -> bool {
        of.kind == "geo"
    }
    fn set_attr(&mut self, of: &Handle, name: &str, v: Value) -> Res<()> {
        if guarded(|| self.scene_set(of, name, &v))? {
            return Ok(());
        }
        Err(error("AttributeError", format!("{name} of a {} cannot be set", of.kind)))
    }
    fn item(&mut self, of: &Handle, key: &Value) -> Res<Value> {
        self.scene_item(of, key)?.ok_or_else(|| type_error(format!("a {} has no items", of.kind)))
    }
    fn set_item(&mut self, of: &Handle, key: &Value, v: Value) -> Res<()> {
        if guarded(|| self.scene_set_item(of, key, &v))? {
            return Ok(());
        }
        Err(type_error(format!("a {} has no items to set", of.kind)))
    }
    /// `body + handle`: both, as a list.
    fn binary(&mut self, op: Bin, a: &Value, b: &Value) -> Res<Option<Value>> {
        if !matches!(op, Bin::Add) {
            return Ok(None);
        }
        let mut out = Vec::new();
        for v in [a, b] {
            match v {
                Value::Host(h) if h.kind == "form" => out.push(v.clone()),
                Value::List(_) | Value::Tuple(_) => out.extend(v.items()?),
                _ => return Ok(None),
            }
        }
        Ok(Some(out.into()))
    }

    fn source(&mut self, name: &str) -> Option<(String, String)> {
        self.home.import(name)
    }

    fn begin(&mut self, step: u64) {
        self.now = step;
        self.order.push(step);
        self.measured.clear();
    }
    fn stands(&mut self, step: u64) {
        self.order.push(step);
    }
    fn void(&mut self, step: u64) {
        self.deeds.remove(&step);
        self.order.retain(|s| *s != step);
    }
}
