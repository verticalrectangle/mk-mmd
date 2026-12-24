//! What an agent sees of the thing it made: measurements in words and numbers, no picture.
//!
//! Give [`Eyes`] the forms of a thing ([`Item`], or a shape file's own through [`items`]) and it answers with a
//! [`Look`]: every form measured and placed. From a look come
//! - the [`Report`]: sizes, walls, what touches what and how deep, what is wrong (found without being asked), what changed
//!   since the last look, how far the outline is from a photo's and where; as text ([`Report::text`]) or JSON;
//! - the answers a shape file's checks are made of ([`Look::gap`], [`Look::touches`], [`Look::stands`] ...).
//!
//! Metres, +Z up, the front looks to -Y. A form is measured once for each shape it ever has: moving or turning it costs
//! nothing, and a second look at an unchanged thing costs next to nothing.
//!
//! `tree`: triangles and what is near them. `body`: one form alone. `wall`: thickness, symmetry. `meet`: two forms.
//! `outline`: what is covered from a side. `depth`: what is in front. `cut`: what of a photo is the thing. `photo`: the
//! comparison with it. `stretch`: what is left between the two outlines, piece by piece.
//! `ask`: the checks' questions. `watch`: a thing that moves.
mod ask;
pub(crate) mod body;
pub mod cut;
pub mod depth;
mod keep;
mod meet;
pub mod outline;
mod photo;
mod report;
mod stretch;
mod tree;
mod wall;
mod watch;
pub(crate) mod wide;

use std::collections::HashMap;
use std::sync::{Arc, Weak};

use glam::{DMat3, DVec3, Vec3};
use mk_geo::Poly;
use rayon::prelude::*;

pub use ask::{Gap, Stands, Thin};
pub use body::Body;
pub use cut::Hints;
pub use outline::{Mark, Outline, SIDES, View};
pub use photo::{Against, Mask, Miss, against};
pub(crate) use photo::{Small, shrunk};
pub use stretch::{Patch, Stretch, Whole};
pub use report::{Change, Check, FormReport, Level, Problem, Relation, Report, length, place};
pub use watch::{Moment, watch};

/// One form of a thing, as it is handed in.
#[derive(Clone, Debug)]
pub struct Item {
    pub name: String,
    /// The form it belongs to.
    pub parent: Option<String>,
    /// Its faces in its own frame; the numbers of their materials are places in `roles`.
    pub mesh: Arc<Poly>,
    /// From its frame to the world's: turned (and scaled), then moved.
    pub turn: DMat3,
    pub at: DVec3,
    pub roles: Vec<String>,
    /// The forms it was joined to on purpose. A thing with any joint at all has said what belongs together: two of its
    /// forms that go into each other without one are a problem.
    pub joints: Vec<String>,
    /// It fills the corner between two others (a blend) and lies in both on purpose.
    pub filler: bool,
}

impl Item {
    /// A form that stands where its mesh is.
    pub fn new(name: impl Into<String>, mesh: impl Into<Arc<Poly>>) -> Item {
        Item {
            name: name.into(), parent: None, mesh: mesh.into(), turn: DMat3::IDENTITY, at: DVec3::ZERO, roles: Vec::new(), joints: Vec::new(),
            filler: false,
        }
    }
}

/// The items of a shape file's forms, every part under its path (`door/handle`), `roles` the file's materials.
pub fn items(forms: &[crate::forms::Form], roles: &[String]) -> Vec<Item> {
    fn walk(f: &crate::forms::Form, outer: &crate::forms::Place, path: &str, filler: bool, roles: &[String], out: &mut Vec<Item>) {
        let here = f.place.within(outer);
        // a blend may be several pieces, each a part of the one that has the name
        let filler = filler || f.name == "blend";
        let name = match (path, f.name.as_str()) {
            ("", n) => n.to_owned(),
            (p, "") => p.to_owned(),
            (p, n) => format!("{p}/{n}"),
        };
        if !f.mesh.faces.is_empty() {
            out.push(Item {
                name: name.clone(),
                parent: (!path.is_empty()).then(|| path.to_owned()),
                mesh: f.mesh.clone(),
                turn: DMat3::from_quat(here.turn),
                at: here.at,
                roles: roles.to_vec(),
                joints: f.joints.iter().map(|j| j.to.clone()).collect(),
                filler,
            });
        }
        f.parts.iter().for_each(|p| walk(p, &here, &name, filler, roles, out));
    }
    let mut out = Vec::new();
    forms.iter().for_each(|f| walk(f, &Default::default(), "", false, roles, &mut out));
    out
}

/// A form measured and placed.
#[derive(Clone)]
pub struct Placed {
    pub name: String,
    pub parent: Option<String>,
    pub roles: Vec<String>,
    pub joints: Vec<String>,
    pub filler: bool,
    pub body: Arc<Body>,
    pub key: [u8; 32],
    /// From the body's frame (its middle at zero) to the world's: a turn, then a move.
    pub turn: DMat3,
    pub at: DVec3,
    /// It is round all the others and looks inward: a sky, a room's shell. Nothing is inside it, near it or measured by it.
    pub backdrop: bool,
    /// The box it stands in.
    pub lo: DVec3,
    pub hi: DVec3,
}

impl Placed {
    pub fn world(&self, p: Vec3) -> DVec3 {
        self.turn * p.as_dvec3() + self.at
    }
    pub fn local(&self, p: DVec3) -> Vec3 {
        (self.turn.transpose() * (p - self.at)).as_vec3()
    }
    /// Its least and greatest place along a direction.
    pub fn span(&self, d: DVec3) -> [f64; 2] {
        if d == DVec3::Z {
            return [self.lo.z, self.hi.z];
        }
        let l = (self.turn.transpose() * d).as_vec3();
        let (lo, hi) = self.body.v.iter().map(|p| p.dot(l)).fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), x| (a.min(x), b.max(x)));
        let o = self.at.dot(d);
        [o + lo as f64, o + hi as f64]
    }
    pub fn size(&self) -> DVec3 {
        self.hi - self.lo
    }
}

/// A thing looked at.
#[derive(Clone, Default)]
pub struct Look {
    pub forms: Vec<Placed>,
}

impl Look {
    /// The box of the whole thing, a backdrop left out.
    pub fn frame(&self) -> (DVec3, DVec3) {
        self.forms.iter().filter(|f| !f.body.tri.is_empty() && !f.backdrop).fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(l, h), f| (l.min(f.lo), h.max(f.hi)))
    }
    pub fn find(&self, name: &str) -> Option<&Placed> {
        self.forms.iter().find(|f| f.name == name).or_else(|| self.forms.iter().find(|f| f.name.rsplit('/').next() == Some(name)))
    }
    /// The outline of all its forms but a backdrop from one side.
    pub fn outline(&self, view: &View, size: [usize; 2]) -> Outline {
        Outline::draw(&self.forms, view, size, false)
    }
}

/// Keeps what it has measured, and the last look, to say what changed. See the module.
#[derive(Default)]
pub struct Eyes {
    bodies: HashMap<[u8; 32], (Arc<Body>, u32)>,
    /// The hash of a mesh that is still the same piece of memory.
    hashes: HashMap<usize, (Weak<Poly>, [u8; 32])>,
    looks: u32,
    /// Two forms that have not moved against each other stand as they stood.
    met: report::Met,
    pub last: Option<Look>,
    /// How its forms stood to each other; none when `last` was put here from a file.
    relations: Option<Vec<Relation>>,
}

fn hash(m: &Poly) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(bytemuck::cast_slice(&m.v));
    h.update(bytemuck::cast_slice(&m.faces.flat));
    h.update(bytemuck::cast_slice(&m.faces.ends));
    h.update(bytemuck::cast_slice(&m.mat));
    *h.finalize().as_bytes()
}

/// A plain turn: no scale, no mirroring.
pub(crate) fn rigid(m: &DMat3) -> bool {
    let e = *m * m.transpose() - DMat3::IDENTITY;
    e.to_cols_array().iter().all(|x| x.abs() < 1e-6) && m.determinant() > 0.0
}

impl Eyes {
    /// Measures what is new, places everything.
    pub fn look(&mut self, items: &[Item]) -> Look {
        self.looks += 1;
        let now = self.looks;
        let kept = &self.hashes;
        let hashes: Vec<[u8; 32]> = items
            .par_iter()
            .map(|i| {
                let known = kept.get(&(Arc::as_ptr(&i.mesh) as usize)).filter(|k| k.0.upgrade().is_some_and(|m| Arc::ptr_eq(&m, &i.mesh)));
                let own = known.map_or_else(|| hash(&i.mesh), |k| k.1);
                if rigid(&i.turn) {
                    return own;
                }
                let mut h = blake3::Hasher::new();
                h.update(&own);
                h.update(bytemuck::cast_slice(&i.turn.to_cols_array()));
                *h.finalize().as_bytes()
            })
            .collect();
        for (i, h) in items.iter().zip(&hashes) {
            if rigid(&i.turn) {
                self.hashes.insert(Arc::as_ptr(&i.mesh) as usize, (Arc::downgrade(&i.mesh), *h));
            }
        }
        let mut new: Vec<usize> = (0..items.len()).filter(|&k| !self.bodies.contains_key(&hashes[k])).collect();
        new.sort_by_key(|&k| hashes[k]);
        new.dedup_by_key(|k| hashes[*k]);
        let made: Vec<(usize, Body)> = new
            .into_par_iter()
            .map(|k| {
                let i = &items[k];
                let body = if rigid(&i.turn) {
                    Body::new(&i.mesh)
                } else {
                    // a scaled or mirrored form is a shape of its own
                    let mut m = (*i.mesh).clone();
                    m.v.iter_mut().for_each(|p| *p = i.turn * *p);
                    if i.turn.determinant() < 0.0 {
                        m.reverse_faces();
                    }
                    Body::new(&m)
                };
                (k, body)
            })
            .collect();
        for (k, b) in made {
            self.bodies.insert(hashes[k], (Arc::new(b), now));
        }
        let mut forms: Vec<Placed> = items
            .iter()
            .zip(&hashes)
            .map(|(i, h)| {
                let kept = self.bodies.get_mut(h).expect("every item was measured");
                kept.1 = now;
                let body = kept.0.clone();
                let turn = if rigid(&i.turn) { i.turn } else { DMat3::IDENTITY };
                let at = turn * body.centre + i.at;
                let (lo, hi) = if turn == DMat3::IDENTITY {
                    (at + body.lo.as_dvec3(), at + body.hi.as_dvec3())
                } else {
                    let r = turn.as_mat3();
                    let (l, h) = body.v.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(l, h), p| {
                        let q = r * *p;
                        (l.min(q), h.max(q))
                    });
                    if body.v.is_empty() { (at, at) } else { (at + l.as_dvec3(), at + h.as_dvec3()) }
                };
                Placed {
                    name: i.name.clone(), parent: i.parent.clone(), roles: i.roles.clone(), joints: i.joints.clone(), filler: i.filler, body,
                    key: *h, turn, at, lo, hi, backdrop: false,
                }
            })
            .collect();
        for i in 0..if forms.len() > 2 { forms.len() } else { 0 } {
            let f = &forms[i];
            if f.body.pieces.len() == 1 && f.body.pieces[0].volume < 0.0 && f.body.solid() {
                let within = forms.iter().filter(|g| g.at.cmpgt(f.lo).all() && g.at.cmplt(f.hi).all() && g.size().length() < f.size().length()).count();
                forms[i].backdrop = within * 10 >= (forms.len() - 1) * 9;
            }
        }
        // what no look has asked for in a while goes
        if self.bodies.len() > 4 * items.len() + 256 {
            self.bodies.retain(|_, b| now - b.1 < 64);
            self.hashes.retain(|_, h| h.0.strong_count() > 0);
        }
        Look { forms }
    }

    /// Looks, reports, and remembers the look for the next report's `changed`.
    pub fn report(&mut self, name: &str, items: &[Item]) -> Report {
        let start = std::time::Instant::now();
        let look = self.look(items);
        let (met, last) = (&mut self.met, &self.last);
        let (mut r, changed) = rayon::join(|| Report::with(name, &look, met), || last.as_ref().map(|last| report::changes(last, &look)));
        if let (Some(last), Some(changed)) = (last, changed) {
            r.changed = changed;
            let was = self.relations.take().unwrap_or_else(|| Report::of(name, last).relations);
            r.changed.extend(report::regrouped(&was, &r.relations));
        }
        self.relations = Some(r.relations.clone());
        self.last = Some(look);
        r.ms = start.elapsed().as_secs_f64() * 1e3;
        r
    }
}
