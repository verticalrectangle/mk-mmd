//! Which datablocks a record names, and which objects an object's evaluation reads.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use mkr_rig::scene::{AnimData, Constraint, CurveData, IdRef, Kind, Mesh, NlaStrip, Object, Refer, Scene as Doc};

use crate::ids::{Slots, data_kind, id_type};

type Follow<'f> = &'f dyn Fn(&str, &str) -> Refer;

/// `name` of `id_type` after `f`.
fn follow(name: &mut Option<String>, id_type: &str, f: Follow) {
    if let Some(n) = name {
        match f(id_type, n) {
            Refer::Keep => {}
            Refer::Name(new) => *n = new,
            Refer::Clear => *name = None,
        }
    }
}
fn hit(name: &Option<String>, id_type: &str, f: Follow) -> bool {
    name.as_deref().is_some_and(|n| f(id_type, n) != Refer::Keep)
}

fn constraints(o: &Object) -> impl Iterator<Item = &Constraint> {
    o.constraints.iter().chain(o.pose.iter().flat_map(|p| p.bones.iter().flat_map(|b| &b.constraints)))
}

/// Whether [`follow_object`] would change it.
pub(crate) fn object_refers(o: &Object, f: Follow) -> bool {
    let g = |i: &IdRef| f(&i.id_type, &i.name);
    hit(&o.parent, "OBJECT", f)
        || data_kind(&o.kind).is_some_and(|k| hit(&o.data, id_type(k), f))
        || o.collections.iter().any(|c| f("COLLECTION", c) != Refer::Keep)
        || o.material_slots.iter().any(|s| hit(&s.material, "MATERIAL", f))
        || o.props.0.refers(&g)
        || o.custom.0.refers(&g)
        || o.modifiers.iter().any(|m| m.props.0.refers(&g) || m.custom.0.refers(&g))
        || constraints(o).any(|c| hit(&c.target, "OBJECT", f) || c.props.0.refers(&g))
        || o.pose.iter().any(|p| p.bones.iter().any(|b| b.custom.0.refers(&g)))
}

/// Every datablock an object names, followed through `f` (its `id_type` and name).
pub(crate) fn follow_object(o: &mut Object, f: Follow) {
    let g = |i: &IdRef| f(&i.id_type, &i.name);
    follow(&mut o.parent, "OBJECT", f);
    if let Some(k) = data_kind(&o.kind) {
        follow(&mut o.data, id_type(k), f);
    }
    o.collections = std::mem::take(&mut o.collections).into_iter().filter_map(|c| kept(c, "COLLECTION", f)).collect();
    o.material_slots.iter_mut().for_each(|s| follow(&mut s.material, "MATERIAL", f));
    o.props.0.refer(&g);
    o.custom.0.refer(&g);
    for m in &mut o.modifiers {
        m.props.0.refer(&g);
        m.custom.0.refer(&g);
    }
    let mut con = |c: &mut Constraint| {
        follow(&mut c.target, "OBJECT", f);
        c.props.0.refer(&g);
    };
    o.constraints.iter_mut().for_each(&mut con);
    for b in o.pose.iter_mut().flat_map(|p| &mut p.bones) {
        b.constraints.iter_mut().for_each(&mut con);
        b.custom.0.refer(&g);
    }
}

/// A name in a list: `None` when it is gone.
pub(crate) fn kept(mut n: String, id_type: &str, f: Follow) -> Option<String> {
    match f(id_type, &n) {
        Refer::Keep => Some(n),
        Refer::Name(new) => {
            n = new;
            Some(n)
        }
        Refer::Clear => None,
    }
}

/// Every strip of `strips`, a meta strip's own too.
pub(crate) fn each_strip<'a>(strips: &'a [NlaStrip], f: &mut dyn FnMut(&'a NlaStrip)) {
    for s in strips {
        f(s);
        each_strip(&s.strips, f);
    }
}
pub(crate) fn each_strip_mut(strips: &mut [NlaStrip], f: &mut dyn FnMut(&mut NlaStrip)) {
    for s in strips {
        f(s);
        each_strip_mut(&mut s.strips, f);
    }
}

pub(crate) fn anim_refers(a: &AnimData, f: Follow) -> bool {
    let mut hits = hit(&a.action, "ACTION", f);
    for t in &a.nla_tracks {
        each_strip(&t.strips, &mut |s| {
            hits |= hit(&s.action, "ACTION", f) || s.props.0.refers(&|i: &IdRef| f(&i.id_type, &i.name))
        });
    }
    hits || a.drivers.iter().flat_map(|d| &d.variables).flat_map(|v| &v.targets).any(|t| {
        t.id.as_ref().is_some_and(|i| f(&i.id_type, &i.name) != Refer::Keep)
    })
}
/// The datablocks animation data names (not its owner).
pub(crate) fn follow_anim(a: &mut AnimData, f: Follow) {
    follow(&mut a.action, "ACTION", f);
    for t in &mut a.nla_tracks {
        each_strip_mut(&mut t.strips, &mut |s| {
            follow(&mut s.action, "ACTION", f);
            s.props.0.refer(&|i: &IdRef| f(&i.id_type, &i.name));
        });
    }
    for t in a.drivers.iter_mut().flat_map(|d| &mut d.variables).flat_map(|v| &mut v.targets) {
        if let Some(i) = &mut t.id {
            match f(&i.id_type, &i.name) {
                Refer::Keep => {}
                Refer::Name(n) => i.name = n,
                Refer::Clear => t.id = None,
            }
        }
    }
}

/// The objects' dependencies, by slot, while no record changes what it names.
#[derive(Default)]
pub(crate) struct Graph {
    /// What an object's evaluation reads directly: its parent, the objects its constraints, its bones' and its
    /// modifiers name, those its drivers, its data's, its shape keys' and its materials' read.
    pub reads: Vec<Vec<u32>>,
    /// Those that read it.
    pub readers: Vec<Vec<u32>>,
    /// Those that need it evaluated even on a frame its key hides it: its children, those with a constraint aimed at
    /// it, those a transform variable of whose own drivers reads it.
    pub needers: Vec<Vec<u32>>,
    /// Read by a transform variable of a driver on other data.
    pub needed: HashSet<u32>,
    pub children: Vec<Vec<u32>>,
}

/// What an object's record names, by slot.
#[derive(PartialEq)]
struct Names {
    parent: Option<u32>,
    /// Its parent and what its constraints and its bones' name.
    held: Vec<u32>,
    /// With what its modifiers and the drivers of its own, its data and its materials read; not itself.
    reads: Vec<u32>,
}

/// What a [`Graph`] is made of, and the records it was read from.
pub(crate) struct Basis {
    slots: Arc<Slots>,
    objects: Vec<Arc<Object>>,
    meshes: Vec<Arc<Mesh>>,
    curves: Vec<Arc<CurveData>>,
    anim: Vec<Arc<AnimData>>,
    names: Vec<Names>,
    /// What each datablock's drivers read, by the owner's collection and name.
    driven: HashMap<String, HashMap<String, Vec<u32>>>,
    /// (Read by a transform variable of an object's own drivers, that object).
    needs: Vec<(u32, u32)>,
    needed: HashSet<u32>,
}

impl Basis {
    pub fn new(doc: &Doc, slots: &Arc<Slots>) -> Basis {
        let slot = |name: &str| doc.index_of::<Object>(name).map(|i| slots.of[i]);
        let mut b = Basis {
            slots: slots.clone(),
            objects: doc.objects.clone(),
            meshes: doc.meshes.clone(),
            curves: doc.curves.clone(),
            anim: doc.anim.clone(),
            names: Vec::new(),
            driven: HashMap::new(),
            needs: Vec::new(),
            needed: HashSet::new(),
        };
        for a in &doc.anim {
            let own = &a.owner;
            let is_object = own.collection == "objects" && own.embedded.is_none();
            for v in a.drivers.iter().flat_map(|d| &d.variables) {
                let transform = match v.kind.as_str() {
                    "TRANSFORMS" => 1,
                    "ROTATION_DIFF" | "LOC_DIFF" => 2,
                    _ => 0,
                };
                for (i, t) in v.targets.iter().enumerate() {
                    let Some(s) = t.id.as_ref().filter(|i| i.id_type == "OBJECT").and_then(|i| slot(&i.name)) else { continue };
                    b.driven.entry(own.collection.clone()).or_default().entry(own.name.clone()).or_default().push(s);
                    if i < transform {
                        match slot(&own.name).filter(|_| is_object) {
                            Some(o) => b.needs.push((s, o)),
                            None => {
                                b.needed.insert(s);
                            }
                        }
                    }
                }
            }
        }
        b.names = (0..doc.objects.len()).map(|i| b.names_of(doc, i)).collect();
        b
    }

    fn names_of(&self, doc: &Doc, i: usize) -> Names {
        let slot = |name: &str| doc.index_of::<Object>(name).map(|i| self.slots.of[i]);
        let o = &doc.objects[i];
        let parent = o.parent.as_deref().and_then(slot);
        let mut held: Vec<u32> = parent.into_iter().collect();
        let mut last = None;
        for c in constraints(o) {
            c.props.0.each_ref(&mut |i| {
                if i.id_type == "OBJECT" && last != Some(&i.name) {
                    last = Some(&i.name);
                    held.extend(slot(&i.name));
                }
            });
            if let Some(t) = &c.target {
                if last != Some(t) {
                    held.extend(slot(t));
                }
            }
        }
        held.sort_unstable();
        held.dedup();
        let mut reads = held.clone();
        for m in &o.modifiers {
            m.props.0.each_ref(&mut |i| if i.id_type == "OBJECT" { reads.extend(slot(&i.name)) });
            m.custom.0.each_ref(&mut |i| if i.id_type == "OBJECT" { reads.extend(slot(&i.name)) });
        }
        if !self.driven.is_empty() {
            let mut drivers = |c: &str, n: &str| reads.extend(self.driven.get(c).and_then(|d| d.get(n)).into_iter().flatten());
            drivers("objects", &o.name);
            let mut materials: Vec<&str> = o.material_slots.iter().filter_map(|s| s.material.as_deref()).collect();
            if let (Some(k), Some(d)) = (data_kind(&o.kind), o.data.as_deref()) {
                drivers(collection_of(k), d);
                match k {
                    Kind::Mesh => {
                        if let Ok(m) = doc.mesh(d) {
                            materials.extend(m.materials.iter().flatten().map(String::as_str));
                            if let Some(k) = &m.shape_keys {
                                drivers("shape_keys", k);
                            }
                        }
                    }
                    Kind::Curve => {
                        if let Ok(c) = doc.curve(d) {
                            materials.extend(c.materials.iter().flatten().map(String::as_str));
                        }
                    }
                    _ => {}
                }
            }
            for m in materials {
                drivers("materials", m);
            }
        }
        reads.sort_unstable();
        reads.dedup();
        let me = self.slots.of[i];
        reads.retain(|&x| x != me);
        Names { parent, held, reads }
    }

    /// Brings it to `doc`; whether its graph is another.
    pub fn follow(&mut self, doc: &Doc, slots: &Arc<Slots>) -> bool {
        /// Takes over the new records; whether all of them say the same.
        fn all<T>(was: &mut [Arc<T>], now: &[Arc<T>], same: impl Fn(&T, &T) -> bool) -> bool {
            was.len() == now.len()
                && was.iter_mut().zip(now).filter(|(a, b)| !Arc::ptr_eq(a, b)).all(|(a, b)| {
                    let is = same(a, b);
                    a.clone_from(b);
                    is
                })
        }
        fn read(a: &AnimData) -> impl Iterator<Item = (&str, usize, Option<&IdRef>)> {
            let vars = a.drivers.iter().flat_map(|d| &d.variables);
            vars.flat_map(|v| v.targets.iter().enumerate().map(|(i, t)| (v.kind.as_str(), i, t.id.as_ref())))
        }
        let changed: Vec<usize> =
            self.objects.iter().zip(&doc.objects).enumerate().filter(|(_, (a, b))| !Arc::ptr_eq(a, b)).map(|(i, _)| i).collect();
        let stands = Arc::ptr_eq(&self.slots, slots)
            && all(&mut self.objects, &doc.objects, |a, b| a.name == b.name)
            && all(&mut self.meshes, &doc.meshes, |a, b| (&a.name, &a.materials, &a.shape_keys) == (&b.name, &b.materials, &b.shape_keys))
            && all(&mut self.curves, &doc.curves, |a, b| (&a.name, &a.materials) == (&b.name, &b.materials))
            && all(&mut self.anim, &doc.anim, |a, b| a.owner == b.owner && read(a).eq(read(b)));
        if !stands {
            *self = Basis::new(doc, slots);
            return true;
        }
        let mut other = false;
        for i in changed {
            let names = self.names_of(doc, i);
            other |= names != self.names[i];
            self.names[i] = names;
        }
        other
    }

    pub fn graph(&self) -> Graph {
        let n = self.slots.at.len();
        let mut g = Graph {
            reads: vec![vec![]; n],
            readers: vec![vec![]; n],
            needers: vec![vec![]; n],
            children: vec![vec![]; n],
            needed: self.needed.clone(),
        };
        for &(s, o) in &self.needs {
            g.needers[s as usize].push(o);
        }
        for (names, &me) in self.names.iter().zip(&self.slots.of) {
            if let Some(p) = names.parent {
                g.children[p as usize].push(me);
            }
            for &x in &names.held {
                g.needers[x as usize].push(me);
            }
            for &x in &names.reads {
                g.readers[x as usize].push(me);
            }
            g.reads[me as usize].clone_from(&names.reads);
        }
        g
    }
}

impl Graph {
    /// `from` and everything reached from them over `edges`.
    pub fn reach(edges: &[Vec<u32>], from: impl IntoIterator<Item = u32>) -> HashSet<u32> {
        let mut out = HashSet::new();
        let mut todo: Vec<u32> = from.into_iter().collect();
        while let Some(x) = todo.pop() {
            if out.insert(x) {
                todo.extend(edges.get(x as usize).into_iter().flatten().filter(|y| !out.contains(y)));
            }
        }
        out
    }
}

pub(crate) fn collection_of(k: Kind) -> &'static str {
    match k {
        Kind::Object => "objects",
        Kind::Armature => "armatures",
        Kind::Mesh => "meshes",
        Kind::ShapeKeys => "shape_keys",
        Kind::Curve => "curves",
        Kind::Camera => "cameras",
        Kind::Light => "lights",
        Kind::Action => "actions",
        Kind::Collection => "collections",
        Kind::World => "worlds",
        Kind::Material => "materials",
    }
}
