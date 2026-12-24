//! A glTF file as a prop (docs/design.md: glTF props): its nodes as objects under the prop's root, its materials as node
//! graphs, its card made from its geometry, one of its animations as the prop's own keys. What it holds and mk does not
//! take is named in the card's `stats.left_out`.

mod file;
mod material;
mod mesh;
mod moves;

use crate::pmx::{collider, no_palette};
use crate::propcard::{Source, bounds, make_card, origin_shift};
use anyhow::{Context, Result, anyhow, bail, ensure};
use file::{File, at, items, numbers};
use glam::{DMat3, DMat4, DQuat, DVec3};
use mk_base::np::py_round;
use mk_base::pyjson::Repr;
use mk_build::place::{Cut, layers_of_triangles};
use mk_kit::kit::{Obj, Place};
use mk_kit::{Clock, Kit};
use mk_scene::part::Part;
use serde_json::{Map, Value, json};
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

/// A `[[prop]]` whose card is a glTF file, or a card file whose `source` is one.
#[derive(Clone, Debug)]
pub struct Asked {
    pub name: String,
    pub file: PathBuf,
    /// The card file's keys: they win over the card made here. `size` scales the model, `up`, `origin`, `animation` and
    /// `start` say how it is taken.
    pub own: Map<String, Value>,
    /// The `[[prop]]`'s own.
    pub scale: f64,
    pub origin: Option<String>,
    pub extra: Value,
    pub clock: Clock,
}

/// What the file holds that is not taken, a line each.
#[derive(Default)]
struct Left(BTreeSet<String>);

impl Left {
    fn say(&mut self, what: impl Into<String>) {
        self.0.insert(what.into());
    }
}

/// Where a node stands in its parent, in the prop's axes.
#[derive(Clone, Copy, Debug)]
struct Stand {
    loc: DVec3,
    rot: DQuat,
    scale: DVec3,
}

impl Stand {
    fn matrix(&self) -> DMat4 {
        DMat4::from_scale_rotation_translation(self.scale, self.rot, self.loc)
    }
}

/// From the file's axes and measure to the prop's: Z up and metres.
#[derive(Clone, Copy)]
struct Axes {
    /// The file is Y up, as glTF says (else Z up already).
    y_up: bool,
    scale: f64,
}

impl Axes {
    /// A direction, or a place before its scale.
    fn turned(self, [x, y, z]: [f64; 3]) -> DVec3 {
        if self.y_up { DVec3::new(x, -z, y) } else { DVec3::new(x, y, z) }
    }
    fn place(self, v: [f64; 3]) -> DVec3 {
        self.turned(v) * self.scale
    }
    fn turn(self, [x, y, z, w]: [f64; 4]) -> DQuat {
        let v = self.turned([x, y, z]);
        DQuat::from_xyzw(v.x, v.y, v.z, w).normalize()
    }
    fn size(self, [x, y, z]: [f64; 3]) -> DVec3 {
        if self.y_up { DVec3::new(x, z, y) } else { DVec3::new(x, y, z) }
    }
}

/// One node of the file.
struct Node {
    parent: Option<usize>,
    /// In the scene that is shown.
    shown: bool,
    stand: Stand,
    /// Where it stands in the file.
    world: DMat4,
    /// The mesh it shows; with the node's own number when a skin bends it.
    mesh: Option<(usize, Option<usize>)>,
}

/// The model's nodes, each after its parent in `order`.
struct Nodes {
    all: Vec<Node>,
    order: Vec<usize>,
}

/// Where a node says it stands.
fn stand(n: &Value, name: &str, axes: Axes, left: &mut Left) -> Stand {
    if let Some(m) = numbers::<16>(&n["matrix"]) {
        let m = DMat4::from_cols_array(&m);
        let (s, r, t) = m.to_scale_rotation_translation();
        if !DMat4::from_scale_rotation_translation(s, r, t).abs_diff_eq(m, 1e-4 * s.abs().max_element().max(1e-9)) {
            left.say(format!("node {}: the shear of its matrix", name.repr()));
        }
        return Stand { loc: axes.place(t.to_array()), rot: axes.turn(r.to_array()), scale: axes.size(s.to_array()) };
    }
    Stand {
        loc: axes.place(numbers(&n["translation"]).unwrap_or_default()),
        rot: axes.turn(numbers(&n["rotation"]).unwrap_or([0.0, 0.0, 0.0, 1.0])),
        scale: axes.size(numbers(&n["scale"]).unwrap_or([1.0; 3])),
    }
}

fn nodes(f: &File, axes: Axes, left: &mut Left) -> Result<Nodes> {
    let of = &f.doc["nodes"];
    let mut all: Vec<Node> = items(of)
        .enumerate()
        .map(|(i, n)| Node {
            parent: None,
            shown: false,
            stand: stand(n, &name_of(n, "node", i), axes, left),
            world: DMat4::IDENTITY,
            mesh: at(&n["mesh"]).map(|m| (m, at(&n["skin"]).map(|_| i))),
        })
        .collect();
    for (i, n) in items(of).enumerate() {
        for c in items(&n["children"]).filter_map(at) {
            all.get_mut(c).with_context(|| format!("node {i} has a child {c}, which is not there"))?.parent = Some(i);
        }
    }
    let scenes = items(&f.doc["scenes"]).count();
    let shown = at(&f.doc["scene"]).unwrap_or(0);
    let roots: Vec<usize> = if scenes > 0 {
        items(&f.doc["scenes"][shown]["nodes"]).filter_map(at).collect()
    } else {
        (0..all.len()).filter(|&i| all[i].parent.is_none()).collect()
    };
    if scenes > 1 {
        left.say(format!("{} of its {scenes} scenes: the one it opens with is taken", scenes - 1));
    }
    let (mut order, mut todo) = (Vec::with_capacity(all.len()), roots);
    todo.reverse();
    while let Some(i) = todo.pop() {
        let n = all.get(i).with_context(|| format!("its scene shows node {i}, which is not there"))?;
        ensure!(!n.shown, "its nodes hang from each other in a ring");
        let world = n.parent.map_or(DMat4::IDENTITY, |p| all[p].world) * n.stand.matrix();
        (all[i].shown, all[i].world) = (true, world);
        order.push(i);
        let children: Vec<usize> = items(&of[i]["children"]).filter_map(at).collect();
        todo.extend(children.into_iter().rev());
    }
    Ok(Nodes { all, order })
}

/// A record's name, or its kind and number.
fn name_of(v: &Value, kind: &str, i: usize) -> String {
    v["name"].as_str().filter(|n| !n.is_empty()).map_or_else(|| format!("{kind}{i}"), str::to_owned)
}

/// The names given so far under the prop's own: `<prop>_<name>`, a name that starts so kept as it is.
struct Names<'a> {
    prop: &'a str,
    given: BTreeSet<String>,
}

impl Names<'_> {
    fn of(&mut self, name: &str) -> String {
        let own = name.strip_prefix(self.prop).is_some_and(|r| r.starts_with('_'));
        let new = if own { name.to_owned() } else { format!("{}_{name}", self.prop) };
        let free = (0..).map(|i| if i == 0 { new.clone() } else { format!("{new}.{i:03}") }).find(|n| !self.given.contains(n));
        let new = free.expect("a free number");
        self.given.insert(new.clone());
        new
    }
}

pub fn make(of: &Asked) -> Result<Part> {
    model(of).map_err(|e| anyhow!("prop {}: {}: {e:#}", of.name.repr(), of.file.display()))
}

fn model(of: &Asked) -> Result<Part> {
    let f = File::open(&of.file)?;
    let own = |k: &str| of.own.get(k).filter(|v| !v.is_null());
    let word = |k: &str, or: &'static str| match own(k) {
        None => Ok(or),
        Some(v) => v.as_str().ok_or_else(|| anyhow!("the card's {k} = {}: a word", v.repr())),
    };
    let y_up = match word("up", "Y")? {
        "Y" => true,
        "Z" => false,
        u => bail!("the card's up = {}: \"Y\" (as glTF says) or \"Z\"", u.repr()),
    };
    let origin = of.origin.as_deref().map_or_else(|| word("origin", "floor_center"), Ok)?;
    let mut left = Left::default();

    // as the file has it, measured before its size is known
    let mut axes = Axes { y_up, scale: 1.0 };
    let as_is = nodes(&f, axes, &mut left)?;
    let shapes = mesh::read(&f, &as_is, axes, &mut left)?;
    let mut tris = shapes.triangles(&as_is);
    ensure!(!tris.is_empty(), "it has no triangles");
    let (lo, hi) = bounds(&tris)?;
    axes.scale = of.scale * scale_to(own("size"), hi - lo)?;
    let shift = origin_shift(lo * axes.scale, hi * axes.scale, origin)?;
    tris.iter_mut().flatten().for_each(|p| *p = *p * axes.scale + shift);
    let nodes = nodes(&f, axes, &mut left)?;

    let mut kit = Kit::for_prop(&of.name, of.clock, no_palette()?);
    let mut names = Names { prop: &of.name, given: BTreeSet::from([of.name.clone()]) };
    let mut paints = material::Paints::new(&f);
    let mut objects: HashMap<usize, Obj> = HashMap::new();
    let mut made: HashMap<(usize, Option<usize>), Obj> = HashMap::new();
    for &i in &nodes.order {
        let (n, node) = (&f.doc["nodes"][i], &nodes.all[i]);
        let name = names.of(&name_of(n, "node", i));
        let parent = node.parent.and_then(|p| objects.get(&p).copied()).unwrap_or(kit.root);
        let mut stand = node.stand;
        if node.parent.is_none() {
            stand.loc += shift;
        }
        let o = match node.mesh.filter(|k| shapes.of(*k).is_some()) {
            None => kit.empty(&name, parent, "PLAIN_AXES", 0.05, [0.0; 3]),
            Some(key) => match made.get(&key) {
                Some(first) => kit.instance(&name, *first, parent, [0.0; 3]),
                None => {
                    let shape = shapes.of(key).expect("asked above");
                    let o = shape.put(&mut kit, &name, parent, &mut names, &mut paints, axes, &mut left)?;
                    made.insert(key, o);
                    o
                }
            },
        };
        objects.insert(i, o);
        // a skinned mesh stands where its bones put it, wherever its node is
        if matches!(node.mesh, Some((_, Some(_)))) {
            kit.parent(o, kit.root);
            stand = Stand { loc: shift, rot: DQuat::IDENTITY, scale: DVec3::ONE };
        }
        kit.place(o, Place { loc: stand.loc.to_array(), rot: [0.0; 3], scale: stand.scale.to_array() });
        kit.quat(o, [stand.rot.w, stand.rot.x, stand.rot.y, stand.rot.z]);
        for (k, what) in [("camera", "its camera"), ("weights", "its own weights of its mesh's morphs")] {
            if !n[k].is_null() {
                left.say(format!("node {}: {what}", name_of(n, "node", i).repr()));
            }
        }
    }
    let start = match own("start") {
        None => 0.0,
        Some(v) => v.as_f64().ok_or_else(|| anyhow!("the card's start = {}: a second of the film", v.repr()))?,
    };
    moves::key(&mut kit, &f, &moves::Of { nodes: &nodes, objects: &objects, axes, shift, clip: own("animation"), start }, &mut left)?;
    for e in f.others() {
        left.say(format!("the extension {e}"));
    }

    let source = of.file.to_string_lossy();
    let card = Source {
        kind: "gltf",
        name: &of.name,
        source: &source,
        parts: &[],
        armature: None,
        front: "-Y",
        origin,
    };
    let (mut card, forms) = make_card(&card, &tris, &[])?;
    if own("colliders").is_none() {
        card["colliders"] = forms.iter().enumerate().map(|(i, s)| collider(&mut kit, &of.name, i, s)).collect();
    }
    card["materials"] = paints.names().into();
    card["stats"]["scale"] = axes.scale.into();
    card["stats"]["left_out"] = left.0.into_iter().collect();
    for (k, v) in of.own.iter().filter(|(k, _)| *k != "size") {
        card[k] = v.clone();
    }
    mk_kit::request::merge_extra(&mut card, &of.extra);
    let mut part = kit.finish(card)?;
    let layers: Vec<[f64; 6]> = layers_of_triangles(&tris, &[], &Cut::default())
        .iter()
        .map(|l| [l.z0, l.z1, l.lo.x, l.lo.y, l.hi.x, l.hi.y].map(|x| py_round(x, 5)))
        .collect();
    let (lo, hi) = bounds(&tris)?;
    part.meta.measure = json!({"local_bounds": [lo.to_array(), hi.to_array()], "local_layers": layers});
    Ok(part)
}

/// What brings a model of the size `is` to a card's `size`: by the longest side it gives, the model's proportions kept.
fn scale_to(size: Option<&Value>, is: DVec3) -> Result<f64> {
    let Some(v) = size else { return Ok(1.0) };
    let side = |i: usize| v[i].as_f64().filter(|s| *s > 0.0);
    let given = v.as_array().filter(|a| a.len() == 3 && a.iter().all(|s| s.is_null() || s.as_f64().is_some_and(|s| s >= 0.0)));
    let long = given.and_then(|_| (0..3).filter_map(|i| Some((side(i)?, is[i]))).max_by(|a, b| a.0.total_cmp(&b.0)));
    let (want, have) = long.with_context(|| format!("the card's size = {}: [width, depth, height] in metres, null for a side that follows", v.repr()))?;
    ensure!(have > 1e-9, "the card's size gives a side the model has none of");
    // a size written down from the model itself
    Ok(if (want / have - 1.0).abs() < 2e-3 { 1.0 } else { want / have })
}

/// Whether a card's file is a glTF file.
pub fn is_gltf(p: &Path) -> bool {
    p.extension().is_some_and(|e| e.eq_ignore_ascii_case("glb") || e.eq_ignore_ascii_case("gltf"))
}

/// The upper left of a matrix.
fn linear(m: &DMat4) -> DMat3 {
    DMat3::from_mat4(*m)
}
