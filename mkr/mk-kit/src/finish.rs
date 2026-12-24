//! The end of a part's making (`part_dump.dump` and the functions of `bake_lit` it calls): its datablocks as the merge
//! takes them, its meshes, their drawable arrays with what their materials read, its materials' and images' records,
//! and what placement measures. Grade A for choices and orders, B for the numbers.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex, PoisonError, Weak};

use anyhow::{Result, bail, ensure};
use glam::DVec3;
use mk_base::exact;
use mk_base::np::py_round;
use mk_base::xf::Matrix4;
use mk_build::place::{Cut, layers_of_triangles};
use mk_geo::finish::{Column, Stored};
use mk_mat::reads::{Reads, nodes};
use mk_scene::part::{Blob as Capture, Lit, Part, PartMeta, Picture};
use mk_scene::{
    Attribute, AttributeData, CurveData, Data, Domain, FCurveId, Fragment, KeysId, Light, Material, Mesh, MeshData, MeshId,
    Modifier, Object, OwnKeys, PartCollection, ShapeKeys, Val,
};
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use crate::kit::{Card, Geo, Kit, Mat, Obj, Pixels};

pub(crate) fn finish(mut k: Kit, card: Card) -> Result<Part> {
    k.sc.update()?;
    let mut objects = k.sc.ids::<Object>();
    objects.retain(|&o| o != k.root);
    objects.sort_by(|&a, &b| k.sc[a].name.cmp(&k.sc[b].name));
    objects.insert(0, k.root);
    // what is keyed or driven stands in the records as it is on this frame (a hidden object is not measured)
    for &o in &objects {
        k.sc.object(o);
    }
    for x in k.sc.ids::<ShapeKeys>() {
        k.sc.stored(x);
    }
    for x in k.sc.ids::<Light>() {
        k.sc.stored(x);
    }
    for x in k.sc.ids::<CurveData>() {
        k.sc.stored(x);
    }

    let measure = if k.kind == "prop" { measure(&mut k, &objects)? } else { Value::Null };
    let lit = capture(&mut k, &objects)?;
    let root = k.sc[k.root].name.clone();
    let root_world = k.sc.object(k.root).matrix_world;
    let returns = if k.own_coll {
        json!({"$tuple": [{"$id": ["objects", root]}, {"$id": ["collections", k.sc[k.coll].name]}, card]})
    } else {
        json!({"$tuple": [{"$id": ["objects", root]}, card]})
    };
    let images: Vec<(String, Option<String>)> = lit.images.keys().map(|n| {
        let file = k.pictures.iter().find(|p| p.name == *n).and_then(|p| p.file.as_ref()).map(|f| f.display().to_string());
        (n.clone(), Some(file.unwrap_or_default()))
    }).collect();
    let order = order(&k, &lit);
    let scene = fragment(&mut k, &objects)?;
    let meshes = meshes(&mut k, &objects)?;
    let world = k.world.map(|w| k.sc.stored(w).clone());
    Ok(Part {
        meta: PartMeta {
            kind: k.kind.into(),
            name: k.name.clone(),
            key: String::new(),
            root: Some(root),
            root_world: Some(root_world),
            materials_by_name: true,
            order,
            images,
            material_ids: Vec::new(),
            returns,
            effects: Vec::new(),
            apart: false,
            follows: k.follows,
            card,
            measure,
            report: Value::Null,
        },
        scene,
        meshes,
        dumps: Vec::new(),
        lit: Some(Arc::new(lit)),
        folder: None,
        world,
        settings: k.settings,
    })
}

/// Every kind's names in the order they were made.
fn order(k: &Kit, lit: &Lit) -> Vec<(String, Vec<String>)> {
    macro_rules! of {
        ($t:ty) => {
            k.sc.made::<$t>().into_iter().map(|i| k.sc[i].name.clone()).collect()
        };
    }
    let own = k.own_collections().into_iter().map(|c| k.sc[c].name.clone()).collect();
    [
        ("objects", of!(Object)), ("armatures", of!(mk_scene::Armature)), ("meshes", of!(Mesh)),
        ("shape_keys", of!(ShapeKeys)), ("curves", of!(CurveData)), ("cameras", of!(mk_scene::Camera)),
        ("lights", of!(Light)), ("actions", of!(mk_scene::Action)), ("collections", own),
        ("materials", of!(Material)), ("node_groups", lit.groups.keys().cloned().collect()),
        ("images", lit.images.keys().cloned().collect()),
    ].map(|(k, v)| (k.to_owned(), v)).into()
}

// ---------------------------------------------------------------------------------------------------- what placement reads
/// `place.local_bounds` and `local_layers`: the shown geometry under the root, in its frame.
fn measure(k: &mut Kit, objects: &[Obj]) -> Result<Value> {
    let Some(inv) = k.sc.world(k.root)?.inverted() else { bail!("{}: its root is scaled to nothing", k.name) };
    let inv64 = inv.to_f64();
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    let mut loose = Vec::new();
    let mut solid: Vec<(&Stored, [[f64; 4]; 4])> = Vec::new();
    let mut shown = Vec::with_capacity(objects.len());
    for &o in &objects[1..] {
        let x = &k.sc[o];
        let drawn = matches!(x.kind.as_str(), "MESH" | "CURVE") && !x.hide_render;
        // what hangs from the root; a thing that follows it by a constraint alone is not placed by its size
        let hangs = std::iter::successors(Some(o), |&o| k.sc[o].parent.as_deref().and_then(|p| k.find(p))).any(|o| o == k.root);
        if drawn && hangs && !x.custom.0.get("mk_collider").is_some_and(truthy) {
            let bounds = match k.by_box.get(&o) {
                Some([a, b]) => std::array::from_fn(|i| std::array::from_fn(|j| (if i >> j & 1 == 0 { a[j] } else { b[j] }) as f32)),
                None => k.sc.bounds(o)?,
            };
            shown.push((o, k.sc.world(o)?, bounds));
        }
    }
    let k = &*k;
    for (o, world, bounds) in shown {
        let m: Matrix4 = inv * world;
        for c in bounds {
            let p = m * mk_base::xf::Vector3::from(c);
            for i in 0..3 {
                lo[i] = lo[i].min(p.0[i] as f64);
                hi[i] = hi[i].max(p.0[i] as f64);
            }
        }
        let m = exact::mm(&inv64, &world.to_f64());
        let faced = k.mesh_id(o).map(|m| k.geo[&m].stored.get()).filter(|s| s.n_faces() > 0);
        if !k.sc[o].modifiers.is_empty() || faced.is_none() || k.by_box.contains_key(&o) {
            loose.extend(bounds.map(|c| {
                let [x, y, z] = c.map(f64::from);
                let p = exact::mv(&m, &[x, y, z, 1.0]);
                DVec3::new(p[0], p[1], p[2])
            }));
        }
        solid.extend(faced.map(|s| (s, m)));
    }
    let tris: Vec<Vec<[DVec3; 3]>> = solid.par_iter().map(|(s, m)| {
        let turn = std::array::from_fn(|j| std::array::from_fn(|i| m[i][j]));
        let to = DVec3::new(m[0][3], m[1][3], m[2][3]);
        let v: Vec<DVec3> = s.positions.iter().map(|p| DVec3::from_array(exact::vm(&p.as_dvec3().to_array(), &turn)) + to).collect();
        s.triangles.iter().map(|t| t.map(|c| v[s.corner_verts[c as usize] as usize])).collect()
    }).collect();
    let tris = tris.concat();
    if lo[0] > hi[0] {
        (lo, hi) = ([0.0; 3], [0.0; 3]);
    }
    let layers = layers_of_triangles(&tris, &loose, &Cut::default());
    let layers: Vec<[f64; 6]> =
        layers.iter().map(|l| [l.z0, l.z1, l.lo.x, l.lo.y, l.hi.x, l.hi.y].map(|v| py_round(v, 5))).collect();
    Ok(json!({"local_bounds": [lo, hi], "local_layers": layers}))
}

fn truthy(v: &Val) -> bool {
    match v {
        Val::Bool(b) => *b,
        Val::Int(i) => *i != 0,
        Val::Num(x) => *x != 0.0,
        Val::Null => false,
        _ => true,
    }
}

// ---------------------------------------------------------------------------------------------------- the datablocks
/// Blender's box of a curve object before a view is drawn: its points grown by their radii (1 unless told), not its tube.
fn points_box(k: &Kit, o: Obj) -> Option<[[f32; 3]; 8]> {
    let Some(mk_scene::Data::Curve(c)) = k.sc.data(o) else { return None };
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    let mut take = |p: &[f64], r: f64| (0..3).for_each(|i| (lo[i], hi[i]) = (lo[i].min(p[i] - r), hi[i].max(p[i] + r)));
    for s in &k.sc[c].splines {
        s.points.iter().for_each(|p| take(&p.co, p.radius));
        for p in &s.bezier_points {
            take(&p.co, p.radius);
            take(&p.handle_left, 0.0);
            take(&p.handle_right, 0.0);
        }
    }
    let [l, h] = [lo, hi].map(|p| p.map(|x| x as f32));
    (l[0] <= h[0]).then(|| {
        [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0], [1, 0, 0], [1, 0, 1], [1, 1, 1], [1, 1, 0]].map(|c| std::array::from_fn(|i| if c[i] == 1 { h[i] } else { l[i] }))
    })
}

fn fragment(k: &mut Kit, objects: &[Obj]) -> Result<Fragment> {
    let mut f = Fragment::default();
    let its = k.own_collections();
    let sc = &mut k.sc;
    for &o in objects {
        let mut x = sc.object(o).clone();
        // a keyed one stands in the record as it is on this frame, in both its places
        for (name, on) in [("hide_render", x.hide_render), ("hide_viewport", x.hide_viewport)] {
            if x.props.0.contains_key(name) {
                x.props.0.set(name, on);
            }
        }
        f.objects.push(x);
    }
    for i in sc.ids::<Light>() {
        sc.stored(i);
    }
    for i in sc.ids::<CurveData>() {
        sc.stored(i);
    }
    macro_rules! all {
        ($t:ty) => {
            sc.made::<$t>().into_iter().map(|i| sc[i].clone()).collect()
        };
    }
    f.armatures = all!(mk_scene::Armature);
    f.meshes = all!(Mesh);
    f.shape_keys = all!(ShapeKeys);
    f.curves = all!(CurveData);
    f.cameras = all!(mk_scene::Camera);
    f.lights = all!(Light);
    f.materials = all!(Material);
    f.actions = all!(mk_scene::Action);
    f.anim = sc.anims().cloned().collect();

    // the curves the actions and the drivers name, numbered from 0
    let mut at: HashMap<usize, usize> = HashMap::new();
    let mut curves = Vec::new();
    let mut take = |i: &mut usize| {
        *i = *at.entry(*i).or_insert_with(|| {
            let id: FCurveId = sc.curve_id(*i);
            let mut c = sc[id].clone();
            if c.own.is_none() {
                c.set_own(OwnKeys::default());
            }
            curves.push(c);
            curves.len() - 1
        });
    };
    f.actions.iter_mut().flat_map(|a| &mut a.fcurves).for_each(&mut take);
    for a in &mut f.anim {
        ensure!(a.nla_tracks.is_empty(), "{}: NLA strips in a library part are not ported yet", a.owner.name);
        a.drivers.iter_mut().for_each(|d| take(&mut d.fcurve));
    }
    f.fcurves = curves;

    // the collections its objects are in: the stage's, and a set's own under it
    let named: HashSet<&str> = f.objects.iter().map(|o| o.name.as_str()).collect();
    for i in sc.ids::<mk_scene::Collection>() {
        let mut c = sc[i].clone();
        let own = its.contains(&i);
        c.objects.retain(|o| named.contains(o.as_str()));
        if own || !c.objects.is_empty() {
            f.collections.push(PartCollection { collection: c, own, layer_collection: None });
        }
    }
    f.collections.sort_by(|a, b| a.collection.name.cmp(&b.collection.name));
    Ok(f)
}

/// The rest meshes, by object.
fn meshes(k: &mut Kit, objects: &[Obj]) -> Result<Vec<(String, Arc<MeshData>)>> {
    let mut at: HashMap<MeshId, usize> = HashMap::new();
    let (mut todo, mut whose) = (Vec::new(), Vec::new());
    for &o in objects {
        let Some(m) = k.mesh_id(o) else { continue };
        if !at.contains_key(&m) {
            at.insert(m, todo.len());
            let keys = k.sc.geometry(o)?.shape_keys.clone();
            todo.push((k.geo.remove(&m).expect("a mesh the kit made"), keys, k.sc[m].materials.clone()));
        }
        whose.push((k.sc[o].name.clone(), at[&m]));
    }
    let made: Vec<Arc<MeshData>> = todo.into_par_iter().map(|(geo, keys, mats)| Arc::new(mesh_data(geo, keys, mats))).collect();
    Ok(whose.into_iter().map(|(name, i)| (name, made[i].clone())).collect())
}

fn mesh_data(geo: Geo, shape_keys: Vec<(String, Vec<[f32; 3]>)>, materials: Vec<Option<String>>) -> MeshData {
    let s = geo.stored.take();
    let mut attributes = geo.attributes;
    let flags = |v: &[bool]| AttributeData::Bool(v.iter().map(|&b| b as u8).collect());
    if s.sharp_edges.contains(&true) {
        attributes.push(Attribute { name: "sharp_edge".into(), domain: Domain::Edge, data: flags(&s.sharp_edges) });
    }
    if s.smooth.contains(&false) {
        let flat: Vec<bool> = s.smooth.iter().map(|b| !b).collect();
        attributes.push(Attribute { name: "sharp_face".into(), domain: Domain::Face, data: flags(&flat) });
    }
    MeshData {
        deform_offsets: vec![0; s.positions.len() + 1],
        positions: s.positions.into_iter().map(|p| p.to_array()).collect(),
        edges: s.edges,
        corner_verts: s.corner_verts,
        corner_edges: s.corner_edges,
        face_offsets: s.face_offsets,
        triangles: s.triangles,
        triangle_faces: s.triangle_faces,
        material_index: s.material_index.into_iter().map(i32::from).collect(),
        corner_normals: s.corner_normals.into_iter().map(|n| n.to_array()).collect(),
        custom_normals: s.custom.is_some(),
        shape_keys,
        uv: geo.uv,
        attributes,
        materials,
        ..MeshData::default()
    }
}

// ---------------------------------------------------------------------------------------------------- the bake's capture
/// `lit.bin` being written: arrays 16-byte aligned, little-endian.
#[derive(Default)]
struct Blob(Vec<u8>);

impl Blob {
    fn put<T: bytemuck::NoUninit>(&mut self, a: &[T]) -> usize {
        self.0.resize(self.0.len().next_multiple_of(16), 0);
        let at = self.0.len();
        self.0.extend_from_slice(bytemuck::cast_slice(a));
        at
    }
}

const IMAGE_NODES: [&str; 2] = ["TEX_IMAGE", "TEX_ENVIRONMENT"];

fn text<'a>(v: &'a Value, k: &str) -> &'a str {
    v[k].as_str().unwrap_or("")
}

/// The columns a mesh has of what its materials read: by source name, and each key's source.
fn columns(geo: &Geo, reads: &BTreeSet<String>) -> Result<(BTreeMap<String, Column>, Vec<(String, String)>)> {
    let s = geo.stored.get();
    let mut data = BTreeMap::new();
    let mut alias = Vec::new();
    for key in reads {
        let Some((kind, name)) = key.split_once(':') else { continue };
        let name = if name.is_empty() && kind == "uv" { geo.uv.first().map_or("", |u| &u.0) } else { name };
        let col = match kind {
            "uv" | "attr" if geo.uv.iter().any(|u| u.0 == name) => {
                let uv = &geo.uv.iter().find(|u| u.0 == name).expect("just seen").1;
                Some(Column { comp: 2, data: uv.iter().flatten().copied().collect() })
            }
            "attr" | "color" => match geo.attributes.iter().find(|a| a.name == name) {
                Some(a) => per_corner(s, a),
                None if kind == "color" && name.is_empty() => {
                    geo.attributes.iter().find(|a| matches!(a.data, AttributeData::Color(_))).and_then(|a| per_corner(s, a))
                }
                None => None,
            },
            "tangent" => bail!("a material reads the tangents of UV map '{name}': not ported yet"),
            _ => None,
        };
        if let Some(c) = col {
            data.entry(name.to_owned()).or_insert(c);
            alias.push((key.clone(), name.to_owned()));
        }
    }
    Ok((data, alias))
}

/// An attribute's values per corner; `None` for one a material cannot read.
fn per_corner(s: &Stored, a: &Attribute) -> Option<Column> {
    fn spread<const N: usize>(s: &Stored, domain: Domain, get: impl Fn(usize) -> [f32; N]) -> Option<Column> {
        let mut data = Vec::with_capacity(N * s.corner_verts.len());
        match domain {
            Domain::Point => s.corner_verts.iter().for_each(|&v| data.extend(get(v as usize))),
            Domain::Corner => (0..s.corner_verts.len()).for_each(|c| data.extend(get(c))),
            Domain::Face => s.face_offsets.windows(2).enumerate().for_each(|(f, w)| (w[0]..w[1]).for_each(|_| data.extend(get(f)))),
            Domain::Edge => return None,
        }
        Some(Column { comp: N, data })
    }
    match &a.data {
        AttributeData::Float(v) => spread(s, a.domain, |i| [v[i]]),
        AttributeData::Int(v) => spread(s, a.domain, |i| [v[i] as f32]),
        AttributeData::Bool(v) => spread(s, a.domain, |i| [v[i] as f32]),
        AttributeData::Pair(v) => spread(s, a.domain, |i| v[i]),
        AttributeData::Vector(v) => spread(s, a.domain, |i| v[i]),
        AttributeData::Color(v) => spread(s, a.domain, |i| v[i]),
    }
}

/// Why the bake reads an object's mesh on every frame, or `None`: it is still, or bends by its shape keys alone.
fn by_frame(o: &Object) -> Option<String> {
    let mut other: Vec<String> = o.modifiers.iter().filter(|m| shown(m)).map(|m| m.kind.to_lowercase()).collect();
    other.sort();
    other.dedup();
    (!other.is_empty()).then(|| format!("modifiers: {}", other.join(", ")))
}
fn shown(m: &Modifier) -> bool {
    m.props.0.get("show_render").and_then(Val::as_bool).unwrap_or(true) && m.kind != "PARTICLE_SYSTEM"
}

/// The corner fans of a mesh that bends (`core.bend.fans`): each corner's fan, how many, the edges they cross, each
/// corner's next and previous corner in its face.
struct Fans {
    fan: Vec<u32>,
    count: usize,
    smooth_edge: Vec<u32>,
    next: Vec<u32>,
    prev: Vec<u32>,
}

fn fans(s: &Stored) -> Fans {
    let nl = s.corner_verts.len();
    let (mut next, mut prev, mut face) = (vec![0u32; nl], vec![0u32; nl], vec![0u32; nl]);
    for (f, w) in s.face_offsets.windows(2).enumerate() {
        for c in w[0]..w[1] {
            next[c as usize] = if c + 1 == w[1] { w[0] } else { c + 1 };
            prev[c as usize] = if c == w[0] { w[1] - 1 } else { c - 1 };
            face[c as usize] = f as u32;
        }
    }
    let mut users = vec![[u32::MAX; 2]; s.edges.len()];
    let mut n = vec![0u32; s.edges.len()];
    for (c, &e) in s.corner_edges.iter().enumerate() {
        if let Some(u) = users[e as usize].get_mut(n[e as usize] as usize) {
            *u = c as u32;
        }
        n[e as usize] += 1;
    }
    // each corner's fan as its least corner: a union over the edges two smooth faces share
    let mut up: Vec<u32> = (0..nl as u32).collect();
    fn top(up: &mut [u32], mut c: u32) -> u32 {
        while up[c as usize] != c {
            up[c as usize] = up[up[c as usize] as usize];
            c = up[c as usize];
        }
        c
    }
    let mut smooth_edge = vec![0u32; s.edges.len()];
    for (e, &[a, b]) in users.iter().enumerate() {
        let joined = n[e] == 2
            && !s.sharp_edges[e]
            && s.smooth[face[a as usize] as usize]
            && s.smooth[face[b as usize] as usize]
            && s.corner_verts[a as usize] == s.corner_verts[next[b as usize] as usize];
        if !joined {
            continue;
        }
        smooth_edge[e] = 1;
        for (x, y) in [(a, next[b as usize]), (next[a as usize], b)] {
            let (x, y) = (top(&mut up, x), top(&mut up, y));
            up[x.max(y) as usize] = x.min(y);
        }
    }
    let mut number = vec![u32::MAX; nl];
    let mut count = 0;
    let fan = (0..nl as u32).map(|c| {
        let t = top(&mut up, c) as usize;
        if number[t] == u32::MAX {
            number[t] = count;
            count += 1;
        }
        number[t]
    }).collect();
    Fans { fan, count: count as usize, smooth_edge, next, prev }
}

/// A mesh object's drawable arrays, made side by side before they are written.
struct Drawn {
    geo: mk_geo::finish::Captured,
    named: Vec<String>,
    alias: Vec<(String, String)>,
    fans: Option<Fans>,
    morphs: Vec<(usize, String, Vec<[f32; 3]>)>,
}

fn drawn(geo: &Geo, reads: &Reads, slots: usize, keys: Option<(&ShapeKeys, &[(String, Vec<[f32; 3]>)])>) -> Result<Option<Drawn>> {
    let s = geo.stored.get();
    if s.n_faces() == 0 {
        return Ok(None);
    }
    let (data, alias) = columns(geo, &reads.keys)?;
    let (named, mut cols): (Vec<String>, Vec<Column>) = data.into_iter().unzip();
    let fans = keys.map(|_| fans(s));
    if let Some(f) = &fans {
        // two fans are never in one drawable vertex
        cols.push(Column { comp: 1, data: f.fan.iter().map(|&i| i as f32).collect() });
    }
    let mut geo = s.capture(&cols, slots);
    geo.columns.truncate(named.len());
    let mut morphs = Vec::new();
    if let Some((keys, at)) = keys {
        let place = |n: &str| at.iter().find(|k| k.0 == n).map(|k| &k.1);
        for (i, b) in keys.blocks.iter().enumerate() {
            let rel = b.relative_key.as_deref().unwrap_or("");
            if keys.reference_key.as_deref() == Some(&b.name) || b.mute || rel == b.name {
                continue;
            }
            let (Some(p), Some(q)) = (place(&b.name), place(rel)) else { bail!("shape key {}: no positions", b.name) };
            let d = geo.src.iter().map(|&v| {
                let [x, y, z]: [f64; 3] = std::array::from_fn(|i| p[v as usize][i] as f64 - q[v as usize][i] as f64);
                [x as f32, z as f32, -y as f32]
            }).collect();
            morphs.push((i, b.name.clone(), d));
        }
    }
    Ok(Some(Drawn { geo, named, alias, fans, morphs }))
}

fn write(blob: &mut Blob, d: &Drawn) -> Value {
    let g = &d.geo;
    let f32s = |offset: usize, comp: usize| json!({"offset": offset, "comp": comp, "type": "f32"});
    let mut attrs = Map::new();
    attrs.insert("position".into(), f32s(blob.put(&g.positions), 3));
    attrs.insert("normal".into(), f32s(blob.put(&g.normals), 3));
    attrs.insert("generated".into(), f32s(blob.put(&g.generated), 3));
    let at: Vec<Value> = g.columns.iter().map(|c| f32s(blob.put(c), c.len() / g.src.len())).collect();
    for (key, source) in &d.alias {
        let i = d.named.iter().position(|n| n == source).expect("a source just made");
        attrs.insert(key.clone(), at[i].clone());
    }
    let tris = blob.put(&g.triangles);
    let mut out = json!({
        "vertices": g.src.len(), "attributes": attrs, "triangles": {"offset": tris, "count": g.triangles.len()},
        "slots": g.slots, "corners": g.corner.len(), "src": blob.put(&g.src), "corner": blob.put(&g.corner),
        "tri_loops": blob.put(&g.tri_loops), "morphs": null, "bend_static": null,
    });
    if let Some(f) = &d.fans {
        out["bend_static"] = json!({
            "fans": f.count, "edges": f.smooth_edge.len(), "fan": blob.put(&f.fan), "smooth_edge": blob.put(&f.smooth_edge),
            "next": blob.put(&f.next), "prev": blob.put(&f.prev), "edge": 0,
        });
    }
    if !d.morphs.is_empty() {
        let deltas: Vec<[f32; 3]> = d.morphs.iter().flat_map(|m| &m.2).copied().collect();
        out["morphs"] = json!({
            "names": d.morphs.iter().map(|m| &m.1).collect::<Vec<_>>(), "index": d.morphs.iter().map(|m| m.0).collect::<Vec<_>>(),
            "deltas": blob.put(&deltas), "count": d.morphs.len(),
        });
    }
    out
}

fn capture(k: &mut Kit, objects: &[Obj]) -> Result<Lit> {
    let mut boxes = Vec::with_capacity(objects.len());
    for &o in objects {
        let still = k.sc[o].data.is_none() || k.sc[o].kind == "LIGHT";
        boxes.push(if still { [[0.0f32; 3]; 8] } else { k.sc.bounds(o)? });
    }
    let k = &*k;
    let slots = |o: Obj| k.sc[o].material_slots.iter().map(|s| s.material.clone()).collect::<Vec<Option<String>>>();
    let tree = |m: &str| k.sc.find::<Material>(m).and_then(|m| k.sc.lit(m)).map(|r| &r["tree"]);
    let group = |n: &str| k.sc.node_group(n).map(|g| &**g);

    // objects that show one mesh in the same materials share its arrays
    let held: Vec<Obj> = objects.iter().copied().filter(|&o| k.sc[o].kind == "MESH").collect();
    let mut shared: HashMap<(MeshId, Vec<Option<String>>, bool), usize> = HashMap::new();
    let mut looks: Vec<(Obj, Vec<Option<String>>)> = Vec::new();
    let look_of: Vec<usize> = held.iter().map(|&o| {
        let (id, slots) = (k.mesh_id(o).expect("a mesh object"), slots(o));
        *shared.entry((id, slots.clone(), by_frame(&k.sc[o]).is_some())).or_insert_with(|| {
            looks.push((o, slots));
            looks.len() - 1
        })
    }).collect();
    let made: Vec<(Reads, Option<Drawn>)> = looks.par_iter().map(|(o, slots)| {
        let o = *o;
        let reads = Reads::of(slots.iter().flatten().filter_map(|m| tree(m)).collect(), group);
        if by_frame(&k.sc[o]).is_some() {
            return Ok((reads, None));
        }
        let id = k.mesh_id(o).expect("a mesh object");
        let keys: Option<KeysId> = k.sc[id].shape_keys.as_deref().and_then(|n| k.sc.find(n));
        let rest = k.sc.geometry(o)?;
        let d = drawn(&k.geo[&id], &reads, slots.len(), keys.map(|i| (&k.sc[i], &rest.shape_keys[..])))?;
        Ok((reads, d))
    }).collect::<Result<_>>()?;

    let mut blob = Blob::default();
    let geoms: Vec<Value> = looks.iter().zip(&made).map(|((o, _), (_, d))| {
        let mut geom = d.as_ref().map_or(Value::Null, |d| write(&mut blob, d));
        if geom["bend_static"].is_object() {
            geom["bend_static"]["edge"] = blob.put(&k.geo[&k.mesh_id(*o).expect("a mesh object")].stored.get().corner_edges).into();
        }
        geom
    }).collect();
    let mut meshes = Vec::with_capacity(held.len());
    for (&o, &look) in held.iter().zip(&look_of) {
        let (reads, geom) = (&made[look].0, geoms[look].clone());
        let x = &k.sc[o];
        let why = by_frame(x);
        let p = |n: &str| x.props.0.get(n).map_or(Value::Null, Val::to_json);
        let mut slots: Vec<Value> = slots(o).into_iter().map(Value::from).collect();
        if slots.is_empty() {
            slots.push(Value::Null);
        }
        let mut r = json!({
            "name": x.name, "kind": if why.is_some() { "by_frame" } else { "static" }, "materials": slots,
            "visible": {
                "camera": p("visible_camera"), "shadow": p("visible_shadow"), "diffuse": p("visible_diffuse"),
                "glossy": p("visible_glossy"), "transmission": p("visible_transmission"),
                "volume_scatter": p("visible_volume_scatter"), "holdout": p("is_holdout"), "shadow_catcher": p("is_shadow_catcher"),
            },
            "aspect": x.custom.0.get("mk_aspect").map_or(Value::Null, Val::to_json),
            "object": {"color": p("color"), "pass_index": p("pass_index")},
            "armature": null, "geom": geom,
        });
        if why.is_none() {
            r["object_reads"] = json!(reads.object);
        }
        r["why"] = json!(why);
        meshes.push(r);
    }

    let mut lit = Lit { meshes, blob: Capture::shared(blob.0), ..Lit::default() };
    for (&o, b) in objects.iter().zip(&boxes) {
        let x = &k.sc[o];
        // what is said to be a box of its own size is it here too
        let said = k.by_box.get(&o).filter(|_| x.kind == "MESH").map(|b| {
            [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0], [1, 0, 0], [1, 0, 1], [1, 1, 1], [1, 1, 0]].map(|c: [usize; 3]| std::array::from_fn(|a| b[c[a]][a] as f32))
        });
        let b = &said.or_else(|| points_box(k, o)).unwrap_or(*b);
        lit.objects.insert(x.name.clone(), json!({"type": x.kind, "materials": slots(o), "shadow": !k.shadowless.contains(&o), "bound_box": b}));
    }
    let (mut groups, mut images, mut named) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    let mut names = |tree: &Value| {
        let mut inner = Vec::new();
        for n in nodes(tree) {
            if let Some(g) = n["group"].as_str() {
                inner.push(g.to_owned());
            }
            if IMAGE_NODES.contains(&text(n, "type")) {
                images.extend(n["image"].as_str().map(String::from));
            }
            named.extend(n["props"]["object"].as_str().map(String::from));
        }
        inner
    };
    let mut todo = Vec::new();
    for m in k.sc.ids::<Material>() {
        let mut r = match k.sc.lit(m) {
            Some(r) => (**r).clone(),
            None => bail!("material {}: it has no record", k.sc[m].name),
        };
        r["keyed"] = keyed(k, m).into();
        todo.extend(names(&r["tree"]));
        lit.materials.insert(k.sc[m].name.clone(), r);
    }
    for o in objects {
        let shown = k.sc[*o].modifiers.iter().filter_map(|m| m.props.0.get("node_group")?.as_id());
        todo.extend(shown.map(|g| g.name.clone()));
    }
    while let Some(g) = todo.pop() {
        if groups.insert(g.clone()) {
            let Some(r) = k.sc.node_group(&g) else { bail!("node group {g}: a material shows it and Kit::group never got it") };
            todo.extend(names(&r["tree"]));
            lit.groups.insert(g, (**r).clone());
        }
    }
    lit.groups.sort_keys();
    if let Some(w) = k.world {
        images.extend(k.sc[w].images.iter().cloned());
    }
    lit.node_objects = named.into_iter().map(Value::from).collect();
    for (i, n) in images.iter().enumerate() {
        let Some(p) = k.pictures.iter().find(|p| p.name == *n) else {
            bail!("image {n}: a material names it and Kit::image never got it")
        };
        let float = matches!(p.pixels, Pixels::Floats(_));
        let file = match &p.file {
            Some(f) => f.display().to_string(),
            None => format!("images/{i:03}_{}.{}", safe(n), if let Pixels::File(_, kind) = &p.pixels { kind } else { "png" }),
        };
        let kind = file.rsplit('.').next().unwrap_or_default();
        let format = if kind.eq_ignore_ascii_case("jpg") || kind.eq_ignore_ascii_case("jpeg") { "JPEG" } else { "PNG" };
        lit.images.insert(n.clone(), json!({
            "file": file, "colorspace": p.colorspace, "alpha_mode": p.alpha_mode, "float": float, "size": p.size,
            "source": "FILE", "format": format, "missing": false,
        }));
        if p.file.is_none() {
            lit.pictures.push((n.clone(), packed(picture(p.size, &p.pixels))?));
        }
    }
    Ok(lit)
}

/// The name of an image's file: what is not a letter, a digit, `.`, `_` or `-` made `_`, without its extension.
fn safe(name: &str) -> String {
    let mut s = String::with_capacity(name.len());
    for c in name.chars() {
        if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
            s.push(c);
        } else if !s.ends_with('_') {
            s.push('_');
        }
    }
    let s = s.trim_matches(['.', '_']);
    let s = s.rfind('.').filter(|&i| i > 0).map_or(s, |i| &s[..i]);
    if s.is_empty() { "image".into() } else { s.into() }
}

/// A drawn picture as it is kept until the bake: packed, and one for all the parts that drew the same (a raw one of
/// 3072 px is 38 MB, and a film has dozens of one card).
fn packed(p: Picture) -> Result<Arc<Picture>> {
    use mk_base::picture::Samples;
    use mk_scene::part::Pixels as As;
    static KEPT: Mutex<BTreeMap<[u8; 32], Weak<Picture>>> = Mutex::new(BTreeMap::new());
    let drawn = match &p.pixels {
        As::Bytes(b) => Samples::bytes(p.size, b),
        As::Floats(f) => Samples::floats(p.size, f),
        As::Packed(..) | As::File(..) => return Ok(Arc::new(p)),
    };
    let hash = *drawn.hash().as_bytes();
    let kept = || KEPT.lock().unwrap_or_else(PoisonError::into_inner);
    let same = kept().get(&hash).and_then(Weak::upgrade);
    if let Some(same) = same {
        return Ok(same);
    }
    let new = Arc::new(Picture { size: p.size, pixels: As::Packed(drawn.png()?, hash) });
    let mut all = kept();
    // two parts may have packed the same one at once
    if let Some(same) = all.get(&hash).and_then(Weak::upgrade) {
        return Ok(same);
    }
    all.retain(|_, w| w.strong_count() > 0);
    all.insert(hash, Arc::downgrade(&new));
    Ok(new)
}

/// An image's rows top first.
fn picture(size: [u32; 2], pixels: &Pixels) -> Picture {
    fn flip<T: Copy, U>(size: [u32; 2], p: &[T], f: impl Fn(T) -> U) -> Vec<U> {
        p.chunks_exact(size[0].max(1) as usize).rev().flatten().map(|&x| f(x)).collect()
    }
    use mk_scene::part::Pixels as To;
    let byte = |x: f32| (x.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8;
    Picture {
        size,
        pixels: match pixels {
            Pixels::Bytes(p) => To::Bytes(flip(size, p, |x| x)),
            Pixels::Rounded(p) => To::Bytes(flip(size, p, |x| x.map(byte))),
            Pixels::Floats(p) => To::Floats(flip(size, p, |x| x)),
            Pixels::File(b, kind) => To::File(b.clone(), kind.clone()),
        },
    }
}

/// What is keyed or driven on a material that the bake cannot follow a frame: anything on its nodes but a socket's
/// value.
fn keyed(k: &Kit, m: Mat) -> Vec<String> {
    const VIEWPORT: [&str; 7] = [
        "diffuse_color", "metallic", "roughness", "specular_intensity", "specular_color", "line_color", "line_priority",
    ];
    let mut out = BTreeSet::new();
    for (d, own) in [(Data::Material(m), true), (Data::NodeTree(m), false)] {
        let Some(a) = k.sc.anim(d) else { continue };
        let curves = a.action.as_deref().and_then(|a| k.sc.find::<mk_scene::Action>(a)).map_or(&[][..], |a| &k.sc[a].fcurves);
        for i in curves.iter().copied().chain(a.drivers.iter().map(|d| d.fcurve)) {
            let p = &k.sc[k.sc.curve_id(i)].data_path;
            let socket = is_socket(p.strip_prefix("node_tree.").unwrap_or(p));
            let quiet = p.starts_with('[')
                || socket && (!own || p.starts_with("node_tree."))
                || own && VIEWPORT.contains(&p.split('[').next().unwrap_or(p));
            if !quiet {
                out.insert(p.clone());
            }
        }
    }
    out.into_iter().collect()
}

/// `nodes["..."].inputs[0].default_value`.
fn is_socket(p: &str) -> bool {
    p.starts_with("nodes[\"")
        && p.ends_with("].default_value")
        && p.rsplit_once("\"].").map_or(p.contains("\"].inputs[") || p.contains("\"].outputs["), |(_, s)| {
            s.starts_with("inputs[") || s.starts_with("outputs[") || s == "default_value"
        })
}
