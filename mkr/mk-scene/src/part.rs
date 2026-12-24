//! A part: a set, a prop or a model made once (docs/native_build.md, "Parts and the part maker"), read from its folder
//! or made in this process, and its merge into the scene.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError, Weak};

use anyhow::{Context, Result, anyhow, ensure};
use mk_base::cache::Key;
use mkr_rig::math::{DMat4, DVec3, mat4_rows, quat_wxyz, rows_mat4};
use mkr_rig::scene::{
    Action, Armature, Camera, Collection, CurveData, Fragment, IdRef, Kind, Light, Material, Mesh, Object, OwnKeys, Record, Refer,
    ShapeKeys, Val, World,
};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::ids::{Id, ObjectId, kind_of_id_type};
use crate::mesh::MeshData;
use crate::scene::{Scene, base, order};
use crate::{defaults, graph};

/// What a part says of itself (`part.json`).
#[derive(Debug, Clone, Default)]
pub struct PartMeta {
    /// `set`, `prop`, `model`, `motion`, ...
    pub kind: String,
    pub name: String,
    pub key: String,
    /// The object the part hangs from, and its world matrix when made (row-major).
    pub root: Option<String>,
    pub root_world: Option<[f64; 16]>,
    /// Its materials are shared with the scene's of the same name (a library part), not made unique (a model).
    pub materials_by_name: bool,
    /// It was made elsewhere: a material or image of its own is shared with the scene's of the same name only when the
    /// two are the same.
    pub apart: bool,
    /// Per kind (`objects`, `meshes`, ...), names in the order they were made: the order a merge names them in. A kind
    /// left out: by name.
    pub order: Vec<(String, Vec<String>)>,
    /// Its images in the order a merge names them, each with the file it is read from (`None`: generated).
    pub images: Vec<(String, Option<String>)>,
    /// A model's material numbers by material.
    pub material_ids: Vec<(String, i64)>,
    /// What the maker returned: a datablock as `{"$id": [collection, name]}`, a tuple as `{"$tuple": [...]}`.
    pub returns: Value,
    /// What the maker did to datablocks that are not the part's.
    pub effects: Vec<Value>,
    /// Custom properties of its root that follow a set's of the same name when the scene has such a set (its root is
    /// marked `mk_set`): one control for the whole scene. A part is made alone, so the merge looks for the set.
    pub follows: Vec<String>,
    pub card: Value,
    pub measure: Value,
    pub report: Value,
}

/// A part's static capture for the bake (`lit.json`, `lit.bin`): every array the records name is a range of `blob`.
#[derive(Debug, Clone, Default)]
pub struct Lit {
    pub meshes: Vec<Value>,
    pub objects: Map<String, Value>,
    pub materials: Shades,
    pub groups: Map<String, Value>,
    pub images: Map<String, Value>,
    pub node_objects: Vec<Value>,
    /// The images no file of their own holds, by name: a maker drew them in this process, or a packed part brought them.
    pub pictures: Vec<(String, Arc<Picture>)>,
    pub blob: Blob,
}

/// Material records by their materials' names, in order. Equal ones are held once in the whole program: a film's thousands of
/// materials are a few hundred records, some 200 KB each once read.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Shades(Vec<(String, Arc<Value>)>);

impl Shades {
    pub fn get(&self, name: &str) -> Option<&Arc<Value>> {
        self.0.iter().find(|m| m.0 == name).map(|m| &m.1)
    }
    pub fn iter(&self) -> impl Iterator<Item = (&String, &Arc<Value>)> {
        self.0.iter().map(|(n, r)| (n, r))
    }
    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.0.iter().map(|m| &m.0)
    }
    pub fn insert(&mut self, name: String, record: Value) {
        let record = shared(record);
        match self.0.iter_mut().find(|m| m.0 == name) {
            Some(m) => m.1 = record,
            None => self.0.push((name, record)),
        }
    }
}

impl From<Map<String, Value>> for Shades {
    fn from(all: Map<String, Value>) -> Shades {
        Shades(all.into_iter().map(|(n, r)| (n, shared(r))).collect())
    }
}

impl serde::Serialize for Shades {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.collect_map(self.0.iter().map(|(n, r)| (n, &**r)))
    }
}

/// The record as it is held already, else this one from here on.
fn shared(record: Value) -> Arc<Value> {
    static HELD: Mutex<BTreeMap<String, Weak<Value>>> = Mutex::new(BTreeMap::new());
    let Ok(key) = Key::new("record", 0).json(&record) else { return Arc::new(record) };
    let mut held = HELD.lock().unwrap_or_else(PoisonError::into_inner);
    let slot = held.entry(key.finish()).or_default();
    if let Some(same) = slot.upgrade() {
        return same;
    }
    let new = Arc::new(record);
    *slot = Arc::downgrade(&new);
    new
}

/// A capture's bytes: made here (shared: the members of one model have one capture), or its mapped file.
#[derive(Debug, Clone)]
pub enum Blob {
    Made(Arc<Vec<u8>>),
    File(Arc<memmap2::Mmap>),
}
impl Default for Blob {
    fn default() -> Blob {
        Blob::Made(Arc::default())
    }
}
impl Blob {
    /// These bytes, held once for all the parts that made the same: a card named by twenty props has one capture.
    pub fn shared(bytes: Vec<u8>) -> Blob {
        static HELD: Mutex<BTreeMap<String, Weak<Vec<u8>>>> = Mutex::new(BTreeMap::new());
        let key = Key::new("capture", 0).pod(&bytes).finish();
        let mut held = HELD.lock().unwrap_or_else(PoisonError::into_inner);
        let slot = held.entry(key).or_default();
        let one = slot.upgrade().unwrap_or_else(|| Arc::new(bytes));
        *slot = Arc::downgrade(&one);
        Blob::Made(one)
    }
}
impl From<Arc<Vec<u8>>> for Blob {
    fn from(v: Arc<Vec<u8>>) -> Blob {
        Blob::Made(v)
    }
}
impl std::ops::Deref for Blob {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Blob::Made(v) => v,
            Blob::File(m) => m,
        }
    }
}

/// A drawn image, its rows top first.
#[derive(Debug, Clone, PartialEq)]
pub struct Picture {
    /// Width, height.
    pub size: [u32; 2],
    pub pixels: Pixels,
}
#[derive(Debug, Clone, PartialEq)]
pub enum Pixels {
    Bytes(Vec<[u8; 4]>),
    Floats(Vec<[f32; 4]>),
    /// An image file as it is, and its kind (`png`, `jpg`).
    File(Vec<u8>, String),
    /// Drawn here, as the PNG the bake writes of it; the hash of what it shows names it.
    Packed(Vec<u8>, [u8; 32]),
}

/// A part, ready to merge.
#[derive(Debug, Clone, Default)]
pub struct Part {
    pub meta: PartMeta,
    /// Its datablocks. Objects' `props` may be left empty: the merge gives them the values of a new object.
    pub scene: Fragment,
    /// The rest meshes by object name.
    pub meshes: Vec<(String, Arc<MeshData>)>,
    /// Those still in their dumps, by object name: the folder.
    pub dumps: Vec<(String, PathBuf)>,
    pub lit: Option<Arc<Lit>>,
    /// The world its maker made: the scene's once merged (a later part's wins). Its tree's drivers and keys are in
    /// `scene.anim`, under the owner `worlds`, embedded `node_tree`.
    pub world: Option<World>,
    /// The scene's settings its maker wrote, by path ([`Scene::set_setting`]): written on the scene by the merge.
    pub settings: Vec<(String, Val)>,
    /// The folder it was read from.
    pub folder: Option<PathBuf>,
}

/// A part merged into the scene.
#[derive(Debug, Clone)]
pub struct Merged {
    pub kind: String,
    pub name: String,
    /// What it was made of, hashed: the same for the same part.
    pub key: String,
    pub folder: Option<PathBuf>,
    /// By `bpy.data` collection: the names its datablocks got, by their names in the part, for those that differ.
    pub names: Names,
    /// Its capture, under the part's own names (its materials and node groups are the scene's: [`Scene::lit`]).
    pub lit: Option<Arc<Lit>>,
    /// What its maker returned, its datablocks (`{"$id": [collection, name]}`) under their names in the scene.
    pub returns: Value,
}
pub type Names = HashMap<&'static str, HashMap<String, String>>;

/// Where a stage puts a part's root: metres, radians (Euler XYZ), the object it hangs from.
#[derive(Debug, Clone, Default)]
pub struct Placement {
    pub location: [f64; 3],
    pub rotation: [f64; 3],
    pub parent: Option<String>,
}

/// The kinds a merge names, in its order: the keys of [`Names`].
pub const KINDS: [&'static str; 12] = [
    "objects", "armatures", "meshes", "shape_keys", "curves", "cameras", "lights", "actions", "collections", "materials",
    "node_groups", "images",
];

/// `lit.json`.
#[derive(Default, Deserialize)]
#[serde(default)]
struct Capture {
    meshes: Vec<Value>,
    objects: Map<String, Value>,
    node_objects: Vec<Value>,
    materials: Map<String, Value>,
    groups: Map<String, Value>,
    images: Map<String, Value>,
}

/// The mesh dumps `part.json` lists: the object, the folder in the part's.
fn dumps(m: &Value) -> impl Iterator<Item = (String, &str)> {
    m["meshes"].as_object().into_iter().flatten().filter_map(|(k, v)| Some((k.clone(), v.as_str()?)))
}

/// A base name, then its number: the order names were given in.
fn by_number(name: &str) -> (&str, u64) {
    let b = base(name);
    (b, if b.len() < name.len() { name[b.len() + 1..].parse().unwrap_or(0) } else { 0 })
}

impl Part {
    /// Reads a part's folder: `part.json`, its fragment and its capture (`lit.json`; `lit.bin` mapped). Mesh dumps are read
    /// when first asked for.
    pub fn read(folder: impl AsRef<Path>) -> Result<Part> {
        let folder = folder.as_ref();
        let at = || format!("part {}", folder.display());
        let m: Value = serde_json::from_slice(&std::fs::read(folder.join("part.json")).with_context(at)?).with_context(at)?;
        let (scene, lit) = rayon::join(
            || if folder.join("scene").is_dir() { Fragment::read(folder.join("scene")) } else { Ok(Fragment::default()) },
            || -> Result<Capture> {
                match std::fs::read(folder.join("lit.json")) {
                    Ok(t) => serde_json::from_slice(&t).with_context(at),
                    Err(_) => Ok(Capture::default()),
                }
            },
        );
        let mut p = Part::of(&m, scene?, lit?, blob(&folder.join("lit.bin"))?);
        p.dumps = dumps(&m).map(|(k, v)| (k, folder.join(v))).collect();
        p.folder = Some(folder.to_path_buf());
        Ok(p)
    }

    /// The same from what `file` gives of the folder's files, all of it read at once.
    pub fn parse(file: impl Fn(&str) -> Result<Vec<u8>> + Sync) -> Result<Part> {
        let json = |n: &str| -> Result<Value> { serde_json::from_slice(&file(n)?).with_context(|| n.to_owned()) };
        let m = json("part.json")?;
        let (scene, (lit, blob)) = rayon::join(
            || Fragment::parse(&file("scene/scene.json")?, |n| file(&format!("scene/{n}"))).context("scene/scene.json"),
            || rayon::join(|| anyhow::Ok(serde_json::from_value::<Capture>(json("lit.json")?)?), || file("lit.bin")),
        );
        let mut p = Part::of(&m, scene?, lit?, Arc::new(blob?).into());
        // several objects may show one mesh
        let of: Vec<(String, &str)> = dumps(&m).collect();
        let apart: HashSet<&str> = of.iter().map(|x| x.1).collect();
        let read: HashMap<&str, Arc<MeshData>> = apart.into_par_iter().map(|v| {
            let mesh = MeshData::parse(&file(&format!("{v}/mesh.json"))?, &file(&format!("{v}/mesh.bin"))?);
            Ok((v, Arc::new(mesh.with_context(|| v.to_owned())?)))
        }).collect::<Result<_>>()?;
        p.meshes = of.into_iter().map(|(k, v)| (k, read[v].clone())).collect();
        Ok(p)
    }

    /// The part `part.json` tells of, without its meshes.
    fn of(m: &Value, scene: Fragment, lit: Capture, blob: Blob) -> Part {
        let text = |k: &str| m[k].as_str().map(String::from);
        let pairs = |v: &Value| v.as_object().cloned().unwrap_or_default();
        let (images, material_ids) = if m["images"].is_object() && !m["material_ids"].is_null() {
            (
                pairs(&m["images"]).into_iter().map(|(k, v)| (k, v.as_str().map(String::from))).collect(),
                pairs(&m["material_ids"]).into_iter().filter_map(|(k, v)| Some((k, v.as_i64()?))).collect(),
            )
        } else {
            let mut names: Vec<&String> = lit.images.keys().collect();
            names.sort();
            let file = |v: &Value| if v["source"] == "FILE" { v["file"].as_str().map(String::from) } else { None };
            let id = |v: &Value| v["settings"]["mmd_material"]["material_id"].as_i64().filter(|&i| i >= 0);
            (
                names.into_iter().map(|n| (n.clone(), file(&lit.images[n]))).collect(),
                lit.materials.iter().filter_map(|(k, v)| Some((k.clone(), id(v)?))).collect(),
            )
        };
        let meta = PartMeta {
            kind: text("kind").unwrap_or_default(),
            name: text("name").unwrap_or_default(),
            key: text("key").unwrap_or_default(),
            root: text("root"),
            root_world: m["root_world"].as_array().and_then(|a| a.iter().map(Value::as_f64).collect::<Option<Vec<_>>>()?.try_into().ok()),
            materials_by_name: m["materials"] == "by_name",
            order: pairs(&m["order"]).into_iter().map(|(k, v)| {
                (k, v.as_array().into_iter().flatten().filter_map(|x| x.as_str().map(String::from)).collect())
            }).collect(),
            images,
            material_ids,
            returns: m["returns"].clone(),
            effects: m["effects"].as_array().cloned().unwrap_or_default(),
            apart: false,
            follows: m["follows"].as_array().into_iter().flatten().filter_map(|x| x.as_str().map(String::from)).collect(),
            card: m["card"].clone(),
            measure: m["measure"].clone(),
            report: m["report"].clone(),
        };
        Part {
            meta,
            scene,
            lit: Some(Arc::new(Lit {
                meshes: lit.meshes,
                objects: lit.objects,
                materials: lit.materials.into(),
                groups: lit.groups,
                images: lit.images,
                node_objects: lit.node_objects,
                pictures: Vec::new(),
                blob,
            })),
            ..Part::default()
        }
    }

    /// Gives the part and its root another name; its other objects keep theirs.
    pub fn call(&mut self, name: &str) -> Result<()> {
        self.meta.name = name.into();
        let Some(was) = self.meta.root.clone().filter(|r| r != name) else { return Ok(()) };
        ensure!(self.scene.objects.iter().all(|o| o.name != name), "an object in it has the name '{name}' already");
        let names = Names::from([("objects", HashMap::from([(was.clone(), name.to_owned())]))]);
        rename_part(self, &names);
        self.meta.root = Some(name.into());
        self.meta.returns = renamed(&self.meta.returns, &names);
        self.meta.order.iter_mut().filter(|o| o.0 == "objects").flat_map(|o| &mut o.1).filter(|n| **n == was).for_each(|n| *n = name.into());
        for (n, _) in &mut self.meshes {
            if *n == was {
                *n = name.into();
            }
        }
        if let Some(lit) = self.lit.as_mut().map(Arc::make_mut) {
            lit.materials.0.iter_mut().for_each(|m| rename_record(&mut m.1, &names));
            lit.groups.values_mut().for_each(|r| rename_graph(r, &names));
            lit.objects = std::mem::take(&mut lit.objects).into_iter().map(|(n, r)| (if n == was { name.into() } else { n }, r)).collect();
        }
        Ok(())
    }

    /// The datablocks it holds, in the order a merge names them.
    fn names(&self, kind: &str) -> Vec<String> {
        let f = &self.scene;
        fn of<T: Record>(v: &[T]) -> Vec<String> {
            v.iter().map(|x| x.name().to_string()).collect()
        }
        let mut v = match kind {
            "objects" => of(&f.objects),
            "armatures" => of(&f.armatures),
            "meshes" => of(&f.meshes),
            "shape_keys" => of(&f.shape_keys),
            "curves" => of(&f.curves),
            "cameras" => of(&f.cameras),
            "lights" => of(&f.lights),
            "actions" => of(&f.actions),
            "collections" => f.collections.iter().filter(|c| c.own).map(|c| c.collection.name.clone()).collect(),
            "materials" => of(&f.materials),
            _ => f.node_groups.clone(),
        };
        v.sort_by(|a, b| by_number(a).cmp(&by_number(b)));
        if let Some((_, order)) = self.meta.order.iter().find(|o| o.0 == kind) {
            let at: HashMap<&str, usize> = order.iter().enumerate().map(|(i, n)| (n.as_str(), i)).collect();
            v.sort_by_key(|n| at.get(n.as_str()).copied().unwrap_or(usize::MAX));
        }
        v
    }
}

fn blob(path: &Path) -> Result<Blob> {
    let Ok(f) = std::fs::File::open(path) else { return Ok(Blob::default()) };
    if f.metadata()?.len() == 0 {
        return Ok(Blob::default());
    }
    // SAFETY: a part's folder is written once, then only read (a part made again is another folder's files, renamed in).
    Ok(Blob::File(Arc::new(unsafe { memmap2::Mmap::map(&f) }.with_context(|| path.display().to_string())?)))
}

/// Takes the materials' and node groups' records out of a capture (copied when the capture is shared).
fn take_graphs(lit: &mut Arc<Lit>) -> (Shades, Map<String, Value>) {
    match Arc::get_mut(lit) {
        Some(l) => (std::mem::take(&mut l.materials), std::mem::take(&mut l.groups)),
        None => (lit.materials.clone(), lit.groups.clone()),
    }
}

/// A material's or group's record with the objects and images its nodes name under their names in the scene.
fn rename_graph(r: &mut Value, names: &Names) {
    let (objects, images) = (names.get("objects"), names.get("images"));
    if objects.is_none() && images.is_none() {
        return;
    }
    for n in r["tree"].get_mut("nodes").and_then(Value::as_array_mut).into_iter().flatten() {
        let new = |of: Option<&HashMap<String, String>>, v: &Value| of?.get(v.as_str()?).map(|x| Value::from(x.as_str()));
        if let Some(x) = n["props"].get("object").and_then(|o| new(objects, o.get("name")?)) {
            n["props"]["object"]["name"] = x;
        }
        if let Some(x) = n.get("image").and_then(|v| new(images, v)) {
            n["image"] = x;
        }
        if let Some(x) = n["props"].get("image").and_then(|v| new(images, v)) {
            n["props"]["image"] = x;
        }
    }
}

/// [`rename_graph`] of a record others may hold, which is left alone where nothing it names is called otherwise.
fn rename_record(r: &mut Arc<Value>, names: &Names) {
    let other = |kind: &str, v: Option<&Value>| {
        v.and_then(Value::as_str).is_some_and(|v| names.get(kind).and_then(|m| m.get(v)).is_some_and(|new| new != v))
    };
    let hit = |n: &Value| {
        other("objects", n["props"].get("object").and_then(|o| o.get("name"))) || other("images", n.get("image")) || other("images", n["props"].get("image"))
    };
    if r["tree"]["nodes"].as_array().is_some_and(|n| n.iter().any(hit)) {
        let mut own = (**r).clone();
        rename_graph(&mut own, names);
        *r = shared(own);
    }
}

/// The images a material's nodes name.
fn images_in(r: &Value) -> impl Iterator<Item = &str> {
    r["tree"]["nodes"].as_array().into_iter().flatten().filter_map(|n| n["image"].as_str())
}

/// The names a model's images get: each the lowest free number, but one whose new name is `x.NNN` where the scene has
/// `x` from the same file is that one.
fn image_names(images: &[(String, Option<String>)], have: &Map<String, Value>, by_name: bool) -> HashMap<String, String> {
    let mut taken: HashSet<String> = have.keys().cloned().collect();
    images.iter().map(|(n, file)| {
        if by_name {
            return (n.clone(), n.clone());
        }
        let new = lowest(n, |x| taken.contains(x));
        let b = base(&new);
        if new.len() == b.len() + 4 && file.is_some() && have.get(b).and_then(Value::as_str) == file.as_deref() {
            return (n.clone(), b.to_string());
        }
        taken.insert(new.clone());
        (n.clone(), new)
    }).collect()
}
/// The name an appended datablock gets.
fn lowest(name: &str, taken: impl Fn(&str) -> bool) -> String {
    if !taken(name) {
        return name.into();
    }
    let b = base(name);
    (1..).map(|i| format!("{b}.{i:03}")).find(|n| !taken(n)).expect("a free number")
}

/// Every datablock of a part, and every reference to one, under the name `names` gives it.
fn rename_part(part: &mut Part, names: &Names) {
    let of = |id_type: &str| kind_of_id_type(id_type).map(graph::collection_of).or(match id_type {
        "NODETREE" => Some("node_groups"),
        "IMAGE" => Some("images"),
        _ => None,
    });
    let f = |t: &str, n: &str| match of(t).and_then(|k| names.get(k)?.get(n)) {
        Some(n) => Refer::Name(n.clone()),
        None => Refer::Keep,
    };
    let r = |i: &IdRef| f(&i.id_type, &i.name);
    let name = |k: &str, n: &mut String| {
        if let Some(x) = names.get(k).and_then(|m| m.get(n)) {
            *n = x.clone();
        }
    };
    let s = &mut part.scene;
    for o in &mut s.objects {
        name("objects", &mut o.name);
        graph::follow_object(o, &f);
    }
    if let Some(w) = &mut part.world {
        name("worlds", &mut w.name);
    }
    s.armatures.iter_mut().for_each(|x| name("armatures", &mut x.name));
    for x in &mut s.meshes {
        name("meshes", &mut x.name);
        x.shape_keys.iter_mut().for_each(|k| name("shape_keys", k));
        x.materials.iter_mut().flatten().for_each(|k| name("materials", k));
    }
    for x in &mut s.shape_keys {
        name("shape_keys", &mut x.name);
        if let Some(u) = &mut x.user
            && let Refer::Name(n) = r(u)
        {
            u.name = n;
        }
    }
    for x in &mut s.curves {
        name("curves", &mut x.name);
        x.shape_keys.iter_mut().for_each(|k| name("shape_keys", k));
        x.materials.iter_mut().flatten().for_each(|k| name("materials", k));
        x.props.0.refer(&r);
        if x.props.0.contains_key("name") {
            x.props.0.set("name", x.name.as_str());
        }
    }
    for (k, n, p) in s.cameras.iter_mut().map(|x| ("cameras", &mut x.name, &mut x.props))
        .chain(s.lights.iter_mut().map(|x| ("lights", &mut x.name, &mut x.props)))
    {
        name(k, n);
        p.0.refer(&r);
        if p.0.contains_key("name") {
            p.0.set("name", n.as_str());
        }
    }
    s.materials.iter_mut().for_each(|x| name("materials", &mut x.name));
    s.node_groups.iter_mut().for_each(|x| name("node_groups", x));
    s.actions.iter_mut().for_each(|x| name("actions", &mut x.name));
    for c in &mut s.collections {
        let c = &mut c.collection;
        name("collections", &mut c.name);
        c.children.iter_mut().for_each(|x| name("collections", x));
        c.objects.iter_mut().for_each(|x| name("objects", x));
    }
    for a in &mut s.anim {
        let k = a.owner.collection.clone();
        name(&k, &mut a.owner.name);
        graph::follow_anim(a, &f);
    }
}

/// An object's own matrix from its channels, in 64 bits (a part's root has no deltas).
fn own_matrix(o: &Object) -> DMat4 {
    let r = match o.rotation_mode.as_str() {
        "QUATERNION" => glam::DMat3::from_quat(quat_wxyz(o.rotation_quaternion).normalize()),
        "AXIS_ANGLE" => {
            let [a, x, y, z] = o.rotation_axis_angle;
            glam::DMat3::from_axis_angle(DVec3::new(x, y, z).normalize_or(DVec3::Y), a)
        }
        m => order(m).mat3(o.rotation_euler),
    };
    let s = o.scale;
    let m = glam::DMat3::from_cols(r.x_axis * s[0], r.y_axis * s[1], r.z_axis * s[2]);
    let mut m = DMat4::from_mat3(m);
    m.w_axis = DVec3::from_array(o.location).extend(1.0);
    m
}

impl Scene {
    /// Merges a part: its datablocks appended under the names Blender's append gives them, every reference following,
    /// its collections linked, its keys with their curves; the root put where `placement` says, every object of the
    /// part moved with it. What the maker returned is in the answer, under the scene's names.
    pub fn merge(&mut self, mut part: Part, placement: Option<&Placement>) -> Result<Merged> {
        let by_name = part.meta.materials_by_name;
        let mut names: Names = HashMap::new();
        let mut map = |kind: &'static str, n: &str, new: String| {
            if new != n {
                names.entry(kind).or_default().insert(n.into(), new);
            }
        };
        for kind in &KINDS[..10] {
            if *kind == "materials" && by_name {
                continue;
            }
            let doc = &self.doc;
            let mut fresh: HashSet<String> = HashSet::new();
            for n in part.names(kind) {
                let new = lowest(&n, |x| fresh.contains(x) || match *kind {
                    "objects" => doc.index_of::<Object>(x).is_some(),
                    "armatures" => doc.index_of::<Armature>(x).is_some(),
                    "meshes" => doc.index_of::<Mesh>(x).is_some(),
                    "shape_keys" => doc.index_of::<ShapeKeys>(x).is_some(),
                    "curves" => doc.index_of::<CurveData>(x).is_some(),
                    "cameras" => doc.index_of::<Camera>(x).is_some(),
                    "lights" => doc.index_of::<Light>(x).is_some(),
                    "actions" => doc.index_of::<Action>(x).is_some(),
                    "collections" => doc.index_of::<Collection>(x).is_some(),
                    _ => doc.index_of::<Material>(x).is_some(),
                });
                fresh.insert(new.clone());
                map(kind, &n, new);
            }
        }
        if let Some(w) = &part.world {
            map("worlds", &w.name, lowest(&w.name, |x| self.doc.index_of::<World>(x).is_some()));
        }
        let images = image_names(&part.meta.images, &self.doc.image_files, by_name && !part.meta.apart);
        for (n, file) in &part.meta.images {
            let new = &images[n];
            if !self.doc.image_files.contains_key(new) {
                self.doc.image_files.insert(new.clone(), file.as_deref().into());
            }
            map("images", n, new.clone());
        }
        if part.meta.apart {
            let mut fresh = HashSet::new();
            for n in part.names("materials") {
                let Some(have) = self.find::<Material>(&n) else { continue };
                let own = part.lit.as_ref().and_then(|l| l.materials.get(&n));
                let other_picture = || own.into_iter().flat_map(|r| images_in(r)).any(|i| images.get(i).is_some_and(|new| new != i));
                if self.lit.get(&have.slot).map(|r| &r.0) != own || other_picture() {
                    let new = lowest(&n, |x| fresh.contains(x) || self.doc.index_of::<Material>(x).is_some());
                    fresh.insert(new.clone());
                    map("materials", &n, new);
                }
            }
        }
        // A model's material numbers go on after the scene's highest, in their own order.
        let named = |names: &Names, n: &str| names.get("materials").and_then(|m| m.get(n)).cloned().unwrap_or_else(|| n.into());
        let mut ids: Vec<(String, i64)> = part.meta.material_ids.iter().map(|(n, i)| (named(&names, n), *i)).collect();
        if part.meta.kind == "model" {
            let top = self.doc.material_ids.values().filter_map(Value::as_i64).max().unwrap_or(-1);
            ids.sort_by(|a, b| (a.1, &a.0).cmp(&(b.1, &b.0)));
            ids.iter_mut().zip(top + 1..).for_each(|(x, i)| x.1 = i);
        }
        for (n, i) in &ids {
            self.doc.material_ids.entry(n.clone()).or_insert((*i).into());
        }

        let image_list = part.meta.images.iter().map(|(n, _)| images[n].clone()).collect();
        rename_part(&mut part, &names);
        let root = part.meta.root.as_ref().map(|r| names.get("objects").and_then(|m| m.get(r)).unwrap_or(r).clone());
        if let (Some(p), Some(r)) = (placement, &root) {
            self.place_part(&mut part, r, p)?;
        }
        if let Some(w) = part.world.take() {
            self.make_world(w);
        }
        for (path, v) in std::mem::take(&mut part.settings) {
            self.set_setting(&path, v)?;
        }
        let objects = self.append(&mut part, image_list)?;

        let from = Arc::new((part.meta.kind.clone(), part.meta.name.clone()));
        let old: HashMap<&'static str, HashMap<&str, &str>> =
            names.iter().map(|(k, m)| (*k, m.iter().map(|(a, b)| (b.as_str(), a.as_str())).collect())).collect();
        for &o in &objects {
            let n = self[o].name.clone();
            let was = old.get("objects").and_then(|m| m.get(n.as_str())).map_or(n.clone(), |x| x.to_string());
            self.origin.insert((Kind::Object, o.slot), (from.clone(), was));
        }
        let object = |sc: &Scene, n: &str| {
            sc.find::<Object>(names.get("objects").and_then(|m| m.get(n)).map_or(n, |x| x))
        };
        for (n, m) in std::mem::take(&mut part.meshes) {
            if let Some(m2) = object(self, &n).and_then(|o| self.mesh_of(o).ok()) {
                self.meshes.came(m2.slot, m);
            }
        }
        for (n, dir) in std::mem::take(&mut part.dumps) {
            if let Some(m) = object(self, &n).and_then(|o| self.mesh_of(o).ok()) {
                self.meshes.came_from(m.slot, dir);
            }
        }
        let mut lit = part.lit.take();
        if let Some(lit) = &mut lit {
            let (materials, groups) = take_graphs(lit);
            for (n, mut r) in materials.0 {
                let new = named(&names, &n);
                let Some(m) = self.find::<Material>(&new) else { continue };
                if let Some(i) = ids.iter().find(|x| x.0 == new && part.meta.kind == "model")
                    && let Some(x) = Arc::make_mut(&mut r)["settings"].get_mut("mmd_material").and_then(|s| s.get_mut("material_id"))
                {
                    *x = i.1.into();
                }
                rename_record(&mut r, &names);
                self.lit.insert(m.slot, (r, false));
            }
            for (n, mut g) in groups {
                rename_graph(&mut g, &names);
                self.groups.insert(n, Arc::new(g));
            }
        }
        self.effects(&part.meta.effects, &names)?;
        if let Some(root) = &root {
            self.follow_sets(root, &part.meta.follows)?;
        }
        for o in objects {
            if !self.meshes.boxless.contains(&o.slot) {
                self.note_inputs(o);
            }
        }
        let m = Merged {
            kind: part.meta.kind,
            name: part.meta.name,
            key: part.meta.key,
            folder: part.folder,
            lit,
            returns: renamed(&part.meta.returns, &names),
            names,
        };
        self.merged.push(m.clone());
        Ok(m)
    }

    /// Gives a scene read from a file what a merge keeps outside it: the part in `folder` was merged before the scene was
    /// saved, `names` as that merge gave them. Its mesh dumps, its materials' lit records (not where the scene already has
    /// one: a stage's), node groups and what it returned. No datablock is touched; names gone since are skipped.
    pub fn remerge(&mut self, folder: &Path, names: Names) -> Result<()> {
        let mut part = Part::read(folder)?;
        let new = |kind: &str, n: &str| names.get(kind).and_then(|m| m.get(n)).cloned().unwrap_or_else(|| n.to_string());
        let from = Arc::new((part.meta.kind.clone(), part.meta.name.clone()));
        for o in &part.scene.objects {
            if let Some(ob) = self.find::<Object>(&new("objects", &o.name)) {
                self.origin.insert((Kind::Object, ob.slot), (from.clone(), o.name.clone()));
            }
        }
        for (n, dir) in std::mem::take(&mut part.dumps) {
            if let Some(ob) = self.find::<Object>(&new("objects", &n)).filter(|&o| self.mesh_of(o).is_ok()) {
                self.mesh_dump(ob, dir)?;
            }
        }
        let mut lit = part.lit.take().unwrap_or_default();
        let (materials, groups) = take_graphs(&mut lit);
        for (n, mut r) in materials.0 {
            let n = new("materials", &n);
            let Some(m) = self.find::<Material>(&n).filter(|m| !self.lit.contains_key(&m.slot)) else { continue };
            if let Some(i) = self.doc.material_ids.get(&n).filter(|_| part.meta.kind == "model")
                && let Some(x) = Arc::make_mut(&mut r)["settings"].get_mut("mmd_material").and_then(|s| s.get_mut("material_id"))
            {
                *x = i.clone();
            }
            rename_record(&mut r, &names);
            self.lit.insert(m.slot, (r, false));
        }
        for (n, mut g) in groups {
            rename_graph(&mut g, &names);
            self.groups.insert(n, Arc::new(g));
        }
        self.merged.push(Merged {
            lit: Some(lit),
            returns: renamed(&part.meta.returns, &names),
            kind: part.meta.kind,
            name: part.meta.name,
            key: part.meta.key,
            folder: Some(folder.to_path_buf()),
            names,
        });
        Ok(())
    }

    /// A datablock a maker returned (`{"$id": [collection, name]}`, under its name in the scene).
    pub fn returned<T: Record>(&self, v: &Value) -> Result<Id<T>> {
        let n = v["$id"][1].as_str().ok_or_else(|| anyhow!("a part's returned value is not a datablock: {v}"))?;
        self.get(n)
    }
    /// The parts merged, in order.
    pub fn parts(&self) -> &[Merged] {
        &self.merged
    }
    /// The part an object came from: (its kind and name, the object's name there).
    pub fn part_of(&self, ob: ObjectId) -> Option<(&(String, String), &str)> {
        self.origin.get(&(Kind::Object, ob.slot)).map(|(p, n)| (&**p, n.as_str()))
    }

    /// Puts the root where `p` says and moves the part's objects by the change of placement. A part whose stored root
    /// matrix is not its channels' (an import never evaluated: a model) keeps its stored matrices.
    fn place_part(&self, part: &mut Part, root: &str, p: &Placement) -> Result<()> {
        let objects = &mut part.scene.objects;
        let i = objects.iter().position(|o| o.name == root).ok_or_else(|| anyhow!("merge: no root '{root}' in the part"))?;
        let world = |objects: &[Object], o: &Object| -> Result<DMat4> {
            let l = mat4_rows(&o.matrix_parent_inverse) * own_matrix(o);
            let Some(n) = &o.parent else { return Ok(l) };
            let of = objects.iter().find(|x| x.name == *n).map(|x| x.matrix_world)
                .or_else(|| self.doc.object(n).ok().map(|x| x.matrix_world))
                .ok_or_else(|| anyhow!("merge: {}'s parent '{n}' is in neither the scene nor the part", o.name))?;
            Ok(mat4_rows(&of) * l)
        };
        let before = world(objects, &objects[i])?;
        let stored = mat4_rows(&part.meta.root_world.unwrap_or(objects[i].matrix_world));
        let f = |v: [f64; 3]| v.map(|x| x as f32 as f64);
        let r = &mut objects[i];
        r.location = f(p.location);
        r.rotation_mode = "XYZ".into();
        r.rotation_euler = f(p.rotation);
        r.parent = p.parent.clone();
        let after = world(objects, &objects[i])?;
        let near = |a: &DMat4, b: &DMat4| {
            a.to_cols_array().iter().zip(b.to_cols_array()).all(|(x, y)| (x - y).abs() <= 1e-6 + 1e-5 * y.abs())
        };
        if !near(&stored, &before) {
            return Ok(());
        }
        let r = &mut objects[i];
        let b = own_matrix(r);
        for (k, m) in [("matrix_basis", b), ("matrix_local", mat4_rows(&r.matrix_parent_inverse) * b)] {
            if !r.props.0.is_empty() {
                r.props.0.set(k, rows_mat4(&m));
            }
        }
        if after == before {
            return Ok(());
        }
        let d = after * before.inverse();
        for o in objects.iter_mut() {
            let old = mat4_rows(&o.matrix_world);
            let new = d * old;
            o.matrix_world = rows_mat4(&new);
            if let Some(v) = o.props.0.get("dimensions").and_then(Val::as_array) {
                let v: Vec<Val> = v.iter().enumerate().map(|(k, x)| {
                    let (a, b) = (old.col(k).truncate().length(), new.col(k).truncate().length());
                    Val::Num(x.as_f64().unwrap_or(0.0) * if a > 0.0 { b / a } else { 1.0 })
                }).collect();
                o.props.0.set("dimensions", v);
            }
        }
        Ok(())
    }

    fn append(&mut self, part: &mut Part, image_list: Vec<String>) -> Result<Vec<ObjectId>> {
        let s = std::mem::take(&mut part.scene);
        let first = self.doc.fcurves.len();
        self.now += 1;
        for mut f in s.fcurves {
            if f.own.is_none() {
                f.set_own(OwnKeys::default());
            }
            self.doc.fcurves.push(Arc::new(f));
            self.curve_written.push(self.now);
        }
        for mut a in s.actions {
            a.fcurves.iter_mut().for_each(|c| *c += first);
            self.add(a);
        }
        for mut a in s.anim {
            // One on a datablock shared by name: the scene's stays.
            if self.doc.anim_index(&a.owner).is_some() {
                continue;
            }
            a.drivers.iter_mut().for_each(|d| d.fcurve += first);
            for t in &mut a.nla_tracks {
                graph::each_strip_mut(&mut t.strips, &mut |s| s.fcurves.iter_mut().for_each(|c| *c += first));
            }
            self.doc.add_anim(a)?;
            self.anim_written.push(self.now);
        }
        let mut objects = Vec::with_capacity(s.objects.len());
        for mut o in s.objects {
            if o.props.0.is_empty() {
                let new: Object = defaults::record(&format!("object/{}", o.kind))?;
                o.props = new.props;
            }
            // One made in memory was never evaluated: a new object's basis and no box. The basis is its channels'; the
            // box follows when the scene is saved.
            let m = own_matrix(&o).as_mat4().as_dmat4();
            let numbers = |k: &str| o.props.0.get(k).and_then(Val::as_array).map(|v| v.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect::<Vec<_>>());
            let bare = o.kind == "MESH" && numbers("bound_box").is_some_and(|b| b.iter().all(|&x| x == 0.0));
            let unset = m != DMat4::IDENTITY && numbers("matrix_basis").is_some_and(|b| b == rows_mat4(&DMat4::IDENTITY));
            if unset {
                o.props.0.set("matrix_basis", rows_mat4(&m));
                o.props.0.set("matrix_local", rows_mat4(&(mat4_rows(&o.matrix_parent_inverse) * m)));
            }
            let id = self.add(o);
            if bare {
                self.meshes.boxless.insert(id.slot);
            }
            objects.push(id);
        }
        s.armatures.into_iter().for_each(|x| {
            self.add(x);
        });
        s.meshes.into_iter().for_each(|x| {
            self.add(x);
        });
        s.shape_keys.into_iter().for_each(|x| {
            self.add(x);
        });
        s.curves.into_iter().for_each(|x| {
            self.add(x);
        });
        s.cameras.into_iter().for_each(|x| {
            self.add(x);
        });
        s.lights.into_iter().for_each(|x| {
            self.add(x);
        });
        for m in s.materials {
            if self.find::<Material>(&m.name).is_none() {
                self.add(m);
            }
        }
        for g in s.node_groups {
            if !self.doc.node_groups.contains(&g) {
                self.doc.node_groups.push(g);
            }
        }
        for n in image_list {
            if !self.doc.images.contains(&n) {
                self.doc.images.push(n);
            }
        }
        // The stages' collections first, then the part's own.
        let mut collections = s.collections;
        collections.sort_by_key(|c| c.own);
        for c in collections {
            let name = c.collection.name.clone();
            match self.find::<Collection>(&name).filter(|_| !c.own) {
                Some(id) => {
                    let have = self.edit(id);
                    for x in c.collection.objects {
                        if !have.objects.contains(&x) {
                            have.objects.push(x);
                        }
                    }
                    for x in c.collection.children {
                        if !have.children.contains(&x) {
                            have.children.push(x);
                        }
                    }
                }
                None => {
                    self.add(c.collection);
                    if !c.own {
                        let m = self.master();
                        self.edit(m).children.push(name.clone());
                    }
                    self.layer_collection(&name, c.layer_collection.as_ref());
                }
            }
        }
        Ok(objects)
    }

    /// Drives each of `root`'s custom properties `follows` from the first set, by name, that has one of the same name.
    fn follow_sets(&mut self, root: &str, follows: &[String]) -> Result<()> {
        for prop in follows {
            let set = self.ids::<Object>().into_iter().filter(|&o| {
                let o = &self[o];
                o.name != root && o.custom.0.contains_key("mk_set") && o.custom.0.contains_key(prop)
            });
            if let Some(set) = set.min_by(|&a, &b| self[a].name.cmp(&self[b].name)) {
                let path = format!("[\"{prop}\"]");
                let root = self.get::<Object>(root)?;
                self.drive(root, &path, 0, "SCRIPTED", "s", &[("s", set.into(), &path)])?;
            }
        }
        Ok(())
    }

    /// What a maker did to other parts' objects: an action it assigned, the selection.
    fn effects(&mut self, effects: &[Value], names: &Names) -> Result<()> {
        for e in effects {
            let (c, own) = (e["owner"][0].as_str().unwrap_or(""), e["owner"][1].as_str().unwrap_or(""));
            ensure!(c == "objects", "a part's effect on a datablock of '{c}' is not one the scene knows");
            let from = self.origin.iter().find(|(k, v)| k.0 == Kind::Object && v.1 == own).and_then(|(k, _)| self.slots[0].at(k.1));
            let ob = match from {
                Some(i) => self.id_at(i),
                None => self.get::<Object>(own)?,
            };
            if let Some(a) = e["anim"].as_object() {
                let n = a["action"].as_str().unwrap_or("");
                let n = names.get("actions").and_then(|m| m.get(n)).map_or(n, |x| x).to_string();
                let action = self.get::<Action>(&n)?;
                self.set_action(ob, Some(action))?;
                let ad = self.anim_mut(ob)?;
                if let Some(v) = a.get("action_extrapolation").and_then(Value::as_str) {
                    ad.action_extrapolation = v.into();
                }
                if let Some(v) = a.get("action_blend_type").and_then(Value::as_str) {
                    ad.action_blend_type = v.into();
                }
                if let Some(v) = a.get("action_influence").and_then(Value::as_f64) {
                    ad.action_influence = v;
                }
                if let Some(v) = a.get("use_nla").and_then(Value::as_bool) {
                    ad.use_nla = v;
                }
            }
            if let Some(v) = e.get("select").and_then(Value::as_bool) {
                self.settle_object(ob.slot).props.0.set("select", v);
                self.selected.push(ob.slot);
            }
        }
        Ok(())
    }
}

/// A maker's value with its datablocks under the scene's names.
fn renamed(v: &Value, names: &Names) -> Value {
    match v {
        Value::Object(m) if m.len() == 1 && m.contains_key("$id") => {
            let (c, n) = (m["$id"][0].as_str().unwrap_or(""), m["$id"][1].as_str().unwrap_or(""));
            let n = names.get(c).and_then(|m| m.get(n)).map_or(n, |x| x);
            serde_json::json!({"$id": [c, n]})
        }
        Value::Object(m) => Value::Object(m.iter().map(|(k, v)| (k.clone(), renamed(v, names))).collect()),
        Value::Array(a) => Value::Array(a.iter().map(|v| renamed(v, names)).collect()),
        v => v.clone(),
    }
}
