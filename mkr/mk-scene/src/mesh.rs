//! Meshes: a part's or a stage's rest mesh as flat columns, shape keys and attributes written on it, its evaluated
//! vertices, and its dump beside a saved scene.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use anyhow::{Context, Result, anyhow, bail, ensure};
use mk_base::xf::Matrix4;
use mkr_rig::meshcache::{Attribute as RigAttribute, Mesh as RigMesh, MeshCache, NormalsDomain, Numbers, PointCache, Settings, Values};
use mkr_rig::scene::{KeyBlock, Kind, Object, ShapeKeys};
use mkr_rig::skin::{SceneSkin, Spec};
use rayon::prelude::*;
use serde_json::{Value, json};

use crate::clnor::{self, Custom};
use crate::defaults;
use crate::ids::{KeysId, MeshId, ObjectId, id_type};
use crate::sample::Request;
use crate::scene::{Scene, unique};
use crate::stand::{Version, corners, deformed};

/// What a mesh attribute has a value of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Domain {
    Point,
    Edge,
    Face,
    Corner,
}
impl Domain {
    fn name(self) -> &'static str {
        match self {
            Domain::Point => "POINT",
            Domain::Edge => "EDGE",
            Domain::Face => "FACE",
            Domain::Corner => "CORNER",
        }
    }
}

/// An attribute's values: `Float` a number each, `Vector` three, `Color` four, `Pair` two.
#[derive(Debug, Clone, PartialEq)]
pub enum AttributeData {
    Float(Vec<f32>),
    Vector(Vec<[f32; 3]>),
    Color(Vec<[f32; 4]>),
    Pair(Vec<[f32; 2]>),
    Int(Vec<i32>),
    Bool(Vec<u8>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Attribute {
    pub name: String,
    pub domain: Domain,
    pub data: AttributeData,
}

/// A mesh at rest: no modifier, no shape key applied. Object space, 32 bits.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MeshData {
    pub positions: Vec<[f32; 3]>,
    pub edges: Vec<[u32; 2]>,
    /// Each corner's vertex and edge.
    pub corner_verts: Vec<u32>,
    pub corner_edges: Vec<u32>,
    /// Face f's corners are `face_offsets[f] .. face_offsets[f + 1]`.
    pub face_offsets: Vec<u32>,
    /// The loop triangles as corners, and each one's face.
    pub triangles: Vec<[u32; 3]>,
    pub triangle_faces: Vec<u32>,
    pub material_index: Vec<i32>,
    /// Corner normals; `custom_normals`: they were set, not computed from the faces.
    pub corner_normals: Vec<[f32; 3]>,
    pub custom_normals: bool,
    pub vertex_groups: Vec<String>,
    /// Vertex v's weights are `deform_offsets[v] .. deform_offsets[v + 1]` of `deform_groups` and `deform_weights`.
    pub deform_offsets: Vec<u32>,
    pub deform_groups: Vec<u32>,
    pub deform_weights: Vec<f32>,
    /// Shape key blocks' positions, the reference first.
    pub shape_keys: Vec<(String, Vec<[f32; 3]>)>,
    pub uv: Vec<(String, Vec<[f32; 2]>)>,
    /// Every other attribute (`sharp_edge`, `sharp_face` too).
    pub attributes: Vec<Attribute>,
    pub materials: Vec<Option<String>>,
}

/// An evaluated mesh: vertices in the object's space (modifiers, shape keys, the armature applied).
#[derive(Debug, Clone)]
pub struct EvaluatedMesh {
    pub vertices: Vec<[f32; 3]>,
    /// Its faces and triangles.
    pub rest: Arc<MeshData>,
    /// World = `matrix_world` · vertex.
    pub matrix_world: Matrix4,
    pub frame: f64,
}
impl EvaluatedMesh {
    /// The vertices in world space.
    pub fn world(&self) -> Vec<[f32; 3]> {
        let m = &self.matrix_world.0;
        // Blender's product: 32-bit numbers summed in 64, rounded once.
        self.vertices.iter().map(|p| {
            std::array::from_fn(|i| {
                (m[i][0] as f64 * p[0] as f64 + m[i][1] as f64 * p[1] as f64 + m[i][2] as f64 * p[2] as f64 + m[i][3] as f64) as f32
            })
        }).collect()
    }
}

/// The box of points in Blender's corner order (zero without one).
pub(crate) fn box_corners(p: &[[f32; 3]]) -> [[f32; 3]; 8] {
    if p.is_empty() {
        return [[0.0; 3]; 8];
    }
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for q in p {
        for k in 0..3 {
            lo[k] = lo[k].min(q[k]);
            hi[k] = hi[k].max(q[k]);
        }
    }
    corners(lo, hi)
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f64; 3] {
    std::array::from_fn(|k| a[k] as f64 - b[k] as f64)
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

impl MeshData {
    /// A mesh of faces (`counts` corners each, `corners` their vertices), its edges, triangles and corner edges made.
    /// A quad is cut on its 0-2 diagonal, on 1-3 where that folds it; an n-gon as a fan from its first corner.
    pub fn from_faces(positions: Vec<[f32; 3]>, counts: &[u32], corners: Vec<u32>) -> Result<MeshData> {
        ensure!(counts.iter().map(|&c| c as usize).sum::<usize>() == corners.len(), "a mesh whose faces' corners are not its corners");
        ensure!(corners.iter().all(|&c| (c as usize) < positions.len()), "a face's corner past the mesh's vertices");
        let mut face_offsets = Vec::with_capacity(counts.len() + 1);
        face_offsets.push(0);
        let mut at = 0;
        for c in counts {
            at += c;
            face_offsets.push(at);
        }
        let mut m = MeshData {
            material_index: vec![0; counts.len()],
            deform_offsets: vec![0; positions.len() + 1],
            positions,
            corner_verts: corners,
            face_offsets,
            ..MeshData::default()
        };
        m.join_edges();
        m.triangulate();
        Ok(m)
    }
    /// A mesh of edges alone.
    pub fn from_edges(positions: Vec<[f32; 3]>, edges: Vec<[u32; 2]>) -> MeshData {
        MeshData { deform_offsets: vec![0; positions.len() + 1], positions, edges, face_offsets: vec![0], ..MeshData::default() }
    }

    /// Adds the faces' edges it lacks, in the order the corners first meet them, and each corner's edge.
    fn join_edges(&mut self) {
        let mut have: HashMap<[u32; 2], u32> =
            self.edges.iter().enumerate().map(|(i, e)| ([e[0].min(e[1]), e[0].max(e[1])], i as u32)).collect();
        let mut of = Vec::with_capacity(self.corner_verts.len());
        for f in self.face_offsets.windows(2) {
            let c = &self.corner_verts[f[0] as usize..f[1] as usize];
            for i in 0..c.len() {
                let (a, b) = (c[i], c[(i + 1) % c.len()]);
                let k = [a.min(b), a.max(b)];
                of.push(*have.entry(k).or_insert_with(|| {
                    self.edges.push(k);
                    self.edges.len() as u32 - 1
                }));
            }
        }
        self.corner_edges = of;
    }
    fn triangulate(&mut self) {
        for (f, w) in self.face_offsets.windows(2).enumerate() {
            let (s, n) = (w[0], w[1] - w[0]);
            let p = |i: u32| self.positions[self.corner_verts[(s + i) as usize] as usize];
            let mut tri = |a: u32, b: u32, c: u32| {
                self.triangles.push([s + a, s + b, s + c]);
                self.triangle_faces.push(f as u32);
            };
            if n == 4 {
                let (ab, ac, ad) = (sub(p(1), p(0)), sub(p(2), p(0)), sub(p(3), p(0)));
                let (x, y) = (cross(ab, ac), cross(ac, ad));
                if x[0] * y[0] + x[1] * y[1] + x[2] * y[2] <= 0.0 {
                    tri(0, 1, 3);
                    tri(1, 2, 3);
                } else {
                    tri(0, 1, 2);
                    tri(0, 2, 3);
                }
            } else {
                (1..n.saturating_sub(1)).for_each(|i| tri(0, i, i + 1));
            }
        }
    }

    pub fn faces(&self) -> usize {
        self.face_offsets.len().saturating_sub(1)
    }
    /// The triangles as vertices.
    pub fn triangle_verts(&self) -> impl Iterator<Item = [u32; 3]> + '_ {
        self.triangles.iter().map(|t| t.map(|c| self.corner_verts[c as usize]))
    }
    /// Each face's area (half its Newell normal's length) and centre (its vertices' mean).
    pub fn face_areas(&self) -> Vec<(f32, [f32; 3])> {
        self.face_offsets.windows(2).map(|w| {
            let c = &self.corner_verts[w[0] as usize..w[1] as usize];
            let p = |i: usize| self.positions[c[i % c.len()] as usize].map(|x| x as f64);
            let (mut n, mut m) = ([0.0; 3], [0.0; 3]);
            for i in 0..c.len() {
                let x = cross(p(i), p(i + 1));
                for k in 0..3 {
                    n[k] += x[k];
                    m[k] += p(i)[k];
                }
            }
            let k = c.len() as f64;
            ((0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt()) as f32, m.map(|x| (x / k) as f32))
        }).collect()
    }
    /// A vertex group's weight on each vertex (0 off it).
    pub fn weights(&self, group: &str) -> Option<Vec<f32>> {
        let g = self.vertex_groups.iter().position(|x| x == group)? as u32;
        Some(self.deform_offsets.windows(2).map(|w| {
            (w[0] as usize..w[1] as usize).find(|&i| self.deform_groups[i] == g).map_or(0.0, |i| self.deform_weights[i])
        }).collect())
    }
    pub fn attribute(&self, name: &str) -> Option<&Attribute> {
        self.attributes.iter().find(|a| a.name == name)
    }
    pub fn shape_key(&self, name: &str) -> Option<&[[f32; 3]]> {
        self.shape_keys.iter().find(|k| k.0 == name).map(|k| &k.1[..])
    }

    /// The mesh dump in a folder (`mesh.json`, `mesh.bin`; docs/native_build.md, "The mesh dump").
    pub fn read(dir: &Path) -> Result<MeshData> {
        let at = || format!("mesh dump {}", dir.display());
        let read = |n: &str| std::fs::read(dir.join(n)).with_context(at);
        MeshData::parse(&read("mesh.json")?, &read("mesh.bin")?).with_context(at)
    }

    /// The same from the bytes of its two files.
    pub fn parse(json: &[u8], bin: &[u8]) -> Result<MeshData> {
        let doc: Value = serde_json::from_slice(json)?;
        fn column<T: bytemuck::Pod>(doc: &Value, bin: &[u8], name: &str) -> Result<Vec<T>> {
            let a = &doc["arrays"][name];
            let n: u64 = a["shape"].as_array().ok_or_else(|| anyhow!("no array '{name}'"))?.iter().filter_map(Value::as_u64).product();
            let size: usize = a["dtype"].as_str().and_then(|d| d[2..].parse().ok()).ok_or_else(|| anyhow!("array '{name}' has no type"))?;
            let (o, len) = (a["offset"].as_u64().unwrap_or(0) as usize, n as usize * size);
            let b = bin.get(o..o + len).ok_or_else(|| anyhow!("array '{name}' ends past the file"))?;
            ensure!(len % size_of::<T>() == 0, "array '{name}' is not rows of {} bytes", size_of::<T>());
            Ok(b.chunks_exact(size_of::<T>()).map(bytemuck::pod_read_unaligned).collect())
        }
        let has = |n: &str| doc["arrays"].get(n).is_some();
        let names = |k: &str| -> Vec<String> {
            doc[k].as_array().into_iter().flatten().filter_map(|x| x.as_str().map(String::from)).collect()
        };
        let mut m = MeshData {
            positions: column(&doc, bin, "position")?,
            edges: column(&doc, bin, "edge_verts")?,
            corner_verts: column(&doc, bin, "corner_vert")?,
            corner_edges: column(&doc, bin, "corner_edge")?,
            face_offsets: column(&doc, bin, "face_offsets")?,
            triangles: column(&doc, bin, "tri_corners")?,
            triangle_faces: column(&doc, bin, "tri_face")?,
            corner_normals: column(&doc, bin, "corner_normal")?,
            custom_normals: doc["has_custom_normals"].as_bool().unwrap_or(false),
            vertex_groups: names("vertex_groups"),
            materials: doc["materials"].as_array().into_iter().flatten().map(|x| x.as_str().map(String::from)).collect(),
            ..MeshData::default()
        };
        if has("deform_offsets") {
            m.deform_offsets = column(&doc, bin, "deform_offsets")?;
            m.deform_groups = column(&doc, bin, "deform_group")?;
            m.deform_weights = column(&doc, bin, "deform_weight")?;
        } else {
            m.deform_offsets = vec![0; m.positions.len() + 1];
        }
        let keys = names("shape_keys");
        if !keys.is_empty() && has("shape_key_position") {
            let p: Vec<[f32; 3]> = column(&doc, bin, "shape_key_position")?;
            let n = m.positions.len();
            m.shape_keys = keys.into_iter().enumerate().map(|(i, k)| (k, p[i * n..(i + 1) * n].to_vec())).collect();
        }
        m.material_index = vec![0; m.faces()];
        let maps = names("uv_maps");
        for a in doc["attributes"].as_array().into_iter().flatten() {
            let (Some(name), Some(array)) = (a["name"].as_str(), a["array"].as_str()) else { continue };
            if name == "material_index" {
                m.material_index = column(&doc, bin, array)?;
                continue;
            }
            if maps.iter().any(|n| n == name) {
                m.uv.push((name.into(), column(&doc, bin, array)?));
                continue;
            }
            let domain = match a["domain"].as_str() {
                Some("EDGE") => Domain::Edge,
                Some("FACE") => Domain::Face,
                Some("CORNER") => Domain::Corner,
                _ => Domain::Point,
            };
            let data = match a["data_type"].as_str() {
                Some("FLOAT") => AttributeData::Float(column(&doc, bin, array)?),
                Some("FLOAT_VECTOR") => AttributeData::Vector(column(&doc, bin, array)?),
                Some("FLOAT_COLOR") => AttributeData::Color(column(&doc, bin, array)?),
                Some("FLOAT2") => AttributeData::Pair(column(&doc, bin, array)?),
                Some("INT") => AttributeData::Int(column(&doc, bin, array)?),
                Some("BOOLEAN") => AttributeData::Bool(column(&doc, bin, array)?),
                // The bake and the stages read none of the others.
                _ => continue,
            };
            m.attributes.push(Attribute { name: name.into(), domain, data });
        }
        Ok(m)
    }

    /// Writes its dump into `dir`, as mesh `mesh` of object `object`; `blocks`: its shape keys' settings.
    pub fn write(&self, dir: &Path, object: &str, mesh: &str, blocks: &[KeyBlock]) -> Result<()> {
        let [json, bin] = self.dump(object, mesh, blocks)?;
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("mesh.bin"), bin)?;
        std::fs::write(dir.join("mesh.json"), json)?;
        Ok(())
    }

    /// The bytes of its dump: `mesh.json`, `mesh.bin`.
    pub fn dump(&self, object: &str, mesh: &str, blocks: &[KeyBlock]) -> Result<[Vec<u8>; 2]> {
        let mut bin: Vec<u8> = Vec::new();
        let mut arrays = serde_json::Map::new();
        let mut put = |name: &str, dtype: &str, shape: &[usize], bytes: &[u8]| {
            bin.resize(bin.len().next_multiple_of(16), 0);
            arrays.insert(name.into(), json!({"offset": bin.len(), "dtype": dtype, "shape": shape}));
            bin.extend_from_slice(bytes);
        };
        fn b<T: bytemuck::NoUninit>(v: &[T]) -> &[u8] {
            bytemuck::cast_slice(v)
        }
        let (nv, nc) = (self.positions.len(), self.corner_verts.len());
        put("position", "<f4", &[nv, 3], b(&self.positions));
        put("edge_verts", "<u4", &[self.edges.len(), 2], b(&self.edges));
        put("corner_vert", "<u4", &[nc], b(&self.corner_verts));
        put("corner_edge", "<u4", &[nc], b(&self.corner_edges));
        put("face_offsets", "<u4", &[self.face_offsets.len()], b(&self.face_offsets));
        put("tri_corners", "<u4", &[self.triangles.len(), 3], b(&self.triangles));
        put("tri_face", "<u4", &[self.triangles.len()], b(&self.triangle_faces));
        put("corner_normal", "<f4", &[nc, 3], b(&self.corner_normals));
        put("deform_offsets", "<u4", &[self.deform_offsets.len()], b(&self.deform_offsets));
        put("deform_group", "<u4", &[self.deform_groups.len()], b(&self.deform_groups));
        put("deform_weight", "<f4", &[self.deform_weights.len()], b(&self.deform_weights));
        let mut attributes = Vec::new();
        let mut attribute = |name: &str, domain: &str, kind: &str| {
            attributes.push(json!({"name": name, "domain": domain, "data_type": kind, "array": format!("attr:{name}")}))
        };
        for (n, v) in &self.uv {
            put(&format!("attr:{n}"), "<f4", &[v.len(), 2], b(v));
            attribute(n, "CORNER", "FLOAT2");
        }
        if self.faces() > 0 {
            put("attr:material_index", "<i4", &[self.faces()], b(&self.material_index));
            attribute("material_index", "FACE", "INT");
        }
        for a in &self.attributes {
            let n = format!("attr:{}", a.name);
            let kind = match &a.data {
                AttributeData::Float(v) => { put(&n, "<f4", &[v.len()], b(v)); "FLOAT" }
                AttributeData::Vector(v) => { put(&n, "<f4", &[v.len(), 3], b(v)); "FLOAT_VECTOR" }
                AttributeData::Color(v) => { put(&n, "<f4", &[v.len(), 4], b(v)); "FLOAT_COLOR" }
                AttributeData::Pair(v) => { put(&n, "<f4", &[v.len(), 2], b(v)); "FLOAT2" }
                AttributeData::Int(v) => { put(&n, "<i4", &[v.len()], b(v)); "INT" }
                AttributeData::Bool(v) => { put(&n, "|u1", &[v.len()], v); "BOOLEAN" }
            };
            attribute(&a.name, a.domain.name(), kind);
        }
        let keyed = !self.shape_keys.is_empty();
        let names: Vec<&str> = if blocks.is_empty() { self.shape_keys.iter().map(|k| k.0.as_str()).collect() } else { blocks.iter().map(|k| k.name.as_str()).collect() };
        if keyed {
            let all: Vec<[f32; 3]> = names.iter().flat_map(|n| self.shape_key(n).unwrap_or(&self.positions).iter().copied()).collect();
            put("shape_key_position", "<f4", &[names.len(), nv, 3], b(&all));
        }
        let settings: Vec<Value> = names.iter().map(|n| {
            let k = blocks.iter().find(|k| k.name == *n);
            json!({"name": n, "relative_key": k.and_then(|k| k.relative_key.as_deref()).unwrap_or(names[0]),
                   "mute": k.is_some_and(|k| k.mute), "vertex_group": k.map_or("", |k| &k.vertex_group)})
        }).collect();
        let maps: Vec<&String> = self.uv.iter().map(|u| &u.0).collect();
        let doc = json!({
            "format": 2, "object": object, "mesh": mesh, "vertices": nv, "edges": self.edges.len(), "faces": self.faces(),
            "corners": nc, "triangles": self.triangles.len(), "normals_domain": "CORNER",
            "has_custom_normals": self.custom_normals, "materials": self.materials, "uv_maps": maps,
            "uv_active": maps.first(), "uv_active_render": maps.first(),
            "shape_keys": if keyed { json!(names) } else { Value::Null },
            "shape_key_blocks": if keyed { json!(settings) } else { Value::Null },
            "vertex_groups": self.vertex_groups, "attributes": attributes, "arrays": arrays,
        });
        Ok([serde_json::to_vec(&doc)?, bin])
    }

    /// Its corner normals as the bake reads them: a part's own; for a mesh a stage made, the ones it was given (else
    /// its vertices', by their faces' area) through Blender's storage of custom normals.
    pub(crate) fn settle_normals(&mut self, made: bool) {
        let given = self.corner_normals.len() == self.corner_verts.len();
        if given && !made {
            return;
        }
        self.corner_normals = if given {
            clnor::stored(self, Custom::Corners(&self.corner_normals))
        } else {
            clnor::stored(self, Custom::Vertices(&clnor::by_area(self)))
        };
        self.custom_normals = true;
    }

    /// For the evaluator's skin.
    pub(crate) fn to_rig(&self, object: &str, mesh: &str, known: &KeyForms) -> RigMesh {
        let bools = |n: &str, len: usize| match self.attribute(n).map(|a| &a.data) {
            Some(AttributeData::Bool(v)) => v.iter().map(|&x| x != 0).collect(),
            _ => vec![false; len],
        };
        let numbers = |a: &Attribute| {
            let values = match &a.data {
                AttributeData::Float(v) => Numbers::Floats(v.clone()),
                AttributeData::Vector(v) => Numbers::Floats(v.as_flattened().to_vec()),
                AttributeData::Color(v) => Numbers::Colors(v.as_flattened().to_vec()),
                AttributeData::Int(v) => Numbers::Ints(v.clone()),
                AttributeData::Pair(_) | AttributeData::Bool(_) => return None,
            };
            Some(RigAttribute { name: a.name.clone(), domain: a.domain.name().into(), values })
        };
        let slots = (self.faces() > 0).then(|| RigAttribute {
            name: "material_index".into(),
            domain: "FACE".into(),
            values: Numbers::Ints(self.material_index.clone()),
        });
        RigMesh {
            object: object.into(),
            name: mesh.into(),
            positions: self.positions.clone(),
            edges: self.edges.clone(),
            corner_verts: self.corner_verts.clone(),
            corner_edges: self.corner_edges.clone(),
            face_offsets: self.face_offsets.clone(),
            sharp_edges: bools("sharp_edge", self.edges.len()),
            sharp_faces: bools("sharp_face", self.faces()),
            normals_domain: NormalsDomain::Corner,
            custom_normals: None,
            rest_corner_normals: self.corner_normals.as_flattened().to_vec(),
            vertex_groups: self.vertex_groups.clone(),
            deform_offsets: self.deform_offsets.clone(),
            deform_groups: self.deform_groups.clone(),
            deform_weights: self.deform_weights.clone(),
            shape_keys: (!self.shape_keys.is_empty()).then(|| self.shape_keys.iter().map(|k| k.0.clone()).collect()),
            shape_key_positions: known.of(&self.shape_keys),
            tri_corners: self.triangles.clone(),
            tri_faces: self.triangle_faces.clone(),
            attributes: slots.into_iter().chain(self.attributes.iter().filter_map(numbers)).collect(),
            uv: !self.uv.is_empty(),
            evaluated: false,
        }
    }
}

/// A mesh's data: in memory, or in a dump read when first asked.
#[derive(Clone)]
enum Source {
    Here(Arc<MeshData>),
    Dump(PathBuf, Arc<OnceLock<Arc<MeshData>>>),
}

/// What a deformed mesh deforms by, as it was when its part was merged: its box is the part's until that changes.
struct Inputs {
    world: [f64; 16],
    armatures: Vec<Arc<Object>>,
    keys: Option<Arc<ShapeKeys>>,
}

/// The scene's rest meshes, by mesh datablock (slot).
#[derive(Default)]
pub(crate) struct Meshes {
    of: HashMap<u32, Source>,
    /// Made by a stage (its box is its vertices').
    made: HashSet<u32>,
    /// Objects (by slot) that came with a part without a box.
    pub boxless: HashSet<u32>,
    /// Made or changed by a stage: written beside the scene for the bake.
    pub handed: HashSet<u32>,
    merged: HashMap<u32, Inputs>,
    /// The skin's form of a mesh, while its data is the same.
    rig: HashMap<u32, (Arc<MeshData>, Arc<RigMesh>)>,
    /// The bake's form of a mesh as a datablock has it; whether of one nothing deforms (`Scene::rig_mesh`).
    pub rest: Mutex<HashMap<(u32, bool), Arc<RigMesh>>>,
    pub key_forms: KeyForms,
}

/// The shape keys' positions the skins' forms in use hold: a form with the same ones as another shares its copy (the
/// members of one model, a hundred megabytes each).
#[derive(Default)]
pub struct KeyForms(Mutex<Vec<Weak<Vec<[f32; 3]>>>>);

impl KeyForms {
    fn of(&self, keys: &[(String, Vec<[f32; 3]>)]) -> Arc<Vec<[f32; 3]>> {
        let n = keys.iter().map(|k| k.1.len()).sum();
        if n == 0 {
            return Arc::default();
        }
        let same = |have: &[[f32; 3]]| {
            let mut rest = have;
            have.len() == n && keys.iter().all(|k| {
                let (a, after) = rest.split_at(k.1.len());
                rest = after;
                bytemuck::cast_slice::<_, u8>(a) == bytemuck::cast_slice::<_, u8>(&k.1)
            })
        };
        let mut known = self.0.lock().expect("no one stops halfway");
        known.retain(|k| k.strong_count() > 0);
        if let Some(k) = known.iter().filter_map(Weak::upgrade).find(|k| same(k)) {
            return k;
        }
        let mut all = Vec::with_capacity(n);
        keys.iter().for_each(|k| all.extend_from_slice(&k.1));
        let all = Arc::new(all);
        known.push(Arc::downgrade(&all));
        all
    }
}

impl Meshes {
    /// Frees the skin's forms: the bake reads its own (`Scene::rig_mesh`).
    pub fn free_rigs(&mut self) {
        self.rig = HashMap::new();
    }
    fn changed(&mut self, slot: u32) {
        let rest = self.rest.get_mut().expect("no one stops halfway");
        rest.remove(&(slot, false));
        rest.remove(&(slot, true));
    }
    pub fn made(&mut self, slot: u32, m: Arc<MeshData>) {
        self.changed(slot);
        self.of.insert(slot, Source::Here(m));
        self.made.insert(slot);
        self.handed.insert(slot);
    }
    pub fn came(&mut self, slot: u32, m: Arc<MeshData>) {
        self.changed(slot);
        self.of.insert(slot, Source::Here(m));
    }
    pub fn came_from(&mut self, slot: u32, dir: PathBuf) {
        self.changed(slot);
        self.of.insert(slot, Source::Dump(dir, Arc::default()));
    }
    pub fn forget(&mut self, slot: u32) {
        self.of.remove(&slot);
        self.made.remove(&slot);
        self.handed.remove(&slot);
        self.rig.remove(&slot);
        self.changed(slot);
    }
    /// The dump a mesh is still read from.
    pub fn folder(&self, slot: u32) -> Option<&Path> {
        match self.of.get(&slot) {
            Some(Source::Dump(dir, _)) => Some(dir),
            _ => None,
        }
    }
    pub fn has(&self, slot: u32) -> bool {
        self.of.contains_key(&slot)
    }
    pub fn made_here(&self, slot: u32) -> Option<&Arc<MeshData>> {
        match self.of.get(&slot) {
            Some(Source::Here(m)) if self.made.contains(&slot) => Some(m),
            _ => None,
        }
    }
    pub fn get(&self, slot: u32) -> Result<Arc<MeshData>> {
        match self.of.get(&slot) {
            Some(Source::Here(m)) => Ok(m.clone()),
            Some(Source::Dump(dir, m)) => {
                if let Some(m) = m.get() {
                    return Ok(m.clone());
                }
                let new = Arc::new(MeshData::read(dir)?);
                Ok(m.get_or_init(|| new).clone())
            }
            None => bail!("no mesh dump for it"),
        }
    }
}

impl Scene {
    /// A mesh object's rest mesh: a stage's, or its part's with the shape keys and attributes written since.
    pub fn geometry(&self, ob: ObjectId) -> Result<Arc<MeshData>> {
        let m = self.mesh_of(ob)?;
        self.meshes.get(m.slot).with_context(|| format!("sc.geometry('{}')", self[ob].name))
    }
    /// Says where a mesh object's rest mesh is dumped (a part's, for a scene read back from a file). A mesh a stage
    /// handed over beside the scene keeps that one.
    pub fn mesh_dump(&mut self, ob: ObjectId, dir: PathBuf) -> Result<()> {
        let m = self.mesh_of(ob)?;
        if !self.meshes.handed.contains(&m.slot) {
            self.meshes.came_from(m.slot, dir);
        }
        Ok(())
    }
    /// Gives a mesh datablock other data; its name, materials and shape keys' settings stay. Handed to the bake.
    pub fn set_geometry(&mut self, m: MeshId, data: MeshData) {
        let n = data.positions.len();
        if self[m].vertices != n {
            self.edit(m).vertices = n;
        }
        self.meshes.made(m.slot, Arc::new(data));
    }
    fn change_mesh(&mut self, m: MeshId, with: impl FnOnce(&mut MeshData)) -> Result<()> {
        let mut d = self.meshes.get(m.slot)?;
        // The skin's copy of the old data goes, so this one is changed in place when nothing else holds it.
        self.meshes.rig.remove(&m.slot);
        self.meshes.changed(m.slot);
        self.meshes.of.remove(&m.slot);
        with(Arc::make_mut(&mut d));
        self.meshes.of.insert(m.slot, Source::Here(d));
        self.meshes.handed.insert(m.slot);
        Ok(())
    }

    /// Writes shape key `name` of a mesh object at `positions` (its own space): "Basis" made from its vertices when it
    /// has no keys, the block made when missing; then slider 0 to `slider_max`, value 0. The key datablock.
    pub fn shape_key(&mut self, ob: ObjectId, name: &str, positions: &[[f32; 3]], slider_max: f64) -> Result<KeysId> {
        let m = self.mesh_of(ob)?;
        let rest = self.geometry(ob)?;
        ensure!(positions.len() == rest.positions.len(), "shape_key '{name}' of '{}': {} positions, the mesh has {}", self[ob].name, positions.len(), rest.positions.len());
        let key = match self[m].shape_keys.as_deref().and_then(|k| self.find::<ShapeKeys>(k)) {
            Some(k) => k,
            None => self.add_block(ob, m, "Basis")?.0,
        };
        let block = match self[key].blocks.iter().any(|b| b.name == name) {
            true => name.to_string(),
            false => self.add_block(ob, m, name)?.1,
        };
        let b = self.edit(key).blocks.iter_mut().find(|b| b.name == block).expect("made above");
        (b.slider_min, b.slider_max, b.value) = (0.0, (slider_max as f32).clamp(0.001, 10.0) as f64, 0.0);
        self.change_mesh(m, |d| {
            if d.shape_keys.is_empty() && block != "Basis" {
                d.shape_keys.push(("Basis".into(), d.positions.clone()));
            }
            match d.shape_keys.iter_mut().find(|k| k.0 == block) {
                Some(k) => k.1 = positions.to_vec(),
                None => d.shape_keys.push((block, positions.to_vec())),
            }
        })?;
        Ok(key)
    }
    /// `Object.shape_key_add`: a block's settings, the key datablock made with the first.
    fn add_block(&mut self, ob: ObjectId, m: MeshId, name: &str) -> Result<(KeysId, String)> {
        let key = match self[m].shape_keys.as_deref().and_then(|k| self.find::<ShapeKeys>(k)) {
            Some(k) => k,
            None => {
                let mut k: ShapeKeys = defaults::record("shape_keys")?;
                k.name = "Key".into();
                k.user = Some(mkr_rig::scene::IdRef { id_type: id_type(Kind::Mesh).into(), name: self[m].name.clone(), library: None });
                let k = self.add(k);
                let name = self[k].name.clone();
                self.edit(m).shape_keys = Some(name);
                k
            }
        };
        // With keys, an object's active one is not in the file.
        for i in 0..self.doc.objects.len() {
            let o = &self.doc.objects[i];
            if o.kind == "MESH" && o.data.as_deref() == Some(self.name(m)) {
                self.edit(self.id_at::<Object>(i)).props.0.remove("active_shape_key");
            }
        }
        let _ = ob;
        let k = self.edit(key);
        let mut b: KeyBlock = defaults::record(if k.blocks.is_empty() { "key_block_basis" } else { "key_block" })?;
        b.name = unique(name, |n| k.blocks.iter().any(|b| b.name == n));
        if let Some(last) = k.blocks.last() {
            b.relative_key = k.reference_key.clone();
            b.frame = (((last.frame / 100.0) as f32 + 0.1f32) as f64 * 100.0) as f32 as f64;
        } else {
            b.relative_key = Some(b.name.clone());
            k.reference_key = Some(b.name.clone());
        }
        let name = b.name.clone();
        k.blocks.push(b);
        Ok((key, name))
    }

    /// Writes an attribute of a mesh object's mesh (one there is replaced).
    pub fn attribute(&mut self, ob: ObjectId, name: &str, domain: Domain, data: AttributeData) -> Result<()> {
        let m = self.mesh_of(ob)?;
        self.change_mesh(m, |d| match d.attributes.iter_mut().find(|a| a.name == name) {
            Some(a) => a.data = data,
            None => d.attributes.push(Attribute { name: name.into(), domain, data }),
        })
    }

    /// A mesh object's evaluated mesh on `frame` (`None`: where the scene stands), which the scene does not move to.
    pub fn mesh(&mut self, ob: ObjectId, frame: Option<f64>) -> Result<EvaluatedMesh> {
        let frame = frame.unwrap_or(self.frame_current() as f64);
        let mut r = Request::new();
        r.world(ob).mesh(ob);
        let s = self.read_at(&r, &[frame])?;
        Ok(EvaluatedMesh {
            vertices: s.mesh(ob)?[0].clone(),
            rest: self.geometry(ob)?,
            matrix_world: s.matrix_world(ob)?[0],
            frame,
        })
    }

    /// A mesh object's evaluated vertices in its own space on each of `frames`, as version `v` has it.
    pub(crate) fn skinned(&mut self, v: &Version, o: u32, frames: &[f64]) -> Result<Vec<Vec<[f32; 3]>>> {
        self.skinned_by(v, o, frames, None)
    }

    /// [`Scene::skinned`]; `ready`: the one frame of `frames`, evaluated.
    pub(crate) fn skinned_by(&mut self, v: &Version, o: u32, frames: &[f64], ready: Option<&mkr_rig::frame::Frame>) -> Result<Vec<Vec<[f32; 3]>>> {
        let i = v.object(o).ok_or_else(|| anyhow!("an object its version does not hold"))?;
        let ob = &v.doc.objects[i];
        let data = ob.data.as_deref().filter(|_| ob.kind == "MESH").ok_or_else(|| anyhow!("'{}' is not a mesh object", ob.name))?;
        let m = v.doc.index_of::<mkr_rig::scene::Mesh>(data).ok_or_else(|| anyhow!("no mesh '{data}'"))?;
        let slot = v.slots[Kind::Mesh as usize].of[m];
        let rest = self.meshes.get(slot).with_context(|| format!("the evaluated mesh of '{}'", ob.name))?;
        if ob.modifiers.is_empty() && v.doc.meshes[m].shape_keys.is_none() {
            return Ok(vec![rest.positions.clone(); frames.len()]);
        }
        let mesh = match self.meshes.rig.get(&slot) {
            Some((of, r)) if Arc::ptr_eq(of, &rest) => r.clone(),
            _ => {
                let r = Arc::new(rest.to_rig(&ob.name, data, &self.meshes.key_forms));
                self.meshes.rig.insert(slot, (rest, r.clone()));
                r
            }
        };
        let at = || format!("the evaluated mesh of '{}'", ob.name);
        let ev = v.ev()?;
        let mut spec = Spec::from_scene(&v.doc, &ob.name).with_context(at)?;
        let shown: Vec<_> = spec.modifiers.iter().filter(|m| m.show_viewport).collect();
        let cache = match shown.iter().find(|m| m.kind == "MESH_CACHE") {
            None => None,
            Some(c) => {
                ensure!(shown.len() == 1, "{}: a Mesh Cache modifier among others: no recorded case of that stack", at());
                let rec = ob.modifiers.iter().find(|r| r.name == c.name).ok_or_else(|| anyhow!("{}: no modifier '{}'", at(), c.name))?;
                let settings = Settings::from_modifier(rec)?;
                let file = PointCache::open(&settings.file, settings.format).with_context(at)?;
                let fps = v.doc.scene.fps as f64 / v.doc.scene.fps_base;
                let owner = mkr_rig::scene::Owner { collection: "objects".into(), name: ob.name.clone(), embedded: None };
                let q = crate::path::quote(&c.name);
                let slots: Vec<(usize, &'static str)> = ["frame_start", "frame_scale", "eval_frame", "eval_time", "eval_factor", "factor"]
                    .into_iter()
                    .filter_map(|p| ev.anim().slot(&owner, &format!("modifiers[\"{q}\"].{p}"), 0).map(|s| (s, p)))
                    .collect();
                Some((MeshCache::new(&mesh, settings, file, fps)?, slots))
            }
        };
        spec.modifiers.retain(|m| m.kind != "MESH_CACHE");
        let skin = SceneSkin::with_spec(&v.doc, ev.layout(), &ob.name, &mesh, &spec).with_context(at)?;
        frames.par_iter().map_init(
            || (ready.is_none().then(|| (ev.state(), ev.new_frame())), skin.skin.work(), skin.skin.evaluated_local()),
            |(own, work, out), &f| {
                let fr = match (ready, own) {
                    (Some(fr), _) => fr,
                    (None, Some((st, fr))) => {
                        ev.eval_with(st, f, fr)?;
                        &*fr
                    }
                    (None, None) => unreachable!("its own frame, unless one is ready"),
                };
                skin.deform_frame(fr, work, out)?;
                if let Some((player, slots)) = &cache {
                    let mut x: Values = player.settings.values;
                    for &(s, p) in slots {
                        x.set(p, fr.slots[s])?;
                    }
                    player.positions(f, &x, &mut out.positions)?;
                }
                Ok(out.positions.clone())
            },
        ).collect()
    }

    // --------------------------------------------------------------------------------------------------- saved boxes
    fn inputs(&self, ob: ObjectId) -> Option<Inputs> {
        let o = &self[ob];
        let armatures = o.modifiers.iter().filter(|m| m.kind == "ARMATURE")
            .filter_map(|m| m.props.0.get("object")?.as_id())
            .filter_map(|i| self.doc.index_of::<Object>(&i.name)).map(|i| self.doc.objects[i].clone()).collect();
        let m = self.mesh_of(ob).ok()?;
        let keys = self[m].shape_keys.as_deref().and_then(|k| self.doc.index_of::<ShapeKeys>(k)).map(|i| self.doc.shape_keys[i].clone());
        (deformed(o) || keys.is_some()).then(|| Inputs { world: o.matrix_world, armatures, keys })
    }
    /// Notes what a merged part's deformed mesh object deforms by.
    pub(crate) fn note_inputs(&mut self, ob: ObjectId) {
        if let Some(i) = self.inputs(ob) {
            self.meshes.merged.insert(ob.slot, i);
        }
    }
    /// Whether a mesh object still deforms by what it did when its part was merged; the first change is for good.
    pub(crate) fn as_merged(&mut self, o: u32) -> bool {
        let Some(was) = self.meshes.merged.get(&o) else { return false };
        let same = self.slots[0].at(o).and_then(|i| self.inputs(self.id_at(i))).is_some_and(|now| {
            now.world == was.world
                && now.armatures.len() == was.armatures.len()
                && now.armatures.iter().zip(&was.armatures).all(|(a, b)| Arc::ptr_eq(a, b) || (a.matrix_world == b.matrix_world && a.pose == b.pose))
                && now.keys == was.keys
        });
        if !same {
            self.meshes.merged.remove(&o);
        }
        same
    }

    /// Writes the hand-over beside a saved scene: the meshes stages made or changed, and every material's lit record a
    /// stage made or changed.
    pub(crate) fn write_handover(&self, dir: &Path) -> Result<()> {
        let mut objects: Vec<(&str, u32)> = Vec::new();
        for (i, o) in self.doc.objects.iter().enumerate() {
            if o.kind == "MESH"
                && let Ok(m) = self.mesh_of(self.id_at(i))
                && self.meshes.handed.contains(&m.slot)
            {
                objects.push((&o.name, m.slot));
            }
        }
        let lit: BTreeMap<&str, &Value> = self.lit.iter().filter(|(_, l)| l.1)
            .filter_map(|(&s, l)| Some((self.doc.materials[self.slots[Kind::Material as usize].at(s)?].name.as_str(), &*l.0))).collect();
        if objects.is_empty() && lit.is_empty() {
            return Ok(());
        }
        let out = dir.join("handover");
        std::fs::create_dir_all(&out)?;
        objects.par_iter().try_for_each(|&(o, slot)| -> Result<()> {
            let mut d = (*self.meshes.get(slot)?).clone();
            let m = &self.doc.meshes[self.slots[Kind::Mesh as usize].at(slot).expect("a mesh of the scene")];
            d.materials = m.materials.clone();
            d.settle_normals(self.meshes.made.contains(&slot));
            let blocks = m.shape_keys.as_deref().and_then(|k| self.doc.shape_keys_named(k).ok()).map_or(&[][..], |k| &k.blocks);
            d.write(&out.join("meshes").join(o), o, &m.name, blocks)
        })?;
        std::fs::write(out.join("materials.json"), serde_json::to_vec(&lit)?)?;
        let names: Vec<&str> = objects.iter().map(|o| o.0).collect();
        let doc = json!({"meshes": names, "materials": lit.keys().collect::<Vec<_>>()});
        std::fs::write(out.join("handover.json"), serde_json::to_vec(&doc)?)?;
        Ok(())
    }

    /// Reads the hand-over beside the scene file read.
    pub(crate) fn read_handover(&mut self, dir: &Path) -> Result<()> {
        let out = dir.join("handover");
        let Ok(text) = std::fs::read(out.join("handover.json")) else { return Ok(()) };
        let doc: Value = serde_json::from_slice(&text)?;
        for o in doc["meshes"].as_array().into_iter().flatten().filter_map(Value::as_str) {
            if let Some(m) = self.find::<Object>(o).and_then(|o| self.mesh_of(o).ok()) {
                self.meshes.came_from(m.slot, out.join("meshes").join(o));
                self.meshes.handed.insert(m.slot);
            }
        }
        let lit: serde_json::Map<String, Value> = serde_json::from_slice(&std::fs::read(out.join("materials.json"))?)?;
        for (n, r) in lit {
            if let Some(m) = self.find::<mkr_rig::scene::Material>(&n) {
                self.set_lit(m, r);
            }
        }
        Ok(())
    }
}
