//! A part as the folder the part maker leaves (docs/native_build.md, "A part"), for what still reads parts from there.

use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result, bail};
use mkr_rig::scene::{Object, Props, Val};
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use super::bounds::Boxes;
use mk_scene::part::{Part, Pixels};

use super::mesh::Rest;
use super::{Model, bounds, object_id, template};

/// Writes `part`, made of `model`, to the folder `out`; `more` joins part.json: the key and what it was made of, the
/// table, the request.
pub fn write(part: &Part, model: &Model, out: &Path, more: &Map<String, Value>) -> Result<()> {
    let make = |p: &Path| fs::create_dir_all(p).with_context(|| format!("{}", p.display()));
    make(&out.join("scene"))?;
    let at = |i: usize| format!("meshes/{i:03}");
    part.meshes.par_iter().enumerate().try_for_each(|(i, (object, m))| {
        make(&out.join(at(i)))?;
        let sliders;
        let rest = match &model.dump {
            Some(d) if !m.positions.is_empty() => d,
            _ => {
                sliders = Rest {
                    name: object.clone(),
                    shape_keys: m.shape_keys.clone(),
                    deform_offsets: vec![0],
                    texspace_size: [1.0; 3],
                    ..Default::default()
                };
                &sliders
            }
        };
        mesh(rest, object, &out.join(at(i)))
    })?;
    // the boxes are of the part where its constraints leave it: evaluated from the document without them
    let boxes = bounds::boxes(part, &scene(part, &Boxes::new()), out)?;
    json_file(&out.join("scene/scene.json"), &scene(part, &boxes))?;
    for f in ["key_frame.f32", "key_value.f32", "key_interp.u8", "key_ext.f32", "key_ext.u8"] {
        fs::write(out.join("scene").join(f), b"")?;
    }
    if let Some(l) = &part.lit {
        for (name, p) in &l.pictures {
            let Pixels::Bytes(x) = &p.pixels else { bail!("image {name}: a model draws bytes only") };
            make(&out.join("images"))?;
            let to = out.join("images").join(format!("{name}.png"));
            image::save_buffer(&to, bytemuck::cast_slice(x), p.size[0], p.size[1], image::ColorType::Rgba8)
                .with_context(|| format!("{}", to.display()))?;
        }
        fs::write(out.join("lit.bin"), &*l.blob)?;
        let mut objects = l.objects.clone();
        for (name, b) in &boxes {
            let corners: Vec<&[f32]> = b.chunks_exact(3).collect();
            objects[name]["bound_box"] = json!(corners);
        }
        json_file(
            &out.join("lit.json"),
            &json!({"file": "lit.bin", "meshes": l.meshes, "objects": objects, "materials": l.materials, "groups": l.groups,
                    "images": l.images, "node_objects": l.node_objects}),
        )?;
    }
    let m = &part.meta;
    let mut order: Map<String, Value> = m.order.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
    for k in ["curves", "cameras", "lights", "actions", "collections", "images"] {
        order.insert(k.into(), json!([]));
    }
    let names: Vec<&str> = part.scene.objects.iter().map(|o| &*o.name).collect();
    let meshes: Map<String, Value> = part.meshes.iter().enumerate().map(|(i, m)| (m.0.clone(), json!(at(i)))).collect();
    let images: Map<String, Value> = m.images.iter().map(|(n, f)| (n.clone(), json!(f))).collect();
    let ids: Map<String, Value> = m.material_ids.iter().map(|(n, i)| (n.clone(), json!(i))).collect();
    let mut doc = json!({
        "format": 1, "kind": m.kind, "name": m.name, "root": m.root, "root_world": m.root_world, "objects": names,
        "card": null, "report": m.report, "materials": "unique", "returns": m.returns, "deps": {}, "meshes": meshes,
        "order": order, "renamed": {}, "images": images, "material_ids": ids,
    });
    if let Some(d) = doc.as_object_mut() {
        d.extend(more.clone());
    }
    json_file(&out.join("part.json"), &doc)
}

fn json_file(path: &Path, v: &Value) -> Result<()> {
    let f = fs::File::create(path).with_context(|| format!("{}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    serde_json::to_writer(&mut w, v)?;
    w.flush()?;
    Ok(())
}

/// An object's own values over those of a new one.
fn props(o: &Object, boxes: &Boxes, bound: bool) -> Props {
    let role = match &*o.name {
        super::morphs::SLIDERS => super::morphs::SLIDERS,
        super::morphs::DUMMY => super::morphs::DUMMY,
        _ => match &*o.kind {
            "EMPTY" => "root",
            "ARMATURE" => "arm",
            _ => "mesh",
        },
    };
    let mut p = template::get().objects[role].clone();
    let b = &mut p.0;
    b.set("name", &*o.name);
    b.set("parent", o.parent.as_deref().map_or(Val::Null, object_id));
    b.set("matrix_world", o.matrix_world);
    if role == "root" {
        // the binding leaves nothing selected
        b.set("select", !bound);
        b.set("location", o.location);
        b.set("rotation_euler", o.rotation_euler);
        b.set("matrix_local", o.matrix_world);
        // its own channels, whether or not anything has evaluated them
        let [x, y, z] = o.rotation_euler;
        let turn = glam::DQuat::from_euler(glam::EulerRot::ZYX, z, y, x);
        let own = glam::DMat4::from_rotation_translation(turn, glam::DVec3::from(o.location));
        b.set("matrix_basis", own.transpose().to_cols_array().map(|x| f64::from(x as f32)));
    }
    if role == "arm" || role == "mesh" {
        let kind = if role == "arm" { "ARMATURE" } else { "MESH" };
        let data = o.data.clone().unwrap_or_default();
        b.set("data", mkr_rig::scene::IdRef { id_type: kind.into(), name: data, library: None });
        if let Some((_, c)) = boxes.iter().find(|x| x.0 == o.name) {
            b.set("bound_box", *c);
            b.set("dimensions", [c[18] - c[0], c[19] - c[1], c[20] - c[2]]);
        }
    }
    if role == "mesh" {
        let first = o.material_slots.first().and_then(|s| s.material.clone());
        let id = first.map(|name| mkr_rig::scene::IdRef { id_type: "MATERIAL".into(), name, library: None });
        b.set("active_material", id.map_or(Val::Null, Val::from));
    }
    p
}

fn scene(part: &Part, boxes: &Boxes) -> Value {
    let s = &part.scene;
    let objects: Vec<Object> = s
        .objects
        .iter()
        .map(|o| {
            let mut o = Object { props: props(o, boxes, s.armatures.len() > 1), ..o.clone() };
            o.custom.0.remove(super::MMD_TYPE); // `props` has it here
            o
        })
        .collect();
    let array = |file: &str, dtype: &str, shape: &[usize]| json!({"file": file, "dtype": dtype, "shape": shape});
    let mut handles = array("key_ext.f32", "float32", &[0, 7]);
    handles["columns"] =
        json!(["handle_left_x", "handle_left_y", "handle_right_x", "handle_right_y", "back", "amplitude", "period"]);
    let mut kinds = array("key_ext.u8", "uint8", &[0, 3]);
    kinds["columns"] = json!(["handle_left_type", "handle_right_type", "easing"]);
    json!({
        "format": 1, "fragment": true, "blender": "4.2.3 LTS", "file": "",
        "enums": {
            "interpolation": {"CONSTANT": 0, "LINEAR": 1, "BEZIER": 2, "SINE": 12, "QUAD": 9, "CUBIC": 6, "QUART": 10,
                              "QUINT": 11, "EXPO": 8, "CIRC": 5, "BACK": 3, "BOUNCE": 4, "ELASTIC": 7},
            "easing": {"AUTO": 0, "EASE_IN": 1, "EASE_OUT": 2, "EASE_IN_OUT": 3},
            "handle_type": {"FREE": 0, "ALIGNED": 3, "VECTOR": 2, "AUTO": 1, "AUTO_CLAMPED": 4},
        },
        "objects": objects, "armatures": s.armatures, "meshes": s.meshes, "shape_keys": s.shape_keys, "curves": [],
        "cameras": [], "lights": [], "actions": [], "anim": s.anim, "materials": s.materials,
        "node_groups": s.node_groups, "collections": s.collections, "fcurves": s.fcurves,
        "arrays": {
            "key_frame": array("key_frame.f32", "float32", &[0]), "key_value": array("key_value.f32", "float32", &[0]),
            "key_interp": array("key_interp.u8", "uint8", &[0]), "key_ext_f32": handles, "key_ext_u8": kinds,
        },
    })
}

/// `mesh.bin` being written: arrays at multiples of 16 bytes.
struct Blob {
    w: BufWriter<fs::File>,
    size: usize,
    arrays: Map<String, Value>,
}

impl Blob {
    fn put(&mut self, name: &str, dtype: &str, shape: &[usize], parts: &[&[u8]]) -> Result<()> {
        let pad = self.size.next_multiple_of(16) - self.size;
        self.w.write_all(&[0; 16][..pad])?;
        self.size += pad;
        self.arrays.insert(name.into(), json!({"offset": self.size, "dtype": dtype, "shape": shape}));
        for p in parts {
            self.w.write_all(p)?;
            self.size += p.len();
        }
        Ok(())
    }
}

fn mesh(m: &Rest, object: &str, out: &Path) -> Result<()> {
    let f = fs::File::create(out.join("mesh.bin"))?;
    let mut b = Blob { w: BufWriter::with_capacity(1 << 20, f), size: 0, arrays: Map::new() };
    let (nv, ne, nl) = (m.positions.len(), m.edges.len(), m.corner_vert.len());
    let nf = nl / 3;
    let raw = |v: &[[f32; 3]]| -> Vec<u8> { bytemuck::cast_slice(v).to_vec() };
    b.put("position", "<f4", &[nv, 3], &[bytemuck::cast_slice(&m.positions)])?;
    b.put("edge_verts", "<u4", &[ne, 2], &[bytemuck::cast_slice(&m.edges)])?;
    b.put("corner_vert", "<u4", &[nl], &[bytemuck::cast_slice(&m.corner_vert)])?;
    b.put("corner_edge", "<u4", &[nl], &[bytemuck::cast_slice(&m.corner_edge)])?;
    let faces: Vec<u32> = (0..=nf as u32).map(|f| 3 * f).collect();
    b.put("face_offsets", "<u4", &[nf + 1], &[bytemuck::cast_slice(&faces)])?;
    let corners: Vec<u32> = (0..nl as u32).collect();
    b.put("tri_corners", "<u4", &[nf, 3], &[bytemuck::cast_slice(&corners)])?;
    b.put("tri_face", "<u4", &[nf], &[bytemuck::cast_slice(&corners[..nf])])?;
    b.put("corner_normal", "<f4", &[nl, 3], &[bytemuck::cast_slice(&m.corner_normals)])?;
    if !m.probes.is_empty() {
        let (p, n): (Vec<_>, Vec<_>) = m.probes.iter().map(|(p, n)| (raw(p), raw(n))).unzip();
        let k = m.probes.len();
        b.put("probe_position", "<f4", &[k, nv, 3], &p.iter().map(|x| &x[..]).collect::<Vec<_>>())?;
        b.put("probe_corner_normal", "<f4", &[k, nl, 3], &n.iter().map(|x| &x[..]).collect::<Vec<_>>())?;
    }
    b.put("deform_offsets", "<u4", &[nv + 1], &[bytemuck::cast_slice(&m.deform_offsets)])?;
    b.put("deform_group", "<u4", &[m.deform_group.len()], &[bytemuck::cast_slice(&m.deform_group)])?;
    b.put("deform_weight", "<f4", &[m.deform_weight.len()], &[bytemuck::cast_slice(&m.deform_weight)])?;
    let keys: Vec<&[u8]> = m.shape_keys.iter().map(|k| bytemuck::cast_slice(&k.1)).collect();
    b.put("shape_key_position", "<f4", &[keys.len(), nv, 3], &keys)?;
    let mut attributes = Vec::new();
    if nl > 0 {
        let mut attribute = |b: &mut Blob, name: &str, domain: &str, kind: &str, dtype: &str, shape: &[usize], x: &[u8]| {
            let key = format!("attr:{name}");
            attributes.push(json!({"name": name, "domain": domain, "data_type": kind, "array": key}));
            b.put(&key, dtype, shape, &[x])
        };
        let sharp: Vec<u8> = m.sharp_edges.iter().map(|&s| s as u8).collect();
        attribute(&mut b, "sharp_edge", "EDGE", "BOOLEAN", "|u1", &[ne], &sharp)?;
        // Blender makes the attribute for the first face of another material than the first
        if m.material_index.iter().any(|&i| i != 0) {
            attribute(&mut b, "material_index", "FACE", "INT", "<i4", &[nf], bytemuck::cast_slice(&m.material_index))?;
        }
        for (name, uv) in &m.uv_maps {
            attribute(&mut b, name, "CORNER", "FLOAT2", "<f4", &[nl, 2], bytemuck::cast_slice(uv))?;
        }
    }
    b.w.flush()?;
    let maps: Vec<&str> = m.uv_maps.iter().map(|u| &*u.0).collect();
    let keys: Vec<&str> = m.shape_keys.iter().map(|k| &*k.0).collect();
    let slots = m.material_names.clone();
    let doc = json!({
        "format": 2, "blender": "4.2.3 LTS", "file": "", "object": object, "mesh": m.name, "vertices": nv, "edges": ne,
        "faces": nf, "corners": nl, "triangles": nf, "normals_domain": if nl > 0 { "CORNER" } else { "POINT" },
        "has_custom_normals": nl > 0, "auto_texspace": true, "texspace_location": m.texspace_location,
        "texspace_size": m.texspace_size, "materials": slots, "uv_maps": maps, "uv_active": maps.first(),
        "uv_active_render": maps.first(), "color_active": null, "color_default": null, "shape_keys": keys,
        "vertex_groups": m.groups, "attributes": attributes, "arrays": b.arrays,
    });
    json_file(&out.join("mesh.json"), &doc)
}
