//! Parts the Python recorded: `parts.json`, its arrays in `parts.npz`.

#![allow(dead_code)] // each test file takes what it needs

use glam::{DVec2, DVec3};
use mk_base::npz::{Array, Data};
use mk_geo::geo::Faces;
use mk_model_core::layers::{Cloth, Driver, Fold, Layers, Measured};
use mk_model_core::part::*;
use serde_json::Value;
use std::collections::BTreeMap;

pub type Arrays = BTreeMap<String, Array>;

fn array<'a>(v: &Value, a: &'a Arrays) -> Option<&'a Array> {
    a.get(v["$a"].as_str()?)
}

fn text(v: &Value) -> String {
    v.as_str().unwrap_or_default().to_owned()
}

fn nums<const N: usize>(v: &Value) -> [f64; N] {
    std::array::from_fn(|i| v[i].as_f64().unwrap())
}

fn vec3(v: &Value) -> DVec3 {
    nums::<3>(v).into()
}

fn some<T>(v: &Value, f: impl Fn(&Value) -> T) -> Option<T> {
    (!v.is_null()).then(|| f(v))
}

fn list<T>(v: &Value, f: impl Fn(&Value) -> T) -> Vec<T> {
    v.as_array().into_iter().flatten().map(f).collect()
}

fn points(a: &Array) -> Vec<DVec3> {
    a.rows::<3>().unwrap().into_iter().map(DVec3::from).collect()
}

fn whole(a: &Array) -> Vec<u32> {
    a.i64().unwrap().into_iter().map(|v| v as u32).collect()
}

fn f32s(a: &Array) -> Vec<f32> {
    match &a.data {
        Data::F32(v) => v.clone(),
        _ => a.f64().unwrap().into_iter().map(|v| v as f32).collect(),
    }
}

fn i32s<const N: usize>(a: &Array) -> Vec<[i32; N]> {
    let v: Vec<i32> = a.i64().unwrap().into_iter().map(|v| v as i32).collect();
    v.as_chunks().0.to_vec()
}

fn mesh(m: &Value, a: &Arrays) -> Mesh {
    let of = |k: &str| array(&m[k], a);
    let named = |k: &str| (list(&m[k][0], text), array(&m[k][1], a).unwrap());
    let n = of("verts").unwrap().shape[0];
    let (bones, w) = named("weights");
    let (morphs, d) = named("morphs");
    let (w, d) = (w.f64().unwrap(), points(&Array::new([d.shape[0] * n, 3], d.data.clone())));
    Mesh {
        name: text(&m["name"]),
        verts: points(of("verts").unwrap()),
        faces: Faces { flat: whole(of("flat").unwrap()), ends: whole(of("ends").unwrap()) },
        uv: of("uv").map(|a| a.rows::<2>().unwrap().into_iter().map(DVec2::from).collect()),
        face_mat: of("face_mat").map(whole),
        mats: list(&m["mats"], text),
        weights: bones.into_iter().zip(w.chunks_exact(n)).map(|(b, w)| (b, w.to_vec())).collect(),
        morphs: morphs.into_iter().zip(d.chunks_exact(n)).map(|(m, d)| (m, d.to_vec())).collect(),
        normals: of("normals").map(points),
        sharp: whole(of("sharp").unwrap()).as_chunks().0.to_vec(),
        subsurf: m["subsurf"].as_u64().unwrap() as u32,
        crease: of("crease").unwrap().rows::<3>().unwrap().into_iter().map(|[a, b, c]| ([a as u32, b as u32], c)).collect(),
        smooth: m["smooth"].as_bool().unwrap(),
    }
}

fn material(m: &Value) -> Material {
    let on = |k: &str| m[k].as_bool().unwrap();
    Material {
        name: text(&m["name"]),
        name_en: text(&m["name_en"]),
        diffuse: nums(&m["diffuse"]),
        specular: nums(&m["specular"]),
        shininess: m["shininess"].as_f64().unwrap(),
        ambient: nums(&m["ambient"]),
        texture: text(&m["texture"]),
        toon: text(&m["toon"]),
        sphere: text(&m["sphere"]),
        sphere_mode: match m["sphere_mode"].as_str() {
            Some("mul") => SphereMode::Mul,
            Some("add") => SphereMode::Add,
            _ => SphereMode::None,
        },
        double_sided: on("double_sided"),
        edge: on("edge"),
        edge_color: nums(&m["edge_color"]),
        edge_size: m["edge_size"].as_f64().unwrap(),
        drop_shadow: on("drop_shadow"),
        self_shadow_map: on("self_shadow_map"),
        self_shadow: on("self_shadow"),
        alpha_blend: on("alpha_blend"),
        comment: text(&m["comment"]),
    }
}

fn bone(b: &Value) -> Bone {
    let on = |k: &str| b[k].as_bool().unwrap();
    let or = |v: &Value, d: f64| v.as_f64().unwrap_or(d);
    Bone {
        name: text(&b["name"]),
        head: vec3(&b["head"]),
        tail: some(&b["tail"], vec3),
        parent: text(&b["parent"]),
        name_en: text(&b["name_en"]),
        tail_bone: text(&b["tail_bone"]),
        visible: on("visible"),
        movable: on("movable"),
        rotatable: on("rotatable"),
        deform: on("deform"),
        layer: b["layer"].as_i64().unwrap() as i32,
        after_physics: on("after_physics"),
        fixed_axis: some(&b["fixed_axis"], vec3),
        local: some(&b["local_x"], vec3).map(|x| [x, vec3(&b["local_z"])]),
        grant: some(&b["grant"], |g| Grant {
            parent: text(&g["parent"]),
            rotate: g["rotate"].as_bool().unwrap_or(true),
            translate: g["move"].as_bool().unwrap_or(false),
            ratio: or(&g["ratio"], 1.0),
        }),
        ik: some(&b["ik"], |k| Ik {
            target: text(&k["target"]),
            iterations: k["iterations"].as_u64().unwrap_or(40) as u32,
            angle: or(&k["angle"], 114.5916),
            chain: list(&k["chain"], |l| IkLink { bone: text(&l["bone"]), limit: some(&l["limit"], |l| [nums(&l[0]), nums(&l[1])]) }),
        }),
        semantic: text(&b["semantic"]),
    }
}

fn body(b: &Value) -> RigidBody {
    let size = |i: usize| b["size"][i].as_f64().unwrap();
    RigidBody {
        name: text(&b["name"]),
        bone: text(&b["bone"]),
        shape: match b["shape"].as_str() {
            Some("sphere") => Shape::Sphere { radius: size(0) },
            Some("box") => Shape::Box { half: vec3(&b["size"]) },
            _ => Shape::Capsule { radius: size(0), height: size(1) },
        },
        location: vec3(&b["location"]),
        rotation: vec3(&b["rotation"]),
        mode: match b["mode"].as_str() {
            Some("dynamic") => Mode::Dynamic,
            Some("dynamic_bone") => Mode::DynamicBone,
            _ => Mode::Static,
        },
        group: b["group"].as_u64().unwrap() as u8,
        no_collide: list(&b["no_collide"], |g| 1u16 << g.as_u64().unwrap()).iter().fold(0, |a, b| a | b),
        mass: b["mass"].as_f64().unwrap(),
        damping: nums(&b["damping"]),
        friction: b["friction"].as_f64().unwrap(),
        bounce: b["bounce"].as_f64().unwrap(),
    }
}

fn layers(r: &Value, a: &Arrays) -> Layers {
    let fold = |f: &Value| {
        let d = &f["driver"];
        let twist = d["kind"] == "twist";
        Fold {
            morph: text(&f["morph"]),
            piece: some(&f["piece"], text),
            driver: Driver {
                kind: if twist { Measured::Twist } else { Measured::Angle },
                bone: text(&d["bone"]),
                on: text(&d["ref"]),
                toward: vec3(&d[if twist { "axis" } else { "dir" }]),
                from: d["from"].as_f64().unwrap(),
                to: d["to"].as_f64().unwrap(),
            },
        }
    };
    let cloth = |c: &Value| {
        let of = |v: &Value| array(v, a).unwrap();
        Cloth {
            name: text(&c["name"]),
            materials: list(&c["materials"], text),
            bones: list(&c["bones"], text),
            sim: points(of(&c["points"]["sim"])),
            collide: points(of(&c["points"]["collide"])),
            sim_faces: i32s(of(&c["sim_faces"])),
            pins: f32s(of(&c["pins"])),
            holds: f32s(of(&c["holds"])),
            collides: whole(of(&c["collides"])).into_iter().map(|v| v as u8).collect(),
            sim_weights: f32s(of(&c["sim_weights"])),
            collide_faces: i32s(of(&c["collide_faces"])),
            collide_weights: f32s(of(&c["collide_weights"])),
            settings: c["settings"].as_object().unwrap().clone(),
        }
    };
    Layers { folds: list(&r["folds"], fold), cloth: list(&r["cloth"], cloth) }
}

pub fn parts(v: &Value, a: &Arrays) -> Vec<Part> {
    list(v, |p| Part {
        name: text(&p["name"]),
        meshes: list(&p["meshes"], |m| mesh(m, a)),
        materials: list(&p["materials"], material),
        bones: list(&p["bones"], bone),
        morphs: list(&p["morphs"], |m| Morph {
            name: text(&m["name"]),
            panel: match m["panel"].as_str() {
                Some("eye") => Panel::Eye,
                Some("brow") => Panel::Brow,
                Some("mouth") => Panel::Mouth,
                _ => Panel::Other,
            },
            name_en: text(&m["name_en"]),
        }),
        bodies: list(&p["bodies"], body),
        joints: list(&p["joints"], |j| Joint {
            name: text(&j["name"]),
            a: text(&j["a"]),
            b: text(&j["b"]),
            location: vec3(&j["location"]),
            rotation: vec3(&j["rotation"]),
            move_lo: vec3(&j["move_lo"]),
            move_hi: vec3(&j["move_hi"]),
            rot_lo: vec3(&j["rot_lo"]),
            rot_hi: vec3(&j["rot_hi"]),
            spring_move: vec3(&j["spring_move"]),
            spring_rot: vec3(&j["spring_rot"]),
        }),
        frames: p["frames"].as_object().unwrap().iter().map(|(n, b)| (n.clone(), list(b, text))).collect(),
        layers: layers(&p["rig"], a),
        ..Default::default()
    })
}

/// A recorded file, and the text and bytes in it.
pub fn data(name: &str) -> Arrays {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name);
    mk_base::npz::read_npz(&path).unwrap()
}

pub fn bytes(a: &Arrays, key: &str) -> Vec<u8> {
    let Data::U8(v) = &a[key].data else { panic!("{key}: not bytes") };
    v.clone()
}

pub fn json(a: &Arrays, key: &str) -> Value {
    serde_json::from_slice(&bytes(a, key)).unwrap()
}

/// A folder of this test's own, empty.
pub fn folder(name: &str) -> std::path::PathBuf {
    let d = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Every place where two documents differ by more than `most`.
pub fn apart(a: &Value, b: &Value, at: &str, most: f64, out: &mut Vec<String>) {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            for k in x.keys().chain(y.keys().filter(|k| !x.contains_key(*k))) {
                match (x.get(k), y.get(k)) {
                    (Some(x), Some(y)) => apart(x, y, &format!("{at}.{k}"), most, out),
                    (x, _) => out.push(format!("{at}.{k}: only in {}", if x.is_some() { "the first" } else { "the second" })),
                }
            }
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
            x.iter().zip(y).enumerate().for_each(|(i, (x, y))| apart(x, y, &format!("{at}[{i}]"), most, out));
        }
        (Value::Number(x), Value::Number(y)) if (x.as_f64().unwrap() - y.as_f64().unwrap()).abs() <= most => {}
        _ if a == b => {}
        _ => out.push(format!("{at}: {a} / {b}").chars().take(200).collect()),
    }
}
