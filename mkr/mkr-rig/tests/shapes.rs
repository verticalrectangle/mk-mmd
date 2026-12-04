#![cfg(feature = "shapes")]
//! Shape key values and drivers against Blender's (tests/blender/shapes_cases.py).

mod common;

use mkr_rig::math::{mat4_rows, DMat4, DVec3, RotationMode};
use mkr_rig::shapes::*;
use serde_json::Value;
use std::path::Path;

const TOLERANCE: f64 = 2e-5;

fn data() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/shapes")
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap()
}

fn mat(v: &Value) -> DMat4 {
    let a: Vec<f64> = v.as_array().unwrap().iter().map(f).collect();
    mat4_rows(&a.try_into().unwrap())
}

fn vec3(v: &Value) -> DVec3 {
    let a: Vec<f64> = v.as_array().unwrap().iter().map(f).collect();
    DVec3::new(a[0], a[1], a[2])
}

fn target(t: &Value) -> Target {
    let rotation_mode = RotationMode::from_blender(t["rotation_mode"].as_str().unwrap()).unwrap();
    if t["bone"].as_bool().unwrap() {
        Target::Bone(BoneTarget {
            armature_world: mat(&t["armature_world"]),
            pose: mat(&t["pose"]),
            rest: mat(&t["rest"]),
            parent: t["parent"].as_array().map(|p| (mat(&p[0]), mat(&p[1]))),
            basis: mat(&t["basis"]),
            location: vec3(&t["location"]),
            rotation_mode,
            euler: vec3(&t["euler"]),
            inherits_fully: t["inherits_fully"].as_bool().unwrap(),
        })
    } else {
        Target::Object(ObjectTarget {
            world: mat(&t["world"]),
            parent: (!t["parent"].is_null()).then(|| mat(&t["parent"])),
            basis: mat(&t["basis"]),
            location: vec3(&t["location"]),
            rotation_mode,
            euler: vec3(&t["euler"]),
        })
    }
}

fn variable(v: &Value) -> Variable {
    let s = |k: &str| v[k].as_str().unwrap();
    let pair = |n: usize| {
        let t = &v["targets"][n];
        (Box::new(target(&t["target"])), Space::from_blender(t["transform_space"].as_str().unwrap()).unwrap())
    };
    let kind = match s("type") {
        "SINGLE_PROP" => VariableKind::SingleProp(f(&v["value"])),
        "TRANSFORMS" => VariableKind::Transforms {
            target: target(&v["target"]),
            channel: Channel::from_blender(s("transform_type")).unwrap(),
            rotation: ChannelRotation::from_blender(s("rotation_mode")).unwrap(),
            space: Space::from_blender(s("transform_space")).unwrap(),
        },
        "ROTATION_DIFF" => VariableKind::RotationDiff(pair(0).0, pair(1).0),
        "LOC_DIFF" => VariableKind::LocDiff(pair(0), pair(1)),
        other => panic!("{other}"),
    };
    Variable { name: s("name").to_string(), kind }
}

#[test]
fn drivers_agree_with_blender() {
    let mut files: Vec<_> = common::read_dir(data()).unwrap().map(|e| e.unwrap().path()).collect();
    files.sort();
    let mut worst = 0.0f64;
    let mut count = 0;
    for path in files.iter().filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with("drivers_")) {
        let file: Value = serde_json::from_str(&common::read_to_string(path).unwrap()).unwrap();
        for (n, d) in file["drivers"].as_array().unwrap().iter().enumerate() {
            assert!(d["valid"].as_bool().unwrap(), "{path:?} {n}");
            let driver = Driver {
                kind: DriverType::from_blender(d["type"].as_str().unwrap(), d["expression"].as_str().unwrap()).unwrap(),
                variables: d["variables"].as_array().unwrap().iter().map(variable).collect(),
            };
            let ours = evaluate_driver(&driver).unwrap();
            let theirs = f(&d["value"]);
            let diff = (ours - theirs).abs();
            // Relative beyond 1 (products of variables): Blender's are 32-bit.
            let scale = theirs.abs().max(1.0);
            assert!(diff <= TOLERANCE * scale, "{path:?} driver {n}: ours {ours} Blender {theirs}\n{d}");
            worst = worst.max(diff / scale);
            count += 1;
        }
    }
    assert!(count > 0);
    eprintln!("{count} drivers, largest difference {worst:e}");
}

#[test]
fn shape_key_values_agree_with_blender() {
    let cases: Value = serde_json::from_str(&common::read_to_string(data().join("shape_keys.json")).unwrap()).unwrap();
    let mut clamped = 0;
    for c in cases.as_array().unwrap() {
        let (lo, hi) = (f(&c["slider_min"]), f(&c["slider_max"]));
        let given = f(&c["given"]);
        let ours = if c["driven"].as_bool().unwrap() {
            let driver = Driver {
                kind: DriverType::Sum,
                variables: vec![Variable { name: "var".into(), kind: VariableKind::SingleProp(given) }],
            };
            clamp_to_range(evaluate_driver(&driver).unwrap(), lo, hi)
        } else {
            shape_key_value(given, lo, hi)
        };
        if given < lo || given > hi {
            clamped += 1;
        }
        assert!((ours - f(&c["value"])).abs() <= TOLERANCE, "{c}: ours {ours}");
    }
    assert!(clamped > 20);
}
