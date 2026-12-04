#![cfg(feature = "curve")]
//! Curve points with keys and hooks against Blender's (tests/blender/curve_cases.py).

mod common;

use mkr_rig::curve::*;
use mkr_rig::math::{mat4_rows, DMat4, DVec3, DVec4};
use serde_json::Value;
use std::path::Path;

const TOLERANCE: f64 = 2e-5;

fn numbers(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn vec3(v: &Value) -> DVec3 {
    DVec3::from_slice(&numbers(v))
}

fn mat(v: &Value) -> DMat4 {
    mat4_rows(&numbers(v).try_into().unwrap())
}

fn splines(v: &Value) -> Vec<Spline> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|s| match s.get("points") {
            Some(points) => Spline::Points(points.as_array().unwrap().iter().map(|p| DVec4::from_slice(&numbers(p))).collect()),
            None => Spline::Bezier(
                s["bezier"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|p| BezierPoint {
                        handle_left: vec3(&p["handle_left"]),
                        co: vec3(&p["co"]),
                        handle_right: vec3(&p["handle_right"]),
                        free_handles: true,
                    })
                    .collect(),
            ),
        })
        .collect()
}

fn coordinates(splines: &[Spline]) -> Vec<f64> {
    let mut out = Vec::new();
    for s in splines {
        match s {
            Spline::Points(p) => p.iter().for_each(|p| out.extend(p.to_array())),
            Spline::Bezier(p) => p.iter().for_each(|p| {
                for v in [p.handle_left, p.co, p.handle_right] {
                    out.extend(v.to_array());
                }
            }),
        }
    }
    out
}

#[test]
fn curves_agree_with_blender() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/curve");
    let mut worst = 0.0f64;
    let mut moved = 0;
    for entry in common::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let file: Value = serde_json::from_str(&common::read_to_string(&path).unwrap()).unwrap();
        for (n, c) in file["curves"].as_array().unwrap().iter().enumerate() {
            let keys: Vec<KeyedValue> = c["keys"]
                .as_array()
                .unwrap()
                .iter()
                .map(|k| KeyedValue {
                    spline: k["spline"].as_u64().unwrap() as usize,
                    point: k["point"].as_u64().unwrap() as usize,
                    field: match k["field"].as_str().unwrap() {
                        "co" => Field::Co,
                        "handle_left" => Field::HandleLeft,
                        "handle_right" => Field::HandleRight,
                        other => panic!("{other}"),
                    },
                    axis: k["axis"].as_u64().unwrap() as usize,
                    value: k["value"].as_f64().unwrap(),
                })
                .collect();
            let hooks: Vec<Hook> = c["hooks"]
                .as_array()
                .unwrap()
                .iter()
                .map(|h| Hook {
                    vertex_indices: h["vertex_indices"].as_array().unwrap().iter().map(|i| i.as_u64().unwrap() as usize).collect(),
                    target: mat(&h["target"]),
                    matrix_inverse: mat(&h["matrix_inverse"]),
                    center: vec3(&h["center"]),
                    strength: h["strength"].as_f64().unwrap(),
                    falloff: Falloff::from_blender(h["falloff_type"].as_str().unwrap()).unwrap(),
                    falloff_radius: h["falloff_radius"].as_f64().unwrap(),
                    use_falloff_uniform: h["use_falloff_uniform"].as_bool().unwrap(),
                })
                .collect();
            let stored = splines(&c["splines"]);
            let ours = evaluate_curve(&stored, &keys, &mat(&c["matrix_world"]), &hooks, true).unwrap();
            let theirs = coordinates(&splines(&c["evaluated"]));
            let ours = coordinates(&ours);
            let before = coordinates(&stored);
            assert_eq!(ours.len(), theirs.len());
            for (i, (a, b)) in ours.iter().zip(&theirs).enumerate() {
                let diff = (a - b).abs();
                assert!(diff <= TOLERANCE, "{path:?} curve {n} coordinate {i}: ours {a} Blender {b}");
                worst = worst.max(diff);
                if (b - before[i]).abs() > 1e-3 {
                    moved += 1;
                }
            }
        }
    }
    assert!(moved > 100);
    eprintln!("largest difference {worst:e}, {moved} coordinates moved");
}

#[test]
fn not_implemented() {
    let bezier = vec![Spline::Bezier(vec![BezierPoint {
        handle_left: DVec3::ZERO,
        co: DVec3::X,
        handle_right: DVec3::Y,
        free_handles: false,
    }])];
    let key = KeyedValue { spline: 0, point: 0, field: Field::Co, axis: 0, value: 2.0 };
    assert!(evaluate_curve(&bezier, &[key], &DMat4::IDENTITY, &[], true).is_err());
    assert_eq!(evaluate_curve(&bezier, &[], &DMat4::IDENTITY, &[], true).unwrap(), bezier);
    assert!(Falloff::from_blender("CURVE").is_err());
}
