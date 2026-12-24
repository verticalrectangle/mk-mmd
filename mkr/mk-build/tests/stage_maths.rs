//! The body stages' maths against the numbers the Python gave (tests/data/stage_maths.json.gz: made-up bodies, no project's).

use glam::DVec3;
use mk_base::xf::{Matrix4, Vector3};
use mk_build::{moves, targets, wear};
use serde_json::{Map, Value, json};
use std::io::Read;

fn golden(part: &str) -> Vec<Value> {
    let mut text = String::new();
    flate2::read::GzDecoder::new(&include_bytes!("data/stage_maths.json.gz")[..]).read_to_string(&mut text).unwrap();
    let mut all: Value = serde_json::from_str(&text).unwrap();
    serde_json::from_value(all[part].take()).unwrap()
}

fn nums(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn v3(v: &Value) -> DVec3 {
    DVec3::from_slice(&nums(v))
}

/// Two JSON trees with their numbers within 1e-9.
fn same(got: &Value, want: &Value, at: &str) {
    match (got, want) {
        (Value::Number(a), Value::Number(b)) => {
            let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            assert!((a - b).abs() < 1e-9, "{at}: {a}, not {b}");
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{at}");
            a.iter().zip(b).enumerate().for_each(|(i, (a, b))| same(a, b, &format!("{at}[{i}]")));
        }
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(a.keys().collect::<std::collections::BTreeSet<_>>(), b.keys().collect(), "{at}");
            a.iter().for_each(|(k, a)| same(a, &b[k], &format!("{at}.{k}")));
        }
        _ => assert_eq!(got, want, "{at}"),
    }
}

/// What the Python raised, without the exception's name.
fn told(c: &Value) -> Option<&str> {
    c["raised"].as_str().map(|r| r.split_once(": ").unwrap().1)
}

/// A body of capsules [a, b, radius] in a row of seven.
fn body(caps: &Value) -> impl Fn(&[DVec3]) -> f64 + Sync {
    let caps: Vec<Vec<f64>> = caps.as_array().unwrap().iter().map(nums).collect();
    move |points| {
        let far = |p: &DVec3, c: &Vec<f64>| {
            let (a, d) = (DVec3::from_slice(c), DVec3::from_slice(&c[3..]) - DVec3::from_slice(c));
            let o = *p - a;
            let t = if d == DVec3::ZERO { 0.0 } else { (o.dot(d) / d.dot(d)).clamp(0.0, 1.0) };
            (o - t * d).length() - c[6]
        };
        points.iter().flat_map(|p| caps.iter().map(move |c| far(p, c))).fold(f64::INFINITY, f64::min)
    }
}

#[test]
fn moves_give_the_hands_and_the_body_the_same_keys() {
    for (i, c) in golden("moves").iter().enumerate() {
        let marks = moves::Marks::read(c["marks"].as_object().unwrap()).unwrap();
        let (clear, cloth, beats, props) = (body(&c["body"]), body(&c["skirt"]), nums(&c["beats"]), Map::new());
        let stage = moves::Stage {
            marks: &marks, beats: &beats, downbeats: &[], yaw: c["yaw"].as_f64().unwrap(), clear: Some(&clear),
            cloth: Some(&cloth), strip: [None; 2], winks: None, props: &props,
        };
        match moves::compile(c["entries"].as_array().unwrap(), &stage) {
            Err(e) => assert_eq!(Some(e.to_string().as_str()), told(c), "sequence {i}"),
            Ok(got) => {
                assert_eq!(None, told(c), "sequence {i}");
                for (side, hand) in ["L", "R"].iter().zip(&got.hands) {
                    let hand: Value = hand.iter().map(moves::HandKey::json).collect();
                    same(&hand, &c["out"]["hands"][side], &format!("sequence {i} hand {side}"));
                }
                for (name, keys) in ["lean", "tilt", "turn", "head_tilt", "head_turn", "head_nod"].iter().zip(&got.body) {
                    same(&json!(keys), &c["out"][name], &format!("sequence {i} {name}"));
                }
            }
        }
    }
}

#[test]
fn a_strap_lies_where_it_did() {
    for c in golden("straps") {
        let shape: Vec<Vec<f64>> = c["surface"].as_array().unwrap().iter().map(nums).collect();
        // ellipsoids [centre, half axes]
        let surface = |p: DVec3, d: DVec3, far: f64| {
            let hits = shape.iter().flat_map(|e| {
                let (o, v) = ((p - DVec3::from_slice(e)) / DVec3::from_slice(&e[3..]), d / DVec3::from_slice(&e[3..]));
                let (a, b) = (v.dot(v), o.dot(v));
                let root = (b * b - a * (o.dot(o) - 1.0)).sqrt();
                [((-b - root) / a, true), ((-b + root) / a, false)]
            });
            hits.filter(|h| 0.0 <= h.0 && h.0 <= far).min_by(|a, b| a.0.total_cmp(&b.0))
        };
        let end = |k: &str| (v3(&c[k][0]), v3(&c[k][1]));
        let number = |k: &str| c[k].as_f64().unwrap();
        let strap = wear::Strap {
            top: end("top"), bottom: end("bottom"), shoulder: v3(&c["shoulder"]), left: number("over_side") > 0.0,
            radius: number("radius"), standoff: number("standoff"), width: number("width"), n: 96,
        };
        let heads: Vec<DVec3> = c["heads"].as_array().unwrap().iter().map(v3).collect();
        let got = wear::strap_path(&strap, &wear::spine_axis(&heads), surface);
        same(&got.iter().map(|p| json!(p.at.to_array())).collect(), &c["out"][0], "line");
        same(&got.iter().map(|p| json!(p.normal.to_array())).collect(), &c["out"][1], "normals");
        same(&got.iter().map(|p| json!(p.on as u8)).collect(), &c["out"][2], "what it lies on");
    }
}

#[test]
fn targets_are_where_blender_puts_them() {
    use targets::Target;
    let matrix = |v: &Value| Matrix4::from(serde_json::from_value::<[[f64; 4]; 4]>(v.clone()).unwrap());
    for c in golden("targets") {
        let [root, arm, prop, bone, rest, camera] = ["root", "arm", "prop", "bone", "rest", "cam"].map(|k| matrix(&c[k]));
        let point = |v: &Value| Vector3::from(v3(v));
        let place = |t: Target| {
            Ok(match t {
                Target::World(p) => p,
                Target::Prop { point, .. } => prop * point,
                Target::Member { point, bone: None, .. } => root * point,
                Target::Member { point, .. } => targets::carried(&root, &arm, &bone, &rest.inverted().unwrap(), point).unwrap(),
                Target::Camera => camera.translation(),
                Target::Eyes { .. } => targets::between(&arm, c["eyes"].as_array().unwrap().iter().map(point)),
                Target::Bone { .. } => arm * point(&c["head"]),
                Target::Use { prop: p, name } => targets::use_point(c["card"].as_object().unwrap(), p, name, |_| false)?.on(&prop),
                Target::Path { .. } => unreachable!(),
            })
        };
        match Target::read(&c["ref"]).and_then(place) {
            Ok(p) => assert_eq!(p.to_f64().to_vec(), nums(&c["out"]), "{}", c["ref"]),
            Err(e) => assert_eq!(Some(e.to_string().as_str()), told(&c), "{}", c["ref"]),
        }
    }
}
