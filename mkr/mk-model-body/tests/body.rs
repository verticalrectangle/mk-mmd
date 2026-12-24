//! The base's body with longer legs, a bust, claws and other girths, against the numbers the Python gave
//! (`data/shaped.json`: every 509th vertex, at rest and in a fist, its weights; the skeleton; the colliders).

use glam::DVec3;
use mk_model_core::part::Shape;
use mk_model_core::pose::{Rig, Skin};
use mk_model_core::spec::Spec;
use serde_json::Value;

fn numbers(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

#[test]
fn a_shaped_body_stands_bends_and_collides_as_it_did() {
    let gold: Value = serde_json::from_slice(include_bytes!("data/shaped.json")).unwrap();
    let over: Vec<String> = gold["over"].as_array().unwrap().iter().map(|o| o.as_str().unwrap().to_owned()).collect();
    let (part, _) = mk_model_body::build(&Spec::load("base:girl", &over).unwrap()).unwrap();
    part.check().unwrap();
    let mesh = &part.meshes[0];
    assert_eq!((mesh.verts.len() as u64, mesh.faces.len() as u64), (gold["verts"].as_u64().unwrap(), gold["faces"].as_u64().unwrap()));
    assert!(part.bones.iter().map(|b| b.name.as_str()).eq(gold["bones"].as_array().unwrap().iter().map(|b| b.as_str().unwrap())));

    let rig = Rig::new(&part.bones);
    let skin = Skin::new(mesh, &rig).unwrap();
    let (fist, _) = skin.apply(&mesh.verts, mesh.normals.as_ref().unwrap(), &rig.matrices(&rig.pose("fist").unwrap()));
    for row in gold["rows"].as_array().unwrap() {
        let v = row[0].as_u64().unwrap() as usize;
        for (what, got, want) in [("rest", mesh.verts[v], &row[1]), ("fist", fist[v], &row[2])] {
            let off = got.distance(DVec3::from_slice(&numbers(want)));
            assert!(off < 1e-5, "vertex {v} at {what}: {off} m off");
        }
        for (bone, w) in &mesh.weights {
            let want = row[3].get(bone).map_or(0.0, |w| w.as_f64().unwrap());
            assert!((w[v] - want).abs() < 1e-6, "vertex {v}: {bone} has {} for {want}", w[v]);
        }
    }
    let colliders = gold["colliders"].as_object().unwrap();
    assert_eq!(part.bodies.len(), colliders.len());
    for b in &part.bodies {
        let size = match b.shape {
            Shape::Sphere { radius } => [radius, 0.0, 0.0],
            Shape::Box { half } => half.to_array(),
            Shape::Capsule { radius, height } => [radius, height, 0.0],
        };
        let got = b.location.to_array().into_iter().chain(size);
        assert!(got.zip(numbers(&colliders[&b.name])).all(|(a, b)| (a - b).abs() < 1e-5), "{}: {:?} {size:?}", b.name, b.location);
    }
}
