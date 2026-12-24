//! Materials are the records Blender's own node trees gave (`tests/data/recorded.json.gz`): every node, default, link
//! and driver.
use std::io::Read;

use mk_mat::material::Mat;
use serde_json::Value;

fn recorded() -> Value {
    let mut text = String::new();
    flate2::read::GzDecoder::new(&include_bytes!("data/recorded.json.gz")[..]).read_to_string(&mut text).unwrap();
    serde_json::from_str(&text).unwrap()
}

/// The first difference; `1` and `1.0` are one number.
fn differs(a: &Value, b: &Value, at: &str) -> Option<String> {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) if x.keys().eq(y.keys()) => {
            x.iter().find_map(|(k, v)| differs(v, &y[k], &format!("{at}.{k}")))
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
            x.iter().zip(y).enumerate().find_map(|(i, (x, y))| differs(x, y, &format!("{at}[{i}]")))
        }
        (Value::Number(x), Value::Number(y)) if x.as_f64() == y.as_f64() => None,
        _ if a == b => None,
        _ => Some(format!("{at}: {a} instead of {b}")),
    }
}

#[test]
fn emitters() {
    let all = recorded();
    for case in all["emitters"].as_array().unwrap() {
        let (name, rgb, strength, gradient): (String, [f64; 3], f64, Option<f64>) =
            serde_json::from_value(case["args"].clone()).unwrap();
        let (mat, _) = mk_mat::props::sky_events::emitter(name.leak(), rgb, strength, gradient);
        assert_eq!(differs(&mat.done().json(), &case["want"], ""), None);
    }
}

/// Math, vectors, noise, attributes, a mix put between a shader and its output, and settings that carry others along.
#[test]
fn a_string_that_rings() {
    let mat = Mat::with_default_nodes("string");
    assert!(mk_mat::ring::ring_material(&mat, "mk_ring", [0.35, 0.95], 0.4));
    assert!(!mk_mat::ring::ring_material(&mat, "mk_ring", [0.35, 0.95], 0.4), "it is in already");
    assert_eq!(differs(&mat.done().json(), &recorded()["string"], ""), None);
}

#[test]
fn a_formula_is_one_node() {
    let mat = Mat::with_default_nodes("m");
    let clock = mat.node("ShaderNodeValue");
    let f = mat.formula("fn NAME(i0: f32) -> vec4f { return vec4f(i0); }".into(), [("t".to_owned(), clock.out(0).into())]);
    mat.get("Principled BSDF").set("Base Color", f.out("Color"));
    let record = mat.done().json();
    let compiled = mkr_shade::compile("m", &serde_json::from_value(record).unwrap(), &Default::default(), &[], 0).unwrap();
    assert!(compiled.unsupported.is_empty(), "{:?}", compiled.unsupported);
    let module = format!("{}\n{}\n{}", mkr_shade::PRELUDE, mkr_shade::RENDERER_STUBS, compiled.wgsl);
    mkr_shade::validate(&module).unwrap();
}
