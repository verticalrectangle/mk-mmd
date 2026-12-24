//! Line capitals as the Python drew them: the whole alphabet set in rows, written by a pen going either way, bent and laid.

use std::io::Read;

use glam::{DVec2, DVec3};
use mk_base::text::linecaps::{Set, arc_row, onto, setrow, wake};
use serde_json::Value;

fn numbers(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(numbers).collect(),
        v => vec![v.as_f64().unwrap()],
    }
}

fn points(v: &Value) -> Vec<DVec2> {
    v.as_array().unwrap().iter().map(|p| DVec2::from_slice(&numbers(p))).collect()
}

fn near(a: &[f64], b: &Value, what: &str) {
    let b = numbers(b);
    assert_eq!(a.len(), b.len(), "{what}");
    assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-12), "{what}: {a:?}\n not {b:?}");
}

fn flat(p: &[DVec2]) -> Vec<f64> {
    p.iter().flat_map(DVec2::to_array).collect()
}

#[test]
fn capitals_are_set_and_written_as_recorded() {
    let mut text = String::new();
    flate2::read::GzDecoder::new(&include_bytes!("data/linecaps.json.gz")[..]).read_to_string(&mut text).unwrap();
    let doc: Value = serde_json::from_str(&text).unwrap();
    let list = |v: &Value| v.as_array().unwrap().clone();
    let mut rows = Vec::new();
    for r in list(&doc["rows"]) {
        let words: Vec<_> = list(&r["words"]).iter().map(|w| w.as_str().unwrap().to_owned()).collect();
        let (n, or) = (|k: &str| r["set"][k].as_f64(), Set::default());
        let set = Set {
            track: n("track").unwrap_or(or.track),
            space: n("space").unwrap_or(or.space),
            condense: n("condense").unwrap_or(or.condense),
        };
        let (got, width) = setrow(&words, set).unwrap();
        near(&[width], &r["width"], "a row's width");
        assert_eq!(got.len(), list(&r["out"]).len());
        for (w, p) in got.iter().zip(list(&r["out"])) {
            near(&[w.x0, w.x1], &Value::from(vec![p["x0"].clone(), p["x1"].clone()]), "a word's ends");
            assert_eq!(w.strokes.len(), list(&p["strokes"]).len());
            w.strokes.iter().zip(list(&p["strokes"])).for_each(|(s, p)| near(&flat(s), &p, "a stroke"));
        }
        rows.push(got.into_iter().flat_map(|w| w.strokes).collect::<Vec<_>>());
    }
    for r in list(&doc["passes"]) {
        let a = numbers(&r["pass"]);
        let got = wake(&rows[r["row"].as_u64().unwrap() as usize], a[0], a[1], a[2], a[3], a[4]).unwrap();
        assert_eq!(got.len(), list(&r["out"]).len(), "pieces of a pass");
        for (g, p) in got.iter().zip(list(&r["out"])) {
            near(&flat(&g.p), &p["p"], "a piece");
            near(&g.t, &p["t"], "when a piece is laid");
        }
    }
    let bent = &doc["bent"];
    let p = points(&bent["p"]);
    let at = |v: &Value| DVec3::from_slice(&numbers(v));
    let world = |p: Vec<DVec3>| p.iter().flat_map(DVec3::to_array).collect::<Vec<_>>();
    let a = &bent["arc"];
    let on = arc_row(&p, at(&a[0]), a[1].as_f64().unwrap(), at(&a[2]), at(&a[3]), a[4].as_f64().unwrap());
    near(&world(on), &bent["on_arc"], "a row on an arc");
    let a = &bent["flat"];
    near(&world(onto(&p, at(&a[0]), at(&a[1]), at(&a[2]))), &bent["on_flat"], "a row on a plane");
    let no = setrow(&["AB", "4C"], Set::default()).unwrap_err().to_string();
    assert_eq!(no, "word 2: letter 1 is not in the alphabet (A to Z)");
}
