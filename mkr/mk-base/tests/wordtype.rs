//! Lyric type as the Python set it: recorded entries with every layout, style and way to leave, words placed and keyed anew.

use mk_base::pyjson;
use mk_base::text::wordtype::{Ink, Stage, expand};
use serde_json::{Value as J, json};
use std::cell::Cell;
use std::io::Read;

/// Equal within 1e-9, a key that is `null` as one that is not there.
fn near(a: &J, b: &J) -> bool {
    match (a, b) {
        (J::Number(a), J::Number(b)) => {
            let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            (a - b).abs() <= 1e-9 * a.abs().max(1.0)
        }
        (J::Array(a), J::Array(b)) => a.len() == b.len() && a.iter().zip(b).all(|(a, b)| near(a, b)),
        (J::Object(a), J::Object(b)) => {
            let full = |v: &&J| !v.is_null();
            a.values().filter(full).count() == b.values().filter(full).count()
                && a.iter().filter(|(_, v)| !v.is_null()).all(|(k, v)| b.get(k).is_some_and(|w| near(v, w)))
        }
        (a, b) => a == b,
    }
}

/// Where two differ first.
fn first(a: &J, b: &J, at: String) -> String {
    match (a, b) {
        (J::Array(x), J::Array(y)) if x.len() == y.len() => {
            for (i, (x, y)) in x.iter().zip(y).enumerate() {
                if !near(x, y) { return first(x, y, format!("{at}[{i}]")); }
            }
        }
        (J::Object(x), J::Object(y)) => {
            for k in x.keys().chain(y.keys()) {
                let (p, q) = (x.get(k).unwrap_or(&J::Null), y.get(k).unwrap_or(&J::Null));
                if !near(p, q) { return first(p, q, format!("{at}.{k}")); }
            }
        }
        _ => {}
    }
    let cut = |v: &J| v.to_string().chars().take(150).collect::<String>();
    format!("{at}: py {} rs {}", cut(a), cut(b))
}

#[test]
fn words_stand_and_move_as_recorded() {
    let mut text = Vec::new();
    flate2::read::GzDecoder::new(&include_bytes!("data/wordtype.json.gz")[..]).read_to_end(&mut text).unwrap();
    let cases: Vec<J> = serde_json::from_slice(&text).unwrap();
    for (i, c) in cases.iter().enumerate() {
        let Some(toml::Value::Table(entry)) = pyjson::to_toml(&c["entry"]) else { panic!() };
        let pair = |v: &J| Some([v.get(0)?.as_f64()?, v.get(1)?.as_f64()?]);
        let measure = |t: &str, f: Option<&str>, k: Option<&toml::Value>| {
            let k = k.map(pyjson::from_toml).unwrap_or(J::Null);
            let f = f.map(J::from).unwrap_or(J::Null);
            let all = c["measure"].as_array().unwrap();
            let own = entry.get("font").and_then(|f| f.as_str()).map(J::from).unwrap_or(J::Null);
            let hit = all.iter().find(|m| m[0] == t && (m[1] == f || m[1].is_null() && f == own) && (m[2] == k || m[2].is_null()));
            let m = &hit.unwrap_or_else(|| panic!("case {i}: not measured {f} {k}"))[3];
            let g = |k: &str| m[k].as_f64().unwrap();
            Ok(Ink { w: g("w"), y0: g("y0"), y1: g("y1"), cap: g("cap") })
        };
        let shots: Vec<(String, f64, f64)> = c["shots"].as_array().into_iter().flatten()
            .filter_map(|s| Some((s["name"].as_str()?.into(), s["from"].as_f64()?, s["to"].as_f64()?))).collect();
        let nth = Cell::new(0);
        let panel_of = |_: &toml::Table| { let k = nth.get(); nth.set(k + 1); Ok(pair(&c["panel_of"][k])) };
        let marks = |_: &toml::Value, _: &[f64]| Ok(c["marks"].as_array().unwrap().iter().map(|p| [0, 1, 2].map(|j| p[j].as_f64().unwrap())).collect());
        let stage = Stage {
            fps: c["fps"].as_f64().unwrap(), frame0: c["frame0"].as_i64().unwrap(), panel: pair(&c["panel"]),
            measure: if c["measure"].is_null() { None } else { Some(&measure) }, shots: &shots,
            panel_of: if c["panel_of"].is_null() { None } else { Some(&panel_of) },
            marks: if c["marks"].is_null() { None } else { Some(&marks) },
        };
        let (specs, sum) = expand(&entry, &c["tl"], &stage).unwrap();
        let word = |s: &mk_base::text::wordtype::Spec| {
            let mut o = pyjson::from_toml(&toml::Value::Table(s.entry.clone()));
            (o["name"], o["text"], o["lyric"]) = (json!(s.name), json!(s.text), json!(s.lyric));
            o["kinetic"] = serde_json::to_value(&s.kinetic).unwrap();
            o["reveal"] = s.reveal.map_or(J::Null, |r| json!({"from": r[0], "to": r[1]}));
            (o["_path"], o["_shot"]) = (json!(s.path), json!(s.shot));
            o
        };
        let specs: J = specs.iter().map(word).collect();
        assert!(near(&c["out"][0], &specs), "case {i}: {}", first(&c["out"][0], &specs, String::new()));
        for key in ["words", "skipped", "first_frame", "last_frame", "cut_frame", "drip_from", "rewind_from", "carried"] {
            assert!(near(&c["out"][1][key], &serde_json::to_value(&sum).unwrap()[key]), "case {i}: the summary's {key}");
        }
    }
}
