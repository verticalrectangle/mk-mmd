//! Craft type: every unit is laid where it belongs among the frame effects, on the frames it is on, its letters where the
//! Python set them. `data/craft/python.json` is what crafttype made of `text.toml` with the program's own label font.

use mk_base::palette;
use mk_base::project::{Output, Project};
use mk_film::craft::{Crafts, Slot};
use serde_json::Value;
use std::path::{Path, PathBuf};

fn numbers(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
}

/// Whether two lists of places are the same within `px`.
fn near(a: &[f64], b: &[f64], px: f64) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() <= px)
}

#[test]
fn letters_and_layers_are_where_the_python_put_them() {
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = here.join("tests/data/craft");
    let read = |name: &str| std::fs::read_to_string(root.join(name)).unwrap();
    let want: Value = serde_json::from_str(&read("python.json")).unwrap();
    let project = Project {
        name: "craft".into(),
        fps: 30.0,
        frame0: 1,
        duration: 5.0,
        blend: None,
        outputs: vec![Output { name: "o".into(), size: [540, 960] }],
        data: toml::from_str(&read("text.toml")).unwrap(),
        files: Vec::new(),
        root,
    };
    let label = |_: &str| -> anyhow::Result<PathBuf> { Ok(here.join("../mk-base/data/label.ttf")) };
    let colours = palette::of(&project.data).unwrap();
    let crafts = Crafts::new(&project, &colours, "o", [540, 960], &[("glow", 3)], label).unwrap();
    let slot = |v: &Value| match v.as_i64() {
        None => Slot::Over,
        Some(-1) => Slot::First,
        Some(at) => Slot::Before(at as usize),
    };
    for (i, frame) in numbers(&want["frames"]).into_iter().enumerate() {
        let mut laid: Vec<_> = crafts.groups(frame as i64 + 1).into_iter().flat_map(|(slot, units)| units.into_iter().map(move |u| (slot, u))).collect();
        for entry in want["entries"].as_array().unwrap() {
            for (k, unit) in entry["units"].as_array().unwrap().iter().enumerate() {
                let what = format!("{} unit {k} on frame {frame}", entry["name"]);
                let Some(map) = unit["maps"][i].as_array() else { continue };
                let map: Vec<f64> = map.iter().map(|v| v.as_f64().unwrap()).collect();
                let at = laid.iter().position(|(s, _)| *s == slot(&entry["slot"])).unwrap_or_else(|| panic!("{what}: not laid"));
                let (_, got) = laid.remove(at);
                let letters: Vec<f64> = got.unit.rows.iter().flat_map(|r| &r.letters).flat_map(|l| l.at).collect();
                let python: Vec<f64> = unit["letters"].as_array().unwrap().iter().flat_map(numbers).collect();
                // Pillow sets this font's capitals a hair taller, on whole pixels: the letters are that much smaller there
                let em = got.unit.em / unit["em"].as_f64().unwrap();
                let python: Vec<f64> = python.into_iter().map(|v| v * em).collect();
                assert!((em - 1.0).abs() < 0.02 && near(&letters, &python, 2.0), "{what}: letters at {letters:?}, not {python:?}");
                let turn = |m: &[f64]| [m[0], m[1], m[3], m[4]];
                assert!(near(&turn(&got.m), &turn(&map), 1e-5), "{what}: turned by {:?}, not {map:?}", got.m);
                assert!(near(&[got.m[2], got.m[5]], &[map[2], map[5]], 4.0), "{what}: laid by {:?}, not {map:?}", got.m);
            }
        }
        assert!(laid.is_empty(), "frame {frame}: {} units too many", laid.len());
    }
}
