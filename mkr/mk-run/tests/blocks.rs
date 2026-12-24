//! Letters set in toy blocks land in the picture: the bake holds each where it is on each frame.

use mk_base::project::Project;
use mk_run::{Asked, build};
use serde_json::Value;
use std::collections::BTreeSet;
use std::sync::Arc;

const TABLES: &str = r##"
[project]
name = "toy"
fps = 24
frame0 = 1
duration = 2.0
blend = "build/toy.blend"

[[output]]
name = "tall"
size = [90, 160]

[[shot]]
name = "one"
from = 0.0
to = 2.0
lens = 35.0
at = [0.0, -3.0, 1.0]
look = [0.0, 0.0, 1.0]

[[text]]
name = "toys"
text = "AB"
font = "plain.ttf"
screen = { anchor = "top", height = 0.2 }
blocks = { land = 0.5 }
"##;

#[test]
fn a_block_letter_moves_as_it_lands() {
    let dir = std::env::temp_dir().join(format!("mk-blocks-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("mk.toml"), TABLES).unwrap();
    std::fs::copy(concat!(env!("CARGO_MANIFEST_DIR"), "/../mk-base/data/label.ttf"), dir.join("plain.ttf")).unwrap();
    let asked = Asked { assets: dir.join("assets"), ..Asked::default() };
    let report = build(Arc::new(Project::load(&dir).unwrap()), &asked).unwrap();
    let bake = std::fs::read(dir.join("build/toy.bake/bake.json"));
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(report["failed"].is_null(), "{}", report["failed"]);
    let bake: Value = serde_json::from_slice(&bake.unwrap()).unwrap();
    let letters = bake["lit"]["screen"]["meshes"].as_array().unwrap();
    assert_eq!(letters.len(), 2);
    for l in letters {
        let places: BTreeSet<i64> = l["by_frame"]["poses"].as_array().unwrap().iter().filter_map(Value::as_i64).filter(|p| *p >= 0).collect();
        assert!(places.len() > 3, "{} is in {} place(s) on all its frames", l["name"], places.len());
    }
}
