//! What a build's stamp answers when mk.toml or a file it read changes.

use mk_build::buildstamp::{Camera, Derived, Reads, Tables, camera_shots, cameras, check, record};
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use toml::Table;

const TOML: &str = r#"
[project]
title = "a"
[note]
text = "unread"
[[shot]]
name = "one"
t = [0.0, 1.0]
lens = 35
[[shot]]
name = "two"
t = [1.0, 2.0]
lens = 50
"#;

struct Built {
    dir: PathBuf,
    stamp: PathBuf,
    out: PathBuf,
}

fn plan(_: &str, data: &Table) -> anyhow::Result<Derived> {
    let ts: Vec<_> = data["shot"].as_array().unwrap().iter().map(|s| s["t"].to_string()).collect();
    Ok(Derived { value: json!({"needs": ts, "points": []}), effects: None })
}

fn built(name: &str) -> Built {
    let dir = std::env::temp_dir().join(format!("mk-stamps-{}-{name}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let (stamp, out, read) = (dir.join("stamp.json"), dir.join("scene.blend"), dir.join("song.txt"));
    fs::write(&out, "scene").unwrap();
    fs::write(&read, "la la").unwrap();
    let data: Table = TOML.parse().unwrap();
    let tables = Tables::new(data.clone());
    tables.stage("cast").get("project");
    tables.stage("shots").get("shot");
    let (by, derived) = tables.reads();
    let samples = dir.join("samples");
    fs::write(&samples, "").unwrap();
    let mut camera = Camera::default();
    camera.samples = Some(samples.display().to_string());
    let reads = Reads {
        files: [(read.display().to_string(), None)].into(),
        by,
        derived: derived.into_iter().chain(["cut".to_string()]).collect(),
        camera: Some(camera),
        ..Default::default()
    };
    let late = record(&stamp, "job", &reads, &out, &[], json!({"ok": 1}), &data, &plan).unwrap();
    assert_eq!(late, None);
    Built { dir, stamp, out }
}

impl Built {
    fn stands(&self, toml: &str) -> bool {
        check(&self.stamp, "job", &self.out, &toml.parse().unwrap(), &plan).unwrap().is_some()
    }
}

impl Drop for Built {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn a_build_stands_until_something_it_read_changes() {
    let b = built("stands");
    assert!(b.stands(TOML));
    assert!(b.stands(&TOML.replace("unread", "changed")), "no stage read [note]");
    assert!(!b.stands(&TOML.replace("title = \"a\"", "title = \"b\"")));
    assert!(check(&b.stamp, "other job", &b.out, &TOML.parse().unwrap(), &plan).unwrap().is_none());
    fs::write(b.dir.join("song.txt"), "la la").unwrap();
    assert!(b.stands(TOML), "written again with the same content");
    fs::write(b.dir.join("song.txt"), "la li").unwrap();
    assert!(!b.stands(TOML));
}

#[test]
fn a_changed_lens_makes_that_camera_alone_again() {
    let b = built("camera");
    let again = |toml: &str| {
        cameras(&b.stamp, "job", &b.out, &toml.parse().unwrap(), &[], &plan).unwrap().map(|a| a.change.shots)
    };
    assert_eq!(again(&TOML.replace("lens = 50", "lens = 85")), Some(vec!["two".to_string()]));
    assert_eq!(again(&TOML.replace("[1.0, 2.0]", "[1.0, 3.0]")), None, "the cut moved");
    assert_eq!(again(&TOML.replace("title = \"a\"", "title = \"b\"").replace("lens = 50", "lens = 85")), None);
}

#[test]
fn a_shot_added_or_renamed_is_no_camera_change() {
    let old: Table = TOML.parse().unwrap();
    let was = mk_base::pyjson::from_toml(&old["shot"]);
    let new: Table = TOML.replace("\"two\"", "\"three\"").parse().unwrap();
    assert_eq!(camera_shots(Some(&was), new.get("shot")), None);
    assert_eq!(camera_shots(Some(&was), old.get("shot")), Some(vec![]));
}
