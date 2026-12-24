//! The whole library: every prop and set is made at its defaults, and a wrong option of the paper theatre is refused in words
//! that say what to change.

#[path = "../../mk-base/tests/asks/mod.rs"]
mod asks;

use mk_base::palette::{self, DEFAULT};
use mk_kit::Request;
use mk_kit::kit::Clock;
use rayon::prelude::*;
use serde_json::Value;

fn request(set: bool, of: &str, given: toml::Table) -> Request {
    Request {
        set, name: "it".into(), of: of.into(), slots: given, palette: palette::get(DEFAULT, []).unwrap(),
        clock: Clock { start: 1, end: 240, fps: 60, fps_base: 1.0, frame0: Some(1.0), frame: 1 },
        seen: Vec::new(),
        at: [0.0; 3], yaw: 0.0, base: None, extra: Value::Null, project: None, assets: None,
    }
}

/// What a maker cannot do without.
fn needs(of: &str) -> toml::Table {
    match of {
        "paper_maze" => "count = 0", // its pawns are pictures
        _ => "",
    }
    .parse()
    .unwrap()
}

#[test]
fn every_prop_and_set_is_made_at_its_defaults() {
    let all: Vec<(bool, &str)> = [false, true].into_iter().flat_map(|s| mk_props::names(s).map(move |n| (s, n))).collect();
    assert!(all.len() >= 127, "{} in the library", all.len());
    let failed: Vec<String> = all
        .par_iter()
        .filter_map(|&(set, of)| {
            let part = match mk_props::make(&request(set, of, needs(of))) {
                Ok(p) => p,
                // these are a picture somebody gives them
                Err(e) if matches!(of, "paper_doll_chain" | "paper_stick_mask" | "photo_world") && format!("{e:#}").contains("give `") || of == "paper_stick_mask" && format!("{e:#}").contains("a picture file's path") => return None,
                Err(e) => return Some(format!("{of}: {e:#}")),
            };
            let size = part.meta.card["size"].as_array();
            let sized = set || size.is_none_or(|s| s.iter().any(|v| v.as_f64() > Some(0.0)));
            // a sky without stars until its keys say so
            let shown = of == "stars" || !part.meshes.is_empty() || part.world.is_some();
            (!sized || !shown).then(|| format!("{of}: size {}, {} meshes", part.meta.card["size"], part.meshes.len()))
        })
        .collect();
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

#[test]
fn a_paper_theatre_is_made_or_refused_with_the_reason() {
    asks::hold(include_bytes!("data/paper_theatre.jsonl.gz"), "paper_theatre.options", 59, |a| {
        let made = mk_props::make(&request(true, "paper_theatre", toml::Table::try_from(a.at(0)).unwrap()));
        match made {
            // its tables were right: the asks name a colour and pictures that are not there, which only the making finds
            Err(e) if ["neither a hex value nor", "_front.png does not exist"].iter().any(|w| format!("{e:#}").contains(w)) => Ok(Value::Null),
            made => made.map(|_| Value::Null),
        }
    });
}
