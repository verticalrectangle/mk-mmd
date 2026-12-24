//! A photograph round the scene: every wrong option refused in the words that say what to change, every right one taken. The asks are
//! `data/asked.jsonl.gz`, one a line.

#[path = "../../mk-base/tests/asks/mod.rs"]
mod asks;

use mk_base::table::Table;
use mk_kit::photoworld;
use serde_json::Value;

#[test]
fn photo_world_is_taken_or_refused_with_the_reason() {
    asks::hold(include_bytes!("data/asked.jsonl.gz"), "photoworld.parse", 28, |a| {
        let t = toml::Table::try_from(a.at(0)).unwrap();
        photoworld::parse(&Table::new(&t, "photo_world")).map(|_| Value::Null)
    });
}
