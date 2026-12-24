//! A library part asked for: what a stage of the build, or a recorded part folder, says of it, and its making
//! (`scn_ext_parts.make_prop`, `make_set`).

use std::path::PathBuf;

use anyhow::Result;
use mk_base::palette::Palette;
use mk_base::table::Table;
use mk_scene::part::Part;
use serde_json::{Map, Value};

use crate::kit::{Card, Clock, Kit};

/// A `[[prop]]` with a library card, or a `[[set]]`.
#[derive(Clone, Debug)]
pub struct Request {
    pub set: bool,
    pub name: String,
    /// The maker's library name (a prop's card without `library:`, a set's `kind`).
    pub of: String,
    /// A prop: the project's palette with the prop's `slots` over it. A set: its own table.
    pub slots: toml::Table,
    pub palette: Palette,
    pub clock: Clock,
    /// The frames it can be seen on, first and last of each run; empty: every one. It is held outside them.
    pub seen: Vec<[i32; 2]>,
    /// A set's place and turn in degrees; a prop is made where it is not placed yet.
    pub at: [f64; 3],
    pub yaw: f64,
    /// A card file's own card, under the maker's (`{"builder": "library:...", ...}`).
    pub base: Option<Map<String, Value>>,
    /// The `[[prop]]`'s `card_extra`.
    pub extra: Value,
    /// The project's folder and the assets' folder.
    pub project: Option<PathBuf>,
    pub assets: Option<PathBuf>,
}

impl Request {
    pub fn make(&self, maker: impl FnOnce(&mut Kit, &Table) -> Result<Card>) -> Result<Part> {
        let mut k = if self.set {
            Kit::for_set(&self.name, self.clock, self.palette.clone(), self.at, self.yaw)
        } else {
            Kit::for_prop(&self.name, self.clock, self.palette.clone())
        };
        (k.project, k.assets) = (self.project.clone(), self.assets.clone());
        k.seen.clone_from(&self.seen);
        let mut card = maker(&mut k, &Table::new(&self.slots, self.name.as_str()))?;
        if let (Some(base), Value::Object(made)) = (&self.base, &card) {
            let mut all = base.clone();
            all.extend(made.iter().map(|(k, v)| (k.clone(), v.clone())));
            card = all.into();
        }
        merge_extra(&mut card, &self.extra);
        k.finish(card)
    }
}

/// `extra` merged into a card (`core.propcard.merge_extra`): tables key by key; lists of entries with a `name` by name
/// (a known name is replaced, a new one appended, an empty list clears); anything else replaces.
pub fn merge_extra(card: &mut Card, extra: &Value) {
    let named = |v: &[Value]| v.iter().all(|x| x.get("name").is_some());
    match (card, extra) {
        (_, Value::Null) => {}
        (Value::Object(a), Value::Object(b)) => {
            for (k, v) in b {
                match a.get_mut(k) {
                    Some(x) if !v.is_null() => merge_extra(x, v),
                    _ => {
                        a.insert(k.clone(), v.clone());
                    }
                }
            }
        }
        (Value::Array(a), Value::Array(b)) if !b.is_empty() && named(b) && named(a) => {
            for x in b {
                match a.iter_mut().find(|y| y["name"] == x["name"]) {
                    Some(y) => *y = x.clone(),
                    None => a.push(x.clone()),
                }
            }
        }
        (a, b) => *a = b.clone(),
    }
}
