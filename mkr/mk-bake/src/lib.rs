//! The bake: what mkr draws of a finished scene, made in one walk over the clip.
//!
//! [`bake`] reads the scene once ([`read`]), writes the document of everything it may turn out to hold, and walks the clip
//! (`mkr_rig::bakerows`): every per-frame row, the surfaces that change by frame, the clip stage's depth search and what
//! ever shows come from one evaluation of each frame. Then the static arrays of what shows are laid out behind one
//! another ([`surface`]). Nothing is written and read again: the result is a [`Bake`] in memory, which mkr takes as it is;
//! [`folder`] writes the same as the `.bake` folder.
//!
//! An object's surface is still, skinned, or its vertices by frame ([`read::Moves`]), whatever made it.

#![recursion_limit = "256"]

pub mod folder;
pub mod graphs;
mod drawn;
mod forms;
mod letters;
pub mod moved;
mod paper;
mod points;
mod ribbon;
mod screen;
pub mod short;
pub mod stage;
mod tables;
pub mod read;
mod surface;
mod whole;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use serde_json::Value;

pub use tables::Table;
pub use whole::{Job, bake};

/// What mkr draws (`mkr::bake::Held`'s parts), and what the clip search left.
pub struct Bake {
    /// The folder it would be in: a relative path it names is from there.
    pub dir: PathBuf,
    /// bake.json (version 5).
    pub doc: Value,
    /// bake.bin.
    pub bin: Arc<Vec<f32>>,
    /// lit.bin, in whole words.
    pub lit: Arc<Vec<u32>>,
    /// The view's look-up tables by the names the document gives them.
    pub files: BTreeMap<String, Arc<Vec<u8>>>,
    /// The clip search's keys, report and what it saw, when it rode the walk.
    pub clip: Option<mkr_rig::bakerows::clipwalk::Clip>,
    pub times: Times,
    pub notes: Vec<String>,
    /// The meshes the clip search draws, by their objects: written with it, for a camera searched again later.
    forms: Vec<(String, Arc<mkr_rig::meshcache::Mesh>)>,
}

/// Where the time went, in seconds.
#[derive(Debug, Clone, Default)]
pub struct Times {
    /// The scene pinned and its evaluator made.
    pub scene: f64,
    /// The rest meshes read.
    pub meshes: f64,
    /// The document before the walk.
    pub records: f64,
    /// The walk, the bend fits beside it.
    pub walk: f64,
    /// The static arrays and the document's end.
    pub arrays: f64,
    pub total: f64,
    pub walked: mkr_rig::bakerows::Times,
}
