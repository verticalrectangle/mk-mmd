//! The words of the character maker's files by themselves, for a host that is no [`Shape`](super::Shape): what the model
//! maker's driver offers its parts beside its own.

pub use super::nearest::Tree;
use super::{bones, nearest, picture};
use crate::lang::{Call, Handle, Res, Value};

pub const FUNCTIONS: &[&str] = &["bone_map", "bone_norm", "edge_distance", "kdtree", "picture"];

/// One of [`FUNCTIONS`]; None for another name.
pub fn call(name: &str, call: &Call) -> Res<Option<Value>> {
    if bones::WORDS.contains(&name) {
        bones::word(name, call).map(Some)
    } else if nearest::WORDS.contains(&name) {
        nearest::word(name, call).map(Some)
    } else if picture::WORDS.contains(&name) {
        picture::word(call).map(Some)
    } else {
        Ok(None)
    }
}

pub fn attr(of: &Handle, name: &str) -> Option<Value> {
    picture::attr(of, name)
}

pub fn members(of: &Handle) -> &'static [&'static str] {
    match of.kind {
        nearest::KIND => nearest::MEMBERS,
        picture::KIND => picture::MEMBERS,
        _ => &[],
    }
}

pub fn method(of: &Handle, name: &str, call: &Call) -> Res<Option<Value>> {
    match of.kind {
        nearest::KIND => nearest::method(of, name, call),
        picture::KIND => picture::method(of, name, call),
        _ => Ok(None),
    }
}
