//! What comes after a character's parts are made: the parts put together into one PMX, parts taken out of a
//! PMX, the cache of built parts, the VRM and glTF writers, and the pictures a character is judged by.

pub mod assemble;
pub mod glb;
pub mod lab;
pub mod partcache;
pub mod picture;
pub mod pmx_recolor;
pub mod pmx_take;
pub mod shoot;
pub mod vrm;

/// Names as the messages list them: `['a', 'b']`.
fn listed<S: std::fmt::Display>(names: impl IntoIterator<Item = S>) -> String {
    let names: Vec<_> = names.into_iter().map(|n| format!("'{n}'")).collect();
    format!("[{}]", names.join(", "))
}
