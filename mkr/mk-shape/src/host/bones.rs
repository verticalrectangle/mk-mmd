//! Bone names for the character maker's files: `bone_map({name: pmx name})` gives {semantic name: name}, `bone_norm(name)`
//! the form two spellings of one bone share.

use crate::lang::{Call, Dict, Res, Value, type_error};
use mk_base::bonemap;

pub(super) const WORDS: &[&str] = &["bone_map", "bone_norm"];

pub(super) fn word(name: &str, call: &Call) -> Res<Value> {
    if name == "bone_norm" {
        call.only(&["name"])?;
        return Ok(bonemap::norm(call.need(0, "name")?.need_str("name")?).into());
    }
    call.only(&["bones"])?;
    let Value::Dict(bones) = call.need(0, "bones")? else { return Err(type_error("bone_map takes {name: its PMX name}")) };
    let bones = bones.get();
    let pairs = bones.iter().map(|(k, v)| Ok((k.need_str("bones")?, if v.is_none() { "" } else { v.need_str("bones")? }))).collect::<Res<Vec<_>>>()?;
    let mut out = Dict::default();
    for (semantic, name) in bonemap::build_map(pairs) {
        out.set(semantic.into(), name.into())?;
    }
    Ok(out.into())
}
