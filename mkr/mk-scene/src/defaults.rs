//! What a new datablock, constraint, modifier, ... holds: Blender 4.2's own values, recorded (`data/defaults.json`:
//! `records` by kind, in the scene file's form; `ranges`: the hard range of each number, by RNA struct).

use std::collections::HashMap;
use std::sync::LazyLock;

use anyhow::{Result, anyhow};
use mkr_rig::scene::Val;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

#[derive(Deserialize)]
struct Defaults {
    records: HashMap<String, Value>,
    structs: HashMap<String, Option<String>>,
    ranges: HashMap<String, HashMap<String, [Val; 2]>>,
}

static DEFAULTS: LazyLock<Defaults> =
    LazyLock::new(|| serde_json::from_str(include_str!("../data/defaults.json")).expect("data/defaults.json"));

/// The empty scene a build starts from.
pub(crate) const START: &str = include_str!("../data/start.json");
/// A new node material's capture.
pub(crate) const MATERIAL: &str = include_str!("../data/material.json");

/// A new record of `kind` (`object/MESH`, `constraint/bone/IK`, `fcurve`...).
pub(crate) fn record<T: DeserializeOwned>(kind: &str) -> Result<T> {
    let v = DEFAULTS.records.get(kind).ok_or_else(|| anyhow!("{kind}: no defaults recorded for a new one"))?;
    T::deserialize(v).map_err(|e| anyhow!("{kind}: {e}"))
}

/// `v` as Blender stores it in property `name` of `kind`: held to its hard range, a float in 32 bits.
pub(crate) fn clamp(kind: &str, name: &str, v: Val) -> Val {
    let range = DEFAULTS.structs.get(kind).and_then(|s| s.as_ref()).and_then(|s| DEFAULTS.ranges.get(s)?.get(name));
    let (lo, hi) = range
        .and_then(|[a, b]| Some((a.as_f64()?, b.as_f64()?)))
        .unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
    match v {
        Val::Num(x) => Val::Num(x.max(lo).min(hi) as f32 as f64),
        Val::Int(x) => Val::Int((x as f64).max(lo).min(hi) as i64),
        Val::List(a) => Val::List(a.iter().map(|x| clamp_one(x, lo, hi)).collect()),
        v => v,
    }
}
fn clamp_one(v: &Val, lo: f64, hi: f64) -> Val {
    match v {
        Val::Num(x) => Val::Num(x.max(lo).min(hi) as f32 as f64),
        v => v.clone(),
    }
}
