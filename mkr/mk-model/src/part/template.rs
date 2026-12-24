//! What every imported model has alike, as recorded once (`data/importer.json`): the settings of its material, its nodes
//! and node groups, its constraints, modifiers and object properties.

use std::collections::HashMap;
use std::sync::LazyLock;

use mkr_rig::scene::{DriverTarget, FCurve, Modifier, Props};
use serde::Deserialize;
use serde_json::{Map, Value};

#[derive(Deserialize)]
pub struct Constraint {
    #[serde(rename = "type")]
    pub kind: String,
    pub mute: bool,
    pub influence: f64,
    pub props: Props,
}

#[derive(Deserialize)]
pub struct Template {
    pub constraints: HashMap<String, Constraint>,
    pub modifiers: HashMap<String, Modifier>,
    /// By role: `root`, `arm`, `mesh`, `.placeholder`, `.dummy_armature`.
    pub objects: HashMap<String, Props>,
    pub material: Value,
    pub nodes: HashMap<String, Value>,
    pub groups: Map<String, Value>,
    pub driver_curve: FCurve,
    pub driver_target: DriverTarget,
}

pub fn get() -> &'static Template {
    static T: LazyLock<Template> =
        LazyLock::new(|| serde_json::from_str(include_str!("../../data/importer.json")).expect("data/importer.json"));
    &T
}
