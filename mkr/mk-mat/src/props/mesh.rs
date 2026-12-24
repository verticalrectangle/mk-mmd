//! Mesh and material helpers shared by library prop and set builders.
use crate::material::Mat;
use crate::{linear, rgba};

/// Principled material from a hex colour; optional emission (hex) at `strength`.
pub fn material(name: &str, colour: &str, rough: f64, metal: f64, emission: Option<&str>, strength: f64) -> Mat {
    let m = Mat::with_default_nodes(name);
    let bsdf = m.get("Principled BSDF");
    bsdf.set("Base Color", rgba(linear(colour), 1.0));
    bsdf.set("Roughness", rough);
    bsdf.set("Metallic", metal);
    if let Some(emission) = emission {
        bsdf.set("Emission Color", rgba(linear(emission), 1.0));
        bsdf.set("Emission Strength", strength);
    }
    m
}
