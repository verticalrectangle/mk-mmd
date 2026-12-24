//! hearts: a field of puffy hearts that rise and sway around a point, animated by drivers on the scene frame (no handler, no Python at render time; the maths is hearts, which also lists every root property).
use crate::material::Mat;
use crate::rgba;

pub fn material(name: &str, rgb: [f64; 3], glow: f64) -> Mat {
    let m = Mat::with_default_nodes(name);
    let b = m.get("Principled BSDF");
    b.set("Base Color", rgba(rgb, 1.0));
    b.set("Roughness", 0.32);
    b.set("Coat Weight", 0.35);
    b.set("Coat Roughness", 0.15);
    b.set("Emission Color", rgba(rgb, 1.0));
    b.set("Emission Strength", glow);
    m.setting("diffuse_color", rgba(rgb, 1.0));
    m
}
