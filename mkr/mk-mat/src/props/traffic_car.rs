//! traffic_car: an 80s car or truck for the traffic on a night road: a lofted body in paint and dark glass, emissive head- and taillights, amber markers, and optional real headlight beams that sweep over whatever they pass.
use crate::material::Mat;
use crate::rgba;

pub fn material(name: &str, rgb: [f64; 3], rough: f64, coat: f64, emit: f64, metal: f64) -> Mat {
    let m = Mat::with_default_nodes(name);
    let b = m.get("Principled BSDF");
    b.set("Base Color", rgba(rgb, 1.0));
    b.set("Roughness", rough);
    b.set("Metallic", metal);
    b.set("Coat Weight", coat);
    b.set("Emission Color", rgba(rgb, 1.0));
    b.set("Emission Strength", emit);
    m.setting("diffuse_color", rgba(rgb, 1.0));
    m
}
