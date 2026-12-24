//! burst: pieces (puffy hearts, stars and smoke puffs, slivers of glass, bits of a broken pot, drops of a liquid) flung out from the root at a clip second, easing out to their reach while they spin and pop in, then shrinking away; drivers on the scene frame (the maths is burst), so a freeze holds them mid-air.
use crate::material::Mat;
use crate::rgba;

/// A shard's material: a bright mirror of a metal tinted `rgb` with a glow of its own, so a sliver reads on black.
pub fn glass(name: &str, rgb: [f64; 3], glow: f64) -> Mat {
    let m = Mat::with_default_nodes(name);
    let b = m.get("Principled BSDF");
    b.set("Base Color", rgba(rgb, 1.0));
    b.set("Metallic", 1.0);
    b.set("Roughness", 0.06);
    b.set("Emission Color", rgba(rgb, 1.0));
    b.set("Emission Strength", glow);
    m.setting("diffuse_color", rgba(rgb, 1.0));
    m
}
