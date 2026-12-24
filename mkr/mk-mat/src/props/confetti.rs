//! confetti: paper confetti and streamers fired from the root in volleys on the hits: gently curled squares, hearts and stars (flat paper die-cuts) and curly streamers, flying out in a cone, slowed by the air, tumbling and fluttering as they rain down, then shrinking away; drivers on the scene frame (the maths is confetti), so a freeze holds them mid-air.
use crate::material::Mat;
use crate::rgba;

/// Matte paper of colour `rgb`, alike on both sides, with a small glow of its own so the colour reads at night: rough and dielectric, so a tumbling piece only ever glints.
pub fn paper(name: &str, rgb: [f64; 3], glow: f64) -> Mat {
    let m = Mat::with_default_nodes(name);
    let b = m.get("Principled BSDF");
    b.set("Base Color", rgba(rgb, 1.0));
    b.set("Roughness", 0.62);
    b.set("Specular IOR Level", 0.3);
    b.set("Emission Color", rgba(rgb, 1.0));
    b.set("Emission Strength", glow);
    m.setting("diffuse_color", rgba(rgb, 1.0));
    m.setting("use_backface_culling", false);
    m
}
