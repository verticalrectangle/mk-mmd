//! offset_guitar: an offset-waist electric guitar of the late 1950s kind, built procedurally (no downloaded model, no textures): a long body with a skewed waist, a long bass horn and a shallow treble shoulder, forearm and belly contours, the electric guitar's bolt-on neck (22 frets, a 6-in-line headstock), a big tortoiseshell pickguard, two wide flat pickups, a rocking bridge with barrel saddles, a floating tremolo with its long arm, volume and tone knobs, a three-way toggle, a slide switch and two thumb wheels, the jack on the guard with its plug and a hanging cord, strap buttons, strings, a plectrum. Unbranded: no logo, no lettering.
use crate::graph::Tree;
use crate::material::Mat;
use crate::rgba;

/// Tortoiseshell on the guard's material: flames of `flame` in the `ground`, blotches a few centimetres across drawn out along the guitar, from a noise in the object's own space pushed to a hard contrast.
pub fn tortoise(mat: &Mat, flame: [f64; 3], ground: [f64; 3]) {
    let nt: &Tree = mat;
    let b = nt.get("Principled BSDF");
    let tc = nt.node("ShaderNodeTexCoord");
    let mp = nt.node("ShaderNodeMapping");
    mp.set("Scale", [36.0, 36.0, 20.0]);
    let nz = nt.node("ShaderNodeTexNoise");
    nz.set("Scale", 1.0);
    nz.set("Detail", 3.0);
    nz.set("Roughness", 0.62);
    let gain = nt.node("ShaderNodeMath");
    gain.prop("operation", "MULTIPLY_ADD");
    gain.prop("use_clamp", true);
    gain.set(1, 5.0);
    gain.set(2, -2.4);
    let mix = nt.node("ShaderNodeMix");
    mix.prop("data_type", "RGBA");
    mix.set(6, rgba(ground, 1.0));
    mix.set(7, rgba(flame, 1.0));
    mp.set("Vector", tc.out("Object"));
    nz.set("Vector", mp.out("Vector"));
    gain.set(0, nz.out("Fac"));
    mix.set(0, gain.out(0));
    b.set("Base Color", mix.out(2));
    b.set("Emission Color", mix.out(2));
}
