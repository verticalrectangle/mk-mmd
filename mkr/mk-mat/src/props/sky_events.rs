//! Things that happen in a night sky at a clip time: `meteor` (a shooting star) and `airplane` (an airliner's lights crossing high up). Both are keyed at build on the song's clock: clip seconds are scene frames through the scene's `mk_frame0` (the scene stage sets it) and fps, so nothing runs at render time but drivers for the strobe.
use crate::graph::Tree;
use crate::material::Mat;
use crate::rgba;

/// An emission material; `gradient` = length along the object's +X over which it fades out (the meteor's tail).
pub fn emitter(name: &str, rgb: [f64; 3], strength: f64, gradient: Option<f64>) -> (Mat, String) {
    let m = Mat::new(name);
    let nt: &Tree = &m;
    let out = nt.node("ShaderNodeOutputMaterial");
    let em = nt.node("ShaderNodeEmission");
    em.set("Color", rgba(rgb, 1.0));
    em.set("Strength", strength);
    out.set("Surface", em.out(0));
    if let Some(gradient) = gradient {
        let tc = nt.node("ShaderNodeTexCoord");
        let sep = nt.node("ShaderNodeSeparateXYZ");
        let ramp = nt.node("ShaderNodeMapRange");
        ramp.set("From Min", 0.0);
        ramp.set("From Max", gradient);
        ramp.set("To Min", 1.0);
        ramp.set("To Max", 0.0);
        let pw = nt.node("ShaderNodeMath");
        pw.prop("operation", "POWER");
        pw.set(1, 2.2);
        let mul = nt.node("ShaderNodeMath");
        mul.prop("operation", "MULTIPLY");
        mul.set(1, strength);
        sep.set(0, tc.out("Object"));
        ramp.set("Value", sep.out("X"));
        pw.set(0, ramp.out(0));
        mul.set(0, pw.out(0));
        em.set("Strength", mul.out(0));
        let path = format!("nodes[\"{}\"].inputs[1].default_value", mul.name());
        return (m, path);
    }
    let path = format!("nodes[\"{}\"].inputs[1].default_value", em.name());
    (m, path)
}
