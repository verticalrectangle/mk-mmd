//! The spring-arm desk lamp of the bedroom tech props (helper module, registers no builder): geometry, materials, the light and the card of `desk_lamp`; its docstring in bedroom_tech.py is the reference.
use super::accent;
use crate::graph::Tree;
use crate::ins;
use crate::kit::{self, Kit};
use crate::material::Mat;

const Z_RIM: f64 = -0.042;
const Z_APEX: f64 = 0.058;
const BULB_STRENGTH: f64 = 7.0;

/// dict of the lamp's materials: paint, inner (shade interior, lit), steel, rubber, knob, bulb.
pub fn make_materials(k: &Kit, paint_spec: &str) -> Vec<(&'static str, Mat)> {
    let (pa, _) = accent(k, paint_spec);
    let mut mats = Vec::new();
    let m = k.new_mat("paint");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let mut tc = nt.node("ShaderNodeTexCoord");
    let nz = nt.node("ShaderNodeTexNoise").set("Scale", 420.0).set("Detail", 4.0).set("Roughness", 0.6);
    nz.set("Vector", tc.out("Object"));
    let bump = nt.node("ShaderNodeBump").set("Strength", 0.03).set("Distance", 0.0004);
    bump.set("Height", nz.out("Fac"));
    let rr =
        nt.node("ShaderNodeMapRange").set("From Min", 0.3).set("From Max", 0.7).set("To Min", 0.3).set("To Max", 0.4);
    rr.set("Value", nz.out("Fac"));
    let mut b = kit::principled(
        nt,
        out,
        ins!["Base Color" => pa, "Specular IOR Level" => 0.55, "Coat Weight" => 0.5, "Coat Roughness" => 0.08],
    );
    b.set("Roughness", rr.out("Result"));
    b.set("Normal", bump.out("Normal"));
    mats.push(("paint", m));
    let m = k.new_mat("inner");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let mut on = k.param(nt, "on");
    tc = nt.node("ShaderNodeTexCoord");
    let sp = nt.node("ShaderNodeSeparateXYZ");
    sp.set("Vector", tc.out("Object"));
    let fall = nt
        .node("ShaderNodeMapRange")
        .set("From Min", Z_RIM)
        .set("From Max", Z_APEX)
        .set("To Min", 0.3)
        .set("To Max", 1.0);
    fall.prop("clamp", true);
    fall.set("Value", sp.out("Z"));
    let g = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY").set(1, 1.8);
    g.set(0, fall.out("Result"));
    let g2 = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY");
    g2.set(0, g.out(0));
    g2.set(1, on);
    b = kit::principled(
        nt,
        out,
        ins!["Base Color" => k.blend(&[("text", 0.55), ("gold", 0.45)]), "Roughness" => 0.42, "Specular IOR Level" => 0.4, "Emission Color" => k.light(&[("gold", 0.75), ("rose", 0.15), ("text", 0.1)], 1.0), "Emission Strength" => 0.0],
    );
    b.set("Emission Strength", g2.out(0));
    mats.push(("inner", m));
    mats.push((
        "steel",
        k.simple_mat(
            "steel",
            k.blend(&[("subtle", 0.5), ("text", 0.3), ("hl_high", 0.2)]),
            ins!["Roughness" => 0.3, "Metallic" => 0.85, "Specular IOR Level" => 0.6],
        ),
    ));
    mats.push((
        "rubber",
        k.simple_mat(
            "rubber",
            k.blend(&[("surface", 0.6), ("base", 0.4)]),
            ins!["Roughness" => 0.85, "Specular IOR Level" => 0.2],
        ),
    ));
    mats.push((
        "knob",
        k.simple_mat(
            "knob",
            k.blend(&[("overlay", 0.6), ("hl_med", 0.4)]),
            ins!["Roughness" => 0.45, "Specular IOR Level" => 0.4, "Coat Weight" => 0.2],
        ),
    ));
    let m = k.new_mat("bulb");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    on = k.param(nt, "on");
    let geo = nt.node("ShaderNodeNewGeometry");
    let dt = nt.node("ShaderNodeVectorMath").prop("operation", "DOT_PRODUCT");
    dt.set(0, geo.out("Normal"));
    dt.set(1, geo.out("Incoming"));
    let mx = nt.node("ShaderNodeMath").prop("operation", "MAXIMUM").set(1, 0.0);
    mx.set(0, dt.out("Value"));
    let fc = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY_ADD").set(1, 0.45).set(2, 0.55);
    fc.set(0, mx.out(0));
    let s1 = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY").set(1, BULB_STRENGTH);
    s1.set(0, fc.out(0));
    let s2 = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY");
    s2.set(0, s1.out(0));
    s2.set(1, on);
    let bulb_c = k.blend(&[("gold", 0.65), ("text", 0.35)]);
    b = kit::principled(
        nt,
        out,
        ins!["Base Color" => bulb_c, "Roughness" => 0.3, "Emission Color" => bulb_c, "Specular IOR Level" => 0.5],
    );
    b.set("Emission Strength", s2.out(0));
    mats.push(("bulb", m));
    mats
}
