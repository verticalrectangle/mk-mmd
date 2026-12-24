//! The radio-cassette player of the bedroom tech props (helper module, registers no builder): geometry, materials and card pieces of `cassette_player`; its docstring in bedroom_tech.py is the reference.
use crate::graph::Tree;
use crate::ins;
use crate::kit::{self, Cols, Kit};
use crate::material::Mat;

const VC: &str = "vc";
const GLOW_STRENGTH: f64 = 0.9;

/// dict: plastic (corner colours `vc`), cloth, metal, glass, glow (emission from `vc`, gain = the `glow` property), rubber.
pub fn make_materials(k: &Kit, c: &Cols<4>) -> Vec<(&'static str, Mat)> {
    let mut mats = Vec::new();
    let m = k.new_mat("plastic");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let mut at = nt.node("ShaderNodeAttribute").prop("attribute_type", "GEOMETRY").prop("attribute_name", VC);
    let mut tc = nt.node("ShaderNodeTexCoord");
    let nz = nt.node("ShaderNodeTexNoise").set("Scale", 520.0).set("Detail", 3.0).set("Roughness", 0.6);
    nz.set("Vector", tc.out("Object"));
    let nz2 = nt.node("ShaderNodeTexNoise").set("Scale", 7.0).set("Detail", 2.0);
    nz2.set("Vector", tc.out("Object"));
    let mut bump = nt.node("ShaderNodeBump").set("Strength", 0.05).set("Distance", 0.0003);
    bump.set("Height", nz.out("Fac"));
    let rr =
        nt.node("ShaderNodeMapRange").set("From Min", 0.3).set("From Max", 0.7).set("To Min", 0.34).set("To Max", 0.46);
    rr.set("Value", nz2.out("Fac"));
    let mut b =
        kit::principled(nt, out, ins!["Specular IOR Level" => 0.5, "Coat Weight" => 0.12, "Coat Roughness" => 0.25]);
    b.set("Base Color", at.out("Color"));
    b.set("Roughness", rr.out("Result"));
    b.set("Normal", bump.out("Normal"));
    mats.push(("plastic", m));
    let m = k.new_mat("cloth");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    tc = nt.node("ShaderNodeTexCoord");
    let ck = nt.node("ShaderNodeTexChecker").set("Scale", 1100.0);
    ck.set("Vector", tc.out("Object"));
    bump = nt.node("ShaderNodeBump").set("Strength", 0.5).set("Distance", 0.0004);
    bump.set("Height", ck.out("Fac"));
    let mx = nt.node("ShaderNodeMix").prop("data_type", "RGBA").prop("blend_type", "MULTIPLY");
    mx.set("Factor", 0.45);
    mx.set("A", c["cloth"]);
    mx.set("B", [0.55, 0.55, 0.6, 1.0]);
    mx.set("Factor", ck.out("Fac"));
    b = kit::principled(
        nt,
        out,
        ins!["Roughness" => 0.9, "Specular IOR Level" => 0.15, "Sheen Weight" => 0.4, "Sheen Roughness" => 0.5],
    );
    b.set("Base Color", mx.out("Result"));
    b.set("Normal", bump.out("Normal"));
    mats.push(("cloth", m));
    mats.push((
        "metal",
        k.simple_mat("metal", c["metal"], ins!["Roughness" => 0.26, "Metallic" => 0.85, "Specular IOR Level" => 0.6]),
    ));
    mats.push(("rubber", k.simple_mat("rubber", c["rubber"], ins!["Roughness" => 0.85, "Specular IOR Level" => 0.2])));
    let m = k.new_mat("glass");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    m.setting("surface_render_method", "BLENDED");
    m.setting("use_backface_culling", true);
    m.setting("show_transparent_back", false);
    kit::principled(
        nt,
        out,
        ins!["Base Color" => c["glass"], "Roughness" => 0.05, "Alpha" => 0.16, "Specular IOR Level" => 0.7],
    );
    mats.push(("glass", m));
    let m = k.new_mat("glow");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let glow = k.param(nt, "glow");
    at = nt.node("ShaderNodeAttribute").prop("attribute_type", "GEOMETRY").prop("attribute_name", VC);
    let g1 = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY").set(1, GLOW_STRENGTH);
    g1.set(0, at.out("Alpha"));
    let g2 = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY");
    g2.set(0, g1.out(0));
    g2.set(1, glow);
    let dim = nt.node("ShaderNodeMix").prop("data_type", "RGBA").prop("blend_type", "MULTIPLY");
    dim.set("Factor", 1.0);
    dim.set("B", [0.18, 0.18, 0.18, 1.0]);
    dim.set("A", at.out("Color"));
    b = kit::principled(nt, out, ins!["Roughness" => 0.35, "Specular IOR Level" => 0.4]);
    b.set("Base Color", dim.out("Result"));
    b.set("Emission Color", at.out("Color"));
    b.set("Emission Strength", g2.out(0));
    mats.push(("glow", m));
    mats
}
