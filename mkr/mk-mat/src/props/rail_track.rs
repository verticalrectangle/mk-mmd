//! The railroad track that lays itself (`card = "library:rail_track"`): an 1860s standard-gauge track on a ballast bed, straight or along a gentle curve, laid as the root's live property `laid` (metres along it) moves.
use crate::graph::Tree;
use crate::ins;
use crate::kit::{self, Cols, Kit};
use crate::material::Mat;
use crate::tint;

/// {material: Blender material} for LAY.MATS: gravel, weathered wood, iron with rust, the polished railhead.
pub fn materials(k: &Kit, col: &Cols<4>) -> Vec<(&'static str, Mat)> {
    let mut out = Vec::new();
    let m = k.new_mat("ballast");
    let nt: &Tree = &m;
    let o = nt.get("Material Output");
    let geo = nt.node("ShaderNodeNewGeometry");
    let vor = nt.node("ShaderNodeTexVoronoi").set("Scale", 22.0).set("Randomness", 0.9);
    vor.set("Vector", geo.out("Position"));
    let dark = tint(col["ballast"], |c: f64| 0.62 * c);
    let rp = kit::ramp(
        nt,
        &[(0.0, col["ballast_dark"]), (0.35, dark), (0.7, col["ballast"]), (1.0, col["ballast"])],
        "LINEAR",
    );
    rp.set("Fac", vor.out("Color"));
    let nz = nt.node("ShaderNodeTexNoise").set("Scale", 140.0).set("Detail", 4.0);
    nz.set("Vector", geo.out("Position"));
    let hgt = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY_ADD").set(1, -1.0).set(2, 1.0);
    hgt.set(0, vor.out("Distance"));
    let mix = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY_ADD").set(1, 0.15);
    mix.set(0, nz.out("Fac"));
    mix.set(2, hgt.out(0));
    let bump = nt.node("ShaderNodeBump").set("Strength", 0.55).set("Distance", 0.02);
    bump.set("Height", mix.out(0));
    let b = kit::principled(nt, o, ins!["Roughness" => 0.88, "Specular IOR Level" => 0.3]);
    b.set("Base Color", rp.out("Color"));
    b.set("Normal", bump.out("Normal"));
    m.setting("diffuse_color", col["ballast"]);
    out.push(("ballast", m));
    let m = k.new_mat("wood");
    let nt: &Tree = &m;
    let o = nt.get("Material Output");
    let tc = nt.node("ShaderNodeTexCoord");
    let info = nt.node("ShaderNodeObjectInfo");
    let off = nt.node("ShaderNodeVectorMath").prop("operation", "SCALE").set("Scale", 37.0);
    off.set(0, info.out("Random"));
    let add = nt.node("ShaderNodeVectorMath").prop("operation", "ADD");
    add.set(0, tc.out("Object"));
    add.set(1, off.out("Vector"));
    let grain = nt.node("ShaderNodeMapping").set("Scale", [55.0, 1.6, 55.0]);
    grain.set("Vector", add.out("Vector"));
    let streak = nt.node("ShaderNodeTexNoise").set("Scale", 1.0).set("Detail", 6.0).set("Roughness", 0.6);
    streak.set("Vector", grain.out("Vector"));
    let checks_map = nt.node("ShaderNodeMapping").set("Scale", [9.0, 0.45, 9.0]);
    checks_map.set("Vector", add.out("Vector"));
    let checks = nt.node("ShaderNodeTexNoise").set("Scale", 1.0).set("Detail", 2.0);
    checks.set("Vector", checks_map.out("Vector"));
    let crack = kit::ramp(
        nt,
        &[(0.47, [1.0, 1.0, 1.0, 1.0]), (0.5, [0.0, 0.0, 0.0, 1.0]), (0.53, [1.0, 1.0, 1.0, 1.0])],
        "LINEAR",
    );
    crack.set("Fac", checks.out("Fac"));
    let rp = kit::ramp(nt, &[(0.25, col["grain"]), (0.55, col["tie"]), (0.8, col["tie"])], "LINEAR");
    rp.set("Fac", streak.out("Fac"));
    let dk = nt.node("ShaderNodeMix").prop("data_type", "RGBA").prop("blend_type", "MULTIPLY").set("Factor", 0.85);
    dk.set(6, rp.out("Color"));
    dk.set(7, crack.out("Color"));
    let hmix = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY");
    hmix.set(0, streak.out("Fac"));
    hmix.set(1, crack.out("Color"));
    let bump = nt.node("ShaderNodeBump").set("Strength", 0.35).set("Distance", 0.004);
    bump.set("Height", hmix.out(0));
    let b = kit::principled(nt, o, ins!["Roughness" => 0.86, "Specular IOR Level" => 0.35]);
    b.set("Base Color", dk.out(2));
    b.set("Normal", bump.out("Normal"));
    m.setting("diffuse_color", col["tie"]);
    out.push(("tie", m));
    let iron = |base: &str, role: &str, rough: f64, metal: f64, rust: f64| {
        let m = k.new_mat(base);
        let nt: &Tree = &m;
        let o = nt.get("Material Output");
        let tc = nt.node("ShaderNodeTexCoord");
        let nz = nt.node("ShaderNodeTexNoise").set("Scale", 6.0).set("Detail", 5.0);
        nz.set("Vector", tc.out("Object"));
        let rp = kit::ramp(
            nt,
            &[(0.35, col[role]), (0.75, crate::cafe_colors::mix(col[role], col["rust"], rust))],
            "LINEAR",
        );
        rp.set("Fac", nz.out("Fac"));
        let b = kit::principled(nt, o, ins!["Roughness" => rough, "Metallic" => metal]);
        b.set("Base Color", rp.out("Color"));
        m.setting("diffuse_color", col[role]);
        m
    };
    out.push(("rail", iron("iron", "rail", 0.62, 0.7, 0.35)));
    out.push(("railhead", k.simple_mat("railhead", col["railhead"], ins!["Roughness" => 0.28, "Metallic" => 0.9])));
    out[out.len() - 1].1.setting("diffuse_color", col["railhead"]);
    out.push(("spike", iron("spike", "spike", 0.55, 0.65, 0.25)));
    out.push(("plate", iron("plate", "plate", 0.6, 0.65, 0.4)));
    out
}
