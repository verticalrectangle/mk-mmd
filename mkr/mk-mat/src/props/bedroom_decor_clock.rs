//! The bedside alarm clock of `bedroom_decor` (geometry, materials, card). See `alarm_clock` there for the contract.
use crate::graph::Tree;
use crate::ins;
use crate::kit::{self, Kit};
use crate::material::Mat;

/// Moulded plastic: satin, a clear coat and a very fine texture.
pub fn plastic(k: &Kit, base: &str, colour: [f64; 4], rough: f64, coat: f64, bump: f64) -> Mat {
    let m = k.new_mat(base);
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let tc = nt.node("ShaderNodeTexCoord");
    let nz = nt.node("ShaderNodeTexNoise").set("Scale", 900.0).set("Detail", 2.0).set("Roughness", 0.6);
    nz.set("Vector", tc.out("Object"));
    let bp = nt.node("ShaderNodeBump").set("Strength", bump).set("Distance", 0.0004);
    bp.set("Height", nz.out("Fac"));
    let b = kit::principled(
        nt,
        out,
        ins!["Base Color" => colour, "Roughness" => rough, "Coat Weight" => coat, "Coat Roughness" => 0.15, "Specular IOR Level" => 0.5],
    );
    b.set("Normal", bp.out("Normal"));
    m
}

/// Emissive segment material: emission strength = glow * (off + (on - off) * level), `glow` (and `level`, a 0/1 custom property of the root such as `colon`) read through drivers; `off` is the faint strength of an unlit one.
pub fn led_mat(k: &Kit, base: &str, colour: [f64; 4], dark: [f64; 4], on: f64, off: f64, level: Option<&str>) -> Mat {
    let m = k.new_mat(base);
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let glow = k.param(nt, "glow");
    let shine;
    if let Some(level) = level {
        let lv = k.param(nt, level);
        let ma = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY_ADD").set(1, on - off).set(2, off);
        ma.set(0, lv);
        shine = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY").set(0, ma.out(0)).set(1, glow);
    } else {
        shine = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY").set(1, on).set(0, glow);
    }
    let b = kit::principled(nt, out, ins!["Base Color" => dark, "Roughness" => 0.35, "Emission Color" => colour]);
    b.set("Emission Strength", shine.out(0));
    m
}

/// The adhesive tape that holds a poster (`bedroom_decor`).
pub fn tape_mat(k: &Kit, colour: [f64; 4]) -> Mat {
    let m = k.new_mat("tape");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    kit::principled(nt, out, ins!["Base Color" => colour, "Roughness" => 0.55, "Specular IOR Level" => 0.4, "Alpha" => 0.82]);
    m
}

pub fn glass_mat(k: &Kit, colour: [f64; 4]) -> Mat {
    let m = k.new_mat("glass");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    kit::principled(
        nt,
        out,
        ins!["Base Color" => colour, "Roughness" => 0.04, "Specular IOR Level" => 0.8, "Alpha" => 0.16],
    );
    m
}
