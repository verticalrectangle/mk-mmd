//! The idol fan penlight (`card = "library:penlight"`): `<name>_body` (the handle with its ribbed grip, the button, the collar and the strap ring) and `<name>_tube` (the glowing tube) under the root, standing along +Z on the end of its handle, the button toward -Y. A hand holds it by the card's `use.grip` `hold` (a gag move's fist), or `attach` puts it in one.
use crate::graph::{Out, Tree};
use crate::kit::Kit;
use crate::material::Mat;

const COLLAR: [f64; 3] = [0.104, 0.112, 0.0168];
const LENGTH: f64 = 0.265;
const FROST: [f64; 4] = [0.8, 0.8, 0.8, 1.0];

/// The tube's material: the colour `colors[round(color) mod n]` (RGB nodes chosen by Compare and Mix) glowing at strength * glow, brighter where the tube faces the eye and toward its base.
pub fn light(k: &Kit, _name: &str, colors: &[[f64; 4]], strength: f64) -> Mat {
    let m = k.new_mat("tube");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let pick = nt.math("FLOORED_MODULO", nt.math1("ROUND", k.param(nt, "color")), colors.len() as f64);
    let mut col: Option<Out> = None;
    for (i, &c) in colors.iter().enumerate() {
        let rgb = nt.node("ShaderNodeRGB");
        rgb.named(&format!("mk_color{i}"));
        rgb.label(&format!("mk_color{i}"));
        rgb.set_out(0, c);
        let Some(before) = col else {
            col = Some(rgb.out(0));
            continue;
        };
        let mix = nt.node("ShaderNodeMix");
        mix.prop("data_type", "RGBA");
        mix.prop("blend_type", "MIX");
        mix.set(0, nt.math3("COMPARE", pick, i as f64, 0.25));
        mix.set(6, before);
        mix.set(7, rgb.out(0));
        col = Some(mix.out(2));
    }
    let facing = nt.node("ShaderNodeLayerWeight");
    facing.set("Blend", 0.5);
    let core = nt.math3("MULTIPLY_ADD", facing.out("Facing"), -0.45, 1.0);
    let coord = nt.node("ShaderNodeTexCoord");
    let xyz = nt.node("ShaderNodeSeparateXYZ");
    xyz.set(0, coord.out("Object"));
    let base = nt.node("ShaderNodeMapRange");
    base.set("Value", xyz.out("Z"));
    base.set("From Min", COLLAR[1]);
    base.set("From Max", LENGTH);
    base.set("To Min", 1.0);
    base.set("To Max", 0.78);
    let glow = k.param(nt, "glow");
    let level = nt.math("MULTIPLY", nt.math("MULTIPLY", core, base.out("Result")), nt.math("MULTIPLY", glow, strength));
    let tint = nt.node("ShaderNodeMix");
    tint.prop("data_type", "RGBA");
    tint.prop("blend_type", "MIX");
    tint.prop("clamp_factor", true);
    tint.set(0, glow);
    tint.set(6, FROST);
    tint.set(7, col);
    let b = nt.node("ShaderNodeBsdfPrincipled");
    b.set("Roughness", 0.3);
    b.set("Coat Weight", 0.5);
    b.set("Base Color", tint.out(2));
    b.set("Emission Color", col);
    b.set("Emission Strength", level);
    out.set("Surface", b.out(0));
    m.setting("diffuse_color", colors[0]);
    m
}
