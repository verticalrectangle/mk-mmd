//! The parts both butterfly props share (a helper module: it registers no builder): a style's pattern atlas as a packed image, the materials of a style in a colourway (wing, body, eye), and the part meshes at unit span with their materials and the wings' `mk_dorsal` attribute (butterfly: the frame, the outlines and the meshes; butterfly_pattern.py: the patterns).
use crate::graph::{In, Out, Tree};
use crate::kit::Cols;
use crate::material::Mat;
use crate::rgba;

/// A material with only its output node.
pub fn mat(name: &str) -> Mat {
    let m = Mat::new(name);
    m.node("ShaderNodeOutputMaterial");
    m
}

/// A Math node `op` on a, b (and c for the three-operand ones), each a socket or a number.
pub fn math<'t>(nt: &'t Tree, op: &'static str, a: impl Into<In>, b: impl Into<In>, c: Option<f64>) -> Out {
    let a = a.into();
    let b = b.into();
    let n = nt.node("ShaderNodeMath");
    n.prop("operation", op);
    for (i, v) in [In::from(a), In::from(b), In::from(c)].into_iter().enumerate() {
        n.set(i, v);
    }
    n.out(0)
}

/// Linear mix of two colours (sockets or tuples) by `fac` (a socket or a number).
pub fn mix<'t>(nt: &'t Tree, fac: Out, a: impl Into<In>, b: [f64; 3]) -> Out {
    let a = a.into();
    let n = nt.node("ShaderNodeMix");
    n.prop("data_type", "RGBA");
    n.prop("blend_type", "MIX");
    n.set(0, fac).set(6, a).set(7, b);
    n.out(2)
}

/// The wing's material: the atlas' masks over the ground in the roles' colours (`col`: role -> linear RGB), glowing `glow` of its own colour (an undersides' ambient light: a wing in a lit scene is never black).
pub fn wing_material(name: &str, _style: &str, col: &Cols<3>, sheen: f64, image: &str, glow: f64) -> Mat {
    let m = mat(name);
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let uv = nt.node("ShaderNodeUVMap");
    uv.prop("uv_map", "UVMap");
    let sep = nt.node("ShaderNodeSeparateXYZ");
    sep.set(0, uv.out(0));
    let att = nt.node("ShaderNodeAttribute");
    att.prop("attribute_type", "GEOMETRY");
    att.prop("attribute_name", "mk_dorsal");
    let side = math(nt, "GREATER_THAN", att.out("Fac"), 0.5, None);
    let mut v = math(nt, "ADD", math(nt, "MULTIPLY", side, 0.5, None), sep.out(1), None);
    v = math(nt, "SUBTRACT", v, 0.5, None);
    let comb = nt.node("ShaderNodeCombineXYZ");
    comb.set(0, sep.out(0));
    comb.set(1, v);
    let tex = nt.node("ShaderNodeTexImage");
    tex.image(image);
    tex.prop("interpolation", "Linear");
    tex.prop("extension", "EXTEND");
    tex.set(0, comb.out(0));
    let rgb = nt.node("ShaderNodeSeparateColor");
    rgb.set(0, tex.out("Color"));
    let ink = rgb.out(0);
    let spot = rgb.out(1);
    let accent = rgb.out(2);
    let sheen_mask = tex.out("Alpha");
    let ground = mix(nt, side, col["under"], col["ground"]);
    let mut free =
        math(nt, "MULTIPLY", math(nt, "SUBTRACT", 1.0, ink, None), math(nt, "SUBTRACT", 1.0, spot, None), None);
    free = math(nt, "MULTIPLY", free, math(nt, "SUBTRACT", 1.0, accent, None), None);
    let glint = math(nt, "MULTIPLY", math(nt, "MULTIPLY", sheen_mask, free, None), f64::min(sheen, 1.0), None);
    let lw = nt.node("ShaderNodeLayerWeight");
    lw.set("Blend", 0.35);
    let mut turn = math(nt, "MULTIPLY", sheen_mask, f64::min(sheen, 1.0), None);
    turn = math(nt, "MULTIPLY", turn, math(nt, "MULTIPLY_ADD", lw.out("Facing"), 0.6, Some(0.15)), None);
    let mut c = mix(nt, turn, ground, col["sheen"]);
    c = mix(nt, accent, c, col["accent"]);
    c = mix(nt, ink, c, col["ink"]);
    c = mix(nt, spot, c, col["spot"]);
    let b = nt.node("ShaderNodeBsdfPrincipled");
    b.set("Base Color", c);
    b.set("Roughness", math(nt, "MULTIPLY_ADD", glint, -0.3, Some(0.66)));
    b.set("Specular IOR Level", math(nt, "MULTIPLY_ADD", glint, 0.45, Some(0.12)));
    b.set("Sheen Weight", math(nt, "MULTIPLY_ADD", glint, 0.8, Some(0.06)));
    b.set("Sheen Roughness", 0.35);
    b.set("Sheen Tint", mix(nt, glint, c, col["sheen"]));
    b.set("Specular Tint", mix(nt, glint, [1.0, 1.0, 1.0], col["sheen"]));
    b.set("Emission Color", c);
    b.set("Emission Strength", glow);
    let tr = nt.node("ShaderNodeBsdfTranslucent");
    tr.set("Color", c);
    let mix = nt.node("ShaderNodeMixShader");
    mix.set(0, 0.12);
    mix.set(1, b.out(0));
    mix.set(2, tr.out(0));
    out.set("Surface", mix.out(0));
    m.setting("diffuse_color", rgba(col["ground"], 1.0));
    m
}

/// The body: velvety, its fur catching the light at a glancing view; a monarch's dotted with white.
pub fn body_material(name: &str, style: &str, col: &Cols<3>, glow: f64) -> Mat {
    let m = mat(name);
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let b = nt.node("ShaderNodeBsdfPrincipled");
    let base = col["body"];
    if style == "monarch" {
        let tc = nt.node("ShaderNodeTexCoord");
        let vor = nt.node("ShaderNodeTexVoronoi");
        vor.prop("feature", "F1");
        vor.set("Scale", 45.0);
        vor.set("Vector", tc.out("Object"));
        let dots = math(nt, "LESS_THAN", vor.out("Distance"), 0.15, None);
        let sepz = nt.node("ShaderNodeSeparateXYZ");
        sepz.set(0, tc.out("Object"));
        let up = math(nt, "GREATER_THAN", sepz.out(2), -0.006, None);
        b.set("Base Color", mix(nt, math(nt, "MULTIPLY", dots, up, None), base, col["spot"]));
    } else {
        b.set("Base Color", rgba(base, 1.0));
    }
    b.set("Roughness", 0.6);
    b.set("Sheen Weight", 0.8);
    b.set("Sheen Roughness", 0.5);
    b.set("Sheen Tint", {
        let spot = col["spot"];
        rgba(std::array::from_fn(|i| 0.5 * base[i] + 0.5 * spot[i]), 1.0)
    });
    b.set("Emission Color", rgba(base, 1.0));
    b.set("Emission Strength", 0.5 * glow);
    out.set("Surface", b.out(0));
    m.setting("diffuse_color", rgba(base, 1.0));
    m
}

pub fn eye_material(name: &str, col: &Cols<3>) -> Mat {
    let m = mat(name);
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let b = nt.node("ShaderNodeBsdfPrincipled");
    b.set("Base Color", rgba(col["eye"].map(|c| 0.45 * c), 1.0));
    b.set("Roughness", 0.3);
    b.set("Coat Weight", 1.0);
    b.set("Coat Roughness", 0.04);
    out.set("Surface", b.out(0));
    m.setting("diffuse_color", rgba(col["eye"], 1.0));
    m
}
