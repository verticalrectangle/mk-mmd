//! Wall decor of the cafe: `cafe_fairy_lights` (two runs of string lights) and `cafe_poster` (a paper print taped to the back wall). Both are built to the set's reference layout: the wall planes and the anchors below are in the world-aligned cafe frame, the frame the room set uses as well.
use crate::graph::Tree;
use crate::ins;
use crate::kit::{self, Kit};
use crate::material::Mat;

const BULB_WARM: &[(&str, f64)] = &[("gold", 0.85), ("surface", 0.15), ("k", 1.25)];
const BULB_PALE: &[(&str, f64)] = &[("base", 0.5), ("gold", 0.5), ("k", 1.3)];
const BULB_RIM: &[(&str, f64)] = &[("gold", 0.75), ("love", 0.25), ("k", 1.3)];
const BULB_BASE: &[(&str, f64)] = &[("gold", 0.7), ("surface", 0.3), ("k", 1.3)];
const CREAM: &[(&str, f64)] = &[("base", 0.95), ("gold", 0.05)];
const PAPER_TINT: [f64; 4] = [1.0, 0.975, 0.935, 1.0];
const GRAIN_DARK: [f64; 4] = [0.955, 0.95, 0.94, 1.0];
const GRAIN_LIGHT: [f64; 4] = [1.0, 1.0, 1.0, 1.0];
const TAPE_GRAIN_DARK: [f64; 4] = [0.94, 0.94, 0.94, 1.0];

/// Warm emissive glass: white-hot core, amber rim (facing falloff). Per-bulb variation comes from the corner colour attribute 'bulb_var' (R = warm..pale tint, G = brightness, core strength 6 .. 9.5). Every bulb is scaled by the root's `bulb_gain`.
pub fn bulb_mat(k: &Kit) -> Mat {
    let m = k.new_mat("bulb");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let vc = nt.node("ShaderNodeVertexColor").prop("layer_name", "bulb_var");
    let sp = nt.node("ShaderNodeSeparateColor");
    sp.set("Color", vc.out("Color"));
    let tint = nt.node("ShaderNodeMixRGB").set("Color1", k.blend_row(BULB_WARM)).set("Color2", k.blend_row(BULB_PALE));
    tint.set("Fac", sp.out("Red"));
    let geo = nt.node("ShaderNodeNewGeometry");
    let dt = nt.node("ShaderNodeVectorMath").prop("operation", "DOT_PRODUCT");
    dt.set(0, geo.out("Normal"));
    dt.set(1, geo.out("Incoming"));
    let mx = nt.node("ShaderNodeMath").prop("operation", "MAXIMUM").set(1, 0.0);
    mx.set(0, dt.out("Value"));
    let fc = nt.node("ShaderNodeMath").prop("operation", "POWER").set(1, 0.8);
    fc.set(0, mx.out(0));
    let rim = nt.node("ShaderNodeMixRGB").set("Color1", k.blend_row(BULB_RIM));
    rim.set("Fac", fc.out(0));
    rim.set("Color2", tint.out("Color"));
    let fall = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY_ADD").set(1, 0.75).set(2, 0.25);
    fall.set(0, fc.out(0));
    let st = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY_ADD").set(1, 3.5).set(2, 6.0);
    st.set(0, sp.out("Green"));
    let gain = k.param(nt, "bulb_gain");
    let m1 = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY");
    m1.set(0, st.out(0));
    m1.set(1, gain);
    let m2 = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY");
    m2.set(0, m1.out(0));
    m2.set(1, fall.out(0));
    let b = kit::principled(
        nt,
        out,
        ins!["Base Color" => k.blend_row(BULB_BASE), "Roughness" => 0.25, "Emission Strength" => 8.0, "Emission Color" => k.blend_row(BULB_BASE), "Specular IOR Level" => 0.5],
    );
    b.set("Emission Color", rim.out("Color"));
    b.set("Emission Strength", m2.out(0));
    m
}

/// Paper: the print (an RGBA image composited over a warm paper white) with a faint warm tint, paper-fibre grain and bump. `image` is a file path or None for plain paper.
pub fn paper_mat(k: &Kit, image: Option<&str>) -> Mat {
    let m = k.new_mat("paper");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let paper = k.blend_row(CREAM);
    let uv = nt.node("ShaderNodeTexCoord");
    let tint = nt.node("ShaderNodeMixRGB").prop("blend_type", "MULTIPLY").set("Fac", 1.0).set("Color2", PAPER_TINT);
    if let Some(image) = image {
        let pr = nt.node("ShaderNodeMixRGB").set("Fac", 1.0).set("Color1", paper);
        let tx = nt.node("ShaderNodeTexImage").image(image).prop("interpolation", "Linear").prop("extension", "CLIP");
        tx.set("Vector", uv.out("UV"));
        pr.set("Color2", tx.out("Color"));
        pr.set("Fac", tx.out("Alpha"));
        tint.set("Color1", pr.out("Color"));
    } else {
        tint.set("Color1", paper);
    }
    let mp = nt.node("ShaderNodeMapping").set("Scale", [300.0, 400.0, 1.0]);
    mp.set("Vector", uv.out("UV"));
    let nz = nt.node("ShaderNodeTexNoise").set("Scale", 1.3).set("Detail", 7.0).set("Roughness", 0.65);
    nz.set("Vector", mp.out("Vector"));
    let gr = kit::ramp(nt, &[(0.3, GRAIN_DARK), (0.7, GRAIN_LIGHT)], "LINEAR");
    gr.set("Fac", nz.out("Fac"));
    let fib = nt.node("ShaderNodeMixRGB").prop("blend_type", "MULTIPLY").set("Fac", 1.0);
    fib.set("Color1", tint.out("Color"));
    fib.set("Color2", gr.out("Color"));
    let bp = nt.node("ShaderNodeBump").set("Strength", 0.15).set("Distance", 0.0004);
    bp.set("Height", nz.out("Fac"));
    let b = kit::principled(
        nt,
        out,
        ins!["Roughness" => 0.75, "Specular IOR Level" => 0.3, "Sheen Weight" => 0.1, "Sheen Roughness" => 0.6],
    );
    b.set("Base Color", fib.out("Color"));
    b.set("Normal", bp.out("Normal"));
    m
}

/// Translucent patterned paper tape. The pattern mask (1 = pattern colour) comes from the strip UV, which is in metres: u across the 15 mm width, v along the 45 mm length. kinds: stripe (diagonal), dots (diamond lattice), check.
pub fn tape_mat(
    k: &Kit,
    base: &str,
    ground: &[(&str, f64)],
    pattern: &[(&str, f64)],
    kind: &'static str,
    a_base: f64,
    a_alt: f64,
) -> Mat {
    let m = k.new_mat(base);
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    m.setting("surface_render_method", "BLENDED");
    m.setting("show_transparent_back", false);
    let uv = nt.node("ShaderNodeUVMap");
    let sep = nt.node("ShaderNodeSeparateXYZ");
    sep.set("Vector", uv.out("UV"));
    let mask;
    if kind == "stripe" {
        let sm = nt.node("ShaderNodeMath").prop("operation", "ADD");
        sm.set(0, sep.out("X"));
        sm.set(1, sep.out("Y"));
        let sc = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY").set(1, 170.0);
        sc.set(0, sm.out(0));
        let fr = nt.node("ShaderNodeMath").prop("operation", "FRACT");
        fr.set(0, sc.out(0));
        let rp = kit::ramp(
            nt,
            &[
                (0.0, [0.0, 0.0, 0.0, 1.0]),
                (0.6, [0.0, 0.0, 0.0, 1.0]),
                (0.66, [1.0, 1.0, 1.0, 1.0]),
                (0.97, [1.0, 1.0, 1.0, 1.0]),
                (1.0, [0.0, 0.0, 0.0, 1.0]),
            ],
            "LINEAR",
        );
        rp.set("Fac", fr.out(0));
        mask = rp.out("Color");
    } else {
        if kind == "dots" {
            let mp = nt
                .node("ShaderNodeMapping")
                .set("Rotation", [0.0, 0.0, 45f64.to_radians()])
                .set("Scale", [1.0, 1.0, 1.0]);
            mp.set("Vector", uv.out("UV"));
            let vo = nt
                .node("ShaderNodeTexVoronoi")
                .prop("voronoi_dimensions", "2D")
                .prop("feature", "F1")
                .set("Scale", 250.0)
                .set("Randomness", 0.0);
            vo.set("Vector", mp.out("Vector"));
            let rp = kit::ramp(
                nt,
                &[(0.0, [1.0, 1.0, 1.0, 1.0]), (0.25, [1.0, 1.0, 1.0, 1.0]), (0.31, [0.0, 0.0, 0.0, 1.0])],
                "LINEAR",
            );
            rp.set("Fac", vo.out("Distance"));
            mask = rp.out("Color");
        } else {
            let ck = nt.node("ShaderNodeTexChecker").set("Scale", 330.0);
            ck.set("Vector", uv.out("UV"));
            mask = ck.out("Fac");
        }
    }
    let col = nt.node("ShaderNodeMixRGB").set("Color1", k.blend_row(ground)).set("Color2", k.blend_row(pattern));
    col.set("Fac", mask);
    let al = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY_ADD").set(1, a_alt - a_base).set(2, a_base);
    al.set(0, mask);
    let mp2 = nt.node("ShaderNodeMapping").set("Scale", [1000.0, 1000.0, 1.0]);
    mp2.set("Vector", uv.out("UV"));
    let nz = nt.node("ShaderNodeTexNoise").set("Scale", 1.0).set("Detail", 6.0).set("Roughness", 0.7);
    nz.set("Vector", mp2.out("Vector"));
    let gr = kit::ramp(nt, &[(0.3, TAPE_GRAIN_DARK), (0.7, GRAIN_LIGHT)], "LINEAR");
    gr.set("Fac", nz.out("Fac"));
    let fib = nt.node("ShaderNodeMixRGB").prop("blend_type", "MULTIPLY").set("Fac", 1.0);
    fib.set("Color1", col.out("Color"));
    fib.set("Color2", gr.out("Color"));
    let bp = nt.node("ShaderNodeBump").set("Strength", 0.12).set("Distance", 0.0002);
    bp.set("Height", nz.out("Fac"));
    let b = kit::principled(nt, out, ins!["Roughness" => 0.65, "Specular IOR Level" => 0.35]);
    b.set("Base Color", fib.out("Color"));
    b.set("Alpha", al.out(0));
    b.set("Normal", bp.out("Normal"));
    m
}

pub fn brass_mat(k: &Kit) -> Mat {
    k.simple_mat("brass", k.slot("gold"), ins!["Roughness" => 0.35, "Metallic" => 0.6])
}

pub fn wire_mat(k: &Kit) -> Mat {
    k.simple_mat(
        "wire",
        k.blend_row(&[("foam", 0.5), ("base", 0.3), ("gold", 0.2), ("k", 1.3)]),
        ins!["Roughness" => 0.5, "Specular IOR Level" => 0.5],
    )
}
