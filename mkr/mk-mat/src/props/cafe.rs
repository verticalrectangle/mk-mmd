//! The cafe table set: bentwood cane chair, terrazzo bistro table, a letter page and a fountain pen. The rest of the cafe (mug, saucer, iPod, vase, earbuds, plants, fairy lights, poster) lives in cafe_mug.py, cafe_ipod.py, cafe_plants.py and cafe_deco.py; helpers in cafe_kit.py. All register themselves with @register when imported.
use std::f64::consts::PI;

use crate::cafe_colors::{TILT, Tilt, mix as blend};
use crate::graph::Tree;
use crate::ins;
use crate::kit::{self, Kit};
use crate::material::Mat;
use crate::tint;

/// Honey-oak bentwood: grain streaks along the tube UV (u = along, v = around, metres), lacquered satin.
pub fn wood_mat(k: &Kit, base: &str, light: [f64; 4], dark: [f64; 4], tone: [f64; 4], lacquer: f64) -> Mat {
    let m = k.new_mat(base);
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let tc = nt.node("ShaderNodeTexCoord");
    let sp = nt.node("ShaderNodeSeparateXYZ");
    sp.set("Vector", tc.out("UV"));
    let mu = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY").set(1, 3.0);
    let mv = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY").set(1, 520.0);
    mu.set(0, sp.out("X"));
    mv.set(0, sp.out("Y"));
    let cb = nt.node("ShaderNodeCombineXYZ");
    cb.set("X", mu.out(0));
    cb.set("Y", mv.out(0));
    let n1 = nt
        .node("ShaderNodeTexNoise")
        .set("Scale", 1.0)
        .set("Detail", 5.0)
        .set("Roughness", 0.62)
        .set("Distortion", 0.35);
    n1.set("Vector", cb.out(0));
    let mu2 = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY").set(1, 0.8);
    mu2.set(0, sp.out("X"));
    let cb2 = nt.node("ShaderNodeCombineXYZ");
    cb2.set("X", mu2.out(0));
    cb2.set("Y", 3.1);
    let n2 = nt.node("ShaderNodeTexNoise").set("Scale", 1.0).set("Detail", 2.0).set("Roughness", 0.5);
    n2.set("Vector", cb2.out(0));
    let r1 = kit::ramp(nt, &[(0.34, light), (0.66, dark)], "LINEAR");
    r1.set("Fac", n1.out("Fac"));
    let tint = nt.node("ShaderNodeMixRGB").prop("blend_type", "MIX").set("Fac", 0.0);
    tint.set("Fac", n2.out("Fac"));
    tint.set("Color1", r1.out("Color"));
    tint.set("Color2", tone);
    let bump = nt.node("ShaderNodeBump").set("Strength", 0.05).set("Distance", 0.002);
    bump.set("Height", n1.out("Fac"));
    let b = kit::principled(
        nt,
        out,
        ins!["Roughness" => 0.42, "Coat Weight" => lacquer, "Coat Roughness" => 0.25, "Specular IOR Level" => 0.5],
    );
    b.set("Base Color", tint.out("Color"));
    b.set("Normal", bump.out("Normal"));
    m
}

/// Woven cane seat (octagon weave) from four wave-band directions, object coordinates (metres).
pub fn cane_mat(k: &Kit) -> Mat {
    let m = k.new_mat("cane");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let tc = nt.node("ShaderNodeTexCoord");
    let mut strands = Vec::new();
    for (_i, (rot, direction)) in [(0.0, "X"), (0.0, "Y"), (PI / 4.0, "X"), (PI / 4.0, "Y")].into_iter().enumerate() {
        let mp = nt.node("ShaderNodeMapping").set("Scale", [1.0, 1.0, 1.0]);
        mp.set("Rotation", [0.0, 0.0, rot]);
        mp.set("Vector", tc.out("Object"));
        let wv = nt
            .node("ShaderNodeTexWave")
            .prop("wave_type", "BANDS")
            .prop("bands_direction", direction)
            .prop("wave_profile", "SIN")
            .set("Scale", 46.0)
            .set("Distortion", 0.8)
            .set("Detail", 1.0)
            .set("Detail Scale", 6.0);
        wv.set("Vector", mp.out(0));
        let sm = nt.node("ShaderNodeMapRange").prop("clamp", true).set("From Min", 0.74).set("From Max", 0.9);
        sm.set("Value", wv.out("Fac"));
        strands.push(sm);
    }
    let mut mx = strands[0].out(0);
    for (_i, s) in strands[1..].iter().enumerate() {
        let mxn = nt.node("ShaderNodeMath").prop("operation", "MAXIMUM");
        mxn.set(0, mx);
        mxn.set(1, s.out(0));
        mx = mxn.out(0);
    }
    let nz = nt.node("ShaderNodeTexNoise").set("Scale", 260.0).set("Detail", 3.0);
    nz.set("Vector", tc.out("Object"));
    let straw = kit::ramp(
        nt,
        &[
            (0.3, k.blend(&[("gold", 0.6), ("surface", 0.4)])),
            (0.7, k.blend_with(&[("gold", 0.65), ("foam", 0.35)], Tilt { k: 1.3, ..TILT })),
        ],
        "LINEAR",
    );
    straw.set("Fac", nz.out("Fac"));
    let mixc = nt.node("ShaderNodeMixRGB").prop("blend_type", "MIX");
    mixc.set("Color1", k.blend_with(&[("gold", 0.7), ("foam", 0.3)], Tilt { k: 0.7, ..TILT }));
    mixc.set("Fac", mx);
    mixc.set("Color2", straw.out("Color"));
    let bump = nt.node("ShaderNodeBump").set("Strength", 0.5).set("Distance", 0.002);
    bump.set("Height", mx);
    let b = kit::principled(nt, out, ins!["Roughness" => 0.55, "Sheen Weight" => 0.3]);
    b.set("Base Color", mixc.out("Color"));
    b.set("Normal", bump.out("Normal"));
    m
}

/// Cream terrazzo: three Voronoi chip layers (large / medium / specks), pastel rose-gold-iris-pine-foam chips.
pub fn terrazzo_mat(k: &Kit) -> Mat {
    let m = k.new_mat("terrazzo");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let tc = nt.node("ShaderNodeTexCoord");
    let nz = nt.node("ShaderNodeTexNoise").set("Scale", 22.0).set("Detail", 4.0).set("Roughness", 0.6);
    nz.set("Vector", tc.out("Object"));
    let base = kit::ramp(
        nt,
        &[(0.3, k.blend(&[("overlay", 1.0)])), (0.72, k.blend(&[("overlay", 0.75), ("gold", 0.25)]))],
        "LINEAR",
    );
    base.set("Fac", nz.out("Fac"));
    let mut cur = base.out("Color");
    let cream = k.blend(&[("base", 1.0)]);
    let mixr = |c, t| blend(c, cream, t);
    let chip_cols = [
        k.blend(&[("rose", 0.9), ("overlay", 0.1)]),
        k.blend_with(&[("gold", 0.9), ("foam", 0.1)], Tilt { k: 1.15, ..TILT }),
        k.blend(&[("iris", 0.9), ("hl_low", 0.1)]),
        k.blend(&[("foam", 0.55), ("pine", 0.45)]),
        k.blend(&[("muted", 0.55), ("overlay", 0.45)]),
        k.blend_with(&[("foam", 0.9), ("base", 0.1)], Tilt { k: 1.25, ..TILT }),
        k.blend(&[("rose", 0.85), ("surface", 0.15)]),
    ]
    .into_iter()
    .map(|c| mixr(c, 0.04))
    .collect::<Vec<_>>();
    let layers = [[300.0, 0.46, 0.1, 0.18], [120.0, 0.54, 0.1, 0.2], [52.0, 0.64, 0.12, 0.22]];
    let _x = -1300.0;
    for (li, [s, thr, m0, m1]) in layers.into_iter().enumerate() {
        let li = li as f64;
        let _y = 200.0 - li * 500.0;
        let off_ = nt
            .node("ShaderNodeVectorMath")
            .prop("operation", "ADD")
            .set(1, [13.7 * li + 3.1, 5.3 * li + 7.7, 9.1 * li + 1.3]);
        off_.set(0, tc.out("Object"));
        let v1 = nt
            .node("ShaderNodeTexVoronoi")
            .prop("feature", "F1")
            .prop("voronoi_dimensions", "3D")
            .set("Scale", s)
            .set("Randomness", 1.0);
        v1.set("Vector", off_.out(0));
        let v2 = nt
            .node("ShaderNodeTexVoronoi")
            .prop("feature", "DISTANCE_TO_EDGE")
            .prop("voronoi_dimensions", "3D")
            .set("Scale", s)
            .set("Randomness", 1.0);
        v2.set("Vector", off_.out(0));
        let sc_ = nt.node("ShaderNodeSeparateColor");
        sc_.set("Color", v1.out("Color"));
        let keep = nt.node("ShaderNodeMath").prop("operation", "GREATER_THAN").set(1, thr);
        keep.set(0, sc_.out("Red"));
        let marg = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY_ADD").set(1, m1).set(2, m0);
        marg.set(0, sc_.out("Blue"));
        let dif = nt.node("ShaderNodeMath").prop("operation", "SUBTRACT");
        dif.set(0, v2.out("Distance"));
        dif.set(1, marg.out(0));
        let sh = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY").prop("use_clamp", true).set(1, 18.0);
        sh.set(0, dif.out(0));
        let msk = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY");
        msk.set(0, keep.out(0));
        msk.set(1, sh.out(0));
        let off = li * 2.0;
        let n = chip_cols.len();
        let cols = (0..n).map(|k| chip_cols[(k + off as usize) % n]);
        let pal =
            kit::ramp(nt, &cols.enumerate().map(|(i, c)| (i as f64 / n as f64, c)).collect::<Vec<_>>(), "CONSTANT");
        pal.set("Fac", sc_.out("Green"));
        let mx = nt.node("ShaderNodeMixRGB").prop("blend_type", "MIX");
        mx.set("Fac", msk.out(0));
        mx.set("Color1", cur);
        mx.set("Color2", pal.out("Color"));
        cur = mx.out("Color");
    }
    let nb = nt.node("ShaderNodeTexNoise").set("Scale", 420.0).set("Detail", 2.0);
    nb.set("Vector", tc.out("Object"));
    let bump = nt.node("ShaderNodeBump").set("Strength", 0.05).set("Distance", 0.0006);
    bump.set("Height", nb.out("Fac"));
    let b = kit::principled(
        nt,
        out,
        ins!["Roughness" => 0.4, "Coat Weight" => 0.06, "Coat Roughness" => 0.3, "Specular IOR Level" => 0.4],
    );
    b.set("Base Color", cur);
    b.set("Normal", bump.out("Normal"));
    m
}

/// Satin enamel paint with a hint of hand-applied variation.
pub fn paint_mat(k: &Kit, base_name: &str, color: [f64; 4], rough: f64, coat: f64) -> Mat {
    let m = k.new_mat(base_name);
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let tc = nt.node("ShaderNodeTexCoord");
    let nz = nt.node("ShaderNodeTexNoise").set("Scale", 18.0).set("Detail", 3.0);
    nz.set("Vector", tc.out("Object"));
    let r = kit::ramp(
        nt,
        &[(0.35, tint(color, |c: f64| c * 0.96)), (0.65, tint(color, |c: f64| f64::min(c * 1.05, 1.0)))],
        "LINEAR",
    );
    r.set("Fac", nz.out("Fac"));
    let b = kit::principled(nt, out, ins!["Roughness" => rough, "Coat Weight" => coat, "Coat Roughness" => 0.2]);
    b.set("Base Color", r.out("Color"));
    m
}

pub fn paper_mat(k: &Kit) -> Mat {
    let m = k.new_mat("paper");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let tc = nt.node("ShaderNodeTexCoord");
    let nz = nt.node("ShaderNodeTexNoise").set("Scale", 260.0).set("Detail", 6.0).set("Roughness", 0.7);
    nz.set("Vector", tc.out("Object"));
    let nz2 = nt.node("ShaderNodeTexNoise").set("Scale", 14.0).set("Detail", 2.0);
    nz2.set("Vector", tc.out("Object"));
    let base = kit::ramp(
        nt,
        &[(0.3, k.blend(&[("surface", 0.8), ("gold", 0.2)])), (0.7, k.blend(&[("surface", 0.7), ("gold", 0.3)]))],
        "LINEAR",
    );
    base.set("Fac", nz2.out("Fac"));
    let sp = nt.node("ShaderNodeSeparateXYZ");
    sp.set("Vector", tc.out("UV"));
    let ex = nt.node("ShaderNodeMath").prop("operation", "SUBTRACT").set(1, 0.5);
    ex.set(0, sp.out("X"));
    let ey = nt.node("ShaderNodeMath").prop("operation", "SUBTRACT").set(1, 0.5);
    ey.set(0, sp.out("Y"));
    let ax = nt.node("ShaderNodeMath").prop("operation", "ABSOLUTE");
    ax.set(0, ex.out(0));
    let ay = nt.node("ShaderNodeMath").prop("operation", "ABSOLUTE");
    ay.set(0, ey.out(0));
    let mxe = nt.node("ShaderNodeMath").prop("operation", "MAXIMUM");
    mxe.set(0, ax.out(0));
    mxe.set(1, ay.out(0));
    let edge = nt
        .node("ShaderNodeMapRange")
        .prop("clamp", true)
        .set("From Min", 0.4)
        .set("From Max", 0.5)
        .set("To Min", 0.0)
        .set("To Max", 0.35);
    edge.set("Value", mxe.out(0));
    let tone = nt
        .node("ShaderNodeMixRGB")
        .prop("blend_type", "MIX")
        .named("PaperTone")
        .label("paper colour (feeds Base Color; ink hooks in here)");
    tone.set("Fac", edge.out(0));
    tone.set("Color1", base.out("Color"));
    tone.set("Color2", k.blend_with(&[("gold", 0.4), ("base", 0.3), ("foam", 0.3)], Tilt { k: 1.3, ..TILT }));
    let bump = nt.node("ShaderNodeBump").set("Strength", 0.08).set("Distance", 0.0004);
    bump.set("Height", nz.out("Fac"));
    let b = kit::principled(
        nt,
        out,
        ins!["Roughness" => 0.82, "Sheen Weight" => 0.15, "Sheen Roughness" => 0.5, "Subsurface Weight" => 0.06, "Specular IOR Level" => 0.35],
    );
    b.set("Subsurface Radius", [0.004, 0.003, 0.002]);
    b.set("Subsurface Scale", 0.2);
    b.named("PaperBSDF");
    b.set("Base Color", tone.out("Color"));
    b.set("Normal", bump.out("Normal"));
    m
}

pub fn gold_mat(k: &Kit, base: &str, rough: f64) -> Mat {
    let colour = k.blend_with(&[("gold", 0.85), ("foam", 0.15)], Tilt { k: 1.25, ..TILT });
    k.simple_mat(base, colour, ins!["Roughness" => rough, "Metallic" => 1.0, "Specular IOR Level" => 0.6])
}
