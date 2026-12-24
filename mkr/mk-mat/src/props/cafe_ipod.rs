//! Table-top props of the rainy cafe: an iPod classic, a ceramic bud vase with a silver-dollar eucalyptus sprig, and a pair of white wired earbuds whose cord runs from the table's near edge into the iPod's headphone socket.
use crate::graph::{In, Node, Tree};
use crate::ins;
use crate::kit::{self, Cols, Kit};
use crate::material::Mat;

const IPOD_T: f64 = 0.0105;
const VASE_H: f64 = 0.085;
const AOV: &str = "earbud";

/// MixRGB helper: fac/a/b may be a socket or a constant (float / rgba).
pub fn mix<'t>(nt: &'t Tree, fac: impl Into<In>, a: impl Into<In>, b: impl Into<In>) -> Node<'t> {
    let fac = fac.into();
    let a = a.into();
    let b = b.into();
    let n = nt.node("ShaderNodeMixRGB");
    for (key, v) in [("Fac", fac), ("Color1", a), ("Color2", b)].into_iter() {
        n.set(key, v);
    }
    n
}

/// Map Range (clamped) helper; returns the node (output 'Result').
pub fn mr<'t>(nt: &'t Tree, src: impl Into<In>, a: f64, b: f64, c: f64, d: f64, smooth: bool) -> Node<'t> {
    let n = nt.node("ShaderNodeMapRange").set("From Min", a).set("From Max", b).set("To Min", c).set("To Max", d);
    n.prop("clamp", true);
    n.prop("interpolation_type", if smooth { "SMOOTHSTEP" } else { "LINEAR" });
    n.set("Value", src);
    n
}

pub fn ipod_materials(k: &Kit, c: &Cols<4>) -> Vec<Mat> {
    let mut mats = Vec::new();
    let off = [0.0, 0.0, -IPOD_T / 2.0];
    let m = k.new_mat("acrylic");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let mut tc = nt.node("ShaderNodeTexCoord");
    let mut mp = nt.node("ShaderNodeMapping").set("Location", off);
    mp.set("Vector", tc.out("Object"));
    let mut nz = nt.node("ShaderNodeTexNoise").set("Scale", 420.0).set("Detail", 5.0).set("Roughness", 0.65);
    nz.set("Vector", mp.out("Vector"));
    let mut rm = mr(nt, nz.out("Fac"), 0.35, 0.72, 0.035, 0.14, false);
    let bump = nt.node("ShaderNodeBump").set("Strength", 0.02).set("Distance", 0.0004);
    bump.set("Height", nz.out("Fac"));
    let mut b = kit::principled(
        nt,
        out,
        ins!["Base Color" => c["acrylic"], "Roughness" => 0.08, "Specular IOR Level" => 0.5, "Coat Weight" => 0.55, "Coat Roughness" => 0.03, "Sheen Weight" => 0.12],
    );
    b.set("Roughness", rm.out("Result"));
    b.set("Normal", bump.out("Normal"));
    mats.push(m);
    let m = k.new_mat("chrome");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    tc = nt.node("ShaderNodeTexCoord");
    mp = nt.node("ShaderNodeMapping").set("Scale", [1.0, 1.0, 1.0]).set("Location", off);
    mp.set("Vector", tc.out("Object"));
    nz = nt.node("ShaderNodeTexNoise").set("Scale", 700.0).set("Detail", 6.0).set("Roughness", 0.7);
    nz.set("Vector", mp.out("Vector"));
    rm = mr(nt, nz.out("Fac"), 0.3, 0.7, 0.16, 0.25, false);
    b = kit::principled(
        nt,
        out,
        ins!["Base Color" => c["chrome"], "Metallic" => 0.82, "Roughness" => 0.2, "Specular IOR Level" => 0.6],
    );
    b.set("Roughness", rm.out("Result"));
    mats.push(m);
    let m = k.new_mat("screen");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let mut at = nt.node("ShaderNodeAttribute").prop("attribute_type", "GEOMETRY").prop("attribute_name", "ipcol");
    b = kit::principled(
        nt,
        out,
        ins!["Roughness" => 0.2, "Specular IOR Level" => 0.5, "Coat Weight" => 1.0, "Coat Roughness" => 0.02, "Coat IOR" => 1.45, "Emission Strength" => 0.42],
    );
    b.set("Base Color", at.out("Color"));
    b.set("Emission Color", at.out("Color"));
    mats.push(m);
    let m = k.new_mat("wheel");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    at = nt.node("ShaderNodeAttribute").prop("attribute_type", "GEOMETRY").prop("attribute_name", "ipcol");
    b = kit::principled(
        nt,
        out,
        ins!["Roughness" => 0.36, "Specular IOR Level" => 0.45, "Coat Weight" => 0.25, "Coat Roughness" => 0.2, "Sheen Weight" => 0.2],
    );
    b.set("Base Color", at.out("Color"));
    mats.push(m);
    mats.push(k.simple_mat("slot", c["slot"], ins!["Roughness" => 0.55, "Specular IOR Level" => 0.3, "Emission Color" => c["slot"], "Emission Strength" => 0.12]));
    mats
}

/// Satin iris/lavender glaze, pooled bead above a wavy unglazed foot, tiny speckles, throwing rings (bump).
pub fn glaze_mat(k: &Kit, c: &Cols<4>) -> Mat {
    let m = k.new_mat("glaze");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let tc = nt.node("ShaderNodeTexCoord");
    let sep = nt.node("ShaderNodeSeparateXYZ");
    sep.set("Vector", tc.out("Object"));
    let z = sep.out("Z");
    let nz_a = nt.node("ShaderNodeTexNoise").set("Scale", 90.0).set("Detail", 3.0).set("Roughness", 0.55);
    nz_a.set("Vector", tc.out("Object"));
    let sub = nt.node("ShaderNodeMath").prop("operation", "SUBTRACT");
    sub.set(1, 0.5);
    sub.set(0, nz_a.out("Fac"));
    let mul = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY");
    mul.set(1, 0.0018);
    mul.set(0, sub.out(0));
    let edge = nt.node("ShaderNodeMath").prop("operation", "ADD");
    edge.set(0, z);
    edge.set(1, mul.out(0));
    let foot = mr(nt, edge.out(0), 0.007, 0.0076, 1.0, 0.0, true);
    let b_up = mr(nt, edge.out(0), 0.0072, 0.0086, 0.0, 1.0, true);
    let b_dn = mr(nt, edge.out(0), 0.0086, 0.013, 1.0, 0.0, true);
    let bead = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY");
    bead.set(0, b_up.out(0));
    bead.set(1, b_dn.out(0));
    let nz_b = nt.node("ShaderNodeTexNoise").set("Scale", 7.0).set("Detail", 2.0).set("Roughness", 0.5);
    nz_b.set("Vector", tc.out("Object"));
    let tz = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY");
    tz.set(1, 1.0 / VASE_H);
    tz.set(0, z);
    let f0 = mr(nt, nz_b.out("Fac"), 0.25, 0.75, -0.25, 0.25, false);
    let f1 = mr(nt, tz.out(0), 0.0, 1.0, -0.2, 0.35, false);
    let fs = nt.node("ShaderNodeMath").prop("operation", "ADD").prop("use_clamp", true);
    fs.set(1, 0.55);
    fs.set(0, f0.out("Result"));
    let fs2 = nt.node("ShaderNodeMath").prop("operation", "ADD").prop("use_clamp", true);
    fs2.set(0, fs.out(0));
    fs2.set(1, f1.out("Result"));
    let gl = mix(nt, fs2.out(0), c["g_mid"], c["g_light"]);
    let gl2 = mix(nt, bead.out(0), gl.out("Color"), c["g_pool"]);
    let vo1 = nt.node("ShaderNodeTexVoronoi").set("Scale", 300.0).set("Randomness", 1.0);
    vo1.set("Vector", tc.out("Object"));
    let s1c = nt.node("ShaderNodeSeparateColor");
    s1c.set("Color", vo1.out("Color"));
    let s1d = mr(nt, vo1.out("Distance"), 0.1, 0.17, 1.0, 0.0, true);
    let s1r = mr(nt, s1c.out("Red"), 0.7, 0.72, 0.0, 1.0, false);
    let s1 = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY");
    s1.set(0, s1d.out("Result"));
    s1.set(1, s1r.out("Result"));
    let s1m = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY");
    s1m.set(1, 0.75);
    s1m.set(0, s1.out(0));
    let gl3 = mix(nt, s1m.out(0), gl2.out("Color"), c["g_dark"]);
    let vo2 = nt
        .node("ShaderNodeTexVoronoi")
        .prop("voronoi_dimensions", "4D")
        .set("Scale", 650.0)
        .set("Randomness", 1.0)
        .set("W", 3.0);
    vo2.set("Vector", tc.out("Object"));
    let s2c = nt.node("ShaderNodeSeparateColor");
    s2c.set("Color", vo2.out("Color"));
    let s2d = mr(nt, vo2.out("Distance"), 0.07, 0.14, 1.0, 0.0, true);
    let s2r = mr(nt, s2c.out("Red"), 0.8, 0.82, 0.0, 0.6, false);
    let s2 = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY");
    s2.set(0, s2d.out("Result"));
    s2.set(1, s2r.out("Result"));
    let gl4 = mix(nt, s2.out(0), gl3.out("Color"), c["g_pale"]);
    let rim = mr(nt, z, VASE_H - 0.003, VASE_H - 0.0004, 0.0, 0.45, true);
    let gl5 = mix(nt, rim.out("Result"), gl4.out("Color"), c["g_rim"]);
    let clay = nt.node("ShaderNodeTexNoise").set("Scale", 600.0).set("Detail", 4.0).set("Roughness", 0.6);
    clay.set("Vector", tc.out("Object"));
    let clay_c = mix(nt, clay.out("Fac"), c["clay0"], c["clay1"]);
    clay_c.set("Fac", clay.out("Fac"));
    let base = mix(nt, foot.out("Result"), gl5.out("Color"), clay_c.out("Color"));
    let rg = mr(nt, nz_b.out("Fac"), 0.3, 0.7, 0.27, 0.36, false);
    let rough = nt.node("ShaderNodeMix").prop("data_type", "FLOAT");
    rough.set("Factor", foot.out("Result"));
    rough.set(2, rg.out("Result"));
    rough.set(3, 0.85);
    let nzl = nt.node("ShaderNodeTexNoise").set("Scale", 22.0).set("Detail", 1.0).set("Roughness", 0.5);
    nzl.set("Vector", tc.out("Object"));
    let dz = mr(nt, nzl.out("Fac"), 0.0, 1.0, -0.0014, 0.0014, false);
    let zz = nt.node("ShaderNodeMath").prop("operation", "ADD");
    zz.set(0, z);
    zz.set(1, dz.out("Result"));
    let czz = nt.node("ShaderNodeCombineXYZ");
    czz.set("Z", zz.out(0));
    let wv = nt
        .node("ShaderNodeTexWave")
        .prop("wave_type", "BANDS")
        .prop("bands_direction", "Z")
        .prop("wave_profile", "SIN")
        .set("Scale", 220.0)
        .set("Distortion", 0.8)
        .set("Detail", 1.5)
        .set("Detail Scale", 1.0)
        .set("Detail Roughness", 0.5);
    wv.set("Vector", czz.out(0));
    let nza = nt.node("ShaderNodeTexNoise").set("Scale", 14.0).set("Detail", 1.0).set("Roughness", 0.5);
    nza.set("Vector", tc.out("Object"));
    let amp = mr(nt, nza.out("Fac"), 0.3, 0.7, 0.35, 1.0, false);
    let wva = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY");
    wva.set(0, wv.out("Fac"));
    wva.set(1, amp.out("Result"));
    let gr = nt.node("ShaderNodeTexNoise").set("Scale", 900.0).set("Detail", 3.0).set("Roughness", 0.6);
    gr.set("Vector", tc.out("Object"));
    let hmix = nt.node("ShaderNodeMix").prop("data_type", "FLOAT");
    hmix.set("Factor", foot.out("Result"));
    hmix.set(2, wva.out(0));
    hmix.set(3, gr.out("Fac"));
    let bump = nt.node("ShaderNodeBump").set("Strength", 1.0).set("Distance", 7e-05);
    bump.set("Height", hmix.out(0));
    let b = kit::principled(nt, out, ins!["Specular IOR Level" => 0.5, "Coat Weight" => 0.1, "Coat Roughness" => 0.3]);
    b.set("Base Color", base.out("Color"));
    b.set("Roughness", rough.out(0));
    b.set("Normal", bump.out("Normal"));
    m
}

/// (stem, leaf) materials.
pub fn euc_materials(k: &Kit, c: &Cols<4>) -> (Mat, Mat) {
    let m1 = k.new_mat("stem");
    let nt: &Tree = &m1;
    let out = nt.get("Material Output");
    let tc = nt.node("ShaderNodeTexCoord");
    let mut nz = nt.node("ShaderNodeTexNoise").set("Scale", 160.0).set("Detail", 4.0).set("Roughness", 0.6);
    nz.set("Vector", tc.out("Object"));
    let sz = nt.node("ShaderNodeSeparateXYZ");
    sz.set("Vector", tc.out("Object"));
    let zr = mr(nt, sz.out("Z"), 0.02, 0.24, 0.0, 1.0, false);
    let c0 = mix(nt, zr.out("Result"), c["stem0"], c["stem1"]);
    c0.set("Fac", zr.out("Result"));
    let cc = mix(nt, nz.out("Fac"), c0.out("Color"), c["stem2"]);
    let nzm = mr(nt, nz.out("Fac"), 0.35, 0.8, 0.0, 0.35, false);
    cc.set("Fac", nzm.out("Result"));
    let mut b =
        kit::principled(nt, out, ins!["Roughness" => 0.55, "Specular IOR Level" => 0.35, "Sheen Weight" => 0.08]);
    b.set("Base Color", cc.out("Color"));
    let m2 = k.new_mat("leaf");
    let nt: &Tree = &m2;
    let out = nt.get("Material Output");
    let uv = nt.node("ShaderNodeUVMap");
    let sp = nt.node("ShaderNodeSeparateXYZ");
    sp.set("Vector", uv.out("UV"));
    let at = nt.node("ShaderNodeAttribute").prop("attribute_type", "GEOMETRY").prop("attribute_name", "ipleaf");
    let sc_ = nt.node("ShaderNodeSeparateColor");
    sc_.set("Color", at.out("Color"));
    let du0 = nt.node("ShaderNodeMath").prop("operation", "SUBTRACT");
    du0.set(1, 0.5);
    du0.set(0, sp.out("X"));
    let du = nt.node("ShaderNodeMath").prop("operation", "ABSOLUTE");
    du.set(0, du0.out(0));
    let dv0 = nt.node("ShaderNodeMath").prop("operation", "SUBTRACT");
    dv0.set(1, 0.5);
    dv0.set(0, sp.out("Y"));
    let cx = nt.node("ShaderNodeCombineXYZ");
    cx.set("X", du0.out(0));
    cx.set("Y", dv0.out(0));
    let ln = nt.node("ShaderNodeVectorMath").prop("operation", "LENGTH");
    ln.set(0, cx.out(0));
    let rho = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY");
    rho.set(1, 2.0);
    rho.set(0, ln.out("Value"));
    let base = mix(nt, sc_.out("Red"), c["sage0"], c["sage1"]);
    base.set("Fac", sc_.out("Red"));
    nz = nt.node("ShaderNodeTexNoise").set("Scale", 9.0).set("Detail", 4.0).set("Roughness", 0.55);
    let cmb = nt.node("ShaderNodeCombineXYZ");
    cmb.set("X", sp.out("X"));
    cmb.set("Y", sp.out("Y"));
    cmb.set("Z", sc_.out("Green"));
    nz.set("Vector", cmb.out(0));
    let bl = mr(nt, nz.out("Fac"), 0.35, 0.72, 0.0, 0.42, false);
    let bloom = mix(nt, bl.out("Result"), base.out("Color"), c["bloom"]);
    bloom.set("Fac", bl.out("Result"));
    let rimf = mr(nt, rho.out(0), 0.55, 1.0, 0.0, 0.22, true);
    let rimc = mix(nt, rimf.out("Result"), bloom.out("Color"), c["rim"]);
    rimc.set("Fac", rimf.out("Result"));
    let mid = mr(nt, du.out(0), 0.01, 0.042, 1.0, 0.0, true);
    let fade = mr(nt, sp.out("Y"), 0.45, 0.92, 1.0, 0.0, true);
    let midr = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY");
    midr.set(0, mid.out("Result"));
    midr.set(1, fade.out("Result"));
    let lm = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY");
    lm.set(1, 0.85);
    lm.set(0, du.out(0));
    let lv = nt.node("ShaderNodeMath").prop("operation", "SUBTRACT");
    lv.set(0, sp.out("Y"));
    lv.set(1, lm.out(0));
    let lcx = nt.node("ShaderNodeCombineXYZ");
    lcx.set("X", lv.out(0));
    let wv = nt
        .node("ShaderNodeTexWave")
        .prop("wave_type", "BANDS")
        .prop("bands_direction", "X")
        .prop("wave_profile", "SAW")
        .set("Scale", 7.0)
        .set("Distortion", 0.6);
    wv.set("Vector", lcx.out(0));
    let lat0 = mr(nt, wv.out("Fac"), 0.9, 0.99, 0.0, 1.0, false);
    let side = mr(nt, du.out(0), 0.28, 0.44, 1.0, 0.0, true);
    let lat = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY");
    lat.set(0, lat0.out("Result"));
    lat.set(1, side.out("Result"));
    let vm = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY");
    vm.set(1, 0.55);
    vm.set(0, midr.out(0));
    let vl = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY");
    vl.set(1, 0.22);
    vl.set(0, lat.out(0));
    let vsum = nt.node("ShaderNodeMath").prop("operation", "ADD").prop("use_clamp", true);
    vsum.set(0, vm.out(0));
    vsum.set(1, vl.out(0));
    let top = mix(nt, vsum.out(0), rimc.out("Color"), c["vein"]);
    top.set("Fac", vsum.out(0));
    let ng = nt.node("ShaderNodeNewGeometry");
    let under_m = mix(nt, 0.28, base.out("Color"), c["under"]);
    let col = mix(nt, ng.out("Backfacing"), top.out("Color"), under_m.out("Color"));
    let bmp = nt.node("ShaderNodeBump").set("Strength", 0.25).set("Distance", 0.0004);
    let hh = nt.node("ShaderNodeMath").prop("operation", "ADD");
    hh.set(0, vm.out(0));
    hh.set(1, nz.out("Fac"));
    bmp.set("Height", hh.out(0));
    b = kit::principled(
        nt,
        out,
        ins!["Roughness" => 0.44, "Specular IOR Level" => 0.45, "Sheen Weight" => 0.25, "Sheen Roughness" => 0.45, "Sheen Tint" => c["sheen"]],
    );
    b.set("Base Color", col.out("Color"));
    b.set("Normal", bmp.out("Normal"));
    (m1, m2)
}

pub fn earbud_material(k: &Kit) -> Mat {
    let m = k.simple_mat("white", k.slot("surface"), ins!["Roughness" => 0.35, "Coat Weight" => 0.3]);
    let aov = m.node("ShaderNodeOutputAOV");
    aov.prop("aov_name", AOV);
    aov.set("Value", 1.0);
    m
}
