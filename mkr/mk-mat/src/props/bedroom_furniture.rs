//! Bedroom furniture of the 80s room: a writing desk and the desk chair that goes with it. Pure maths (the rake of the backrest, outlines, bent-tube centre lines) lives in bedroom_furniture_geo.py; materials and meshes are built here with the shared kit of the cafe props (cafe_kit.py). Both register themselves with @register when imported. Materials are procedural (object coordinates, no image files); no custom properties, no lights.
use crate::cafe_colors::shade;
use crate::graph::Tree;
use crate::ins;
use crate::kit::{self, Kit};
use crate::material::Mat;

/// Pale melamine laminate: a faint speckle in roughness and bump (object coordinates, metres), a slow drift of tone and two sets of fine long scratches, a thin clear coat for the sheen of a lamp on it.
pub fn laminate_mat(k: &Kit, light: [f64; 4], dark: [f64; 4], scratch: [f64; 4]) -> Mat {
    let m = k.new_mat("laminate");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let tc = nt.node("ShaderNodeTexCoord");
    let sp = nt.node("ShaderNodeTexNoise").set("Scale", 420.0).set("Detail", 5.0).set("Roughness", 0.65);
    sp.set("Vector", tc.out("Object"));
    let dr = nt.node("ShaderNodeTexNoise").set("Scale", 2.6).set("Detail", 2.0).set("Roughness", 0.5);
    dr.set("Vector", tc.out("Object"));
    let tone = kit::ramp(nt, &[(0.35, light), (0.65, dark)], "LINEAR");
    tone.set("Fac", dr.out("Fac"));
    let mut lines = Vec::new();
    for (k, (rot, sx, sy, off)) in [(0.35, 5.0, 340.0, 0.0), (-0.6, 4.0, 260.0, 17.0)].into_iter().enumerate() {
        let _y = -250.0 - 330.0 * k as f64;
        let rt = nt.node("ShaderNodeMapping").set("Location", [off, off * 0.6, 0.0]);
        rt.set("Rotation", [0.0, 0.0, rot]);
        rt.set("Vector", tc.out("Object"));
        let sc = nt.node("ShaderNodeMapping").set("Scale", [sx, sy, 1.0]);
        sc.set("Vector", rt.out(0));
        let nz = nt.node("ShaderNodeTexNoise").set("Scale", 1.0).set("Detail", 1.0).set("Roughness", 0.5);
        nz.set("Vector", sc.out(0));
        let d = nt.node("ShaderNodeMath").prop("operation", "SUBTRACT").set(1, 0.58);
        d.set(0, nz.out("Fac"));
        let a = nt.node("ShaderNodeMath").prop("operation", "ABSOLUTE");
        a.set(0, d.out(0));
        let ln = nt
            .node("ShaderNodeMapRange")
            .prop("clamp", true)
            .set("From Min", 0.01)
            .set("From Max", 0.0035)
            .set("To Min", 0.0)
            .set("To Max", 1.0);
        ln.set("Value", a.out(0));
        lines.push(ln.out("Result"));
    }
    let both = nt.node("ShaderNodeMath").prop("operation", "MAXIMUM");
    both.set(0, lines[0]);
    both.set(1, lines[1]);
    let pn = nt.node("ShaderNodeTexNoise").set("Scale", 3.7).set("Detail", 1.0).set("Roughness", 0.5);
    pn.set("Vector", tc.out("Object"));
    let pm = nt
        .node("ShaderNodeMapRange")
        .prop("clamp", true)
        .set("From Min", 0.42)
        .set("From Max", 0.62)
        .set("To Min", 0.0)
        .set("To Max", 0.8);
    pm.set("Value", pn.out("Fac"));
    let scr = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY");
    scr.set(0, both.out(0));
    scr.set(1, pm.out("Result"));
    let wear = nt.node("ShaderNodeMixRGB").prop("blend_type", "MIX").set("Color2", scratch);
    wear.set("Fac", scr.out(0));
    wear.set("Color1", tone.out("Color"));
    let rough = nt
        .node("ShaderNodeMapRange")
        .prop("clamp", true)
        .set("From Min", 0.35)
        .set("From Max", 0.65)
        .set("To Min", 0.3)
        .set("To Max", 0.44);
    rough.set("Value", sp.out("Fac"));
    let rup = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY_ADD").set(1, 0.22);
    rup.set(0, scr.out(0));
    rup.set(2, rough.out("Result"));
    let h = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY_ADD").set(1, -0.6);
    h.set(0, scr.out(0));
    h.set(2, sp.out("Fac"));
    let bump = nt.node("ShaderNodeBump").set("Strength", 0.012).set("Distance", 0.0004);
    bump.set("Height", h.out(0));
    let b = kit::principled(nt, out, ins!["Specular IOR Level" => 0.5, "Coat Weight" => 0.12, "Coat Roughness" => 0.2]);
    b.set("Base Color", wear.out("Color"));
    b.set("Roughness", rup.out(0));
    b.set("Normal", bump.out("Normal"));
    m
}

/// Satin enamel / lacquered plastic with a faint orange-peel bump.
pub fn paint_mat(k: &Kit, base: &str, color: [f64; 4], rough: f64, coat: f64) -> Mat {
    let m = k.new_mat(base);
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let tc = nt.node("ShaderNodeTexCoord");
    let nz = nt.node("ShaderNodeTexNoise").set("Scale", 260.0).set("Detail", 3.0).set("Roughness", 0.6);
    nz.set("Vector", tc.out("Object"));
    let bump = nt.node("ShaderNodeBump").set("Strength", 0.03).set("Distance", 0.0004);
    bump.set("Height", nz.out("Fac"));
    let b = kit::principled(
        nt,
        out,
        ins!["Base Color" => color, "Roughness" => rough, "Coat Weight" => coat, "Coat Roughness" => 0.2, "Specular IOR Level" => 0.5],
    );
    b.set("Normal", bump.out("Normal"));
    m
}

/// Upholstery: a woven fuzz (bump), blotchy tone, a soft sheen at grazing angles. `stripe` = (z0, width, colour): a horizontal band across the cushion in its own frame (object coordinates), edged by double top-stitching (dashes on the front face, `thread` colour).
pub fn fabric_mat(
    k: &Kit,
    base: &str,
    color: [f64; 4],
    sheen: [f64; 4],
    stripe: Option<(f64, f64, [f64; 4])>,
    thread: Option<[f64; 4]>,
) -> Mat {
    let m = k.new_mat(base);
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let tc = nt.node("ShaderNodeTexCoord");
    let wv = nt.node("ShaderNodeTexNoise").set("Scale", 560.0).set("Detail", 3.0).set("Roughness", 0.7);
    wv.set("Vector", tc.out("Object"));
    let bl = nt.node("ShaderNodeTexNoise").set("Scale", 9.0).set("Detail", 3.0).set("Roughness", 0.5);
    bl.set("Vector", tc.out("Object"));
    let tone = kit::ramp(nt, &[(0.3, shade(color, 0.93)), (0.7, shade(color, 1.06))], "LINEAR");
    tone.set("Fac", bl.out("Fac"));
    let mut col = tone.out("Color");
    let mut height = wv.out("Fac");
    if let Some((z0, w, scol)) = stripe {
        let sep = nt.node("ShaderNodeSeparateXYZ");
        sep.set("Vector", tc.out("Object"));
        let sub = nt.node("ShaderNodeMath").prop("operation", "SUBTRACT").set(1, z0);
        sub.set(0, sep.out("Z"));
        let dz = nt.node("ShaderNodeMath").prop("operation", "ABSOLUTE");
        dz.set(0, sub.out(0));
        let inside = nt
            .node("ShaderNodeMapRange")
            .prop("clamp", true)
            .set("From Min", w / 2.0 + 0.0006)
            .set("From Max", w / 2.0 - 0.0006)
            .set("To Min", 0.0)
            .set("To Max", 1.0);
        inside.set("Value", dz.out(0));
        let mixc = nt.node("ShaderNodeMixRGB").prop("blend_type", "MIX").set("Color2", scol);
        mixc.set("Fac", inside.out("Result"));
        mixc.set("Color1", col);
        let mut rows = Vec::new();
        for (_k, off) in [-0.0045, 0.0045].into_iter().enumerate() {
            let d = nt.node("ShaderNodeMath").prop("operation", "SUBTRACT").set(1, w / 2.0 + off);
            d.set(0, dz.out(0));
            let a = nt.node("ShaderNodeMath").prop("operation", "ABSOLUTE");
            a.set(0, d.out(0));
            let ln = nt
                .node("ShaderNodeMapRange")
                .prop("clamp", true)
                .set("From Min", 0.0009)
                .set("From Max", 0.0005)
                .set("To Min", 0.0)
                .set("To Max", 1.0);
            ln.set("Value", a.out(0));
            rows.push(ln.out("Result"));
        }
        let both = nt.node("ShaderNodeMath").prop("operation", "MAXIMUM");
        both.set(0, rows[0]);
        both.set(1, rows[1]);
        let fx = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY").set(1, 135.0);
        fx.set(0, sep.out("X"));
        let fr = nt.node("ShaderNodeMath").prop("operation", "FRACT");
        fr.set(0, fx.out(0));
        let dash = nt.node("ShaderNodeMath").prop("operation", "LESS_THAN").set(1, 0.62);
        dash.set(0, fr.out(0));
        let sepn = nt.node("ShaderNodeSeparateXYZ");
        sepn.set("Vector", tc.out("Normal"));
        let front = nt.node("ShaderNodeMath").prop("operation", "LESS_THAN").set(1, -0.75);
        front.set(0, sepn.out("Y"));
        let s1 = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY");
        s1.set(0, both.out(0));
        s1.set(1, dash.out(0));
        let s2 = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY");
        s2.set(0, s1.out(0));
        s2.set(1, front.out(0));
        let stitch = s2.out(0);
        let mixt = nt.node("ShaderNodeMixRGB").prop("blend_type", "MIX").set("Color2", thread.unwrap_or(scol));
        mixt.set("Fac", stitch);
        mixt.set("Color1", mixc.out("Color"));
        col = mixt.out("Color");
        let hh = nt.node("ShaderNodeMath").prop("operation", "MULTIPLY_ADD").set(1, -0.9);
        hh.set(0, stitch);
        hh.set(2, wv.out("Fac"));
        height = hh.out(0);
    }
    let bump = nt.node("ShaderNodeBump").set("Strength", 0.35).set("Distance", 0.0006);
    bump.set("Height", height);
    let b = kit::principled(
        nt,
        out,
        ins!["Roughness" => 0.62, "Sheen Weight" => 0.8, "Sheen Roughness" => 0.35, "Specular IOR Level" => 0.3],
    );
    b.set("Sheen Tint", sheen);
    b.set("Base Color", col);
    b.set("Normal", bump.out("Normal"));
    m
}

/// Polished tube: the chair's and the bed's.
pub fn chrome_mat(k: &Kit, rough: f64, metal: f64) -> Mat {
    let colour = k.blend(&[("text", 0.72), ("subtle", 0.28)]);
    k.simple_mat("chrome", colour, ins!["Roughness" => rough, "Metallic" => metal, "Specular IOR Level" => 0.5])
}

/// Sprayed lacquer (`bedroom_decor_furniture`).
pub fn lacquer(k: &Kit, base: &str, colour: [f64; 4], rough: f64, coat: f64) -> Mat {
    k.simple_mat(base, colour, ins!["Roughness" => rough, "Coat Weight" => coat, "Specular IOR Level" => 0.5])
}
