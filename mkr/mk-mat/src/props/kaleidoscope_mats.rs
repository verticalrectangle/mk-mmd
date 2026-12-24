//! Materials of the cardboard kaleidoscope toy (kaleidoscope): the printed paper (its print and wear as one packed image from kaleidoscope_print), the bare paper of the seam and the card, the lacquered turned rims and the painted face of the eyepiece cap (chipped at their edges), the brass eyelet, the lens, the dark tunnel and the glowing view behind it, the frosted and the clear glass of the chamber, the beads and the glass bits. A helper module: it registers no builder.
use crate::graph::{In, Node, Out, Tree};
use crate::ins;
use crate::kit::{self, Kit};
use crate::material::Mat;
use crate::tint;

/// Object coordinates (metres in the prop's frame, as built).
pub fn coords<'t>(nt: &'t Tree) -> Out {
    nt.node("ShaderNodeTexCoord").out("Object")
}

pub fn noise<'t>(nt: &'t Tree, vec: Out, scale: f64, detail: f64, rough: f64) -> Out {
    let n = nt.node("ShaderNodeTexNoise").set("Scale", scale).set("Detail", detail).set("Roughness", rough);
    n.set("Vector", vec);
    n.out("Fac")
}

pub fn math<'t>(nt: &'t Tree, op: &'static str, a: impl Into<In>, b: impl Into<In>, clamp: bool) -> Out {
    let a = a.into();
    let b = b.into();
    let n = nt.node("ShaderNodeMath").prop("operation", op).prop("use_clamp", clamp);
    n.set(0, a).set(1, b);
    n.out(0)
}

/// 0 below lo, 1 above hi, a smoothstep between.
pub fn ramp<'t>(nt: &'t Tree, x: Out, lo: f64, hi: f64) -> Out {
    let n = nt
        .node("ShaderNodeMapRange")
        .prop("interpolation_type", "SMOOTHSTEP")
        .set("From Min", lo)
        .set("From Max", hi)
        .set("To Min", 0.0)
        .set("To Max", 1.0);
    n.set("Value", x);
    n.out("Result")
}

/// Colour mix a -> b by fac (sockets or values).
pub fn mix<'t>(nt: &'t Tree, fac: Out, a: impl Into<In>, b: [f64; 4]) -> Out {
    let a = a.into();
    let n = nt.node("ShaderNodeMix").prop("data_type", "RGBA");
    n.set(0, fac).set(6, a).set(7, b);
    n.out(2)
}

pub fn bump<'t>(nt: &'t Tree, height: Out, strength: f64, distance: f64) -> Out {
    let b = nt.node("ShaderNodeBump").set("Strength", strength).set("Distance", distance);
    b.set("Height", height);
    b.out("Normal")
}

/// `surface` over a Transparent BSDF: `share` (a value or a socket) of it, the rest let through tinted.
pub fn see_through<'t>(nt: &'t Tree, out: Node<'t>, surface: Out, share: impl Into<In>, tint: [f64; 4]) {
    let share = share.into();
    let clear = nt.node("ShaderNodeBsdfTransparent").set("Color", tint);
    let mix = nt.node("ShaderNodeMixShader");
    mix.set(0, share);
    mix.set(1, clear.out(0));
    mix.set(2, surface);
    out.set("Surface", mix.out(0));
}

/// EEVEE's blended transparency; `both` draws the back faces too (a coloured glass bit), else only the faces turned to the camera (a pane has one frosted or glossy face toward the viewer, the other would double its veil).
pub fn blended(m: &Mat, both: bool) {
    m.setting("surface_render_method", "BLENDED");
    m.setting("use_backface_culling", !both);
    m.setting("show_transparent_back", both);
}

/// The printed paper: the print's colour (image RGB) worn through to the `bare` paper where its alpha (the wear map) times `wear` says, ragged at the edge by the paper's tooth; a coated print's soft sheen; the tooth and the fibres as bump, rougher and more fibrous where it is rubbed.
pub fn paper(k: &Kit, image: &str, bare: [f64; 4], wear: f64) -> Mat {
    let m = k.new_mat("paper");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let uv = nt.node("ShaderNodeUVMap").prop("uv_map", "UVMap");
    let tex = nt.node("ShaderNodeTexImage").image(image).prop("interpolation", "Cubic").prop("extension", "EXTEND");
    tex.set("Vector", uv.out(0));
    let p = coords(nt);
    let tooth = noise(nt, p, 2600.0, 6.0, 0.65);
    let fibre = noise(nt, p, 9000.0, 3.0, 0.5);
    let worn = math(
        nt,
        "ADD",
        math(nt, "MULTIPLY", tex.out("Alpha"), wear, false),
        math(nt, "MULTIPLY", math(nt, "SUBTRACT", tooth, 0.5, false), 0.5, false),
        false,
    );
    let edge = ramp(nt, worn, 0.32, 0.62);
    let colour = mix(nt, edge, tex.out("Color"), bare);
    let rough = math(nt, "ADD", math(nt, "MULTIPLY", edge, 0.34, false), 0.38, false);
    let lift = math(nt, "ADD", math(nt, "MULTIPLY", edge, 1.4, false), 0.25, false);
    let height =
        math(nt, "ADD", math(nt, "MULTIPLY", tooth, 0.6, false), math(nt, "MULTIPLY", fibre, lift, false), false);
    let b = kit::principled(
        nt,
        out,
        ins!["Specular IOR Level" => 0.45, "Sheen Weight" => 0.25, "Sheen Roughness" => 0.4, "Coat Weight" => 0.12, "Coat Roughness" => 0.3],
    );
    b.set("Base Color", colour);
    b.set("Roughness", rough);
    b.set("Normal", bump(nt, height, 0.22, 0.00012));
    m
}

/// The paper's cut edge at the seam: bare paper.
pub fn paper_edge(k: &Kit, bare: [f64; 4]) -> Mat {
    let m = k.new_mat("paper_edge");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    kit::principled(nt, out, ins!["Base Color" => bare, "Roughness" => 0.75, "Specular IOR Level" => 0.35]);
    m
}

/// The cardboard of the tube's inside and its ends: matte, mottled.
pub fn card(k: &Kit, colour: [f64; 4]) -> Mat {
    let m = k.new_mat("card");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let n = noise(nt, coords(nt), 3000.0, 5.0, 0.6);
    let b = kit::principled(nt, out, ins!["Roughness" => 0.9, "Specular IOR Level" => 0.3]);
    b.set("Base Color", mix(nt, math(nt, "MULTIPLY", n, 0.35, false), colour, tint(colour, |c: f64| 0.6 * c)));
    m
}

/// (distance from the toy's axis, position along it) as sockets, from the part's own coordinates: its origin is on the axis, which is its Y.
pub fn radial<'t>(nt: &'t Tree, p: Out) -> (Out, Out) {
    let sep = nt.node("ShaderNodeSeparateXYZ");
    sep.set(0, p);
    let rr = math(
        nt,
        "ADD",
        math(nt, "MULTIPLY", sep.out("X"), sep.out("X"), false),
        math(nt, "MULTIPLY", sep.out("Z"), sep.out("Z"), false),
        false,
    );
    (math(nt, "SQRT", rr, 0.0, false), sep.out("Y"))
}

/// Lacquered paint on turned wood: a glossy coat over a faintly mottled colour, the lathe's turning marks as rings in the bump, and chips through to the pale wood on the edges that stand out furthest (radius over `chip_r`).
pub fn lacquer(k: &Kit, base: &str, colour: [f64; 4], chip_r: f64) -> Mat {
    let m = k.new_mat(base);
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let p = coords(nt);
    let (r, s) = radial(nt, p);
    let rings = nt
        .node("ShaderNodeTexWave")
        .prop("wave_type", "BANDS")
        .prop("bands_direction", "X")
        .set("Scale", 1.0)
        .set("Distortion", 0.6)
        .set("Detail", 2.0);
    rings.set("Vector", math(nt, "MULTIPLY", math(nt, "ADD", r, s, false), 2400.0, false));
    let mottle = noise(nt, p, 450.0, 3.0, 0.6);
    let flecks = noise(nt, p, 1400.0, 5.0, 0.7);
    let exposed = ramp(nt, r, chip_r, chip_r + 0.0004);
    let chip = math(nt, "GREATER_THAN", math(nt, "MULTIPLY", exposed, flecks, false), 0.57, false);
    let wood = [0.62, 0.48, 0.33, 1.0];
    let paint =
        mix(nt, math(nt, "MULTIPLY", mottle, 0.12, false), colour, tint(colour, |c: f64| f64::min(1.0, 1.15 * c)));
    let height = math(
        nt,
        "ADD",
        math(nt, "MULTIPLY", rings.out("Fac"), 0.25, false),
        math(nt, "MULTIPLY", chip, -0.6, false),
        false,
    );
    let b = kit::principled(nt, out, ins!["Roughness" => 0.34, "Coat Roughness" => 0.07, "Specular IOR Level" => 0.5]);
    b.set("Base Color", mix(nt, chip, paint, wood));
    b.set("Coat Weight", math(nt, "SUBTRACT", 0.85, math(nt, "MULTIPLY", chip, 0.8, false), false));
    b.set("Normal", bump(nt, height, 0.12, 8e-05));
    m
}

/// The eyelet: brass, a little worn.
pub fn brass(k: &Kit, colour: [f64; 4]) -> Mat {
    let m = k.new_mat("ferrule");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let n = noise(nt, coords(nt), 5000.0, 4.0, 0.6);
    let b = kit::principled(nt, out, ins!["Base Color" => colour, "Metallic" => 1.0, "Specular IOR Level" => 0.5]);
    b.set("Roughness", math(nt, "ADD", math(nt, "MULTIPLY", n, 0.18, false), 0.16, false));
    m
}

/// The eyepiece lens: clear, its sharp reflection's share growing at grazing angles (the glint on its dome).
pub fn lens(k: &Kit) -> Mat {
    let m = k.new_mat("lens");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    blended(&m, false);
    let fres = nt.node("ShaderNodeFresnel").set("IOR", 1.52);
    let glossy = nt.node("ShaderNodeBsdfGlossy").set("Roughness", 0.03);
    see_through(nt, out, glossy.out(0), math(nt, "ADD", fres.out(0), 0.02, true), [0.97, 0.98, 1.0, 1.0]);
    m
}

/// The mirrors' dark mouth behind the eyehole: black, no sheen (a light probe would light a closed tube).
pub fn tunnel(k: &Kit, colour: [f64; 4]) -> Mat {
    let m = k.new_mat("tunnel");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    kit::principled(
        nt,
        out,
        ins!["Base Color" => tint(colour, |c: f64| 0.03 * c), "Roughness" => 0.6, "Specular IOR Level" => 0.0],
    );
    m
}

/// The view at the end of the tunnel: the mirrored beads, lit from behind (emission) over a dark diffuse.
pub fn view(k: &Kit, image: &str, glow: f64) -> Mat {
    let m = k.new_mat("view");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let uv = nt.node("ShaderNodeUVMap").prop("uv_map", "UVMap");
    let tex = nt.node("ShaderNodeTexImage").image(image).prop("interpolation", "Linear").prop("extension", "EXTEND");
    tex.set("Vector", uv.out(0));
    let b = kit::principled(nt, out, ins!["Roughness" => 0.5, "Emission Strength" => glow]);
    b.set("Base Color", tex.out("Color"));
    b.set("Emission Color", tex.out("Color"));
    m
}

/// The chamber's frosted window: a milky veil (`veil` of it a rough pale surface, the rest let through) with a fine frosted grain, so the beads behind it show as soft colour in EEVEE and Cycles alike.
pub fn frost(k: &Kit, colour: [f64; 4], veil: f64) -> Mat {
    let m = k.new_mat("frost");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    blended(&m, false);
    let grain = noise(nt, coords(nt), 7000.0, 3.0, 0.7);
    let surf = kit::principled(
        nt,
        out,
        ins!["Base Color" => colour, "Roughness" => 0.55, "Specular IOR Level" => 0.6, "Coat Weight" => 0.3, "Coat Roughness" => 0.25],
    );
    surf.set("Normal", bump(nt, grain, 0.35, 5e-05));
    see_through(nt, out, surf.out(0), veil, [1.0, 1.0, 1.0, 1.0]);
    m
}

/// The chamber's clear inner glass: nearly invisible, a faint reflection.
pub fn clear_glass(k: &Kit) -> Mat {
    let m = k.new_mat("glass");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    blended(&m, false);
    let fres = nt.node("ShaderNodeFresnel").set("IOR", 1.5);
    let glossy = nt.node("ShaderNodeBsdfGlossy").set("Roughness", 0.05);
    see_through(nt, out, glossy.out(0), fres.out(0), [1.0, 1.0, 1.0, 1.0]);
    m
}

/// An opaque glass bead: glossy colour under a coat, glowing a little (light through the frosted end, `glow`).
pub fn bead(k: &Kit, slot: &str, colour: [f64; 4], glow: f64) -> Mat {
    let m = k.new_mat(&format!("bead_{slot}"));
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    kit::principled(
        nt,
        out,
        ins!["Base Color" => colour, "Roughness" => 0.16, "Coat Weight" => 0.7, "Coat Roughness" => 0.05, "Specular IOR Level" => 0.6, "Emission Color" => colour, "Emission Strength" => 0.3 * glow],
    );
    m
}

/// A coloured glass bit or rod: tinted, mostly see-through, glossy, glowing with the light through the frosted end.
pub fn bit(k: &Kit, slot: &str, colour: [f64; 4], glow: f64) -> Mat {
    let m = k.new_mat(&format!("bit_{slot}"));
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    blended(&m, true);
    let body = kit::principled(
        nt,
        out,
        ins!["Base Color" => colour, "Roughness" => 0.06, "Specular IOR Level" => 0.8, "Emission Color" => colour, "Emission Strength" => 0.8 * glow],
    );
    see_through(nt, out, body.out(0), 0.62, colour);
    m
}
