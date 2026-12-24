//! Materials of the record treadmill (Blender side): one material per mesh role of `record_treadmill_layout.MATS`, coloured from the palette (`LAY.Pal`), node trees built with the night kit's node builder (`sets/nightkit.NB`), on the turntable's pattern (turntable_mats.py). Every surface glows a FLOOR of its colour (nothing renders black) and bright metal gets the guitar's facing-angle glow, so the deck keeps its form in a flat world it has nothing to reflect.
use crate::kit::Cols;
use crate::material::Mat;
use crate::nightkit::new_material;
use std::f64::consts::PI;

use super::electric_guitar_mats::{FLOOR, Finish, GLOW_HI, GLOW_LO, finish, metal_glow, principled};
use super::turntable_mats::groove_sheen;
use crate::graph::{Node, Out, Tree};
use crate::ins;
use crate::rgba;

const PLATTER_R: f64 = 0.842;
const BEVEL: [f64; 2] = [0.032, 0.064];
const TOP_R: f64 = 0.8;
const DOT_ROWS: [[f64; 2]; 4] = [[0.0385, 184.0], [0.0455, 180.0], [0.0525, 176.0], [0.0595, 172.0]];
const DOT_R: f64 = 0.0045;

/// (r from the object's z axis, x, y, z) of the shading point in the object's frame.
pub fn radius<'t>(nb: &'t Tree) -> (Out, Out, Out, Out) {
    let (x, y, z) = nb.sep(nb.texcoord("Object"));
    (nb.vlen(nb.comb(x, y, 0.0)), x, y, z)
}

/// Emission = FLOOR x col (a socket), as `_principled` sets for a plain colour.
pub fn floor_glow<'t>(nb: &'t Tree, b: Node<'t>, col: Out) {
    b.set("Emission Color", nb.mixc_with(1.0, col, [FLOOR, FLOOR, FLOOR, 1.0], "MULTIPLY", true));
    b.set("Emission Strength", 1.0);
}

/// 1 between radii r0 and r1, 0 outside, soft over e.
pub fn band<'t>(nb: &'t Tree, r: Out, r0: f64, r1: f64, e: f64) -> Out {
    nb.math("MULTIPLY", nb.smooth(r0 - e, r0 + e, r), nb.math("SUBTRACT", 1.0, nb.smooth(r1 - e, r1 + e, r)))
}

/// Four rows of strobe dots on the platter's bevel (platter frame: z over the deck, the bevel BEVEL[0] .. BEVEL[1]).
pub fn dots<'t>(nb: &'t Tree, b: Node<'t>, dark: [f64; 3], bright: [f64; 3]) {
    let (x, y, z) = nb.sep(nb.texcoord("Object"));
    let a = nb.math("ARCTAN2", y, x);
    let r0 = PLATTER_R - 0.006;
    let z0 = BEVEL[0];
    let r1 = TOP_R + 0.006;
    let z1 = BEVEL[1];
    let along = (r1 - r0).hypot(z1 - z0) / (z1 - z0);
    let mut rows: Option<Out> = None;
    for [zk, nk] in DOT_ROWS {
        let rk = r0 + (r1 - r0) * (zk - z0) / (z1 - z0);
        let pitch = 2.0 * PI * rk / nk;
        let u = nb.math("SUBTRACT", nb.math1("FRACT", nb.math3("MULTIPLY_ADD", a, nk / (2.0 * PI), 0.5)), 0.5);
        let dv = nb.math("MULTIPLY", nb.math("SUBTRACT", z, zk), along);
        let d = nb.vlen(nb.comb(nb.math("MULTIPLY", u, pitch), dv, 0.0));
        let dot = nb.math("SUBTRACT", 1.0, nb.smooth(DOT_R - 0.0006, DOT_R + 0.0006, d));
        rows = Some(rows.map_or(dot, |r| nb.math("MAXIMUM", r, dot)));
    }
    let col = nb.mixc(rows, rgba(dark, 1.0), rgba(bright, 1.0));
    b.set("Base Color", col);
    b.set("Metallic", nb.math("MULTIPLY", rows, 0.9));
    b.set("Roughness", nb.math3("MULTIPLY_ADD", rows, -0.2, 0.45));
    floor_glow(nb, b, col);
    b.set(
        "Normal",
        nb.node("ShaderNodeBump").set("Strength", 0.6).set("Distance", 0.002).set("Height", rows).out("Normal"),
    );
}

/// Brushed aluminium: the roughness streaked along X.
pub fn brushed<'t>(nb: &'t Tree, b: Node<'t>, rough: f64) {
    let p =
        nb.with("ShaderNodeMapping", ins!["Vector" => nb.texcoord("Object"), "Scale" => [2.0, 300.0, 300.0]]).out(0);
    b.set("Roughness", nb.math3("MULTIPLY_ADD", nb.noise(p, 1.0, 4.0, 0.6), 0.14, rough - 0.07));
}

/// The paper label: the packed print on the label's uv, matte, glowing its FLOOR.
pub fn label<'t>(nb: &'t Tree, b: Node<'t>, image: &str) {
    let uv = nb.node("ShaderNodeUVMap").prop("uv_map", "UVMap").out(0);
    let tex = nb
        .node("ShaderNodeTexImage")
        .image(image)
        .prop("interpolation", "Cubic")
        .prop("extension", "EXTEND")
        .set("Vector", uv);
    let col = tex.out("Color");
    b.set("Base Color", col);
    floor_glow(nb, b, col);
}

const GROOVE_IN: f64 = 0.32;
const GROOVE_OUT: f64 = 0.772;
const BANDS: f64 = 140.0;
const TRACK_GAPS: [f64; 4] = [0.676, 0.578, 0.488, 0.398];

/// Grooves, the gaps between tracks and the groove sheen on the record (see the module docstring).
pub fn vinyl<'t>(nb: &'t Tree, b: Node<'t>, colour: [f64; 3], paper: [f64; 3]) {
    let (r, x, y, _) = radius(nb);
    let mut grooved = band(nb, r, GROOVE_IN, GROOVE_OUT, 0.0015);
    for g in TRACK_GAPS {
        grooved = nb.math("MULTIPLY", grooved, nb.math("SUBTRACT", 1.0, band(nb, r, g - 0.0025, g + 0.0025, 0.0008)));
    }
    let bands = nb
        .with(
            "ShaderNodeTexNoise",
            ins!["W" => nb.math("MULTIPLY", r, BANDS), "Scale" => 1.0, "Detail" => 3.0, "Roughness" => 0.55],
        )
        .prop("noise_dimensions", "1D")
        .out("Fac");
    let tone = nb.math3("MULTIPLY_ADD", bands, 0.55, 0.72);
    let shade = nb.math("ADD", 1.0, nb.math("MULTIPLY", grooved, nb.math("SUBTRACT", tone, 1.0)));
    b.set("Base Color", nb.mixc_with(1.0, rgba(colour, 1.0), nb.comb(shade, shade, shade), "MULTIPLY", true));
    b.set("Roughness", nb.math3("MULTIPLY_ADD", grooved, 0.16, 0.1));
    groove_sheen(nb, b, colour, paper, grooved, x, y);
}

/// Role: roughness, metallic, further Principled inputs.
const FINISH: &[Finish] = &[
    ("plinth", 0.3, 0.0, &[("Coat Weight", 0.6), ("Coat Roughness", 0.1)]),
    ("deck", 0.34, 1.0, &[]),
    ("feet", 0.8, 0.0, &[("Specular IOR Level", 0.25)]),
    ("plate", 0.16, 1.0, &[]),
    ("rim", 0.45, 0.0, &[]),
    ("vinyl", 0.12, 0.0, &[("Specular IOR Level", 0.6), ("Coat Weight", 0.25), ("Coat Roughness", 0.06)]),
    ("label", 0.62, 0.0, &[("Specular IOR Level", 0.3)]),
];

/// `<name>_<role>`; `col` holds the colour of each role. The label shows the image `<name>_label_print`.
pub fn role(name: &str, role: &str, col: &Cols<3>) -> Mat {
    let &(_, rough, metal, extra) = finish(FINISH, role);
    let m = new_material(&format!("{name}_{role}"), false);
    let nb: &Tree = &m;
    let colour = col[role];
    let b = principled(nb, colour, rough, metal, extra);
    nb.output(b);
    match role {
        "deck" | "plate" => {
            metal_glow(nb, b, GLOW_LO, GLOW_HI);
            if role == "deck" {
                brushed(nb, b, rough);
            }
        }
        "vinyl" => vinyl(nb, b, colour, col["paper"]),
        "rim" => dots(nb, b, colour, col["dots"]),
        "label" => label(nb, b, &format!("{name}_label_print")),
        _ => {}
    }
    m
}
