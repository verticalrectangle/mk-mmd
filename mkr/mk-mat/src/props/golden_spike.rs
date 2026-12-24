//! The golden spike (`card = "library:golden_spike"`): `<name>_spike` (the spike, one cage from the chisel point at the root's origin up to the crowned head) and `<name>_beads` (the two raised beads bounding the engraved band) under the root, standing along +Z. Option `length` (slots); `[[prop]] scale` scales it. Static: no live properties. Numbers, roles and the card: golden_spike_layout.py.
use std::f64::consts::PI;

use crate::graph::{Node, Out, Tree};
use crate::material::Mat;
use crate::nb::{PBR, Pbr};
use crate::nightkit as nk;

const REPEATS: f64 = 6.0;
const WAVE_A: f64 = 0.0068;
const DOT_R: f64 = 0.0016;
const LINE_W: f64 = 0.00036;
const BAND_H: f64 = 0.028;
const BORDER: f64 = 0.0026;
const BEAD_R: f64 = 0.00065;
const STUDIO: [[f64; 2]; 7] = [[0.0, 0.22], [0.4, 0.3], [0.47, 0.6], [0.5, 1.35], [0.55, 0.6], [0.8, 0.85], [1.0, 1.0]];
const GLOW: f64 = 0.75;

/// 0 .. 1: the engraving's grooves on the band (0 off it).
pub fn engraving_mask<'t>(nb: &'t Tree, (b0, b1): (f64, f64), perimeter: f64) -> Out {
    let (x, y, z) = nb.sep(nb.texcoord("Object"));
    let lam = perimeter / REPEATS;
    let k = 2.0 * PI / lam;
    let a = nb.math("MULTIPLY", nb.math("ARCTAN2", y, x), lam * REPEATS / (2.0 * PI));
    let h = nb.math("SUBTRACT", z, 0.5 * (b0 + b1));
    let s = nb.math1("SINE", nb.math("MULTIPLY", a, k));
    let c = nb.math1("COSINE", nb.math("MULTIPLY", a, k));
    let g = nb.math1("SQRT", nb.math3("MULTIPLY_ADD", nb.math("MULTIPLY", c, c), (WAVE_A * k).powi(2), 1.0));
    let d1 = nb.math("DIVIDE", nb.math1("ABSOLUTE", nb.math3("MULTIPLY_ADD", s, -WAVE_A, h)), g);
    let d2 = nb.math("DIVIDE", nb.math1("ABSOLUTE", nb.math3("MULTIPLY_ADD", s, WAVE_A, h)), g);
    let da = nb.math("SUBTRACT", nb.math("FLOORED_MODULO", a, 0.5 * lam), 0.25 * lam);
    let dot = nb.math("MAXIMUM", nb.math("SUBTRACT", nb.vlen(nb.comb(da, h, 0.0)), DOT_R - LINE_W), 0.0);
    let edge = nb.math1("ABSOLUTE", nb.math("SUBTRACT", nb.math1("ABSOLUTE", h), 0.5 * BAND_H - BORDER));
    let near = nb.math("MINIMUM", nb.math("MINIMUM", d1, d2), nb.math("MINIMUM", dot, edge));
    let groove = nb.math("SUBTRACT", 1.0, nb.smooth(0.55 * LINE_W, LINE_W, near));
    let inside = nb.math(
        "SUBTRACT",
        1.0,
        nb.smooth(0.5 * BAND_H - BEAD_R - 0.0004, 0.5 * BAND_H - BEAD_R, nb.math1("ABSOLUTE", h)),
    );
    nb.math("MULTIPLY", groove, inside)
}

pub fn gold_mat(name: &str, metal: [f64; 4], engraving: [f64; 4], band: (f64, f64), perimeter: f64) -> Mat {
    let m = nk::new_material(&format!("{name}_gold"), false);
    let nb: &Tree = &m;
    let co = nb.texcoord("Object");
    let cut = engraving_mask(nb, band, perimeter);
    let scratch = nb.noise(
        nb.node("ShaderNodeMapping").set("Vector", co).set("Scale", [60.0, 900.0, 260.0]).out(0),
        1.0,
        3.0,
        0.6,
    );
    let rough = nb.mixf(cut, nb.math3("MULTIPLY_ADD", scratch, 0.12, 0.13), 0.42);
    let col = nb.mixc(cut, metal, engraving);
    let bump = nb
        .node("ShaderNodeBump")
        .prop("invert", true)
        .set("Strength", 0.8)
        .set("Distance", 0.00025)
        .set("Height", cut)
        .out("Normal");
    let b = nb.principled(Pbr {
        base: col.into(),
        rough: rough.into(),
        metal: 1.0.into(),
        normal: bump.into(),
        emission: col.into(),
        strength: 0.0.into(),
        ..PBR
    });
    studio(nb, b, col);
    nb.output(b);
    m
}

/// The studio's reflection in `b`'s emission: `col` times STUDIO at the reflected ray's height (world z, -1 .. 1 mapped to 0 .. 1).
pub fn studio<'t>(nb: &'t Tree, b: Node<'t>, col: Out) {
    let up = nb.remap(nb.sep(nb.texcoord("Reflection")).2, -1.0, 1.0, 0.0, 1.0, true);
    let k = nb.fcurve(up, &STUDIO, "EASE");
    b.set("Emission Color", nb.mixc_with(1.0, col, nb.comb(k, k, k), "MULTIPLY", true));
    b.set("Emission Strength", GLOW);
}
