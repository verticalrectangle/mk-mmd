//! The spike mallet (`card = "library:spike_mallet"`): `<name>_head` (the turned barrel, its origin at the head's middle), `<name>_bands` (the two iron hoops, about the same middle) and `<name>_handle` (from its end at the root's origin up through the head) under the root. A hand holds it by the card's `use.grip` `hold`; `use.anchor` `face` is the middle of the striking (+X) face. Static: no live properties. Numbers, roles and the card: spike_mallet_layout.py.
use std::f64::consts::PI;

use super::electric_guitar_mats::metal_glow;
use crate::graph::{Out, Tree};
use crate::ins;
use crate::material::Mat;
use crate::nb::{PBR, Pbr};
use crate::nightkit as nk;
use crate::tint;

const PITH: [f64; 2] = [0.026, -0.034];
const RING_HEAD: f64 = 0.0062;
const FLOOR: f64 = 0.08;
const IRON: f64 = 0.6;
const RING_HANDLE: f64 = 0.0019;
const LENGTH: f64 = 1.2400000000000002;

pub fn dark(c: [f64; 4], k: f64) -> [f64; 4] {
    [c[0] * k, c[1] * k, c[2] * k, 1.0]
}

pub fn map<'t>(nb: &'t Tree, vec: Out, loc: [f64; 3], scale: [f64; 3]) -> Out {
    nb.node("ShaderNodeMapping").set("Vector", vec).set("Location", loc).set("Scale", scale).out(0)
}

/// 0 .. 1, 1 on the dark late wood of each growth ring: wave rings about the axis `direction` of `vec`, wandering out of round across it (a slow noise bends them a ring spacing or two) and nearly straight along it (the noise is stretched along the axis, which the rings' distance ignores).
pub fn rings<'t>(nb: &'t Tree, vec: Out, direction: &str, spacing: f64) -> Out {
    let stretch = ['X', 'Y', 'Z'].map(|a| if direction.starts_with(a) { 0.12 } else { 1.0 });
    let w = nb.with("ShaderNodeTexWave", ins!["Vector" => map(nb, vec, [0.0; 3], stretch), "Scale" => 2.0 * PI / (20.0 * spacing), "Distortion" => 14.0, "Detail" => 2.0, "Detail Scale" => 0.16, "Detail Roughness" => 0.45]).prop("wave_type", "RINGS").prop("rings_direction", direction.to_owned()).prop("wave_profile", "SIN").out("Fac");
    nb.smooth(0.6, 0.95, w)
}

/// 0 .. 1: faint rays from the pith across the rings (the end grain's medullary rays), `q` the point from the pith (the pith's axis along X): a noise round the pith (cos, sin of the angle: no seam) stretched along the radius.
pub fn rays<'t>(nb: &'t Tree, q: Out) -> Out {
    let (_, qy, qz) = nb.sep(q);
    let r = nb.vlen(nb.comb(0.0, qy, qz));
    let cos = nb.math("DIVIDE", qy, r);
    let sin = nb.math("DIVIDE", qz, r);
    let around = nb.comb(nb.math("MULTIPLY", cos, 34.0), nb.math("MULTIPLY", sin, 34.0), nb.math("MULTIPLY", r, 18.0));
    nb.smooth(0.58, 0.78, nb.noise(around, 1.0, 2.0, 0.5))
}

pub fn head_mat(name: &str, wood: [f64; 4], grain: [f64; 4]) -> Mat {
    let m = nk::new_material(&format!("{name}_head"), false);
    let nb: &Tree = &m;
    let co = nb.texcoord("Object");
    let q = map(nb, co, [0.0, -PITH[0], -PITH[1]], [1.0, 1.0, 1.0]);
    let ring = rings(nb, q, "X", RING_HEAD);
    let fibre = nb.smooth(0.45, 0.8, nb.noise(map(nb, co, [0.0; 3], [6.0, 150.0, 150.0]), 1.0, 4.0, 0.6));
    let end = nb.smooth(0.5, 0.85, nb.math1("ABSOLUTE", nb.sep(nb.texcoord("Normal")).0));
    let side = nb.mixc(nb.math3("MULTIPLY_ADD", ring, 0.7, nb.math("MULTIPLY", fibre, 0.3)), wood, dark(wood, 0.62));
    let endc = nb.mixc(nb.math3("MULTIPLY_ADD", rays(nb, q), 0.3, ring), grain, dark(grain, 0.58));
    let col = nb.mixc(end, side, endc);
    let bump = nb.node("ShaderNodeBump").set("Strength", 0.2).set("Distance", 0.0004).set("Height", ring).out("Normal");
    nb.output(nb.principled(Pbr {
        base: col.into(),
        rough: nb.mixf(end, 0.52, 0.8).into(),
        spec: 0.42.into(),
        normal: bump.into(),
        emission: col.into(),
        strength: FLOOR.into(),
        ..PBR
    }));
    m
}

/// Hammered black iron: the `band` colour darkened (IRON), lighter where it is worn, dented.
pub fn band_mat(name: &str, band: [f64; 4]) -> Mat {
    let m = nk::new_material(&format!("{name}_band"), false);
    let nb: &Tree = &m;
    let co = nb.texcoord("Object");
    let dents = nb.voronoi(co, 60.0, 1.0, "F1", "EUCLIDEAN", "Distance", "3D");
    let mottle = nb.noise(co, 35.0, 3.0, 0.55);
    let worn = tint(band, |v: f64| f64::min(1.0, 1.5 * v + 0.01));
    let col = nb.mixc(nb.math("MULTIPLY", mottle, 0.45), dark(band, IRON), worn);
    let bump =
        nb.node("ShaderNodeBump").set("Strength", 0.3).set("Distance", 0.0008).set("Height", dents).out("Normal");
    let b = nb.principled(Pbr {
        base: col.into(),
        rough: nb.math3("MULTIPLY_ADD", mottle, 0.25, 0.3).into(),
        metal: 0.9.into(),
        normal: bump.into(),
        emission: col.into(),
        strength: 0.0.into(),
        ..PBR
    });
    metal_glow(nb, b, 0.1, 0.6);
    nb.output(b);
    m
}

pub fn handle_mat(name: &str, handle: [f64; 4], grain: [f64; 4]) -> Mat {
    let m = nk::new_material(&format!("{name}_handle"), false);
    let nb: &Tree = &m;
    let co = nb.texcoord("Object");
    let (x, _, z) = nb.sep(co);
    let fibre = nb.smooth(0.42, 0.78, nb.noise(map(nb, co, [0.0; 3], [220.0, 220.0, 5.0]), 1.0, 4.0, 0.6));
    let side = nb.mixc(nb.math("MULTIPLY", fibre, 0.55), handle, dark(handle, 0.7));
    let ring = rings(nb, map(nb, co, [-0.004, 0.006, 0.0], [1.0, 1.0, 1.0]), "Z", RING_HANDLE);
    let mut endc = nb.mixc(ring, grain, dark(grain, 0.6));
    let top = nb.smooth(LENGTH - 0.008, LENGTH - 0.0045, z);
    let wedge = nb.math("MULTIPLY", top, nb.math("SUBTRACT", 1.0, nb.smooth(0.0007, 0.0014, nb.math1("ABSOLUTE", x))));
    endc = nb.mixc(wedge, endc, dark(grain, 0.28));
    let end = nb.math("MAXIMUM", top, nb.math("SUBTRACT", 1.0, nb.smooth(0.0012, 0.0035, z)));
    let col = nb.mixc(end, side, endc);
    let bump =
        nb.node("ShaderNodeBump").set("Strength", 0.12).set("Distance", 0.0003).set("Height", fibre).out("Normal");
    nb.output(nb.principled(Pbr {
        base: col.into(),
        rough: nb.mixf(end, 0.48, 0.78).into(),
        spec: 0.45.into(),
        normal: bump.into(),
        emission: col.into(),
        strength: FLOOR.into(),
        ..PBR
    }));
    m
}
