//! sandbox_piano: a children's wooden sandbox with a toy grand piano and its bench in it, built procedurally (no downloaded model, no textures): the cartoon homage to a piano kept in a sandbox. Chunky and rounded in candy colours: stacked boards with rounded edges and triangular corner seats, bumpy sand, a grand on its plan (spine, bentside, tail) with the lid propped open on its stick over a gold plate and strings, a music desk, two octaves of chunky keys between cheek blocks, three turned legs and the pedal lyre going into the sand, and a padded bench. Numbers, roles and the card: sandbox_piano_layout.py; meshes: sandbox_piano_parts.py.
use super::electric_guitar_mats::{FLOOR, Finish, GLOW_HI, GLOW_LO, finish, metal_glow, principled};
use crate::graph::{Node, Tree};
use crate::ins;
use crate::kit::Cols;
use crate::material::Mat;
use crate::nightkit::new_material;
use crate::rgba;

const GRAIN_DEPTH: f64 = 0.16;

/// A faint wood grain: the colour darkened along streaks of a noise stretched by `scale` (object space).
pub fn grain<'t>(nb: &'t Tree, b: Node<'t>, colour: [f64; 3], scale: [f64; 3], depth: f64) {
    let p = nb.with("ShaderNodeMapping", ins!["Vector" => nb.texcoord("Object"), "Scale" => scale]).out(0);
    let g = nb.noise(p, 1.0, 5.0, 0.62);
    let col = nb.mixc(nb.smooth(0.35, 0.75, g), rgba(colour, 1.0), rgba(colour.map(|c| (1.0 - depth) * c), 1.0));
    b.set("Base Color", col);
    b.set("Emission Color", nb.mixc_with(1.0, col, [FLOOR, FLOOR, FLOOR, 1.0], "MULTIPLY", true));
    b.set("Emission Strength", 1.0);
}

/// Sand: fine grains of lighter and darker colour, a light grain here and there, a coarser mottle, and the bump the grains make.
pub fn sand<'t>(nb: &'t Tree, b: Node<'t>, colour: [f64; 3]) {
    let co = nb.texcoord("Object");
    let fine = nb.noise(co, 900.0, 2.0, 0.6);
    let mottle = nb.noise(co, 6.0, 3.0, 0.5);
    let grains = nb.node("ShaderNodeMapping").set("Vector", co).set("Scale", [260.0, 260.0, 260.0]).out(0);
    let speck = nb.math("GREATER_THAN", nb.white(grains, "3D"), 0.93);
    let mut tone = nb.math3("MULTIPLY_ADD", fine, 0.3, 0.84);
    tone = nb.math3("MULTIPLY_ADD", mottle, 0.12, nb.math("SUBTRACT", tone, 0.06));
    tone = nb.math3("MULTIPLY_ADD", speck, 0.18, tone);
    let col = nb.mixc_with(1.0, rgba(colour, 1.0), nb.comb(tone, tone, tone), "MULTIPLY", true);
    b.set("Base Color", col);
    b.set("Emission Color", nb.mixc_with(1.0, col, [FLOOR, FLOOR, FLOOR, 1.0], "MULTIPLY", true));
    b.set("Emission Strength", 1.0);
    b.set(
        "Normal",
        nb.node("ShaderNodeBump").set("Strength", 0.35).set("Distance", 0.002).set("Height", fine).out("Normal"),
    );
}

/// Role: roughness, metallic, further Principled inputs.
const FINISH: &[Finish] = &[
    ("wood", 0.55, 0.0, &[("Coat Weight", 0.25), ("Coat Roughness", 0.3)]),
    ("seats", 0.38, 0.0, &[("Coat Weight", 0.4), ("Coat Roughness", 0.2)]),
    ("sand", 0.95, 0.0, &[("Specular IOR Level", 0.15)]),
    ("piano", 0.3, 0.0, &[("Coat Weight", 0.8), ("Coat Roughness", 0.16)]),
    ("lid", 0.3, 0.0, &[("Coat Weight", 0.8), ("Coat Roughness", 0.16)]),
    ("inside", 0.5, 0.0, &[("Coat Weight", 0.3), ("Coat Roughness", 0.2)]),
    ("plate", 0.3, 1.0, &[]),
    ("trim", 0.34, 0.0, &[("Coat Weight", 0.6), ("Coat Roughness", 0.18)]),
    ("keys_white", 0.28, 0.0, &[("Coat Weight", 0.5), ("Coat Roughness", 0.16)]),
    ("keys_black", 0.28, 0.0, &[("Coat Weight", 0.6), ("Coat Roughness", 0.14)]),
    ("bench", 0.85, 0.0, &[("Sheen Weight", 0.8), ("Sheen Roughness", 0.4), ("Specular IOR Level", 0.25)]),
    ("bench_wood", 0.3, 0.0, &[("Coat Weight", 0.6), ("Coat Roughness", 0.16)]),
];

/// `<name>_<role>`; `col` holds the colour of each role.
pub fn role(name: &str, role: &str, col: &Cols<3>) -> Mat {
    let &(_, rough, metal, extra) = finish(FINISH, role);
    let m = new_material(&format!("{name}_{role}"), false);
    let nb: &Tree = &m;
    let colour = col[role];
    let b = principled(nb, colour, rough, metal, extra);
    nb.output(b);
    match role {
        "wood" => grain(nb, b, colour, [2.5, 2.5, 70.0], GRAIN_DEPTH),
        "inside" => grain(nb, b, colour, [40.0, 1.2, 40.0], GRAIN_DEPTH),
        "sand" => sand(nb, b, colour),
        "plate" => metal_glow(nb, b, GLOW_LO, GLOW_HI),
        _ => {}
    }
    m
}
