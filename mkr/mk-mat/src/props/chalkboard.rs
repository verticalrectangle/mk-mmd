//! chalkboard: a school chalkboard on an A-frame easel, built procedurally (no downloaded model, no textures): rounded wooden legs splayed like an A, the back leg hinged at the top, a crossbar, the ledge with its chalk tray holding a white and a pink chalk stick, a stub and a felt eraser, and the green-black slate in a rounded wooden frame leaning back on the legs, faint chalk dust on it. Option `drawing` = "noughts" draws a game of noughts and crosses on the slate in chalk. Numbers, meshes, the drawing and the card: chalkboard_layout.py.
use super::electric_guitar_mats::{FLOOR, Finish, finish, principled};
use crate::graph::{Node, Out, Tree};
use crate::ins;
use crate::kit::Cols;
use crate::material::Mat;
use crate::nightkit as nk;
use crate::nightkit::new_material;
use crate::rgba;

const DUST: f64 = 0.1;

pub fn glow<'t>(nb: &'t Tree, b: Node<'t>, col: Out) {
    b.set("Base Color", col);
    b.set("Emission Color", nb.mixc_with(1.0, col, [FLOOR, FLOOR, FLOOR, 1.0], "MULTIPLY", true));
    b.set("Emission Strength", 1.0);
}

/// The slate: dust clouds (a soft large noise) and wiped streaks (a noise stretched across the board) toward the chalk's colour, and a faint mottle.
pub fn slate<'t>(nb: &'t Tree, b: Node<'t>, colour: [f64; 3], chalk: [f64; 3]) {
    let co = nb.texcoord("Object");
    let clouds = nb.smooth(0.56, 0.8, nb.noise(co, 3.2, 4.0, 0.55));
    let wiped = nb.node("ShaderNodeMapping").set("Vector", co).set("Scale", [1.2, 14.0, 14.0]).out(0);
    let streaks = nb.smooth(0.55, 0.8, nb.noise(wiped, 2.0, 3.0, 0.6));
    let dust = nb.math(
        "MINIMUM",
        nb.math("ADD", nb.math("MULTIPLY", clouds, DUST), nb.math("MULTIPLY", streaks, 0.6 * DUST)),
        1.0,
    );
    let mottle = nb.math3("MULTIPLY_ADD", nb.noise(co, 40.0, 2.0, 0.5), 0.12, 0.94);
    let base = nb.mixc_with(1.0, rgba(colour, 1.0), nb.comb(mottle, mottle, mottle), "MULTIPLY", true);
    glow(nb, b, nb.mixc(dust, base, rgba(chalk, 1.0)));
}

/// A faint wood grain along the parts (a noise stretched along Z and, more weakly, X).
pub fn grain<'t>(nb: &'t Tree, b: Node<'t>, colour: [f64; 3]) {
    let p = nb.with("ShaderNodeMapping", ins!["Vector" => nb.texcoord("Object"), "Scale" => [8.0, 60.0, 2.0]]).out(0);
    let g = nb.smooth(0.35, 0.75, nb.noise(p, 1.0, 5.0, 0.62));
    glow(nb, b, nb.mixc(g, rgba(colour, 1.0), rgba(colour.map(|c| 0.84 * c), 1.0)));
}

/// Dry chalk: a fine speckle of the colour and its bump.
pub fn powder<'t>(nb: &'t Tree, b: Node<'t>, colour: [f64; 3]) {
    let co = nb.texcoord("Object");
    let fine = nb.noise(co, 700.0, 2.0, 0.6);
    let tone = nb.math3("MULTIPLY_ADD", fine, 0.16, 0.9);
    glow(nb, b, nb.mixc_with(1.0, rgba(colour, 1.0), nb.comb(tone, tone, tone), "MULTIPLY", true));
    b.set(
        "Normal",
        nb.node("ShaderNodeBump").set("Strength", 0.3).set("Distance", 0.0006).set("Height", fine).out("Normal"),
    );
}

/// The chalk strokes: the chalk's colour, their alpha broken by a fine noise (dry chalk dragged over the slate).
pub fn line(name: &str, colour: [f64; 3]) -> Mat {
    let m = nk::new_material(&format!("{name}_chalk_line"), false);
    let nb: &Tree = &m;
    m.setting("surface_render_method", "DITHERED");
    let grit = nb.noise(nb.texcoord("Object"), 420.0, 3.0, 0.7);
    let alpha = nb.math("MULTIPLY", nb.smooth(0.3, 0.55, grit), 0.92);
    let b = principled(nb, colour, 0.95, 0.0, &[("Specular IOR Level", 0.1)]);
    b.set("Alpha", alpha);
    b.set("Emission Strength", 0.35);
    nb.output(b);
    m
}

/// Role: roughness, metallic, further Principled inputs.
const FINISH: &[Finish] = &[
    ("slate", 0.82, 0.0, &[("Specular IOR Level", 0.3)]),
    ("wood", 0.45, 0.0, &[("Coat Weight", 0.35), ("Coat Roughness", 0.25)]),
    ("chalk", 0.95, 0.0, &[("Specular IOR Level", 0.1)]),
    ("chalk_pink", 0.95, 0.0, &[("Specular IOR Level", 0.1)]),
    ("felt", 1.0, 0.0, &[("Sheen Weight", 0.7), ("Sheen Roughness", 0.5), ("Specular IOR Level", 0.1)]),
    ("eraser", 0.35, 0.0, &[("Coat Weight", 0.5), ("Coat Roughness", 0.2)]),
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
        "slate" => slate(nb, b, colour, col["chalk"]),
        "wood" | "eraser" => grain(nb, b, colour),
        "chalk" | "chalk_pink" => powder(nb, b, colour),
        _ => {}
    }
    m
}
