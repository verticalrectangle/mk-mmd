//! The dinner plate (`card = "library:dinner_plate"`): a glazed ceramic plate, 0.27 m across, with stylised veggies on it. Objects under the root: `<name>_plate` and, unless `veggies = false`, `<name>_veggies` (florets, carrot coins, peas, a cherry tomato).
use crate::graph::Tree;
use crate::kit::Cols;
use crate::material::Mat;
use crate::nb::{PBR, Pbr};
use crate::nightkit as nk;
use crate::tint;

const BAND: [f64; 2] = [0.1135, 0.1235];
const EDGE: f64 = 0.0005;
const LINE: [f64; 2] = [0.1062, 0.0007];

pub fn plate(name: &str, col: &Cols<4>) -> Mat {
    let m = nk::new_material(&format!("{name}_plate"), false);
    let nb: &Tree = &m;
    let (x, y, z) = nb.sep(nb.texcoord("Object"));
    let r = nb.vlen(nb.comb(x, y, 0.0));
    let nz = nb.sep(nb.texcoord("Normal")).2;
    let band =
        nb.math("SUBTRACT", nb.smooth(BAND[0] - EDGE, BAND[0] + EDGE, r), nb.smooth(BAND[1] - EDGE, BAND[1] + EDGE, r));
    let line = nb.math(
        "SUBTRACT",
        1.0,
        nb.smooth(LINE[1] - 0.5 * EDGE, LINE[1] + 0.5 * EDGE, nb.math1("ABSOLUTE", nb.math("SUBTRACT", r, LINE[0]))),
    );
    let paint = nb.math("MULTIPLY", nb.math("MAXIMUM", band, line), nb.smooth(0.3, 0.6, nz));
    let mut colour = nb.mixc(paint, col["plate"], col["band"]);
    let bare = nb.math(
        "MULTIPLY",
        nb.math("SUBTRACT", 1.0, nb.smooth(0.0008, 0.0016, z)),
        nb.smooth(0.5, 0.8, nb.math("MULTIPLY", nz, -1.0)),
    );
    colour = nb.mixc(bare, colour, tint(col["plate"], |c: f64| 0.8 * c));
    let b = nb.principled(Pbr {
        base: colour.into(),
        rough: nb.mixf(bare, 0.12, 0.8).into(),
        coat: nb.mixf(bare, 0.7, 0.0).into(),
        coat_rough: 0.05.into(),
        spec: 0.5.into(),
        ..PBR
    });
    nb.output(b);
    m.setting("diffuse_color", col["plate"]);
    m
}

pub fn floret(name: &str, col: &Cols<4>) -> Mat {
    let m = nk::new_material(&format!("{name}_floret"), false);
    let nb: &Tree = &m;
    let p = nb.texcoord("Object");
    let buds = nb.voronoi(p, 420.0, 1.0, "F1", "EUCLIDEAN", "Distance", "3D");
    let tone = nb.remap(nb.noise(p, 90.0, 2.0, 0.5), 0.3, 0.7, 0.75, 1.15, true);
    let colour = nb.mixc_with(1.0, col["floret"], nb.comb(tone, tone, tone), "MULTIPLY", true);
    let b = nb.principled(Pbr {
        base: colour.into(),
        rough: 0.6.into(),
        spec: 0.35.into(),
        normal: nb.node("ShaderNodeBump").set("Strength", 0.6).set("Distance", 0.0006).set("Height", buds).into(),
        ..PBR
    });
    nb.output(b);
    m.setting("diffuse_color", col["floret"]);
    m
}

pub fn plain(name: &str, role: &str, colour: [f64; 4], rough: f64, coat: f64, through: f64) -> Mat {
    let m = nk::new_material(&format!("{name}_{role}"), false);
    let nb: &Tree = &m;
    let tone = nb.remap(nb.noise(nb.texcoord("Object"), 160.0, 2.0, 0.5), 0.3, 0.7, 0.92, 1.06, true);
    let c = nb.mixc_with(1.0, colour, nb.comb(tone, tone, tone), "MULTIPLY", true);
    let b = nb.principled(Pbr {
        base: c.into(),
        rough: rough.into(),
        coat: coat.into(),
        coat_rough: 0.08.into(),
        spec: 0.5.into(),
        ..PBR
    });
    nb.output(if through != 0.0 {
        nb.mix_shader(through, b, nb.node("ShaderNodeBsdfTranslucent").set("Color", c))
    } else {
        b
    });
    m.setting("diffuse_color", colour);
    m
}

pub fn coin(name: &str, col: &Cols<4>) -> Mat {
    let m = nk::new_material(&format!("{name}_coin"), false);
    let nb: &Tree = &m;
    let rel = nb.sep(nb.texcoord("UV")).0;
    let b = nb.principled(Pbr {
        base: super::giant_carrot_mats::flesh_colour(nb, rel, col).into(),
        rough: 0.38.into(),
        coat: 0.25.into(),
        coat_rough: 0.2.into(),
        spec: 0.5.into(),
        ..PBR
    });
    nb.output(b);
    m.setting("diffuse_color", col["flesh"]);
    m
}
