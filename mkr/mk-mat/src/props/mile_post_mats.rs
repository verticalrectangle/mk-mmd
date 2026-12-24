//! Materials of the mile post (Blender side), node trees built with the night kit's node builder (`sets/nightkit.NB`). Every colour is an RGB node fed by a colour role (mile_post_layout.ROLES, resolved from the palette on every build) and every shape of the weathering is a mask of the object's own coordinates (Texture Coordinate Object / Normal, no object set), a noise, or the post's `mk_check` attribute: the node trees, their node names and the material names are the same whatever the palette, so a palette breath only drives colours.
use crate::graph::{Node, Out, Tree};
use crate::kit::Cols;
use crate::material::Mat;
use crate::nb::{PBR, Pbr};
use crate::nightkit as nk;
use crate::tint;

const POST_H: f64 = 1.3;
const GRIME_Z: f64 = 0.42;
const FOOT_Z: f64 = 0.18;
const FLOOR: f64 = 0.06;
const CH_PITCH: f64 = 0.0254;
const CH_T: f64 = 0.004064;
const CH_A: f64 = 0.044449999999999996;
const CH_HOLE: f64 = 0.009524999999999999;
const SHEET: f64 = 0.22;

/// An RGB node holding a role's colour: the value a palette breath drives.
pub fn rgb<'t, const N: usize>(nb: &'t Tree, colour: [f64; N]) -> Out {
    let n = nb.node("ShaderNodeRGB");
    n.set_out(0, tint(colour, |v| v));
    n.out(0)
}

/// A colour socket times k (a darker or lighter shade of a role's colour).
pub fn scale<'t>(nb: &'t Tree, c: Out, k: f64) -> Out {
    nb.mixc_with(1.0, c, [k, k, k, 1.0], "MULTIPLY", false)
}

pub fn glow<'t>(b: Node<'t>, _nb: &'t Tree, colour: Out, k: f64) {
    b.set("Emission Color", colour);
    b.set("Emission Strength", k);
}

pub fn post_rr(name: &str, col: &Cols<4>) -> Mat {
    let m = nk::new_material(&format!("{name}_post"), false);
    let nb: &Tree = &m;
    let p = nb.texcoord("Object");
    let (_x, _y, z) = nb.sep(p);
    let (_nx, _ny, nz) = nb.sep(nb.texcoord("Normal"));
    let paint = rgb(nb, col["post"]);
    let wood = rgb(nb, col["wood"]);
    let grime = rgb(nb, col["grime"]);
    let foot = rgb(nb, col["foot"]);
    let grain = nb.noise(nb.vmath("MULTIPLY", p, [70.0, 70.0, 2.2]), 1.0, 6.0, 0.62);
    let blot = nb.noise(p, 7.5, 5.0, 0.58);
    let up = nb.smooth(0.3, 0.7, nz);
    let low = nb.math("SUBTRACT", 1.0, nb.smooth(0.0, 1.1, z));
    let edge =
        nb.math("SUBTRACT", 0.655, nb.math("ADD", nb.math("MULTIPLY", low, 0.07), nb.math("MULTIPLY", up, 0.09)));
    let loss = nb.smooth(0.0, 0.025, nb.math("SUBTRACT", nb.math("ADD", blot, nb.math("MULTIPLY", grain, 0.05)), edge));
    let mut painted = nb.mixc(nb.math("MULTIPLY", grain, 0.3), paint, scale(nb, paint, 0.86));
    let streak = nb.noise(nb.vmath("MULTIPLY", p, [16.0, 16.0, 0.8]), 1.0, 3.0, 0.55);
    let weather = nb.math("ADD", nb.remap(streak, 0.5, 0.8, 0.0, 0.22, true), nb.math("MULTIPLY", up, 0.35));
    painted = nb.mixc(weather, painted, wood);
    let runs = nb.math("MULTIPLY", nb.remap(streak, 0.55, 0.85, 0.0, 0.45, true), nb.smooth(0.55, POST_H, z));
    painted = nb.mixc(runs, painted, grime);
    let bare = nb.mixc(grain, scale(nb, wood, 0.78), scale(nb, wood, 1.12));
    let mut base = nb.mixc(loss, painted, bare);
    let splash = nb.noise(p, 23.0, 4.0, 0.6);
    let dirt = nb.math(
        "MULTIPLY",
        nb.math("SUBTRACT", 1.0, nb.smooth(0.04, GRIME_Z, nb.math("ADD", z, nb.math("MULTIPLY", splash, 0.12)))),
        nb.remap(splash, 0.3, 0.75, 0.25, 0.75, true),
    );
    base = nb.mixc(dirt, base, grime);
    let rag = nb.noise(p, 40.0, 3.0, 0.5);
    let tar = nb.math(
        "SUBTRACT",
        1.0,
        nb.smooth(
            FOOT_Z - 0.004,
            FOOT_Z + 0.004,
            nb.math("ADD", z, nb.math("MULTIPLY", nb.math("SUBTRACT", rag, 0.5), 0.03)),
        ),
    );
    base = nb.mixc(tar, base, scale(nb, foot, 1.0));
    let check = nb.smooth(0.15, 0.9, nb.attr_of("mk_check", "Fac", "GEOMETRY"));
    base = nb.mixc(check, base, scale(nb, wood, 0.22));
    let mut rough = nb.mixf(loss, 0.52, 0.86);
    rough = nb.mixf(tar, rough, 0.38);
    let h = nb.math("ADD", nb.math("MULTIPLY", grain, 0.5), nb.math("MULTIPLY", nb.math("SUBTRACT", 1.0, loss), 0.6));
    let bump = nb.node("ShaderNodeBump").set("Strength", 0.22).set("Distance", 0.0006).set("Height", h).out("Normal");
    let b =
        nb.principled(Pbr { base: base.into(), rough: rough.into(), spec: 0.45.into(), normal: bump.into(), ..PBR });
    glow(b, nb, base, FLOOR);
    nb.output(b);
    m
}

pub fn plate_rr(name: &str, col: &Cols<4>) -> Mat {
    let m = nk::new_material(&format!("{name}_plate"), false);
    let nb: &Tree = &m;
    let p = nb.texcoord("Object");
    let iron = rgb(nb, col["plate"]);
    let rust = rgb(nb, col["grime"]);
    let cast = nb.noise(p, 420.0, 3.0, 0.6);
    let mottle = nb.noise(p, 38.0, 4.0, 0.55);
    let mut base = nb.mixc(nb.math("MULTIPLY", mottle, 0.3), iron, scale(nb, iron, 1.3));
    let speck = nb.smooth(0.68, 0.76, nb.noise(p, 95.0, 4.0, 0.6));
    base = nb.mixc(nb.math("MULTIPLY", speck, 0.5), base, rust);
    let bump =
        nb.node("ShaderNodeBump").set("Strength", 0.12).set("Distance", 0.0004).set("Height", cast).out("Normal");
    let b = nb.principled(Pbr {
        base: base.into(),
        rough: nb.remap(mottle, 0.3, 0.7, 0.55, 0.72, true).into(),
        spec: 0.3.into(),
        normal: bump.into(),
        ..PBR
    });
    glow(b, nb, base, FLOOR);
    nb.output(b);
    m
}

pub fn numerals_rr(name: &str, col: &Cols<4>) -> Mat {
    let m = nk::new_material(&format!("{name}_numerals"), false);
    let nb: &Tree = &m;
    let p = nb.texcoord("Object");
    let (_nx, ny, _nz) = nb.sep(nb.texcoord("Normal"));
    let paint = rgb(nb, col["numerals"]);
    let iron = rgb(nb, col["plate"]);
    let top = nb.smooth(0.9, 0.99, nb.math1("ABSOLUTE", ny));
    let rub = nb.smooth(0.7, 0.78, nb.noise(p, 140.0, 3.0, 0.6));
    let base = nb.mixc(nb.math("MULTIPLY", nb.math("MULTIPLY", top, rub), 0.85), paint, iron);
    let b = nb.principled(Pbr { base: base.into(), rough: 0.46.into(), spec: 0.5.into(), ..PBR });
    glow(b, nb, base, FLOOR);
    nb.output(b);
    m
}

pub fn galvanised(name: &str, col: &Cols<3>) -> Mat {
    let m = nk::new_material(&format!("{name}_post"), false);
    let nb: &Tree = &m;
    let p = nb.texcoord("Object");
    let (x, y, z) = nb.sep(p);
    let steel = rgb(nb, col["post"]);
    let cells = nb.voronoi(nb.vmath("MULTIPLY", p, [1.0, 1.0, 0.55]), 70.0, 1.0, "F1", "EUCLIDEAN", "Color", "3D");
    let spangle = nb.node("ShaderNodeSeparateColor").set(0, cells).out(0);
    let mut base = nb.mixc(spangle, scale(nb, steel, 0.88), scale(nb, steel, 1.1));
    let dz = nb.math("MULTIPLY", nb.math("SUBTRACT", nb.math1("FRACT", nb.math("DIVIDE", z, CH_PITCH)), 0.5), CH_PITCH);
    let d = nb.vlen(nb.comb(x, dz, 0.0));
    let web = nb.math(
        "SUBTRACT",
        1.0,
        nb.smooth(0.9 * CH_T, 1.3 * CH_T, nb.math1("ABSOLUTE", nb.math("ADD", y, 0.5 * (CH_A - CH_T)))),
    );
    let hole = nb.math(
        "MULTIPLY",
        web,
        nb.math("SUBTRACT", 1.0, nb.smooth(0.5 * CH_HOLE - 0.0004, 0.5 * CH_HOLE + 0.0004, d)),
    );
    base = nb.mixc(hole, base, scale(nb, steel, 0.03));
    let rough = nb.mixf(hole, nb.remap(spangle, 0.0, 1.0, 0.26, 0.42, true), 1.0);
    let b = nb.principled(Pbr {
        base: base.into(),
        rough: rough.into(),
        metal: nb.mixf(hole, 0.85, 0.0).into(),
        spec: 0.5.into(),
        ..PBR
    });
    glow(b, nb, base, FLOOR);
    nb.output(b);
    m
}

pub fn aluminium(name: &str, col: &Cols<3>) -> Mat {
    let m = nk::new_material(&format!("{name}_back"), false);
    let nb: &Tree = &m;
    let p = nb.texcoord("Object");
    let metal = rgb(nb, col["post"]);
    let brushed = nb.noise(nb.vmath("MULTIPLY", p, [900.0, 30.0, 30.0]), 1.0, 2.0, 0.5);
    let b = nb.principled(Pbr {
        base: scale(nb, metal, 1.12).into(),
        rough: nb.remap(brushed, 0.3, 0.7, 0.3, 0.42, true).into(),
        metal: 0.9.into(),
        spec: 0.5.into(),
        ..PBR
    });
    glow(b, nb, metal, FLOOR);
    nb.output(b);
    m
}

/// Retroreflective sign sheeting: a satin face with the faint sparkle of its prisms, glowing SHEET of its colour.
pub fn sheeting(name: &str, key: &str, colour: [f64; 3]) -> Mat {
    let m = nk::new_material(&format!("{name}_{key}"), false);
    let nb: &Tree = &m;
    let p = nb.texcoord("Object");
    let c = rgb(nb, colour);
    let fine = nb.noise(p, 900.0, 2.0, 0.5);
    let b = nb.principled(Pbr {
        base: c.into(),
        rough: nb.remap(fine, 0.3, 0.7, 0.36, 0.48, true).into(),
        spec: 0.4.into(),
        coat: 0.12.into(),
        coat_rough: 0.2.into(),
        ..PBR
    });
    glow(b, nb, c, SHEET);
    nb.output(b);
    m
}
