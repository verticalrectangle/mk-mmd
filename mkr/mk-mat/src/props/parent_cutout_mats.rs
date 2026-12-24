//! Materials of the picture-book parent cut-outs (parent_cutout). A helper module: it registers no builder.
use crate::graph::Tree;
use crate::ins;
use crate::material::Mat;
use crate::nb::{PBR, Pbr};
use crate::nightkit as nk;
use crate::rgba;

/// A paper or card material: `colour` (linear RGB) on the faces, `edge` on the cut edge, `back` on the face that looks along +y (default the colour).
pub fn paper(
    name: &str,
    colour: [f64; 3],
    edge: [f64; 3],
    back: Option<[f64; 3]>,
    rough: f64,
    mottle: f64,
    fleck: f64,
    grain: f64,
) -> Mat {
    let m = nk::new_material(name, false);
    let nb: &Tree = &m;
    let p = nb.texcoord("Object");
    let (_nx, ny, _nz) = nb.sep(nb.texcoord("Normal"));
    let side = nb.math("SUBTRACT", 1.0, nb.smooth(0.35, 0.75, nb.math1("ABSOLUTE", ny)));
    let behind = nb.smooth(0.3, 0.7, ny);
    let cloud = nb.math("SUBTRACT", nb.noise(p, 7.0, 4.0, 0.6), 0.5);
    let fibre = nb.smooth(0.62, 0.7, nb.noise(p, 90.0, 3.0, 0.55));
    let k = nb.math(
        "ADD",
        nb.math("MULTIPLY", cloud, 2.0 * mottle),
        nb.math("ADD", nb.math("MULTIPLY", fibre, fleck), 1.0),
    );
    let face = nb.mixc(behind, rgba(colour, 1.0), rgba(back.unwrap_or(colour), 1.0));
    let col = nb.mixc(side, nb.vscale(face, k), rgba(edge, 1.0));
    let bump = nb.with(
        "ShaderNodeBump",
        ins!["Strength" => grain, "Distance" => 0.0006, "Height" => nb.noise(p, 380.0, 4.0, 0.6)],
    );
    let b = nb.principled(Pbr {
        base: col.into(),
        rough: rough.into(),
        spec: 0.22.into(),
        normal: bump.out("Normal").into(),
        ..PBR
    });
    b.set("Sheen Weight", 0.35);
    b.set("Sheen Roughness", 0.5);
    nb.output(b);
    m.setting("diffuse_color", rgba(colour, 1.0));
    m
}

/// The paper fasteners: brass, a soft polish, a faint glow of their own so they read in shade.
pub fn brass(name: &str, colour: [f64; 3]) -> Mat {
    let m = nk::new_material(name, false);
    let nb: &Tree = &m;
    let b = nb.principled(Pbr {
        base: rgba(colour, 1.0).into(),
        rough: 0.3.into(),
        metal: 1.0.into(),
        emission: rgba(colour, 1.0).into(),
        strength: 0.12.into(),
        ..PBR
    });
    nb.output(b);
    m.setting("diffuse_color", rgba(colour, 1.0));
    m
}

/// A drop shadow: flat `colour` (linear RGB) at `strength` of the image's value, the rest see-through, and nothing seen from behind (Cycles ignores backface culling: the shader drops its back face); blended.
pub fn shadow(name: &str, image: &str, colour: [f64; 3], strength: f64) -> Mat {
    let m = nk::new_material(name, true);
    let nb: &Tree = &m;
    let uv = nb.node("ShaderNodeUVMap").prop("uv_map", "UVMap");
    let tex = nb
        .node("ShaderNodeTexImage")
        .image(image)
        .prop("interpolation", "Linear")
        .prop("extension", "CLIP")
        .set("Vector", uv.out(0));
    let front = nb.math("SUBTRACT", 1.0, nb.geometry("Backfacing"));
    let a = nb.math("MULTIPLY", nb.math("MULTIPLY", tex.out("Color"), strength), front);
    nb.output(nb.mix_shader(a, nb.transparent(), nb.emission(rgba(colour, 1.0), 1.0)));
    m.setting("show_transparent_back", false);
    m.setting("diffuse_color", rgba(colour, strength));
    m
}

/// A card in `colour` whose cut edge is a tenth lighter plus `lift` (the paper street, room, tree, toy and office).
pub fn card(name: &str, colour: [f64; 3], lift: f64) -> Mat {
    paper(name, colour, colour.map(|v| f64::min(1.0, 1.1 * v + lift)), None, 0.88, 0.09, 0.10, 0.18)
}
