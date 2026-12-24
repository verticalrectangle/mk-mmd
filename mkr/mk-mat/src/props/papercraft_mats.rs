//! Materials of the wall papers (`paper_bunting`, `taped_papers`). A helper module: it registers no builder.
use std::f64::consts::PI;

use crate::graph::{In, Node, Out, Tree};
use crate::ins;
use crate::material::Mat;
use crate::nb::{PBR, Pbr};
use crate::nightkit as nk;
use crate::rgba;

/// `colour` mottled in soft clouds and flecked with lighter fibres (noise in the object's space).
pub fn fibre<'t>(nb: &'t Tree, p: Out, colour: Out, mottle: f64, fleck: f64) -> Out {
    let cloud = nb.math("SUBTRACT", nb.noise(p, 11.0, 3.0, 0.55), 0.5);
    let fibre = nb.smooth(0.62, 0.72, nb.noise(p, 140.0, 3.0, 0.55));
    let k = nb.math("ADD", nb.math3("MULTIPLY_ADD", cloud, mottle, 1.0), nb.math("MULTIPLY", fibre, fleck));
    nb.vscale(colour, k)
}

pub fn paper_bsdf<'t>(nb: &'t Tree, p: Out, colour: Out, rough: impl Into<In>) -> Node<'t> {
    let rough = rough.into();
    let bump = nb.with(
        "ShaderNodeBump",
        ins!["Strength" => 0.12, "Distance" => 0.0004, "Height" => nb.noise(p, 520.0, 3.0, 0.6)],
    );
    let b = nb.principled(Pbr {
        base: colour.into(),
        rough: rough.into(),
        spec: 0.25.into(),
        normal: bump.out("Normal").into(),
        ..PBR
    });
    b.set("Sheen Weight", 0.3);
    b.set("Sheen Roughness", 0.5);
    b
}

/// Coloured paper: the colour attribute `attr` of the mesh (per piece) on fibrous matte paper.
pub fn paper(name: &str, attr: &str, rough: f64) -> Mat {
    let m = nk::new_material(name, false);
    let nb: &Tree = &m;
    let p = nb.texcoord("Object");
    nb.output(paper_bsdf(nb, p, fibre(nb, p, nb.attr(attr), 0.1, 0.07), rough));
    m.setting("use_backface_culling", false);
    m.setting("diffuse_color", [0.8, 0.7, 0.6, 1.0]);
    m
}

/// A printed sheet: `image` over its UV on fibrous paper. `gloss` = (u0, v0, u1, v1, rough): a glossy window (an instant photo's picture) in the UV square.
pub fn printed(name: &str, image: &str, gloss: Option<[f64; 5]>, rough: f64) -> Mat {
    let m = nk::new_material(name, false);
    let nb: &Tree = &m;
    let uv = nb.node("ShaderNodeUVMap").prop("uv_map", "UVMap").out(0);
    let tex = nb
        .node("ShaderNodeTexImage")
        .image(image)
        .prop("interpolation", "Linear")
        .prop("extension", "EXTEND")
        .set("Vector", uv);
    let p = nb.texcoord("Object");
    let col = fibre(nb, p, tex.out("Color"), 0.05, 0.035);
    let mut r = In::from(rough);
    if let Some([u0, v0, u1, v1, rg]) = gloss {
        let (u, v, _) = nb.sep(uv);
        let inside = nb.math(
            "MULTIPLY",
            nb.math("MULTIPLY", nb.math("GREATER_THAN", u, u0), nb.math("LESS_THAN", u, u1)),
            nb.math("MULTIPLY", nb.math("GREATER_THAN", v, v0), nb.math("LESS_THAN", v, v1)),
        );
        r = In::from(nb.mixf(inside, rough, rg));
    }
    nb.output(paper_bsdf(nb, p, col, r));
    m.setting("use_backface_culling", false);
    m.setting("diffuse_color", [0.8, 0.8, 0.8, 1.0]);
    m
}

/// Masking tape: crepe paper (streaks across the strip, u across and v along in metres), a little see-through.
pub fn tape(name: &str, rgb: [f64; 3], alpha: f64) -> Mat {
    let m = nk::new_material(name, true);
    let nb: &Tree = &m;
    let uv = nb.node("ShaderNodeUVMap").prop("uv_map", "UVMap").out(0);
    let (u, v, _) = nb.sep(uv);
    let crepe = nb.noise(nb.comb(nb.math("MULTIPLY", u, 70.0), nb.math("MULTIPLY", v, 1500.0), 0.0), 1.0, 4.0, 0.6);
    let blot = nb.noise(nb.comb(nb.math("MULTIPLY", u, 180.0), nb.math("MULTIPLY", v, 180.0), 3.0), 1.0, 2.0, 0.5);
    let k = nb.math3("MULTIPLY_ADD", crepe, 0.12, nb.math3("MULTIPLY_ADD", blot, 0.05, 0.88));
    let col = nb.vscale(rgba(rgb, 1.0), k);
    let a = nb.math3("MULTIPLY_ADD", crepe, 0.1, alpha - 0.05);
    let bump = nb.node("ShaderNodeBump").set("Strength", 0.18).set("Distance", 0.0002).set("Height", crepe);
    nb.output(nb.principled(Pbr {
        base: col.into(),
        rough: 0.72.into(),
        spec: 0.3.into(),
        alpha: a.into(),
        normal: bump.out("Normal").into(),
        ..PBR
    }));
    m.setting("show_transparent_back", false);
    m.setting("diffuse_color", rgba(rgb, alpha));
    m
}

/// Jute twine: two plies twisted round the cord (the tube's UV: u along it in metres, v round it), fuzzy.
pub fn twine(name: &str, rgb: [f64; 3], pitch: f64) -> Mat {
    let m = nk::new_material(name, false);
    let nb: &Tree = &m;
    let uv = nb.node("ShaderNodeUVMap").prop("uv_map", "UVMap").out(0);
    let (u, v, _) = nb.sep(uv);
    let ph =
        nb.math("MULTIPLY", nb.math("ADD", nb.math("MULTIPLY", u, 1.0 / pitch), nb.math("MULTIPLY", v, 2.0)), 2.0 * PI);
    let ply = nb.smooth(-0.2, 0.9, nb.math1("SINE", ph));
    let fuzz = nb.noise(nb.texcoord("Object"), 900.0, 2.0, 0.5);
    let k = nb.math3("MULTIPLY_ADD", ply, 0.28, nb.math3("MULTIPLY_ADD", fuzz, 0.12, 0.7));
    let b =
        nb.principled(Pbr { base: nb.vscale(rgba(rgb, 1.0), k).into(), rough: 0.9.into(), spec: 0.25.into(), ..PBR });
    b.set("Sheen Weight", 0.5);
    b.set("Sheen Roughness", 0.4);
    nb.output(b);
    m.setting("diffuse_color", rgba(rgb, 1.0));
    m
}

pub fn plastic(name: &str, rgb: [f64; 3], rough: f64) -> Mat {
    let m = nk::new_material(name, false);
    let nb: &Tree = &m;
    nb.output(nb.principled(Pbr {
        base: rgba(rgb, 1.0).into(),
        rough: rough.into(),
        spec: 0.5.into(),
        coat: 0.5.into(),
        coat_rough: 0.1.into(),
        ..PBR
    }));
    m.setting("diffuse_color", rgba(rgb, 1.0));
    m
}
