//! colorbar_card: a TV colour-bar test card as a printed card (`card = "library:colorbar_card"`).
use crate::graph::Tree;
use crate::ins;
use crate::material::Mat;
use crate::nb::{PBR, Pbr};
use crate::nightkit as nk;
use crate::rgba;

/// A printed face: the picture on a satin card, a faint paper tooth in the bump.
pub fn print(name: &str, img: &str) -> Mat {
    let m = nk::new_material(name, false);
    let nb: &Tree = &m;
    let uv = nb.node("ShaderNodeUVMap").prop("uv_map", "UVMap");
    let tex = nb
        .node("ShaderNodeTexImage")
        .image(img)
        .prop("interpolation", "Linear")
        .prop("extension", "EXTEND")
        .set("Vector", uv.out(0));
    let bump = nb.with(
        "ShaderNodeBump",
        ins!["Strength" => 0.05, "Distance" => 0.0003, "Height" => nb.noise(nb.texcoord("Object"), 1500.0, 3.0, 0.6)],
    );
    nb.output(nb.principled(Pbr {
        base: tex.out("Color").into(),
        rough: 0.42.into(),
        spec: 0.4.into(),
        normal: bump.out("Normal").into(),
        ..PBR
    }));
    m.setting("diffuse_color", [0.8, 0.8, 0.8, 1.0]);
    m
}

/// The card's cut edge: cream paper, matte.
pub fn edge(name: &str, colour: [f64; 3]) -> Mat {
    let m = nk::new_material(name, false);
    let nb: &Tree = &m;
    nb.output(nb.principled(Pbr { base: rgba(colour, 1.0).into(), rough: 0.85.into(), spec: 0.25.into(), ..PBR }));
    m.setting("diffuse_color", rgba(colour, 1.0));
    m
}
