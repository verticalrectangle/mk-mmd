//! The festival speaker stack (`card = "library:speaker_stack"`): per cabinet k (bottom up) the objects `<name>_cab<k>_shell`, `_drivers` (the woofers, with the shape key `pump`), `_hardware` (rigging, handles, feet, the connector plate), `_ports` (a sub's slot ports), `_horn` (a top's horn), `_grille` (the wire mesh), and the hidden collider box `<name>_cab<k>_col`, under the root. Cabinets of one kind share their meshes, so all their cones pump together from one driver on the shared shape key.
use crate::graph::Tree;
use crate::ins;
use crate::kit::Kit;
use crate::material::Mat;

/// A Principled material of a colour role; a textured coating gets a fine noise bump (in the object's own space).
pub fn material(
    k: &Kit,
    role: &str,
    color: [f64; 4],
    rough: f64,
    metal: f64,
    spec: f64,
    coat: f64,
    sheen: f64,
    bump: Option<[f64; 2]>,
) -> Mat {
    let m = k.simple_mat(role, color, ins!["Roughness" => rough, "Metallic" => metal, "Coat Weight" => coat, "Specular IOR Level" => spec, "Sheen Weight" => sheen]);
    m.setting("diffuse_color", color);
    let Some(bump) = bump else { return m };
    let nt: &Tree = &m;
    let b = nt.get("Principled BSDF");
    let coord = nt.node("ShaderNodeTexCoord");
    let noise = nt.node("ShaderNodeTexNoise");
    noise.set("Scale", bump[0]);
    noise.set("Detail", 2.0);
    noise.set("Vector", coord.out("Object"));
    let bp = nt.node("ShaderNodeBump");
    bp.set("Strength", bump[1]);
    bp.set("Distance", 0.0004);
    bp.set("Height", noise.out("Fac"));
    b.set("Normal", bp.out("Normal"));
    m
}
