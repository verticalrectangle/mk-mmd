//! The compact cassette of the bedroom tech props (helper module, registers no builder): `build_cassette` makes the mesh in the frame of the `cassette_tape` prop, `cassette_materials` its materials. The `cassette_player` shows the same mesh standing in its bay.
use crate::graph::Tree;
use crate::ins;
use crate::kit::{self, Cols, Kit};
use crate::material::Mat;

const VC: &str = "vc";

/// The materials of the two meshes (see the module docstring), named `<prop>_<prefix><name>`: -> (vec![shell, window], vec![label, hub, tape, dark, steel]).
pub fn cassette_materials(k: &Kit, c: &Cols<4>, prefix: &str) -> (Vec<Mat>, Vec<Mat>) {
    let m = k.new_mat(&format!("{prefix}shell"));
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    m.setting("surface_render_method", "BLENDED");
    m.setting("use_backface_culling", false);
    m.setting("show_transparent_back", true);
    kit::principled(
        nt,
        out,
        ins!["Base Color" => c["smoke"], "Roughness" => 0.1, "Alpha" => 0.62, "Specular IOR Level" => 0.65, "Coat Weight" => 0.6, "Coat Roughness" => 0.04],
    );
    let shell = m;
    let m = k.new_mat(&format!("{prefix}window"));
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    m.setting("surface_render_method", "BLENDED");
    m.setting("use_backface_culling", true);
    m.setting("show_transparent_back", false);
    kit::principled(
        nt,
        out,
        ins!["Base Color" => c["glass"], "Roughness" => 0.04, "Alpha" => 0.1, "Specular IOR Level" => 0.7],
    );
    let window = m;
    let m = k.new_mat(&format!("{prefix}label"));
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let at = nt.node("ShaderNodeAttribute").prop("attribute_type", "GEOMETRY").prop("attribute_name", VC);
    let nz = nt.node("ShaderNodeTexNoise").set("Scale", 900.0).set("Detail", 3.0);
    let tc = nt.node("ShaderNodeTexCoord");
    nz.set("Vector", tc.out("Object"));
    let bump = nt.node("ShaderNodeBump").set("Strength", 0.05).set("Distance", 0.0002);
    bump.set("Height", nz.out("Fac"));
    let b = kit::principled(
        nt,
        out,
        ins!["Roughness" => 0.38, "Specular IOR Level" => 0.5, "Coat Weight" => 0.25, "Coat Roughness" => 0.15],
    );
    b.set("Base Color", at.out("Color"));
    b.set("Normal", bump.out("Normal"));
    let label = m;
    let hub = k.simple_mat(
        &format!("{prefix}hub"),
        c["hub"],
        ins!["Roughness" => 0.34, "Specular IOR Level" => 0.5, "Coat Weight" => 0.15],
    );
    let tape =
        k.simple_mat(&format!("{prefix}tape"), c["tape"], ins!["Roughness" => 0.45, "Specular IOR Level" => 0.35]);
    let dark =
        k.simple_mat(&format!("{prefix}dark"), c["floor"], ins!["Roughness" => 0.55, "Specular IOR Level" => 0.35]);
    let steel = k.simple_mat(
        &format!("{prefix}steel"),
        c["steel"],
        ins!["Roughness" => 0.28, "Metallic" => 0.85, "Specular IOR Level" => 0.6],
    );
    (vec![shell, window], vec![label, hub, tape, dark, steel])
}
