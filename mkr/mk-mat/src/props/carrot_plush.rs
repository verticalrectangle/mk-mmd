//! The carrot plush (`card = "library:carrot_plush"`): a soft toy carrot with an embroidered face, held to a side or a chest. Objects under the root: `<name>_body` (minky, five gores), `<name>_leaves` (three stuffed felt leaves), and the graphic layers (tagged `mk_form_exempt`) `<name>_face` (eyes, highlights, smile), `<name>_cheeks` and `<name>_stitches` (the leaves' midribs).
use crate::graph::Tree;
use crate::ins;
use crate::material::Mat;
use crate::nb::{PBR, Pbr};
use crate::nightkit as nk;
use crate::tint;

const FABRIC: &[(&str, [f64; 5])] = &[
    ("body", [0.78, 0.8, 0.3, 0.35, 0.25]),
    ("leaf", [0.92, 0.35, 0.55, 0.5, 0.15]),
    ("cheek", [0.95, 0.2, 0.6, 0.4, 0.1]),
];
const THREAD: &[(&str, [f64; 3])] =
    &[("face", [0.5, 0.15, 0.5]), ("shine", [0.4, 0.4, 1.0]), ("stitch", [0.45, 0.4, 1.0])];

pub fn fabric(name: &str, role: &str, colour: [f64; 4]) -> Mat {
    let row = FABRIC.iter().find(|r| r.0 == role).unwrap_or_else(|| panic!("no fabric {role:?}"));
    let [rough, sheen, sheen_rough, bump, spec] = row.1;
    let m = nk::new_material(&format!("{name}_{role}"), false);
    let nb: &Tree = &m;
    let pile = nb.noise(nb.texcoord("Object"), 900.0, 4.0, 0.7);
    let tone = nb.remap(nb.noise(nb.texcoord("Object"), 35.0, 2.0, 0.5), 0.3, 0.7, 0.9, 1.06, true);
    let col = nb.mixc_with(1.0, colour, nb.comb(tone, tone, tone), "MULTIPLY", true);
    let b = nb.principled(Pbr {
        base: col.into(),
        rough: rough.into(),
        spec: spec.into(),
        normal: nb.node("ShaderNodeBump").set("Strength", bump).set("Distance", 0.0004).set("Height", pile).into(),
        ..PBR
    });
    b.set("Sheen Weight", sheen);
    b.set("Sheen Roughness", sheen_rough);
    b.set("Sheen Tint", tint(colour, |c: f64| 0.5 + 0.5 * c));
    nb.output(b);
    m.setting("diffuse_color", colour);
    m
}

/// Satin stitches: fine threads (bands across the object's x), a soft sheen along them.
pub fn thread(name: &str, role: &str, colour: [f64; 4]) -> Mat {
    let row = THREAD.iter().find(|r| r.0 == role).unwrap_or_else(|| panic!("no thread {role:?}"));
    let [rough, sheen, shade] = row.1;
    let m = nk::new_material(&format!("{name}_{role}"), false);
    let nb: &Tree = &m;
    let bands = nb
        .with(
            "ShaderNodeTexWave",
            ins!["Vector" => nb.texcoord("Object"), "Scale" => 260.0, "Distortion" => 1.5, "Detail" => 1.0],
        )
        .prop("wave_type", "BANDS")
        .prop("bands_direction", "X")
        .out("Fac");
    let b = nb.principled(Pbr {
        base: tint(colour, |c: f64| shade * c).into(),
        rough: rough.into(),
        spec: 0.35.into(),
        normal: nb.node("ShaderNodeBump").set("Strength", 0.45).set("Distance", 0.0003).set("Height", bands).into(),
        ..PBR
    });
    b.set("Sheen Weight", sheen);
    b.set("Sheen Roughness", 0.3);
    nb.output(b);
    m.setting("diffuse_color", colour);
    m
}
