//! Materials of the electric guitar (Blender side): one Principled material per colour role of `electric_guitar_layout.ROLES`, coloured from the palette (`LAY.Pal`), plus the strap's band `<name>_strap`.
use crate::graph::{Node, Tree};
use crate::material::Mat;
use crate::rgba;

pub const FLOOR: f64 = 0.15;

/// A matcap-like floor for polished metal: how much it glows depends on the angle to the viewer, brightest where it faces her and dim toward the rim, so curved metal still shows its form where it reflects nothing (a dark world, a flat sky).
pub fn metal_glow<'t>(nt: &'t Tree, bsdf: Node<'t>, lo: f64, hi: f64) {
    let lw = nt.node("ShaderNodeLayerWeight");
    lw.set("Blend", 0.5);
    let inv = nt.node("ShaderNodeMath");
    inv.prop("operation", "SUBTRACT");
    inv.set(0, 1.0);
    let pw = nt.node("ShaderNodeMath");
    pw.prop("operation", "POWER");
    pw.set(1, 1.6);
    let mad = nt.node("ShaderNodeMath");
    mad.prop("operation", "MULTIPLY_ADD");
    mad.set(1, hi - lo);
    mad.set(2, lo);
    inv.set(1, lw.out("Facing"));
    pw.set(0, inv.out(0));
    mad.set(0, pw.out(0));
    bsdf.set("Emission Strength", mad.out(0));
}

pub fn principled<'t>(
    nt: &'t Tree,
    colour: [f64; 3],
    rough: f64,
    metal: f64,
    extra: &[(&'static str, f64)],
) -> Node<'t> {
    let b = nt.find("Principled BSDF").unwrap_or_else(|| nt.node("ShaderNodeBsdfPrincipled"));
    b.set("Base Color", rgba(colour, 1.0));
    b.set("Roughness", rough);
    b.set("Metallic", metal);
    b.set("Emission Color", rgba(colour, 1.0));
    b.set("Emission Strength", FLOOR);
    for &(k, v) in extra {
        b.set(k, v);
    }
    b
}

/// A faint streaky grain along the neck (object z): the base colour is mixed with a darker copy by a stretched noise.
pub fn grain<'t>(nt: &'t Tree, bsdf: Node<'t>, colour: [f64; 3]) {
    let tc = nt.node("ShaderNodeTexCoord");
    let mp = nt.node("ShaderNodeMapping");
    mp.set("Scale", [120.0, 90.0, 5.0]);
    let nz = nt.node("ShaderNodeTexNoise");
    nz.set("Scale", 1.0);
    nz.set("Detail", 4.0);
    nz.set("Roughness", 0.6);
    let mix = nt.node("ShaderNodeMix");
    mix.prop("data_type", "RGBA");
    mix.set(6, rgba(colour, 1.0));
    mix.set(7, rgba(colour.map(|c| 0.72 * c), 1.0));
    mp.set("Vector", tc.out("Object"));
    nz.set("Vector", mp.out("Vector"));
    mix.set(0, nz.out("Fac"));
    bsdf.set("Base Color", mix.out(2));
    bsdf.set("Emission Color", mix.out(2));
}

/// The faint glow a metal keeps where it faces away, and where it faces the eye.
pub const GLOW_LO: f64 = 0.12;
pub const GLOW_HI: f64 = 0.8;

/// A role's roughness, metallic and further Principled inputs.
pub type Finish = (&'static str, f64, f64, &'static [(&'static str, f64)]);

/// Role: roughness, metallic, further Principled inputs.
const FINISH: &[Finish] = &[
    ("body", 0.3, 0.0, &[("Coat Weight", 1.0), ("Coat Roughness", 0.035)]),
    ("pickguard", 0.38, 0.0, &[("Coat Weight", 0.25), ("Coat Roughness", 0.2)]),
    ("guard_core", 0.5, 0.0, &[]),
    ("neck", 0.42, 0.0, &[("Coat Weight", 0.35), ("Coat Roughness", 0.3)]),
    ("fretboard", 0.5, 0.0, &[("Coat Weight", 0.15), ("Coat Roughness", 0.35)]),
    ("hardware", 0.2, 1.0, &[]),
    ("frets", 0.26, 1.0, &[]),
    ("strings", 0.3, 0.9, &[]),
    ("knobs", 0.32, 0.0, &[("Coat Weight", 0.4), ("Coat Roughness", 0.15)]),
    ("cable", 0.45, 0.0, &[]),
    ("pick", 0.3, 0.0, &[("Coat Weight", 0.5), ("Coat Roughness", 0.1)]),
    ("inlay", 0.34, 0.0, &[]),
    ("dark", 0.6, 0.0, &[]),
];

/// The finish of `role` in a maker's table.
pub fn finish(table: &'static [Finish], role: &str) -> &'static Finish {
    table.iter().find(|f| f.0 == role).unwrap_or_else(|| panic!("no finish for the role {role:?}"))
}

/// `<name>_<role>` in the colour the role takes (`ROLE_OF_MAT` of the layout says whose).
pub fn role(name: &str, role: &str, colour: [f64; 3]) -> Mat {
    from_table(FINISH, name, role, colour)
}

/// The same from another instrument's table.
pub fn from_table(table: &'static [Finish], name: &str, role: &str, colour: [f64; 3]) -> Mat {
    let &(_, rough, metal, extra) = finish(table, role);
    let m = Mat::with_default_nodes(&format!("{name}_{role}"));
    let b = principled(&m, colour, rough, metal, extra);
    if matches!(role, "neck" | "fretboard") {
        grain(&m, b, colour);
    }
    if matches!(role, "hardware" | "frets" | "strings") {
        metal_glow(&m, b, GLOW_LO, GLOW_HI);
    }
    m
}

/// `<name>_strap`: a woven band, a matte colour with a fine rib pattern.
pub fn strap(name: &str, colour: [f64; 3]) -> Mat {
    let m = Mat::with_default_nodes(&format!("{name}_strap"));
    let b = principled(&m, colour, 0.85, 0.0, &[]);
    let tc = m.node("ShaderNodeTexCoord");
    let mp = m.node("ShaderNodeMapping").set("Scale", [260.0; 3]);
    let wv = m.node("ShaderNodeTexWave").prop("wave_type", "BANDS").prop("bands_direction", "DIAGONAL");
    wv.set("Scale", 1.0).set("Distortion", 0.8).set("Detail", 1.0);
    let mix = m.node("ShaderNodeMix").prop("data_type", "RGBA");
    mix.set(6, rgba(colour, 1.0)).set(7, rgba(colour.map(|c| 0.7 * c), 1.0));
    let bump = m.node("ShaderNodeBump").set("Strength", 0.35).set("Distance", 0.0004);
    mp.set("Vector", tc.out("Object"));
    wv.set("Vector", mp.out("Vector"));
    mix.set(0, wv.out("Fac"));
    b.set("Base Color", mix.out(2)).set("Emission Color", mix.out(2));
    bump.set("Height", wv.out("Fac"));
    b.set("Normal", bump.out("Normal"));
    m
}
