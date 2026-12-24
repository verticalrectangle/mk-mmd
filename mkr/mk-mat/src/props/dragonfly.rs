//! dragonfly: a paper dragonfly on a steel wire, a toy theatre's rod puppet, 0.45 m across (the maths is dragonfly; a `[[flight]]` flies it relative to a target and draws its wire: flight, flight). Drivers on the root's properties turn the wings: nothing runs at render time.
use crate::graph::Tree;
use crate::ins;
use crate::material::Mat;
use crate::nb::{PBR, Pbr};
use crate::nightkit as nk;
use crate::rgba;

/// Construction paper on a round form: the colour mottled by a cloud and flecked with fibres, a fine tooth in its bump, a soft sheen (the paper theatre's paper without its cut-edge colour, which looks for flat pieces).
pub fn paper(name: &str, c: [f64; 3], mottle: f64) -> Mat {
    let m = nk::new_material(name, false);
    let nb: &Tree = &m;
    let p = nb.texcoord("Object");
    let cloud = nb.math("SUBTRACT", nb.noise(p, 22.0, 4.0, 0.6), 0.5);
    let fibre = nb.smooth(0.62, 0.7, nb.noise(p, 260.0, 3.0, 0.55));
    let k =
        nb.math("ADD", nb.math("MULTIPLY", cloud, 2.0 * mottle), nb.math("ADD", nb.math("MULTIPLY", fibre, 0.08), 1.0));
    let col = nb.vscale(rgba(c, 1.0), k);
    let bump = nb.with(
        "ShaderNodeBump",
        ins!["Strength" => 0.15, "Distance" => 0.0004, "Height" => nb.noise(p, 900.0, 4.0, 0.6)],
    );
    let b = nb.principled(Pbr {
        base: col.into(),
        rough: 0.85.into(),
        spec: 0.25.into(),
        normal: bump.out("Normal").into(),
        ..PBR
    });
    b.set("Sheen Weight", 0.3);
    b.set("Sheen Roughness", 0.5);
    nb.output(b);
    m.setting("diffuse_color", rgba(c, 1.0));
    m
}

/// A googly eye's plastic: glossy under a clear coat.
pub fn gloss(name: &str, c: [f64; 3], glow: f64, rough: f64) -> Mat {
    let m = nk::new_material(name, false);
    let nb: &Tree = &m;
    let b = nb.principled(Pbr {
        base: rgba(c, 1.0).into(),
        rough: rough.into(),
        spec: 0.5.into(),
        coat: 1.0.into(),
        coat_rough: 0.04.into(),
        emission: rgba(c, 1.0).into(),
        strength: glow.into(),
        ..PBR
    });
    nb.output(b);
    m.setting("diffuse_color", rgba(c, 1.0));
    m
}

pub fn steel(name: &str, c: [f64; 3]) -> Mat {
    let m = nk::new_material(name, false);
    let nb: &Tree = &m;
    let b = nb.principled(Pbr {
        base: rgba(c, 1.0).into(),
        rough: 0.32.into(),
        metal: 1.0.into(),
        emission: rgba(c, 1.0).into(),
        strength: 0.08.into(),
        ..PBR
    });
    nb.output(b);
    m.setting("diffuse_color", rgba(c, 1.0));
    m
}

/// The wings' cellophane: lit, see-through (blended) with a clear glint, its tint the film's picture turned through the inks by the angle it is seen at (a thin film's colours move as the wing whirrs); its viewport colour opaque, so a flat look draws it, with the picture (the active image node) as a cel tone's texture.
pub fn cellophane(name: &str, image: &str, inks: &[[f64; 3]], base: [f64; 3], clear: f64) -> Mat {
    let m = nk::new_material(name, false);
    let nb: &Tree = &m;
    m.setting("surface_render_method", "BLENDED");
    m.setting("use_backface_culling", false);
    m.setting("show_transparent_back", true);
    let tex = nb
        .with("ShaderNodeTexImage", ins![0 => nb.node("ShaderNodeUVMap").prop("uv_map", "UVMap").out(0)])
        .image(image)
        .prop("interpolation", "Linear")
        .prop("extension", "EXTEND");
    let lw = nb.node("ShaderNodeLayerWeight").set("Blend", 0.45);
    let u = nb.sep(nb.node("ShaderNodeUVMap").prop("uv_map", "UVMap").out(0)).0;
    let s = nb.math1("FRACT", nb.math("ADD", nb.math("MULTIPLY", lw.out("Facing"), 1.4), nb.math("MULTIPLY", u, 0.55)));
    let n = inks.len();
    let stops: Vec<_> = (0..=n).map(|i| (i as f64 / n as f64, inks[i % n])).collect();
    let turn = nb.ramp(s, &stops, "LINEAR");
    let col = nb.mixc(0.45, tex.out("Color"), turn);
    let alpha = nb.math_clamp("ADD", clear, nb.math("MULTIPLY", lw.out("Fresnel"), 0.35), ());
    let b = nb.principled(Pbr {
        base: col.into(),
        rough: 0.12.into(),
        spec: 0.7.into(),
        emission: col.into(),
        strength: 0.12.into(),
        alpha: alpha.into(),
        ..PBR
    });
    nb.output(b);
    m.setting("diffuse_color", rgba(base, 1.0));
    m
}
