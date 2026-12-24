//! The practice amp (`card = "library:practice_amp"`): a small tolex combo standing on the floor, its front toward -Y. Objects `<name>_cabinet` (the tolex shell, its hidden baffle dark), `_grille` (the cloth), `_piping` (the welt round it), `_panel`, `_print` (the panel's border and knob scales and the knobs' pointer lines: graphic layers, form-exempt), `_knobs`, `_hardware` (the jack, the lamp's bezel, the switch, the handle's caps and screws, the feet, the corner protectors), `_jewel` (the lamp, flat shaded), `_handle` (the strap) and the hidden collider box `<name>_col`, under the root.
use std::f64::consts::PI;

use crate::graph::{In, Tree};
use crate::ins;
use crate::material::Mat;
use crate::nb::{PBR, Pbr};
use crate::nightkit as nk;
use crate::rgba;

pub fn plain(
    name: &str,
    rgb: [f64; 3],
    rough: f64,
    spec: f64,
    coat: f64,
    metal: f64,
    sheen: f64,
    emission: f64,
) -> Mat {
    let m = nk::new_material(name, false);
    let nb: &Tree = &m;
    let b = nb.principled(Pbr {
        base: rgba(rgb, 1.0).into(),
        rough: rough.into(),
        metal: metal.into(),
        spec: spec.into(),
        coat: coat.into(),
        coat_rough: 0.2.into(),
        emission: (if emission > 0.0 { In::from(rgba(rgb, 1.0)) } else { In::from(()) }).into(),
        strength: emission.into(),
        ..PBR
    });
    b.set("Sheen Weight", sheen);
    nb.output(b);
    m.setting("diffuse_color", rgba(rgb, 1.0));
    m
}

/// Pebbled vinyl: domes of a Voronoi cell grid (about 2.6 mm) in the bump, their valleys a little darker, a slow mottle over the whole cabinet, a satin sheen.
pub fn tolex(name: &str, rgb: [f64; 3]) -> Mat {
    let m = nk::new_material(name, false);
    let nb: &Tree = &m;
    let p = nb.texcoord("Object");
    let cell = nb.voronoi(p, 380.0, 1.0, "F1", "EUCLIDEAN", "Distance", "3D");
    let dome = nb.math("SUBTRACT", 1.0, nb.smooth(0.0, 0.62, cell));
    let mott = nb.noise(p, 18.0, 3.0, 0.55);
    let k = nb.math(
        "MULTIPLY",
        nb.math("ADD", 0.9, nb.math("MULTIPLY", dome, 0.1)),
        nb.math("ADD", 0.97, nb.math("MULTIPLY", mott, 0.06)),
    );
    let col = nb.vscale(rgba(rgb, 1.0), k);
    let bump = nb.node("ShaderNodeBump").set("Strength", 0.45).set("Distance", 0.0005).set("Height", dome);
    let b = nb.principled(Pbr {
        base: col.into(),
        rough: 0.52.into(),
        spec: 0.45.into(),
        coat: 0.12.into(),
        coat_rough: 0.35.into(),
        normal: bump.out("Normal").into(),
        ..PBR
    });
    b.set("Sheen Weight", 0.15);
    nb.output(b);
    m.setting("diffuse_color", rgba(rgb, 1.0));
    m
}

/// Grille cloth: a basket weave of threads 2.6 mm apart (pairs of threads crossing in cells two threads wide), dark gaps between them; beyond about two metres the weave fades to its mean colour.
pub fn grille(name: &str, rgb: [f64; 3], light: [f64; 3]) -> Mat {
    let m = nk::new_material(name, false);
    let nb: &Tree = &m;
    let (x, _y, z) = nb.sep(nb.texcoord("Object"));
    let pitch = 0.0026;
    let w = 2.0 * PI / pitch;
    let a = nb.math3("MULTIPLY_ADD", nb.math1("SINE", nb.math("MULTIPLY", x, w)), 0.5, 0.5);
    let b = nb.math3("MULTIPLY_ADD", nb.math1("SINE", nb.math("MULTIPLY", z, w)), 0.5, 0.5);
    let cell = 1.0 / (2.0 * pitch);
    let ck = nb.math(
        "FLOORED_MODULO",
        nb.math(
            "ADD",
            nb.math1("FLOOR", nb.math("MULTIPLY", x, cell)),
            nb.math1("FLOOR", nb.math("MULTIPLY", z, cell)),
        ),
        2.0,
    );
    let thread = nb.mixf(ck, a, b);
    let fade = nb.math("SUBTRACT", 1.0, nb.smooth(1.4, 2.6, nb.cam_distance()));
    let t = nb.math3("MULTIPLY_ADD", nb.math("SUBTRACT", thread, 0.5), fade, 0.5);
    let col = nb.mixc(nb.math("MULTIPLY", t, t), rgba(rgb.map(|c| 0.45 * c), 1.0), rgba(light, 1.0));
    let bump = nb.with(
        "ShaderNodeBump",
        ins!["Strength" => nb.math("MULTIPLY", fade, 0.5), "Distance" => 0.0004, "Height" => thread],
    );
    let bsdf = nb.principled(Pbr {
        base: col.into(),
        rough: 0.86.into(),
        spec: 0.25.into(),
        normal: bump.out("Normal").into(),
        ..PBR
    });
    bsdf.set("Sheen Weight", 0.35);
    bsdf.set("Sheen Roughness", 0.5);
    nb.output(bsdf);
    m.setting("diffuse_color", rgba(rgb, 1.0));
    m
}

pub fn leather(name: &str, rgb: [f64; 3]) -> Mat {
    let m = nk::new_material(name, false);
    let nb: &Tree = &m;
    let p = nb.texcoord("Object");
    let grain = nb.noise(p, 420.0, 3.0, 0.6);
    let col = nb.vscale(rgba(rgb, 1.0), nb.math3("MULTIPLY_ADD", grain, 0.08, 0.96));
    let bump = nb.node("ShaderNodeBump").set("Strength", 0.25).set("Distance", 0.0004).set("Height", grain);
    nb.output(nb.principled(Pbr {
        base: col.into(),
        rough: 0.48.into(),
        spec: 0.45.into(),
        coat: 0.15.into(),
        coat_rough: 0.3.into(),
        normal: bump.out("Normal").into(),
        ..PBR
    }));
    m.setting("diffuse_color", rgba(rgb, 1.0));
    m
}

/// A coloured glass jewel: a deep, glossy body and, at `glow`, its own light of its colour.
pub fn jewel(name: &str, rgb: [f64; 3], glow: f64) -> Mat {
    let m = nk::new_material(name, false);
    let nb: &Tree = &m;
    nb.output(nb.principled(Pbr {
        base: rgba(rgb.map(|c| 0.4 * c), 1.0).into(),
        rough: 0.08.into(),
        spec: 0.6.into(),
        coat: 1.0.into(),
        coat_rough: 0.05.into(),
        emission: (if glow > 0.0 { In::from(rgba(rgb.map(|c| 0.6 * c), 1.0)) } else { In::from(()) }).into(),
        strength: glow.into(),
        ..PBR
    }));
    m.setting("diffuse_color", rgba(rgb, 1.0));
    m
}
