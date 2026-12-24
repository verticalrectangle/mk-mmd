//! Materials of worded things (`scn_ext_type.py`): signs, unlit display segments and kinetic words. A colour is linear
//! RGB, `lit` how much of it the scene's lights see (the rest is its own glow).
use crate::graph::{In, Out, Tree};
use crate::material::Mat;
use crate::nb::{PBR, Pbr};
use crate::nightkit::{haze, new_material};
use crate::rgba;

/// Distance haze: its colour, the distance it thickens over and the most it hides.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Haze {
    pub rgb: [f64; 3],
    pub distance: f64,
    pub cap: f64,
}

/// `glow` times one Value node per name (1 until it is keyed).
fn gained(nb: &Tree, glow: f64, gains: &[&str]) -> In {
    gains.iter().fold(glow.into(), |strength: In, name| {
        let v = nb.node("ShaderNodeValue").named(name).label(name).set_out(0, 1.0);
        nb.math("MULTIPLY", v.out(0), strength).into()
    })
}

fn finish(m: &Mat, shader: crate::graph::Node, fog: Option<Haze>) {
    match fog {
        Some(h) => m.output(haze(m, shader, h.rgb, h.distance, h.cap, 1.0)),
        None => m.output(shader),
    };
}

/// Principled and emission, strength = glow x the keyable values named in `gains` (`Gain`: blink and flicker, `Fade`: a
/// ramp), lost in the haze with distance.
pub fn material(name: &str, rgb: [f64; 3], glow: f64, fog: Option<Haze>, gains: &[&str], lit: f64) -> Mat {
    let m = new_material(name, false);
    let strength = gained(&m, glow, gains);
    let sh = m.principled(Pbr {
        base: rgb.map(|c| c * lit).into(),
        rough: 0.55.into(),
        spec: (0.3 * lit).into(),
        emission: rgb.into(),
        strength,
        ..PBR
    });
    finish(&m, sh, fog);
    m
}

/// Light added over whatever is behind: the unlit segments of a display.
pub fn additive(name: &str, rgb: [f64; 3], glow: f64, gains: &[&str]) -> Mat {
    let m = new_material(name, true);
    m.setting("use_backface_culling", false);
    let strength = gained(&m, glow, gains);
    m.output(m.add_shader(m.transparent(), m.emission(rgb, strength)));
    m
}

/// The material of kinetic words, `mk_text_kinetic_<index>`: its alpha is the words' attribute `mk_alpha` and, with
/// `to_rgb`, its colour goes toward it by `mk_tint`, so every word of one look shares it.
pub fn kinetic_material(
    index: usize,
    rgb: [f64; 3],
    glow: f64,
    to_rgb: Option<[f64; 3]>,
    fog: Option<Haze>,
    lit: f64,
    alpha: f64,
) -> Mat {
    let m = new_material(&format!("mk_text_kinetic_{index}"), false);
    let mut col: In = rgb.into();
    if let Some(to) = to_rgb {
        col = m.mixc(m.attr_of("mk_tint", "Fac", "GEOMETRY"), rgba(rgb, 1.0), rgba(to, 1.0)).into();
    }
    let base = if lit < 1.0 { m.mixc(lit, [0.0, 0.0, 0.0, 1.0], col).into() } else { col };
    let mut a: Out = m.attr_of("mk_alpha", "Fac", "GEOMETRY");
    if alpha < 1.0 {
        a = m.math("MULTIPLY", a, alpha);
    }
    let sh = m.principled(Pbr {
        base,
        rough: 0.55.into(),
        spec: (0.3 * lit).into(),
        emission: col,
        strength: glow.into(),
        alpha: a.into(),
        ..PBR
    });
    finish(&m, sh, fog);
    m
}
