//! The materials of the text stage that are not `mk_mat::type_mats`': the strip of paper behind a word, handwriting, the
//! paint of toy blocks.

use mk_base::text::typefx::{Backing, Pattern};
use mk_mat::graph::{In, Out};
use mk_mat::material::{Mat, Material};
use mk_mat::nb::{PBR, Pbr};
use mk_mat::nightkit::new_material;
use mk_mat::rgba;
use std::f64::consts::PI;

/// The ink object's property its shader reads: clip seconds.
pub(crate) const CLOCK: &str = "clip_t";
/// Fresh ink is this share of the dry colour.
const DEEPER: f64 = 0.82;
const ROUGH_WET: f64 = 0.08;
const ROUGH_DRY: f64 = 0.62;
const COAT_ROUGH: f64 = 0.05;
/// A block's paint, seen from the camera's side: the light over the viewer's left shoulder, what a face turned from it and
/// one turned to it show of their colour, the highlight's strength and sharpness.
const LIGHT: [f64; 3] = [-0.3, 0.75, 0.55];
const SHADE: [f64; 2] = [0.55, 1.12];
const GLOSS: [f64; 2] = [0.22, 28.0];

/// Paper in `rgb` with a pattern in `over`, fixed to the strip however the word moves; a little of its own light so that it
/// never goes dark. Its alpha is the word's.
pub(crate) fn tape(name: &str, b: &Backing, rgb: [f64; 3], over: [f64; 3], [w, h]: [f64; 2]) -> Material {
    let m = new_material(name, false);
    m.setting("surface_render_method", "DITHERED");
    let mut col: In = rgba(rgb, 1.0).into();
    if let Some((pitch, duty)) = b.pattern.scale() {
        let uv = m.node("ShaderNodeUVMap").prop("uv_map", "UVMap").out(0);
        let (ux, uy, _) = m.sep(uv);
        let (x, y) = (m.math("MULTIPLY", ux, w), m.math("MULTIPLY", uy, h));
        let pitch = pitch * b.scale;
        // the edges are softened: no moire from hard thresholds
        let soft = 0.05;
        let edge = |t: Out| m.remap(t, duty + soft, duty - soft, 0.0, 1.0, true);
        let mask = match b.pattern {
            Pattern::Stripe => edge(m.math1("FRACT", m.math("DIVIDE", m.math("ADD", x, y), pitch))),
            Pattern::Check => {
                let wave = |v: Out| m.math1("SINE", m.math("MULTIPLY", m.math("DIVIDE", v, pitch), PI));
                let wave = m.math("MULTIPLY", wave(x), wave(y));
                m.math("ADD", 0.5, m.math("MULTIPLY", m.math1("TANH", m.math("MULTIPLY", wave, 6.0)), 0.5))
            }
            _ => {
                let cx = m.math("DIVIDE", x, pitch);
                let col = m.math1("FLOOR", m.math("ADD", cx, 0.5));
                let gx = m.math("SUBTRACT", cx, col);
                let cy = m.math("ADD", m.math("DIVIDE", y, pitch), m.math("MULTIPLY", m.math("MODULO", col, 2.0), 0.5));
                let gy = m.math("SUBTRACT", cy, m.math1("FLOOR", m.math("ADD", cy, 0.5)));
                edge(m.math1("SQRT", m.math("ADD", m.math("MULTIPLY", gx, gx), m.math("MULTIPLY", gy, gy))))
            }
        };
        col = m.mixc(m.math("MULTIPLY", mask, 0.9), rgba(rgb, 1.0), rgba(over, 1.0)).into();
    }
    let alpha = m.attr_of("mk_alpha", "Fac", "GEOMETRY");
    let sh = m.principled(Pbr {
        base: col,
        rough: 0.75.into(),
        spec: 0.15.into(),
        emission: col,
        strength: b.glow.into(),
        alpha: alpha.into(),
        ..PBR
    });
    m.output(sh);
    m.done()
}

/// Ink that shows once the object's clock has passed the moment `tw` a spot was written; `wet`: fresh ink is deeper and
/// shines, and dries over `dry` seconds.
pub(crate) fn ink(name: &str, rgb: [f64; 3], dry: f64, wet: bool) -> Material {
    let m = new_material(name, false);
    m.setting("surface_render_method", "DITHERED");
    let tw = m.attr_of("tw", "Fac", "GEOMETRY");
    let clock = m.attr_of(CLOCK, "Fac", "OBJECT");
    let shown = m.math("GREATER_THAN", clock, tw);
    let sh = if wet {
        let wet = m.remap(m.math("SUBTRACT", clock, tw), 0.0, dry, 1.0, 0.0, true);
        let col = m.mixc(wet, rgba(rgb, 1.0), rgba(rgb.map(|c| c * DEEPER), 1.0));
        m.principled(Pbr {
            base: col.into(),
            rough: m.remap(wet, 0.0, 1.0, ROUGH_DRY, ROUGH_WET, true).into(),
            coat: wet.into(),
            coat_rough: COAT_ROUGH.into(),
            alpha: shown.into(),
            ..PBR
        })
    } else {
        m.principled(Pbr { base: rgba(rgb, 1.0).into(), rough: ROUGH_DRY.into(), alpha: shown.into(), ..PBR })
    };
    m.output(sh);
    m.done()
}

/// What a slot of a block is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Role {
    Wood,
    Paint,
    Ink,
    Picture,
}

impl Role {
    fn name(self) -> &'static str {
        ["wood", "paint", "ink", "picture"][self as usize]
    }
}

/// A block's colour, shaded from the camera's side as light of its own times `glow`, and `lit` of a surface the scene's
/// lights see.
pub(crate) fn block(hex: &str, role: Role, glow: f64, lit: f64) -> Material {
    let m = Mat::new(&format!("mk_block_{}_{}", role.name(), hex.trim_start_matches('#')));
    let rgb = mk_mat::linear(hex);
    let unit = |v: [f64; 3]| {
        let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.map(|x| x / n)
    };
    let light = unit(LIGHT);
    let half = unit([light[0], light[1], light[2] + 1.0]);
    let geo = m.node("ShaderNodeNewGeometry");
    let seen = m.node("ShaderNodeVectorTransform").prop("vector_type", "NORMAL").prop("convert_from", "WORLD")
        .prop("convert_to", "CAMERA").set(0, geo.out("Normal")).out(0);
    let dot = m.node("ShaderNodeVectorMath").prop("operation", "DOT_PRODUCT").set(0, seen).set(1, light);
    let ramp = m.node("ShaderNodeMapRange").set("From Min", -1.0).set("From Max", 1.0).set("To Min", SHADE[0])
        .set("To Max", SHADE[1]).set("Value", dot.out("Value"));
    let hdot = m.node("ShaderNodeVectorMath").prop("operation", "DOT_PRODUCT").set(0, seen).set(1, half);
    let front = m.node("ShaderNodeMath").prop("operation", "MAXIMUM").set(0, hdot.out("Value")).set(1, 0.0);
    let power = m.node("ShaderNodeMath").prop("operation", "POWER").set(0, front.out(0)).set(1, GLOSS[1]);
    let shine = if role == Role::Wood { 0.5 * GLOSS[0] } else { GLOSS[0] };
    let gloss = m.node("ShaderNodeMath").prop("operation", "MULTIPLY").set(0, power.out(0)).set(1, shine);
    let shaded = m.node("ShaderNodeVectorMath").prop("operation", "SCALE").set(0, rgb).set("Scale", ramp.out("Result"));
    let white = m.node("ShaderNodeCombineXYZ").set(0, gloss.out(0)).set(1, gloss.out(0)).set(2, gloss.out(0));
    let colour = m.node("ShaderNodeVectorMath").prop("operation", "ADD").set(0, shaded.out("Vector")).set(1, white.out(0));
    let em = m.node("ShaderNodeEmission").set("Color", colour.out("Vector")).set("Strength", glow);
    let out = m.node("ShaderNodeOutputMaterial");
    let mut shader = em.out(0);
    if lit > 0.0 {
        let rough = [0.6, 0.3, 0.3, 0.4][role as usize];
        let bsdf = m.node("ShaderNodeBsdfPrincipled").set("Base Color", rgba(rgb, 1.0)).set("Roughness", rough);
        let mut seen = bsdf.out(0);
        if lit < 1.0 {
            let dark = m.node("ShaderNodeEmission").set("Strength", 0.0);
            seen = m.node("ShaderNodeMixShader").set("Fac", lit).set(1, dark.out(0)).set(2, bsdf.out(0)).out(0);
        }
        shader = m.node("ShaderNodeAddShader").set(0, shader).set(1, seen).out(0);
    }
    out.set("Surface", shader);
    m.viewport(rgb);
    m.done()
}
