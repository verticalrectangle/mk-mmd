//! The LED faces of the pastel stage (`props/idol_stage.py`, its field from `idol_stage_layout.py`): a dot matrix whose
//! dots are lit by a chase, computed from the stage's own x and z and the root's driven properties.
use std::f64::consts::PI;

use crate::curves::Curves;
use crate::graph::{In, Out, Tree};
use crate::kit::{Kit, value_driver};
use crate::material::Mat;

/// A dot's radius and its soft edge, in pitches.
const DOT_R: f64 = 0.31;
const DOT_SOFT: f64 = 0.07;
/// The lit band of a cycle: rises over [0, a], falls over [b, c].
const BAND: [f64; 3] = [0.12, 0.12, 0.72];
/// The same of a blink: half a cycle lit, so the two halves of the checkerboard always add to one.
const BLINK: [f64; 3] = [0.08, 0.5, 0.58];
/// The dim dots' share of a lit dot's light.
const ALT_K: f64 = 0.1;
/// An unlit dot's lens: this far from the ground toward the dim colour.
const LENS_K: f64 = 0.12;

/// How the chase runs over a face: the cycle a dot is at.
pub enum Pattern {
    /// A row of pixels at the height `z`, swept along x.
    Pixels { z: f64 },
    Sweep,
    Blink,
    /// `n` bands from `z0` up to `z1`, each of the same lit area: `table` gives the share of the area below a height.
    Rise { n: f64, z0: f64, z1: f64, table: Vec<(f32, f32)> },
    /// Bands of the outline's own shape round its middle: `table` is its radius over the angle, `reach` the largest.
    Ring { n: f64, round: Round },
    /// `arms` turning about the middle.
    Spin { arms: f64, round: Round },
}
pub struct Round {
    pub middle: [f64; 2],
    pub reach: f64,
    pub table: Vec<(f32, f32)>,
}

pub struct Face {
    /// The dots' spacing and the bands' (metres).
    pub pitch: f64,
    pub wave: f64,
    pub pattern: Pattern,
}

/// The dark plate, the dim dots, the lit ones.
pub struct Colours {
    pub ground: [f64; 4],
    pub alt: [f64; 4],
    pub lit: [f64; 4],
}

fn smoothstep(nt: &Tree, a: f64, b: f64, x: Out) -> Out {
    nt.node("ShaderNodeMapRange").prop("data_type", "FLOAT").prop("interpolation_type", "SMOOTHSTEP").set(0, x).set(1, a).set(2, b).set(3, 0.0).set(4, 1.0).out("Result")
}

fn curve(nt: &Tree, t: Out, table: &[(f32, f32)]) -> Out {
    nt.node("ShaderNodeFloatCurve").curves(Curves::straight(table.to_vec())).set("Factor", 1.0).set("Value", t).out("Value")
}

/// 1 on a round dot, 0 between the dots, a soft edge.
fn dot(nt: &Tree, x: Out, z: Out) -> Out {
    let (xx, zz) = (nt.math("MULTIPLY", x, x), nt.math("MULTIPLY", z, z));
    let r = nt.math1("SQRT", nt.math("ADD", xx, zz));
    nt.math("SUBTRACT", 1.0, smoothstep(nt, DOT_R - DOT_SOFT, DOT_R + DOT_SOFT, r))
}

/// How lit it is `u` cycles behind the chase.
fn band(nt: &Tree, chase: Out, u: Out, [a, b, c]: [f64; 3]) -> Out {
    let p = nt.math1("FRACT", nt.math("SUBTRACT", chase, u));
    let rise = smoothstep(nt, 0.0, a, p);
    nt.math("SUBTRACT", rise, smoothstep(nt, b, c, p))
}

impl Face {
    /// (on a dot, how lit) at the stage's point (x, z).
    fn at(&self, nt: &Tree, x: Out, z: Out, chase: Out) -> (Out, Out) {
        let per = 1.0 / self.pitch;
        let from_middle = |g: Out, i: Out| nt.math("SUBTRACT", nt.math("SUBTRACT", g, i), 0.5);
        let gx = nt.math("MULTIPLY", x, per);
        if let Pattern::Pixels { z: row } = self.pattern {
            let i = nt.math1("FLOOR", gx);
            let fx = from_middle(gx, i);
            let on = dot(nt, fx, nt.math("MULTIPLY", nt.math("SUBTRACT", z, row), per));
            let u = nt.math("MULTIPLY", nt.math("ADD", i, 0.5), self.pitch / self.wave);
            return (on, band(nt, chase, u, BAND));
        }
        let gz = nt.math("MULTIPLY", z, per);
        let (i, j) = (nt.math1("FLOOR", gx), nt.math1("FLOOR", gz));
        let fx = from_middle(gx, i);
        let on = dot(nt, fx, from_middle(gz, j));
        let centre = |i: Out| nt.math("MULTIPLY", nt.math("ADD", i, 0.5), self.pitch);
        let (cx, cz) = (centre(i), centre(j));
        // away from the middle, and the squared distance as a share of the outline's there
        let round = |r: &Round| {
            let (dx, dz) = (nt.math("SUBTRACT", cx, r.middle[0]), nt.math("SUBTRACT", cz, r.middle[1]));
            let turn = nt.math("ARCTAN2", dz, nt.math1("ABSOLUTE", dx));
            let c = curve(nt, nt.math("ADD", nt.math("MULTIPLY", turn, 1.0 / PI), 0.5), &r.table);
            let (xx, zz) = (nt.math("MULTIPLY", dx, dx), nt.math("MULTIPLY", dz, dz));
            let far = nt.math("MULTIPLY", nt.math("ADD", xx, zz), 1.0 / (r.reach * r.reach));
            (dx, dz, nt.math("DIVIDE", far, nt.math("MULTIPLY", c, c)))
        };
        let u = match &self.pattern {
            Pattern::Pixels { .. } | Pattern::Sweep => nt.math("MULTIPLY", cx, 1.0 / self.wave),
            Pattern::Blink => nt.math("MULTIPLY", 0.5, nt.math("FLOORED_MODULO", nt.math("ADD", i, j), 2.0)),
            Pattern::Rise { n, z0, z1, table } => {
                let up = nt.math("MULTIPLY", nt.math("SUBTRACT", cz, *z0), 1.0 / (z1 - z0));
                nt.math("MULTIPLY", *n, curve(nt, up, table))
            }
            Pattern::Ring { n, round: r } => nt.math("MULTIPLY", *n, round(r).2),
            Pattern::Spin { arms, round: r } => {
                let (dx, dz, share) = round(r);
                let turn = nt.math("MULTIPLY", nt.math("ARCTAN2", dz, dx), arms / (2.0 * PI));
                nt.math("ADD", turn, nt.math("MULTIPLY", 1.0, share))
            }
        };
        (on, band(nt, chase, u, if matches!(self.pattern, Pattern::Blink) { BLINK } else { BAND }))
    }
}

/// `NAME_base`: an LED face. A dot gives off lit * level + alt * ALT_K (1 - level), the two lights added and not their hues
/// mixed, times `glow` and the root's property `level`; `now`: what the root's `chase` and that property hold.
pub fn led_material(k: &Kit, base: &str, colours: &Colours, face: &Face, level: &str, glow: f64, now: [f64; 2]) -> Mat {
    let m = k.new_mat(base);
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let rgb = |name: &str, c: [f64; 4]| nt.node("ShaderNodeRGB").named(name).label(name).set_out(0, c).out(0);
    let (ground, alt, lit) = (rgb("mk_ground", colours.ground), rgb("mk_alt", colours.alt), rgb("mk_lit", colours.lit));
    let param = |prop: &str, now: f64| {
        let name = format!("mk_{prop}");
        let n = nt.node("ShaderNodeValue").named(&name).label(&name).set_out(0, now);
        nt.drive(value_driver(n, prop.to_owned(), None).reading(prop, &k.root));
        n.out(0)
    };
    let mix = |f: In, a: Out, b: Out| {
        nt.node("ShaderNodeMix").prop("data_type", "RGBA").prop("blend_type", "MIX").prop("clamp_factor", true).set(0, f).set(6, a).set(7, b).out(2)
    };
    let (x, _, z) = nt.sep(nt.texcoord("Object"));
    let (on, lit_by) = face.at(nt, x, z, param("chase", now[0]));
    let b = nt.node("ShaderNodeBsdfPrincipled");
    // matte black plastic, so the scene's lights do not wash the dots out
    b.set("Roughness", 0.5).set("Specular IOR Level", 0.25);
    let lens = mix(LENS_K.into(), ground, alt);
    b.set("Base Color", mix(on.into(), ground, lens));
    let w = nt.math("ADD", lit_by, nt.math("SUBTRACT", ALT_K, nt.math("MULTIPLY", ALT_K, lit_by)));
    b.set("Emission Color", mix(nt.math("DIVIDE", lit_by, w).into(), alt, lit));
    let shown = nt.math("MULTIPLY", on, param(level, now[1]));
    b.set("Emission Strength", nt.math("MULTIPLY", shown, nt.math("MULTIPLY", glow, w)));
    out.set("Surface", b);
    m.setting("diffuse_color", colours.lit);
    m
}
