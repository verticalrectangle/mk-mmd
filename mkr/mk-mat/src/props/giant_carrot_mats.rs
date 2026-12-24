//! Materials of the giant carrot (Blender side), node trees built with the night kit's node builder (`sets/nightkit.NB`), coloured from the roles of giant_carrot_layout.ROLES (linear RGBA).
use crate::graph::{Out, Ramp, Tree};
use crate::ins;
use crate::kit::Cols;
use crate::material::Mat;
use crate::nb::{PBR, Pbr};
use crate::nightkit as nk;
use crate::tint;

const CORE: f64 = 0.46;
const SKIN_IN: f64 = 0.93;
const L: f64 = 0.6;
const R_S: f64 = 0.05;

/// A colour ramp (linear) with the stops [(position, rgba), ...] (sorted, distinct): its colour socket.
pub fn ramp<'t>(nb: &'t Tree, fac: Out, stops: &[(f64, [f64; 4])]) -> Out {
    let n = nb.node("ShaderNodeValToRGB").set(0, fac);
    let stops = stops.iter().map(|(p, c)| (*p as f32, c.map(|v| v as f32))).collect();
    n.ramp(Ramp { stops, ..Ramp::default() }).out(0)
}

/// A float ramp [(position, value)]: the red of a grey colour ramp.
pub fn curve<'t>(nb: &'t Tree, fac: Out, stops: &[[f64; 2]]) -> Out {
    nb.sep(ramp(nb, fac, &stops.iter().map(|&[p, v]| (p, [v, v, v, 1.0])).collect::<Vec<_>>())).0
}

pub fn scale(c: [f64; 4], k: f64) -> [f64; 4] {
    tint(c, |v: f64| f64::min(1.0, v * k))
}

pub fn mix(a: [f64; 4], b: [f64; 3], t: f64) -> [f64; 4] {
    std::array::from_fn(|i| if i < 3 { a[i] * (1.0 - t) + b[i] * t } else { 1.0 })
}

/// The colour of carrot flesh at `rel` (a socket: 0 on the axis .. 1 at the skin): the paler core with a light ring at its edge, the flesh, the skin's edge.
pub fn flesh_colour<'t>(nb: &'t Tree, rel: Out, col: &Cols<4>) -> Out {
    let core = col["core"];
    let flesh = col["flesh"];
    let skin = col["skin"];
    ramp(
        nb,
        rel,
        &[
            (0.0, mix(core, [1.0, 1.0, 1.0], 0.12)),
            (0.3, core),
            (CORE - 0.035, core),
            (CORE, mix(core, [1.0, 1.0, 1.0], 0.3)),
            (CORE + 0.03, flesh),
            (SKIN_IN - 0.02, flesh),
            (SKIN_IN + 0.01, skin),
            (1.0, skin),
        ],
    )
}

/// (rel, z): the shading point's distance from the axis over the profile's radius at its height (anything above the shoulder counts as skin), and its height.
pub fn rel<'t>(nb: &'t Tree, profile: &[[f64; 2]]) -> (Out, Out) {
    let (x, y, z) = nb.sep(nb.texcoord("Object"));
    let rho = nb.vlen(nb.comb(x, y, 0.0));
    let prof = curve(nb, nb.math("DIVIDE", z, L), &profile.iter().map(|&[p, r]| [p, r / R_S]).collect::<Vec<_>>());
    let rel = nb.math("DIVIDE", rho, nb.math("MAXIMUM", nb.math("MULTIPLY", prof, R_S), 0.0004));
    (nb.math("ADD", rel, nb.math("MULTIPLY", nb.smooth(L - 0.003, L, z), 2.0)), z)
}

/// A noise stretched along the object's z: lo .. hi (faint streaks along a root or a stem).
pub fn streaks<'t>(nb: &'t Tree, scale: [f64; 3], lo: f64, hi: f64) -> Out {
    let p = nb.with("ShaderNodeMapping", ins!["Vector" => nb.texcoord("Object"), "Scale" => scale]).out(0);
    nb.remap(nb.noise(p, 1.0, 3.0, 0.55), 0.3, 0.7, lo, hi, true)
}

pub fn body(name: &str, col: &Cols<4>, profile: &[[f64; 2]]) -> Mat {
    let m = nk::new_material(&format!("{name}_carrot"), false);
    let nb: &Tree = &m;
    let (rel, z) = rel(nb, profile);
    let mut colour = flesh_colour(nb, rel, col);
    let skin = nb.smooth(SKIN_IN - 0.02, SKIN_IN + 0.01, rel);
    let band = streaks(nb, [40.0, 40.0, 320.0], 0.86, 1.06);
    colour = nb.mixc(skin, colour, nb.mixc_with(1.0, colour, nb.comb(band, band, band), "MULTIPLY", true));
    let tinge = nb.math(
        "MULTIPLY",
        nb.smooth(L - 0.012, L + 0.016, z),
        nb.remap(nb.noise(nb.texcoord("Object"), 60.0, 2.0, 0.5), 0.3, 0.7, 0.7, 1.0, true),
    );
    colour = nb.mixc(tinge, colour, col["crown"]);
    let b = nb.principled(Pbr {
        base: colour.into(),
        rough: curve(nb, rel, &[[0.0, 0.34], [SKIN_IN - 0.02, 0.36], [SKIN_IN + 0.01, 0.52], [1.0, 0.52]]).into(),
        coat: curve(nb, rel, &[[0.0, 0.3], [SKIN_IN - 0.02, 0.3], [SKIN_IN + 0.01, 0.0], [1.0, 0.0]]).into(),
        coat_rough: 0.2.into(),
        spec: 0.5.into(),
        ..PBR
    });
    b.set("Subsurface Weight", 0.12);
    b.set("Subsurface Radius", [1.0, 0.4, 0.12]);
    b.set("Subsurface Scale", 0.004);
    nb.output(b);
    m.setting("diffuse_color", col["skin"]);
    m
}

pub fn cut(name: &str, col: &Cols<4>) -> Mat {
    let m = nk::new_material(&format!("{name}_cut"), false);
    let nb: &Tree = &m;
    let patch = nb.smooth(0.42, 0.56, nb.noise(nb.texcoord("Object"), 140.0, 2.0, 0.5));
    let b = nb.principled(Pbr {
        base: nb.mixc(patch, col["flesh"], col["core"]).into(),
        rough: 0.36.into(),
        coat: 0.3.into(),
        coat_rough: 0.2.into(),
        ..PBR
    });
    nb.output(b);
    m.setting("diffuse_color", col["flesh"]);
    m
}

pub fn stem(name: &str, col: &Cols<4>) -> Mat {
    let m = nk::new_material(&format!("{name}_stem"), false);
    let nb: &Tree = &m;
    let k = streaks(nb, [90.0, 90.0, 6.0], 0.85, 1.1);
    let b = nb.principled(Pbr {
        base: nb.mixc_with(1.0, col["stem"], nb.comb(k, k, k), "MULTIPLY", true).into(),
        rough: 0.42.into(),
        spec: 0.45.into(),
        ..PBR
    });
    b.set("Sheen Weight", 0.2);
    nb.output(b);
    m.setting("diffuse_color", col["stem"]);
    m
}

pub fn leaf(name: &str, col: &Cols<4>) -> Mat {
    let m = nk::new_material(&format!("{name}_leaf"), false);
    let nb: &Tree = &m;
    let mottle = nb.noise(nb.texcoord("Object"), 28.0, 3.0, 0.5);
    let colour =
        nb.mixc(nb.remap(mottle, 0.3, 0.7, 0.0, 1.0, true), scale(col["leaf"], 0.82), scale(col["leaf"], 1.18));
    let b = nb.principled(Pbr { base: colour.into(), rough: 0.5.into(), spec: 0.45.into(), ..PBR });
    b.set("Sheen Weight", 0.3);
    b.set("Sheen Roughness", 0.4);
    let through = nb.node("ShaderNodeBsdfTranslucent").set("Color", colour);
    nb.output(nb.mix_shader(0.15, b, through));
    m.setting("diffuse_color", col["leaf"]);
    m
}
