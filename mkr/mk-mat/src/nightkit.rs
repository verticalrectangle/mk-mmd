//! Night materials shared by sets and props (`sets/nightkit.py`): a cleared material, haze, spill light and glows.
use anyhow::Result;
use mk_base::palette::{self, Palette};

use crate::graph::{In, Node, Tree};
use crate::ins;
use crate::material::Mat;

/// `#rrggbb` of a palette slot, a `#hex` or a `slot:slot:t` mix.
pub fn hexof(palette: &Palette, c: &str) -> Result<String> {
    if let [a, b, t] = c.split(':').collect::<Vec<_>>()[..] {
        return palette::mix(palette::resolve(a, palette)?, palette::resolve(b, palette)?, t.trim().parse()?);
    }
    Ok(palette::resolve(c, palette)?.to_owned())
}

/// The same as linear RGB times `k`. The caller has checked the colour.
pub fn rgb(palette: &Palette, c: &str, k: f64) -> [f64; 3] {
    let hex = hexof(palette, c).unwrap_or_else(|e| panic!("{e}"));
    crate::linear(&hex).map(|x| x * k)
}

/// The night's haze: `hl_med` toward `iris`.
pub fn haze_hex(palette: &Palette) -> String {
    hexof(palette, "hl_med:iris:0.30").unwrap_or_else(|e| panic!("{e}"))
}

/// A material with an empty tree; `blended` draws it see-through, front faces only.
pub fn new_material(name: &str, blended: bool) -> Mat {
    let m = Mat::new(name);
    if blended {
        m.setting("surface_render_method", "BLENDED").setting("use_backface_culling", true);
    }
    m
}

/// `shader` lost in `colour` with the distance from the camera.
pub fn haze<'t>(
    nb: &'t Tree,
    shader: Node,
    colour: impl Into<In>,
    distance: impl Into<In>,
    cap: f64,
    power: f64,
) -> Node<'t> {
    let mut d = nb.math("DIVIDE", nb.cam_distance(), distance);
    if power != 1.0 {
        d = nb.math("POWER", d, power);
    }
    let gone = nb.math("SUBTRACT", 1.0, nb.math1("EXPONENT", nb.math("MULTIPLY", d, -1.0)));
    let f = nb.math("MULTIPLY", gone, cap);
    nb.mix_shader(f, shader, nb.emission(colour, 1.0))
}

/// Light baked on the mesh (its colour attribute `name`) added to `shader` over `albedo`.
pub fn spill<'t>(
    nb: &'t Tree,
    shader: Option<Node<'t>>,
    albedo: impl Into<In>,
    name: &str,
    gain: f64,
    floor: f64,
    neutral: f64,
) -> Node<'t> {
    let albedo = albedo.into();
    let lamp = nb.vmath("MULTIPLY", nb.attr(name), [gain; 3]);
    let mut lit = albedo;
    if neutral != 0.0 {
        let grey = nb.with("ShaderNodeRGBToBW", ins![0 => albedo]).out(0);
        lit = nb.mixc(neutral, albedo, nb.comb(grey, grey, grey)).into();
    }
    let mut out = nb.vmath("MULTIPLY", lit, lamp);
    if floor != 0.0 {
        out = nb.vmath("ADD", out, nb.vmath("MULTIPLY", albedo, [floor; 3]));
    }
    let em = nb.emission(out, 1.0);
    shader.map_or(em, |s| nb.add_shader(s, em))
}

/// A shell that glows where it faces the eye.
pub fn glow_material(name: &str, colour: [f64; 3], strength: f64, power: f64) -> Mat {
    let m = new_material(name, true);
    let (nrm, inc) = (m.geometry("Normal"), m.geometry("Incoming"));
    let fac = m.math("POWER", m.math1("ABSOLUTE", m.vdot(nrm, inc)), power);
    let em = m.emission(colour, m.math("MULTIPLY", fac, strength));
    m.output(m.add_shader(m.transparent(), em));
    m
}

/// How far inside a ball's outline the eye looks, as a bell of width `sigma`.
fn bell(m: &Mat, sigma: f64) -> crate::graph::Out {
    let mu = m.math1("ABSOLUTE", m.vdot(m.geometry("Normal"), m.geometry("Incoming")));
    let rho2 = m.math("SUBTRACT", 1.0, m.math("MULTIPLY", mu, mu));
    m.math1("EXPONENT", m.math("MULTIPLY", rho2, -1.0 / (sigma * sigma)))
}

pub fn glow_solid_material(name: &str, colour: [f64; 3], strength: f64, sigma: f64) -> Mat {
    let m = new_material(name, false);
    let fac = bell(&m, sigma);
    m.output(m.mix_shader(fac, m.transparent(), m.emission(colour, strength)));
    m
}

pub fn glow_gauss_material(name: &str, colour: [f64; 3], strength: f64, sigma: f64) -> Mat {
    let m = new_material(name, true);
    let fac = bell(&m, sigma);
    m.output(m.add_shader(m.transparent(), m.emission(colour, m.math("MULTIPLY", fac, strength))));
    m
}
