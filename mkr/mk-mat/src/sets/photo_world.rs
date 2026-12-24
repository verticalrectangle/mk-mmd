//! photo_world: the scene's world made of one photo (the maths is photoworld, which these nodes follow step by step). Nothing spatial: the set root is only an empty, and the photo is in WORLD directions.
use std::f64::consts::PI;

use crate::graph::Tree;
use crate::{ins, rgba};

const EDGE: f64 = 0.0001;

/// Where a photo hangs in the sky and how it lights.
#[derive(Clone, Copy, Debug)]
pub struct Photo {
    /// Forward, right and up of the photo's middle (`core.photoworld.frame`).
    pub frame: [[f64; 3]; 3],
    /// Degrees the photo was taken over, and how much wider they are spread.
    pub fov: f64,
    pub spread: f64,
    pub saturation: f64,
    /// Its strength for the camera, and for every other ray.
    pub strength: f64,
    pub light: f64,
    /// What lies outside it.
    pub fill: [f64; 3],
}

/// The world's nodes: a ray direction to the photo's texture coordinates (core.photoworld.uv), the photo there or `fill` outside it, at `strength` for camera rays and `light` for every other ray (lighting, reflections).
pub fn tree(nb: &Tree, cfg: &Photo, image: &str, [w, h]: [f64; 2]) {
    let [f, r, u] = cfg.frame;
    let l = f64::max(w, h);
    let d = nb.texcoord("Generated");
    let [a, b, c] = [r, u, f].map(|v| nb.vdot(d, v));
    let lateral = nb.math1("SQRT", nb.math("ADD", nb.math("MULTIPLY", a, a), nb.math("MULTIPLY", b, b)));
    let alpha = nb.math("MULTIPLY", nb.math("ARCTAN2", lateral, c), cfg.fov / cfg.spread);
    let seen = nb.math("LESS_THAN", alpha, 0.5 * PI);
    let rho = nb.math(
        "DIVIDE",
        nb.math1("TANGENT", nb.math("MINIMUM", alpha, 0.5 * PI - EDGE)),
        ((cfg.fov).to_radians() / 2.0).tan(),
    );
    let g = nb.math("DIVIDE", rho, nb.math("MAXIMUM", lateral, 1e-12));
    let s = nb.math3("MULTIPLY_ADD", nb.math("MULTIPLY", a, g), 0.5 * l / w, 0.5);
    let t = nb.math3("MULTIPLY_ADD", nb.math("MULTIPLY", b, g), 0.5 * l / h, 0.5);
    let tex = nb
        .with("ShaderNodeTexImage", ins![0 => nb.comb(s, t, 0.0)])
        .image(image)
        .prop("interpolation", "Smart")
        .prop("extension", "EXTEND");
    let mut mask = nb.math("MULTIPLY", seen, tex.out("Alpha"));
    for v in [s, t].into_iter() {
        mask = nb.math("MULTIPLY", mask, nb.math("LESS_THAN", nb.math1("ABSOLUTE", nb.math("SUBTRACT", v, 0.5)), 0.5));
    }
    let mut col = nb.mixc(mask, rgba(cfg.fill, 1.0), tex.out("Color"));
    if cfg.saturation != 1.0 {
        col = nb.with("ShaderNodeHueSaturation", ins!["Color" => col, "Saturation" => cfg.saturation]).out(0);
    }
    let cam = nb.node("ShaderNodeLightPath").out("Is Camera Ray");
    let bg = nb.with("ShaderNodeBackground", ins![0 => col, 1 => nb.mixf(cam, cfg.light, cfg.strength)]);
    nb.node("ShaderNodeOutputWorld").set(0, bg.out(0));
}
