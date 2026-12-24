//! Lights, world, render settings and the outside (city and sky) of the bedroom_80s set. A helper module: it registers no builder. Light strengths scale with the set's animatable parameters through drivers (`window_glow`, `neon`); the city's brightness (`city_glow`) multiplies the emission of the skyline's materials (bedroom_mats.scale_emission).
use crate::kit::Cols;
use crate::material::World;
use crate::ng::Ctx;

/// The plain dark world used when the sky is switched off: a dim blue-violet colour.
pub fn build_world(r: &Ctx, l: &Cols<4>) -> World {
    let w = World::new(&r.oname("World"));
    let bg = w.node("ShaderNodeBackground");
    bg.set("Color", l["world"]);
    bg.set("Strength", 0.12);
    let out = w.node("ShaderNodeOutputWorld");
    out.set("Surface", bg.out(0));
    w
}
