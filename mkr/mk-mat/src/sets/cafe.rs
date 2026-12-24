//! cafe_room: a small corner cafe on a rainy street, built from the room outwards: plastered shell with a wainscot and oak beams, one big mullioned window with rain-streaked, fogging glass, the wet pastel street behind it (row houses, trees, sky), falling rain, lightning rigs, a pendant lamp, the room lights and the world. Pastel, matte, warm.
use std::f64::consts::PI;

use anyhow::{Result, bail};
use mk_base::palette;

use crate::cafe_colors::{Colors, TILT, Tilt, mix};
use crate::kit::Cols;
use crate::material::{Mat, World};
use crate::ng::Ctx;
use crate::{ins, rgba};

//CONST NIGHT = {'key': -0.9, 'fill': -0.94, 'top': -0.9, 'pendant': -0.8, 'world': -0.85}
const WORLD_STRENGTH: f64 = 0.3;

/// Interior roles as blends of palette slots (fitted on Rose Pine Dawn); `spec["colors"]` overrides single roles.
const NIGHT_WORLD: f64 = -0.85;

pub fn interior_colors(c: &Colors, own: &[(&str, &str)]) -> Result<Cols<4>> {
    let plaster = c.blend(&[("surface", 0.6), ("gold", 0.4)]);
    let oak = c.blend_with(&[("gold", 0.7), ("hl_high", 0.3)], Tilt { hue: 10.0, chroma: 0.75, k: 1.1, ..TILT });
    let mut roles = vec![
        ("plaster", plaster),
        ("ceiling", mix(plaster, c.blend(&[("surface", 1.0)]), 0.5)),
        ("wainscot", mix(c.blend(&[("foam", 1.0)]), c.blend(&[("base", 1.0)]), 0.72)),
        ("window_paint", c.blend(&[("pine", 1.0)])),
        ("cream", c.blend(&[("surface", 1.0)])),
        ("oak", oak),
        ("oak_dark", c.blend_with(&[("gold", 0.7), ("subtle", 0.3)], Tilt { hue: 10.0, chroma: 0.75, k: 1.1, ..TILT })),
        ("oak_light", c.blend_with(&[("gold", 0.5), ("hl_med", 0.5)], Tilt { hue: 20.0, k: 1.2, ..TILT })),
        (
            "fog_tint",
            mix(
                c.blend(&[("surface", 1.0)]),
                c.blend_with(&[("overlay", 0.7), ("love", 0.3)], Tilt { hue: -90.0, k: 1.2, ..TILT }),
                0.45,
            ),
        ),
        ("ext_wall", mix(c.blend(&[("rose", 1.0)]), c.blend(&[("base", 1.0)]), 0.55)),
        ("bulb", c.blend(&[("surface", 1.0)])),
        ("shade_paper", mix(c.blend(&[("surface", 1.0)]), c.blend(&[("gold", 1.0)]), 0.18)),
        ("shade_glow", mix(c.blend(&[("surface", 1.0)]), c.blend(&[("gold", 1.0)]), 0.35)),
        ("shade_inner", mix(c.blend(&[("gold", 1.0)]), c.blend(&[("surface", 1.0)]), 0.5)),
        ("key", c.light(&[("muted", 0.65), ("hl_med", 0.2), ("foam", 0.15)], 1.0)),
        ("fill_warm", c.light_with(&[("overlay", 0.7), ("gold", 0.3)], Tilt { hue: 10.0, chroma: 0.7, ..TILT })),
        ("fill_front", c.light(&[("surface", 0.45), ("hl_low", 0.45), ("gold", 0.1)], 1.0)),
        ("fill_top", c.light(&[("surface", 0.8), ("gold", 0.1), ("pine", 0.1)], 1.0)),
        ("pendant", c.light_with(&[("gold", 0.4), ("hl_low", 0.6)], Tilt { hue: 20.0, ..TILT })),
        ("flash", c.light(&[("pine", 0.45), ("hl_low", 0.45), ("iris", 0.1)], 1.0)),
        ("sun", c.light_with(&[("surface", 0.7), ("gold", 0.3)], Tilt { hue: 20.0, chroma: 2.0, ..TILT })),
        ("world_up_warm", c.light(&[("hl_med", 0.55), ("gold", 0.25), ("surface", 0.2)], 1.0)),
        ("world_up_cool", c.light(&[("subtle", 0.5), ("hl_med", 0.4), ("iris", 0.1)], 1.0)),
        ("world_down", c.light_with(&[("gold", 0.45), ("foam", 0.45), ("hl_high", 0.1)], Tilt { k: 0.863, ..TILT })),
        ("world_flash", c.light(&[("muted", 0.6), ("surface", 0.2), ("foam", 0.2)], 1.0)),
        ("world_night", c.light(&[("iris", 0.55), ("pine", 0.45)], 1.0)),
        (
            "warm_glow",
            mix(mix(c.blend(&[("gold", 1.0)]), c.blend(&[("rose", 1.0)]), 0.35), c.blend(&[("surface", 1.0)]), 0.3),
        ),
    ];
    for (k, v) in own {
        let Some(role) = roles.iter_mut().find(|r| r.0 == *k) else {
            let mut have: Vec<_> = roles.iter().map(|r| format!("'{}'", r.0)).collect();
            have.sort();
            bail!("cafe_room colors: no role '{k}' (have [{}])", have.join(", "));
        };
        role.1 = if v.starts_with('#') { rgba(palette::linear(v)?, 1.0) } else { c.slot(v) };
    }
    Ok(Cols(roles))
}

pub fn mat_plaster(r: &Ctx, name: &str, color: [f64; 4], rough: f64, bump: f64, scale: f64) -> Mat {
    let m = r.mat(name, "DITHERED");
    let g = &r.ng(&m);
    let co = g.texco("Object");
    let mott = g.noise(co, scale, 6.0, 0.62);
    let grain = g.noise(co, 160.0, 1.0, 0.5);
    let col = g.mixc(color, color.map(|c| f64::min(1.0, c * 1.08)), mott);
    let h = g.mad(grain, 0.6, g.mul(mott, 0.4));
    let b = g.shader(col, rough, 0.0, 0.3, g.bump(h, bump, 0.003), ins![]);
    g.output(b.out(0));
    m
}

pub fn mat_paint(r: &Ctx, name: &str, color: [f64; 4], rough: f64, bump: f64) -> Mat {
    let m = r.mat(name, "DITHERED");
    let g = &r.ng(&m);
    let brush = g.noise(g.texco("Object"), 24.0, 2.0, 0.5);
    let b = g.shader(color, rough, 0.0, 0.5, g.bump(brush, bump, 0.001), ins![]);
    g.output(b.out(0));
    m
}

pub fn mat_wood(r: &Ctx, name: &str, color: [f64; 4], color2: [f64; 4], stretch: [f64; 3], rough: f64) -> Mat {
    let m = r.mat(name, "DITHERED");
    let g = &r.ng(&m);
    let co = g.mapping(g.texco("Object"), [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], stretch);
    let grain = g.noise_with(co, 1.6, 5.0, 0.55, 0.6, "3D", ());
    let col = g.mixc(color, color2, g.ss(grain, 0.3, 0.7));
    let b = g.shader(col, rough, 0.0, 0.45, g.bump(grain, 0.12, 0.002), ins![]);
    g.output(b.out(0));
    m
}

/// Light oak boards running along y (towards the front cameras): Brick texture planks + grain + grooves.
pub fn mat_floor(r: &Ctx, l: &Cols<4>) -> Mat {
    let m = r.mat("FloorOak", "DITHERED");
    let g = &r.ng(&m);
    let co = g.texco("Object");
    let p = g.mapping(co, [0.0, 0.0, 0.0], [0.0, 0.0, PI / 2.0], [1.0, 1.0, 1.0]);
    let br = g
        .node("ShaderNodeTexBrick")
        .prop("offset", 0.43)
        .prop("offset_frequency", 1.0)
        .prop("squash", 1.0)
        .prop("squash_frequency", 2.0);
    br.set("Vector", p);
    br.set("Color1", l["oak"]);
    br.set("Color2", mix(l["oak"], l["oak_light"], 0.7));
    br.set("Mortar", l["oak_dark"]);
    br.set("Scale", 1.0);
    br.set("Mortar Size", 0.004);
    br.set("Mortar Smooth", 0.3);
    br.set("Bias", 0.0);
    br.set("Brick Width", 1.5);
    br.set("Row Height", 0.16);
    let grain =
        g.noise_with(g.mapping(p, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 38.0, 1.0]), 1.4, 6.0, 0.6, 0.5, "3D", ());
    let col = g.mixc(br.out("Color"), g.mixc(br.out("Color"), l["oak_dark"], 0.5), g.ss(grain, 0.35, 0.75));
    let b = g.shader(col, 0.42, 0.0, 0.5, g.bump(g.mad(br.out("Fac"), 1.0, g.mul(grain, 0.25)), 0.35, 0.003), ins![]);
    g.output(b.out(0));
    m
}

/// Pendant lamp shade: warm paper, glowing from the inside. Outside = lit cream paper + glow, inside = gold.
pub fn mat_shade(r: &Ctx, l: &Cols<4>) -> Mat {
    let m = r.mat("PendantShade", "DITHERED");
    let g = &r.ng(&m);
    let back = g.node("ShaderNodeNewGeometry").out("Backfacing");
    let outer = g.shader(
        l["shade_paper"],
        0.8,
        0.0,
        0.2,
        (),
        ins!["Emission Color" => l["shade_glow"], "Emission Strength" => 1.4, "Transmission Weight" => 0.25],
    );
    let inner = g.node("ShaderNodeEmission");
    inner.set("Color", l["shade_inner"]);
    inner.set("Strength", 4.0);
    let mixs = g.node("ShaderNodeMixShader");
    mixs.set(0, back);
    mixs.set(1, outer.out(0));
    mixs.set(2, inner.out(0));
    g.output(mixs.out(0));
    m
}

pub fn mat_emit(r: &Ctx, base: &str, color: [f64; 4], strength: f64) -> Mat {
    let m = r.mat(base, "DITHERED");
    let g = &r.ng(&m);
    let em = g.node("ShaderNodeEmission");
    em.set("Color", color);
    em.set("Strength", strength);
    g.output(em.out(0));
    m
}

/// The room's ambient: a warm floor bounce under a lavender-warm sky, brighter in a flash. Its radiance stays under 0.30 x 4 = 1.2, far below EEVEE's sun threshold (10), so nothing would ever be taken out of the probe into a sun light: the threshold is 0 (as the night_sky and photo_world sets have it), which says so to a renderer that draws no extracted sun (mkr).
pub fn build_world(r: &Ctx, l: &Cols<4>) -> World {
    let w = World::new(&r.oname("World"));
    w.setting("sun_threshold", 0.0);
    let g = &r.ng(&w);
    let d = g.vm1("NORMALIZE", g.texco("Generated"));
    let (_, _, dz) = g.sep(d);
    let up = g.mixc(l["world_up_warm"], l["world_up_cool"], g.ss(dz, 0.0, 0.8));
    let down = l["world_down"];
    let mut col = g.mixc(down, up, g.ss(dz, -0.25, 0.1));
    let sun = g.param("sun");
    let flash = g.param("flash");
    let night = g.param("night");
    col = g.mixc(col, l["warm_glow"], g.mul(sun, 0.35));
    col = g.mixc(col, l["world_night"], g.mul(night, 0.8));
    col = g.mixc(col, l["world_flash"], g.mul(flash, 0.6));
    let strength = g.mul(g.mad(night, NIGHT_WORLD, 1.0), g.mad(flash, 3.0, 1.0));
    let bg = g.node("ShaderNodeBackground");
    bg.set("Color", col);
    bg.set("Strength", g.mul(strength, WORLD_STRENGTH));
    let out = g.node("ShaderNodeOutputWorld");
    out.set("Surface", bg.out(0));
    w
}
