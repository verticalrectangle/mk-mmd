//! Materials of the bedroom_80s set (procedural shader nodes for EEVEE Next; every colour is a palette-slot blend from `bedroom_colors.roles`). A helper module: it registers no builder. Detail is put where a camera at 0.5 - 3 m sees it: paper grain and stripes on the walls, plank grooves, grain and varnish on the parquet, brush marks on the paint.
use crate::graph::{At, Group, In, Tree};
use crate::ins;
use crate::kit::Cols;
use crate::material::Mat;
use crate::ng::Ctx;

/// Striped 80s wallpaper: a wide dusty stripe, a narrow lighter one with small diamonds, pin stripes between them; paper grain; plain above the picture rail. `axis` is the world axis the stripes advance along ("x" or "y").
pub fn mat_wallpaper(r: &Ctx, l: &Cols<4>, axis: &str, rail_z: f64, name: &str) -> Mat {
    let m = r.mat(name, "DITHERED");
    let g = &r.ng(&m);
    let (x, y, z) = g.sep(g.texco("Object"));
    let h = if axis == "x" { x } else { y };
    let period = 0.16;
    let s = g.fr(g.add(g.mul(h, 1.0 / period), 0.37));
    let lite = g.mul(g.ss(s, 0.55, 0.575), g.sub(1.0, g.ss(s, 0.925, 0.95)));
    let pin = |c| g.sub(1.0, g.ss(g.ab(g.sub(s, c)), 0.01, 0.022));
    let pins = g.mx(pin(0.5625), pin(0.9375));
    let dx = g.mul(g.sub(s, 0.75), period);
    let dz = g.mul(g.sub(g.fr(g.add(g.mul(z, 1.0 / 0.09), 0.25)), 0.5), 0.09);
    let diamond = g.add(g.div(g.ab(dx), 0.0105), g.div(g.ab(dz), 0.021));
    let motif = g.mul(g.sub(1.0, g.ss(diamond, 0.78, 1.0)), lite);
    let mut col = g.mixc(l["paper"], l["paper_light"], lite);
    col = g.mixc(col, l["paper_motif"], g.mul(motif, 0.75));
    col = g.mixc(col, l["paper_pin"], g.mul(pins, 0.9));
    let co = g.texco("Object");
    let blotch = g.noise(co, 1.3, 3.0, 0.6);
    col = g.vscale(col, g.mad(blotch, 0.22, 0.89));
    col = g.mixc(col, l["frieze"], g.ss(z, rail_z - 0.02, rail_z - 0.005));
    let grain = g.noise(g.mapping(co, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 0.35]), 420.0, 1.0, 0.5);
    let relief = g.sub(g.mad(grain, 0.6, g.mul(g.add(lite, motif), 0.5)), g.mul(pins, 0.7));
    let b = g.shader(col, 0.84, 0.0, 0.22, g.bump(relief, 0.05, 0.0008), ins![]);
    g.output(b.out(0));
    m
}

/// Satin paint with faint brush marks.
pub fn mat_paint(r: &Ctx, name: &str, color: [f64; 4], rough: f64, bump: f64, scale: f64) -> Mat {
    let m = r.mat(name, "DITHERED");
    let g = &r.ng(&m);
    let co = g.texco("Object");
    let brush = g.noise(g.mapping(co, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 0.4]), scale, 2.0, 0.5);
    let b = g.shader(color, rough, 0.0, 0.45, g.bump(brush, bump, 0.001), ins![]);
    g.output(b.out(0));
    m
}

/// Matt plaster / ceiling paint: slow mottling and a fine grain.
pub fn mat_plaster(r: &Ctx, name: &str, color: [f64; 4], scale: f64, rough: f64) -> Mat {
    let m = r.mat(name, "DITHERED");
    let g = &r.ng(&m);
    let co = g.texco("Object");
    let mott = g.noise(co, scale, 5.0, 0.6);
    let grain = g.noise(co, 140.0, 1.0, 0.5);
    let col = g.vscale(color, g.mad(mott, 0.16, 0.92));
    let b = g.shader(col, rough, 0.0, 0.2, g.bump(g.mad(grain, 0.6, g.mul(mott, 0.4)), 0.06, 0.002), ins![]);
    g.output(b.out(0));
    m
}

pub fn mat_plain(r: &Ctx, name: &str, color: [f64; 4], rough: f64, metal: f64, spec: f64, extra: &[(At, In)]) -> Mat {
    let m = r.mat(name, "DITHERED");
    let g = &r.ng(&m);
    let b = g.shader(color, rough, metal, spec, (), extra);
    g.output(b.out(0));
    m
}

/// Varnished parquet. UV map "plank" is (0..1 along, 0..1 across) per plank, "rand" two random numbers per plank: tone and brightness per plank, grain along the plank, the chamfer shading into a dark groove all round.
pub fn mat_parquet(r: &Ctx, l: &Cols<4>, plank_len: f64, plank_w: f64) -> Mat {
    let m = r.mat("Parquet", "DITHERED");
    let g = &r.ng(&m);
    let (pu, pv, _) = g.sep(g.node("ShaderNodeUVMap").prop("uv_map", "plank").out(0));
    let (r1, r2, _) = g.sep(g.node("ShaderNodeUVMap").prop("uv_map", "rand").out(0));
    let edge = g.mn(
        g.mn(g.mul(pu, plank_len), g.mul(g.inv(pu), plank_len)),
        g.mn(g.mul(pv, plank_w), g.mul(g.inv(pv), plank_w)),
    );
    let groove = g.sub(1.0, g.ss(edge, 0.0, 0.0009));
    let mut tone = g.mixc(l["floor_a"], l["floor_b"], r1);
    tone = g.vscale(tone, g.mad(r2, 0.3, 0.85));
    let grain_co = g.xyz(g.mul(pu, plank_len * 6.0), g.mul(pv, plank_w * 70.0), g.mul(r2, 31.0));
    let grain = g.noise_with(grain_co, 1.0, 5.0, 0.6, 0.35, "3D", ());
    let streak = g.ss(grain, 0.38, 0.72);
    let mut col = g.mixc(tone, g.vscale(tone, 0.62), g.mul(streak, 0.7));
    col = g.mixc(col, l["floor_groove"], g.mul(groove, 0.85));
    let relief = g.sub(g.mad(grain, 0.12, 0.0), g.mul(groove, 0.55));
    let b = g.shader(col, 0.3, 0.0, 0.55, g.bump(relief, 0.35, 0.002), ins![]);
    g.output(b.out(0));
    m
}

/// Night glass: clear, with a faint Fresnel reflection that smudges slightly.
pub fn mat_glass(r: &Ctx, l: &Cols<4>) -> Mat {
    let m = r.mat("Glass", "DITHERED");
    let g = &r.ng(&m);
    let fres = g.node("ShaderNodeFresnel");
    fres.set("IOR", 1.45);
    let smudge = g.noise(g.texco("Object"), 2.5, 4.0, 0.65);
    let refl = g.add(g.mul(fres.out(0), 0.9), g.mad(smudge, 0.03, 0.015));
    let gloss = g.node("ShaderNodeBsdfGlossy");
    gloss.set("Color", [0.9, 0.95, 1.0, 1.0]);
    gloss.set("Roughness", 0.03);
    let clear = g.node("ShaderNodeBsdfTransparent");
    clear.set("Color", l["glass"]);
    let mix = g.node("ShaderNodeMixShader");
    mix.set(0, refl);
    mix.set(1, clear.out(0));
    mix.set(2, gloss.out(0));
    g.output(mix.out(0));
    m
}

/// Painted aluminium slats: satin, slightly metallic.
pub fn mat_slat(r: &Ctx, l: &Cols<4>) -> Mat {
    let m = r.mat("BlindSlat", "DITHERED");
    let g = &r.ng(&m);
    let co = g.texco("Object");
    let streak = g.noise(g.mapping(co, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.05, 40.0, 40.0]), 8.0, 2.0, 0.5);
    let b = g.shader(g.vscale(l["slat"], g.mad(streak, 0.16, 0.92)), 0.36, 0.55, 0.6, (), ins![]);
    g.output(b.out(0));
    m
}

/// The neon tube: an emission whose strength is the set's `neon` parameter.
pub fn mat_neon(r: &Ctx, l: &Cols<4>) -> Mat {
    let m = r.mat("Neon", "DITHERED");
    let g = &r.ng(&m);
    let em = g.node("ShaderNodeEmission");
    em.set("Color", l["neon"]);
    em.set("Strength", g.mul(g.param("neon"), 9.0));
    let core = g.shader(l["neon_tube"], 0.25, 0.0, 0.5, (), ins![]);
    let mix = g.node("ShaderNodeMixShader");
    mix.set(0, g.ss(g.param("neon"), 0.0, 0.05));
    mix.set(1, core.out(0));
    mix.set(2, em.out(0));
    g.output(mix.out(0));
    m
}

/// Every emission of a material whose strength is linked or is neither 0 nor 1 (lit windows, the glow sheet, beacons; the
/// plain silhouettes at 1 keep their tone) times the output `name` of the set's parameter group.
pub fn scale_emission(nt: &Tree, params: &Group, name: &str) {
    let mut group = None;
    for n in nt.nodes() {
        let key = match n.idname() {
            "ShaderNodeEmission" => "Strength",
            "ShaderNodeBsdfPrincipled" => "Emission Strength",
            _ => continue,
        };
        let now = n.input(key);
        if matches!(now, In::Num(v) if (v - 1.0).abs() < 1e-9 || v == 0.0) {
            continue;
        }
        let group = *group.get_or_insert_with(|| nt.group(params));
        n.set(key, nt.math("MULTIPLY", now, group.out(name)));
    }
}
