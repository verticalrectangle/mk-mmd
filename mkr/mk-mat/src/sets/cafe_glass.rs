//! The cafe window glass in Blender: the packed condensation noise image and the rain-on-glass material. The layout maths (opening, UV map, panes, noise image, splat list) is pure numpy in cafe_maths.py.
use mk_base::rng::PyRandom;

use crate::graph::{Group, In, Out, Tree};
use crate::ins;
use crate::material::Mat;
use crate::ng::Ng;

/// A splat's own numbers as inputs of its group, in the order they are drawn.
const SPLAT_INPUTS: [&str; 8] = ["ts", "u", "v", "r", "dwell", "run", "run_t", "ph"];

/// One splat's sockets.
pub struct Splat {
    pub t: Out,
    pub u: Out,
    pub v: Out,
    pub r: Out,
    pub dwell: Out,
    pub run: Out,
    pub run_t: Out,
    pub ph: Out,
}

const SIN_TH: f64 = 0.82;
const OPEN_H: f64 = 2.0300000000000002;
const OPEN_W: f64 = 2.4;
const K_FOG: f64 = 1.22;
const CLEAR_TINT: [f64; 3] = [0.97, 0.985, 1.0];

/// Spherical-cap drop of contact radius r: normal tilt = d * sinth / r inside the rim, none outside.
pub fn dome<'t>(g: &Ng<'t>, dvec: Out, r: Out, sinth: impl Into<In>, feather: f64) -> (Out, Out) {
    let sinth = sinth.into();
    let dl = g.vm1("LENGTH", dvec);
    let inside = g.inv(g.ss(dl, g.mul(r, 1.0 - feather), r));
    (g.vscale(dvec, g.mul(g.div(sinth, r), inside)), inside)
}

/// Beaded droplets: one jittered drop per Voronoi cell (random radius, capped to the cell so no dome is cut), some cells empty. -> (tilt, coverage).
pub fn beads<'t>(g: &Ng<'t>, p: Out, cell: f64, rmin: f64, rmax: f64, dens: Out, weight: impl Into<In>) -> (Out, Out) {
    let weight = weight.into();
    let vor = g.voronoi(p, 1.0 / cell, "2D", "F1", 1.0);
    let free = g.voronoi(p, 1.0 / cell, "2D", "N_SPHERE_RADIUS", 1.0).out("Radius");
    let (cr, cg, _) = g.sep(vor.out("Color"));
    let r = g.mn(g.mad(g.pw(cr, 1.5), rmax - rmin, rmin), g.mul(free, 0.98 * cell));
    let keep = g.lt(cg, dens);
    let (tilt, inside) = dome(g, g.vm("SUBTRACT", p, vor.out("Position")), r, SIN_TH, 0.1);
    let k = if weight.is_keep() { keep } else { g.mul(keep, weight) };
    (g.vscale(tilt, k), g.mul(inside, keep))
}

/// Drops sliding down in columns of width cw (one per column with probability p_exist), each with a wet trail behind it. Heads travel top to bottom and wrap; the speed stutters (stick-slip). -> (tilt, wipe mask).
pub fn runners<'t>(
    g: &Ng<'t>,
    p: Out,
    t: Out,
    cw: f64,
    seed: f64,
    p_exist: f64,
    sp: [f64; 2],
    rad: [f64; 2],
    trail_k: f64,
) -> (Out, Out) {
    let (x, y, _) = g.sep(p);
    let ci = g.fl(g.div(x, cw));
    let lx = g.sub(x, g.mul(ci, cw));
    let (v0, col) = g.white("1D", g.add(ci, seed), ());
    let (r_, g_, b_) = g.sep(col);
    let ex = g.lt(v0, p_exist);
    let cx = g.mul(g.mad(r_, 0.5, 0.25), cw);
    let speed = g.mad(g_, sp[1] - sp[0], sp[0]);
    let h = OPEN_H + 0.6;
    let stutter = g.mul(g.m1("SINE", g.mad(g.mul(t, 1.9), 1.0, g.mul(b_, 40.0))), 0.22);
    let s = g.fr(g.add(g.div(g.mul(g.add(t, stutter), speed), h), b_));
    let yh = g.sub(OPEN_H + 0.3, g.mul(s, h));
    let rr = g.mad(g.div(v0, p_exist), rad[1] - rad[0], rad[0]);
    let qx = g.div(g.sub(lx, cx), rr);
    let dy = g.sub(y, yh);
    let q = g.xyz(qx, g.div(dy, g.mul(rr, 1.35)), 0.0);
    let inside = g.mul(g.inv(g.ss(g.vm1("LENGTH", q), 0.88, 1.0)), ex);
    let head = g.vscale(q, g.mul(inside, SIN_TH));
    let tw = g.mul(rr, trail_k);
    let ax = g.ab(g.sub(lx, cx));
    let above = g.ss(dy, 0.0, rr);
    let fade = g.mul(g.inv(g.ss(dy, 0.25, 1.9)), ex);
    let trail = g.mul(g.mul(g.inv(g.ss(ax, g.mul(tw, 0.35), tw)), above), fade);
    let ridge = g.mul(g.mul(g.div(g.sub(lx, cx), tw), 0.3), trail);
    let wide = g.mul(g.mul(g.inv(g.ss(ax, tw, g.mul(tw, 2.2))), above), g.mul(g.inv(g.ss(dy, 0.9, 2.2)), ex));
    (g.vm("ADD", head, g.xyz(ridge, 0.0, 0.0)), g.mx(inside, wide))
}

/// One rain splat that lands at clip time s['t']: a star-shaped crown that relaxes into a round drop, waits, then runs down leaving a trail; scatters tiny beads around the impact. s holds sockets (see splat_group). -> (tilt, wipe, bead boost).
pub fn splat<'t>(g: &Ng<'t>, p: Out, t: Out, s: &Splat) -> (Out, Out, Out) {
    let (x, y, _) = g.sep(p);
    let pu = g.mul(s.u, OPEN_W);
    let pv = g.mul(s.v, OPEN_H);
    let r0 = s.r;
    let dt = g.sub(t, s.t);
    let born = g.gt(dt, 0.0);
    let tau = g.mx(dt, 0.0);
    let e1 = g.m1("EXPONENT", g.mul(tau, -1.0 / 0.13));
    let rho = g.mul(g.mad(e1, 1.5, 1.0), r0);
    let e2 = g.m1("EXPONENT", g.mul(tau, -1.0 / 0.2));
    let sinth = g.mad(g.inv(e2), 0.42, 0.4);
    let f = g.sat(g.div(g.mx(g.sub(tau, s.dwell), 0.0), s.run_t));
    let run = g.mul(g.mul(f, g.mad(f, -2.0, 3.0)), s.run);
    let cy = g.sub(pv, run);
    let dx = g.sub(x, pu);
    let dy = g.sub(y, cy);
    let ang = g.m("ARCTAN2", dy, dx);
    let wob = g.mul(e1, g.mul(g.m1("COSINE", g.mad(ang, 5.0, s.ph)), 0.32));
    let r = g.mul(rho, g.add(wob, 1.0));
    let (mut tilt, inside) = dome(g, g.xyz(dx, dy, 0.0), r, sinth, 0.1);
    let tw = g.mul(r0, 0.3);
    let ax = g.ab(dx);
    let half = g.mul(r0, 0.5);
    let span = g.mul(g.ss(dy, 0.0, half), g.inv(g.ss(g.sub(y, pv), 0.0, half)));
    let trail = g.mul(g.inv(g.ss(ax, g.mul(tw, 0.35), tw)), span);
    let ridge = g.mul(g.mul(g.div(dx, tw), 0.3), trail);
    let wide = g.mul(g.inv(g.ss(ax, tw, g.mul(tw, 2.2))), span);
    tilt = g.vscale(g.vm("ADD", tilt, g.xyz(ridge, 0.0, 0.0)), born);
    let wipe = g.mul(g.mx(inside, wide), born);
    let dist = g.vm1("LENGTH", g.xyz(g.sub(x, pu), g.sub(y, pv), 0.0));
    let boost = g.mul(g.inv(g.ss(dist, g.mul(r0, 2.2), g.mul(r0, 4.6))), born);
    (tilt, wipe, boost)
}

/// The splat shader as a node group (inputs P, t and the splat's own parameters SPLAT_INPUTS; outputs tilt, wipe, boost): built once and instanced per splat, which keeps the material small to build.
pub fn splat_group(name: &str) -> Group {
    let tree = Tree::new();
    tree.socket("P", false, "NodeSocketVector", ());
    tree.socket("t", false, "NodeSocketFloat", ());
    for k in SPLAT_INPUTS {
        tree.socket(k, false, "NodeSocketFloat", ());
    }
    tree.socket("tilt", true, "NodeSocketVector", ());
    tree.socket("wipe", true, "NodeSocketFloat", ());
    tree.socket("boost", true, "NodeSocketFloat", ());
    let g = &Ng::new(&tree, None);
    let gi = g.node("NodeGroupInput");
    let go = g.node("NodeGroupOutput");
    let [t, u, v, r, dwell, run, run_t, ph] = SPLAT_INPUTS.map(|k| gi.out(k));
    let (tilt, wipe, boost) = splat(g, gi.out("P"), gi.out("t"), &Splat { t, u, v, r, dwell, run, run_t, ph });
    go.set("tilt", tilt).set("wipe", wipe).set("boost", boost);
    tree.into_group(name)
}

/// Tangent-space normal tilt (vector, xy) of all the rain on the glass. -> (tilt, wipe)
pub fn glass_tilt<'t>(
    g: &Ng<'t>,
    p: Out,
    t: Out,
    splats: &[[f64; 4]],
    rng: &mut PyRandom,
    splat_grp: &Group,
) -> (Out, Out) {
    // every splat's numbers first, so the stream is read in one order whatever the nodes ask
    let drawn: Vec<[f64; 8]> = splats
        .iter()
        .map(|&[ts, u, v, r]| {
            let (dwell, run) = (rng.uniform(0.35, 1.0), rng.uniform(0.1, 0.42));
            [ts, u, v, r, dwell, run, rng.uniform(1.3, 3.0), rng.uniform(0.0, 6.28)]
        })
        .collect();
    let mut tilt: Option<Out> = None;
    let (mut wipe, mut boost): (In, In) = (0.0.into(), 0.0.into());
    for values in &drawn {
        let n = g.group(splat_grp).set("P", p).set("t", t);
        for (k, v) in SPLAT_INPUTS.iter().zip(values) {
            n.set(*k, *v);
        }
        let tl = n.out("tilt");
        tilt = Some(tilt.map_or(tl, |v| g.vm("ADD", v, tl)));
        wipe = g.mx(wipe, n.out("wipe")).into();
        boost = g.mx(boost, n.out("boost")).into();
    }
    let mut tilt = tilt.unwrap_or_else(|| g.xyz(0.0, 0.0, 0.0));
    for (cw, seed, pe, sp, rad, tk) in
        [(0.1, 3.0, 0.72, [0.02, 0.06], [0.0042, 0.0065], 0.55), (0.17, 41.0, 0.55, [0.04, 0.1], [0.007, 0.0105], 0.45)]
            .into_iter()
    {
        let (tl, wp) = runners(g, p, t, cw, seed, pe, sp, rad, tk);
        tilt = g.vm("ADD", tilt, tl);
        wipe = g.mx(wipe, wp).into();
    }
    let (x, y, _) = g.sep(p);
    let film = g.noise(g.xyz(g.mul(x, 9.0), g.add(g.mul(y, 0.9), g.mul(t, -0.05)), 0.0), 1.0, 2.0, 0.5);
    tilt = g.vm("ADD", tilt, g.xyz(g.mul(g.sub(film, 0.5), 0.16), 0.0, 0.0));
    let dist = g.node("ShaderNodeCameraData").out("View Distance");
    let w_tny = g.inv(g.ss(dist, 1.6, 3.6));
    let w_sml = g.inv(g.ss(dist, 3.2, 7.0));
    let cl = g.mad(g.noise(p, 4.0, 2.0, 0.5), 1.5, 0.3);
    let (t_hero, m_hero) = beads(g, p, 0.105, 0.007, 0.016, g.mul(0.2, cl), ());
    let (t_big, m_big) = beads(g, p, 0.055, 0.0045, 0.0105, g.mul(0.3, cl), ());
    let (t_med, m_med) = beads(g, p, 0.026, 0.0028, 0.006, g.mul(0.42, cl), ());
    let (t_sml, m_sml) = beads(g, p, 0.0115, 0.0012, 0.003, g.add(g.mul(0.5, cl), g.mul(boost, 0.6)), w_sml);
    let (t_tny, m_tny) = beads(g, p, 0.0052, 0.0005, 0.0014, g.add(g.mul(0.55, cl), g.mul(boost, 0.8)), w_tny);
    let mut beads = t_hero;
    let mut cover = m_hero;
    for (tl, own) in [(t_big, m_big), (t_med, m_med), (t_sml, m_sml), (t_tny, m_tny)].into_iter() {
        beads = g.vm("ADD", beads, g.vscale(tl, g.inv(cover)));
        cover = g.mx(cover, own);
    }
    tilt = g.vm("ADD", tilt, g.vscale(beads, g.inv(wipe)));
    let In::Link(wipe) = wipe else { unreachable!("the runners always wipe") };
    (tilt, wipe)
}

/// The window glass material: its normal comes from the procedural rain, its condensation fog from the noise image; `fog_tint` is the linear colour of the condensation. `kind` "refract" (default): seen from the room it is Principled glass, refracting by EEVEE's screen-space ray tracing as a slab, and from outside alpha-transparent. "clear": the pane is alpha-transparent from both sides (the drops milky glossy beads, the fog a translucent veil, the street seen straight through), which any renderer draws: mkr draws no raytraced refraction and leaves a scene with a refracting pane to Blender.
pub fn mat_glass(
    name: &str,
    params: &Group,
    splat_grp: &Group,
    splats: &[[f64; 4]],
    rng: &mut PyRandom,
    fog_tint: [f64; 4],
    fog_img: &str,
    kind: &'static str,
) -> Mat {
    let m = Mat::new(name);
    m.setting("surface_render_method", "DITHERED");
    let g = &Ng::new(&m, Some(params));
    let uvn = g.node("ShaderNodeUVMap").prop("uv_map", "UVMap");
    let (u, v, _) = g.sep(uvn.out(0));
    let p = g.xyz(g.mul(u, OPEN_W), g.mul(v, OPEN_H), 0.0);
    let t = g.param("clip_t");
    let tex = g
        .node("ShaderNodeTexImage")
        .image(fog_img)
        .prop("interpolation", "Linear")
        .prop("extension", "EXTEND")
        .prop("projection", "FLAT");
    tex.set("Vector", uvn.out(0));
    let nfog = g.sep(tex.out("Color")).0;
    let fk = g.mul(g.param("fog"), K_FOG);
    let f = g.ss(nfog, g.sub(1.0, fk), g.sub(K_FOG, fk));
    let (tilt, _wipe) = glass_tilt(g, p, t, splats, rng, splat_grp);
    let (tx, ty, _) = g.sep(tilt);
    let tz = g.sq(g.mx(g.sub(1.0, g.add(g.mul(tx, tx), g.mul(ty, ty))), 0.04));
    let side = g.mad(g.node("ShaderNodeNewGeometry").out("Backfacing"), -2.0, 1.0);
    let enc = g.rgb(g.mad(g.mul(tz, side), 0.5, 0.5), g.mad(tx, 0.5, 0.5), g.mad(g.mul(ty, side), 0.5, 0.5));
    let nm = g.node("ShaderNodeNormalMap").prop("space", "OBJECT");
    nm.set("Color", enc);
    let a_drop = g.mul(g.pw(g.sat(g.div(g.vm1("LENGTH", tilt), 0.8)), 1.1), 0.6);
    let back = g.shader(g.mixc([0.96, 0.98, 1.0], fog_tint, f), g.mixf(0.05, 0.5, f), 0.0, 0.8, nm.out(0), ins!["Alpha" => g.mx(a_drop, g.mul(f, 0.8)), "Emission Color" => fog_tint, "Emission Strength" => g.mul(f, 0.1)]);
    if kind == "clear" {
        g.output(back.out(0));
        m.setting("use_raytrace_refraction", false);
        return m;
    }
    let base = g.mixc(CLEAR_TINT, fog_tint, f);
    let grain = g.noise(g.xyz(g.mul(u, 90.0), g.mul(v, 76.0), 0.0), 1.0, 3.0, 0.55);
    let rough = g.mixf(0.012, g.mad(grain, 0.3, 0.42), f);
    let trans = g.mixf(1.0, 0.66, f);
    let specl = g.mixf(0.14, 1.0, g.param("refl"));
    let front = g.shader(base, rough, 0.0, specl, nm.out(0), ins!["Transmission Weight" => trans, "IOR" => 1.45, "Emission Color" => fog_tint, "Emission Strength" => g.mul(f, 0.1)]);
    let mix = g.node("ShaderNodeMixShader");
    mix.set(0, g.node("ShaderNodeNewGeometry").out("Backfacing"));
    mix.set(1, front.out(0));
    mix.set(2, back.out(0));
    g.output(mix.out(0)).set("Thickness", 0.004);
    m.setting("use_raytrace_refraction", true);
    m.setting("use_screen_refraction", true); // the same switch under its older name
    m.setting("thickness_mode", "SLAB");
    m
}
