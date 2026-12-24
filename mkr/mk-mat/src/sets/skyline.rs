//! Skyline set: a distant night city (dark facades, shader-lit windows, glow, beacons) around the set root.
use mk_base::palette::Palette;

/// The glow over the city: colour, reach (of its height) and level.
const GLOW_LAYERS: [(&str, f64, f64); 3] = [("gold", 0.16, 0.9), ("rose", 0.55, 0.9), ("iris", 1.0, 0.25)];

use crate::graph::Tree;
use crate::ins;
use crate::material::Mat;
use crate::nightkit as nk;

const PIXEL: f64 = 0.0006;

/// Walls: flat silhouette colour, ground fog and aerial perspective, plus emissive windows added after the haze.
pub fn facade_material(
    name: &str,
    palette: &Palette,
    win_slots: &[&str],
    haze_rgb: [f64; 3],
    fog: Option<(f64, f64)>,
) -> Mat {
    let m = nk::new_material(name, false);
    let nb: &Tree = &m;
    let uv = nb.texcoord("UV");
    let (u, v, _) = nb.sep(uv);
    let bid = nb.math1("ROUND", nb.attr_of("bid", "Fac", "GEOMETRY"));
    let wm = nb.attr_of("wm", "Fac", "GEOMETRY");
    let win = nb.attr("win");
    let wa = nb.attr_of("win", "Alpha", "GEOMETRY");
    let (cw, ch, ww) = nb.sep(win);
    let wh = wa;
    let lite = nb.attr("lite");
    let (pf, pc, st) = nb.sep(lite);
    let (c0, c1, c2) = nb.sep(nb.attr("cth"));
    let avg = nb.attr("avg");
    let wall = nb.attr("wall");
    let nrm = nb.geometry("Normal");
    let inc = nb.geometry("Incoming");
    let nz = nb.math1("ABSOLUTE", nb.sep(nrm).2);
    let ndv = nb.math1("ABSOLUTE", nb.vdot(nrm, inc));
    let dist = nb.cam_distance();
    let fp = nb.math("MULTIPLY", dist, PIXEL);
    let wmin = nb.math("MINIMUM", nb.math("MULTIPLY", cw, ww), nb.math("MULTIPLY", ch, wh));
    let a_win = nb.math("SUBTRACT", 1.0, nb.smooth(0.45, 1.1, nb.math("DIVIDE", fp, wmin)));
    let xc = nb.math("DIVIDE", fp, cw);
    let xf = nb.math("DIVIDE", fp, ch);
    let a_col = nb.math("SUBTRACT", 1.0, nb.smooth(0.7, 1.6, xc));
    let a_flr = nb.math("SUBTRACT", 1.0, nb.smooth(0.7, 1.6, xf));
    let fu = nb.math1("FRACT", u);
    let fv = nb.math1("FRACT", v);
    let iu = nb.math("SUBTRACT", u, fu);
    let iv = nb.math("SUBTRACT", v, fv);
    let hf = nb.with("ShaderNodeTexWhiteNoise", ins![0 => nb.comb(bid, iv, 7.0)]).prop("noise_dimensions", "3D");
    let hc = nb.with("ShaderNodeTexWhiteNoise", ins![0 => nb.comb(iu, iv, bid)]).prop("noise_dimensions", "3D");
    let rf = hf.out("Value");
    let rc = hc.out("Value");
    let f_tone = nb.sep(hf.out("Color")).0;
    let (r_col, r_str, _) = nb.sep(hc.out("Color"));
    let lit_floor = nb.math("LESS_THAN", rf, pf);
    let lit_cell = nb.math("LESS_THAN", rc, pc);
    let x_cell = nb.math("MULTIPLY", lit_floor, lit_cell);
    let edge = |f, half, soft| {
        nb.math_clamp(
            "MULTIPLY_ADD",
            nb.math("SUBTRACT", half, nb.math1("ABSOLUTE", nb.math("SUBTRACT", f, 0.5))),
            nb.math("DIVIDE", 1.0, nb.math("MAXIMUM", soft, 0.04)),
            0.5,
        )
    };
    let rect = nb.math(
        "MULTIPLY",
        edge(fu, nb.math("MULTIPLY", ww, 0.5), nb.math("MULTIPLY", xc, 0.7)),
        edge(fv, nb.math("MULTIPLY", wh, 0.5), nb.math("MULTIPLY", xf, 0.7)),
    );
    let area = nb.math("MULTIPLY", ww, wh);
    let v_win = nb.mixf(a_win, nb.math("MULTIPLY", x_cell, area), nb.math("MULTIPLY", x_cell, rect));
    let v_col = nb.mixf(a_col, nb.math("MULTIPLY", nb.math("MULTIPLY", lit_floor, pc), area), v_win);
    let v_pat = nb.mixf(a_flr, nb.math("MULTIPLY", nb.math("MULTIPLY", pf, pc), area), v_col);
    let last = *win_slots.last().expect("a facade has a window colour");
    let colours: [[f64; 3]; 4] = std::array::from_fn(|i| nk::rgb(palette, win_slots.get(i).unwrap_or(&last), 1.0));
    let mut cell_col = nb.mixc(nb.math("GREATER_THAN", r_col, c0), colours[0], colours[1]);
    cell_col = nb.mixc(nb.math("GREATER_THAN", r_col, c1), cell_col, colours[2]);
    cell_col = nb.mixc(nb.math("GREATER_THAN", r_col, c2), cell_col, colours[3]);
    let colour = nb.mixc(a_col, avg, cell_col);
    let gain = nb.math(
        "MULTIPLY",
        nb.mixf(a_col, 1.0, nb.math("ADD", 0.6, nb.math("MULTIPLY", r_str, 0.6))),
        nb.mixf(a_flr, 1.0, nb.math("ADD", 0.75, nb.math("MULTIPLY", f_tone, 0.4))),
    );
    let side = nb.mixf(nb.math("POWER", ndv, 0.5), 0.45, 1.0);
    let upright = nb.math("SUBTRACT", 1.0, nb.smooth(0.22, 0.4, nz));
    let above = nb.math("GREATER_THAN", v, 0.0);
    let ext = nb.math1(
        "EXPONENT",
        nb.math("MULTIPLY", nb.math("DIVIDE", dist, fog.map_or(1e9, |(distance, _)| 3.0 * distance)), -1.0),
    );
    let power = nb.math(
        "MULTIPLY",
        nb.math(
            "MULTIPLY",
            nb.math("MULTIPLY", v_pat, nb.math("MULTIPLY", st, gain)),
            nb.math("MULTIPLY", side, nb.math("MULTIPLY", upright, nb.math("MULTIPLY", wm, above))),
        ),
        ext,
    );
    let lights = nb.emission(colour, power);
    let z = nb.math("MULTIPLY", v, ch);
    let roof = nb.math("MULTIPLY", nb.smooth(0.7, 0.95, nz), 0.35);
    let rim = nb.math("MULTIPLY", nb.math("POWER", nb.math("SUBTRACT", 1.0, ndv), 2.0), 0.2);
    let tint = nk::rgb(palette, "hl_med", 1.0);
    let glass = nb.math(
        "MULTIPLY",
        nb.math("MULTIPLY", rect, a_win),
        nb.math("MULTIPLY", upright, nb.math("MULTIPLY", wm, above)),
    );
    let mut col = nb.mixc(nb.math("MULTIPLY", glass, 0.4), wall, nb.vscale(wall, 0.7));
    col = nb.mixc(roof, col, tint);
    col = nb.mixc(rim, col, tint);
    let mut shader = nb.emission(col, 1.0);
    if let Some((distance, cap)) = fog {
        shader = nk::haze(nb, shader, haze_rgb, distance, cap, 1.0);
    }
    let mist =
        nb.math("MULTIPLY", 0.28, nb.math1("EXPONENT", nb.math("MULTIPLY", nb.math("MAXIMUM", z, 0.0), -1.0 / 45.0)));
    let fog_col = {
        let gold = nk::rgb(palette, "gold", 1.0);
        let near: [f64; 3] = std::array::from_fn(|i| 0.8 * haze_rgb[i] + 0.2 * gold[i]);
        near
    };
    shader = nb.mix_shader(mist, shader, nb.emission(fog_col, 1.0));
    nb.output(nb.add_shader(shader, lights));
    m
}

/// The city's glow: additive layers of colour that fall off exponentially with height (`GLOW_LAYERS`: slot, reach as a share of the local glow height, level), scaled by the vertex attributes (`gl`: how much city there is across the frontage, `gh`: how high it reaches there) and faded to nothing at `top` m, where the sheet ends.
pub fn glow_material(name: &str, palette: &Palette, strength: f64, top: f64) -> Mat {
    let m = nk::new_material(name, true);
    let nb: &Tree = &m;
    m.setting("use_backface_culling", false);
    let (_, z, _) = nb.sep(nb.texcoord("UV"));
    let gl = nb.attr_of("gl", "Fac", "GEOMETRY");
    let gh = nb.attr_of("gh", "Fac", "GEOMETRY");
    let z = nb.math("MAXIMUM", z, 0.0);
    let end = nb.math("SUBTRACT", 1.0, nb.smooth(0.45 * top, top, z));
    let mut shader = nb.transparent();
    for (colour, reach, level) in GLOW_LAYERS {
        let fall = nb.math1("EXPONENT", nb.math("DIVIDE", z, nb.math("MULTIPLY", gh, -reach)));
        let gain = nb.math("MULTIPLY", nb.math("MULTIPLY", fall, gl), nb.math("MULTIPLY", end, level * strength));
        shader = nb.add_shader(shader, nb.emission(nk::rgb(palette, colour, 1.0), gain));
    }
    nb.output(shader);
    m
}

/// Dark land and trees: base to hl_low by the vertex tone, fading into the haze with distance, and (vertex `fade` 0 .. 1) emerging from the horizon colour.
pub fn land_material(name: &str, palette: &Palette, haze_rgb: [f64; 3], haze_dist: Option<f64>, cap: f64) -> Mat {
    let m = nk::new_material(name, false);
    let nb: &Tree = &m;
    let col =
        nb.mixc(nb.attr_of("tone", "Fac", "GEOMETRY"), nk::rgb(palette, "base", 1.0), nk::rgb(palette, "hl_low", 1.0));
    let mut shader = nb.emission(col, 1.0);
    if let Some(haze_dist) = haze_dist {
        shader = nk::haze(nb, shader, haze_rgb, haze_dist, cap, 1.0);
    }
    nb.output(nb.mix_shader(
        nb.smooth(0.0, 1.0, nb.attr_of("fade", "Fac", "GEOMETRY")),
        nb.emission(haze_rgb, 1.0),
        shader,
    ));
    m
}
