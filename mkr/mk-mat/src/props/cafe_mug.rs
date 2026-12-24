//! Cafe mug set: a cream saucer, and a hand-built speckled mug with a D handle, amber tea, a paper tea-bag tag on a cotton string and a wisp of steam. Two builders, each in its own frame (+Z up, metres):
use std::f64::consts::PI;

use crate::cafe_colors::{TILT, Tilt, mix};
use crate::graph::{In, Node, Out, Tree};
use crate::ins;
use crate::kit::{self, Cols, Kit};
use crate::material::Mat;

const MG_RING_K: f64 = 634.6651825433925;
const MUG_H: f64 = 0.095;
const MG_TAG_W: f64 = 0.014;
const MG_TAG_H: f64 = 0.022;
const MG_TAG_HY: f64 = 0.0075;

pub fn mg_set<'t>(_nt: &'t Tree, n: Node<'t>, i: usize, v: impl Into<In>) {
    n.set(i, v);
}

/// smoothstep(lo, hi, x) via Map Range; lo / hi / x may be sockets or floats.
pub fn mg_sstep<'t>(nt: &'t Tree, lo: impl Into<In>, hi: impl Into<In>, x: Out) -> Out {
    let lo = lo.into();
    let hi = hi.into();
    let n = nt.node("ShaderNodeMapRange");
    n.prop("interpolation_type", "SMOOTHSTEP");
    n.prop("clamp", true);
    mg_set(nt, n, 0, x);
    mg_set(nt, n, 1, lo);
    mg_set(nt, n, 2, hi);
    n.set(3, 0.0);
    n.set(4, 1.0);
    n.out(0)
}

pub fn mg_mixf<'t>(nt: &'t Tree, fac: impl Into<In>, a: impl Into<In>, b: impl Into<In>) -> Out {
    let a = a.into();
    let n = nt.node("ShaderNodeMix");
    n.prop("data_type", "FLOAT");
    mg_set(nt, n, 0, fac);
    mg_set(nt, n, 2, a);
    mg_set(nt, n, 3, b);
    n.out(0)
}

pub fn mg_mixc<'t>(nt: &'t Tree, fac: impl Into<In>, a: impl Into<In>, b: impl Into<In>) -> Out {
    let a = a.into();
    let b = b.into();
    let n = nt.node("ShaderNodeMix");
    n.prop("data_type", "RGBA");
    mg_set(nt, n, 0, fac);
    mg_set(nt, n, 6, a);
    mg_set(nt, n, 7, b);
    n.out(2)
}

pub fn mg_xyz<'t>(nt: &'t Tree, x: Out, y: Out, z: impl Into<In>) -> Out {
    let z = z.into();
    let n = nt.node("ShaderNodeCombineXYZ");
    for (i, v) in [In::from(x), In::from(y), In::from(z)].into_iter().enumerate() {
        mg_set(nt, n, i, v);
    }
    n.out(0)
}

pub fn mg_sepxyz<'t>(nt: &'t Tree, vec: Out) -> (Out, Out, Out) {
    let n = nt.node("ShaderNodeSeparateXYZ");
    n.set(0, vec);
    (n.out(0), n.out(1), n.out(2))
}

pub fn mg_noise<'t>(nt: &'t Tree, vec: Out, scale: f64, detail: f64, rough: f64, w: impl Into<In>) -> Out {
    let w = w.into();
    let n = nt.node("ShaderNodeTexNoise");
    if !w.is_keep() {
        n.prop("noise_dimensions", "4D");
        mg_set(nt, n, 1, w);
    }
    n.set(0, vec);
    n.set("Scale", scale);
    n.set("Detail", detail);
    n.set("Roughness", rough);
    n.out("Fac")
}

/// Round speckles: one random-radius dot per Voronoi cell (cell = 1/scale metres), kept when a per-cell random exceeds `gate` (0 = every cell, 1 = none; may be a socket).  Dot radius rmin..rmax in cell units.  Returns a 0..1 mask.
pub fn mg_speck<'t>(nt: &'t Tree, vec: Out, scale: f64, gate: impl Into<In>, rmin: f64, rmax: f64) -> Out {
    let gate = gate.into();
    let vo = nt.node("ShaderNodeTexVoronoi");
    vo.prop("voronoi_dimensions", "3D");
    vo.prop("feature", "F1");
    vo.set("Scale", scale);
    vo.set("Randomness", 1.0);
    vo.set("Vector", vec);
    let sp = nt.node("ShaderNodeSeparateColor");
    sp.set(0, vo.out("Color"));
    let rad = nt.math3("MULTIPLY_ADD", sp.out(1), rmax - rmin, rmin);
    let lo = nt.math("MULTIPLY", rad, 0.55);
    let out_of_dot = mg_sstep(nt, lo, rad, vo.out("Distance"));
    let dot = nt.math("SUBTRACT", 1.0, out_of_dot);
    let keep = nt.math("GREATER_THAN", sp.out(0), gate);
    nt.math("MULTIPLY", dot, keep)
}

/// The set's colours as linear RGBA: palette blends fitted to the reference hand-picked values (Rose Pine Dawn).
pub fn mg_colors(k: &Kit) -> Cols<4> {
    Cols(vec![
        ("rose", k.slot("rose")),
        ("love", k.slot("love")),
        ("oat", k.blend_with(&[("overlay", 0.75), ("gold", 0.25)], Tilt { hue: 10.0, chroma: 0.9, k: 0.95, ..TILT })),
        ("speck", k.blend_with(&[("text", 0.75), ("gold", 0.25)], Tilt { k: 1.05, ..TILT })),
        ("cream_lo", k.blend_with(&[("surface", 0.75), ("gold", 0.25)], Tilt { hue: 10.0, chroma: 1.2, ..TILT })),
        ("cream_hi", k.blend_with(&[("surface", 0.95), ("gold", 0.05)], Tilt { chroma: 1.3, ..TILT })),
        (
            "clay_lo",
            k.blend_with(&[("overlay", 0.65), ("gold", 0.35)], Tilt { hue: 10.0, chroma: 0.9, k: 0.85, ..TILT }),
        ),
        (
            "clay_hi",
            k.blend_with(&[("overlay", 0.85), ("gold", 0.15)], Tilt { hue: 10.0, chroma: 1.1, k: 0.95, ..TILT }),
        ),
        ("tea_lo", k.blend_with(&[("gold", 1.0)], Tilt { k: 0.83, ..TILT })),
        ("tea_mid", k.blend_with(&[("gold", 1.0)], Tilt { k: 0.71, ..TILT })),
        ("tea_hi", k.blend_with(&[("gold", 1.0)], Tilt { hue: -5.0, chroma: 1.1, k: 0.45, ..TILT })),
        ("string_lo", k.blend_with(&[("base", 0.65), ("gold", 0.35)], Tilt { hue: 15.0, chroma: 0.9, ..TILT })),
        ("paper_lo", k.blend_with(&[("gold", 0.6), ("overlay", 0.4)], Tilt { hue: 20.0, chroma: 1.5, ..TILT })),
        ("paper_hi", k.blend_with(&[("overlay", 0.6), ("gold", 0.4)], Tilt { hue: 20.0, chroma: 2.0, ..TILT })),
        ("eyelet", k.blend_with(&[("gold", 0.9), ("overlay", 0.1)], Tilt { hue: 10.0, k: 0.9, ..TILT })),
        ("leaf", k.blend(&[("pine", 0.85), ("foam", 0.15)])),
        ("steam_lo", k.blend(&[("hl_med", 0.65), ("iris", 0.35)])),
        ("steam_hi", k.slot("surface")),
    ])
}

/// Hand-glazed ceramic in object space (metres).  Mug: rose outside / cream inside (vertex attribute `glaze_in` blends over the lip with a wobbly dipped line), pooled deeper rose near the base, thin pale band near the lip, throwing-ring tint, two sizes of plum-brown speckles, bare oatmeal clay foot below a wavy glaze line with a rolled edge. Saucer: cream glaze + sparse speckles + bare foot ring.
pub fn mg_mat_glaze(k: &Kit, c: &Cols<4>, base: &str, saucer: bool) -> Mat {
    let m = k.new_mat(base);
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let tc = nt.node("ShaderNodeTexCoord");
    let p = tc.out("Object");
    let (x, y, z) = mg_sepxyz(nt, p);
    let h = MUG_H;
    let rose = c["rose"];
    let love = c["love"];
    let oat = c["oat"];
    let rose_deep = mix(rose, love, 0.45);
    let rose_thin = mix(rose, oat, 0.38);
    let spk_col = c["speck"];
    let ang = mg_xyz(nt, nt.math("MULTIPLY", x, 55.0), nt.math("MULTIPLY", y, 55.0), 0.37);
    let nl = mg_noise(nt, ang, 1.0, 1.0, 0.5, ());
    let zline;
    if saucer {
        zline = nt.math3("MULTIPLY_ADD", nt.math("SUBTRACT", nl, 0.5), 0.001, 0.00085);
    } else {
        zline = nt.math3("MULTIPLY_ADD", nt.math("SUBTRACT", nl, 0.5), 0.0036, 0.0049);
    }
    let clay =
        nt.math("SUBTRACT", 1.0, mg_sstep(nt, nt.math("SUBTRACT", zline, 0.00015), nt.math("ADD", zline, 0.00015), z));
    // the glaze's roll above the clay line (the mug only)
    let roll = (!saucer).then(|| {
        let up1 = mg_sstep(nt, zline, nt.math("ADD", zline, 0.0004), z);
        let up2 = mg_sstep(nt, nt.math("ADD", zline, 0.0004), nt.math("ADD", zline, 0.0016), z);
        nt.math("MULTIPLY", up1, nt.math("SUBTRACT", 1.0, up2))
    });
    let inside: In;
    if saucer {
        inside = In::from(1.0);
    } else {
        let gi = nt.node("ShaderNodeAttribute").prop("attribute_type", "GEOMETRY").prop("attribute_name", "glaze_in");
        let nlip = mg_noise(
            nt,
            mg_xyz(nt, nt.math("MULTIPLY", x, 75.0), nt.math("MULTIPLY", y, 75.0), 0.1),
            1.0,
            1.0,
            0.5,
            (),
        );
        let v = nt.math3("MULTIPLY_ADD", nt.math("SUBTRACT", nlip, 0.5), 0.55, gi.out("Fac"));
        inside = In::from(mg_sstep(nt, 0.4, 0.6, v));
    }
    // how thick the rose glaze lies, and its colour there (the mug only)
    let thick = (!saucer).then(|| {
        let t = nt.math("MULTIPLY", z, 1.0 / h);
        let deep = nt.math("SUBTRACT", 1.0, mg_sstep(nt, 0.02, 0.42, t));
        let thin = mg_sstep(nt, 0.89, 0.995, t);
        let mut ph = nt.math3("MULTIPLY_ADD", z, MG_RING_K, -0.012 * MG_RING_K);
        ph = nt.math("ADD", ph, nt.math("MULTIPLY", nt.math1("SINE", nt.math("MULTIPLY", z, 83.0)), 1.1));
        ph = nt.math("ADD", ph, nt.math("MULTIPLY", nt.math1("SINE", nt.math("MULTIPLY", z, 37.0)), 0.5));
        let ring = nt.math3("MULTIPLY_ADD", nt.math1("SINE", ph), 0.5, 0.5);
        let nb = mg_noise(nt, p, 22.0, 3.0, 0.55, ());
        let mut g = nt.math3("MULTIPLY_ADD", deep, 0.4, 0.37);
        g = nt.math3("MULTIPLY_ADD", thin, -0.4, g);
        g = nt.math3("MULTIPLY_ADD", ring, -0.1, g);
        g = nt.math_clamp("MULTIPLY_ADD", nb, 0.4, g);
        let ramp = kit::ramp(nt, &[(0.0, rose_thin), (0.5, rose), (1.0, rose_deep)], "LINEAR").set(0, g);
        (g, ramp.out(0))
    });
    let ncr = mg_noise(nt, p, 14.0, 2.0, 0.5, ());
    let cream_ramp = kit::ramp(nt, &[(0.3, c["cream_lo"]), (0.7, c["cream_hi"])], "LINEAR");
    cream_ramp.set(0, ncr);
    let g1: In;
    let g2: In;
    if saucer {
        g1 = (0.55).into();
        g2 = (0.86).into();
    } else {
        g1 = (mg_mixf(nt, inside, 0.66, 0.4)).into();
        g2 = (mg_mixf(nt, inside, 0.86, 0.66)).into();
    }
    let s1 = mg_speck(nt, p, 1250.0, g1, 0.1, 0.22);
    let s2 = mg_speck(nt, p, 380.0, g2, 0.09, 0.16);
    let spk = nt.math("MAXIMUM", s1, s2);
    let mut glaze = match thick {
        Some((_, rose)) => mg_mixc(nt, inside, rose, cream_ramp.out(0)),
        None => cream_ramp.out(0),
    };
    glaze = mg_mixc(nt, nt.math("MULTIPLY", spk, 0.9), glaze, spk_col);
    if let Some(roll) = roll {
        glaze = mg_mixc(nt, nt.math("MULTIPLY", roll, 0.55), glaze, rose_deep);
    }
    let ncl = mg_noise(nt, p, 260.0, 4.0, 0.6, ());
    let clay_ramp = kit::ramp(nt, &[(0.3, c["clay_lo"]), (0.7, c["clay_hi"])], "LINEAR");
    clay_ramp.set(0, ncl);
    let s3 = mg_speck(nt, p, 900.0, 0.45, 0.1, 0.24);
    let clay_c = mg_mixc(nt, nt.math("MULTIPLY", s3, 0.8), clay_ramp.out(0), spk_col);
    let base_c = mg_mixc(nt, clay, glaze, clay_c);
    let r_glaze: In;
    let coat;
    if let Some((g, _)) = thick {
        let r_rose = nt.math3("MULTIPLY_ADD", g, -0.14, 0.3);
        r_glaze = mg_mixf(nt, inside, r_rose, 0.3).into();
        coat = nt.math("MULTIPLY", mg_mixf(nt, inside, 0.32, 0.18), nt.math("SUBTRACT", 1.0, clay));
    } else {
        r_glaze = 0.3.into();
        coat = nt.math("MULTIPLY", 0.18, nt.math("SUBTRACT", 1.0, clay));
    }
    let rough = mg_mixf(nt, clay, nt.math3("MULTIPLY_ADD", spk, 0.12, r_glaze), 0.88);
    let spec = mg_mixf(nt, clay, 0.5, 0.25);
    let nf = mg_noise(nt, p, 1100.0, 3.0, 0.6, ());
    let hgt = nt.math3("MULTIPLY_ADD", spk, 0.6, nt.math("MULTIPLY", nf, 0.3));
    let bump = nt.node("ShaderNodeBump");
    bump.set("Distance", 0.0004);
    mg_set(nt, bump, 0, mg_mixf(nt, clay, 0.14, 0.6));
    mg_set(nt, bump, 2, hgt);
    let b = kit::principled(nt, out, ins!["Metallic" => 0.0, "Coat Roughness" => 0.06, "Coat IOR" => 1.5]);
    b.set("Base Color", base_c);
    b.set("Roughness", rough);
    b.set("Coat Weight", coat);
    b.set("Specular IOR Level", spec);
    b.set("Normal", bump.out("Normal"));
    m
}

/// Amber tea: glossy surface, colour deeper towards the wall / lighter in the middle (depth cue), faint subsurface.
pub fn mg_mat_tea(k: &Kit, c: &Cols<4>) -> Mat {
    let m = k.new_mat("tea");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let tc = nt.node("ShaderNodeTexCoord");
    let (x, y, _z) = mg_sepxyz(nt, tc.out("Object"));
    let rr = nt.math("POWER", nt.math("ADD", nt.math("MULTIPLY", x, x), nt.math("MULTIPLY", y, y)), 0.5);
    let f = mg_sstep(nt, 0.0, 0.0375, rr);
    let ra = kit::ramp(nt, &[(0.0, c["tea_lo"]), (0.55, c["tea_mid"]), (1.0, c["tea_hi"])], "LINEAR");
    ra.set(0, f);
    let nw =
        mg_noise(nt, mg_xyz(nt, nt.math("MULTIPLY", x, 90.0), nt.math("MULTIPLY", y, 90.0), 0.2), 1.0, 2.0, 0.5, ());
    let bump = nt.node("ShaderNodeBump");
    bump.set("Strength", 0.05);
    bump.set("Distance", 0.0002);
    bump.set("Height", nw);
    let b = kit::principled(
        nt,
        out,
        ins!["Roughness" => 0.04, "IOR" => 1.33, "Specular IOR Level" => 0.5, "Subsurface Weight" => 0.3, "Subsurface Radius" => [1.0, 0.45, 0.12], "Subsurface Scale" => 0.01],
    );
    b.set("Base Color", ra.out(0));
    b.set("Emission Color", ra.out(0));
    b.set("Emission Strength", 0.06);
    b.set("Normal", bump.out("Normal"));
    m
}

/// Two-ply cotton string: diagonal twist stripes along the tube UV (u = metres along, v = metres around).
pub fn mg_mat_string(k: &Kit, c: &Cols<4>) -> Mat {
    let m = k.new_mat("string");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let tc = nt.node("ShaderNodeTexCoord");
    let (u, v, _z) = mg_sepxyz(nt, tc.out("UV"));
    let ph =
        nt.math("MULTIPLY", nt.math("ADD", nt.math("MULTIPLY", u, 770.0), nt.math("MULTIPLY", v, 400.0)), 2.0 * PI);
    let ply = nt.math3("MULTIPLY_ADD", nt.math1("SINE", ph), 0.5, 0.5);
    let col = mg_mixc(nt, ply, c["string_lo"], c["cream_hi"]);
    let bump = nt.node("ShaderNodeBump");
    bump.set("Strength", 0.7);
    bump.set("Distance", 0.00015);
    bump.set("Height", ply);
    let b = kit::principled(
        nt,
        out,
        ins!["Roughness" => 0.92, "Specular IOR Level" => 0.25, "Sheen Weight" => 0.5, "Sheen Roughness" => 0.6],
    );
    b.set("Base Color", col);
    b.set("Normal", bump.out("Normal"));
    m
}

/// Pastel-gold paper tag (UV 0..1 over 14 x 22 mm): fibre noise, a pine leaf with a pale midrib, two rose text bars, a punched hole (alpha cut-out) with a darker eyelet ring.
pub fn mg_mat_tag(k: &Kit, c: &Cols<4>) -> Mat {
    let m = k.new_mat("tag");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let tc = nt.node("ShaderNodeTexCoord");
    let (u, v, _z) = mg_sepxyz(nt, tc.out("UV"));
    let x = nt.math("MULTIPLY", nt.math("SUBTRACT", u, 0.5), MG_TAG_W);
    let y = nt.math("MULTIPLY", nt.math("SUBTRACT", v, 0.5), MG_TAG_H);
    let soft_lt = |val, edge, w| nt.math("SUBTRACT", 1.0, mg_sstep(nt, edge - w, edge + w, val));
    let ca = 35f64.to_radians().cos();
    let sa = 35f64.to_radians().sin();
    let yl = nt.math("ADD", y, 0.0016);
    let xr = nt.math("ADD", nt.math("MULTIPLY", x, ca), nt.math("MULTIPLY", yl, sa));
    let yr = nt.math("ADD", nt.math("MULTIPLY", x, -sa), nt.math("MULTIPLY", yl, ca));
    let hl = 0.0042;
    let hw = 0.002;
    let rr = (hl * hl + hw * hw) / (2.0 * hw);
    let cc = rr - hw;
    let xx = nt.math("MULTIPLY", xr, xr);
    let d1 = nt.math("POWER", nt.math("ADD", xx, nt.math("POWER", nt.math("SUBTRACT", yr, cc), 2.0)), 0.5);
    let d2 = nt.math("POWER", nt.math("ADD", xx, nt.math("POWER", nt.math("ADD", yr, cc), 2.0)), 0.5);
    let mut leaf = nt.math("MULTIPLY", soft_lt(d1, rr, 0.00006), soft_lt(d2, rr, 0.00006));
    let rib = nt.math(
        "MULTIPLY",
        soft_lt(nt.math1("ABSOLUTE", yr), 0.00011, 3e-05),
        soft_lt(nt.math1("ABSOLUTE", nt.math("ADD", xr, 0.0004)), 0.0034, 0.0003),
    );
    leaf = nt.math("MULTIPLY", leaf, nt.math("SUBTRACT", 1.0, nt.math("MULTIPLY", rib, 0.9)));
    let bar = |cx_half, cy, hh| {
        nt.math(
            "MULTIPLY",
            soft_lt(nt.math1("ABSOLUTE", x), cx_half, 0.0002),
            soft_lt(nt.math1("ABSOLUTE", nt.math("SUBTRACT", y, cy)), hh, 8e-05),
        )
    };
    let bars = nt.math("MAXIMUM", bar(0.0042, -0.0074, 0.00038), bar(0.0027, -0.0088, 0.00038));
    let nfib = mg_noise(nt, tc.out("Object"), 900.0, 4.0, 0.6, ());
    let paper_ramp = kit::ramp(nt, &[(0.3, c["paper_lo"]), (0.7, c["paper_hi"])], "LINEAR");
    paper_ramp.set(0, nfib);
    let hy = MG_TAG_HY;
    let dh = nt.math(
        "POWER",
        nt.math("ADD", nt.math("MULTIPLY", x, x), nt.math("POWER", nt.math("SUBTRACT", y, hy), 2.0)),
        0.5,
    );
    let alpha = mg_sstep(nt, 0.00078, 0.0009, dh);
    let ringm =
        nt.math("SUBTRACT", 1.0, mg_sstep(nt, 0.0, 0.0003, nt.math1("ABSOLUTE", nt.math("SUBTRACT", dh, 0.00115))));
    let mut col = mg_mixc(nt, nt.math("MULTIPLY", ringm, 0.55), paper_ramp.out(0), c["eyelet"]);
    col = mg_mixc(nt, nt.math("MULTIPLY", bars, 0.85), col, c["love"]);
    col = mg_mixc(nt, nt.math("MULTIPLY", leaf, 0.92), col, c["leaf"]);
    let bump = nt.node("ShaderNodeBump");
    bump.set("Strength", 0.12);
    bump.set("Distance", 0.0002);
    bump.set("Height", nfib);
    let b = kit::principled(
        nt,
        out,
        ins!["Roughness" => 0.74, "Specular IOR Level" => 0.3, "Sheen Weight" => 0.25, "Sheen Roughness" => 0.5],
    );
    b.set("Base Color", col);
    b.set("Alpha", alpha);
    b.set("Normal", bump.out("Normal"));
    m.setting("surface_render_method", "DITHERED");
    m
}

/// Wispy steam: alpha = steam * across-bell * height fade * scrolling stretched noise (time = frame / fps, seconds). The strength is the root's `steam` property.
pub fn mg_mat_steam(k: &Kit, c: &Cols<4>) -> Mat {
    let m = k.new_mat("steam");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let steam = nt.math("MAXIMUM", nt.math("MINIMUM", k.param(nt, "steam"), 1.0), 0.0);
    let tc = nt.node("ShaderNodeTexCoord");
    let (u, v, _z) = mg_sepxyz(nt, tc.out("UV"));
    let seed =
        nt.node("ShaderNodeAttribute").prop("attribute_type", "GEOMETRY").prop("attribute_name", "seed").out("Fac");
    let edge = nt.math1("ABSOLUTE", nt.math3("MULTIPLY_ADD", u, 2.0, -1.0));
    let bell = nt.math("POWER", mg_sstep(nt, 0.0, 1.0, nt.math("SUBTRACT", 1.0, edge)), 1.3);
    let fade = nt.math("MULTIPLY", mg_sstep(nt, 0.0, 0.1, v), nt.math("SUBTRACT", 1.0, mg_sstep(nt, 0.3, 1.0, v)));
    let tv = k.clock(nt);
    let scrolled = |kxy: f64, kz: f64, speed: f64, so: f64| {
        let mp = nt.node("ShaderNodeMapping");
        mp.set("Scale", [kxy, kxy, kz]);
        let loc = mg_xyz(
            nt,
            nt.math("MULTIPLY", seed, 31.7 * so),
            nt.math("MULTIPLY", seed, 17.3 * so),
            nt.math("MULTIPLY", tv, -speed),
        );
        mp.set("Vector", tc.out("Object"));
        mp.set("Location", loc);
        mp.out(0)
    };
    let n1 = mg_noise(nt, scrolled(85.0, 22.0, 1.55, 1.0), 1.0, 4.0, 0.55, ());
    let n2 = mg_noise(nt, scrolled(24.0, 13.0, 0.95, 0.7), 1.0, 3.0, 0.5, ());
    let mx = nt.math("ADD", nt.math("MULTIPLY", n1, 0.62), nt.math("MULTIPLY", n2, 0.38));
    let thr = nt.math3("MULTIPLY_ADD", steam, -0.12, 0.5);
    let mask = mg_sstep(nt, thr, nt.math("ADD", thr, 0.26), mx);
    let geo = nt.node("ShaderNodeNewGeometry");
    let dt = nt.node("ShaderNodeVectorMath");
    dt.prop("operation", "DOT_PRODUCT");
    dt.set(0, geo.out("Normal"));
    dt.set(1, geo.out("Incoming"));
    let facing = mg_sstep(nt, 0.1, 0.55, nt.math1("ABSOLUTE", dt.out("Value")));
    let alpha = nt.math(
        "MULTIPLY",
        nt.math("MULTIPLY", steam, 0.85),
        nt.math("MULTIPLY", nt.math("MULTIPLY", bell, fade), nt.math("MULTIPLY", mask, facing)),
    );
    let cs = nt.math("MULTIPLY", bell, mask);
    let col = mg_mixc(nt, mg_sstep(nt, 0.25, 1.0, cs), c["steam_lo"], c["steam_hi"]);
    let b = kit::principled(nt, out, ins!["Roughness" => 1.0, "Specular IOR Level" => 0.0]);
    b.set("Base Color", col);
    b.set("Alpha", alpha);
    m.setting("surface_render_method", "BLENDED");
    m.setting("use_backface_culling", false);
    m.setting("show_transparent_back", true);
    m
}
