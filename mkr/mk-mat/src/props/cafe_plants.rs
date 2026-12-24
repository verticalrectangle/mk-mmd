//! Plants of the cafe: a trailing pothos on the window sill (`cafe_pothos`), a haworthia in a small white pot (`cafe_haworthia`) and a floor monstera (`cafe_monstera`). Each is its own prop with its own root; they share a private leaf toolkit (spine frames, polylines, shader-node shorthands) and the per-vertex data their shaders read.
use crate::graph::{In, Out, Tree};
use crate::ins;
use crate::kit::{self, Kit};
use crate::material::Mat;

const COLORS: &[(&str, &[(&str, f64)])] = &[
    ("soil_dark", &[("hl_high", 0.65), ("gold", 0.35), ("k", 0.4)]),
    ("soil_mid", &[("hl_high", 0.65), ("gold", 0.35), ("k", 0.5)]),
    ("soil_light", &[("hl_high", 0.7), ("gold", 0.3), ("k", 0.7)]),
    ("soil_fleck", &[("hl_high", 0.8), ("gold", 0.2)]),
    ("glaze_light", &[("surface", 0.5), ("rose", 0.5)]),
    ("glaze_deep", &[("rose", 0.65), ("base", 0.35)]),
    ("glaze_fleck_light", &[("overlay", 1.0)]),
    ("glaze_fleck_dark", &[("rose", 0.65), ("overlay", 0.35), ("k", 0.6)]),
    ("terracotta_a", &[("gold", 0.5), ("muted", 0.5), ("k", 1.2)]),
    ("terracotta_b", &[("gold", 0.5), ("hl_high", 0.5)]),
    ("cream_a", &[("overlay", 1.0)]),
    ("cream_b", &[("overlay", 0.75), ("gold", 0.25)]),
    ("cream_fleck_cool", &[("muted", 1.0)]),
    ("cream_fleck_warm", &[("overlay", 0.6), ("gold", 0.4), ("k", 0.55)]),
    ("sage_a", &[("foam", 0.65), ("hl_low", 0.35), ("k", 1.1), ("hue", -70.0), ("chroma", 1.5)]),
    ("sage_b", &[("foam", 0.65), ("overlay", 0.35), ("k", 0.95), ("hue", -65.0), ("chroma", 2.0)]),
    ("sage_fleck", &[("surface", 0.8), ("foam", 0.2)]),
    ("poth_deep", &[("foam", 1.0), ("k", 0.65), ("hue", -45.0), ("chroma", 1.25)]),
    ("poth_mid", &[("foam", 1.0), ("k", 0.95), ("hue", -50.0), ("chroma", 1.25)]),
    ("poth_lime", &[("gold", 0.65), ("overlay", 0.35), ("k", 0.7), ("hue", 65.0), ("chroma", 1.5)]),
    ("poth_yellow", &[("gold", 0.65), ("base", 0.35), ("k", 0.95), ("hue", 30.0), ("chroma", 1.25)]),
    ("poth_cream", &[("gold", 0.5), ("surface", 0.5), ("k", 1.15), ("hue", 35.0)]),
    ("poth_young", &[("gold", 0.65), ("surface", 0.35), ("k", 1.05), ("hue", 60.0), ("chroma", 1.25)]),
    ("poth_vein", &[("gold", 0.2), ("overlay", 0.8), ("k", 1.1), ("hue", 60.0), ("chroma", 1.75)]),
    ("poth_under", &[("foam", 0.65), ("overlay", 0.35), ("k", 1.3), ("hue", -65.0), ("chroma", 2.0)]),
    ("poth_stem_dark", &[("foam", 0.8), ("overlay", 0.2), ("k", 0.75), ("hue", -60.0), ("chroma", 2.25)]),
    ("poth_stem_light", &[("foam", 0.8), ("overlay", 0.2), ("k", 1.15), ("hue", -65.0), ("chroma", 2.0)]),
    ("mons_dark", &[("foam", 1.0), ("k", 0.65), ("hue", -40.0), ("chroma", 1.25)]),
    ("mons_light", &[("foam", 0.8), ("surface", 0.2), ("k", 0.65), ("hue", -40.0), ("chroma", 2.5)]),
    ("mons_margin", &[("foam", 0.8), ("hl_low", 0.2), ("k", 1.05), ("hue", -45.0), ("chroma", 1.75)]),
    ("mons_cross", &[("foam", 0.8), ("surface", 0.2), ("k", 1.3), ("hue", -45.0), ("chroma", 1.5)]),
    ("mons_young", &[("foam", 0.8), ("base", 0.2), ("k", 1.35), ("hue", -55.0), ("chroma", 2.25)]),
    ("mons_vein", &[("foam", 0.8), ("surface", 0.2), ("k", 1.2), ("hue", -45.0), ("chroma", 1.75)]),
    ("mons_rib", &[("foam", 0.65), ("overlay", 0.35), ("k", 1.2), ("hue", -40.0), ("chroma", 2.5)]),
    ("mons_under", &[("foam", 0.8), ("surface", 0.2), ("k", 1.2), ("hue", -45.0), ("chroma", 1.5)]),
    ("mons_stem_dark", &[("foam", 1.0), ("k", 1.15), ("hue", -55.0)]),
    ("mons_stem_light", &[("foam", 0.8), ("base", 0.2), ("k", 1.25), ("hue", -60.0), ("chroma", 1.75)]),
    ("aerial_root", &[("hl_med", 0.55), ("gold", 0.45), ("k", 0.7)]),
    ("haw_leaf", &[("foam", 0.65), ("hl_high", 0.35), ("k", 0.53), ("hue", -50.0), ("chroma", 2.0)]),
    ("haw_leaf_light", &[("foam", 0.65), ("hl_high", 0.35), ("k", 0.62), ("hue", -50.0), ("chroma", 2.0)]),
    ("haw_band", &[("gold", 0.2), ("surface", 0.8), ("k", 0.8), ("hue", 35.0), ("chroma", 1.25)]),
    ("haw_tip", &[("surface", 0.7), ("foam", 0.3)]),
    ("haw_pot", &[("overlay", 0.8), ("surface", 0.2), ("k", 0.8)]),
    ("haw_pot_cool", &[("overlay", 0.8), ("muted", 0.2), ("k", 0.9), ("chroma", 0.5)]),
    ("haw_pot_dark", &[("overlay", 0.8), ("muted", 0.2), ("k", 0.55), ("chroma", 0.5)]),
    ("haw_sand_dark", &[("hl_high", 0.65), ("gold", 0.35), ("k", 0.36)]),
    ("haw_sand_light", &[("hl_high", 0.65), ("gold", 0.35), ("k", 0.45)]),
    ("haw_stone_a", &[("overlay", 0.65), ("surface", 0.35), ("k", 0.8), ("chroma", 1.75)]),
    ("haw_stone_b", &[("base", 0.5), ("surface", 0.5), ("k", 0.65), ("chroma", 2.25)]),
    ("haw_stone_c", &[("base", 0.8), ("rose", 0.2), ("k", 0.8), ("chroma", 1.25)]),
];

pub fn c(k: &Kit, name: &str) -> [f64; 4] {
    k.blend_of(COLORS, name)
}

/// Product of sockets and numbers.
pub fn mul<'t>(nt: &'t Tree, xs: &[In]) -> Out {
    let mut out = xs[0];
    for &x in &xs[1..] {
        out = nt.math("MULTIPLY", out, x).into();
    }
    let In::Link(out) = out else { panic!("a product needs two factors") };
    out
}

pub fn range<'t>(
    nt: &'t Tree,
    val: Out,
    fmin: impl Into<In>,
    fmax: impl Into<In>,
    tmin: f64,
    tmax: f64,
    smooth: bool,
    clamp: bool,
) -> Out {
    let fmin = fmin.into();
    let fmax = fmax.into();
    let n = nt.node("ShaderNodeMapRange");
    n.prop("interpolation_type", if smooth { "SMOOTHSTEP" } else { "LINEAR" });
    n.prop("clamp", clamp);
    n.set("Value", val);
    for (k, v) in [
        ("From Min", In::from(fmin)),
        ("From Max", In::from(fmax)),
        ("To Min", In::from(tmin)),
        ("To Max", In::from(tmax)),
    ]
    .into_iter()
    {
        n.set(k, v);
    }
    n.out("Result")
}

/// Colour mix (ShaderNodeMix, RGBA); a/b are RGBA tuples or colour sockets, fac a float or socket.
pub fn mix<'t>(
    nt: &'t Tree,
    fac: impl Into<In>,
    a: impl Into<In>,
    b: impl Into<In>,
    blend: &'static str,
    clamp: bool,
) -> Out {
    let fac = fac.into();
    let a = a.into();
    let b = b.into();
    let n = nt.node("ShaderNodeMix");
    n.prop("data_type", "RGBA");
    n.prop("blend_type", blend);
    n.prop("clamp_result", clamp);
    n.set(0, fac);
    for (i, v) in [(6, a), (7, b)].into_iter() {
        n.set(i, v);
    }
    n.out(2)
}

pub fn attr<'t>(nt: &'t Tree, name: &str) -> Out {
    let n = nt.node("ShaderNodeAttribute");
    n.prop("attribute_type", "GEOMETRY");
    n.prop("attribute_name", name.to_owned());
    n.out("Fac")
}

pub fn noise<'t>(nt: &'t Tree, vec: Out, scale: f64, detail: f64, rough: f64, distort: f64, dims: &'static str) -> Out {
    let n = nt.node("ShaderNodeTexNoise");
    n.prop("noise_dimensions", dims);
    n.set("Scale", scale);
    n.set("Detail", detail);
    n.set("Roughness", rough);
    n.set("Distortion", distort);
    n.set("Vector", vec);
    n.out("Fac")
}

/// Round random dots: Voronoi cells (random per cell) thresholded by density; returns 0..1 mask socket.
pub fn speckles<'t>(nt: &'t Tree, vec: Out, scale: f64, density: f64, radius: f64) -> Out {
    let v = nt.node("ShaderNodeTexVoronoi");
    v.prop("voronoi_dimensions", "3D");
    v.prop("feature", "F1");
    v.set("Scale", scale);
    v.set("Randomness", 1.0);
    v.set("Vector", vec);
    let sep = nt.node("ShaderNodeSeparateColor");
    sep.set("Color", v.out("Color"));
    let on = range(nt, sep.out("Red"), 1.0 - density - 0.02, 1.0 - density + 0.02, 0.0, 1.0, false, true);
    let dot = range(nt, v.out("Distance"), radius * 0.55, radius, 1.0, 0.0, true, true);
    nt.math("MULTIPLY", on, dot)
}

pub fn ramp<'t>(nt: &'t Tree, fac: Out, stops: &[(f64, [f64; 4])], interp: &'static str) -> Out {
    let r = kit::ramp(nt, &stops, interp);
    r.set("Fac", fac);
    r.out("Color")
}

pub fn bump<'t>(nt: &'t Tree, height: Out, strength: f64, distance: f64) -> Out {
    let b = nt.node("ShaderNodeBump");
    b.set("Strength", strength);
    b.set("Distance", distance);
    b.set("Height", height);
    b.out("Normal")
}

/// Soft muted potting soil: fine grain noise, pale perlite flecks (never dark).
pub fn mat_soil(k: &Kit) -> Mat {
    let m = k.new_mat("soil");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let ob = nt.node("ShaderNodeTexCoord").out("Object");
    let n1 = noise(nt, ob, 160.0, 6.0, 0.62, 0.0, "3D");
    let n2 = noise(nt, ob, 22.0, 3.0, 0.5, 0.0, "3D");
    let mixn = nt.math("ADD", nt.math("MULTIPLY", n1, 0.7), nt.math("MULTIPLY", n2, 0.3));
    let mut col = ramp(
        nt,
        range(nt, mixn, 0.3, 0.66, 0.0, 1.0, false, true),
        &[(0.0, c(k, "soil_dark")), (0.5, c(k, "soil_mid")), (1.0, c(k, "soil_light"))],
        "LINEAR",
    );
    let fl = speckles(nt, ob, 420.0, 0.1, 0.5);
    col = mix(nt, nt.math("MULTIPLY", fl, 0.8), col, c(k, "soil_fleck"), "MIX", true);
    let nrm = bump(nt, nt.math("ADD", n1, nt.math("MULTIPLY", fl, 0.5)), 0.4, 0.0025);
    let b = kit::principled(nt, out, ins!["Roughness" => 0.93, "Specular IOR Level" => 0.25]);
    b.set("Base Color", col);
    b.set("Normal", nrm);
    m
}

/// Pothos pot: blush glaze dipped over raw terracotta (wobbly dip line ~3 cm above the base), light + warm speckles.
pub fn mat_blush(k: &Kit) -> Mat {
    let m = k.new_mat("blush_glaze");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let ob = nt.node("ShaderNodeTexCoord").out("Object");
    let sep = nt.node("ShaderNodeSeparateXYZ");
    sep.set("Vector", ob);
    let wob = nt.math("MULTIPLY", nt.math("SUBTRACT", noise(nt, ob, 26.0, 2.0, 0.5, 0.4, "3D"), 0.5), 0.02);
    let dip = range(nt, nt.math("ADD", sep.out("Z"), wob), 0.027, 0.0315, 0.0, 1.0, true, true);
    let var = range(nt, noise(nt, ob, 9.0, 3.0, 0.5, 0.3, "3D"), 0.35, 0.65, 0.0, 1.0, false, true);
    let mut glaze = mix(nt, var, c(k, "glaze_light"), c(k, "glaze_deep"), "MIX", true);
    let sp1 = speckles(nt, ob, 330.0, 0.16, 0.45);
    let sp2 = speckles(nt, ob, 210.0, 0.07, 0.5);
    glaze = mix(nt, nt.math("MULTIPLY", sp1, 0.85), glaze, c(k, "glaze_fleck_light"), "MIX", true);
    glaze = mix(nt, nt.math("MULTIPLY", sp2, 0.7), glaze, c(k, "glaze_fleck_dark"), "MIX", true);
    let raw = mix(
        nt,
        range(nt, noise(nt, ob, 120.0, 4.0, 0.6, 0.0, "3D"), 0.3, 0.7, 0.0, 1.0, false, true),
        c(k, "terracotta_a"),
        c(k, "terracotta_b"),
        "MIX",
        true,
    );
    let col = mix(nt, dip, raw, glaze, "MIX", true);
    let rough = nt.math("ADD", nt.math("MULTIPLY", dip, -0.55), 0.85);
    let coat = nt.math("MULTIPLY", dip, 0.4);
    let nrm = bump(nt, noise(nt, ob, 260.0, 3.0, 0.6, 0.0, "3D"), 0.25, 0.001);
    let b = kit::principled(nt, out, ins!["Specular IOR Level" => 0.5, "Coat Roughness" => 0.12]);
    b.set("Base Color", col);
    b.set("Roughness", rough);
    b.set("Coat Weight", coat);
    b.set("Normal", nrm);
    m
}

/// Monstera planter: speckled cream stoneware, upper half dipped in glossy dusty-sage glaze (wavy dip line).
pub fn mat_cream_sage(k: &Kit) -> Mat {
    let m = k.new_mat("cream_sage");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let ob = nt.node("ShaderNodeTexCoord").out("Object");
    let sep = nt.node("ShaderNodeSeparateXYZ");
    sep.set("Vector", ob);
    let ang = nt.math("ARCTAN2", sep.out("Y"), sep.out("X"));
    let mut wob = nt.math(
        "MULTIPLY",
        nt.math(
            "ADD",
            nt.math1("SINE", nt.math("MULTIPLY", ang, 3.0)),
            nt.math("MULTIPLY", nt.math1("SINE", nt.math("ADD", nt.math("MULTIPLY", ang, 7.0), 1.3)), 0.6),
        ),
        0.012,
    );
    wob = nt.math(
        "ADD",
        wob,
        nt.math("MULTIPLY", nt.math("SUBTRACT", noise(nt, ob, 14.0, 2.0, 0.5, 0.3, "3D"), 0.5), 0.03),
    );
    let dip = range(nt, nt.math("ADD", sep.out("Z"), wob), 0.15, 0.158, 0.0, 1.0, true, true);
    let var = range(nt, noise(nt, ob, 6.0, 3.0, 0.5, 0.3, "3D"), 0.3, 0.7, 0.0, 1.0, false, true);
    let mut cream = mix(nt, var, c(k, "cream_a"), c(k, "cream_b"), "MIX", true);
    let mut sage = mix(nt, var, c(k, "sage_a"), c(k, "sage_b"), "MIX", true);
    let sp = speckles(nt, ob, 300.0, 0.2, 0.42);
    let sp_b = speckles(nt, ob, 170.0, 0.06, 0.5);
    cream = mix(nt, nt.math("MULTIPLY", sp, 0.85), cream, c(k, "cream_fleck_cool"), "MIX", true);
    cream = mix(nt, nt.math("MULTIPLY", sp_b, 0.7), cream, c(k, "cream_fleck_warm"), "MIX", true);
    sage = mix(nt, nt.math("MULTIPLY", sp, 0.5), sage, c(k, "sage_fleck"), "MIX", true);
    let col = mix(nt, dip, cream, sage, "MIX", true);
    let rough = nt.math("ADD", nt.math("MULTIPLY", dip, -0.38), 0.72);
    let coat = nt.math("MULTIPLY", dip, 0.35);
    let nrm = bump(nt, noise(nt, ob, 220.0, 3.0, 0.6, 0.0, "3D"), 0.3, 0.0015);
    let b = kit::principled(nt, out, ins!["Specular IOR Level" => 0.5, "Coat Roughness" => 0.15]);
    b.set("Base Color", col);
    b.set("Roughness", rough);
    b.set("Coat Weight", coat);
    b.set("Normal", nrm);
    m
}

/// Golden-green / cream marbled pothos leaf, glossy; planar UVMap (u across 0..1, v along 0..1), pl_seed/pl_age attributes. Underside (Backfacing) paler and rougher; lateral veins + midrib from the UV, bumped.
pub fn mat_pothos_leaf(k: &Kit) -> Mat {
    let m = k.new_mat("leaf");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    m.setting("use_backface_culling", false);
    let tc = nt.node("ShaderNodeTexCoord");
    let uvn = nt.node("ShaderNodeUVMap").prop("uv_map", "UVMap");
    let sep = nt.node("ShaderNodeSeparateXYZ");
    sep.set("Vector", uvn.out("UV"));
    let xa = nt.math("MULTIPLY", nt.math1("ABSOLUTE", nt.math("SUBTRACT", sep.out("X"), 0.5)), 0.8);
    let yv = sep.out("Y");
    let t = nt.math("DIVIDE", nt.math("SUBTRACT", yv, nt.math("MULTIPLY", xa, 1.5)), 0.15);
    let d = nt.math1("ABSOLUTE", nt.math("SUBTRACT", nt.math1("FRACT", nt.math("ADD", t, 0.5)), 0.5));
    let mut vein = range(nt, d, 0.012, 0.05, 1.0, 0.0, true, true);
    vein = nt.math("MULTIPLY", vein, range(nt, xa, 0.02, 0.36, 0.6, 1.0, false, true));
    let mut mid = range(nt, xa, 0.007, 0.03, 1.0, 0.0, true, true);
    mid = nt.math("MULTIPLY", mid, range(nt, yv, 0.1, 0.95, 1.0, 0.25, false, true));
    let seed = attr(nt, "pl_seed");
    let age = attr(nt, "pl_age");
    let off = nt.node("ShaderNodeCombineXYZ");
    for (ax, k) in [("X", 41.0), ("Y", 23.0), ("Z", 11.0)] {
        off.set(ax, nt.math("MULTIPLY", seed, k));
    }
    let vadd = nt.node("ShaderNodeVectorMath").prop("operation", "ADD");
    vadd.set(0, tc.out("Object"));
    vadd.set(1, off.out("Vector"));
    let n1 = noise(nt, vadd.out("Vector"), 40.0, 4.0, 0.55, 0.4, "3D");
    let n2 = noise(nt, vadd.out("Vector"), 130.0, 2.0, 0.5, 0.0, "3D");
    let mut shift =
        nt.math("MULTIPLY", nt.math("SUBTRACT", nt.math1("FRACT", nt.math("MULTIPLY", seed, 7.31)), 0.5), 0.16);
    shift = nt.math("ADD", shift, nt.math("MULTIPLY", nt.math("SUBTRACT", 1.0, age), 0.07));
    let mut f = nt.math("ADD", nt.math("ADD", n1, nt.math("MULTIPLY", nt.math("SUBTRACT", n2, 0.5), 0.18)), shift);
    f = range(nt, f, 0.42, 0.74, 0.0, 1.0, false, true);
    let mut col = ramp(
        nt,
        f,
        &[
            (0.0, c(k, "poth_deep")),
            (0.3, c(k, "poth_mid")),
            (0.5, c(k, "poth_lime")),
            (0.7, c(k, "poth_yellow")),
            (1.0, c(k, "poth_cream")),
        ],
        "LINEAR",
    );
    let young = nt.math("MULTIPLY", nt.math("SUBTRACT", 1.0, age), 0.4);
    col = mix(nt, young, col, c(k, "poth_young"), "MIX", true);
    col = mix(nt, nt.math("MULTIPLY", vein, 0.14), col, c(k, "poth_vein"), "MIX", true);
    col = mix(nt, nt.math("MULTIPLY", mid, 0.4), col, c(k, "poth_vein"), "MIX", true);
    let back = nt.node("ShaderNodeNewGeometry").out("Backfacing");
    let under = mix(nt, 0.55, col, c(k, "poth_under"), "MIX", true);
    col = mix(nt, back, col, under, "MIX", true);
    let rough = nt.math("ADD", 0.3, nt.math("MULTIPLY", back, 0.2));
    let nrm = bump(nt, nt.math("ADD", nt.math("MULTIPLY", vein, 0.6), nt.math("MULTIPLY", mid, 0.5)), 0.35, 0.0015);
    let b =
        kit::principled(nt, out, ins!["Specular IOR Level" => 0.42, "Coat Weight" => 0.08, "Coat Roughness" => 0.12]);
    b.set("Base Color", col);
    b.set("Roughness", rough);
    b.set("Normal", nrm);
    m
}

/// Green stem / petiole: lengthwise streaks from the tube UVs (u along, v around).
pub fn mat_stem(k: &Kit, base: &str, c_dark: &str, c_light: &str, rough: f64, streak: f64) -> Mat {
    let m = k.new_mat(base);
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let uvn = nt.node("ShaderNodeUVMap").prop("uv_map", "UVMap");
    let sep = nt.node("ShaderNodeSeparateXYZ");
    sep.set("Vector", uvn.out("UV"));
    let comb = nt.node("ShaderNodeCombineXYZ");
    comb.set("X", nt.math("MULTIPLY", sep.out("Y"), streak));
    comb.set("Y", nt.math("MULTIPLY", sep.out("X"), 2.5));
    let n = noise(nt, comb.out("Vector"), 1.0, 3.0, 0.55, 0.0, "3D");
    let col = ramp(
        nt,
        range(nt, n, 0.25, 0.75, 0.0, 1.0, false, true),
        &[(0.0, c(k, c_dark)), (1.0, c(k, c_light))],
        "LINEAR",
    );
    let nrm = bump(nt, n, 0.25, 0.0008);
    let b = kit::principled(nt, out, ins!["Roughness" => rough, "Specular IOR Level" => 0.5, "Coat Weight" => 0.08]);
    b.set("Base Color", col);
    b.set("Normal", nrm);
    m
}

/// Deep soft pine/foam green, glossy-satin, two-sided (paler underside). Lobe-local UVs (u across the gore, v along the vein), UVGore = (gore width, vein length), UVLeaf = planar metres: lateral veins (lighter, thinner toward the margin), midrib, faint cross veins, quilted bump, per-leaf age tint.
pub fn mat_monstera_leaf(k: &Kit) -> Mat {
    let m = k.new_mat("leaf");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    m.setting("use_backface_culling", false);
    let tc = nt.node("ShaderNodeTexCoord");
    let sa = nt.node("ShaderNodeSeparateXYZ");
    let sb = nt.node("ShaderNodeSeparateXYZ");
    let sc_ = nt.node("ShaderNodeSeparateXYZ");
    sa.set("Vector", nt.node("ShaderNodeUVMap").prop("uv_map", "UVMap").out("UV"));
    sb.set("Vector", nt.node("ShaderNodeUVMap").prop("uv_map", "UVGore").out("UV"));
    sc_.set("Vector", nt.node("ShaderNodeUVMap").prop("uv_map", "UVLeaf").out("UV"));
    let u = sa.out("X");
    let f = sa.out("Y");
    let gw = sb.out("X");
    let al = sb.out("Y");
    let xl = sc_.out("X");
    let dn = nt.math("MULTIPLY", nt.math("MINIMUM", u, nt.math("SUBTRACT", 1.0, u)), gw);
    let vw = nt.math("ADD", nt.math("MULTIPLY", nt.math("SUBTRACT", 1.0, f), 0.0028), 0.0009);
    let vein = range(nt, dn, vw, nt.math("MULTIPLY", vw, 2.4), 1.0, 0.0, true, true);
    let xa = nt.math1("ABSOLUTE", xl);
    let mid = range(nt, xa, 0.0022, 0.0075, 1.0, 0.0, true, true);
    let sd = nt.math("MULTIPLY", f, al);
    let cr = nt.math("DIVIDE", nt.math("SUBTRACT", sd, nt.math("MULTIPLY", dn, 1.1)), 0.0105);
    let cd = nt.math1("ABSOLUTE", nt.math("SUBTRACT", nt.math1("FRACT", cr), 0.5));
    let mut cross = range(nt, cd, 0.3, 0.5, 0.0, 1.0, false, true);
    cross = nt.math("MULTIPLY", cross, range(nt, dn, 0.003, 0.012, 0.0, 1.0, false, true));
    let seed = attr(nt, "pl_seed");
    let age = attr(nt, "pl_age");
    let off = nt.node("ShaderNodeCombineXYZ");
    for (ax, k) in [("X", 17.0), ("Y", 9.0), ("Z", 5.0)].into_iter() {
        off.set(ax, nt.math("MULTIPLY", seed, k));
    }
    let vadd = nt.node("ShaderNodeVectorMath").prop("operation", "ADD");
    vadd.set(0, tc.out("Object"));
    vadd.set(1, off.out("Vector"));
    let nlo = noise(nt, vadd.out("Vector"), 3.0, 3.0, 0.5, 0.5, "3D");
    let nhi = noise(nt, vadd.out("Vector"), 38.0, 3.0, 0.5, 0.0, "3D");
    let tone = range(
        nt,
        nt.math("ADD", nt.math("MULTIPLY", nlo, 0.8), nt.math("MULTIPLY", nhi, 0.2)),
        0.3,
        0.7,
        0.0,
        1.0,
        false,
        true,
    );
    let mut col = mix(nt, tone, c(k, "mons_dark"), c(k, "mons_light"), "MIX", true);
    col = mix(
        nt,
        nt.math("MULTIPLY", range(nt, dn, 0.0, 0.05, 0.0, 1.0, false, true), 0.06),
        col,
        c(k, "mons_margin"),
        "MIX",
        true,
    );
    col = mix(nt, nt.math("MULTIPLY", cross, 0.02), col, c(k, "mons_cross"), "MIX", true);
    let young = nt.math("MULTIPLY", nt.math("SUBTRACT", 1.0, age), 0.85);
    col = mix(nt, young, col, c(k, "mons_young"), "MIX", true);
    col = mix(nt, nt.math("MULTIPLY", vein, 0.34), col, c(k, "mons_vein"), "MIX", true);
    col = mix(nt, nt.math("MULTIPLY", mid, 0.38), col, c(k, "mons_rib"), "MIX", true);
    let back = nt.node("ShaderNodeNewGeometry").out("Backfacing");
    let under = mix(nt, 0.5, col, c(k, "mons_under"), "MIX", true);
    col = mix(nt, back, col, under, "MIX", true);
    let rough = nt.math("ADD", 0.36, nt.math("MULTIPLY", back, 0.14));
    let hv = nt.math("MULTIPLY", vein, -0.9);
    let nrm = bump(nt, nt.math("ADD", hv, nt.math("MULTIPLY", mid, 0.6)), 0.35, 0.003);
    let b =
        kit::principled(nt, out, ins!["Specular IOR Level" => 0.28, "Coat Weight" => 0.03, "Coat Roughness" => 0.2]);
    b.set("Base Color", col);
    b.set("Roughness", rough);
    b.set("Normal", nrm);
    m
}

/// Matte teal-green leaf: pale chevron bands of short dashes (full on the back, only near the margins on the flat face, a plain strip along the keel), pale tip and margin dots, a fine grain. Reads UVMap (u metres along, perimeter fraction) and UVAlong (fraction along, length) and the per-leaf `pl_seed`.
pub fn mat_haw_leaf(k: &Kit) -> Mat {
    let m = k.new_mat("leaf");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let sepu = nt.node("ShaderNodeSeparateXYZ");
    sepu.set("Vector", nt.node("ShaderNodeUVMap").prop("uv_map", "UVMap").out("UV"));
    let sepl = nt.node("ShaderNodeSeparateXYZ");
    sepl.set("Vector", nt.node("ShaderNodeUVMap").prop("uv_map", "UVAlong").out("UV"));
    let u = sepu.out("X");
    let p = sepu.out("Y");
    let s = sepl.out("X");
    let seed = attr(nt, "pl_seed");
    let back = nt.math("LESS_THAN", p, 0.5);
    let fr = nt.math1("FRACT", nt.math("MULTIPLY", p, 2.0));
    let a = nt.math("MULTIPLY", nt.math1("ABSOLUTE", nt.math("SUBTRACT", fr, 0.5)), 2.0);
    let mut ph = nt.math("DIVIDE", nt.math("SUBTRACT", u, nt.math("MULTIPLY", a, 0.0018)), 0.0037);
    let row = nt.math1("FLOOR", ph);
    let wav = nt.node("ShaderNodeCombineXYZ");
    wav.set("X", nt.math("MULTIPLY", a, 3.0));
    wav.set("Y", nt.math("MULTIPLY", u, 110.0));
    wav.set("Z", nt.math("MULTIPLY", seed, 7.0));
    let wobble = nt.math("SUBTRACT", noise(nt, wav.out("Vector"), 1.0, 1.0, 0.5, 0.0, "3D"), 0.5);
    ph = nt.math("ADD", ph, nt.math("MULTIPLY", wobble, 0.6));
    let line = range(
        nt,
        nt.math1("ABSOLUTE", nt.math("SUBTRACT", nt.math1("FRACT", ph), 0.5)),
        0.06,
        0.17,
        1.0,
        0.0,
        true,
        true,
    );
    let cut = nt.node("ShaderNodeCombineXYZ");
    cut.set("X", nt.math("MULTIPLY", a, 2.4));
    cut.set("Y", nt.math("MULTIPLY", row, 3.17));
    cut.set("Z", nt.math("MULTIPLY", seed, 13.0));
    let dashes = range(nt, noise(nt, cut.out("Vector"), 1.0, 1.0, 0.5, 0.0, "3D"), 0.4, 0.54, 0.0, 1.0, false, true);
    let across = nt.math(
        "MULTIPLY",
        range(nt, a, 0.1, 0.22, 0.0, 1.0, false, true),
        range(nt, a, 0.88, 1.0, 1.0, 0.0, false, true),
    );
    let along = nt.math(
        "MULTIPLY",
        range(nt, s, 0.12, 0.3, 0.0, 1.0, false, true),
        range(nt, s, 0.88, 0.97, 1.0, 0.0, false, true),
    );
    let edge_only = range(nt, a, 0.5, 0.85, 0.0, 1.0, false, true);
    let face_k = nt.math("ADD", back, mul(nt, &[nt.math("SUBTRACT", 1.0, back).into(), edge_only.into(), 0.6.into()]));
    let bands = mul(nt, &[line.into(), dashes.into(), across.into(), along.into(), face_k.into()]);
    let tf = nt.math1("ABSOLUTE", nt.math("SUBTRACT", nt.math1("FRACT", nt.math("DIVIDE", u, 0.0026)), 0.5));
    let teeth = nt.math(
        "MULTIPLY",
        range(nt, a, 0.86, 0.99, 0.0, 1.0, false, true),
        range(nt, tf, 0.14, 0.32, 1.0, 0.0, false, true),
    );
    let tip = range(nt, s, 0.93, 0.995, 0.0, 1.0, false, true);
    let ob = nt.node("ShaderNodeTexCoord").out("Object");
    let tone = range(
        nt,
        nt.math(
            "ADD",
            nt.math("MULTIPLY", noise(nt, ob, 22.0, 3.0, 0.5, 0.3, "3D"), 0.6),
            nt.math("MULTIPLY", noise(nt, ob, 90.0, 3.0, 0.5, 0.0, "3D"), 0.4),
        ),
        0.3,
        0.7,
        0.0,
        1.0,
        false,
        true,
    );
    let mut col = mix(nt, tone, c(k, "haw_leaf"), c(k, "haw_leaf_light"), "MIX", true);
    col = mix(nt, nt.math("MULTIPLY", bands, 0.75), col, c(k, "haw_band"), "MIX", true);
    col = mix(nt, nt.math("MULTIPLY", teeth, 0.55), col, c(k, "haw_band"), "MIX", true);
    col = mix(nt, nt.math("MULTIPLY", tip, 0.75), col, c(k, "haw_tip"), "MIX", true);
    let grain = noise(nt, ob, 5000.0, 2.0, 0.7, 0.0, "3D");
    let nrm = bump(nt, nt.math("ADD", grain, nt.math("MULTIPLY", bands, 0.6)), 0.5, 0.0002);
    let b = kit::principled(nt, out, ins!["Roughness" => 0.85, "Specular IOR Level" => 0.4]);
    b.set("Base Color", col);
    b.set("Normal", nrm);
    m
}

/// White glazed pot: satin, faintly mottled, with fine throwing streaks and a faint hairline seam across the lip.
pub fn mat_haw_pot(k: &Kit) -> Mat {
    let m = k.new_mat("pot");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let ob = nt.node("ShaderNodeTexCoord").out("Object");
    let st = nt.node("ShaderNodeVectorMath").prop("operation", "MULTIPLY").set(1, [6.0, 6.0, 140.0]);
    st.set(0, ob);
    let streak = noise(nt, st.out("Vector"), 1.0, 2.0, 0.5, 0.0, "3D");
    let mott = range(nt, noise(nt, ob, 14.0, 3.0, 0.5, 0.2, "3D"), 0.3, 0.7, 0.0, 1.0, false, true);
    let mut col = mix(nt, mott, c(k, "haw_pot"), c(k, "haw_pot_cool"), "MIX", true);
    col = mix(nt, nt.math("MULTIPLY", streak, 0.12), col, c(k, "haw_pot_cool"), "MIX", true);
    let sep = nt.node("ShaderNodeSeparateXYZ");
    sep.set("Vector", ob);
    let ang = nt.math("ARCTAN2", sep.out("Y"), sep.out("X"));
    let centre = nt.math("ADD", -1.808, nt.math("MULTIPLY", nt.math("SUBTRACT", 0.1275, sep.out("Z")), 4.67));
    let dist = nt.math("MULTIPLY", nt.math1("ABSOLUTE", nt.math("SUBTRACT", ang, centre)), 0.067);
    let seam = nt.math(
        "MULTIPLY",
        range(nt, dist, 0.0002, 0.0007, 1.0, 0.0, true, true),
        range(nt, sep.out("Z"), 0.104, 0.108, 0.0, 1.0, false, true),
    );
    col = mix(nt, nt.math("MULTIPLY", seam, 0.4), col, c(k, "haw_pot_dark"), "MIX", true);
    let nrm = bump(nt, nt.math("ADD", streak, noise(nt, ob, 320.0, 3.0, 0.6, 0.0, "3D")), 0.12, 0.0008);
    let b = kit::principled(nt, out, ins!["Roughness" => 0.43, "Specular IOR Level" => 0.4]);
    b.set("Base Color", col);
    b.set("Normal", nrm);
    m
}

/// Fine pinkish-taupe sand between the stones.
pub fn mat_haw_sand(k: &Kit) -> Mat {
    let m = k.new_mat("sand");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let ob = nt.node("ShaderNodeTexCoord").out("Object");
    let n1 = noise(nt, ob, 700.0, 4.0, 0.6, 0.0, "3D");
    let n2 = noise(nt, ob, 40.0, 3.0, 0.5, 0.0, "3D");
    let mixn = nt.math("ADD", nt.math("MULTIPLY", n1, 0.65), nt.math("MULTIPLY", n2, 0.35));
    let col = ramp(
        nt,
        range(nt, mixn, 0.3, 0.66, 0.0, 1.0, false, true),
        &[(0.0, c(k, "haw_sand_dark")), (1.0, c(k, "haw_sand_light"))],
        "LINEAR",
    );
    let nrm = bump(nt, n1, 0.5, 0.002);
    let b = kit::principled(nt, out, ins!["Roughness" => 0.88, "Specular IOR Level" => 0.3]);
    b.set("Base Color", col);
    b.set("Normal", nrm);
    m
}

/// Pale marble-chip stones, each its own tint (from `pl_seed`): white, warm grey, faint pink.
pub fn mat_haw_stone(k: &Kit) -> Mat {
    let m = k.new_mat("stone");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let ob = nt.node("ShaderNodeTexCoord").out("Object");
    let seed = attr(nt, "pl_seed");
    let mut col =
        ramp(nt, seed, &[(0.0, c(k, "haw_stone_a")), (0.5, c(k, "haw_stone_b")), (1.0, c(k, "haw_stone_c"))], "LINEAR");
    let nz = range(nt, noise(nt, ob, 160.0, 4.0, 0.6, 0.0, "3D"), 0.3, 0.7, 0.0, 1.0, false, true);
    col = mix(nt, nt.math("MULTIPLY", nz, 0.18), col, c(k, "haw_stone_b"), "MIX", true);
    let nrm = bump(nt, noise(nt, ob, 400.0, 3.0, 0.6, 0.0, "3D"), 0.3, 0.0008);
    let b = kit::principled(nt, out, ins!["Roughness" => 0.8, "Specular IOR Level" => 0.3]);
    b.set("Base Color", col);
    b.set("Normal", nrm);
    m
}
