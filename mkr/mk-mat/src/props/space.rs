//! Materials of the space props: one flat colour, the floor to the horizon (checker, grid, asphalt, mirror), the accretion disc.
use crate::graph::{Driver, In, Node, Out, Tree};
use crate::kit::value_driver;
use crate::material::Mat;
use crate::nb::{PBR, Pbr};
use crate::nightkit as nk;
use crate::rgba;

/// Metres: a stone of the asphalt, a cell of its cracks, a pixel's width per metre of distance.
const GRAIN: f64 = 0.009;
const CRACK: f64 = 1.8;
const PIXEL: f64 = 0.001;
/// The stones' mean tone, fine and all.
const FINE_MEAN: f64 = 0.091;
const GRAIN_MEAN: f64 = 0.2465;
const WET_ROUGH: f64 = 0.3;
const PUDDLE_ROUGH: f64 = 0.03;

/// One colour, the diffuse colour too: what the flat looks see. `coat`: its weight and roughness; `spec`: how strong its
/// highlight is, Blender's unless given.
pub fn flat(name: &str, rgb: [f64; 3], rough: f64, metal: f64, glow: f64, coat: [f64; 2], spec: Option<f64>) -> Mat {
    let m = Mat::with_default_nodes(name);
    let b = m.get("Principled BSDF");
    b.set("Base Color", rgba(rgb, 1.0));
    b.set("Roughness", rough);
    b.set("Metallic", metal);
    b.set("Emission Color", rgba(rgb, 1.0));
    b.set("Emission Strength", glow);
    if coat[0] > 0.0 {
        b.set("Coat Weight", coat[0]);
        b.set("Coat Roughness", coat[1]);
    }
    if let Some(spec) = spec {
        b.set("Specular IOR Level", spec);
    }
    m.setting("diffuse_color", rgba(rgb, 1.0));
    m
}

pub struct Asphalt {
    /// Where the seed moves the noises.
    pub offset: [f64; 2],
    /// The noise's level above which a crack shows, water stands: `None` without them.
    pub cracks: Option<f64>,
    pub puddles: Option<f64>,
    pub puddle_size: f64,
    pub wet: f64,
}

pub enum Kind {
    Chess,
    Grid { line: f64, glow: f64 },
    Asphalt(Asphalt),
    Mirror,
}

pub struct Floor {
    pub kind: Kind,
    pub light: [f64; 3],
    pub dark: [f64; 3],
    pub cell: f64,
    pub rough: f64,
    pub metal: f64,
    pub fade: [f64; 2],
    /// Faded into nothing, so the world shows beyond, instead of into `dark`.
    pub clear: bool,
}

/// The pattern from the object's x, y, softened by the camera's distance.
pub fn floor_material(name: &str, o: &Floor) -> Mat {
    let m = nk::new_material(name, false);
    let nb: &Tree = &m;
    let (light, dark) = (o.light, o.dark);
    let (x, y, _) = nb.sep(nb.texcoord("Object"));
    let d = nb.cam_distance();
    let soft = nb.math("MAXIMUM", 0.004, nb.math("MULTIPLY", d, 0.0025));
    let far = nb.smooth(o.fade[0], o.fade[1], d);
    let faded = |col: Out| if o.clear { col } else { nb.mixc(far, col, rgba(dark, 1.0)) };
    let c = o.cell;
    let mut p = Pbr { base: rgba(dark, 1.0).into(), rough: o.rough.into(), metal: o.metal.into(), spec: 1.0.into(), ..PBR };
    let (mut glow, mut ior) = (None, None);
    match &o.kind {
        Kind::Chess => {
            let across = nb.math1("SINE", nb.math("MULTIPLY", x, std::f64::consts::PI / c));
            let s = nb.math("MULTIPLY", across, nb.math1("SINE", nb.math("MULTIPLY", y, std::f64::consts::PI / c)));
            let k = nb.math("DIVIDE", c / std::f64::consts::PI, soft);
            let mask = nb.math("ADD", 0.5, nb.math("MULTIPLY", 0.5, nb.math1("TANH", nb.math("MULTIPLY", s, k))));
            p.base = faded(nb.mixc(mask, rgba(dark, 1.0), rgba(light, 1.0))).into();
        }
        // each line box-filtered over `soft`: a trapezoid
        Kind::Grid { line, glow: strength } => {
            let half = line / 2.0;
            let [a, b] = [x, y].map(|v| {
                let q = nb.math("DIVIDE", v, c);
                let dist = nb.math("MULTIPLY", nb.math1("ABSOLUTE", nb.math("SUBTRACT", q, nb.math1("ROUND", q))), c);
                let hi = nb.math("MINIMUM", half, nb.math("ADD", dist, soft));
                let lo = nb.math("MAXIMUM", -half, nb.math("SUBTRACT", dist, soft));
                nb.math("DIVIDE", nb.math("MAXIMUM", 0.0, nb.math("SUBTRACT", hi, lo)), nb.math("MULTIPLY", soft, 2.0))
            });
            let lines = nb.math("SUBTRACT", nb.math("ADD", a, b), nb.math("MULTIPLY", a, b));
            let g = nb.math("MULTIPLY", lines, *strength);
            glow = Some(if o.clear { g } else { nb.math("MULTIPLY", g, nb.math("SUBTRACT", 1.0, far)) });
        }
        Kind::Asphalt(a) => {
            let (base, rough, index, normal) = asphalt(nb, a, o, x, y, d);
            (p.base, p.rough, p.normal, p.spec, ior) = (faded(base).into(), rough.into(), normal.into(), 0.5.into(), Some(index));
        }
        Kind::Mirror => {}
    }
    let mut sh = nb.principled(p);
    if let Some(ior) = ior {
        sh.set("IOR", ior);
    }
    if let Some(glow) = glow {
        sh = nb.add_shader(sh, nb.emission(rgba(light, 1.0), glow));
    }
    if o.clear {
        sh = nb.mix_shader(far, sh, nb.transparent());
        m.setting("surface_render_method", "DITHERED");
    }
    nb.output(sh);
    m.setting("diffuse_color", rgba(match o.kind {
        Kind::Mirror => dark,
        Kind::Asphalt(_) => std::array::from_fn(|i| dark[i] + GRAIN_MEAN * (light[i] - dark[i])),
        _ => light,
    }, 1.0));
    m
}

/// Albedo, roughness, IOR and normal of asphalt: angular stones, coarse and fine, in a binder, mottled by wear; tar-sealed
/// cracks; wet, with puddles. The stones fade to their mean tone, and their bump away, once a pixel is wider than a stone.
fn asphalt(nb: &Tree, a: &Asphalt, o: &Floor, x: Out, y: Out, d: Out) -> (Out, Out, Out, Out) {
    let (light, dark) = (o.light, o.dark);
    let at = |per_m: f64, k: f64| {
        let u = nb.math3("MULTIPLY_ADD", x, per_m, a.offset[0] + 37.1 * k);
        nb.comb(u, nb.math3("MULTIPLY_ADD", y, per_m, a.offset[1] - 91.7 * k), 0.0)
    };
    let noise_of = |per_m: f64, k: f64, which: &str, detail: f64| nb.noise_with(at(per_m, k), 1.0, detail, 0.55, 0.0, "2D", which);
    let noise = |per_m: f64, k: f64| noise_of(per_m, k, "Fac", 3.0);
    let tone = |t: f64| rgba(std::array::from_fn(|i| dark[i] + (light[i] - dark[i]) * t), 1.0);
    let cells = |p: Out, feature: &'static str| -> Node<'_> {
        nb.node("ShaderNodeTexVoronoi").prop("feature", feature).prop("voronoi_dimensions", "2D").set(0, p).set(2, 1.0).set(8, 1.0)
    };
    // stones `size` m apart, each its cell shrunk by a random inset: the mask, and a random number per stone
    let stones = |size: f64, k: f64, inset: [f64; 2]| {
        let p = at(1.0 / size, k);
        let (cell, edge) = (cells(p, "F1"), cells(p, "DISTANCE_TO_EDGE"));
        let (r, g, _) = nb.sep(cell.out("Color"));
        let gap = nb.math3("MULTIPLY_ADD", g, inset[1] - inset[0], inset[0]);
        (nb.smooth(-0.02, 0.1, nb.math("SUBTRACT", edge.out("Distance"), gap)), r)
    };
    let px = nb.math("MULTIPLY", d, PIXEL);
    let seen = |size: f64| nb.math("SUBTRACT", 1.0, nb.smooth(0.5 * size, 2.0 * size, px));
    let (coarse, rc) = stones(GRAIN, 0.0, [0.06, 0.26]);
    let (fine, rf) = stones(GRAIN / 3.0, 1.0, [0.10, 0.35]);
    let near = seen(GRAIN);
    let grain = nb.mixc(fine, tone(0.0), nb.mixc(rf, tone(0.15), tone(0.6)));
    let grain = nb.mixc(seen(GRAIN / 3.0), tone(FINE_MEAN), grain);
    let grain = nb.mixc(coarse, grain, nb.mixc(nb.math("POWER", rc, 1.6), tone(0.2), tone(1.0)));
    let albedo = nb.mixc(near, tone(GRAIN_MEAN), grain);
    let patches = nb.math3("MULTIPLY_ADD", noise(1.0 / 0.6, 2.0), 1.5, 0.25);
    let wear = nb.math("MULTIPLY", patches, nb.math3("MULTIPLY_ADD", noise(1.0 / 6.0, 3.0), 1.2, 0.4));
    let mut albedo = nb.vscale(albedo, wear);
    let polish = nb.math3("MULTIPLY_ADD", nb.math("MULTIPLY", coarse, near), -0.3, 1.0);
    let mut rough = nb.math("MULTIPLY", o.rough, polish);
    let stand = nb.math("MULTIPLY", coarse, nb.math3("MULTIPLY_ADD", rc, 0.3, 0.7));
    let mut height = nb.math("ADD", stand, nb.math("MULTIPLY", fine, 0.4));
    if let Some(lv) = a.cracks {
        let warp = nb.vscale(nb.vmath("SUBTRACT", noise_of(1.0 / 0.5, 4.0, "Color", 2.0), [0.5, 0.5, 0.5]), 0.24 / CRACK);
        let edge = nb.math("MULTIPLY", cells(nb.vmath("ADD", at(1.0 / CRACK, 5.0), warp), "DISTANCE_TO_EDGE").out("Distance"), CRACK);
        let line = nb.math("SUBTRACT", 1.0, nb.smooth(0.002, 0.008, edge));
        let shown = nb.math("MULTIPLY", line, nb.smooth(lv, lv + 0.02, noise(1.0 / 2.5, 6.0)));
        let crack = nb.math("MULTIPLY", shown, seen(0.01));
        albedo = nb.mixc(crack, albedo, rgba(dark.map(|v| 0.7 * v), 1.0));
        rough = nb.mixf(crack, rough, o.rough.min(0.45));
        height = nb.math("SUBTRACT", height, nb.math("MULTIPLY", crack, 1.2));
    }
    let (mut wet, mut core) = (In::Num(a.wet), In::Num(0.0));
    if let Some(lv) = a.puddles {
        let water = noise(1.0 / a.puddle_size, 7.0);
        core = nb.smooth(lv, lv + 0.005, water).into();
        wet = nb.math("MAXIMUM", nb.smooth(lv - 0.03, lv, water), wet).into();
    }
    if a.puddles.is_some() || a.wet > 0.0 {
        let damp = nb.math3("MULTIPLY_ADD", wet, -0.45, 1.0);
        albedo = nb.vscale(albedo, nb.math("MULTIPLY", damp, nb.math3("MULTIPLY_ADD", core, -0.3, 1.0)));
        rough = nb.mixf(core, nb.mixf(wet, rough, nb.math("MINIMUM", rough, WET_ROUGH)), PUDDLE_ROUGH);
    }
    let shown = nb.math("MULTIPLY", near, 0.9);
    let dry = nb.math("SUBTRACT", 1.0, core);
    let strength = nb.math("MULTIPLY", shown, nb.math("MULTIPLY", dry, nb.math3("MULTIPLY_ADD", wet, -0.3, 1.0)));
    let bump = nb.node("ShaderNodeBump").set("Strength", strength).set("Distance", 0.002).set("Height", height);
    (albedo, rough, nb.mixf(core, 1.5, 1.33), bump.out("Normal"))
}

pub struct Disc {
    pub hot: [f64; 3],
    pub color: [f64; 3],
    pub inner: f64,
    pub outer: f64,
    pub spin: f64,
    pub kepler: f64,
    pub streaks: f64,
    pub rings: f64,
    pub glow: f64,
    /// Clip seconds as an expression of `frame`.
    pub clock: String,
    /// Its value on the frame the part is made on.
    pub now: f64,
}

/// Polar coordinates of the object's x, y, each radius turned back by how far it has orbited, a noise stretched along the
/// orbit for the streaks, hot inside going to `color` outward, added over what is behind it.
pub fn disc_material(name: &str, o: &Disc) -> Mat {
    let m = nk::new_material(name, true);
    m.setting("use_backface_culling", false);
    let nb: &Tree = &m;
    let (x, y, _) = nb.sep(nb.texcoord("Object"));
    let xx = nb.math("MULTIPLY", x, x);
    let r = nb.math1("SQRT", nb.math("ADD", xx, nb.math("MULTIPLY", y, y)));
    let clock = nb.node("ShaderNodeValue").set_out(0, o.now);
    let driver: Driver = value_driver(clock, o.clock.clone(), None);
    nb.drive(driver);
    let speed = nb.math("MULTIPLY", 2.0 * std::f64::consts::PI * o.spin, nb.math("POWER", nb.math("DIVIDE", r, o.inner), o.kepler));
    let turn = nb.math("MULTIPLY", speed, clock.out(0));
    let ang = nb.math("SUBTRACT", nb.math("ARCTAN2", y, x), turn);
    let u = nb.math("MULTIPLY", nb.math1("COSINE", ang), o.streaks);
    let v = nb.math("MULTIPLY", nb.math1("SINE", ang), o.streaks);
    let p = nb.comb(u, v, nb.math("MULTIPLY", r, o.rings / (o.outer - o.inner)));
    let n = nb.noise(p, 1.0, 4.0, 0.55);
    let u = nb.remap(r, o.inner, o.outer, 0.0, 1.0, true);
    let rim = nb.smooth(0.0, 0.06, u);
    let body = nb.math("MULTIPLY", rim, nb.math("POWER", nb.math("SUBTRACT", 1.0, u), 1.6));
    let streak = nb.math("POWER", nb.remap(n, 0.3, 0.75, 0.0, 1.0, true), 1.5);
    let colour = nb.ramp(u, &[(0.0, o.hot), (0.22, o.color), (1.0, o.color.map(|v| 0.35 * v))], "LINEAR");
    let strength = nb.math("MULTIPLY", nb.math("MULTIPLY", body, nb.math("ADD", 0.25, streak)), o.glow);
    let clear = nb.transparent();
    nb.output(nb.add_shader(clear, nb.emission(colour, strength)));
    m
}
