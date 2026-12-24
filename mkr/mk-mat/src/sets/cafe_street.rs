//! What stands outside the café's window (`sets/cafe_street.py`): sky, street, house fronts, trees, rain and lightning,
//! all graded by the room's parameters.

use crate::cafe_colors::{Colors, TILT, Tilt, mix};
use crate::graph::{In, Out};
use crate::kit::Cols;
use crate::material::Mat;
use crate::ng::{Ctx, Ng};

const STREET_Z: f64 = -0.15;

/// Colours of the outside as blends of palette slots. `light(...)` tints are max-normalised light colours.
pub fn palette_colors(c: &Colors) -> Cols<4> {
    let warm_glow =
        mix(mix(c.blend(&[("gold", 1.0)]), c.blend(&[("rose", 1.0)]), 0.35), c.blend(&[("surface", 1.0)]), 0.3);
    Cols(vec![
        ("sky_h", c.blend(&[("surface", 0.8), ("love", 0.2)])),
        ("sky_z", c.blend_with(&[("iris", 0.6), ("hl_low", 0.4)], Tilt { hue: -20.0, chroma: 1.5, k: 1.2, ..TILT })),
        ("sky_c", c.blend_with(&[("hl_med", 0.8), ("rose", 0.2)], Tilt { hue: -80.0, chroma: 1.25, k: 1.2, ..TILT })),
        ("warm_glow", warm_glow),
        ("flash_sky", c.blend_with(&[("rose", 0.8), ("foam", 0.2)], Tilt { hue: -90.0, chroma: 1.5, k: 1.2, ..TILT })),
        (
            "flash_obj",
            c.blend_with(&[("rose", 0.9), ("muted", 0.1)], Tilt { hue: -90.0, chroma: 1.25, k: 0.9, ..TILT }),
        ),
        ("sun_tint", c.light_with(&[("gold", 0.5), ("hl_high", 0.5)], Tilt { hue: 20.0, ..TILT })),
        ("night", c.blend_with(&[("iris", 0.5), ("pine", 0.5)], Tilt { hue: -20.0, chroma: 1.5, k: 0.3, ..TILT })),
        ("sun_disc", c.light(&[("foam", 0.5), ("overlay", 0.25), ("gold", 0.25)], 1.0)),
        ("facade_rose", mix(c.blend(&[("rose", 1.0)]), c.blend(&[("base", 1.0)]), 0.55)),
        ("pavers.0", c.blend(&[("overlay", 0.6), ("rose", 0.3), ("surface", 0.1)])),
        ("pavers.1", c.blend(&[("hl_low", 0.7), ("love", 0.3)])),
        ("paver_mortar", c.blend(&[("hl_med", 0.7), ("love", 0.3)])),
        ("asphalt.0", c.blend_with(&[("iris", 0.6), ("base", 0.4)], Tilt { hue: -20.0, chroma: 1.25, k: 0.9, ..TILT })),
        (
            "asphalt.1",
            c.blend_with(&[("overlay", 0.5), ("iris", 0.5)], Tilt { hue: -30.0, chroma: 1.25, k: 1.1, ..TILT }),
        ),
        ("curb", c.blend(&[("hl_low", 1.0)])),
        ("rose", c.blend(&[("rose", 1.0)])),
        ("cream", c.blend(&[("surface", 1.0)])),
        (
            "win_glass.0",
            c.blend_with(&[("iris", 0.6), ("base", 0.4)], Tilt { hue: -40.0, chroma: 1.25, k: 1.2, ..TILT }),
        ),
        ("win_glass.1", c.blend_with(&[("iris", 0.7), ("surface", 0.3)], Tilt { hue: -40.0, chroma: 1.5, ..TILT })),
        ("win_lit", c.blend_with(&[("gold", 0.6), ("hl_low", 0.4)], Tilt { hue: 20.0, k: 1.2, ..TILT })),
        ("trunk", c.blend_with(&[("hl_med", 0.8), ("rose", 0.2)], Tilt { k: 0.75, ..TILT })),
        ("blossom.0", c.blend_with(&[("base", 0.6), ("love", 0.4)], Tilt { hue: -20.0, chroma: 2.0, ..TILT })),
        (
            "blossom.1",
            c.blend_with(&[("hl_low", 0.6), ("love", 0.4)], Tilt { hue: -10.0, chroma: 1.25, k: 1.2, ..TILT }),
        ),
        (
            "blossom.2",
            c.blend_with(&[("hl_low", 0.6), ("gold", 0.4)], Tilt { hue: -60.0, chroma: 1.5, k: 0.8, ..TILT }),
        ),
        ("blossom.3", c.blend_with(&[("hl_low", 0.65), ("love", 0.35)], Tilt { k: 1.25, ..TILT })),
        ("leaves.0", c.blend_with(&[("gold", 0.8), ("hl_med", 0.2)], Tilt { hue: 70.0, chroma: 0.5, k: 1.2, ..TILT })),
        (
            "leaves.1",
            c.blend_with(&[("foam", 0.7), ("overlay", 0.3)], Tilt { hue: -60.0, chroma: 2.0, k: 1.2, ..TILT }),
        ),
        ("leaves.2", c.blend_with(&[("hl_low", 0.6), ("gold", 0.4)], Tilt { hue: 70.0, chroma: 1.25, ..TILT })),
        ("rain.0", c.blend_with(&[("iris", 0.8), ("overlay", 0.2)], Tilt { hue: -20.0, chroma: 1.5, k: 1.1, ..TILT })),
        ("rain.1", c.blend_with(&[("hl_low", 0.8), ("rose", 0.2)], Tilt { hue: -90.0, chroma: 0.75, k: 1.2, ..TILT })),
        ("bolt_core", c.light(&[("surface", 0.45), ("overlay", 0.3), ("pine", 0.25)], 1.0)),
        ("bolt_halo", c.light(&[("subtle", 0.8), ("surface", 0.15), ("foam", 0.05)], 1.0)),
    ])
}

/// The row houses' pastels: each building takes one.
pub fn pastels(c: &Colors) -> [[f64; 4]; 9] {
    [
        c.blend_with(&[("hl_high", 0.6), ("rose", 0.4)], Tilt { k: 1.25, ..TILT }),
        c.blend_with(&[("surface", 0.5), ("foam", 0.5)], Tilt { hue: -30.0, chroma: 2.0, k: 1.1, ..TILT }),
        c.blend_with(&[("overlay", 0.6), ("rose", 0.4)], Tilt { hue: 60.0, chroma: 1.5, k: 1.2, ..TILT }),
        c.blend_with(&[("love", 0.6), ("surface", 0.4)], Tilt { hue: -70.0, k: 1.2, ..TILT }),
        c.blend(&[("hl_low", 0.55), ("gold", 0.45)]),
        c.blend_with(&[("overlay", 0.6), ("iris", 0.4)], Tilt { hue: -90.0, chroma: 2.0, k: 1.1, ..TILT }),
        c.blend(&[("base", 0.75), ("rose", 0.25)]),
        c.blend_with(&[("overlay", 0.8), ("gold", 0.2)], Tilt { hue: 60.0, chroma: 1.5, ..TILT }),
        c.blend_with(&[("surface", 0.5), ("rose", 0.5)], Tilt { hue: -50.0, ..TILT }),
    ]
}

/// Toward the low sun.
const SUN_DIR: [f64; 3] = [-0.8601720333099365, -0.22004400193691254, 0.46009203791618347];

/// The makers; `c` is [`palette_colors`] of the room's palette.
pub struct Outside<'a> {
    pub r: Ctx<'a>,
    pub c: Cols<4>,
}

impl Outside<'_> {
    /// Everything outside runs through this: outside_sat (HSV saturation), flash (periwinkle strike light), sun (warm gold wash), night (multiplied toward a deep blue, but for `lamp`, a 0..1 mask of what is a lamp: a lit window, which the night leaves on and the brighter against it), optional distance mist (near, far, amount) towards the horizon haze. Returns (colour, strength).
    pub fn grade<'t>(
        &self,
        g: &Ng<'t>,
        col: impl Into<In>,
        strength: f64,
        mist: Option<[f64; 3]>,
        sky: bool,
        lamp: Option<Out>,
    ) -> (Out, Out) {
        let col = col.into();
        let c_ = &self.c;
        let sat = g.param("outside_sat");
        let flash = g.param("flash");
        let sun = g.param("sun");
        let night = g.param("night");
        let mut c = g.hsv(col, 0.5, sat, 1.0, 1.0);
        if let Some([near, far, amt]) = mist {
            let dist = g.node("ShaderNodeCameraData").out("View Distance");
            let f = g.mul(g.ss(dist, near, far), amt);
            c = g.mixc(c, g.hsv(c_["sky_h"], 0.5, sat, 1.0, 1.0), f);
        }
        c = g.mixc_with(c, c_["sun_tint"], g.mul(sun, 0.8), "MULTIPLY");
        let mut dark = g.mul(night, if sky { 0.96 } else { 0.9 });
        if let Some(lamp) = lamp {
            dark = g.mul(dark, g.sub(1.0, lamp));
        }
        c = g.mixc_with(c, c_["night"], dark, "MULTIPLY");
        c = g.mixc(c, if sky { c_["flash_sky"] } else { c_["flash_obj"] }, g.mul(flash, if sky { 0.88 } else { 0.7 }));
        let mut s = g.mul(g.mul(strength, g.mad(flash, if sky { 0.55 } else { -0.12 }, 1.0)), g.mad(sun, 0.55, 1.0));
        if let Some(lamp) = lamp {
            s = g.mul(s, g.mad(g.mul(night, lamp), 1.5, 1.0));
        }
        (c, s)
    }

    pub fn mat_out(
        &self,
        name: &str,
        picture: impl Fn(&Ng) -> (In, Option<Out>),
        strength: f64,
        mist: Option<[f64; 3]>,
    ) -> Mat {
        let m = self.r.mat(name, "DITHERED");
        let g = &self.r.ng(&m);
        let (col, lamp) = picture(g);
        let (c, s) = self.grade(g, col, strength, mist, false, lamp);
        let em = g.node("ShaderNodeEmission");
        em.set("Color", c);
        em.set("Strength", s);
        g.output(em.out(0));
        m
    }

    pub fn mat_sky(&self) -> Mat {
        let c_ = &self.c;
        let m = self.r.mat("Sky", "DITHERED");
        let g = &self.r.ng(&m);
        let co = g.texco("Object");
        let d = g.vm1("NORMALIZE", co);
        let (_, _, dz) = g.sep(d);
        let t = g.ss(dz, -0.02, 0.8);
        let cl = g.noise(g.mapping(d, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [3.0, 3.0, 9.0]), 1.5, 5.0, 0.62);
        let zen = g.mixc(c_["sky_z"], c_["sky_c"], g.ss(cl, 0.32, 0.72));
        let col = g.mixc(c_["sky_h"], zen, t);
        let (mut c, mut s) = self.grade(g, col, 1.0, None, true, None);
        let cs = g.mx(g.vm("DOT_PRODUCT", d, SUN_DIR), 0.0);
        let low = g.inv(g.ss(dz, 0.05, 0.75));
        let sun = g.param("sun");
        let glow = g.mul(g.mul(g.sat(g.mul(g.pw(cs, 2.0), 1.8)), g.mad(low, 0.7, 0.3)), g.mul(sun, 0.95));
        c = g.mixc(c, c_["warm_glow"], glow);
        let disc = g.add(g.mul(g.pw(cs, 900.0), 3.0), g.mul(g.pw(cs, 60.0), 0.7));
        c = g.mixc(c, c_["sun_disc"], g.sat(g.mul(disc, sun)));
        s = g.add(s, g.mul(g.mul(g.sat(g.pw(cs, 900.0)), 6.0), sun));
        let em = g.node("ShaderNodeEmission");
        em.set("Color", c);
        em.set("Strength", s);
        g.output(em.out(0));
        m
    }

    /// Wet pastel street: pink-beige pavers on the sidewalks, lavender asphalt, sky sheen at grazing angles.
    pub fn mat_ground(&self) -> Mat {
        let c_ = &self.c;
        let fn_ = |g: &Ng| {
            let pos = g.texco("Object");
            let (px, _py, _) = g.sep(pos);
            let side = g.add(g.ss(px, -3.75, -3.45), g.ss(px, -10.45, -10.75));
            let br = g
                .node("ShaderNodeTexBrick")
                .prop("offset", 0.5)
                .prop("offset_frequency", 1.0)
                .prop("squash", 1.0)
                .prop("squash_frequency", 2.0);
            br.set("Vector", pos);
            br.set("Color1", c_["pavers.0"]);
            br.set("Color2", c_["pavers.1"]);
            br.set("Mortar", c_["paver_mortar"]);
            br.set("Mortar Size", 0.012);
            br.set("Mortar Smooth", 0.15);
            br.set("Brick Width", 0.6);
            br.set("Row Height", 0.3);
            let patch = g.noise(pos, 0.35, 3.0, 0.6);
            let asph = g.mixc(c_["asphalt.0"], c_["asphalt.1"], patch);
            let curb = g.sub(g.ss(px, -3.72, -3.6), g.ss(px, -3.6, -3.45));
            let mut ground = g.mixc(asph, br.out("Color"), g.sat(side));
            ground = g.mixc(ground, c_["curb"], g.mul(g.sat(curb), 0.8));
            let fres = g.node("ShaderNodeLayerWeight").out("Facing");
            let sheen = g.pw(fres, 3.0);
            (g.mixc(ground, c_["sky_h"], g.mul(sheen, 0.85)).into(), None)
        };
        self.mat_out("Ground", fn_, 1.05, Some([15.0, 160.0, 0.85]))
    }

    /// Row-house facades from one material: base colour + random seed per building from the 'bcol' colour attribute; window grid from world position: lavender glass, white frames, some warm lit windows, striped awnings.
    pub fn mat_facade(&self) -> Mat {
        let c_ = &self.c;
        let fn_ = |g: &Ng| {
            let vc = g.node("ShaderNodeVertexColor").prop("layer_name", "bcol");
            let base = vc.out("Color");
            let seed = vc.out("Alpha");
            let geo = g.node("ShaderNodeNewGeometry");
            let (_px, py, pz) = g.sep(geo.out("Position"));
            let (nx, _, _) = g.sep(geo.out("Normal"));
            let face = g.ss(nx, 0.45, 0.85);
            let hh = g.sub(pz, STREET_Z);
            let bay = 2.9;
            let uu = g.div(g.add(py, g.mul(seed, 40.0)), bay);
            let bi = g.fl(uu);
            let cu = g.fr(uu);
            let gf = 3.2;
            let fh = 2.6;
            let ff = g.div(g.sub(hh, gf), fh);
            let fi = g.fl(ff);
            let cv = g.fr(ff);
            let upper = g.ss(hh, gf - 0.05, gf + 0.05);
            let box_ = |v, a, b, w| g.mul(g.ss(v, a - w, a + w), g.sub(1.0, g.ss(v, b - w, b + w)));
            let win_u = box_(cu, 0.22, 0.78, 0.025);
            let win_v = box_(cv, 0.2, 0.78, 0.025);
            let win_up = g.mul(win_u, win_v);
            let frm_up = g.mul(box_(cu, 0.17, 0.83, 0.025), box_(cv, 0.14, 0.84, 0.025));
            let sv = g.div(hh, gf);
            let win_sf = g.mul(box_(cu, 0.1, 0.9, 0.025), box_(sv, 0.09, 0.66, 0.025));
            let frm_sf = g.mul(box_(cu, 0.06, 0.94, 0.025), box_(sv, 0.05, 0.7, 0.025));
            let win = g.mixf(win_sf, win_up, upper);
            let frm = g.mixf(frm_sf, frm_up, upper);
            let band = g.mul(box_(sv, 0.7, 0.84, 0.01), g.sub(1.0, upper));
            let stripes = g.ss(g.fr(g.div(py, 0.42)), 0.45, 0.55);
            let awn = g.mul(band, g.gt(seed, 0.4));
            let awn_col = g.mixc(c_["rose"], c_["cream"], stripes);
            let (rv, _) = g.white("3D", (), g.xyz(bi, g.mad(fi, 1.0, g.mul(upper, 0.0)), g.mul(seed, 17.0)));
            let lit = g.lt(rv, g.mad(g.param("night"), 0.26, 0.24));
            let lamp = g.mul(g.mul(lit, win), face);
            let mut glass = g.mixc(c_["win_glass.0"], c_["win_glass.1"], g.ss(g.add(cv, g.mul(rv, 0.5)), 0.4, 1.2));
            glass = g.mixc(glass, c_["win_lit"], lit);
            let wall = base;
            let mut col = g.mixc(wall, c_["cream"], g.mul(frm, face));
            col = g.mixc(col, glass, g.mul(win, face));
            col = g.mixc(col, awn_col, g.mul(awn, face));
            let shade = g.mad(g.ss(hh, 0.0, 9.0), 0.22, 0.78);
            (g.mixc([0.0, 0.0, 0.0], col, shade).into(), Some(lamp))
        };
        self.mat_out("Facade", fn_, 1.0, Some([14.0, 150.0, 0.85]))
    }

    pub fn mat_foliage(&self) -> Mat {
        let fn_ = |g: &Ng| {
            let vc = g.node("ShaderNodeVertexColor").prop("layer_name", "bcol");
            let geo = g.node("ShaderNodeNewGeometry");
            let (_, _, nz) = g.sep(geo.out("Normal"));
            let clump = g.noise(g.texco("Object"), 7.0, 4.0, 0.6);
            let c = g.mixc(vc.out("Color"), g.mixc(vc.out("Color"), [1.0, 1.0, 1.0], 0.5), g.ss(clump, 0.45, 0.7));
            let shade = g.mad(g.ss(nz, -0.6, 0.9), 0.3, 0.74);
            (g.mixc([0.0, 0.0, 0.0], c, shade).into(), None)
        };
        self.mat_out("Foliage", fn_, 1.0, Some([10.0, 130.0, 0.8]))
    }

    pub fn mat_rain(&self) -> Mat {
        let m = self.r.mat("Rain", "DITHERED");
        let g = &self.r.ng(&m);
        let vc = g.node("ShaderNodeVertexColor").prop("layer_name", "bcol");
        let k = vc.out("Alpha");
        let col = g.mixc(self.c["rain.0"], self.c["rain.1"], k);
        let (c, s) = self.grade(g, col, 1.15, Some([8.0, 90.0, 0.55]), false, None);
        let em = g.node("ShaderNodeEmission");
        em.set("Color", c);
        em.set("Strength", s);
        g.output(em.out(0));
        m
    }

    /// Bolt strength = parameter `bolt` (alpha / brightness), only for the variant selected by `bolt_variant` and the rig selected by `bolt_rig`.
    pub fn mat_bolt(&self, rig_index: f64, kind: &'static str) -> Mat {
        let m = self.r.mat(&format!("Bolt_{rig_index}_{kind}"), "DITHERED");
        let g = &self.r.ng(&m);
        let variant = f64::from(kind.ends_with('1'));
        let bolt = g.param("bolt");
        let var = g.param("bolt_variant");
        let mut sel = g.sub(1.0, g.sat(g.mul(g.ab(g.sub(var, variant)), 2.0)));
        let rig = g.param("bolt_rig");
        sel = g.mul(sel, g.sub(1.0, g.sat(g.mul(g.ab(g.sub(rig, rig_index)), 2.0))));
        let vis = g.mul(g.sat(g.mul(bolt, 3.0)), sel);
        let col;
        let strength: In;
        let alpha;
        if kind.starts_with("core") {
            col = self.c["bolt_core"];
            strength = In::from(g.mul(22.0, g.mad(bolt, 0.5, 0.5)));
            alpha = vis;
        } else {
            let fac = g.node("ShaderNodeLayerWeight").out("Facing");
            let halo = kind.starts_with("halo");
            col = self.c["bolt_halo"];
            strength = In::from(if halo { 5.0 } else { 3.0 });
            alpha = g.mul(g.mul(vis, g.pw(g.inv(fac), if halo { 2.2 } else { 3.0 })), if halo { 0.55 } else { 0.26 });
        }
        let em = g.node("ShaderNodeEmission");
        em.set("Color", col);
        em.set("Strength", strength);
        let tr = g.node("ShaderNodeBsdfTransparent");
        let mixs = g.node("ShaderNodeMixShader");
        mixs.set(0, alpha);
        mixs.set(1, tr.out(0));
        mixs.set(2, em.out(0));
        g.output(mixs.out(0));
        m
    }
}
