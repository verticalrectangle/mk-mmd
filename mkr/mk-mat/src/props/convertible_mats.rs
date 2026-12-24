//! Materials of the convertible (`convertible_mats.py`): one maker per role, on the vehicle's palette and the parameters its root animates.

use glam::DVec3;

use super::convertible_palette::Pal;
use crate::graph::{At, Group, In, Node, Out};
use crate::material::Mat;
use crate::ng::Ng;
use crate::nightkit::new_material;
use crate::{ins, rgba};

const TWO_TONE_Z: f64 = 0.43;
const PIN_Z: [f64; 2] = [0.505, 0.518];
const PIN_W: f64 = 0.0021;
const PAINT_COAT_ROUGHNESS: f64 = 0.14;
const FLOOR: f64 = 0.17;
const GLASS_ROUGHNESS: f64 = 0.3;
const GLASS_FRESNEL_KNEE: f64 = 0.08;
const GLASS_REFLECT_MAX: f64 = 0.4;
const VFD_GHOST: f64 = 0.03;
const VFD_OFF: f64 = 0.012;
//CONST BAR_GRAPH = {'cells': 24, 'first': [0.5309270833333333, -0.37820708308256823, 0.9618830098394447], 'last': [0.30907291666666664, -0.37820708308256823, 0.9618830098394447], 'axis': [-1.0, 0.0, 0.0]}
const CLUSTER_FRAME: [[f64; 3]; 3] =
    [[0.0, 0.3420201433256689, 0.9396926207859084], [0.0, -0.9396926207859085, 0.3420201433256685], [-1.0, 0.0, 0.0]];
const VFD_LIT: f64 = 4.5;

/// The makers: `name` prefixes the materials, `params` is the group of the root's animated properties
/// ([`crate::ng::params_group`]).
pub struct Materials<'a> {
    pub name: &'a str,
    pub pal: &'a Pal,
    pub params: &'a Group,
    pub bar: Option<BarGraph>,
}

/// Where the cluster's bar graph lies: its first and last cell's centres, its direction and how many cells.
#[derive(Clone, Copy, Debug)]
pub struct BarGraph {
    pub first: DVec3,
    pub last: DVec3,
    pub axis: DVec3,
    pub cells: f64,
}

impl<'a> Materials<'a> {
    fn new(&self, base: &str, blend: &'static str) -> Mat {
        let m = new_material(&format!("{}_{base}", self.name), false);
        m.setting("surface_render_method", blend);
        m
    }

    fn ng<'t>(&self, m: &'t Mat) -> Ng<'t>
    where
        'a: 't,
    {
        Ng::new(m, Some(self.params))
    }

    /// The material of a role.
    pub fn get(&self, role: &str) -> Mat {
        match role {
            "paint" => self.m_paint(),
            "paint_flat" => self.m_paint_flat(),
            "bumper" => self.m_bumper(),
            "underbody" => self.m_underbody(),
            "chrome" => self.m_chrome(),
            "rubber" => self.m_rubber(),
            "seam" => self.m_seam(),
            "tyre" => self.m_tyre(),
            "alloy" => self.m_alloy(),
            "mirror_glass" => self.m_mirror_glass(),
            "glass" => self.m_glass(),
            "lens_head" => self.m_lens_head(),
            "lamp_tail" => self.m_lamp_tail(),
            "lamp_amber" => self.m_lamp_amber(),
            "plate" => self.m_plate(),
            "vinyl" => self.m_vinyl(),
            "vinyl_dark" => self.m_vinyl_dark(),
            "carpet" => self.m_carpet(),
            "trim_dark" => self.m_trim_dark(),
            "wood" => self.m_wood(),
            "steering" => self.m_steering(),
            "deck_face" => self.m_deck_face(),
            "boot" => self.m_boot(),
            "cassette" => self.m_cassette(),
            "label" => self.m_label(),
            "stripe_a" => self.m_stripe_a(),
            "stripe_b" => self.m_stripe_b(),
            "stripe_c" => self.m_stripe_c(),
            "vfd_ghost" => self.m_vfd_ghost(),
            "vfd_lit" => self.m_vfd_lit(),
            "display_glass" => self.m_display_glass(),
            "ind_a" => self.m_ind_a(),
            "ind_b" => self.m_ind_b(),
            "ind_c" => self.m_ind_c(),
            r => panic!("no material for the role {r:?}"),
        }
    }

    pub fn simple(&self, base: &str, col: [f64; 3], rough: f64, metal: f64, floor: f64, extra: &[(At, In)]) -> Mat {
        let m = self.new(base, "DITHERED");
        let g = &self.ng(&m);
        let b = g.pbr(rgba(col, 1.0), rough, metal, extra);
        self.lift(g, b, col, floor);
        g.output(b.out(0));
        m
    }

    /// The palette has no black: a faint emission keeps shadows above it. Its colour is the surface's own colour lifted halfway toward the palette's `hl_med`, so even the darkest slot (rubber, tyres, wheel wells) shows.
    pub fn lift<'t>(&self, _g: &Ng<'t>, bsdf: Node<'t>, col: [f64; 3], floor: f64) {
        if floor > 0.0 {
            let lifted = self.pal.mix_from(col, &[("hl_med", 1.0)]);
            bsdf.set("Emission Color", rgba(lifted, 1.0));
            bsdf.set("Emission Strength", floor);
        }
    }

    pub fn paint(&self, base: &str, masks: bool) -> Mat {
        let p = self.pal;
        let m = self.new(base, "DITHERED");
        let g = &self.ng(&m);
        let mut col: In = rgba(p.lin("body"), 1.0).into();
        if masks {
            let z = g.sep(g.texco("Object")).2;
            let low = g.maprange(z, TWO_TONE_Z + 0.0012, TWO_TONE_Z - 0.0012, 0.0, 1.0);
            col = g.mixc(col, rgba(p.lin("lower"), 1.0), low).into();
            let mut lines: Option<Out> = None;
            for zc in PIN_Z {
                let s = g.inv(g.ss(g.ab(g.sub(z, zc)), PIN_W - 0.0005, PIN_W + 0.0005));
                lines = Some(lines.map_or(s, |v| g.mx(v, s)));
            }
            col = g.mixc(col, rgba(p.lin("stripe"), 1.0), lines).into();
        }
        let b = g.pbr(
            col,
            0.38,
            0.3,
            ins!["Coat Weight" => 1.0, "Coat Roughness" => PAINT_COAT_ROUGHNESS, "Specular IOR Level" => 0.6],
        );
        b.set("Emission Color", col);
        b.set("Emission Strength", 0.1);
        g.output(b.out(0));
        m
    }

    pub fn m_paint(&self) -> Mat {
        self.paint("paint", true)
    }

    pub fn m_paint_flat(&self) -> Mat {
        self.paint("paint_flat", false)
    }

    pub fn m_bumper(&self) -> Mat {
        let p = self.pal;
        let m = self.new("bumper", "DITHERED");
        let g = &self.ng(&m);
        let col = rgba(p.lin("lower"), 1.0);
        let b =
            g.pbr(col, 0.46, 0.15, ins!["Coat Weight" => 0.5, "Coat Roughness" => 0.1, "Specular IOR Level" => 0.5]);
        b.set("Emission Color", col);
        b.set("Emission Strength", 0.1);
        g.output(b.out(0));
        m
    }

    pub fn m_underbody(&self) -> Mat {
        self.simple(
            "underbody",
            self.pal.mix(&[("base", 1.0), ("overlay", 0.15)]),
            0.85,
            0.0,
            0.3,
            ins!["Specular IOR Level" => 0.2],
        )
    }

    pub fn m_chrome(&self) -> Mat {
        self.simple("chrome", self.pal.lin("trim"), 0.14, 1.0, 0.05, ins![])
    }

    pub fn m_rubber(&self) -> Mat {
        self.simple(
            "rubber",
            self.pal.mix(&[("rubber", 1.0), ("overlay", 0.22)]),
            0.58,
            0.0,
            FLOOR,
            ins!["Specular IOR Level" => 0.35],
        )
    }

    pub fn m_seam(&self) -> Mat {
        self.simple(
            "seam",
            self.pal.mix(&[("rubber", 1.0), ("overlay", 0.1)]),
            0.8,
            0.0,
            FLOOR,
            ins!["Specular IOR Level" => 0.15],
        )
    }

    pub fn m_tyre(&self) -> Mat {
        self.simple(
            "tyre",
            self.pal.mix(&[("rubber", 1.0), ("overlay", 0.35)]),
            0.78,
            0.0,
            FLOOR,
            ins!["Specular IOR Level" => 0.3],
        )
    }

    pub fn m_alloy(&self) -> Mat {
        self.simple("alloy", self.pal.mix(&[("wheel", 1.0), ("text", 0.35)]), 0.3, 0.9, 0.08, ins![])
    }

    pub fn m_mirror_glass(&self) -> Mat {
        self.simple("mirror", self.pal.mix(&[("subtle", 1.0), ("text", 0.4)]), 0.04, 1.0, 0.04, ins![])
    }

    /// Clear glass: a transparent shader with a slight cool tint, a soft reflection only where the view is nearly along the pane (Fresnel above a knee, a rough lobe): no sharp white shape from an area light, no sheet of paper at night.
    pub fn m_glass(&self) -> Mat {
        let m = self.new("glass", "BLENDED");
        let g = &self.ng(&m);
        m.setting("use_transparency_overlap", true);
        m.setting("use_backface_culling", true);
        let tint = self.pal.mix(&[("glass", 1.0), ("text", 5.0)]);
        let clear = g.node("ShaderNodeBsdfTransparent");
        clear.set(0, rgba(tint, 1.0));
        let gloss = g.node("ShaderNodeBsdfGlossy");
        gloss.set("Roughness", GLASS_ROUGHNESS);
        gloss.set("Color", [1.0, 1.0, 1.0, 1.0]);
        let fres = g.node("ShaderNodeFresnel");
        fres.set("IOR", 1.45);
        let mix = g.node("ShaderNodeMixShader");
        let fac = g.maprange(fres.out(0), GLASS_FRESNEL_KNEE, 1.0, 0.0, GLASS_REFLECT_MAX);
        mix.set(0, fac);
        mix.set(1, clear.out(0));
        mix.set(2, gloss.out(0));
        g.output(mix.out(0));
        m
    }

    pub fn m_lens_head(&self) -> Mat {
        let p = self.pal;
        let m = self.new("lens_head", "DITHERED");
        let g = &self.ng(&m);
        let on = g.ss(g.param("lamps"), 0.15, 0.9);
        let flick = g.sub(1.0, g.mul(0.3, g.mul(g.inv(on), g.ab(g.m1("SINE", g.mul(g.param("lamps"), 70.0))))));
        let strength = g.mad(g.mul(on, flick), 3.2, 0.1);
        let b = g.pbr(rgba(p.mix(&[("headlamp", 1.0), ("glass", 0.15)]), 1.0), 0.08, 0.0, ins!["Emission Color" => rgba(p.lin("headlamp"), 1.0), "Emission Strength" => strength, "Specular IOR Level" => 0.8]);
        g.output(b.out(0));
        m
    }

    pub fn m_lamp_tail(&self) -> Mat {
        let p = self.pal;
        let m = self.new("lamp_tail", "DITHERED");
        let g = &self.ng(&m);
        let strength = g.add(g.mad(g.param("tails"), 2.4, 0.3), g.mul(g.param("brake"), 9.0));
        let lens = g.hsv(rgba(p.mix(&[("taillamp", 1.0), ("base", 0.55)]), 1.0), 0.525, 1.4, 0.9, 1.0);
        let glow = g.hsv(rgba(p.lin("taillamp"), 1.0), 0.525, 1.4, 1.0, 1.0);
        let b = g.pbr(
            lens,
            0.18,
            0.0,
            ins!["Emission Color" => glow, "Emission Strength" => strength, "Specular IOR Level" => 0.8],
        );
        g.output(b.out(0));
        m
    }

    pub fn m_lamp_amber(&self) -> Mat {
        let p = self.pal;
        let m = self.new("lamp_amber", "DITHERED");
        let g = &self.ng(&m);
        let strength = g.mad(g.param("tails"), 0.9, 0.12);
        let b = g.pbr(rgba(p.mix(&[("gold", 1.0), ("base", 0.3)]), 1.0), 0.2, 0.0, ins!["Emission Color" => rgba(p.lin("gold"), 1.0), "Emission Strength" => strength, "Specular IOR Level" => 0.7]);
        g.output(b.out(0));
        m
    }

    pub fn m_plate(&self) -> Mat {
        self.simple("plate", self.pal.mix(&[("text", 1.0), ("subtle", 0.25)]), 0.5, 0.0, FLOOR, ins![])
    }

    pub fn m_vinyl(&self) -> Mat {
        let p = self.pal;
        let m = self.new("vinyl", "DITHERED");
        let g = &self.ng(&m);
        let grain = g.node("ShaderNodeTexNoise").prop("noise_dimensions", "3D");
        grain.set("Vector", g.texco("Object"));
        grain.set("Scale", 380.0);
        grain.set("Detail", 1.0);
        let bump = g.node("ShaderNodeBump");
        bump.set("Strength", 0.12);
        bump.set("Distance", 0.002);
        bump.set("Height", grain.out("Fac"));
        let b =
            g.pbr(rgba(p.lin("interior"), 1.0), 0.52, 0.0, ins!["Sheen Weight" => 0.35, "Specular IOR Level" => 0.45]);
        self.lift(g, b, p.lin("interior"), 0.07);
        b.set("Normal", bump.out(0));
        g.output(b.out(0));
        m
    }

    /// The dash pad and its hood, the door-top rolls, the bolsters: a dark charcoal with a warm cast (the tan interior shows only in the seats' inserts and the door panels' inserts), as in the photographed car.
    pub fn m_vinyl_dark(&self) -> Mat {
        let p = self.pal;
        self.simple(
            "vinyl_dark",
            p.mix(&[("interior", 1.0), ("base", 6.0)]),
            0.62,
            0.0,
            0.09,
            ins!["Sheen Weight" => 0.25],
        )
    }

    pub fn m_carpet(&self) -> Mat {
        let p = self.pal;
        let m = self.new("carpet", "DITHERED");
        let g = &self.ng(&m);
        let grain = g.node("ShaderNodeTexNoise").prop("noise_dimensions", "3D");
        grain.set("Vector", g.texco("Object"));
        grain.set("Scale", 520.0);
        grain.set("Detail", 2.0);
        let bump = g.node("ShaderNodeBump");
        bump.set("Strength", 0.2);
        bump.set("Distance", 0.002);
        bump.set("Height", grain.out("Fac"));
        let carpet = p.mix(&[("interior", 1.0), ("base", 1.1)]);
        let b = g.pbr(rgba(carpet, 1.0), 1.0, 0.0, ins!["Specular IOR Level" => 0.1, "Sheen Weight" => 0.5]);
        self.lift(g, b, carpet, 0.12);
        b.set("Normal", bump.out(0));
        g.output(b.out(0));
        m
    }

    pub fn m_trim_dark(&self) -> Mat {
        self.simple(
            "trim_dark",
            self.pal.mix(&[("rubber", 1.0), ("overlay", 0.6)]),
            0.45,
            0.0,
            FLOOR,
            ins!["Specular IOR Level" => 0.4],
        )
    }

    pub fn m_wood(&self) -> Mat {
        let p = self.pal;
        let m = self.new("wood", "DITHERED");
        let g = &self.ng(&m);
        let wave = g
            .node("ShaderNodeTexWave")
            .prop("wave_type", "RINGS")
            .prop("rings_direction", "Z")
            .prop("wave_profile", "SIN");
        wave.set("Vector", g.texco("Object"));
        wave.set("Scale", 18.0);
        wave.set("Distortion", 7.0);
        wave.set("Detail", 2.0);
        wave.set("Detail Scale", 2.2);
        wave.set("Detail Roughness", 0.6);
        let light = rgba(p.mix(&[("gold", 1.0), ("rose", 0.35), ("base", 1.2)]), 1.0);
        let dark = rgba(p.mix(&[("gold", 1.0), ("base", 2.6)]), 1.0);
        let col = g.mixc(dark, light, g.ss(wave.out("Fac"), 0.15, 0.85));
        let b =
            g.pbr(col, 0.34, 0.0, ins!["Coat Weight" => 0.6, "Coat Roughness" => 0.08, "Specular IOR Level" => 0.5]);
        b.set("Emission Color", col);
        b.set("Emission Strength", 0.1);
        g.output(b.out(0));
        m
    }

    pub fn m_steering(&self) -> Mat {
        self.simple(
            "steering",
            self.pal.mix(&[("rubber", 1.0), ("overlay", 0.7)]),
            0.5,
            0.0,
            FLOOR,
            ins!["Specular IOR Level" => 0.4],
        )
    }

    pub fn m_deck_face(&self) -> Mat {
        self.simple(
            "deck_face",
            self.pal.mix(&[("rubber", 1.0), ("overlay", 0.9), ("subtle", 0.2)]),
            0.34,
            0.65,
            FLOOR,
            ins![],
        )
    }

    pub fn m_boot(&self) -> Mat {
        self.simple(
            "boot",
            self.pal.lin("boot"),
            0.82,
            0.0,
            FLOOR,
            ins!["Sheen Weight" => 0.6, "Specular IOR Level" => 0.3],
        )
    }

    pub fn m_cassette(&self) -> Mat {
        self.simple("cassette", self.pal.mix(&[("overlay", 1.0), ("base", 0.7)]), 0.4, 0.0, FLOOR, ins![])
    }

    pub fn m_label(&self) -> Mat {
        self.simple("label", self.pal.mix(&[("text", 1.0), ("rose", 0.12)]), 0.6, 0.0, FLOOR, ins![])
    }

    pub fn m_stripe_a(&self) -> Mat {
        self.simple("stripe_a", self.pal.lin("rose"), 0.6, 0.0, FLOOR, ins![])
    }

    pub fn m_stripe_b(&self) -> Mat {
        self.simple("stripe_b", self.pal.lin("gold"), 0.6, 0.0, FLOOR, ins![])
    }

    pub fn m_stripe_c(&self) -> Mat {
        self.simple("stripe_c", self.pal.lin("pine"), 0.6, 0.0, FLOOR, ins![])
    }

    /// A display cell: pure emission (no reflection). An unlit cell is a faint hint (VFD_OFF + VFD_GHOST x dash_on of a darker, less saturated colour); a lit one is `display` at VFD_LIT x dash_on. `vfd_ghost` cells are always unlit; `vfd_lit` cells are lit, except the cluster's bar graph, whose cells light up to the `bars` level.
    pub fn vfd(&self, base: &str, bar: bool) -> Mat {
        let p = self.pal;
        let m = self.new(base, "DITHERED");
        let g = &self.ng(&m);
        let on = g.param("dash_on");
        let dim_col = rgba(p.mix(&[("display", 1.0), ("subtle", 1.0)]), 1.0);
        let off = g.add(g.mul(on, VFD_GHOST), VFD_OFF);
        let em;
        if !bar {
            em = g.emission(dim_col, off);
        } else {
            let bg = self.bar.expect("the cluster's bar graph is laid out before its material is made");
            let gap = bg.last - bg.first;
            let length = gap.length() + gap.length() / (bg.cells - 1.0);
            let centre = (bg.first + bg.last) / 2.0;
            let [nrm, up, _] = CLUSTER_FRAME;
            let q = g.vm("SUBTRACT", g.texco("Object"), centre.to_array());
            let t = g.add(g.mul(g.vm("DOT_PRODUCT", q, bg.axis.to_array()), 1.0 / length), 0.5);
            let dv = g.ab(g.vm("DOT_PRODUCT", q, up));
            let dn = g.ab(g.vm("DOT_PRODUCT", q, nrm));
            let inside = g.mul(g.mul(g.lt(dv, 0.012), g.lt(dn, 0.012)), g.lt(g.ab(g.sub(t, 0.5)), 0.56));
            let lit = g.mx(g.inv(inside), g.lt(t, g.param("bars")));
            let on_strength = g.mx(off, g.mul(on, VFD_LIT));
            let strength = g.add(off, g.mul(lit, g.sub(on_strength, off)));
            em = g.emission(g.mixc(dim_col, rgba(p.lin("display"), 1.0), lit), strength);
        }
        let body = g.node("ShaderNodeBsdfDiffuse");
        body.set("Color", rgba(p.mix(&[("base", 1.0), ("display", 0.05)]), 1.0));
        body.set("Roughness", 1.0);
        let both = g.node("ShaderNodeAddShader");
        both.set(0, body.out(0));
        both.set(1, em.out(0));
        g.output(both.out(0));
        m
    }

    pub fn m_vfd_ghost(&self) -> Mat {
        self.vfd("vfd_ghost", false)
    }

    pub fn m_vfd_lit(&self) -> Mat {
        self.vfd("vfd_lit", true)
    }

    /// Smoked, matte-coated glass in front of the cells: dark, with only a faint sheen, so the unlit cells (a faint hint) stand out of it instead of being drowned in a mirror image of the sky.
    pub fn m_display_glass(&self) -> Mat {
        let p = self.pal;
        let m = self.new("display_glass", "DITHERED");
        let g = &self.ng(&m);
        let glow = g.mul(g.param("dash_on"), 0.012);
        let b = g.pbr(rgba(p.mix(&[("base", 1.0), ("display", 0.05)]), 1.0), 0.45, 0.0, ins!["Emission Color" => rgba(p.lin("display"), 1.0), "Emission Strength" => glow, "Specular IOR Level" => 0.2]);
        g.output(b.out(0));
        m
    }

    pub fn indicator(&self, base: &str, slot: &str) -> Mat {
        let p = self.pal;
        let m = self.new(base, "DITHERED");
        let g = &self.ng(&m);
        let strength = g.mad(g.param("dash_on"), 2.0, 0.03);
        let b = g.pbr(
            rgba(p.mix(&[(slot, 1.0), ("base", 1.2)]), 1.0),
            0.4,
            0.0,
            ins!["Emission Color" => rgba(p.lin(slot), 1.0), "Emission Strength" => strength],
        );
        g.output(b.out(0));
        m
    }

    pub fn m_ind_a(&self) -> Mat {
        self.indicator("ind_a", "gold")
    }

    pub fn m_ind_b(&self) -> Mat {
        self.indicator("ind_b", "pine")
    }

    pub fn m_ind_c(&self) -> Mat {
        self.indicator("ind_c", "love")
    }
}
