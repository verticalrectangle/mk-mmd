//! Materials of the semi truck (`semi_truck_mats.py`): one maker per role, on the vehicle's palette and the parameters its root animates.

use super::convertible_palette::Pal;
use crate::graph::{At, Group, In, Node, Out};
use crate::material::Mat;
use crate::ng::Ng;
use crate::nightkit::new_material;
use crate::{ins, rgba};

const FLOOR: f64 = 0.12;
const SHIELD_PITCH: f64 = 0.022;
const SHIELD_HOLE_R: f64 = 0.0062;

/// The makers: `name` prefixes the materials, `params` is the group of the root's animated properties
/// ([`crate::ng::params_group`]).
pub struct Materials<'a> {
    pub name: &'a str,
    pub pal: &'a Pal,
    pub params: &'a Group,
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
            "paint_accent" => self.m_paint_accent(),
            "chrome" => self.m_chrome(),
            "alloy" => self.m_alloy(),
            "chassis" => self.m_chassis(),
            "iron" => self.m_iron(),
            "rubber" => self.m_rubber(),
            "tyre" => self.m_tyre(),
            "mudflap" => self.m_mudflap(),
            "glass" => self.m_glass(),
            "mirror_glass" => self.m_mirror_glass(),
            "lens_head" => self.m_lens_head(),
            "lamp_amber" => self.m_lamp_amber(),
            "lamp_red" => self.m_lamp_red(),
            "grille_back" => self.m_grille_back(),
            "seam" => self.m_seam(),
            "trailer_skin" => self.m_trailer_skin(),
            "trailer_metal" => self.m_trailer_metal(),
            "trailer_under" => self.m_trailer_under(),
            "tape_red" => self.m_tape_red(),
            "tape_white" => self.m_tape_white(),
            "tread_plate" => self.m_tread_plate(),
            "vinyl" => self.m_vinyl(),
            "vinyl_dark" => self.m_vinyl_dark(),
            "carpet" => self.m_carpet(),
            "headliner" => self.m_headliner(),
            "gauge_face" => self.m_gauge_face(),
            "gauge_needle" => self.m_gauge_needle(),
            "switch" => self.m_switch(),
            "plastic_dark" => self.m_plastic_dark(),
            "display" => self.m_display(),
            "steering" => self.m_steering(),
            "dome" => self.m_dome(),
            "curtain" => self.m_curtain(),
            "woodgrain" => self.m_woodgrain(),
            "underbody" => self.m_underbody(),
            "shield" => self.m_shield(),
            "hose_red" => self.m_hose_red(),
            "hose_blue" => self.m_hose_blue(),
            r => panic!("no material for the role {r:?}"),
        }
    }

    /// A faint emission of the surface's own colour lifted halfway toward `hl_med`: shadows keep their colour.
    pub fn lift<'t>(&self, _g: &Ng<'t>, bsdf: Node<'t>, col: [f64; 3], floor: f64) {
        if floor > 0.0 {
            bsdf.set("Emission Color", rgba(self.pal.mix_from(col, &[("hl_med", 1.0)]), 1.0));
            bsdf.set("Emission Strength", floor);
        }
    }

    pub fn simple(&self, base: &str, col: [f64; 3], rough: f64, metal: f64, floor: f64, extra: &[(At, In)]) -> Mat {
        let m = self.new(base, "DITHERED");
        let g = &self.ng(&m);
        let b = g.pbr(rgba(col, 1.0), rough, metal, extra);
        self.lift(g, b, col, floor);
        g.output(b.out(0));
        m.setting("diffuse_color", rgba(col, 1.0));
        m
    }

    /// Polished metal: a Principled metal whose emission (its own colour) follows the angle to the viewer, brightest face-on: a matcap-like floor so curved chrome reads in a dark world.
    pub fn metal(&self, base: &str, col: [f64; 3], rough: f64, lo: f64, hi: f64, bump: impl Into<In>) -> Mat {
        let bump = bump.into();
        let m = self.new(base, "DITHERED");
        let g = &self.ng(&m);
        let b = g.pbr(rgba(col, 1.0), rough, 1.0, ins!["Specular IOR Level" => 0.6]);
        let lw = g.node("ShaderNodeLayerWeight");
        lw.set("Blend", 0.5);
        let facing = g.m("POWER", g.inv(lw.out("Facing")), 1.6);
        b.set("Emission Color", rgba(col, 1.0));
        b.set("Emission Strength", g.mad(facing, hi - lo, lo));
        if !bump.is_keep() {
            b.set("Normal", bump);
        }
        g.output(b.out(0));
        m.setting("diffuse_color", rgba(col, 1.0));
        m
    }

    pub fn noise_bump<'t>(&self, g: &Ng<'t>, scale: f64, strength: f64, distance: f64, detail: f64) -> Out {
        let n = g.node("ShaderNodeTexNoise").prop("noise_dimensions", "3D");
        n.set("Vector", g.texco("Object"));
        n.set("Scale", scale);
        n.set("Detail", detail);
        let bump = g.node("ShaderNodeBump");
        bump.set("Strength", strength);
        bump.set("Distance", distance);
        bump.set("Height", n.out("Fac"));
        bump.out(0)
    }

    pub fn paint(&self, base: &str, role: &str) -> Mat {
        let p = self.pal;
        let m = self.new(base, "DITHERED");
        let g = &self.ng(&m);
        let col = rgba(p.lin(role), 1.0);
        let b =
            g.pbr(col, 0.34, 0.25, ins!["Coat Weight" => 1.0, "Coat Roughness" => 0.06, "Specular IOR Level" => 0.6]);
        b.set("Emission Color", col);
        b.set("Emission Strength", 0.08);
        g.output(b.out(0));
        m.setting("diffuse_color", col);
        m
    }

    pub fn m_paint(&self) -> Mat {
        self.paint("paint", "body")
    }

    pub fn m_paint_accent(&self) -> Mat {
        self.paint("paint_accent", "accent")
    }

    pub fn m_chrome(&self) -> Mat {
        self.metal("chrome", self.pal.mix(&[("trim", 1.0), ("text", 0.6)]), 0.05, 0.06, 0.55, ())
    }

    pub fn m_alloy(&self) -> Mat {
        self.metal("alloy", self.pal.mix(&[("trim", 1.0), ("subtle", 0.4)]), 0.12, 0.05, 0.45, ())
    }

    pub fn m_chassis(&self) -> Mat {
        self.simple(
            "chassis",
            self.pal.mix(&[("chassis", 1.0), ("overlay", 0.25)]),
            0.55,
            0.3,
            0.1,
            ins!["Specular IOR Level" => 0.35],
        )
    }

    pub fn m_iron(&self) -> Mat {
        let p = self.pal;
        let m = self.new("iron", "DITHERED");
        let g = &self.ng(&m);
        let col = p.mix(&[("chassis", 1.0), ("muted", 0.45)]);
        let b = g.pbr(rgba(col, 1.0), 0.62, 0.55, ins!["Specular IOR Level" => 0.3]);
        self.lift(g, b, col, 0.08);
        b.set("Normal", self.noise_bump(g, 260.0, 0.15, 0.002, 2.0));
        g.output(b.out(0));
        m.setting("diffuse_color", rgba(col, 1.0));
        m
    }

    pub fn m_rubber(&self) -> Mat {
        self.simple(
            "rubber",
            self.pal.mix(&[("rubber", 1.0), ("overlay", 0.25)]),
            0.6,
            0.0,
            FLOOR,
            ins!["Specular IOR Level" => 0.3],
        )
    }

    pub fn m_tyre(&self) -> Mat {
        let p = self.pal;
        let m = self.new("tyre", "DITHERED");
        let g = &self.ng(&m);
        let col = p.mix(&[("rubber", 1.0), ("overlay", 0.35)]);
        let b = g.pbr(rgba(col, 1.0), 0.78, 0.0, ins!["Specular IOR Level" => 0.3, "Sheen Weight" => 0.2]);
        self.lift(g, b, col, 0.1);
        b.set("Normal", self.noise_bump(g, 420.0, 0.12, 0.001, 2.0));
        g.output(b.out(0));
        m.setting("diffuse_color", rgba(col, 1.0));
        m
    }

    pub fn m_mudflap(&self) -> Mat {
        self.simple(
            "mudflap",
            self.pal.mix(&[("rubber", 1.0), ("overlay", 0.3)]),
            0.45,
            0.0,
            FLOOR,
            ins!["Specular IOR Level" => 0.45],
        )
    }

    /// Clear glass: transparent with a slight tint, a soft reflection rising toward grazing angles (the convertible's windshield recipe), so the cab's inside reads through it.
    pub fn m_glass(&self) -> Mat {
        let m = self.new("glass", "BLENDED");
        let g = &self.ng(&m);
        m.setting("use_transparency_overlap", true);
        m.setting("use_backface_culling", true);
        let tint = self.pal.mix(&[("glass", 1.0), ("text", 5.0)]);
        let clear = g.node("ShaderNodeBsdfTransparent");
        clear.set(0, rgba(tint, 1.0));
        let gloss = g.node("ShaderNodeBsdfGlossy");
        gloss.set("Roughness", 0.25);
        gloss.set("Color", [1.0, 1.0, 1.0, 1.0]);
        let fres = g.node("ShaderNodeFresnel");
        fres.set("IOR", 1.45);
        let mix = g.node("ShaderNodeMixShader");
        mix.set(0, g.maprange(fres.out(0), 0.08, 1.0, 0.0, 0.45));
        mix.set(1, clear.out(0));
        mix.set(2, gloss.out(0));
        g.output(mix.out(0));
        m.setting("diffuse_color", rgba(tint, 0.3));
        m
    }

    pub fn m_mirror_glass(&self) -> Mat {
        self.metal("mirror_glass", self.pal.mix(&[("subtle", 1.0), ("text", 0.5)]), 0.03, 0.04, 0.3, ())
    }

    pub fn m_lens_head(&self) -> Mat {
        let p = self.pal;
        let m = self.new("lens_head", "DITHERED");
        let g = &self.ng(&m);
        let strength = g.mad(g.param("lamps"), 4.0, 0.15);
        let b = g.pbr(rgba(p.mix(&[("headlamp", 1.0), ("glass", 0.15)]), 1.0), 0.06, 0.0, ins!["Emission Color" => rgba(p.lin("headlamp"), 1.0), "Emission Strength" => strength, "Specular IOR Level" => 0.8, "Coat Weight" => 1.0, "Coat Roughness" => 0.03]);
        g.output(b.out(0));
        m.setting("diffuse_color", rgba(p.lin("headlamp"), 1.0));
        m
    }

    pub fn m_lamp_amber(&self) -> Mat {
        let p = self.pal;
        let m = self.new("lamp_amber", "DITHERED");
        let g = &self.ng(&m);
        let strength = g.mad(g.param("markers"), 2.6, 0.12);
        let b = g.pbr(rgba(p.mix(&[("marker", 1.0), ("base", 0.3)]), 1.0), 0.15, 0.0, ins!["Emission Color" => rgba(p.lin("marker"), 1.0), "Emission Strength" => strength, "Specular IOR Level" => 0.7, "Coat Weight" => 0.8, "Coat Roughness" => 0.05]);
        g.output(b.out(0));
        m.setting("diffuse_color", rgba(p.lin("marker"), 1.0));
        m
    }

    pub fn m_lamp_red(&self) -> Mat {
        let p = self.pal;
        let m = self.new("lamp_red", "DITHERED");
        let g = &self.ng(&m);
        let strength = g.add(g.mad(g.param("markers"), 1.8, 0.15), g.mul(g.param("brake"), 8.0));
        let lens = g.hsv(rgba(p.mix(&[("taillamp", 1.0), ("base", 0.5)]), 1.0), 0.525, 1.4, 0.9, 1.0);
        let glow = g.hsv(rgba(p.lin("taillamp"), 1.0), 0.525, 1.4, 1.0, 1.0);
        let b = g.pbr(lens, 0.15, 0.0, ins!["Emission Color" => glow, "Emission Strength" => strength, "Specular IOR Level" => 0.8, "Coat Weight" => 0.8, "Coat Roughness" => 0.05]);
        g.output(b.out(0));
        m.setting("diffuse_color", rgba(p.lin("taillamp"), 1.0));
        m
    }

    pub fn m_grille_back(&self) -> Mat {
        self.simple("grille_back", self.pal.mix(&[("chassis", 1.0), ("overlay", 0.4)]), 0.5, 0.6, 0.06, ins![])
    }

    pub fn m_seam(&self) -> Mat {
        self.simple(
            "seam",
            self.pal.mix(&[("rubber", 1.0), ("overlay", 0.1)]),
            0.8,
            0.0,
            0.05,
            ins!["Specular IOR Level" => 0.15],
        )
    }

    pub fn m_trailer_skin(&self) -> Mat {
        let p = self.pal;
        let m = self.new("trailer_skin", "DITHERED");
        let g = &self.ng(&m);
        let col = p.lin("van");
        let b = g.pbr(
            rgba(col, 1.0),
            0.36,
            0.05,
            ins!["Coat Weight" => 0.5, "Coat Roughness" => 0.12, "Specular IOR Level" => 0.5],
        );
        self.lift(g, b, col, 0.08);
        g.output(b.out(0));
        m.setting("diffuse_color", rgba(col, 1.0));
        m
    }

    pub fn m_trailer_metal(&self) -> Mat {
        let p = self.pal;
        let m = self.new("trailer_metal", "DITHERED");
        let g = &self.ng(&m);
        let col = p.mix(&[("van_trim", 1.0), ("text", 0.35)]);
        let n = g.node("ShaderNodeTexNoise").prop("noise_dimensions", "3D");
        let mp = g.node("ShaderNodeMapping");
        mp.set("Scale", [6.0, 6.0, 900.0]);
        mp.set("Vector", g.texco("Object"));
        n.set("Vector", mp.out("Vector"));
        n.set("Detail", 3.0);
        let rough = g.maprange(n.out("Fac"), 0.3, 0.7, 0.22, 0.36);
        let b = g.pbr(rgba(col, 1.0), rough, 0.85, ins!["Specular IOR Level" => 0.5]);
        let lw = g.node("ShaderNodeLayerWeight");
        lw.set("Blend", 0.5);
        b.set("Emission Color", rgba(col, 1.0));
        b.set("Emission Strength", g.mad(g.m("POWER", g.inv(lw.out("Facing")), 1.6), 0.3, 0.06));
        g.output(b.out(0));
        m.setting("diffuse_color", rgba(col, 1.0));
        m
    }

    pub fn m_trailer_under(&self) -> Mat {
        self.simple(
            "trailer_under",
            self.pal.mix(&[("chassis", 1.0), ("overlay", 0.35), ("muted", 0.1)]),
            0.6,
            0.35,
            0.09,
            ins!["Specular IOR Level" => 0.3],
        )
    }

    pub fn m_tape_red(&self) -> Mat {
        let p = self.pal;
        self.simple(
            "tape_red",
            p.mix(&[("tape", 1.0), ("base", 0.15)]),
            0.25,
            0.0,
            0.18,
            ins!["Specular IOR Level" => 0.9],
        )
    }

    pub fn m_tape_white(&self) -> Mat {
        self.simple(
            "tape_white",
            self.pal.mix(&[("text", 1.0), ("subtle", 0.2)]),
            0.25,
            0.0,
            0.18,
            ins!["Specular IOR Level" => 0.9],
        )
    }

    /// Aluminium diamond plate: two sets of slanted lugs (crossed waves) as a bump on a brushed metal.
    pub fn m_tread_plate(&self) -> Mat {
        let p = self.pal;
        let m = self.new("tread_plate", "DITHERED");
        let g = &self.ng(&m);
        let col = p.mix(&[("trim", 1.0), ("subtle", 0.8)]);
        let co = g.texco("Object");
        let mut lugs: Option<Out> = None;
        for ang in [0.785, -0.785].into_iter() {
            let mp = g.node("ShaderNodeMapping");
            mp.set("Rotation", [0.0, 0.0, ang]);
            mp.set("Vector", co);
            let w = g
                .node("ShaderNodeTexWave")
                .prop("wave_type", "BANDS")
                .prop("bands_direction", "X")
                .prop("wave_profile", "SIN");
            w.set("Vector", mp.out("Vector"));
            w.set("Scale", 22.0);
            let s = g.ss(w.out("Fac"), 0.72, 0.9);
            lugs = Some(lugs.map_or(s, |v| g.mul(v, s)));
        }
        let bump = g.node("ShaderNodeBump");
        bump.set("Strength", 0.6);
        bump.set("Distance", 0.002);
        bump.set("Height", lugs);
        let b = g.pbr(rgba(col, 1.0), 0.28, 0.9, ins!["Specular IOR Level" => 0.5]);
        b.set("Normal", bump.out(0));
        let lw = g.node("ShaderNodeLayerWeight");
        lw.set("Blend", 0.5);
        b.set("Emission Color", rgba(col, 1.0));
        b.set("Emission Strength", g.mad(g.m("POWER", g.inv(lw.out("Facing")), 1.6), 0.3, 0.05));
        g.output(b.out(0));
        m.setting("diffuse_color", rgba(col, 1.0));
        m
    }

    pub fn m_vinyl(&self) -> Mat {
        let p = self.pal;
        let m = self.new("vinyl", "DITHERED");
        let g = &self.ng(&m);
        let col = p.lin("interior");
        let b = g.pbr(rgba(col, 1.0), 0.5, 0.0, ins!["Sheen Weight" => 0.35, "Specular IOR Level" => 0.45]);
        self.lift(g, b, col, 0.07);
        b.set("Normal", self.noise_bump(g, 380.0, 0.12, 0.002, 1.0));
        g.output(b.out(0));
        m.setting("diffuse_color", rgba(col, 1.0));
        m
    }

    pub fn m_vinyl_dark(&self) -> Mat {
        let p = self.pal;
        let m = self.new("vinyl_dark", "DITHERED");
        let g = &self.ng(&m);
        let col = p.lin("dash");
        let b = g.pbr(rgba(col, 1.0), 0.58, 0.0, ins!["Sheen Weight" => 0.25, "Specular IOR Level" => 0.4]);
        self.lift(g, b, col, 0.08);
        b.set("Normal", self.noise_bump(g, 300.0, 0.08, 0.002, 1.0));
        g.output(b.out(0));
        m.setting("diffuse_color", rgba(col, 1.0));
        m
    }

    pub fn m_carpet(&self) -> Mat {
        let p = self.pal;
        let m = self.new("carpet", "DITHERED");
        let g = &self.ng(&m);
        let col = p.mix(&[("dash", 1.0), ("interior", 0.4)]);
        let b = g.pbr(rgba(col, 1.0), 1.0, 0.0, ins!["Specular IOR Level" => 0.1, "Sheen Weight" => 0.5]);
        self.lift(g, b, col, 0.1);
        b.set("Normal", self.noise_bump(g, 520.0, 0.2, 0.002, 2.0));
        g.output(b.out(0));
        m.setting("diffuse_color", rgba(col, 1.0));
        m
    }

    pub fn m_headliner(&self) -> Mat {
        let p = self.pal;
        let m = self.new("headliner", "DITHERED");
        let g = &self.ng(&m);
        let col = p.mix(&[("interior", 1.0), ("text", 0.6)]);
        let b = g.pbr(rgba(col, 1.0), 0.9, 0.0, ins!["Sheen Weight" => 0.6, "Specular IOR Level" => 0.2]);
        self.lift(g, b, col, 0.08);
        b.set("Normal", self.noise_bump(g, 200.0, 0.1, 0.002, 1.0));
        g.output(b.out(0));
        m.setting("diffuse_color", rgba(col, 1.0));
        m
    }

    pub fn m_gauge_face(&self) -> Mat {
        let p = self.pal;
        let m = self.new("gauge_face", "DITHERED");
        let g = &self.ng(&m);
        let b = g.pbr(
            rgba(p.mix(&[("gauges", 1.0), ("dash", 0.4)]), 1.0),
            0.4,
            0.0,
            ins!["Emission Color" => rgba(p.mix(&[("gauges", 1.0), ("glow", 1.0)]), 1.0), "Specular IOR Level" => 0.3],
        );
        b.set("Emission Strength", g.mad(g.param("dash_on"), 0.9, 0.04));
        g.output(b.out(0));
        m.setting("diffuse_color", rgba(p.lin("gauges"), 1.0));
        m
    }

    pub fn m_gauge_needle(&self) -> Mat {
        let p = self.pal;
        let m = self.new("gauge_needle", "DITHERED");
        let g = &self.ng(&m);
        let b = g.pbr(rgba(p.lin("glow"), 1.0), 0.35, 0.0, ins!["Emission Color" => rgba(p.lin("glow"), 1.0)]);
        b.set("Emission Strength", g.mad(g.param("dash_on"), 4.0, 0.1));
        g.output(b.out(0));
        m.setting("diffuse_color", rgba(p.lin("glow"), 1.0));
        m
    }

    pub fn m_switch(&self) -> Mat {
        self.simple(
            "switch",
            self.pal.mix(&[("dash", 1.0), ("base", 1.5)]),
            0.35,
            0.0,
            0.08,
            ins!["Specular IOR Level" => 0.5],
        )
    }

    pub fn m_plastic_dark(&self) -> Mat {
        self.simple(
            "plastic_dark",
            self.pal.mix(&[("chassis", 1.0), ("overlay", 0.5)]),
            0.42,
            0.0,
            0.08,
            ins!["Specular IOR Level" => 0.45],
        )
    }

    pub fn m_display(&self) -> Mat {
        let p = self.pal;
        let m = self.new("display", "DITHERED");
        let g = &self.ng(&m);
        let b = g.pbr(
            rgba(p.mix(&[("display", 1.0), ("base", 1.0)]), 1.0),
            0.3,
            0.0,
            ins!["Emission Color" => rgba(p.lin("display"), 1.0)],
        );
        b.set("Emission Strength", g.mad(g.param("dash_on"), 5.0, 0.05));
        g.output(b.out(0));
        m.setting("diffuse_color", rgba(p.lin("display"), 1.0));
        m
    }

    pub fn m_steering(&self) -> Mat {
        let p = self.pal;
        let m = self.new("steering", "DITHERED");
        let g = &self.ng(&m);
        let col = p.mix(&[("dash", 1.0), ("base", 0.8)]);
        let b = g.pbr(rgba(col, 1.0), 0.45, 0.0, ins!["Specular IOR Level" => 0.45, "Sheen Weight" => 0.2]);
        self.lift(g, b, col, 0.08);
        b.set("Normal", self.noise_bump(g, 900.0, 0.18, 0.001, 1.0));
        g.output(b.out(0));
        m.setting("diffuse_color", rgba(col, 1.0));
        m
    }

    pub fn m_dome(&self) -> Mat {
        let p = self.pal;
        let m = self.new("dome", "DITHERED");
        let g = &self.ng(&m);
        let b = g.pbr(
            rgba(p.mix(&[("glow", 1.0), ("text", 2.0)]), 1.0),
            0.3,
            0.0,
            ins!["Emission Color" => rgba(p.mix(&[("glow", 1.0), ("text", 2.0)]), 1.0)],
        );
        b.set("Emission Strength", g.mad(g.param("dome"), 6.0, 0.05));
        g.output(b.out(0));
        m.setting("diffuse_color", rgba(p.lin("text"), 1.0));
        m
    }

    pub fn m_curtain(&self) -> Mat {
        let p = self.pal;
        let m = self.new("curtain", "DITHERED");
        let g = &self.ng(&m);
        let col = p.lin("curtain");
        let b = g.pbr(rgba(col, 1.0), 0.85, 0.0, ins!["Sheen Weight" => 0.8, "Specular IOR Level" => 0.15]);
        self.lift(g, b, col, 0.08);
        g.output(b.out(0));
        m.setting("diffuse_color", rgba(col, 1.0));
        m
    }

    pub fn m_woodgrain(&self) -> Mat {
        let p = self.pal;
        let m = self.new("woodgrain", "DITHERED");
        let g = &self.ng(&m);
        let wave = g
            .node("ShaderNodeTexWave")
            .prop("wave_type", "RINGS")
            .prop("rings_direction", "Z")
            .prop("wave_profile", "SIN");
        wave.set("Vector", g.texco("Object"));
        wave.set("Scale", 16.0);
        wave.set("Distortion", 8.0);
        wave.set("Detail", 2.0);
        wave.set("Detail Scale", 2.2);
        wave.set("Detail Roughness", 0.6);
        let light = rgba(p.lin("wood"), 1.0);
        let dark = rgba(p.mix(&[("wood", 1.0), ("base", 1.6)]), 1.0);
        let col = g.mixc(dark, light, g.ss(wave.out("Fac"), 0.15, 0.85));
        let b = g.pbr(col, 0.3, 0.0, ins!["Coat Weight" => 0.8, "Coat Roughness" => 0.06, "Specular IOR Level" => 0.5]);
        b.set("Emission Color", col);
        b.set("Emission Strength", 0.08);
        g.output(b.out(0));
        m.setting("diffuse_color", light);
        m
    }

    pub fn m_underbody(&self) -> Mat {
        self.simple(
            "underbody",
            self.pal.mix(&[("chassis", 1.0), ("overlay", 0.15)]),
            0.85,
            0.0,
            0.2,
            ins!["Specular IOR Level" => 0.2],
        )
    }

    /// The stacks' perforated heat shields: polished metal of the `trim` tint with a staggered grid of round holes drawn from the mesh's uv, which the exterior gives in metres (u along the shield, v round it): holes SHIELD_HOLE_R in radius SHIELD_PITCH apart, every other row shifted half a pitch; through a hole the dark pipe shows.
    pub fn m_shield(&self) -> Mat {
        let p = self.pal;
        let m = self.new("shield", "DITHERED");
        let g = &self.ng(&m);
        let col = p.mix(&[("trim", 1.0), ("text", 0.6)]);
        let (u, v, _) = g.sep(g.texco("UV"));
        let su = g.mul(u, 1.0 / SHIELD_PITCH);
        let shift = g.mul(g.m("MODULO", g.m1("FLOOR", su), 2.0), 0.5);
        let fu = g.sub(g.m1("FRACT", su), 0.5);
        let fv = g.sub(g.m1("FRACT", g.add(g.mul(v, 1.0 / SHIELD_PITCH), shift)), 0.5);
        let d = g.m1("SQRT", g.add(g.mul(fu, fu), g.mul(fv, fv)));
        let r = SHIELD_HOLE_R / SHIELD_PITCH;
        let hole = g.inv(g.ss(d, r - 0.04, r + 0.04));
        let metal = g.pbr(rgba(col, 1.0), 0.07, 1.0, ins!["Specular IOR Level" => 0.6]);
        let lw = g.node("ShaderNodeLayerWeight");
        lw.set("Blend", 0.5);
        metal.set("Emission Color", rgba(col, 1.0));
        metal.set("Emission Strength", g.mad(g.m("POWER", g.inv(lw.out("Facing")), 1.6), 0.45, 0.06));
        let dark_col = p.mix(&[("chassis", 1.0), ("overlay", 0.1)]);
        let dark = g.pbr(rgba(dark_col, 1.0), 0.8, 0.3, ins!["Specular IOR Level" => 0.2]);
        self.lift(g, dark, dark_col, 0.04);
        let mix = g.node("ShaderNodeMixShader");
        mix.set(0, hole);
        mix.set(1, metal.out(0));
        mix.set(2, dark.out(0));
        g.output(mix.out(0));
        m.setting("diffuse_color", rgba(col, 1.0));
        m
    }

    pub fn m_hose_red(&self) -> Mat {
        self.simple(
            "hose_red",
            self.pal.mix(&[("hose_red", 1.0), ("base", 0.12)]),
            0.3,
            0.0,
            0.14,
            ins!["Specular IOR Level" => 0.55, "Coat Weight" => 0.4, "Coat Roughness" => 0.1],
        )
    }

    pub fn m_hose_blue(&self) -> Mat {
        self.simple(
            "hose_blue",
            self.pal.mix(&[("hose_blue", 1.0), ("base", 0.12)]),
            0.3,
            0.0,
            0.14,
            ins!["Specular IOR Level" => 0.55, "Coat Weight" => 0.4, "Coat Roughness" => 0.1],
        )
    }
}

/// `<name>_mural_<side>`: the van's wall finish (`skin`) with an image over a panel, as a viewer in front of that face (`left`,
/// `right`, `back`) sees it; where the image is transparent or does not reach, the finish shows. `panel`: its sides [u0, u1] along
/// the wall and [v0, v1] in height, by the object's position; `aspect`: the image's width by its height; `fit`: `cover` (cropped),
/// `contain` (all of it) or `fill` (stretched).
pub fn mural(name: &str, side: &str, image: &str, aspect: f64, [u0, u1, v0, v1]: [f64; 4], fit: &str, skin: [f64; 3]) -> Mat {
    let m = new_material(&format!("{name}_mural_{side}"), false);
    m.setting("surface_render_method", "DITHERED");
    let g = &Ng::new(&m, None);
    let (x, y, z) = g.sep(g.texco("Object"));
    let (w, h) = (u1 - u0, v1 - v0);
    let u = match side {
        "back" => g.sub(u1, x),
        "left" => g.sub(y, u0),
        _ => g.sub(u1, y),
    };
    let u = g.mul(u, 1.0 / w);
    let v = g.mul(g.sub(z, v0), 1.0 / h);
    let r = w / h / aspect;
    let (su, sv) = match fit {
        "fill" => (1.0, 1.0),
        "cover" if r > 1.0 => (1.0, 1.0 / r),
        "contain" if r <= 1.0 => (1.0, 1.0 / r),
        _ => (r, 1.0),
    };
    let xyz = g.node("ShaderNodeCombineXYZ");
    xyz.set(0, g.mad(g.sub(u, 0.5), su, 0.5));
    xyz.set(1, g.mad(g.sub(v, 0.5), sv, 0.5));
    let tex = g.node("ShaderNodeTexImage").image(image).prop("extension", "CLIP").prop("interpolation", "Smart");
    tex.set("Vector", xyz.out(0));
    let col = g.mixc(rgba(skin, 1.0), tex.out("Color"), tex.out("Alpha"));
    let b = g.pbr(col, 0.36, 0.05, ins!["Coat Weight" => 0.5, "Coat Roughness" => 0.12, "Specular IOR Level" => 0.5]);
    b.set("Emission Color", col);
    b.set("Emission Strength", 0.08);
    g.output(b.out(0));
    m.setting("diffuse_color", rgba(skin, 1.0));
    m
}
