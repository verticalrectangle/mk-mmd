//! The `highway` set's materials: asphalt, paint, plain surfaces, lamps and their glows, tunnels, signs, billboards. Each takes
//! the lamps' light baked on its vertices (`spill`) and is lost in the haze.
use mk_base::np::py_round;
use mk_base::palette::Palette;
use mk_base::pyjson::float;

use crate::graph::{Driver, In, Node, Tree};
use crate::kit::Cols;
use crate::material::Mat;
use crate::nb::{PBR, Pbr};
use crate::nightkit::{glow_gauss_material, glow_solid_material, haze, new_material, rgb, spill};

/// The haze's distance inside a tunnel (m).
const TUNNEL_HAZE: f64 = 140.0;

/// How bright a lamp's lens is, the glows about it, its core.
#[derive(Clone, Copy, Debug)]
pub struct Glows {
    pub lens: f64,
    pub halo: f64,
    pub haze: f64,
    pub core: f64,
    pub soft: f64,
}

pub struct Paints {
    pub name: String,
    /// The parts' colours.
    pub colours: Cols<3>,
    pub haze_rgb: [f64; 3],
    pub tunnel_rgb: [f64; 3],
    pub haze_distance: f64,
    pub haze_cap: f64,
    /// The light every surface has.
    pub floor: f64,
    pub gloss: f64,
    pub wet: f64,
    pub lamp: Glows,
    /// A tunnel's strip light and the light its walls have.
    pub tunnel_light: f64,
    pub tunnel_floor: f64,
}

/// What a sign's or a billboard's material is called after its size.
pub fn sign_key(w: f64, h: f64) -> String {
    format!("sign_{w:.2}x{h:.2}")
}
pub fn billboard_key(w: f64, h: f64) -> String {
    format!("billboard_{w:.2}x{h:.2}")
}

/// A red obstruction light: on 0.4 s of every 1.5 s, by a driver on the frame.
pub fn blinking(name: &str, palette: &Palette, strength: f64, phase: f64, fps: f64, frame: f64) -> Mat {
    let m = new_material(name, false);
    let (phase, period, on) = (py_round(phase * fps, 2), py_round(1.5 * fps, 2), py_round(0.4 * fps, 2));
    let (high, low) = (py_round(strength, 3), py_round(strength * 0.06, 3));
    // what the driver says on the frame the part is made on
    let now = if (frame + phase) % period < on { high } else { low };
    let light = m.emission(rgb(palette, "love", 1.0), now);
    m.output(light);
    let [phase, period, on, high, low] = [phase, period, on, high, low].map(float);
    m.drive(Driver {
        path: format!("nodes[\"{}\"].inputs[1].default_value", light.name()),
        index: 0,
        expression: format!("{high} if fmod(frame + {phase}, {period}) < {on} else {low}"),
        vars: Vec::new(),
    });
    m
}

impl Paints {
    fn of(&self, key: &str) -> String {
        format!("{}_{key}", self.name)
    }

    fn col(&self, key: &str, k: f64) -> [f64; 3] {
        self.colours[key].map(|x| x * k)
    }

    /// Every material a highway may need, by the name its parts call it.
    pub fn all(&self) -> Vec<(&'static str, Mat)> {
        let (lamp, amber, w) = (self.lamp, self.col("lamp", 1.0), self.wet);
        vec![
            ("asphalt", self.tracks("asphalt", true, 0.5, w)),
            ("shoulder", self.tracks("shoulder", false, 0.62, w * 0.8)),
            ("median", self.solid_of("median", "concrete", 0.85, 0.0, 0.65, 0.25, 0.4)),
            ("white", self.paint("paint", "paint", 0.62)),
            ("yellow", self.paint("paint_yellow", "yellow", 0.55)),
            ("ground", self.solid("ground", 0.95, 0.0, 0.85, 0.45, 1.6)),
            ("steel", self.solid("steel", 0.42, 0.7, 0.7, 0.0, 0.4)),
            ("concrete", self.solid("concrete", 0.85, 0.0, 0.7, 0.2, 0.4)),
            ("lens", self.emit("lens", "lamp", lamp.lens)),
            ("reflect_r", self.emit("reflect_r", "reflect_right", 2.2)),
            ("reflect_l", self.emit("reflect_l", "reflect_left", 2.2)),
            ("halo", glow_gauss_material(&self.of("halo"), amber, lamp.halo, 0.30)),
            ("haze", glow_gauss_material(&self.of("hazeglow"), amber, lamp.haze, 0.45)),
            ("core", self.emit("core", "lamp", lamp.core)),
            ("soft", glow_solid_material(&self.of("soft"), amber, lamp.soft, 0.5)),
            ("lamp_small", self.emit("lamp_small", "lamp", 9.0)),
            ("neon", self.emit("neon", "billboard_edge", 1.3)),
            ("neon_gold", self.emit("neon_gold", "portal_ring", 2.0)),
            ("tunnel_light", self.emit("tunnel_light", "lamp", self.tunnel_light)),
            ("tunnel", self.tunnel_material()),
            ("tree", self.solid("tree", 0.9, 0.0, 1.0, 0.25, 1.2)),
            ("trunk", self.solid("trunk", 0.9, 0.0, 1.0, 0.0, 0.8)),
        ]
    }

    /// Haze toward the horizon's colour outside, toward a warm dark inside tunnels (the vertex attribute `tun`).
    fn fog<'n>(&self, nb: &'n Tree, shader: Node) -> Node<'n> {
        let tun = nb.attr_of("tun", "Fac", "GEOMETRY");
        let colour = nb.mixc(tun, self.haze_rgb, self.tunnel_rgb);
        let distance = nb.mixf(tun, self.haze_distance, TUNNEL_HAZE);
        haze(nb, shader, colour, distance, self.haze_cap, 1.0)
    }

    /// Asphalt: a dark mix with grain, wet patches and (`tracks`) polished wheel tracks.
    fn tracks(&self, key: &str, tracks: bool, rough: f64, wet: f64) -> Mat {
        let m = new_material(&self.of(key), false);
        let nb: &Tree = &m;
        let pos = nb.geometry("Position");
        let grain = nb.noise(pos, 0.45, 4.0, 0.6);
        let patch = nb.noise(pos, 0.06, 3.0, 0.55);
        let puddle = nb.smooth(0.52, 0.72, patch);
        let albedo = nb.mixc(nb.remap(grain, 0.30, 0.70, 0.0, 1.0, true), self.col("asphalt", 1.0), self.col("asphalt_hi", 1.0));
        let mut wetness = nb.math("MULTIPLY", puddle, 0.55 * wet + 0.2);
        if tracks {
            let u = nb.sep(nb.texcoord("UV")).0;
            let d = nb.math("SUBTRACT", nb.math1("ABSOLUTE", u), 0.85);
            let track = nb.math1("EXPONENT", nb.math("MULTIPLY", nb.math("MULTIPLY", d, d), -1.0 / (0.36 * 0.36)));
            wetness = nb.math("ADD", wetness, nb.math("MULTIPLY", track, 0.6 * wet));
        }
        let wetness = nb.math("MINIMUM", nb.math_clamp("ADD", wetness, 0.3 * wet, ()), 1.0);
        let albedo = nb.mixc(nb.math("MULTIPLY", wetness, 0.35), albedo, self.col("asphalt", 0.55));
        let rgh = nb.mixf(wetness, rough, rough * 0.35);
        let dry = nb.math("SUBTRACT", 1.0, nb.math("MULTIPLY", nb.attr_of("tun", "Fac", "GEOMETRY"), 0.7));
        let bsdf = nb.principled(Pbr {
            base: albedo.into(), rough: rgh.into(), coat: nb.math("MULTIPLY", wetness, dry).into(),
            coat_rough: nb.mixf(wetness, 0.25, 0.10).into(), spec: 0.4.into(), coat_ior: self.gloss.into(), ..PBR
        });
        nb.output(self.fog(nb, spill(nb, Some(bsdf), albedo, "spill", 1.8, self.floor, 0.85)));
        m
    }

    fn paint(&self, key: &str, slot: &str, k: f64) -> Mat {
        let m = new_material(&self.of(key), false);
        let nb: &Tree = &m;
        let c = self.col(slot, k);
        let bsdf = nb.principled(Pbr { base: c.into(), rough: 0.55.into(), spec: 0.4.into(), ..PBR });
        nb.output(self.fog(nb, spill(nb, Some(bsdf), c, "spill", 1.6, self.floor, 0.6)));
        m
    }

    /// A plain surface: `noise`: how much lighter its patches are, `gain`: how much of the lamps' light it takes.
    fn solid(&self, key: &str, rough: f64, metal: f64, k: f64, noise: f64, gain: f64) -> Mat {
        self.solid_of(key, key, rough, metal, k, noise, gain)
    }

    /// The same in the colour of another part.
    #[expect(clippy::too_many_arguments, reason = "a surface's numbers")]
    fn solid_of(&self, key: &str, slot: &str, rough: f64, metal: f64, k: f64, noise: f64, gain: f64) -> Mat {
        let m = new_material(&self.of(key), false);
        let nb: &Tree = &m;
        let mut c = In::from(self.col(slot, k));
        if noise != 0.0 {
            let n = nb.noise(nb.geometry("Position"), 0.18, 3.0, 0.5);
            c = nb.mixc(nb.remap(n, 0.3, 0.7, 0.0, 1.0, true), c, self.col(slot, k * (1.0 + noise))).into();
        }
        let bsdf = nb.principled(Pbr { base: c, rough: rough.into(), metal: metal.into(), spec: 0.4.into(), ..PBR });
        nb.output(self.fog(nb, spill(nb, Some(bsdf), c, "spill", gain, self.floor, 0.7)));
        m
    }

    /// Light of a part's colour.
    pub fn emit(&self, key: &str, slot: &str, strength: f64) -> Mat {
        let m = new_material(&self.of(key), false);
        m.output(m.emission(self.col(slot, 1.0), strength));
        m
    }

    /// Tunnel concrete lit only by the baked strip light: panel seams every 3 m.
    fn tunnel_material(&self) -> Mat {
        let m = new_material(&self.of("tunnel"), false);
        let nb: &Tree = &m;
        let v = nb.sep(nb.texcoord("UV")).1;
        let f = nb.math1("FRACT", nb.math("DIVIDE", v, 3.0));
        let edge = nb.math("MINIMUM", f, nb.math("SUBTRACT", 1.0, f));
        let seam = nb.math("SUBTRACT", 1.0, nb.smooth(0.0, 0.03, edge));
        let c = nb.mixc(nb.math("MULTIPLY", seam, 0.7), self.col("tunnel", 0.9), self.col("tunnel", 0.3));
        let lit = spill(nb, None, c, "spill", 1.4, self.tunnel_floor, 0.7);
        nb.output(haze(nb, lit, self.tunnel_rgb, TUNNEL_HAZE, 0.9, 1.0));
        m
    }

    /// A sign's board with a border, lit from above by its own lamps (it only emits: no light, no shadow).
    pub fn sign(&self, w: f64, h: f64) -> Mat {
        let m = new_material(&self.of(&sign_key(w, h)), false);
        let nb: &Tree = &m;
        let (u, v, _) = nb.sep(nb.texcoord("UV"));
        let across = nb.math("MINIMUM", u, nb.math("SUBTRACT", w, u));
        let e = nb.math("MINIMUM", across, nb.math("MINIMUM", v, nb.math("SUBTRACT", h, v)));
        let border = nb.math("SUBTRACT", 1.0, nb.smooth(0.10, 0.14, e));
        let c = nb.mixc(border, self.col("sign", 1.0), self.col("sign_edge", 1.0));
        let lit = nb.math("ADD", 0.55, nb.math("MULTIPLY", nb.math("DIVIDE", v, h), 0.6));
        nb.output(self.fog(nb, nb.emission(nb.vmath("MULTIPLY", c, lit), 1.0)));
        m
    }

    /// A blank, dim billboard for type or pictures to go on: a soft wash falling from the lamps on top.
    pub fn billboard(&self, w: f64, h: f64) -> Mat {
        let m = new_material(&self.of(&billboard_key(w, h)), false);
        let nb: &Tree = &m;
        let c = self.col("billboard", 1.0);
        let v = nb.sep(nb.texcoord("UV")).1;
        let up = nb.math("POWER", nb.math("DIVIDE", v, h), 3.0);
        let wash = nb.math("ADD", 0.5, nb.math("MULTIPLY", up, 1.2));
        let lit = spill(nb, None, c, "spill", 1.8, 0.0, 0.5);
        nb.output(self.fog(nb, nb.add_shader(lit, nb.emission(c, wash))));
        m
    }
}
