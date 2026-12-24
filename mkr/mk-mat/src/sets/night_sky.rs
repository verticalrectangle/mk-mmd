//! The world of the `night_sky` set: its options, and the sky as a node tree. In this order: a gradient (dark dome, thin haze
//! band on the horizon), a city's glow, thin lit clouds, stars, the moon with its halo.
use std::f64::consts::{LN_2, PI};

use anyhow::{Result, bail};
use glam::DVec3;
use mk_base::np;
use mk_base::palette::{self, Palette};
use mk_base::pyjson::{self, Repr, float};
use mk_base::rng::Rng;
use mk_base::table::{Table, number};
use toml::Value;

use super::opts as util;
use crate::graph::{In, Out, Tree};
use crate::ins;
use crate::kit::value_driver;
use crate::material::World;
use crate::nightkit::{haze_hex, hexof};

/// How far out the card's look points lie (m): far enough to be a direction.
pub const FAR: f64 = 1.0e5;
const SPHERE_SQDEG: f64 = 41252.96;
/// The elevation where the dome has lifted half-way from the zenith's colour to its low one.
const DOME_HALF: f64 = 18.0;
/// Degrees over which the city's glow rises out of the horizon's haze.
const LIFT: f64 = 2.5;
/// Radiance of the glow's colours at strength 1 (the haze itself is about 0.13).
const GLOW_RIM: f64 = 0.19;
const GLOW_CORE: f64 = 0.27;
/// The faintest peak that still counts as a visible star, and the brightest star's.
const STAR_FLOOR: f64 = 0.04;
const STAR_PEAK: f64 = 1.8;
/// Brightness = u ^ gamma for u uniform: many dim stars, a few bright.
const STAR_GAMMA: f64 = 2.5;
/// A star's size (degrees) and brightness as the light probe (reflections) sees it.
const PROBE_STAR: f64 = 0.12;
const PROBE_GAIN: f64 = 0.4;
/// The clouds are a flat plane: coordinates = xy / (z + this).
const CLOUD_PLANE_Z: f64 = 0.18;
/// Full width at half maximum of a gaussian in sigmas.
const FWHM: f64 = 2.3548;

const TOP: [&str; 9] = ["zenith", "dome", "horizon", "band", "stars", "moon", "glow", "clouds", "eevee"];

// ---------------------------------------------------------------------------------------------------- directions

/// The unit vector of a world direction.
pub fn direction(az: f64, el: f64) -> DVec3 {
    let (a, e) = (az.to_radians(), el.to_radians());
    DVec3::new(e.cos() * a.cos(), e.cos() * a.sin(), e.sin())
}

/// Two unit vectors perpendicular to `m`: a level one (to its left seen from the origin) and one pointing up.
fn tangent_frame(m: DVec3) -> [DVec3; 2] {
    let e = DVec3::Z.cross(m);
    let e = if e.length() < 1e-6 { DVec3::X } else { e / e.length() };
    [e, m.cross(e)]
}

/// A world vector in the frame of a root turned by `yaw` about Z.
pub fn to_root(v: DVec3, yaw: f64) -> DVec3 {
    let (s, c) = yaw.sin_cos();
    DVec3::new(c * v.x + s * v.y, -s * v.x + c * v.y, v.z)
}

// ---------------------------------------------------------------------------------------------------- options

struct Stars {
    density: f64,
    size: f64,
    brightness: f64,
    fade: [f64; 2],
    color: String,
    seed: i64,
}
pub struct Moon {
    pub dir: DVec3,
    pub size: f64,
    pub color: String,
    pub strength: f64,
    pub halo: f64,
    pub light: f64,
    pub shadow: bool,
    pub seed: f64,
}
pub struct Glow {
    pub az: f64,
    pub width: f64,
    pub height: f64,
    pub core: String,
    pub rim: String,
    pub strength: f64,
    pub haze: f64,
}
struct Clouds {
    cover: f64,
    softness: f64,
    opacity: f64,
    drift: f64,
    wind: f64,
    seed: f64,
}
pub struct Eevee {
    pub raytracing: bool,
    pub trace_scale: i64,
    pub quality: f64,
    pub probe: i64,
}
pub struct Config {
    zenith: String,
    dome: String,
    horizon: String,
    band: f64,
    stars: Option<Stars>,
    pub moon: Option<Moon>,
    pub glow: Option<Glow>,
    clouds: Option<Clouds>,
    pub eevee: Option<Eevee>,
}

/// A number of `t` in its range; `name`: how the message calls it.
fn within(t: &Table, name: &str, key: &str, default: f64, lo: f64, hi: f64) -> Result<f64> {
    let Some(v) = t.get(key) else { return Ok(default) };
    let x = number(v, format!("night_sky: {name}"))?;
    if !(lo..=hi).contains(&x) {
        bail!("night_sky: {name} must be in [{}, {}], not {}", float(lo), float(hi), v.repr());
    }
    Ok(x)
}

/// A table of the set, `None` when it is switched off; its unknown keys are errors.
fn part<'a>(spec: &Table<'a>, key: &str, known: &[&str]) -> Result<Option<Table<'a>>> {
    match spec.get(key) {
        Some(Value::Boolean(false)) => return Ok(None),
        None | Some(Value::Boolean(true) | Value::Table(_)) => {}
        Some(v) => bail!("night_sky: {key} must be a table or false, not {}", v.repr()),
    }
    let t = util::table(spec, key);
    if let Some(bad) = util::unknown(&t, |k| known.contains(&k)) {
        bail!("night_sky: unknown keys {bad} in {key} (have {})", pyjson::sorted(known));
    }
    Ok(Some(t))
}

/// The options with every default filled in and checked.
pub fn parse(spec: &Table, p: &Palette) -> Result<Config> {
    if let Some(bad) = util::unknown(spec, |k| util::set_key(k, &TOP)) {
        bail!("night_sky: unknown keys {bad} (have {})", pyjson::sorted(TOP));
    }
    let text = |t: &Table, key: &str, default: &str| t.str_opt(key).map(|s| s.unwrap_or(default).to_owned());
    let stars = part(spec, "stars", &["density", "size", "brightness", "fade", "color", "seed"])?.map(|t| {
        let fade = t.vec("fade", [3.0, 18.0]).ok().filter(|f| f[0] < f[1]);
        let Some(fade) = fade else {
            bail!("night_sky: stars.fade must be [gone, full] elevations (deg), not {}", t.get("fade").map_or(String::new(), Repr::repr));
        };
        Ok(Stars {
            density: within(&t, "stars.density", "density", 4.0, 0.01, 1000.0)?,
            size: within(&t, "stars.size", "size", 0.07, 0.005, 2.0)?,
            brightness: within(&t, "stars.brightness", "brightness", 1.0, 0.0, 100.0)?,
            fade, color: text(&t, "color", "text")?, seed: t.int("seed", 1)?,
        })
    }).transpose()?;
    let moon = part(spec, "moon", &["az", "el", "size", "color", "strength", "halo", "light", "shadow", "seed"])?.map(|t| {
        anyhow::Ok(Moon {
            dir: direction(t.f64("az", -74.0)?, t.f64("el", 13.0)?),
            size: within(&t, "moon.size", "size", 4.0, 0.1, 60.0)?, color: text(&t, "color", "text")?,
            strength: within(&t, "moon.strength", "strength", 3.0, 0.0, 1000.0)?,
            halo: within(&t, "moon.halo", "halo", 1.0, 0.0, 100.0)?,
            light: within(&t, "moon.light", "light", 0.3, 0.0, 1000.0)?,
            shadow: t.bool("shadow", true)?, seed: t.f64("seed", 1.0)?,
        })
    }).transpose()?;
    let glow = part(spec, "glow", &["az", "width", "height", "core", "rim", "strength", "haze"])?.map(|t| {
        anyhow::Ok(Glow {
            az: t.f64("az", -90.0)?, width: within(&t, "glow.width", "width", 60.0, 1.0, 360.0)?,
            height: within(&t, "glow.height", "height", 2.8, 0.5, 45.0)?, core: text(&t, "core", "gold")?,
            rim: text(&t, "rim", "rose")?, strength: within(&t, "glow.strength", "strength", 1.0, 0.0, 100.0)?,
            haze: within(&t, "glow.haze", "haze", 0.1, 0.0, 100.0)?,
        })
    }).transpose()?;
    let clouds = part(spec, "clouds", &["cover", "softness", "opacity", "drift", "wind", "seed"])?.map(|t| {
        anyhow::Ok(Clouds {
            cover: within(&t, "clouds.cover", "cover", 0.4, 0.0, 1.0)?,
            softness: within(&t, "clouds.softness", "softness", 0.5, 0.0, 1.0)?,
            opacity: within(&t, "clouds.opacity", "opacity", 0.35, 0.0, 1.0)?,
            drift: within(&t, "clouds.drift", "drift", 0.3, -90.0, 90.0)?,
            wind: t.f64("wind", 20.0)?, seed: t.f64("seed", 1.0)?,
        })
    }).transpose()?;
    let eevee = part(spec, "eevee", &["raytracing", "trace_scale", "quality", "probe"])?.map(|t| {
        let quality = within(&t, "eevee.quality", "quality", 0.5, 0.0, 1.0)?;
        let of = |key: &str, default: i64, choices: &[i64], want: &str| match t.get(key) {
            None => Ok(default),
            Some(v) => match t.int(key, default) {
                Ok(n) if choices.contains(&n) => Ok(n),
                _ => bail!("night_sky: eevee.{key} must be {want}, not {}", v.repr()),
            },
        };
        anyhow::Ok(Eevee {
            raytracing: t.get("raytracing").is_none_or(mk_base::table::truthy),
            trace_scale: of("trace_scale", 1, &[1, 2, 4, 8, 16], "1, 2, 4, 8 or 16")?,
            quality,
            probe: of("probe", 2048, &[128, 256, 512, 1024, 2048, 4096], "128 .. 4096 (powers of two)")?,
        })
    }).transpose()?;
    let horizon = spec.str_opt("horizon")?.filter(|s| !s.is_empty()).map_or_else(|| haze_hex(p), str::to_owned);
    let c = Config {
        zenith: text(spec, "zenith", "base")?, dome: text(spec, "dome", "surface")?, horizon,
        band: within(spec, "band", "band", 4.0, 0.5, 60.0)?, stars, moon, glow, clouds, eevee,
    };
    // every colour is read once here, so the shader's makers need not fail
    let mut named = vec![&c.zenith, &c.dome, &c.horizon];
    named.extend(c.stars.iter().map(|s| &s.color));
    named.extend(c.moon.iter().map(|m| &m.color));
    named.extend(c.glow.iter().flat_map(|g| [&g.core, &g.rim]));
    named.into_iter().try_for_each(|n| hexof(p, n).map(drop))?;
    Ok(c)
}

/// Cells per radian of the star field that give about `density` stars per 100 square degrees with a peak above
/// [`STAR_FLOOR`]. A star is the nearest point of a 3D cell grid seen through a gaussian of its 3D distance, so it shows
/// when it lies within a few sigma of the unit sphere: N = 8 pi sigma S^3 E[k sqrt(2 ln(peak b / floor))] over the whole
/// sphere, with the star's size factor k and brightness b.
pub fn star_scale(density: f64, size: f64, brightness: f64) -> f64 {
    const N: usize = 4000;
    let sigma = size.to_radians() / FWHM;
    let reach: Vec<f64> = (0..N).map(|i| {
        let b = ((i as f64 + 0.5) / N as f64).powf(STAR_GAMMA);
        let seen = 2.0 * ((STAR_PEAK * brightness * b).max(1e-12) / STAR_FLOOR).ln();
        (0.85 + 0.7 * b) * seen.max(0.0).sqrt()
    }).collect();
    let total = density * SPHERE_SQDEG / 100.0;
    (total / (8.0 * PI * sigma * np::mean(&reach))).powf(1.0 / 3.0)
}

// ---------------------------------------------------------------------------------------------------- the world shader

/// The world's nodes being made: the view direction and its parts, `zc` its height kept at 0 and up.
struct Sky<'a> {
    nb: &'a Tree,
    p: &'a Palette,
    d: Out,
    x: Out,
    y: Out,
    z: Out,
    zc: Out,
}

/// The sky in the moon's frame: the distance from its centre and two coordinates in moon radii, and 1 on its side.
#[derive(Clone, Copy)]
pub struct MoonFrame {
    a: Out,
    b: Out,
    rho: Out,
    near: Out,
}

impl Sky<'_> {
    fn mul(&self, a: impl Into<In>, b: impl Into<In>) -> Out {
        self.nb.math("MULTIPLY", a, b)
    }
    fn add(&self, a: impl Into<In>, b: impl Into<In>) -> Out {
        self.nb.math("ADD", a, b)
    }
    fn sub(&self, a: impl Into<In>, b: impl Into<In>) -> Out {
        self.nb.math("SUBTRACT", a, b)
    }
    fn div(&self, a: impl Into<In>, b: impl Into<In>) -> Out {
        self.nb.math("DIVIDE", a, b)
    }
    fn sq(&self, a: Out) -> Out {
        self.mul(a, a)
    }
    /// exp(-a)
    fn expneg(&self, a: Out) -> Out {
        self.nb.math1("EXPONENT", self.mul(a, -1.0))
    }
    /// exp(-(a / w)^2)
    fn gauss(&self, a: Out, w: f64) -> Out {
        self.expneg(self.sq(self.div(a, w)))
    }
    fn scale(&self, colour: impl Into<In>, f: impl Into<In>) -> Out {
        self.nb.vscale(colour, f)
    }
    fn plus(&self, a: impl Into<In>, b: impl Into<In>) -> Out {
        self.nb.vmath("ADD", a, b)
    }
    fn rgb(&self, c: &str, k: f64) -> [f64; 3] {
        crate::nightkit::rgb(self.p, c, k)
    }
    /// A colour of the set pulled toward a slot, times `k`.
    fn toward(&self, c: &str, slot: &str, t: f64, k: f64) -> [f64; 3] {
        self.rgb(&toward(self.p, c, slot, t).expect("a checked colour"), k)
    }

    /// The zenith's colour lifting toward the dome's lower down, and a thin band of the horizon's on and below the horizon,
    /// blended in gamma space like the palette's own mixes.
    fn gradient(&self, c: &Config) -> Out {
        let z_band = c.band.to_radians().sin() / LN_2.powf(0.5);
        let z_dome = DOME_HALF.to_radians().sin() / LN_2.powf(1.0 / 1.5);
        let band = self.gauss(self.zc, z_band);
        let dome = self.expneg(self.nb.math("POWER", self.div(self.zc, z_dome), 1.5));
        let [lo, mid, hi] = [&c.zenith, &c.dome, &c.horizon].map(|s| self.rgb(s, 1.0).map(|v| v.powf(1.0 / 2.2)));
        let mixed = self.nb.mixc(band, self.nb.mixc(dome, lo, mid), hi);
        self.nb.with("ShaderNodeGamma", ins![0 => mixed, 1 => 2.2]).out(0)
    }

    /// The city's glow: a blob just above the horizon blends the sky toward the rim's colour and, at its heart, the core's,
    /// at about the haze's brightness; plus a faint lift of the low sky all round.
    fn glow(&self, sky: Out, g: &Glow) -> Out {
        let nb = self.nb;
        let (sin, cos) = g.az.to_radians().sin_cos();
        let height = g.height.to_radians().sin();
        let level = nb.math1("SQRT", nb.math("MAXIMUM", self.add(self.sq(self.x), self.sq(self.y)), 1e-6));
        let cos_d = self.div(self.add(self.mul(self.x, cos), self.mul(self.y, sin)), level);
        let sin_d = self.div(self.sub(self.mul(self.y, cos), self.mul(self.x, sin)), level);
        let off = self.mul(nb.math("ARCTAN2", sin_d, cos_d), 2.0 / g.width.to_radians());
        let across = self.expneg(self.mul(self.sq(off), LN_2));
        let rise = nb.smooth(0.0, LIFT.to_radians().sin(), self.zc);
        let up = self.expneg(self.mul(self.sq(self.div(self.zc, height)), LN_2));
        let blob = self.mul(self.mul(across, up), rise);
        let heart = nb.remap(blob, 0.45, 1.25, 0.0, 1.0, true);
        let target = nb.mixc(heart, self.rgb(&g.rim, GLOW_RIM * g.strength), self.rgb(&g.core, GLOW_CORE * g.strength));
        let lift = self.mul(self.mul(self.gauss(self.zc, 3.2 * height), rise), g.strength * g.haze);
        self.plus(nb.mixc(blob, sky, target), self.scale(self.rgb(&g.rim, GLOW_RIM), lift))
    }

    fn moon_frame(&self, m: &Moon) -> MoonFrame {
        let nb = self.nb;
        let [e1, e2] = tangent_frame(m.dir);
        let [a, b, along] = [e1, e2, m.dir].map(|v| nb.vdot(self.d, v.to_array()));
        let r = (m.size.to_radians() / 2.0).sin();
        let rho = self.div(nb.math1("SQRT", self.add(self.sq(a), self.sq(b))), r);
        let near = nb.math("GREATER_THAN", along, 0.3);
        MoonFrame { a: self.div(a, r), b: self.div(b, r), rho, near }
    }

    /// (the disc's mask, its light, the halo's): a soft-edged disc with a darker limb and soft maria, and a halo.
    fn moon(&self, m: &Moon, f: MoonFrame) -> (Out, Out, Out) {
        let nb = self.nb;
        let warm = self.toward(&m.color, "gold", 0.10, 1.0);
        let maria = self.toward(&m.color, "iris", 0.5, 0.75);
        let halo_rgb = self.toward(&m.color, "iris", 0.45, 1.0);
        let inside = self.sub(1.0, nb.smooth(0.98, 1.02, f.rho));
        let rc = nb.math("MINIMUM", f.rho, 1.0);
        let limb = self.sub(1.0, self.mul(self.sub(1.0, nb.math1("SQRT", self.sub(1.0, self.sq(rc)))), 0.35));
        let at = nb.comb(f.a, f.b, 7.0 * m.seed);
        let mare = nb.smooth(0.44, 0.60, nb.noise(at, 1.3, 3.0, 0.55));
        let grain = nb.noise(at, 7.0, 2.0, 0.5);
        let refl = self.mul(self.sub(1.0, self.mul(mare, 0.30)), self.add(self.mul(grain, 0.18), 0.91));
        let disc = self.scale(nb.mixc(self.mul(mare, 0.6), warm, maria), self.mul(self.mul(refl, limb), m.strength));
        // two gaussians: a radius in moon radii, a share of the disc's radiance
        let halo = self.add(self.mul(self.gauss(f.rho, 2.4), 0.10), self.mul(self.gauss(f.rho, 7.0), 0.009));
        // the halo fades out below the horizon, where the disc is cut
        let above = nb.smooth(-0.07, 0.0, self.z);
        let halo = self.scale(halo_rgb, self.mul(self.mul(halo, self.mul(f.near, above)), m.strength * m.halo));
        let sharp = self.mul(f.near, nb.smooth(-0.002, 0.002, self.z));
        (self.mul(inside, sharp), disc, halo)
    }

    /// How far (in cloud-plane units) the clouds have slid, driven by the frame's number.
    fn drift(&self, deg_per_s: f64, fps: f64) -> Out {
        let n = self.nb.node("ShaderNodeValue").label("cloud drift");
        if deg_per_s != 0.0 {
            let per_frame = deg_per_s.to_radians() / CLOUD_PLANE_Z / fps;
            self.nb.drive(value_driver(n, format!("frame * {}", float(per_frame)), None));
        }
        n.out(0)
    }

    /// (how thick the clouds are, 0..1, the sky with them in it): a flat noise stretched along the wind and warped. Clouds
    /// are the sky's own colour brightened and, near the moon, lit by it.
    fn clouds(&self, sky: Out, c: &Clouds, moon: Option<(&Moon, MoonFrame)>, fps: f64) -> (Out, Out) {
        let nb = self.nb;
        let inv = self.div(1.0, self.add(self.zc, CLOUD_PLANE_Z));
        let (u, v) = (self.mul(self.x, inv), self.mul(self.y, inv));
        let (sin, cos) = c.wind.to_radians().sin_cos();
        let along = self.sub(self.add(self.mul(u, cos), self.mul(v, sin)), self.drift(c.drift, fps));
        let across = self.add(self.mul(u, -sin), self.mul(v, cos));
        let at = nb.comb(self.mul(along, 0.7), self.mul(across, 2.2), 3.0 * c.seed);
        let n = nb.noise_with(at, 1.0, 4.0, 0.55, 0.55, "3D", "Fac");
        let c0 = 0.70 - 0.30 * c.cover;
        let dens = nb.smooth(c0, c0 + 0.04 + 0.30 * c.softness, n);
        let dens = self.mul(self.mul(dens, nb.smooth(0.03, 0.30, self.z)), c.opacity);
        let mut lit = self.plus(self.scale(sky, 1.9), self.rgb("iris", 0.015));
        if let Some((m, f)) = moon {
            let glow = self.toward(&m.color, "iris", 0.3, 1.0);
            lit = self.plus(lit, self.scale(glow, self.mul(self.mul(self.gauss(f.rho, 14.0), 0.10), f.near)));
        }
        (dens, nb.mixc(dens, sky, lit))
    }

    /// The stars' light: gaussian dots fading out toward the horizon and behind clouds. The nearest point of a 3D cell grid
    /// is a star when it lies within a few sigma of the unit sphere (`radial` off it); its profile is exp(-(rho^2 + d^2) / 2
    /// sigma^2) with rho the distance along the sky. The light probe sees a wider, dimmer glint of the same stars, which its
    /// texels can sample without crawling.
    fn stars(&self, s: &Stars, dens: Option<Out>) -> Out {
        let nb = self.nb;
        let cells = star_scale(s.density, s.size, s.brightness);
        let sigma = s.size.to_radians() / FWHM * cells;
        let mut rng = Rng::new(s.seed);
        let shift: [f64; 3] = std::array::from_fn(|_| rng.uniform(0.0, 64.0) / cells);
        let at = nb.vmath("ADD", self.d, shift);
        let vor = nb.with("ShaderNodeTexVoronoi", ins![0 => at, 2 => cells, 8 => 1.0]);
        let vor = vor.prop("feature", "F1").prop("distance", "EUCLIDEAN").prop("voronoi_dimensions", "3D");
        let radial = self.mul(self.sub(nb.vlen(nb.vmath("SUBTRACT", vor.out("Position"), shift)), 1.0), cells);
        let along = nb.math("MAXIMUM", self.sub(self.sq(vor.out("Distance")), self.sq(radial)), 0.0);
        let (r, g, _) = nb.sep(vor.out("Color"));
        let b = nb.math("POWER", r, STAR_GAMMA);
        let sg = self.mul(nb.math3("MULTIPLY_ADD", b, 0.7, 0.85), sigma);
        let cam = nb.node("ShaderNodeLightPath").out("Is Camera Ray");
        let wide = nb.mixf(cam, PROBE_STAR.to_radians() / FWHM * cells, sg);
        let gain = self.mul(self.mul(b, STAR_PEAK * s.brightness), nb.mixf(cam, PROBE_GAIN, 1.0));
        let off = self.div(self.sq(radial), self.mul(self.sq(sg), 2.0));
        let amp = self.mul(self.expneg(self.add(off, self.div(along, self.mul(self.sq(wide), 2.0)))), gain);
        // most in their colour, a few lean gold or foam
        let few = nb.math("LESS_THAN", g, 0.11);
        let gold = nb.mixc(nb.math("LESS_THAN", g, 0.20), self.rgb(&s.color, 1.0), self.toward(&s.color, "gold", 0.5, 1.0));
        let tint = nb.mixc(few, gold, self.toward(&s.color, "foam", 0.5, 1.0));
        let [gone, full] = s.fade.map(|v| v.to_radians().sin());
        let mut fade = nb.smooth(gone, full, self.z);
        if let Some(dens) = dens {
            fade = self.mul(fade, nb.math("MAXIMUM", self.sub(1.0, self.mul(dens, 1.6)), 0.0));
        }
        self.scale(tint, self.mul(amp, fade))
    }
}

pub fn toward(p: &Palette, c: &str, slot: &str, t: f64) -> Result<String> {
    palette::mix(&hexof(p, c)?, palette::resolve(slot, p)?, t)
}

/// The world: `Generated` in it is the unit view direction.
pub fn build(name: &str, c: &Config, p: &Palette, fps: f64) -> World {
    let w = World::new(name);
    let nb: &Tree = &w;
    let d = nb.texcoord("Generated");
    let (x, y, z) = nb.sep(d);
    let s = Sky { nb, p, d, x, y, z, zc: nb.math("MAXIMUM", z, 0.0) };
    let mut col = s.gradient(c);
    if let Some(g) = &c.glow {
        col = s.glow(col, g);
    }
    let moon = c.moon.as_ref().map(|m| (m, s.moon_frame(m)));
    let mut dens = None;
    if let Some(cl) = &c.clouds {
        let (thick, sky) = s.clouds(col, cl, moon, fps);
        (dens, col) = (Some(thick), sky);
    }
    if let Some(st) = &c.stars {
        col = s.plus(col, s.stars(st, dens));
    }
    if let Some((m, f)) = moon {
        let (mut mask, disc, halo) = s.moon(m, f);
        if let Some(dens) = dens {
            mask = s.mul(mask, s.sub(1.0, s.mul(dens, 0.6)));
        }
        col = nb.mixc(mask, s.plus(col, halo), disc);
    }
    let bg = nb.with("ShaderNodeBackground", ins![0 => col, 1 => 1.0]);
    nb.node("ShaderNodeOutputWorld").set(0, bg.out(0));
    w
}
