//! Fisheye shot cameras (docs/design.md: Shots: Fisheye shots): the `fisheye` table of a `[[shot]]`, the lens that puts the
//! image circle where `fill` says for an output's picture, the camera settings that make it, and the projection between the
//! camera's axes and the picture that the checks, `mk q`'s `screen()`, the scene points of the cut effects, the pixel maps
//! and the clip stage use for a fisheye camera.
//!
//! A fisheye images the ray `theta` radians off its axis at `r` sensor millimetres from the picture's centre, along the
//! ray's own azimuth: equisolid r = 2 f sin(theta / 2) (most real fisheyes: equal solid angles cover equal areas),
//! equidistant r = f theta. The settings, probed by rendering markers at known directions, every one within half a pixel of
//! these formulas, in 1:1, 16:9 and 9:16 pictures:
//!
//! - equisolid: `FISHEYE_EQUISOLID`, `fisheye_lens` = f (mm); black past `fisheye_fov` (the field, radians)
//! - equidistant: `FISHEYE_LENS_POLYNOMIAL`, theta = -(k0 + k1 r + k2 r^2 + ...) with k1 = -1 / f (radians per mm) and the
//!   other coefficients 0; black past `fisheye_fov`
//!
//! The sensor is fitted as a perspective camera's: with fit AUTO its width spans the picture's longer side (36 mm for every
//! shot camera), HORIZONTAL its width the picture's width, VERTICAL its height the height. A panoramic camera's lens shift
//! moves the picture by shift_x of its width and shift_y of its height (a perspective camera's moves it by fractions of the
//! longer side). A panoramic camera's rays are clipped at clip_start along each ray, so a fisheye's near limit is a distance
//! from the camera, not a depth.
//!
//! Camera axes: x right, y up, looking down -z. Picture coordinates: (x, y) in 0..1 from the bottom left; pixels from the
//! top left where a function says so. Within 1e-9 of the Python.

use anyhow::{Result, bail};
use glam::{DVec2, DVec3};
use mk_base::pyjson::{Repr, g};
use mk_base::table::Table;
use serde::Serialize;
use std::f64::consts::PI;
use toml::Value;

pub const PROJECTIONS: [&str; 2] = ["equisolid", "equidistant"];
pub const FILLS: [&str; 2] = ["frame", "circle"];
pub const KEYS: [&str; 3] = ["fov", "projection", "fill"];
/// A fisheye's field in degrees (a narrower one would want a lens past 100 mm).
const FOV: [f64; 2] = [30.0, 360.0];
/// Millimetres across the picture's longer side: every shot camera's sensor (fit AUTO).
pub const SENSOR: f64 = 36.0;
/// A frame-filling lens turns black this far past the picture's corners (so no sample of a corner pixel's filter falls
/// outside its field).
const PAST: f64 = 1.01;
/// A polynomial coefficient this small is 0.
const ZERO: f64 = 1e-9;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Projection {
    Equisolid,
    Equidistant,
}

/// Where the image circle lies: round the frame, its diagonal spanning the field, or whole inside the short side.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Fill {
    Frame,
    Circle,
}

/// The `fisheye` of a shot as one output sees it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Spec {
    /// degrees across the frame's diagonal, or across the circle
    pub fov: f64,
    pub projection: Projection,
    pub fill: Fill,
}

/// The checked `fisheye` of a shot: `None` when it has none (or `fisheye = false`), the defaults filled in (180 degrees,
/// equisolid, frame). Unknown keys are the shot table's to report. `at` names the shot.
pub fn spec(value: Option<&Value>, at: &str) -> Result<Option<Spec>> {
    let t = match value {
        None | Some(Value::Boolean(false)) => return Ok(None),
        Some(Value::Table(t)) => t,
        Some(_) => bail!("{at}: fisheye is a table {{fov, projection, fill}} (or false in an aspect table)"),
    };
    let fov = match t.get("fov") {
        None => 180.0,
        Some(v) => {
            let x = v.as_float().or(v.as_integer().map(|n| n as f64));
            match x.filter(|x| (FOV[0]..=FOV[1]).contains(x)) {
                Some(x) => x,
                None => bail!(
                    "{at} fisheye: fov = {} is not degrees from {} to {} (the field across the frame's diagonal, or across \
                     the circle)",
                    v.repr(),
                    g(FOV[0]),
                    g(FOV[1])
                ),
            }
        }
    };
    let t = Table::new(t, at);
    let projection = match t.get("projection").map_or(Some("equisolid"), Value::as_str) {
        Some("equisolid") => Projection::Equisolid,
        Some("equidistant") => Projection::Equidistant,
        _ => bail!("{at} fisheye: projection = {} is none of {}", t.get("projection").repr(), PROJECTIONS.join(", ")),
    };
    let fill = match t.get("fill").map_or(Some("frame"), Value::as_str) {
        Some("frame") => Fill::Frame,
        Some("circle") => Fill::Circle,
        _ => bail!(
            "{at} fisheye: fill = {} is none of {} (frame: the image circle round the frame, its diagonal spanning fov; \
             circle: the whole circle inside the short side)",
            t.get("fill").repr(),
            FILLS.join(", ")
        ),
    };
    Ok(Some(Spec { fov, projection, fill }))
}

impl Projection {
    /// Sensor mm from the picture's centre where a lens of `f` mm images the rays `theta` radians off its axis.
    #[inline]
    pub fn radius(self, theta: f64, f: f64) -> f64 {
        match self {
            Projection::Equisolid => 2.0 * f * (theta / 2.0).sin(),
            Projection::Equidistant => f * theta,
        }
    }

    /// The ray (radians off the axis) a lens of `f` mm images `r` sensor mm from the centre; NaN past an equisolid lens's
    /// rim (r > 2 f, the ray straight behind it).
    #[inline]
    pub fn angle(self, r: f64, f: f64) -> f64 {
        match self {
            Projection::Equisolid => 2.0 * (r / (2.0 * f)).asin(),
            Projection::Equidistant => r / f,
        }
    }

    /// Sensor mm per radian a lens images a turn of the ray `theta` with, along the picture's radius (dr / dtheta) and
    /// across it (r / sin theta, f on the axis).
    fn swing(self, theta: f64, f: f64) -> [f64; 2] {
        match self {
            Projection::Equisolid => {
                let c = (theta / 2.0).cos().max(1e-12);
                [f * c, f / c]
            }
            Projection::Equidistant => [f, if theta > 1e-6 { f * theta / theta.sin().max(1e-12) } else { f }],
        }
    }
}

/// Sensor mm from the centre that `fill` puts at the edge of the field in a picture of `size` px, its sensor `sensor` mm
/// across the longer side: the half-diagonal or half the shorter side.
pub fn reach_mm([w, h]: [f64; 2], fill: Fill, sensor: f64) -> f64 {
    let per = sensor / w.max(h); // mm per px
    0.5 * per * if fill == Fill::Frame { w.hypot(h) } else { w.min(h) }
}

/// A fisheye camera's settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub projection: Projection,
    /// focal length (mm)
    pub f: f64,
    /// the picture is black past it (radians, the whole field)
    pub field: f64,
}

impl Spec {
    /// The focal length (mm) that puts the field across the frame's diagonal or its circle in a picture of `size` px.
    pub fn lens(&self, size: [f64; 2], sensor: f64) -> f64 {
        let r = reach_mm(size, self.fill, sensor);
        let half = self.fov.to_radians() / 2.0;
        match self.projection {
            Projection::Equisolid => r / (2.0 * (half / 2.0).sin()),
            Projection::Equidistant => r / half,
        }
    }

    /// The field (radians) the camera is given: the picture is black past it. A circle ends at the field; a frame-filling
    /// lens turns black [`PAST`] times the half-diagonal from the centre (at most all round, 2 pi).
    pub fn cut(&self, size: [f64; 2], sensor: f64) -> f64 {
        if self.fill == Fill::Circle {
            return self.fov.to_radians();
        }
        let f = self.lens(size, sensor);
        let r = PAST * reach_mm(size, Fill::Frame, sensor);
        match self.projection {
            Projection::Equisolid if r >= 2.0 * f => 2.0 * PI,
            Projection::Equisolid => 2.0 * self.projection.angle(r, f),
            Projection::Equidistant => (2.0 * PI).min(2.0 * r / f),
        }
    }

    /// The camera's settings for a picture of `size` px with the sensor `sensor` mm across its longer side (fit AUTO).
    pub fn settings(&self, size: [f64; 2], sensor: f64) -> Settings {
        Settings { projection: self.projection, f: self.lens(size, sensor), field: self.cut(size, sensor) }
    }
}

impl Settings {
    /// The panorama type, and the polynomial's k0..k4 for one drawn with it.
    pub fn panorama(&self) -> (&'static str, Option<[f64; 5]>) {
        match self.projection {
            Projection::Equisolid => ("FISHEYE_EQUISOLID", None),
            Projection::Equidistant => ("FISHEYE_LENS_POLYNOMIAL", Some([0.0, -1.0 / self.f, 0.0, 0.0, 0.0])),
        }
    }

    /// The settings of a panoramic camera of type `kind`: an error for one mk does not project (another panorama, or a lens
    /// polynomial `k` that is not k1 alone).
    pub fn of(kind: &str, lens: f64, field: f64, k: [f64; 5]) -> Result<Settings> {
        match kind {
            "FISHEYE_EQUISOLID" => Ok(Settings { projection: Projection::Equisolid, f: lens, field }),
            "FISHEYE_LENS_POLYNOMIAL" => {
                if k[1] >= 0.0 || [0, 2, 3, 4].iter().any(|i| k[*i].abs() > ZERO) {
                    bail!(
                        "a lens polynomial of k0..k4 = {}: mk projects k1 alone (k1 = -1 / f: an equidistant fisheye)",
                        k.repr()
                    );
                }
                Ok(Settings { projection: Projection::Equidistant, f: -1.0 / k[1], field })
            }
            _ => bail!(
                "a panoramic camera of type {kind}: mk projects perspective cameras and fisheyes (FISHEYE_EQUISOLID, or \
                 FISHEYE_LENS_POLYNOMIAL with k1 alone: equidistant)"
            ),
        }
    }
}

/// Which side of the picture the sensor is fitted to, and its length there (mm).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sensor {
    /// its width across the longer side
    Auto(f64),
    Horizontal(f64),
    /// its height up the height
    Vertical(f64),
}

/// A fisheye lens as a picture of w x h px shows it.
#[derive(Clone, Copy, Debug)]
pub struct Lens {
    pub projection: Projection,
    pub f: f64,
    pub field: f64,
    pub w: f64,
    pub h: f64,
    /// pixels per sensor mm
    pub k: f64,
    /// where the axis meets the picture (px from the left and from the BOTTOM)
    pub c: DVec2,
    /// the field's half-angle (radians)
    pub half: f64,
    /// how far from `c` the picture turns black (px)
    pub rim: f64,
}

impl Lens {
    /// `shift` is the camera's lens shift, in shares of the picture's width and height.
    pub fn new(s: &Settings, [w, h]: [f64; 2], sensor: Sensor, shift: [f64; 2]) -> Lens {
        let k = match sensor {
            Sensor::Auto(mm) => w.max(h) / mm,
            Sensor::Horizontal(mm) => w / mm,
            Sensor::Vertical(mm) => h / mm,
        };
        let half = (s.field / 2.0).min(PI);
        Lens {
            projection: s.projection,
            f: s.f,
            field: s.field,
            w,
            h,
            k,
            c: DVec2::new(w / 2.0 - shift[0] * w, h / 2.0 - shift[1] * h),
            half,
            rim: s.projection.radius(half, s.f) * k,
        }
    }

    /// The lens a shot's checked `fisheye` makes for a picture of `size` px.
    pub fn of(fe: &Spec, size: [f64; 2], sensor: f64) -> Lens {
        Lens::new(&fe.settings(size, sensor), size, Sensor::Auto(sensor), [0.0; 2])
    }

    /// A point's angle off the axis.
    fn theta(p: DVec3) -> f64 {
        p.x.hypot(p.y).atan2(-p.z)
    }

    /// A point's place in the picture ((x, y) in 0..1 from the bottom left) and its distance from the camera, negative where
    /// the lens images nothing of it (past its field, or at the camera itself).
    pub fn project(&self, p: DVec3) -> (DVec2, f64) {
        let rho = p.x.hypot(p.y);
        let theta = Lens::theta(p);
        let u = if rho > 0.0 { p.truncate() / rho } else { DVec2::ZERO };
        let at = self.c + self.projection.radius(theta, self.f) * self.k * u;
        let dist = p.length();
        let seen = theta <= self.half + 1e-12 && dist > 0.0;
        (at / DVec2::new(self.w, self.h), if seen { dist } else { -dist })
    }

    /// A point's pixel coordinates from the TOP left (pixel (x, y) covers [x, x + 1) x [y, y + 1)) and the signed distance of
    /// [`Lens::project`].
    pub fn pixels(&self, p: DVec3) -> (DVec2, f64) {
        let (uv, d) = self.project(p);
        (DVec2::new(uv.x * self.w, (1.0 - uv.y) * self.h), d)
    }

    /// The centre of a pixel (from the top left) from where the axis meets the picture (px, up +).
    fn from_axis(&self, px: DVec2) -> DVec2 {
        DVec2::new(px.x + 0.5, self.h - (px.y + 0.5)) - self.c
    }

    /// The unit direction of the ray through the centre of a pixel (from the top left), zero where the picture is black (past
    /// the field).
    pub fn ray(&self, px: DVec2) -> DVec3 {
        let q = self.from_axis(px);
        let r = q.x.hypot(q.y);
        let theta = self.projection.angle(r / self.k, self.f);
        if !(theta.is_finite() && theta <= self.half) {
            return DVec3::ZERO;
        }
        let (s, c) = theta.sin_cos();
        (if r > 0.0 { q / r * s } else { DVec2::ZERO }).extend(-c)
    }

    /// Pixels a metre spans at distance `dist` on the ray `theta` off the axis, across the line of sight: the side of the
    /// square a small patch facing the camera there covers, as a share of its own side (a fisheye stretches along the
    /// picture's radius and across it by different amounts; an equisolid lens keeps areas, so it is k f / dist).
    pub fn px_per_m(&self, theta: f64, dist: f64) -> f64 {
        let [along, across] = self.projection.swing(theta, self.f);
        self.k * (along * across).sqrt() / dist
    }

    /// Picture heights a metre spans at a point: what turns a size in metres into a size in the picture there.
    pub fn scale(&self, p: DVec3) -> f64 {
        self.px_per_m(Lens::theta(p), p.length()) / self.h
    }

    /// Metres a pixel (from the top left) spans at distance `dist` (m along its ray).
    pub fn m_per_px(&self, dist: f64, px: DVec2) -> f64 {
        let q = self.from_axis(px);
        let theta = self.projection.angle(q.x.hypot(q.y) / self.k, self.f);
        1.0 / self.px_per_m(if theta.is_finite() { theta } else { PI }, dist)
    }

    /// The largest angle off the axis (radians) the picture shows: its farthest corner's, or the field's edge where that is
    /// nearer.
    pub fn reach(&self) -> f64 {
        let far = [(0.0, 0.0), (0.0, self.h), (self.w, 0.0), (self.w, self.h)]
            .map(|(x, y)| (x - self.c.x).hypot(y - self.c.y))
            .into_iter()
            .fold(0.0, f64::max);
        let theta = self.projection.angle(far / self.k, self.f);
        (if theta.is_finite() { theta } else { PI }).min(self.half)
    }

    /// How far a point at `uv` (from [`Lens::project`]) lies inside what the picture shows, as a share of the frame: the least
    /// of the frame's margins and, where the image circle is nearer, the circle's (its radius less the point's, over the
    /// picture's shorter side); negative outside.
    pub fn margin(&self, uv: DVec2) -> f64 {
        let frame = uv.x.min(1.0 - uv.x).min(uv.y).min(1.0 - uv.y);
        let r = (uv.x * self.w - self.c.x).hypot(uv.y * self.h - self.c.y);
        frame.min((self.rim - r) / self.w.min(self.h))
    }
}
