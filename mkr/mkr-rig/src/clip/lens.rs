//! What the search needs of a fisheye camera (`mkmmd.core.fisheye`): the lens a Blender camera's fields make
//! (`params`, `from_blender`, `Lens`) and the widest angle off its axis a picture shows (`Lens.reach`).

use super::Fit;
use std::f64::consts::PI;

/// A coefficient of a lens polynomial this small is 0.
pub const ZERO: f64 = 1e-9;

/// How a fisheye images the ray `theta` radians off its axis at `r` sensor mm from the picture's centre: equisolid
/// r = 2 f sin(theta / 2), equidistant r = f theta.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    Equisolid,
    Equidistant,
}

impl Projection {
    /// The ray (radians off the axis) a lens of `f` mm images `r` sensor mm from the centre (NaN past an equisolid
    /// lens's rim).
    pub fn angle(self, r: f64, f: f64) -> f64 {
        match self {
            Projection::Equisolid => 2.0 * (r / (2.0 * f)).asin(),
            Projection::Equidistant => r / f,
        }
    }
}

/// A fisheye lens as a picture of `w` x `h` px shows it (`mkmmd.core.fisheye.Lens`): `f` (mm), `field` (radians:
/// Blender's fisheye_fov), `k` pixels per sensor mm, (cx, cy) where the axis meets the picture (px from the left and
/// from the bottom), `half` the field's half-angle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fisheye {
    pub projection: Projection,
    pub f: f64,
    pub field: f64,
    pub w: f64,
    pub h: f64,
    pub k: f64,
    pub cx: f64,
    pub cy: f64,
    pub half: f64,
}

/// A panoramic camera's `panorama_type`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Panorama {
    Equirectangular,
    EquiangularCubemapFace,
    Mirrorball,
    FisheyeEquidistant,
    FisheyeEquisolid,
    FisheyeLensPolynomial,
    CentralCylindrical,
}

impl Panorama {
    const NAMES: [(&'static str, Panorama); 7] = [
        ("EQUIRECTANGULAR", Panorama::Equirectangular),
        ("EQUIANGULAR_CUBEMAP_FACE", Panorama::EquiangularCubemapFace),
        ("MIRRORBALL", Panorama::Mirrorball),
        ("FISHEYE_EQUIDISTANT", Panorama::FisheyeEquidistant),
        ("FISHEYE_EQUISOLID", Panorama::FisheyeEquisolid),
        ("FISHEYE_LENS_POLYNOMIAL", Panorama::FisheyeLensPolynomial),
        ("CENTRAL_CYLINDRICAL", Panorama::CentralCylindrical),
    ];

    pub fn from_blender(name: &str) -> anyhow::Result<Panorama> {
        match Self::NAMES.iter().find(|(n, _)| *n == name) {
            Some((_, p)) => Ok(*p),
            None => anyhow::bail!("clip: unknown panorama type {name:?}"),
        }
    }

    /// Blender's name of it.
    pub fn name(self) -> &'static str {
        Self::NAMES.iter().find(|(_, p)| *p == self).unwrap().0
    }
}

/// A Blender camera's fields a fisheye is read from (`mkmmd.blender.fisheye.FIELDS`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fields {
    /// `panorama_type`.
    pub panorama: Panorama,
    pub fisheye_lens: f64,
    pub fisheye_fov: f64,
    /// `fisheye_polynomial_k0` .. `k4`.
    pub polynomial: [f64; 5],
    pub sensor_width: f64,
    pub sensor_height: f64,
    pub fit: Fit,
    pub shift: [f64; 2],
}

impl Fisheye {
    /// The lens (`Lens(projection, f, field, size, sensor, fit, shift, sensor_h)`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(projection: Projection, f: f64, field: f64, size: [f64; 2], sensor: f64, fit: Fit, shift: [f64; 2], sensor_h: f64) -> Fisheye {
        let [w, h] = size;
        let k = match fit {
            Fit::Vertical => h / if sensor_h != 0.0 { sensor_h } else { sensor },
            Fit::Horizontal => w / sensor,
            Fit::Auto => w.max(h) / sensor,
        };
        let half = if PI < field / 2.0 { PI } else { field / 2.0 };
        Fisheye { projection, f, field, w, h, k, cx: w / 2.0 - shift[0] * w, cy: h / 2.0 - shift[1] * h, half }
    }

    /// The lens of a panoramic camera's fields in a picture `size` (`from_blender`), or the reason mk does not
    /// project it (`FisheyeError`'s message: another panorama, or a lens polynomial that is not k1 alone).
    pub fn from_blender(cam: &Fields, size: [f64; 2]) -> Result<Fisheye, String> {
        let (projection, f) = match cam.panorama {
            Panorama::FisheyeEquisolid => (Projection::Equisolid, cam.fisheye_lens),
            Panorama::FisheyeLensPolynomial => {
                let k = cam.polynomial;
                if k[1] >= 0.0 || [0, 2, 3, 4].iter().any(|&i| k[i].abs() > ZERO) {
                    return Err(format!("a lens polynomial of k0..k4 = {k:?}: mk projects k1 alone (k1 = -1 / f: an equidistant fisheye)"));
                }
                (Projection::Equidistant, -1.0 / k[1])
            }
            other => {
                return Err(format!(
                    "a panoramic camera of type {}: mk projects perspective cameras and fisheyes (FISHEYE_EQUISOLID, \
                     or FISHEYE_LENS_POLYNOMIAL with k1 alone: equidistant)",
                    other.name()
                ));
            }
        };
        Ok(Fisheye::new(projection, f, cam.fisheye_fov, size, cam.sensor_width, cam.fit, cam.shift, cam.sensor_height))
    }

    /// The largest angle off the axis (radians) the picture shows: its farthest corner's, or the field's edge where
    /// that is nearer.
    pub fn reach(&self) -> f64 {
        let mut r = f64::NEG_INFINITY;
        for x in [0.0, self.w] {
            for y in [0.0, self.h] {
                let d = (x - self.cx).hypot(y - self.cy);
                if d > r {
                    r = d;
                }
            }
        }
        let theta = self.projection.angle(r / self.k, self.f);
        let theta = if theta.is_finite() { theta } else { PI };
        if self.half < theta { self.half } else { theta }
    }
}
