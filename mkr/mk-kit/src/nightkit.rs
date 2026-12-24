//! The night sets' object half (`sets/nightkit.py`; its materials are `mk_mat::nightkit`): colours by palette slot, a
//! painted mesh as an object, lights.

use anyhow::{Result, anyhow};
use mk_base::palette::{self, Palette};
use mk_base::pyjson::Repr;
use mk_geo::{Mesh, Poly};

use crate::kit::{AttributeData, Domain, Kit, Mat, Obj, Place};

/// The hex of a slot, a `#rrggbb` or a mix `slot:slot:t` (t: the second's share).
pub fn hexof(p: &Palette, c: &str) -> Result<String> {
    if let [a, b, t] = c.split(':').collect::<Vec<_>>()[..] {
        let t = t.trim().parse().map_err(|_| anyhow!("could not convert string to float: {}", t.repr()))?;
        return palette::mix(palette::resolve(a, p)?, palette::resolve(b, p)?, t);
    }
    palette::resolve(c, p).map(str::to_owned)
}

/// Linear RGB of the same, times `k`.
pub fn rgb(p: &Palette, c: &str, k: f64) -> Result<[f64; 3]> {
    Ok(palette::linear(&hexof(p, c)?)?.map(|x| x * k))
}

/// The colour far things fade into: the horizon of the night sky (iris over hl_med).
pub fn haze_hex(p: &Palette) -> Result<String> {
    palette::mix(palette::resolve("hl_med", p)?, palette::resolve("iris", p)?, 0.30)
}

/// A mesh with values painted on its vertices.
#[derive(Clone, Debug, Default)]
pub struct Painted {
    /// Faces' `qm`, `tm`: places in the object's materials. UVs per vertex.
    pub mesh: Mesh,
    /// Shaded smooth: the quads, then the triangles.
    pub smooth: Vec<bool>,
    /// By name, a number (`Float`) or a colour (`Color`; alpha 1 for one of three numbers) a vertex.
    pub paint: Vec<(String, AttributeData)>,
}

/// What of the world sees an object ([`to_object`]).
#[derive(Clone, Copy, Debug)]
pub struct Seen {
    pub shadow: bool,
    pub glossy: bool,
    pub camera: bool,
}
impl Default for Seen {
    fn default() -> Self {
        Seen { shadow: true, glossy: true, camera: true }
    }
}

/// A painted mesh as an object under `parent`, every one of `mats` a slot, its values as attributes.
pub fn to_object(k: &mut Kit, m: &Painted, name: &str, parent: impl Into<Option<Obj>>, mats: &[Mat], seen: Seen) -> Obj {
    let mut p = Poly::from_mesh(&m.mesh);
    if !m.smooth.is_empty() {
        p.smooth.clone_from(&m.smooth);
    }
    let o = k.poly_object(name, &p, parent, mats, ());
    for (name, v) in &m.paint {
        k.attribute(o, name, Domain::Point, v.clone());
    }
    for (setting, yes) in [("visible_shadow", seen.shadow), ("visible_glossy", seen.glossy), ("visible_camera", seen.camera)] {
        k.set(o, setting, yes);
    }
    o
}

/// The settings of [`make_light`] beside its power and colour.
#[derive(Clone, Copy, Debug)]
pub struct Lamp {
    /// Where it shines (a spot, an area, a sun).
    pub direction: Option<[f64; 3]>,
    /// The source's radius (a point, a spot), a sun's angle.
    pub radius: f64,
    pub shadow: bool,
    /// Nothing is lit further away than this.
    pub reach: Option<f64>,
    pub spot_deg: f64,
    pub blend: f64,
    /// An area light's sides.
    pub size: [f64; 2],
    pub specular: f64,
}
impl Default for Lamp {
    fn default() -> Self {
        Lamp { direction: None, radius: 0.2, shadow: false, reach: None, spot_deg: 140.0, blend: 0.8, size: [1.0; 2], specular: 1.0 }
    }
}

/// A light: `kind` `POINT`, `SPOT`, `AREA` or `SUN`, `power` in Blender's unit for it, `colour` linear RGB.
#[expect(clippy::too_many_arguments, reason = "the Python's `make_light`")]
pub fn make_light(k: &mut Kit, name: &str, parent: Obj, kind: &str, loc: [f64; 3], power: f64, colour: [f64; 3], lamp: Lamp) -> Obj {
    let o = k.light(name, kind, parent, Place::at(loc));
    let l = k.light_of(o);
    k.set(l, "energy", power);
    k.set(l, "color", colour);
    k.set(l, "use_shadow", lamp.shadow);
    k.set(l, "specular_factor", lamp.specular);
    match kind {
        "POINT" => k.set(l, "shadow_soft_size", lamp.radius),
        "SPOT" => {
            k.set(l, "shadow_soft_size", lamp.radius);
            k.set(l, "spot_size", lamp.spot_deg.to_radians());
            k.set(l, "spot_blend", lamp.blend);
        }
        "AREA" => {
            k.set(l, "shape", "RECTANGLE");
            k.set(l, "size", lamp.size[0]);
            k.set(l, "size_y", lamp.size[1]);
        }
        _ => k.set(l, "angle", lamp.radius),
    }
    if let Some(r) = lamp.reach {
        k.set(l, "use_custom_distance", true);
        k.set(l, "cutoff_distance", r);
    }
    if let Some(d) = lamp.direction {
        k.aim(o, d);
    }
    o
}
