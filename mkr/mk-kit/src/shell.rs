//! What Blender's modifiers made of a cage, as one plain mesh: subdivided, cut, bevelled (`library/shell.py`:
//! `shell_object`, `bake`; the café kit's `bevel_modifier`). Grade C: the surface is Blender's, the order of its faces
//! and what a cut leaves beside it are this crate's.

use anyhow::Result;
use mk_geo::bevel::{bevel_by_angle, hard_edges};
use mk_geo::boolean::difference;
use mk_geo::finish::{self, Stored};
use mk_geo::subdiv::subsurf;
use mk_geo::{Mesh, Poly};

use crate::kit::Smooth;

/// A cage as a smooth shell ([`crate::kit::Kit::shell_object`]).
pub(crate) fn shell(cage: &Mesh, how: &Smooth) -> Result<Stored> {
    let mut body = if how.levels == 0 { Poly::from_mesh(cage) } else { Poly::from_mesh(&subsurf(cage, how.levels)?) };
    if !how.cutters.is_empty() {
        let cutters: Vec<Poly> = how.cutters.iter().map(Poly::from_mesh).collect();
        body = difference(&body, &cutters, Some(how.cutter_role))?;
    }
    if let Some((width, segments)) = how.bevel {
        body = bevelled(&body, width, segments, 30.0);
    }
    // a slot for every role the cage uses, in rising order, and after them the cuts' when it is none of these
    let mut used: Vec<u16> = cage.qm.iter().chain(&cage.tm).copied().collect();
    used.sort_unstable();
    used.dedup();
    if !how.cutters.is_empty() && !used.contains(&how.cutter_role) {
        used.push(how.cutter_role);
    }
    for m in &mut body.mat {
        *m = used.iter().position(|u| u == m).expect("a face is the cage's or a cut's") as u16;
    }
    if let Some(angle) = how.sharp {
        body.sharp = hard_edges(&body, angle.to_radians()).into_iter().collect();
    }
    let mut s = finish::store(&body, None);
    s.materials = used;
    Ok(s)
}

/// Every edge sharper than `angle` degrees bevelled.
pub(crate) fn bevelled(poly: &Poly, width: f64, segments: usize, angle: f64) -> Poly {
    bevel_by_angle(poly, width, segments, angle.to_radians())
}
