//! A strap on its wearer: her surface as a strap meets it, how she carries the band laid on her, and the band's mesh.

use super::{On, StrapPoint};
use crate::maths::gradient;
use crate::moves::body::{Skinned, tops};
use crate::nums::Table;
use anyhow::{Result, anyhow, bail};
use glam::{DVec2, DVec3};
use mk_base::np;
use mk_base::pyjson::Repr;
use mk_base::xf::{BVHTree, Vector3};
use mk_geo::mesh::Mesh;
use mk_geo::shell;
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};

/// The torso's half depth as a share of the shoulder width when the rig has no chest body.
pub const TORSO_SHARE: f64 = 0.55;
/// A strap's leather ends: this share of the band's width, reached over this many m from a button.
pub const STRAP_TAB: (f64, f64) = (0.6, 0.05);
/// A strap's free runs are this share longer than the straight way: they hang, a bar does not.
pub const STRAP_SLACK: f64 = 0.006;
/// m: a strap's capsules for the strand sim are about this long.
pub const STRAP_COLLIDER: f64 = 0.04;

/// Who wears a `[[prop]]`, by which entry of its card, and the project's own numbers.
#[derive(Clone, Debug, PartialEq)]
pub struct Worn {
    pub cast: String,
    pub entry: Option<String>,
    pub own: Table,
}

/// A `[[prop]]` table's `wear`; None without one.
pub fn worn(prop: &Table) -> Result<Option<Worn>> {
    match prop.get("wear") {
        Some(Value::String(cast)) if !cast.is_empty() => Ok(Some(Worn { cast: cast.clone(), entry: None, own: Table::new() })),
        Some(Value::Object(w)) if !w.is_empty() => {
            let mut own = w.clone();
            let Some(Value::String(cast)) = own.remove("cast") else {
                let name = prop.get("name").map_or_else(|| "None".into(), Repr::repr);
                bail!("prop {name}: wear = {{...}} needs `cast` (who wears it)");
            };
            let entry = own.remove("use").and_then(|u| u.as_str().map(str::to_owned));
            Ok(Some(Worn { cast, entry, own }))
        }
        _ => Ok(None),
    }
}

/// Half the depth of the torso at the chest: the capsule body of the rig's chest `bone`, else a share of the shoulder width.
pub fn torso_radius(rig: Option<&Table>, bone: Option<&str>) -> f64 {
    let bodies = rig.and_then(|r| r.get("bodies")?.as_array());
    let chest = bodies.into_iter().flatten().find_map(|b| {
        let g = b.get("geom")?;
        (b.get("bone").and_then(Value::as_str) == bone && g.get("kind")? == "capsule").then(|| g.get("R")?.as_f64())?
    });
    let across = || rig.and_then(|r| r.get("measure")?.get("shoulder_width")?.as_f64()).unwrap_or(0.4);
    chest.unwrap_or_else(|| TORSO_SHARE * across())
}

/// Her trunk and clothes at rest in the armature's frame, as a strap meets them: her meshes without the faces that belong
/// to what hangs or swings, to her arms or to her head.
pub struct Trunk<'a> {
    tree: BVHTree,
    corners: Vec<u32>,
    offsets: Vec<u32>,
    /// Each mesh, its first face and its first vertex.
    meshes: Vec<(u32, u32, Skinned<'a>)>,
    is_bone: &'a (dyn Fn(&str) -> bool + Sync),
}

impl<'a> Trunk<'a> {
    /// `off`: the bones whose faces (every vertex's heaviest bone) are left out. None when nothing is left.
    pub fn new(meshes: &[Skinned<'a>], is_bone: &'a (dyn Fn(&str) -> bool + Sync), off: &HashSet<&str>) -> Result<Option<Trunk<'a>>> {
        let (mut verts, mut corners, mut offsets) = (Vec::<Vector3>::new(), Vec::new(), vec![0u32]);
        let mut kept = Vec::with_capacity(meshes.len());
        for m in meshes {
            let top = tops(m, is_bone);
            let skip: Vec<bool> = top.iter().map(|g| g.is_some_and(|g| off.contains(m.groups[g as usize].as_str()))).collect();
            let first = verts.len() as u32;
            kept.push((offsets.len() as u32 - 1, first, *m));
            verts.extend(m.points().map(Vector3::from));
            for f in m.polygons() {
                if !f.iter().all(|&v| skip[v as usize]) {
                    corners.extend(f.iter().map(|v| v + first));
                    offsets.push(corners.len() as u32);
                }
            }
        }
        if offsets.len() == 1 {
            return Ok(None);
        }
        let tree = BVHTree::from_flat(&verts, &corners, &offsets, 0.0)?;
        Ok(Some(Trunk { tree, corners, offsets, meshes: kept, is_bone }))
    }

    /// (distance, facing, face) where a ray first meets her; facing false: from within.
    pub fn hit(&self, from: DVec3, way: DVec3, far: f64) -> Option<(f64, bool, u32)> {
        let way = Vector3::from(way);
        let h = self.tree.ray_cast(from.into(), way, Some(far as f32)).ok()??;
        let (n, d) = (h.normal.map(f64::from), way.to_f64());
        Some((h.distance.into(), n[0] * d[0] + n[1] * d[1] + n[2] * d[2] < 0.0, h.index))
    }

    /// The bones a face moves with: the mean of its corners' weights, summing to 1.
    pub fn skin(&self, face: u32) -> BTreeMap<&str, f64> {
        let (_, first, m) = &self.meshes[self.meshes.partition_point(|k| k.0 <= face) - 1];
        let f = face as usize;
        let mut out = BTreeMap::new();
        for v in &self.corners[self.offsets[f] as usize..self.offsets[f + 1] as usize] {
            for (g, w) in m.weights((v - first) as usize) {
                if let Some(name) = m.groups.get(g as usize).filter(|n| (self.is_bone)(n)) {
                    *out.entry(name.as_str()).or_insert(0.0) += f64::from(w);
                }
            }
        }
        let total: f64 = out.values().sum();
        if total > 0.0 {
            out.values_mut().for_each(|w| *w /= total);
        } else {
            out.clear();
        }
        out
    }
}

/// How the wearer carries a strap laid on her.
#[derive(Clone, Debug)]
pub struct Carried {
    /// What holds each point: the prop, her (from where the band first lies on her to where it last does), or nothing.
    pub on: Vec<On>,
    /// Her surface under it, the highest under the band's width, as a point under the band's line; None: none within 30 cm.
    pub under: Vec<Option<DVec3>>,
    /// The bones that skin moves with, and each point's weights on them (`bones.len()` a point), smoothed along the band.
    pub bones: Vec<String>,
    pub weights: Vec<f64>,
}

/// [`Carried`] for a band of `width` along `path`; `bone` carries it when she is under none of it.
pub fn carry(path: &[StrapPoint], trunk: &Trunk, bone: &str, width: f64) -> Carried {
    let at: Vec<DVec3> = path.iter().map(|p| p.at).collect();
    let across: Vec<DVec3> = gradient(&at)
        .iter()
        .zip(path)
        .map(|(t, p)| {
            let a = t.cross(p.normal);
            a / a.length().max(1e-9)
        })
        .collect();
    let side = np::linspace(-0.42, 0.42, 7);
    let mut under = Vec::with_capacity(path.len());
    let mut skins = Vec::with_capacity(path.len());
    for (p, a) in path.iter().zip(&across) {
        let mut best: Option<(f64, bool, u32)> = None;
        for b in &side {
            let from = p.at + b * width * *a + 0.03 * p.normal;
            if let Some(h) = trunk.hit(from, -p.normal, 0.33).filter(|h| h.1)
                && best.is_none_or(|b| h.0 < b.0)
            {
                best = Some(h);
            }
        }
        under.push(best.map(|h| p.at + (0.03 - h.0) * p.normal));
        skins.push(best.map(|h| trunk.skin(h.2)).filter(|s| !s.is_empty()));
    }
    let mut on: Vec<On> = path.iter().map(|p| p.on).collect();
    if let (Some(a), Some(b)) = (on.iter().position(|o| *o == On::Her), on.iter().rposition(|o| *o == On::Her)) {
        on[a..=b].fill(On::Her);
    }
    let (has, known): (Vec<f64>, Vec<&BTreeMap<&str, f64>>) =
        skins.iter().enumerate().filter_map(|(i, s)| s.as_ref().map(|s| (i as f64, s))).unzip();
    if has.is_empty() {
        return Carried { on, under, bones: vec![bone.to_owned()], weights: vec![1.0; path.len()] };
    }
    let mut bones: Vec<&str> = known.iter().flat_map(|s| s.keys().copied()).collect();
    bones.sort_unstable();
    bones.dedup();
    let mut weights = vec![0.0; path.len() * bones.len()];
    for (j, b) in bones.iter().enumerate() {
        let own: Vec<f64> = known.iter().map(|s| s.get(b).copied().unwrap_or(0.0)).collect();
        let mut column: Vec<f64> = (0..path.len()).map(|i| np::interp1(i as f64, &has, &own)).collect();
        for _ in 0..2 {
            super::soften(&mut column);
        }
        column.iter().enumerate().for_each(|(i, w)| weights[i * bones.len() + j] = *w);
    }
    for row in weights.chunks_exact_mut(bones.len()) {
        let total: f64 = row.iter().sum();
        row.iter_mut().for_each(|w| *w /= total);
    }
    Carried { on, under, bones: bones.into_iter().map(str::to_owned).collect(), weights }
}

/// The strap's band as a mesh: a rounded rectangle, `width` across and `thick`, swept along the inner face's line `path`
/// facing along `normals`, narrowing to its tab toward each button and going a rounded tip past it, half the tab's width long
/// (a band cut square at the button is a ribbon's end, and stands off the button as a flap). The same points in the same
/// order for any path of as many points.
pub fn band_mesh(path: &[DVec3], normals: &[DVec3], width: f64, thick: f64) -> Mesh {
    let (share, taper) = STRAP_TAB;
    let n = path.len();
    let run = crate::nums::lengths(path);
    let whole = run[n - 1];
    let narrow = |along: f64| {
        let x = (along / taper).clamp(0.0, 1.0);
        width * (share + (1.0 - share) * x * x * (3.0 - 2.0 * x))
    };
    let rho = 0.5 * share * width;
    let turn = [8.0f64, 22.0, 40.0, 60.0, 80.0].map(f64::to_radians); // the tip's half circle, from its end to the button
    let tip = |p: DVec3, q: DVec3| turn.map(|a| p + rho * a.cos() * ((p - q) / (p - q).length().max(1e-9)));
    let (first, mut last) = (tip(path[0], path[1]), tip(path[n - 1], path[n - 2]));
    last.reverse();
    let round = turn.map(|a| 2.0 * rho * a.sin());
    let line: Vec<DVec3> = first.into_iter().chain(path.iter().copied()).chain(last).collect();
    let face = |i: usize| normals[i.saturating_sub(5).min(n - 1)];
    let widths = round.into_iter().chain(run.iter().map(|d| width.min(narrow(*d)).min(narrow(whole - d))));
    let widths: Vec<f64> = widths.chain(round.into_iter().rev()).collect();

    let along: Vec<DVec3> = gradient(&line).iter().map(|t| *t / t.length().max(1e-9)).collect();
    let stand = |v: DVec3, i: usize| {
        let v = v - v.dot(along[i]) * along[i];
        v / v.length().max(1e-9)
    };
    let mut out: Vec<DVec3> = (0..line.len()).map(|i| stand(face(i), i)).collect();
    for _ in 0..3 {
        // smooth the band's roll along the path
        let mut before = out[0];
        for i in 1..out.len() - 1 {
            let own = out[i];
            out[i] = 0.25 * before + 0.5 * own + 0.25 * out[i + 1];
            before = own;
        }
        (0..out.len()).for_each(|i| out[i] = stand(out[i], i));
    }
    let section: Vec<DVec2> = shell::rrect(width, thick, 0.0016, 3);
    let rings: Vec<Vec<DVec3>> = (0..line.len())
        .map(|i| {
            let (side, wide) = (along[i].cross(out[i]), widths[i] / width);
            section.iter().map(|s| line[i] + wide * s.x * side + (s.y + thick / 2.0) * out[i]).collect()
        })
        .collect();
    shell::cage(rings, shell::CageOpts { caps: [true; 2], ..Default::default() })
}

/// The capsules hair lies over along a strap, as wide as the band, their outside on its outer face: (from, to) in the frame
/// of `path`, about [`STRAP_COLLIDER`] long each.
pub fn colliders(path: &[StrapPoint], width: f64, thick: f64) -> Vec<(DVec3, DVec3)> {
    let run: f64 = path.windows(2).map(|w| w[1].at.distance(w[0].at)).sum();
    let every = np::rint(STRAP_COLLIDER / (run / (path.len() - 1) as f64).max(1e-6)).max(1.0) as usize;
    let line = |i: usize| path[i].at - path[i].normal / path[i].normal.length().max(1e-9) * (0.5 * width - 0.5 * thick);
    let last = path.len() - 1;
    let mut stops: Vec<usize> = (0..last).step_by(every).collect();
    stops.push(last);
    stops.windows(2).map(|w| (line(w[0]), line(w[1]))).collect()
}

/// The way a worn prop's cord lies away on the floor when the project gives none: behind the wearer and to her right, toward
/// the amp she is plugged into. `turn` the armature's turn in the world.
pub fn trail(turn: &glam::DMat3) -> DVec2 {
    (turn.y_axis - turn.x_axis).truncate()
}

/// An anchor of a prop's card by name: (its point, the way it points).
pub fn anchor(card: &Table, name: &str) -> Result<Option<(DVec3, DVec3)>> {
    let all = card.get("use").and_then(|u| u.get("anchor")?.as_array());
    let Some(a) = all.into_iter().flatten().rfind(|a| a.get("name").and_then(Value::as_str) == Some(name)) else {
        return Ok(None);
    };
    let at = a.get("point").ok_or_else(|| anyhow!("anchor {}: no `point`", name.repr()))?;
    Ok(Some((crate::nums::vec3(at)?, a.get("dir").map_or(Ok(DVec3::Z), crate::nums::vec3)?)))
}
