//! Lengths, widths and girths from exact cuts through the mesh.

use super::{Model, hand_axes, region_axis, region_mask, unit};
use anyhow::Result;
use glam::{DVec3, dvec3};
use mk_base::np::py_round;
use std::collections::HashMap;

/// A closed line, or a chain with loose ends, where a plane cuts the mesh.
#[derive(Clone, Debug, Default)]
pub struct Loop {
    pub segments: Vec<[DVec3; 2]>,
    pub centroid: DVec3,
    pub perimeter: f64,
    /// False for a cut through an open sheet: a skirt, a frill.
    pub closed: bool,
}

impl Loop {
    fn extent(&self, axis: DVec3) -> f64 {
        let axis = unit(axis);
        let s = self.segments.iter().flatten().map(|p| p.dot(axis));
        let (lo, hi) = s.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
        (hi - lo).max(0.0)
    }
}

/// One number for the vertices at one place: a mesh is split where its UVs are.
fn welded(verts: &[DVec3]) -> Vec<u32> {
    let mut seen = HashMap::with_capacity(verts.len());
    let cell = |v: &DVec3| (*v / 1e-5).to_array().map(|x| x.round_ties_even() as i64);
    verts
        .iter()
        .map(|v| {
            let n = seen.len() as u32;
            *seen.entry(cell(v)).or_insert(n)
        })
        .collect()
}

/// The loops where the plane through `p` across `d` cuts the triangles.
pub fn sections(verts: &[DVec3], tris: &[[u32; 3]], p: DVec3, d: DVec3) -> Vec<Loop> {
    cut(verts, tris, &welded(verts), p, d)
}

fn cut(verts: &[DVec3], tris: &[[u32; 3]], weld: &[u32], p: DVec3, d: DVec3) -> Vec<Loop> {
    let d = unit(d);
    let side: Vec<f64> = verts.iter().map(|v| (*v - p).dot(d)).map(|s| if s == 0.0 { 1e-12 } else { s }).collect();
    // the points where edges are cut, and the segments between them
    let mut points: HashMap<[u32; 2], usize> = HashMap::new();
    let mut segments: Vec<([usize; 2], [DVec3; 2])> = Vec::new();
    for t in tris {
        let s = t.map(|v| side[v as usize]);
        if !(s.iter().any(|s| *s < 0.0) && s.iter().any(|s| *s > 0.0)) {
            continue;
        }
        let mut ends = [(0, DVec3::ZERO); 2];
        let mut n = 0;
        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
            if s[i] * s[j] < 0.0 {
                let (a, b) = (t[i] as usize, t[j] as usize);
                let (wa, wb) = (weld[a], weld[b]);
                let next = points.len();
                let point = *points.entry([wa.min(wb), wa.max(wb)]).or_insert(next);
                ends[n] = (point, verts[a] + s[i] / (s[i] - s[j]) * (verts[b] - verts[a]));
                n += 1;
            }
        }
        if n == 2 {
            segments.push(([ends[0].0, ends[1].0], [ends[0].1, ends[1].1]));
        }
    }
    let mut group: Vec<usize> = (0..points.len()).collect();
    fn root(g: &mut [usize], mut i: usize) -> usize {
        while g[i] != i {
            g[i] = g[g[i]];
            i = g[i];
        }
        i
    }
    let mut meets = vec![0u32; points.len()];
    for ([a, b], _) in &segments {
        meets[*a] += 1;
        meets[*b] += 1;
        let (a, b) = (root(&mut group, *a), root(&mut group, *b));
        group[a.max(b)] = a.min(b);
    }
    let mut of: HashMap<usize, usize> = HashMap::new();
    let mut out: Vec<Loop> = Vec::new();
    for ([a, b], ends) in segments {
        let i = *of.entry(root(&mut group, a)).or_insert_with(|| {
            out.push(Loop { closed: true, ..Loop::default() });
            out.len() - 1
        });
        let l = &mut out[i];
        l.closed &= meets[a] == 2 && meets[b] == 2;
        l.perimeter += ends[0].distance(ends[1]);
        l.centroid += ends[0] + ends[1];
        l.segments.push(ends);
    }
    out.iter_mut().for_each(|l| l.centroid /= 2.0 * l.segments.len() as f64);
    out
}

/// The loop to measure at a point: the smallest closed one round it (a limb's skin, not the sleeve about it), else the one
/// whose middle is nearest.
fn nearest(loops: Vec<Loop>, target: DVec3, d: DVec3) -> Option<Loop> {
    let d = unit(d);
    let e1 = unit(d.cross(if d.x.abs() < 0.9 { DVec3::X } else { DVec3::Y }));
    let e2 = d.cross(e1);
    // a ray along e1 crosses the loop an odd number of times
    let round = |l: &Loop| {
        let crosses = |s: &&[DVec3; 2]| {
            let [a, b] = s.map(|p| ((p - target).dot(e1), (p - target).dot(e2)));
            (a.1 > 0.0) != (b.1 > 0.0) && a.0 - a.1 * (b.0 - a.0) / (b.1 - a.1) > 0.0
        };
        l.closed && l.segments.iter().filter(crosses).count() % 2 == 1
    };
    let least = |of: &dyn Fn(&Loop) -> f64, among: &dyn Fn(&Loop) -> bool| {
        (0..loops.len()).filter(|&i| among(&loops[i])).min_by(|&a, &b| of(&loops[a]).total_cmp(&of(&loops[b])))
    };
    let off = |l: &Loop| (l.centroid - target).reject_from_normalized(d).length();
    let i = least(&|l| l.perimeter, &round).or_else(|| least(&off, &|_| true))?;
    loops.into_iter().nth(i)
}

/// The plane a girth was taken in.
#[derive(Clone, Copy, Debug)]
pub struct Cut {
    pub p: DVec3,
    pub d: DVec3,
    pub target: DVec3,
}

struct Tape<'a> {
    m: &'a Model,
    verts: &'a [DVec3],
    weld: Vec<u32>,
    out: Vec<(String, f64)>,
    cuts: Vec<(String, Cut)>,
}

impl Tape<'_> {
    fn mm(&mut self, name: impl Into<String>, metres: f64) {
        self.out.push((name.into(), py_round(metres * 1000.0, 1)));
    }

    fn at(&self, p: DVec3, d: DVec3) -> Option<Loop> {
        nearest(cut(self.verts, &self.m.tris, &self.weld, p, d), p, d)
    }

    fn round(&mut self, name: String, l: &Loop, p: DVec3, d: DVec3) {
        self.mm(name.clone(), l.perimeter);
        self.cuts.push((name, Cut { p, d: unit(d), target: p }));
    }

    fn girth(&mut self, name: &str, p: DVec3, d: DVec3, wide: bool, deep: bool) {
        let Some(l) = self.at(p, d) else { return };
        self.round(format!("{name} girth"), &l, p, d);
        if wide {
            self.mm(format!("{name} width"), l.extent(DVec3::X));
        }
        if deep {
            self.mm(format!("{name} depth"), l.extent(DVec3::Y));
        }
    }
}

/// How far the points reach along an axis.
fn reach(points: &[DVec3], axis: usize) -> f64 {
    let s = points.iter().map(|p| p[axis]);
    s.clone().fold(f64::NEG_INFINITY, f64::max) - s.fold(f64::INFINITY, f64::min)
}

/// Lengths, widths, depths and girths of a region in mm (`..._ratio`: a ratio), and the plane of each girth, at `verts`
/// (None: as the model stands). What needs a bone the model lacks is left out. Hidden triangles are cut too: skin under a
/// dress is often moved to a material that is not drawn.
pub fn measure(m: &Model, region: &str, side: char, verts: Option<&[DVec3]>) -> Result<(Vec<(String, f64)>, Vec<(String, Cut)>)> {
    let verts = verts.unwrap_or(&m.verts);
    let mask = region_mask(m, region, side)?;
    let part: Vec<DVec3> = verts.iter().zip(&mask).filter(|(_, on)| **on).map(|(v, _)| *v).collect();
    if part.is_empty() {
        return Ok(Default::default());
    }
    let mut t = Tape { m, verts, weld: welded(verts), out: Vec::new(), cuts: Vec::new() };
    let head = |n: &str| m.sem(n).map(|b| m.rig.heads[b]);
    match region {
        "body" => {
            t.mm("height", reach(&part, 2));
            if let Some(arm) = head("arm.L") {
                let near: Vec<DVec3> = part.iter().filter(|p| (p.z - arm.z).abs() < 0.01).copied().collect();
                if !near.is_empty() {
                    t.mm("shoulder width", reach(&near, 0));
                }
            }
            if let (Some(low), Some(neck)) = (head("upper_body"), head("neck")) {
                t.girth("chest", low + 0.6 * (neck - low), DVec3::Z, true, true);
                t.girth("waist", low, DVec3::Z, true, true);
            }
            if let (Some(l), Some(r)) = (head("leg.L"), head("leg.R")) {
                t.girth("hips", 0.5 * (l + r), DVec3::Z, true, true);
            }
            if let (Some(hip), Some(knee), Some(ankle)) = (head("leg.L"), head("knee.L"), head("ankle.L")) {
                for (name, p) in [
                    ("thigh", hip + 0.30 * (knee - hip)), ("knee", knee), ("calf", knee + 0.35 * (ankle - knee)),
                    ("ankle", ankle + dvec3(0.0, 0.0, 0.02)),
                ] {
                    t.girth(name, p, DVec3::Z, true, false);
                }
            }
            if let (Some(arm), Some(elbow), Some(wrist)) = (head("arm.L"), head("elbow.L"), head("wrist.L")) {
                t.girth("upper arm", arm + 0.4 * (elbow - arm), elbow - arm, false, false);
                t.girth("forearm", elbow + 0.35 * (wrist - elbow), wrist - elbow, false, false);
            }
        }
        "hand" => hand(m, side, &part, &mask, &mut t)?,
        "head" => {
            for (name, axis) in [("head height", 2), ("head width", 0), ("head depth", 1)] {
                t.mm(name, reach(&part, axis));
            }
        }
        "foot" => {
            t.mm("foot length", reach(&part, 1));
            t.mm("foot width", reach(&part, 0));
            let low = part.iter().map(|p| p.z).fold(f64::INFINITY, f64::min);
            t.mm("ankle height", m.head(&format!("ankle.{side}"))?.z - low);
        }
        _ => {
            let (o, axis) = region_axis(m, region, side)?;
            t.mm(format!("{region} length"), part.iter().map(|p| (*p - o).dot(axis)).fold(f64::NEG_INFINITY, f64::max));
            let length = t.out[0].1 / 1000.0;
            for (share, percent) in [(0.15, 15), (0.35, 35), (0.55, 55), (0.75, 75)] {
                let p = o + share * length * axis;
                if let Some(l) = t.at(p, axis) {
                    t.round(format!("girth at {percent} %"), &l, p, axis);
                }
            }
        }
    }
    Ok((t.out, t.cuts))
}

fn hand(m: &Model, side: char, part: &[DVec3], mask: &[bool], t: &mut Tape) -> Result<()> {
    let [a, r, n] = hand_axes(m, side)?;
    let wrist = m.head(&format!("wrist.{side}"))?;
    let far = |on: &mut dyn Iterator<Item = DVec3>, from: DVec3, d: DVec3| on.map(|p| (p - from).dot(d)).fold(f64::NEG_INFINITY, f64::max);
    let palm = (m.head(&format!("middle1.{side}"))? - wrist).dot(a);
    t.mm("hand length", far(&mut part.iter().copied(), wrist, a));
    t.mm("palm length", palm);
    let ratio = t.out[0].1 / t.out[1].1.max(1e-9) - 1.0;
    t.out.push(("finger / palm_ratio".into(), py_round(ratio, 3)));
    for (name, at) in [("wrist", 0.0), ("mid palm", 0.5 * palm), ("knuckle line", palm - 0.002)] {
        if let Some(l) = t.at(wrist + at * a, a) {
            t.mm(format!("{name} width"), l.extent(r));
            t.mm(format!("{name} thickness"), l.extent(n));
        }
    }
    let on = m.dominant();
    for (finger, joints) in mk_base::bonemap::FINGERS {
        let ids: Vec<usize> = joints[..3].iter().filter_map(|j| m.sem(&format!("{j}.{side}"))).collect();
        let [root, next, _] = ids[..] else { continue };
        let mut skin = (0..mask.len()).filter(|&i| mask[i] && ids.contains(&(on[i] as usize))).map(|i| t.verts[i]).peekable();
        if skin.peek().is_some() {
            let root = m.rig.heads[root];
            let length = far(&mut skin, root, unit(m.rig.heads[next] - root));
            t.mm(format!("{finger} length"), length);
        }
    }
    Ok(())
}
