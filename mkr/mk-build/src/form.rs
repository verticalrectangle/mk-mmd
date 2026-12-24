//! Form: how blocky is a piece of modelled geometry? (docs/design.md: Checks, `form`; docs/AGENTS.md: Modelling props.)
//!
//! Works on triangles in world space:
//!
//! - weld: vertices closer than [`TOL`] are one (never across objects); degenerate triangles are dropped
//! - adjacency: triangles that share an edge; every such edge gets the angle between the two normals
//! - parts: loose parts, triangles connected through shared vertices
//! - patches: planar regions grown over shared edges while the normal stays within [`PATCH_DEG`] of the patch's mean
//! - numbers, per part and overall, area weighted:
//!   - `cuboid_share`: boxes, a part whose surface is (nearly) all FLAT faces on three orthogonal axes, with real surface
//!     on at least two of them (a thin plate is a slab, not a box). Faces within [`AXIS_FULL`] degrees of an axis count
//!     fully, from [`AXIS_ZERO`] degrees away not at all, so a crowned panel or a big fillet is not a box and a bevelled
//!     cuboid still is one
//!   - `flat_share`: area in large planar patches; a patch is large from (big_frac x the diameter)^2 up, i.e. a flat
//!     panel at the size the prop is looked at
//!   - `hard_edge_share`: length share of the edges that border a large patch and turn more than `hard_deg`: no bevel
//!     strip between the faces (a chamfer turns 45 degrees per edge, a cube corner 90)
//!   - `flat_hard_share`: area of large flat patches weighted by the hard share of their own rim: flat panels with sharp
//!     edges, which is what reads as blocky (a table top with a rounded rim does not)
//! - score: per part 1 - (1 - cuboid)(1 - flat_hard); overall their area-weighted mean. 0 = nothing blocky, 1 = every
//!   surface is a box or a sharp-edged slab
//!
//! Sizes are metres. [`analyse`] is the entry point. Counts grade A, shares within 1e-9 of the Python.

use crate::maths::fnmatch;
use anyhow::Result;
use glam::{DMat3, DMat4, DVec3};
use mk_base::np;
use rayon::prelude::*;
use serde::{Serialize, Serializer};
use std::collections::HashSet;

/// Weld distance (m).
pub const TOL: f64 = 1e-5;
/// Triangles smaller than this (m^2) are degenerate.
pub const MIN_AREA: f64 = 1e-9;
/// Planar patch: neighbour normals within this angle of the patch's mean.
pub const PATCH_DEG: f64 = 3.0;
/// An edge turning more than this is hard (bevels turn 45 and less per edge).
pub const HARD_DEG: f64 = 65.0;
/// A patch is large from (this x the prop's diameter)^2.
pub const BIG_FRAC: f64 = 0.12;
/// A face within this many degrees of an axis counts fully.
pub const AXIS_FULL: f64 = 3.0;
/// From this many degrees off an axis a face does not count.
pub const AXIS_ZERO: f64 = 10.0;
/// Share of a part's surface on its three axes: not a box below, a full box above.
const BOX_SHARE: [f64; 2] = [0.60, 0.85];
/// Share on the second strongest axis: below it the part is a plate or a rod, not a box.
const BOX_SECOND: [f64; 2] = [0.10, 0.22];
/// Parts below this share of diameter^2 are too small to be tested for a box.
const MIN_PART: f64 = 1e-4;
/// The limit for hero props: the `form` check's default and the build guard's.
pub const HERO_MAX: f64 = 0.25;
/// A part's second axis comes from patches within this |cos| of perpendicular to the first.
const NEAR_PERP: f64 = 0.26;

fn ramp(x: f64, [lo, hi]: [f64; 2]) -> f64 {
    ((x - lo) / (hi - lo)).clamp(0.0, 1.0)
}

fn bounds(p: impl IntoIterator<Item = DVec3>) -> (DVec3, DVec3) {
    let none = (DVec3::INFINITY, DVec3::NEG_INFINITY);
    p.into_iter().fold(none, |(lo, hi), p| (lo.min(p), hi.max(p)))
}

/// Sizes in falling order.
fn falling(v: DVec3) -> [f64; 3] {
    let mut a = v.to_array();
    a.sort_by(|a, b| b.total_cmp(a));
    a
}

/// The longest distance between points, by farthest-point passes: within a few per cent, and independent of how the prop
/// is turned in the world.
pub fn diameter(p: impl Iterator<Item = DVec3> + Clone) -> f64 {
    let far = |from: DVec3| {
        let mut best = (f64::NEG_INFINITY, from);
        for q in p.clone() {
            let d = (q - from).length();
            if d > best.0 {
                best = (d, q);
            }
        }
        best
    };
    let (lo, hi) = bounds(p.clone());
    if lo.x > hi.x {
        return 0.0;
    }
    let (_, a) = far((lo + hi) / 2.0);
    let (_, b) = far(a);
    far(b).0
}

// ---------------------------------------------------------------- mesh
/// Welded triangles.
pub struct Mesh {
    /// corners
    pub p: Vec<[DVec3; 3]>,
    /// unit normals
    pub n: Vec<DVec3>,
    pub area: Vec<f64>,
    /// welded vertex ids
    pub w: Vec<[u32; 3]>,
    /// object index
    pub owner: Vec<u32>,
    /// the position of each kept triangle in the input
    pub index: Vec<u32>,
    /// how many welded vertices
    pub nw: usize,
}

/// A label for each key: its place among the different keys in order.
fn ranks<K: Ord + Sync + Send + Copy>(keys: &[K]) -> Vec<u32> {
    let mut order: Vec<u32> = (0..keys.len() as u32).collect();
    order.par_sort_unstable_by_key(|&i| keys[i as usize]);
    let mut out = vec![0; keys.len()];
    let mut rank = 0;
    for (k, &i) in order.iter().enumerate() {
        rank += (k > 0 && keys[i as usize] != keys[order[k - 1] as usize]) as u32;
        out[i as usize] = rank;
    }
    out
}

impl Mesh {
    /// `owner` is each triangle's object (empty: one object).
    pub fn new(v: &[DVec3], t: &[[u32; 3]], owner: &[u32]) -> Self {
        let own = |i: usize| owner.get(i).copied().unwrap_or(0);
        let mut vown = vec![0i64; v.len()];
        for (i, t) in t.iter().enumerate() {
            vown[t[0] as usize] = own(i) as i64;
        }
        let cell = |x: f64| np::rint(x / TOL) as i64;
        let keys: Vec<[i64; 4]> = v.iter().zip(&vown).map(|(p, &o)| [cell(p.x), cell(p.y), cell(p.z), o]).collect();
        let at = ranks(&keys);
        let mut m = Mesh {
            p: Vec::with_capacity(t.len()),
            n: Vec::with_capacity(t.len()),
            area: Vec::with_capacity(t.len()),
            w: Vec::with_capacity(t.len()),
            owner: Vec::with_capacity(t.len()),
            index: Vec::with_capacity(t.len()),
            nw: 0,
        };
        for (i, t) in t.iter().enumerate() {
            let p = t.map(|k| v[k as usize]);
            let w = t.map(|k| at[k as usize]);
            let cr = (p[1] - p[0]).cross(p[2] - p[0]);
            let a2 = cr.length();
            if a2 / 2.0 > MIN_AREA && w[0] != w[1] && w[1] != w[2] && w[2] != w[0] {
                m.p.push(p);
                m.n.push(cr / a2);
                m.area.push(a2 / 2.0);
                m.nw = m.nw.max(w[0].max(w[1]).max(w[2]) as usize + 1);
                m.w.push(w);
                m.owner.push(own(i));
                m.index.push(i as u32);
            }
        }
        m
    }

    pub fn len(&self) -> usize {
        self.area.len()
    }

    pub fn is_empty(&self) -> bool {
        self.area.is_empty()
    }
}

/// No triangle across an edge.
pub const NONE: u32 = u32::MAX;

/// The edges shared by exactly two triangles, and what is left over.
#[derive(Default)]
pub struct Adjacency {
    /// the two triangles of each edge
    pub t: Vec<[u32; 2]>,
    /// metres
    pub length: Vec<f64>,
    /// degrees between their normals: 0 flat, 90 a box corner
    pub angle: Vec<f64>,
    /// the triangle across each edge, or [`NONE`]
    pub nbr: Vec<[u32; 3]>,
    /// length of edges with one triangle
    pub border: f64,
    /// how many edges have three triangles or more
    pub nonmanifold: usize,
}

pub fn adjacency(m: &Mesh) -> Adjacency {
    let mut edges: Vec<(u32, u32, u32)> = Vec::with_capacity(m.len() * 3);
    for (t, w) in m.w.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (w[k], w[(k + 1) % 3]);
            edges.push((a.min(b), a.max(b), (t * 3 + k) as u32));
        }
    }
    edges.par_sort_unstable();
    let split = |e: &(u32, u32, u32)| ((e.2 / 3) as usize, (e.2 % 3) as usize);
    let len_of = |e| {
        let (t, k) = split(e);
        (m.p[t][(k + 1) % 3] - m.p[t][k]).length()
    };
    let mut out = Adjacency { nbr: vec![[NONE; 3]; m.len()], ..Default::default() };
    let mut border = Vec::new();
    for run in edges.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
        match run {
            [e] => border.push(len_of(e)),
            [e, f] => {
                let ((t0, k0), (t1, k1)) = (split(e), split(f));
                out.nbr[t0][k0] = t1 as u32;
                out.nbr[t1][k1] = t0 as u32;
                out.t.push([t0 as u32, t1 as u32]);
                out.length.push(len_of(e));
                out.angle.push(m.n[t0].dot(m.n[t1]).clamp(-1.0, 1.0).acos().to_degrees());
            }
            _ => out.nonmanifold += 1,
        }
    }
    out.border = np::sum(&border);
    out
}

/// Loose parts: a label per triangle and their count; triangles are connected through shared welded vertices. Labels go
/// by each part's lowest vertex.
pub fn components(m: &Mesh) -> (Vec<u32>, usize) {
    let mut parent: Vec<u32> = (0..m.nw as u32).collect();
    fn root(parent: &mut [u32], mut i: u32) -> u32 {
        while parent[i as usize] != i {
            parent[i as usize] = parent[parent[i as usize] as usize];
            i = parent[i as usize];
        }
        i
    }
    for w in &m.w {
        for (a, b) in [(w[0], w[1]), (w[1], w[2])] {
            let (a, b) = (root(&mut parent, a), root(&mut parent, b));
            // the lower vertex stays the root
            parent[a.max(b) as usize] = a.min(b);
        }
    }
    let roots: Vec<u32> = m.w.iter().map(|w| root(&mut parent, w[0])).collect();
    let mut rank = vec![0u32; m.nw];
    roots.iter().for_each(|&r| rank[r as usize] = 1);
    let mut count = 0;
    for r in rank.iter_mut() {
        let here = *r;
        *r = count;
        count += here;
    }
    (roots.into_iter().map(|r| rank[r as usize]).collect(), count as usize)
}

/// Indices in falling order of `x`, equal ones in their own order.
fn heaviest(x: &[f64]) -> Vec<u32> {
    let mut order: Vec<u32> = (0..x.len() as u32).collect();
    order.par_sort_by(|&a, &b| np::order(-x[a as usize], -x[b as usize]));
    order
}

/// Planar patches: a label per triangle and their count. Region growing from the biggest unlabelled triangle over shared
/// edges; a neighbour joins while its normal is within `tol_deg` of the patch's running mean (so a finely tessellated
/// curve does not chain into one patch).
pub fn patches(m: &Mesh, nbr: &[[u32; 3]], tol_deg: f64) -> (Vec<u32>, usize) {
    let cos_t = tol_deg.to_radians().cos();
    let mut label = vec![NONE; m.len()];
    let mut stack = Vec::new();
    let mut count = 0;
    for seed in heaviest(&m.area) {
        if label[seed as usize] != NONE {
            continue;
        }
        label[seed as usize] = count;
        let mut sum = m.n[seed as usize] * m.area[seed as usize];
        let mut mean = sum / sum.length();
        stack.push(seed);
        while let Some(t) = stack.pop() {
            for u in nbr[t as usize] {
                if u == NONE || label[u as usize] != NONE || m.n[u as usize].dot(mean) < cos_t {
                    continue;
                }
                label[u as usize] = count;
                stack.push(u);
                sum += m.n[u as usize] * m.area[u as usize];
                mean = sum / sum.length();
            }
        }
        count += 1;
    }
    (label, count as usize)
}

/// Area, mean unit normal and centre of every patch.
pub fn patch_table(m: &Mesh, label: &[u32], count: usize) -> (Vec<f64>, Vec<DVec3>, Vec<DVec3>) {
    let (mut area, mut nrm, mut cen) = (vec![0.0; count], vec![DVec3::ZERO; count], vec![DVec3::ZERO; count]);
    for (i, &l) in label.iter().enumerate() {
        let (l, a) = (l as usize, m.area[i]);
        area[l] += a;
        nrm[l] += m.n[i] * a;
        cen[l] += (m.p[i][0] + m.p[i][1] + m.p[i][2]) / 3.0 * a;
    }
    nrm.iter_mut().for_each(|n| *n /= n.length().max(1e-12));
    cen.iter_mut().zip(&area).for_each(|(c, a)| *c /= *a);
    (area, nrm, cen)
}

// ---------------------------------------------------------------- boxes
/// The orthonormal frame (rows) a box-like part's faces line up with: the biggest patch's normal, the biggest patch
/// perpendicular to it, their cross product; refined by the area-weighted mean of the normals near each axis. `tris` are
/// the part's triangles, `pid` its patches.
fn axis_frame(m: &Mesh, tris: &[u32], pn: &[DVec3], pa: &[f64], pid: &[u32]) -> Option<[DVec3; 3]> {
    let areas: Vec<f64> = pid.iter().map(|&p| pa[p as usize]).collect();
    let order = heaviest(&areas);
    let normal = |k: &u32| pn[pid[*k as usize] as usize];
    let e1 = normal(&order[0]);
    let square = |e1: DVec3, e2: DVec3| e2 - e1 * e1.dot(e2);
    let e2 = square(e1, order.iter().map(normal).find(|n| n.dot(e1).abs() < NEAR_PERP)?);
    let e2 = e2 / e2.length();
    let mut e = [e1, e2, e1.cross(e2)];
    let near = AXIS_ZERO.to_radians().cos();
    for _ in 0..2 {
        let mut sums = [DVec3::ZERO; 3];
        for &t in tris {
            let (n, w) = (m.n[t as usize], m.area[t as usize]);
            for (s, e) in sums.iter_mut().zip(&e) {
                let d = n.dot(*e);
                if d.abs() >= near {
                    *s += w * d.signum() * n;
                }
            }
        }
        for (e, s) in e.iter_mut().zip(sums) {
            if s.length() > 1e-12 {
                *e = s / s.length();
            }
        }
        let e2 = square(e[0], e[1]);
        let e2 = e2 / e2.length().max(1e-12);
        e = [e[0], e2, e[0].cross(e2)];
    }
    Some(e)
}

/// How much a part is a box (0..1), its axis shares strongest first and its frame. Its surface facing along three
/// orthogonal axes (full within [`AXIS_FULL`] degrees of an axis, none from [`AXIS_ZERO`]) must make up most of it, and
/// the second strongest axis must carry real surface: a plate has one dominant axis, a beam two, a box three.
fn box_weight(m: &Mesh, tris: &[u32], pn: &[DVec3], pa: &[f64], pid: &[u32]) -> Option<(f64, [f64; 3], [DVec3; 3])> {
    let e = axis_frame(m, tris, pn, pa, pid)?;
    let mut on: [Vec<f64>; 3] = Default::default();
    for &t in tris {
        let n = m.n[t as usize];
        let d = e.map(|e| n.dot(e).abs());
        let k = if d[1] > d[0] { 1 } else { 0 };
        let k = if d[2] > d[k] { 2 } else { k };
        let ang = d[k].clamp(0.0, 1.0).acos().to_degrees();
        on[k].push(ramp(-ang, [-AXIS_ZERO, -AXIS_FULL]) * m.area[t as usize]);
    }
    let whole = np::sum(&tris.iter().map(|&t| m.area[t as usize]).collect::<Vec<_>>());
    let share = falling(DVec3::from(on.map(|g| np::sum(&g))) / whole);
    Some((ramp(share[0] + share[1] + share[2], BOX_SHARE) * ramp(share[1], BOX_SECOND), share, e))
}

// ---------------------------------------------------------------- analysis
/// A loose part among the worst.
#[derive(Clone, Debug, Serialize)]
pub struct Component {
    pub object: String,
    pub part: usize,
    pub area: f64,
    pub share: f64,
    pub cuboid: f64,
    pub flat_hard: f64,
    pub score: f64,
    pub axes: [f64; 3],
    /// box extents, largest first
    pub size: [f64; 3],
    pub at: DVec3,
}

/// A big flat patch with a sharp rim.
#[derive(Clone, Debug, Serialize)]
pub struct Patch {
    pub object: String,
    pub area: f64,
    pub share: f64,
    pub rim: f64,
    pub normal: DVec3,
    pub at: DVec3,
}

/// What an object adds up to.
#[derive(Clone, Debug, Serialize)]
pub struct Object {
    pub area: f64,
    /// not said of an object that is not scored
    #[serde(skip_serializing_if = "Option::is_none")]
    pub share: Option<f64>,
    pub parts: usize,
    pub cuboid: f64,
    pub flat_hard: f64,
    pub score: f64,
}

fn named<S: Serializer>(rows: &[(String, Object)], s: S) -> Result<S::Ok, S::Error> {
    s.collect_map(rows.iter().map(|(k, v)| (k, v)))
}

/// How blocky some geometry is (see the module's words for the shares).
#[derive(Clone, Debug, Default, Serialize)]
pub struct Report {
    pub score: f64,
    pub cuboid_share: f64,
    pub flat_share: f64,
    pub hard_edge_share: f64,
    pub flat_hard_share: f64,
    pub area: f64,
    /// extents along the world's axes
    pub size: [f64; 3],
    pub diameter: f64,
    /// a patch is large from this area up
    pub big_area: f64,
    pub triangles: usize,
    /// degenerate triangles
    pub ignored: usize,
    pub parts: usize,
    pub objects: usize,
    /// worst first
    pub components: Vec<Component>,
    /// the biggest first
    pub patches: Vec<Patch>,
    /// ranked by what each adds to the score
    #[serde(serialize_with = "named")]
    pub by_object: Vec<(String, Object)>,
    #[serde(serialize_with = "named")]
    pub exempt: Vec<(String, Object)>,
}

/// What [`analyse`] measures by.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// weight of exempt parts (1 = like every other part)
    pub exempt_weight: f64,
    pub big_frac: f64,
    pub hard_deg: f64,
    pub patch_deg: f64,
    /// how many of the worst are listed
    pub worst: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { exempt_weight: 0.0, big_frac: BIG_FRAC, hard_deg: HARD_DEG, patch_deg: PATCH_DEG, worst: 8 }
    }
}

/// Blockiness of triangles in world space. `owner` is each triangle's index into `names` (empty: one object), `exempt`
/// the names counted at `exempt_weight` (0: measured and listed, not scored).
pub fn analyse(v: &[DVec3], t: &[[u32; 3]], owner: &[u32], names: &[String], exempt: &[String], by: &Limits) -> Report {
    let m = Mesh::new(v, t, owner);
    let n_obj = names.len().max(m.owner.iter().max().map_or(0, |o| *o as usize + 1)).max(1);
    let made: Vec<String>;
    let names = if names.is_empty() {
        made = (0..n_obj).map(|i| format!("object{i}")).collect();
        &made
    } else {
        names
    };
    let mut out = Report { triangles: m.len(), ignored: t.len() - m.len(), objects: names.len(), ..Default::default() };
    if m.is_empty() {
        return out;
    }
    let exempt: HashSet<&str> = exempt.iter().map(String::as_str).collect();
    let mut w_obj: Vec<f64> =
        names.iter().map(|n| if exempt.contains(n.as_str()) { by.exempt_weight } else { 1.0 }).collect();
    if !m.owner.iter().any(|&o| w_obj[o as usize] > 0.0) {
        w_obj.fill(1.0); // nothing but exempt parts: measure them all
    }
    let weight = |t: usize| w_obj[m.owner[t] as usize];
    let diam = diameter((0..m.len()).filter(|&t| weight(t) > 0.0).flat_map(|t| m.p[t]));
    let side = by.big_frac * diam;
    let big_area = side * side;
    let ((adj, (label, npatch)), (comp, nc)) = rayon::join(
        || {
            let adj = adjacency(&m);
            let grown = patches(&m, &adj.nbr, by.patch_deg);
            (adj, grown)
        },
        || components(&m),
    );
    let (pa, pn, pc) = patch_table(&m, &label, npatch);

    // the rim of each patch: the length of its edges to other patches, and the share that turns hard
    let (mut perim, mut hard_len) = (vec![[0.0; 2]; npatch], vec![[0.0; 2]; npatch]);
    let (mut touching, mut touching_hard) = (Vec::new(), Vec::new());
    for (i, e) in adj.t.iter().enumerate() {
        let at = e.map(|t| label[t as usize] as usize);
        if at[0] == at[1] {
            continue;
        }
        let (ln, hard) = (adj.length[i], adj.angle[i] > by.hard_deg);
        for (k, &p) in at.iter().enumerate() {
            perim[p][k] += ln;
            hard_len[p][k] += if hard { ln } else { 0.0 };
        }
        if at.iter().any(|&p| pa[p] >= big_area) {
            let ln = ln * weight(e[0] as usize).min(weight(e[1] as usize));
            touching.push(ln);
            if hard {
                touching_hard.push(ln);
            }
        }
    }
    let rim: Vec<f64> = perim
        .iter()
        .zip(&hard_len)
        .map(|(p, h)| if p[0] + p[1] > 0.0 { (h[0] + h[1]) / (p[0] + p[1]) } else { 0.0 })
        .collect();

    // parts
    let mut starts = vec![0u32; nc + 1];
    comp.iter().for_each(|&c| starts[c as usize + 1] += 1);
    (0..nc).for_each(|c| starts[c + 1] += starts[c]);
    let mut order = vec![0u32; m.len()];
    let mut next = starts.clone();
    for (t, &c) in comp.iter().enumerate() {
        order[next[c as usize] as usize] = t as u32;
        next[c as usize] += 1;
    }
    let min_part = MIN_PART * (diam * diam);
    struct Part {
        obj: usize,
        nth: usize,
        area: f64,
        flat: f64,
        flat_hard_area: f64,
        kappa: f64,
        axes: [f64; 3],
        size: [f64; 3],
        at: DVec3,
        flat_hard: f64,
        score: f64,
    }
    let mut parts: Vec<Part> = (0..nc)
        .into_par_iter()
        .map(|c| {
            let tris = &order[starts[c] as usize..starts[c + 1] as usize];
            let mut pid: Vec<u32> = tris.iter().map(|&t| label[t as usize]).collect();
            pid.sort_unstable();
            pid.dedup();
            let big = || pid.iter().map(|&p| p as usize).filter(|&p| pa[p] >= big_area);
            let corners = || tris.iter().flat_map(|&t| m.p[t as usize]);
            let (lo, hi) = bounds(corners());
            let area = tris.iter().fold(0.0, |a, &t| a + m.area[t as usize]);
            let mut part = Part {
                obj: m.owner[tris[0] as usize] as usize,
                nth: 0,
                area,
                flat: np::sum(&big().map(|p| pa[p]).collect::<Vec<_>>()),
                flat_hard_area: np::sum(&big().map(|p| pa[p] * rim[p]).collect::<Vec<_>>()),
                kappa: 0.0,
                axes: [0.0; 3],
                size: falling(hi - lo),
                at: (lo + hi) / 2.0,
                flat_hard: 0.0,
                score: 0.0,
            };
            if area >= min_part && tris.len() >= 4 {
                if let Some((kappa, axes, e)) = box_weight(&m, tris, &pn, &pa, &pid) {
                    let turned = DMat3::from_cols(e[0], e[1], e[2]).transpose();
                    let (lo, hi) = bounds(corners().map(|p| turned * p));
                    (part.kappa, part.axes, part.size) = (kappa, axes, falling(hi - lo));
                }
            }
            part.flat_hard = if area > 0.0 { (part.flat_hard_area / area).min(1.0) } else { 0.0 };
            part.score = 1.0 - (1.0 - part.kappa) * (1.0 - part.flat_hard);
            part
        })
        .collect();
    let mut seen = vec![0; names.len()];
    for p in &mut parts {
        p.nth = seen[p.obj];
        seen[p.obj] += 1;
    }

    let total_of = |f: &dyn Fn(&Part) -> f64| np::sum(&parts.iter().map(f).collect::<Vec<_>>());
    let total = total_of(&|p| p.area * w_obj[p.obj]);
    let (lo, hi) = bounds(m.p.iter().flatten().copied());
    out.area = total_of(&|p| p.area);
    out.size = (hi - lo).to_array();
    out.diameter = diam;
    out.big_area = big_area;
    out.parts = nc;
    out.hard_edge_share = np::sum(&touching_hard) / np::sum(&touching).max(1e-12);
    out.cuboid_share = total_of(&|p| p.area * w_obj[p.obj] * p.kappa) / total;
    out.flat_share = total_of(&|p| p.flat * w_obj[p.obj]) / total;
    out.flat_hard_share = total_of(&|p| p.flat_hard_area * w_obj[p.obj]) / total;
    out.score = total_of(&|p| p.area * w_obj[p.obj] * p.score) / total;

    let adds: Vec<f64> = parts.iter().map(|p| p.area * w_obj[p.obj] * p.score).collect();
    for c in heaviest(&adds).into_iter().take(by.worst).take_while(|&c| adds[c as usize] > 0.0) {
        let p = &parts[c as usize];
        out.components.push(Component {
            object: names[p.obj].clone(),
            part: p.nth,
            area: p.area,
            share: p.area * w_obj[p.obj] / total,
            cuboid: p.kappa,
            flat_hard: p.flat_hard,
            score: p.score,
            axes: p.axes,
            size: p.size,
            at: p.at,
        });
    }
    let mut own_p = vec![0; npatch];
    label.iter().zip(&m.owner).for_each(|(&l, &o)| own_p[l as usize] = o as usize);
    let shows: Vec<f64> = (0..npatch).map(|p| pa[p] * rim[p] * w_obj[own_p[p]]).collect();
    for p in heaviest(&shows).into_iter().take(by.worst).map(|p| p as usize) {
        if !(pa[p] >= big_area && rim[p] > 0.0 && w_obj[own_p[p]] > 0.0) {
            break;
        }
        out.patches.push(Patch {
            object: names[own_p[p]].clone(),
            area: pa[p],
            share: pa[p] / total,
            rim: rim[p],
            normal: pn[p],
            at: pc[p],
        });
    }
    for (j, name) in names.iter().enumerate() {
        let sum = |f: &dyn Fn(&Part) -> f64| {
            np::sum(&parts.iter().filter(|p| p.obj == j).map(f).collect::<Vec<_>>())
        };
        let count = seen[j];
        if count == 0 {
            continue;
        }
        let a = sum(&|p| p.area);
        let scored = !exempt.contains(name.as_str());
        let row = Object {
            area: a,
            share: scored.then_some(a * w_obj[j] / total),
            parts: count,
            cuboid: sum(&|p| p.area * p.kappa) / a,
            flat_hard: sum(&|p| p.flat_hard_area) / a,
            score: sum(&|p| p.area * p.score) / a,
        };
        if scored { &mut out.by_object } else { &mut out.exempt }.push((name.clone(), row));
    }
    let adds = |o: &Object| o.share.unwrap_or(0.0) * o.score;
    out.by_object.sort_by(|a, b| np::order(adds(&b.1), adds(&a.1)));
    out
}

// ---------------------------------------------------------------- shared by the check and the build-time guard
/// Vertices in the frame of a prop whose world matrix is `m`: the rigid inverse (scale stays metres).
pub fn to_frame(v: &[DVec3], m: &DMat4) -> Vec<DVec3> {
    let col = |k: usize| m.col(k).truncate() / m.col(k).truncate().length().max(1e-12);
    let back = DMat3::from_cols(col(0), col(1), col(2)).transpose();
    let at = m.w_axis.truncate();
    v.iter().map(|p| back * (*p - at)).collect()
}

/// What is wrong with a part, in one phrase.
pub fn why(c: &Component) -> String {
    if c.cuboid >= 0.5 {
        let axes = c.axes.iter().sum::<f64>() * 100.0;
        return format!("a box: flat faces on three axes make up {axes:.0}% of its surface");
    }
    if c.flat_hard >= 0.3 {
        return format!("flat panels with sharp edges ({:.0}% of its surface)", c.flat_hard * 100.0);
    }
    "partly boxy".into()
}

/// One line about the worst part of a report (`None` when nothing is boxy): which object and part, why, and how much of the
/// prop it is.
pub fn headline(r: &Report) -> Option<String> {
    let c = r.components.first()?;
    Some(format!("{} part {}: {}, {:.0}% of the prop", c.object, c.part, why(c), c.share * 100.0))
}

/// The key of a cached result: a digest of a geometry (vertices to 0.1 mm, triangles, owners, object names) and of
/// `params`. The same prop built at another place or turn gives the same key when passed through [`to_frame`].
pub fn fingerprint(v: &[DVec3], t: &[[u32; 3]], owner: &[u32], names: &[String], params: &[f64]) -> String {
    let mut h = blake3::Hasher::new();
    for p in v {
        h.update(bytemuck::cast_slice(&p.to_array().map(|x| np::rint(x * 1e4) as i64)));
    }
    h.update(bytemuck::cast_slice(t));
    h.update(bytemuck::cast_slice(owner));
    for n in names {
        h.update(&(n.len() as u64).to_le_bytes());
        h.update(n.as_bytes());
    }
    h.update(bytemuck::cast_slice(params));
    h.finalize().to_hex()[..24].into()
}

/// Whether a prop is built by a library builder (`library:<name>`, or a card file naming one). Only those are modelled
/// here.
pub fn is_library(prop: &str, card: &toml::Table) -> bool {
    prop.starts_with("library:")
        || card.get("builder").and_then(toml::Value::as_str).is_some_and(|b| b.starts_with("library:"))
}

/// The limit of a prop: its card's `form_max` (a thing that is a box by nature says 0.7), else [`HERO_MAX`].
pub fn card_limit(card: &toml::Table) -> f64 {
    let v = card.get("form_max");
    v.and_then(|v| v.as_float().or(v.as_integer().map(|n| n as f64))).unwrap_or(HERO_MAX)
}

/// The objects of a prop that count at weight 0: in `tagged` (marked so in the scene) or matching an entry (object name or
/// pattern) of the card's `form_exempt`.
pub fn card_exempt<'a>(names: &'a [String], tagged: &HashSet<String>, card: &toml::Table) -> Vec<&'a str> {
    let patterns: Vec<&str> = match card.get("form_exempt") {
        Some(toml::Value::String(s)) => vec![s],
        Some(toml::Value::Array(a)) => a.iter().filter_map(toml::Value::as_str).collect(),
        _ => Vec::new(),
    };
    let out = |n: &&String| tagged.contains(*n) || patterns.iter().any(|p| fnmatch(n, p));
    names.iter().filter(out).map(String::as_str).collect()
}
