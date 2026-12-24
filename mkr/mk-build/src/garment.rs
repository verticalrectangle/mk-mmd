//! A garment of a model mk did not build, made into a cloth copy for the cloth stage (docs/design.md: Cloth). The stage
//! reads the garment's faces off the cast member's own mesh and hands them over in the armature's space at rest: metres, z
//! up, the model facing -y, her left +x.
//!
//! A garment modelled with thickness (an outside and a lining, a closed shell: most MMD outfits) is simulated by its
//! outside. [`lining`] finds the inside: the faces wound toward the body (their normal toward the nearest bone) that
//! another face of the same piece covers, within a few millimetres outward. A face wound outward stays even where
//! something lies on it, a piece another piece lies on stays, and what is left out (a collar laid on the lapels, a flap,
//! every lining) follows it through the stage's binding. A garment cut in panels that share no vertex is all cloth: where
//! panels touch they are sewn ([`panels`], [`seams`]). [`make`] builds the copy's arrays, its faces triangles.
//!
//! Indices, choices and colours grade A; positions within 1e-9 of the Python before they are stored in 32 bits.

use crate::maths::smoothstep;
use anyhow::Result;
use glam::DVec3;
use mk_base::np;
use mk_base::xf::{BVHTree, Vector3};
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

pub type Tri = [u32; 3];

/// For each key its place among the different keys in order, and where each different key comes first.
fn unique<K: Ord + Copy + Send + Sync>(keys: &[K]) -> (Vec<u32>, Vec<u32>) {
    let mut order: Vec<u32> = (0..keys.len() as u32).collect();
    order.par_sort_unstable_by_key(|&i| (keys[i as usize], i));
    let (mut at, mut first) = (vec![0; keys.len()], Vec::new());
    for run in order.chunk_by(|&a, &b| keys[a as usize] == keys[b as usize]) {
        run.iter().for_each(|&i| at[i as usize] = first.len() as u32);
        first.push(run[0]);
    }
    (at, first)
}

/// The groups joined indices make: each knows the lowest of its own.
struct Joined(Vec<u32>);

impl Joined {
    fn new(n: usize) -> Self {
        Joined((0..n as u32).collect())
    }

    fn root(&mut self, mut i: u32) -> u32 {
        while self.0[i as usize] != i {
            self.0[i as usize] = self.0[self.0[i as usize] as usize];
            i = self.0[i as usize];
        }
        i
    }

    fn join(&mut self, a: u32, b: u32) {
        let (a, b) = (self.root(a), self.root(b));
        self.0[a.max(b) as usize] = a.min(b);
    }

    fn roots(mut self) -> Vec<u32> {
        (0..self.0.len() as u32).map(|i| self.root(i)).collect()
    }
}

/// Each vertex's welded vertex, and the welded positions: vertices at one place (to `tol` m, 1e-5) are one.
pub fn weld(v: &[DVec3], tol: f64) -> (Vec<u32>, Vec<DVec3>) {
    let keys: Vec<[i64; 3]> = v.iter().map(|p| p.to_array().map(|x| np::rint(x / tol) as i64)).collect();
    let (at, first) = unique(&keys);
    (at, first.into_iter().map(|i| v[i as usize]).collect())
}

/// The triangles of `t` over the new vertices `at`, less those that collapse.
fn over(t: &[Tri], at: &[u32]) -> Vec<Tri> {
    let whole = |t: &Tri| t[0] != t[1] && t[1] != t[2] && t[0] != t[2];
    t.iter().map(|t| t.map(|i| at[i as usize])).filter(whole).collect()
}

/// Each vertex's new vertex, the positions and the triangles: each vertex takes in those that edges of `t` shorter than
/// `short` metres lead to, none farther from it than that, and they are one at their mean (slivers a modeller left make a
/// cloth stiff and jittery there). A panel meshed finer than that all over becomes as coarse as `short`, never a point. The
/// faces that collapse or repeat another are dropped.
pub fn collapse(v: &[DVec3], t: &[Tri], short: f64) -> (Vec<u32>, Vec<DVec3>, Vec<Tri>) {
    let mut edges = tri_edges(t);
    edges.retain(|&[a, b]| v[a as usize].distance(v[b as usize]) < short);
    let ways = Ways::new(v, &edges);
    let mut at = vec![u32::MAX; v.len()];
    let (mut count, mut todo) = (0, Vec::new());
    for i in 0..v.len() {
        if at[i] != u32::MAX {
            continue;
        }
        at[i] = count;
        todo.push(i);
        while let Some(j) = todo.pop() {
            for &(k, _) in ways.of(j) {
                let k = k as usize;
                if at[k] == u32::MAX && v[k].distance(v[i]) < short {
                    at[k] = count;
                    todo.push(k);
                }
            }
        }
        count += 1;
    }
    let mut p = vec![(DVec3::ZERO, 0.0); count as usize];
    for (v, &i) in v.iter().zip(&at) {
        p[i as usize].0 += *v;
        p[i as usize].1 += 1.0;
    }
    let mut t = over(t, &at);
    let (_, first) = unique(&t.iter().map(|t| sorted(*t)).collect::<Vec<_>>());
    let mut keep = vec![false; t.len()];
    first.into_iter().for_each(|i| keep[i as usize] = true);
    let mut keep = keep.into_iter();
    t.retain(|_| keep.next().unwrap());
    (at, p.into_iter().map(|(p, n)| p / n).collect(), t)
}

fn sorted<const K: usize>(mut a: [u32; K]) -> [u32; K] {
    a.sort_unstable();
    a
}

fn corners(v: &[DVec3], t: &Tri) -> [DVec3; 3] {
    t.map(|i| v[i as usize])
}

/// The normal of a triangle, as long as twice its area.
fn cross(v: &[DVec3], t: &Tri) -> DVec3 {
    let [a, b, c] = corners(v, t);
    (b - a).cross(c - a)
}

fn unit(v: DVec3) -> DVec3 {
    v / v.length().max(1e-15)
}

pub fn face_normals(v: &[DVec3], t: &[Tri]) -> Vec<DVec3> {
    t.iter().map(|t| unit(cross(v, t))).collect()
}

/// Unit area-weighted vertex normals of triangles (as wound).
pub fn vertex_normals(v: &[DVec3], t: &[Tri]) -> Vec<DVec3> {
    let faces: Vec<DVec3> = t.iter().map(|t| cross(v, t)).collect();
    let mut n = vec![DVec3::ZERO; v.len()];
    for k in 0..3 {
        t.iter().zip(&faces).for_each(|(t, f)| n[t[k] as usize] += *f);
    }
    n.into_iter().map(unit).collect()
}

/// The unique edges of triangles, each sorted, in order.
pub fn tri_edges(t: &[Tri]) -> Vec<[u32; 2]> {
    let mut e: Vec<[u32; 2]> = t.iter().flat_map(|&[a, b, c]| [[a, b], [b, c], [c, a]].map(sorted)).collect();
    e.par_sort_unstable();
    e.dedup();
    e
}

/// A label per vertex of `n`: vertices joined by the triangles share one (the lowest index of the piece).
pub fn pieces(t: &[Tri], n: usize) -> Vec<u32> {
    let mut joined = Joined::new(n);
    for t in t {
        joined.join(t[0], t[1]);
        joined.join(t[1], t[2]);
    }
    joined.roots()
}

/// The point of the segment `a`..`b` nearest `p`.
pub fn closest_on_seg(p: DVec3, a: DVec3, b: DVec3) -> DVec3 {
    let ab = b - a;
    a + ((p - a).dot(ab) / ab.dot(ab).max(1e-18)).clamp(0.0, 1.0) * ab
}

/// The distance of `p` to the segment `a`..`b`.
pub fn seg_dist(p: DVec3, a: DVec3, b: DVec3) -> f64 {
    (p - closest_on_seg(p, a, b)).length()
}

/// The unit direction away from the nearest of the bones (segments `a[k]`..`b[k]`) at `p`.
pub fn outward(p: DVec3, a: &[DVec3], b: &[DVec3]) -> DVec3 {
    let mut best = (f64::INFINITY, 0);
    for k in 0..a.len() {
        let d = seg_dist(p, a[k], b[k]);
        if d < best.0 {
            best = (d, k);
        }
    }
    unit(p - closest_on_seg(p, a[best.1], b[best.1]))
}

/// The distance along `d` from `o` at which the ray meets the triangle, before or after (Moller-Trumbore).
fn ray_t(o: DVec3, d: DVec3, [v0, v1, v2]: [DVec3; 3]) -> Option<f64> {
    let (e1, e2) = (v1 - v0, v2 - v0);
    let p = d.cross(e2);
    let det = p.dot(e1);
    if det.abs() <= 1e-14 {
        return None;
    }
    let inv = 1.0 / det;
    let s = o - v0;
    let u = s.dot(p) * inv;
    let q = s.cross(e1);
    let v = q.dot(d) * inv;
    (u >= -1e-9 && v >= -1e-9 && u + v <= 1.0 + 1e-9).then(|| q.dot(e2) * inv)
}

fn centre(v: &[DVec3], t: &Tri) -> DVec3 {
    let [a, b, c] = corners(v, t);
    (a + b + c) / 3.0
}

/// A garment's inside, face by face: a face wound toward the body (its normal toward the nearest bone, segments
/// `a[k]`..`b[k]`) that a face of the same piece (`labels`, one per face; empty: all one piece) covers within `thick`
/// metres (0.003) outward.
pub fn lining(v: &[DVec3], t: &[Tri], a: &[DVec3], b: &[DVec3], labels: &[u32], thick: f64) -> Vec<bool> {
    // what a face reaches, a little more than `thick` round it: whatever is outside is not met
    let reach = thick + 1e-5;
    let boxes: Vec<(DVec3, DVec3)> = t
        .par_iter()
        .map(|t| {
            let [a, b, c] = corners(v, t);
            (a.min(b).min(c) - reach, a.max(b).max(c) + reach)
        })
        .collect();
    let label = |f: usize| labels.get(f).copied().unwrap_or(0);
    t.par_iter()
        .enumerate()
        .map(|(f, tri)| {
            let c = centre(v, tri);
            let r = outward(c, a, b);
            if unit(cross(v, tri)).dot(r) >= 0.0 {
                return false;
            }
            (0..t.len()).any(|g| {
                let (lo, hi) = boxes[g];
                // another piece lying on it is not its outside
                c.cmpge(lo).all()
                    && c.cmple(hi).all()
                    && label(g) == label(f)
                    && ray_t(c, r, corners(v, &t[g])).is_some_and(|t| t > 1e-5 && t <= thick)
            })
        })
        .collect()
}

fn area(v: &[DVec3], t: &Tri) -> f64 {
    0.5 * cross(v, t).length()
}

fn tree(v: &[DVec3], t: &[Tri]) -> Result<BVHTree> {
    BVHTree::from_polygons(&v.iter().map(|p| Vector3::from(*p)).collect::<Vec<_>>(), t, 0.0)
}

/// A panel under this share of the largest one's area is a trim (a button, a loop), no cloth of its own.
const TRIM: f64 = 0.02;
/// A panel with this share of its vertices on a larger one lies on it (a pocket, a second layer) and follows it.
const LIES: f64 = 0.9;
/// A panel's rim is sewn to what is nearer than this (m).
const SEAM: f64 = 0.005;

/// The faces `keep` of `t` that are cloth: every panel (a connected part) but trims and what lies within `thick` metres on a
/// larger one all over; those follow the cloth through the binding.
fn panels(v: &[DVec3], t: &[Tri], mut keep: Vec<bool>, thick: f64) -> Result<Vec<bool>> {
    let kept: Vec<Tri> = t.iter().zip(&keep).filter(|(_, k)| **k).map(|(t, _)| *t).collect();
    let labels = pieces(&kept, v.len());
    let mut parts: BTreeMap<u32, (f64, Vec<Tri>)> = BTreeMap::new();
    for t in &kept {
        let part = parts.entry(labels[t[0] as usize]).or_default();
        part.0 += area(v, t);
        part.1.push(*t);
    }
    let mut parts: Vec<(u32, (f64, Vec<Tri>))> = parts.into_iter().collect();
    parts.sort_by(|a, b| np::order(b.1.0, a.1.0));
    let mut cloth = BTreeSet::new();
    let mut faces: Vec<Tri> = Vec::new();
    for (label, (size, part)) in &parts {
        if !cloth.is_empty() {
            if *size < TRIM * parts[0].1.0 {
                break;
            }
            let under = tree(v, &faces)?;
            let (ids, _) = used(part, v.len());
            let on = ids.par_iter().filter(|&&i| under.find_nearest(v[i as usize].into(), Some(thick as f32)).is_some()).count();
            if on as f64 >= LIES * ids.len() as f64 {
                continue;
            }
        }
        cloth.insert(*label);
        faces.extend(part);
    }
    keep.iter_mut().zip(t).for_each(|(k, t)| *k = *k && cloth.contains(&labels[t[0] as usize]));
    Ok(keep)
}

/// What holds a garment's panels together, vertex by vertex: each vertex on a panel's rim with the corners of another
/// panel's nearest face, where that is within [`SEAM`].
fn seams(v: &[DVec3], t: &[Tri]) -> Result<Vec<[u32; 2]>> {
    let labels = pieces(t, v.len());
    let mut sides: Vec<[u32; 2]> = t.iter().flat_map(|&[a, b, c]| [[a, b], [b, c], [c, a]].map(sorted)).collect();
    sides.par_sort_unstable();
    let mut rims: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    for side in sides.chunk_by(|a, b| a == b).filter(|s| s.len() == 1) {
        rims.entry(labels[side[0][0] as usize]).or_default().extend(side[0]);
    }
    let mut out = Vec::new();
    for (panel, rim) in rims {
        let others: Vec<Tri> = t.iter().filter(|t| labels[t[0] as usize] != panel).copied().collect();
        if others.is_empty() {
            break;
        }
        let near = tree(v, &others)?;
        for i in rim {
            if let Some(hit) = near.find_nearest(v[i as usize].into(), Some(SEAM as f32)) {
                out.extend(others[hit.index as usize].map(|k| sorted([i, k])));
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// `keep` less the faces that make an edge of the kept ones carry more than two: on each such edge the two largest stay
/// (what the binding and the cloth expect; the others still follow through the binding).
pub fn manifold(v: &[DVec3], t: &[Tri], mut keep: Vec<bool>) -> Vec<bool> {
    loop {
        let mut edges: Vec<([u32; 2], u32)> = Vec::new();
        for (f, &[a, b, c]) in t.iter().enumerate().filter(|(f, _)| keep[*f]) {
            edges.extend([[a, b], [b, c], [c, a]].map(|e| (sorted(e), f as u32)));
        }
        edges.par_sort_unstable();
        let mut done = true;
        for run in edges.chunk_by(|a, b| a.0 == b.0).filter(|r| r.len() > 2) {
            done = false;
            let mut faces: Vec<u32> = run.iter().map(|r| r.1).collect();
            faces.sort_by(|&a, &b| np::order(area(v, &t[b as usize]), area(v, &t[a as usize])));
            faces[2..].iter().for_each(|&f| keep[f as usize] = false);
        }
        if done {
            return keep;
        }
    }
}

/// How an unbuttoned jacket hangs open.
#[derive(Clone, Copy, Debug)]
pub struct Open {
    /// degrees each front panel slides round the torso
    pub deg: f64,
    /// rest height (m) it is unbuttoned below (the lapels above stay), and the metres it eases in over
    pub below: Option<f64>,
    pub fade: f64,
    /// a point's middle is that of the cloth within this many metres of its height
    pub band: f64,
    /// the whole of it within this many degrees of straight ahead, none from `side` degrees round
    pub full: f64,
    pub side: f64,
}

impl Open {
    pub fn new(deg: f64) -> Self {
        Open { deg, below: None, fade: 0.06, band: 0.02, full: 20.0, side: 90.0 }
    }
}

/// The cloth copy's points `s` (faces `f`) as an unbuttoned jacket hangs: each point of a front panel slides round the
/// torso toward its panel's side, about the vertical line through the middle of the free cloth at its height, so it stays
/// as far from the body and nothing comes forward. `free` is each point's share, 0..1 (0: a pinned shoulder, a sleeve). A
/// panel is a part of the free cloth in front of its middle that the faces join, on the side of its mean x: a lapped
/// closure crosses x = 0 and its overlap goes with its own panel.
pub fn open_front(s: &[DVec3], f: &[Tri], free: &[f64], o: &Open) -> Vec<DVec3> {
    let share = |i: usize| {
        let eased = o.below.map_or(1.0, |below| smoothstep((below - s[i].z) / o.fade.max(1e-9)));
        free[i] * eased
    };
    let torso: Vec<DVec3> = (0..s.len()).filter(|&i| free[i] > 0.0).map(|i| s[i]).collect();
    if torso.is_empty() {
        return s.to_vec();
    }
    let middle = np::median(&torso.iter().map(|p| p.y).collect::<Vec<_>>());
    let front = |i: usize| free[i] > 0.0 && s[i].y < middle;
    let panels: Vec<Tri> = f.iter().filter(|t| t.iter().all(|&i| front(i as usize))).copied().collect();
    let labels = pieces(&panels, s.len());
    let mut across: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
    for i in (0..s.len()).filter(|&i| front(i)) {
        across.entry(labels[i]).or_default().push(s[i].x);
    }
    let side: BTreeMap<u32, f64> = across.into_iter().map(|(l, x)| (l, np::mean(&x))).collect();
    (0..s.len())
        .into_par_iter()
        .map(|i| {
            let p = s[i];
            let free = if free[i] > 0.0 { share(i) } else { 0.0 };
            if free <= 0.0 {
                return p;
            }
            let near = torso.iter().filter(|q| (q.z - p.z).abs() < o.band);
            let (lo, hi) = near.fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), q| (lo.min(*q), hi.max(*q)));
            let c = 0.5 * (lo + hi);
            let (dx, dy) = (p.x - c.x, p.y - c.y);
            // 0 straight ahead, 90 at her side
            let round = dx.atan2(-dy).to_degrees().abs();
            let w = 1.0 - smoothstep((round - o.full) / (o.side - o.full).max(1e-9));
            // her left panel toward +x, her right toward -x
            let left = if front(i) { side[&labels[i]] >= 0.0 } else { p.x >= 0.0 };
            let (sn, cs) = (o.deg.to_radians() * free * w * if left { 1.0 } else { -1.0 }).sin_cos();
            DVec3::new(c.x + dx * cs - dy * sn, c.y + dx * sn + dy * cs, p.z)
        })
        .collect()
}

/// `t` wound outward: each sheet's faces made to agree with their neighbours (two faces that share an edge cross it in
/// opposite directions; an edge of more than two faces joins nothing), then each sheet turned as most of its area says
/// (its normals away from the nearest of the bones `a[k]`..`b[k]`). A face whose nearest bone is the wrong one (the side of
/// the torso just under an arm's bone) goes with its sheet, and a model wound either way comes out one way.
pub fn orient(v: &[DVec3], t: &[Tri], a: &[DVec3], b: &[DVec3]) -> Vec<Tri> {
    let mut t = t.to_vec();
    let edge = |t: &[Tri], i: u32| {
        let (f, k) = (i as usize / 3, i as usize % 3);
        [t[f][k], t[f][(k + 1) % 3]]
    };
    let mut keyed: Vec<([u32; 2], u32)> = (0..3 * t.len() as u32).map(|i| (sorted(edge(&t, i)), i)).collect();
    keyed.par_sort_unstable();
    let mut pairs: Vec<[u32; 2]> =
        keyed.chunk_by(|a, b| a.0 == b.0).filter(|r| r.len() == 2).map(|r| [r[0].1, r[1].1]).collect();
    pairs.sort_unstable();
    // the neighbours of each face, and whether they cross the edge the same way (one of them turns)
    let mut nb: Vec<[(u32, bool); 3]> = vec![[(u32::MAX, false); 3]; t.len()];
    let mut count = vec![0u8; t.len()];
    for [i, j] in pairs {
        let same = edge(&t, i) == edge(&t, j);
        for (f, g) in [(i / 3, j / 3), (j / 3, i / 3)] {
            nb[f as usize][count[f as usize] as usize] = (g, same);
            count[f as usize] += 1;
        }
    }
    let mut flip = vec![false; t.len()];
    let mut sheet = vec![u32::MAX; t.len()];
    let mut stack = Vec::new();
    let mut sheets = 0;
    for s in 0..t.len() {
        if sheet[s] != u32::MAX {
            continue;
        }
        sheet[s] = sheets;
        stack.push(s);
        while let Some(f) = stack.pop() {
            for &(g, same) in &nb[f][..count[f] as usize] {
                let g = g as usize;
                if sheet[g] == u32::MAX {
                    sheet[g] = sheets;
                    flip[g] = flip[f] ^ same;
                    stack.push(g);
                }
            }
        }
        sheets += 1;
    }
    t.iter_mut().zip(&flip).filter(|(_, f)| **f).for_each(|(t, _)| t.reverse());
    let says: Vec<f64> = t.par_iter().map(|t| cross(v, t).dot(outward(centre(v, t), a, b))).collect();
    let mut vote = vec![0.0; sheets as usize];
    sheet.iter().zip(says).for_each(|(&s, x)| vote[s as usize] += x);
    t.iter_mut().zip(&sheet).filter(|(_, s)| vote[**s as usize] < 0.0).for_each(|(t, _)| t.reverse());
    t
}

/// Shares of `k` bones for each of some vertices, row after row.
#[derive(Clone, Copy, Debug)]
pub struct Weights<'a> {
    pub w: &'a [f64],
    pub k: usize,
}

impl Weights<'_> {
    /// The rows added up onto `n` vertices by `at`, those of `used` kept, each made to add up to 1.
    fn gathered(&self, at: &[u32], n: usize, used: &[u32]) -> Vec<f64> {
        let k = self.k;
        let mut all = vec![0.0; n * k];
        for (row, &i) in self.w.chunks_exact(k).zip(at) {
            all[i as usize * k..][..k].iter_mut().zip(row).for_each(|(a, w)| *a += w);
        }
        let mut out = Vec::with_capacity(used.len() * k);
        for &i in used {
            let row = &all[i as usize * k..][..k];
            let sum = np::sum(row);
            out.extend(row.iter().map(|w| if sum > 0.0 { w / sum } else { *w }));
        }
        out
    }
}

/// What the armature carries of a garment: all of it above `above` metres (rest height), none below `above - fade`.
#[derive(Clone, Copy, Debug)]
pub struct Pin {
    pub above: f64,
    pub fade: f64,
}

/// The vertices the arm bones carry most of hold the share `hold` toward their arm (a sleeve on an arm that moves faster
/// than cloth) and collide, or not, with the body.
#[derive(Clone, Copy, Debug)]
pub struct Sleeves {
    pub hold: f64,
    pub collides: bool,
}

impl Default for Sleeves {
    fn default() -> Self {
        Sleeves { hold: 0.9, collides: false }
    }
}

/// How a cloth copy is made.
#[derive(Clone, Copy, Debug)]
pub struct Making {
    pub pin: Option<Pin>,
    pub sleeves: Option<Sleeves>,
    /// the collider set in along its normals (m), so the cloth's rest shape is clear of it
    pub inset: f64,
    /// the body further than this from the garment is left out of the collider (m)
    pub reach: f64,
    /// what [`lining`] takes for one garment's thickness (m)
    pub thick: f64,
    /// edges shorter than this (m) are collapsed
    pub short: f64,
}

impl Default for Making {
    fn default() -> Self {
        Making { pin: None, sleeves: None, inset: 0.003, reach: 0.15, thick: 0.003, short: 0.003 }
    }
}

/// A part of a model: its vertices, triangles and their weights over the stage's bones.
#[derive(Clone, Copy, Debug)]
pub struct Skin<'a> {
    pub v: &'a [DVec3],
    pub t: &'a [Tri],
    pub w: Weights<'a>,
}

/// A garment's cloth copy and the body it collides with.
#[derive(Clone, Debug, Default)]
pub struct Copied {
    pub sim: Vec<[f32; 3]>,
    pub sim_faces: Vec<Tri>,
    /// the vertices of different panels held to each other
    pub seams: Vec<[u32; 2]>,
    /// how much of each vertex the armature carries
    pub pins: Vec<f32>,
    /// how much each holds toward its arm
    pub holds: Vec<f32>,
    pub collides: Vec<u8>,
    pub sim_weights: Vec<f32>,
    pub collide: Vec<[f32; 3]>,
    pub collide_faces: Vec<Tri>,
    pub collide_weights: Vec<f32>,
}

fn narrow(p: &[DVec3]) -> Vec<[f32; 3]> {
    p.iter().map(|p| p.as_vec3().to_array()).collect()
}

fn narrowed(w: &[f64]) -> Vec<f32> {
    w.iter().map(|w| *w as f32).collect()
}

/// The vertices triangles use, in order, and the triangles over them.
fn used(t: &[Tri], n: usize) -> (Vec<u32>, Vec<Tri>) {
    let mut at = vec![u32::MAX; n];
    t.iter().flatten().for_each(|&i| at[i as usize] = 0);
    let mut ids = Vec::new();
    for (i, a) in at.iter_mut().enumerate().filter(|(_, a)| **a == 0) {
        *a = ids.len() as u32;
        ids.push(i as u32);
    }
    (ids, t.iter().map(|t| t.map(|i| at[i as usize])).collect())
}

/// The cloth copy of `garment`. `a[k]`..`b[k]` are the bones' rest segments (what [`lining`] measures outward from),
/// `arm` which of them are the arms', `body` the skin under it.
pub fn make(garment: &Skin, a: &[DVec3], b: &[DVec3], arm: &[bool], body: &Skin, m: &Making) -> Result<Copied> {
    let (at, v) = weld(garment.v, 1e-5);
    let (collapsed, v, t) = collapse(&v, &over(garment.t, &at), m.short);
    let at: Vec<u32> = at.iter().map(|&i| collapsed[i as usize]).collect(); // a raw vertex -> its collapsed one
    let labels = pieces(&t, v.len());
    let face_labels: Vec<u32> = t.iter().map(|t| labels[t[0] as usize]).collect();
    let mut keep = lining(&v, &t, a, b, &face_labels, m.thick);
    keep.iter_mut().for_each(|k| *k = !*k);
    let keep = panels(&v, &t, manifold(&v, &t, keep), m.thick)?;
    let kept: Vec<Tri> = t.iter().zip(keep).filter(|(_, k)| *k).map(|(t, _)| *t).collect();
    let (ids, faces) = used(&kept, v.len());
    let s: Vec<DVec3> = ids.iter().map(|&i| v[i as usize]).collect();
    let faces = orient(&s, &faces, a, b);
    let seams = seams(&s, &faces)?;
    let k = garment.w.k;
    let weights = garment.w.gathered(&at, v.len(), &ids);
    let pins = s.iter().map(|p| m.pin.map_or(0.0, |c| smoothstep((p.z - (c.above - c.fade)) / c.fade.max(1e-9)))).collect::<Vec<_>>();
    let (mut holds, mut collides) = (vec![0.0f32; s.len()], vec![1u8; s.len()]);
    if let Some(sl) = m.sleeves {
        let mut on = Vec::new();
        for (i, row) in weights.chunks_exact(k).enumerate() {
            on.clear();
            on.extend(row.iter().zip(arm).filter(|(_, a)| **a).map(|(w, _)| *w));
            if np::sum(&on) > 0.5 {
                holds[i] = sl.hold as f32;
                collides[i] = sl.collides as u8;
            }
        }
    }
    // the body under it: welded, the faces near the garment wound outward (the cloth found inside a face goes back out
    // along its normal; models wind a double-sided skirt or a lined shirt either way), set in
    let (body_at, bv) = weld(body.v, 1e-5);
    let bt = over(body.t, &body_at);
    let (lo, hi) = s.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
    let near: Vec<bool> = bv
        .par_iter()
        .map(|p| {
            p.cmpge(lo - m.reach).all()
                && p.cmple(hi + m.reach).all()
                && s.iter().any(|q| (*p - *q).length() < m.reach)
        })
        .collect();
    let bt: Vec<Tri> = bt.into_iter().filter(|t| t.iter().all(|&i| near[i as usize])).collect();
    let (body_ids, bt) = used(&bt, bv.len());
    let mut under: Vec<DVec3> = body_ids.iter().map(|&i| bv[i as usize]).collect();
    let bt = orient(&under, &bt, a, b);
    let normals = vertex_normals(&under, &bt);
    under.iter_mut().zip(normals).for_each(|(p, n)| *p -= n * m.inset);
    Ok(Copied {
        sim: narrow(&s),
        sim_faces: faces,
        seams,
        pins: narrowed(&pins),
        holds,
        collides,
        sim_weights: narrowed(&weights),
        collide: narrow(&under),
        collide_faces: bt,
        collide_weights: narrowed(&body.w.gathered(&body_at, bv.len(), &body_ids)),
    })
}

// ---------------------------------------------------------------------------------------------------------- binding
/// The unique edges of faces, each sorted, in order: triangles, quads, or quads whose last index is negative (a triangle).
pub fn face_edges<const K: usize>(f: &[[i32; K]]) -> Vec<[u32; 2]> {
    let mut e = Vec::with_capacity(f.len() * K);
    for f in f {
        let n = if f[K - 1] < 0 { K - 1 } else { K };
        e.extend((0..n).map(|i| sorted([f[i] as u32, f[(i + 1) % n] as u32])));
    }
    e.par_sort_unstable();
    e.dedup();
    e
}

/// Each vertex's neighbours along some edges and how far they are.
struct Ways {
    start: Vec<u32>,
    to: Vec<(u32, f64)>,
}

impl Ways {
    fn new(v: &[DVec3], e: &[[u32; 2]]) -> Self {
        let mut start = vec![0u32; v.len() + 1];
        e.iter().flatten().for_each(|&i| start[i as usize + 1] += 1);
        (0..v.len()).for_each(|i| start[i + 1] += start[i]);
        let mut next = start.clone();
        let mut to = vec![(0, 0.0); 2 * e.len()];
        for &[a, b] in e {
            let d = (v[a as usize] - v[b as usize]).length();
            for (i, j) in [(a, b), (b, a)] {
                to[next[i as usize] as usize] = (j, d);
                next[i as usize] += 1;
            }
        }
        Ways { start, to }
    }

    fn of(&self, i: usize) -> &[(u32, f64)] {
        &self.to[self.start[i] as usize..self.start[i + 1] as usize]
    }
}

/// A distance in the heap: no nan comes in.
#[derive(PartialEq, PartialOrd)]
struct Far(f64);

impl Eq for Far {}

#[allow(clippy::derive_ord_xor_partial_ord)]
impl Ord for Far {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&o.0)
    }
}

/// The shortest ways from some vertices along the edges to every other within a limit, and the label each comes with.
#[derive(Default)]
struct Grown {
    dist: Vec<f64>,
    label: Vec<i64>,
    met: Vec<u32>,
    heap: BinaryHeap<Reverse<(Far, u32)>>,
}

impl Grown {
    fn grow(&mut self, ways: &Ways, seeds: impl IntoIterator<Item = (u32, i64)>, limit: f64) {
        let n = ways.start.len() - 1;
        self.dist.resize(n, f64::INFINITY);
        self.label.resize(n, -1);
        for i in self.met.drain(..) {
            self.dist[i as usize] = f64::INFINITY;
            self.label[i as usize] = -1;
        }
        for (s, label) in seeds {
            if self.dist[s as usize] > 0.0 {
                self.dist[s as usize] = 0.0;
                self.label[s as usize] = label;
                self.met.push(s);
                self.heap.push(Reverse((Far(0.0), s)));
            }
        }
        while let Some(Reverse((Far(d), i))) = self.heap.pop() {
            if d > self.dist[i as usize] {
                continue;
            }
            for &(j, w) in ways.of(i as usize) {
                let dj = d + w;
                if dj < self.dist[j as usize] && dj <= limit {
                    if self.dist[j as usize] == f64::INFINITY {
                        self.met.push(j);
                    }
                    self.dist[j as usize] = dj;
                    self.label[j as usize] = self.label[i as usize];
                    self.heap.push(Reverse((Far(dj), j)));
                }
            }
        }
    }
}

/// Pairs (i < j) of the copy's free vertices (`s`, its faces `f`) that lie within `near` metres (0.02) of each other but
/// more than `far` metres (0.15) apart along its edges: one part of the cloth lapped over another (a jacket's closure, a
/// wrap skirt), where a point bound to the nearest of the cloth may follow the wrong part.
pub fn laps<const K: usize>(s: &[DVec3], f: &[[i32; K]], free: &[bool], near: f64, far: f64) -> Vec<[u32; 2]> {
    let ids: Vec<u32> = (0..s.len() as u32).filter(|&i| free[i as usize]).collect();
    if ids.len() < 2 {
        return Vec::new();
    }
    let ways = Ways::new(s, &face_edges(f));
    let beside = |i: u32, j: u32| {
        let of = |i: u32| ways.of(i as usize).iter().map(|n| n.0);
        of(i).any(|n| n == j || of(j).any(|m| m == n)) // within two edges of each other
    };
    ids.par_iter()
        .enumerate()
        .map_init(Grown::default, |g, (k, &i)| {
            let close = |j: &&u32| (s[i as usize] - s[**j as usize]).length() < near && !beside(i, **j);
            let mut js: Vec<u32> = ids[k + 1..].iter().filter(close).copied().collect();
            if !js.is_empty() {
                g.grow(&ways, [(i, 0)], far);
                js.retain(|&j| g.dist[j as usize] > far);
            }
            js.into_iter().map(|j| [i, j]).collect::<Vec<_>>()
        })
        .flatten_iter()
        .collect()
}

/// A colour per vertex of the copy (`s`, its faces `f`) such that the two ends of every lap differ: the ends the copy's
/// edges join are one cluster, clusters that lap over each other take different colours (two where that is enough, else as
/// many as it takes), and every other vertex the colour of the nearest end along the edges (0 where none is). A pair whose
/// ends are one cluster cannot be told apart and is left as it is.
pub fn lap_colours<const K: usize>(s: &[DVec3], f: &[[i32; K]], pairs: &[[u32; 2]]) -> Vec<i64> {
    if pairs.is_empty() {
        return vec![0; s.len()];
    }
    let edges = face_edges(f);
    let mut on = vec![false; s.len()];
    pairs.iter().flatten().for_each(|&i| on[i as usize] = true);
    let mut joined = Joined::new(s.len());
    edges.iter().filter(|e| on[e[0] as usize] && on[e[1] as usize]).for_each(|e| joined.join(e[0], e[1]));
    let cluster = joined.roots();
    let mut beside: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    for [i, j] in pairs {
        let (a, b) = (cluster[*i as usize], cluster[*j as usize]);
        if a != b {
            beside.entry(a).or_default().insert(b);
            beside.entry(b).or_default().insert(a);
        }
    }
    let mut colour: BTreeMap<u32, i64> = BTreeMap::new();
    for &c0 in beside.keys() {
        if colour.contains_key(&c0) {
            continue;
        }
        // breadth first: two colours when they do
        colour.insert(c0, 0);
        let mut queue = std::collections::VecDeque::from([c0]);
        while let Some(c) = queue.pop_front() {
            for &d in &beside[&c] {
                if !colour.contains_key(&d) {
                    let taken: BTreeSet<i64> = beside[&d].iter().filter_map(|x| colour.get(x).copied()).collect();
                    colour.insert(d, (0..).find(|k| !taken.contains(k)).unwrap());
                    queue.push_back(d);
                }
            }
        }
    }
    let seeds: Vec<(u32, i64)> = (0..s.len())
        .filter(|&i| on[i])
        .filter_map(|i| colour.get(&cluster[i]).map(|c| (i as u32, *c)))
        .collect();
    let mut g = Grown::default();
    g.grow(&Ways::new(s, &edges), seeds, f64::INFINITY);
    g.label.into_iter().map(|l| l.max(0)).collect()
}

/// The colour of the cloth each vertex of a mesh bound to it follows (`r`, its edges `e`): a vertex lying on the copy
/// (`on`) takes the colour where it lies (`at`); any other, along the mesh's own edges, that of the nearest vertex lying on
/// it (a lining its own side's, not that of the part lapped over it), or `at` where no edge leads to one.
pub fn bound_colours(r: &[DVec3], e: &[[u32; 2]], on: &[bool], at: &[i64]) -> Vec<i64> {
    let seeds = (0..r.len()).filter(|&i| on[i]).map(|i| (i as u32, at[i]));
    let mut g = Grown::default();
    g.grow(&Ways::new(r, e), seeds, f64::INFINITY);
    g.label.iter().zip(at).map(|(&l, &at)| if l >= 0 { l } else { at }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sheet facing -y at `y`, from `lo` to `hi` (x, z), its squares `step` m wide, added to a mesh.
    fn sheet(v: &mut Vec<DVec3>, t: &mut Vec<Tri>, y: f64, lo: [f64; 2], hi: [f64; 2], step: f64) {
        let [n, m] = [0, 1].map(|k| ((hi[k] - lo[k]) / step).round() as u32);
        let first = v.len() as u32;
        v.extend((0..=m).flat_map(|j| (0..=n).map(move |i| DVec3::new(lo[0] + f64::from(i) * step, y, lo[1] + f64::from(j) * step))));
        for (i, j) in (0..m).flat_map(|j| (0..n).map(move |i| (i, j))) {
            let a = first + j * (n + 1) + i;
            t.extend([[a, a + 1, a + n + 2], [a, a + n + 2, a + n + 1]]);
        }
    }

    #[test]
    fn panels_that_touch_are_sewn_and_loose_ones_are_not() {
        let (mut v, mut t) = (Vec::new(), Vec::new());
        sheet(&mut v, &mut t, -0.1, [-0.2, 0.5], [0.2, 1.0], 0.01); // a front
        sheet(&mut v, &mut t, -0.102, [-0.05, 0.995], [0.05, 1.095], 0.001); // a yoke over its top, meshed fine
        sheet(&mut v, &mut t, -0.1, [0.25, 0.5], [0.45, 1.0], 0.01); // another front, 5 cm off
        sheet(&mut v, &mut t, -0.102, [-0.15, 0.6], [-0.05, 0.7], 0.01); // a pocket on the first
        let w = vec![1.0; v.len()];
        let garment = Skin { v: &v, t: &t, w: Weights { w: &w, k: 1 } };
        let none = Skin { v: &[], t: &[], w: Weights { w: &[], k: 1 } };
        let (a, b) = ([DVec3::ZERO], [DVec3::new(0.0, 0.0, 2.0)]);
        let c = make(&garment, &a, &b, &[false], &none, &Making::default()).unwrap();
        let labels = pieces(&c.sim_faces, c.sim.len());
        let of = |x: f32, z: f32| labels[c.sim.iter().position(|p| (p[0] - x).abs() < 6e-3 && (p[2] - z).abs() < 6e-3).unwrap()];
        let (front, yoke) = (of(-0.2, 0.5), of(0.0, 1.09));
        assert_eq!(labels.iter().collect::<BTreeSet<_>>().len(), 3, "two fronts and a yoke are cloth, the pocket follows");
        let yoked: Vec<f32> = c.sim.iter().zip(&labels).filter(|(_, l)| **l == yoke).map(|(p, _)| p[2]).collect();
        assert!(yoked.len() > 400 && yoked.iter().any(|z| *z > 1.09), "a finely meshed panel keeps its shape");
        assert!(c.seams.len() > 20, "the yoke is sewn to the front");
        assert!(c.seams.iter().all(|s| sorted(s.map(|i| labels[i as usize])) == sorted([front, yoke])), "nothing else is");
    }
}
