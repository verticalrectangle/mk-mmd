//! Catmull-Clark subdivision of a cage with semi-sharp creases.
//!
//! For a fixed topology and crease set every rule is a fixed linear mix of the cage's vertices, so what was worked out for the
//! positions carries everything else that lives on them: [`Subdivided::apply`] for morph offsets (the same mix) and for vertex
//! weights (plain means, which stay in 0..1).
//!
//! Numbering, grade A against the Python's `model/subdiv.py` (weights, morphs and edges are keyed by it); positions grade B:
//! - vertices: the n cage vertices first (same indices, moved by the vertex rules), then for every level the edge points of the
//!   mesh before it, ordered by the pair (lower, higher vertex) of the edge they split, then its face points in face order.
//! - faces: always quads from level 1 on. A face with corners v_0..v_(k-1) gives k quads in a row, quad j being
//!   [v_j, edge point (v_j, v_j+1), face point, edge point (v_j-1, v_j)].
//! - uv: 4 corners per fine quad in the same order.
//!
//! Rules, per level (a crease c in 0..1 has sharpness s = 10 c^2):
//! - face point: mean of the face's vertices.
//! - edge point: smooth (a + b + F1 + F2) / 4; sharp (s >= 1) the midpoint; between them blended by s. Boundary edges and
//!   non-manifold ones (three or more faces) are infinitely sharp.
//! - vertex point: K = the incident edges that are sharp now (s > 0), K' = those still sharp after this level (s > 1). Fewer
//!   than 2 select the smooth rule (F_avg + 2 R_avg + (n - 3) P) / n, exactly 2 the crease rule (A + 6 P + B) / 8, 3 or more the
//!   corner rule (P stays). When the rule of K is not that of K', edges are fading out: the two are blended by the mean s of
//!   the fading edges.
//! - splitting an edge gives two with sharpness max(0, s - 1).
//! - uv: linear within each face, so seams never move or blur.

use crate::geo::Faces;
use crate::mesh::Mesh;
use crate::poly::Poly;
use anyhow::{Result, bail, ensure};
use glam::{DVec2, DVec3};
use std::collections::HashSet;
use std::ops::{Add, Mul};

const NONE: u32 = u32::MAX;

/// What can be carried through a subdivision: weights, offsets, positions, colours.
pub trait Linear: Copy + Default + Add<Output = Self> + Mul<f64, Output = Self> {}

impl<T: Copy + Default + Add<Output = T> + Mul<f64, Output = T>> Linear for T {}

/// Blender's edge crease (0..1, clamped) as sharpness: 10 c^2. 1 is sharp for any practical number of levels, about 0.316 for one
/// level.
pub fn crease_to_sharpness(c: f64) -> f64 {
    let c = c.clamp(0.0, 1.0);
    10.0 * c * c
}

/// The edges of a mesh: numbered by the sorted pair of their vertices.
struct Topo {
    pub nv: usize,
    pub faces: Faces,
    /// The edge that leaves every corner towards the next one of its face.
    pub edge_of: Vec<u32>,
    /// (low, high) vertex of every edge.
    pub edges: Vec<[u32; 2]>,
    /// The two faces of an edge that has exactly two (none otherwise).
    pub sides: Vec<[u32; 2]>,
}

impl Topo {
    pub fn new(nv: usize, faces: Faces) -> Topo {
        let nc = faces.flat.len();
        // corners sorted by the lower vertex of the edge they start (counted), then by the higher
        let mut start = vec![0u32; nv + 1];
        let mut ends = Vec::with_capacity(nc);
        for (a, b) in faces.directed_edges() {
            start[a.min(b) as usize + 1] += 1;
            ends.push([a.min(b), a.max(b)]);
        }
        for i in 0..nv {
            start[i + 1] += start[i];
        }
        let mut at = start.clone();
        let mut order = vec![[0u32; 2]; nc]; // (higher vertex, corner)
        for (c, &[lo, hi]) in ends.iter().enumerate() {
            order[at[lo as usize] as usize] = [hi, c as u32];
            at[lo as usize] += 1;
        }
        let face_of = face_of_corner(&faces);
        let mut edge_of = vec![0u32; nc];
        let mut edges = Vec::with_capacity(nc / 2 + 1);
        let mut sides = Vec::with_capacity(nc / 2 + 1);
        for lo in 0..nv {
            let own = &mut order[start[lo] as usize..start[lo + 1] as usize];
            own.sort_unstable();
            for run in own.chunk_by(|a, b| a[0] == b[0]) {
                run.iter().for_each(|x| edge_of[x[1] as usize] = edges.len() as u32);
                edges.push([lo as u32, run[0][0]]);
                sides.push(match run {
                    [a, b] => [face_of[a[1] as usize], face_of[b[1] as usize]],
                    _ => [NONE; 2],
                });
            }
        }
        Topo { nv, faces, edge_of, edges, sides }
    }

    /// The number of the edge between two vertices.
    pub fn edge(&self, a: u32, b: u32) -> Option<u32> {
        self.edges.binary_search(&[a.min(b), a.max(b)]).ok().map(|e| e as u32)
    }

    pub fn is_border(&self, e: usize) -> bool {
        self.sides[e][0] == NONE
    }

    /// The faces one level finer.
    fn child_faces(&self) -> Faces {
        let nc = self.faces.flat.len();
        let (edge0, face0) = (self.nv as u32, (self.nv + self.edges.len()) as u32);
        let mut out = Faces::with_capacity(nc, 4 * nc);
        for i in 0..self.faces.len() {
            let at = self.faces.span(i);
            for c in at.clone() {
                let before = if c == at.start { at.end - 1 } else { c - 1 };
                out.push([self.faces.flat[c], edge0 + self.edge_of[c], face0 + i as u32, edge0 + self.edge_of[before]]);
            }
        }
        out
    }

    /// The sharpness of the edges of `next`, this mesh one level finer: the halves of an edge have one less than it.
    fn child_sharpness(&self, next: &Topo, sharp: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; next.edges.len()];
        for i in 0..self.faces.len() {
            let at = self.faces.span(i);
            for c in at.clone() {
                let before = if c == at.start { at.end - 1 } else { c - 1 };
                for (corner, e) in [(4 * c, self.edge_of[c]), (4 * c + 3, self.edge_of[before])] {
                    out[next.edge_of[corner] as usize] = (sharp[e as usize] - 1.0).max(0.0);
                }
            }
        }
        out
    }
}

fn face_of_corner(faces: &Faces) -> Vec<u32> {
    let mut out = Vec::with_capacity(faces.flat.len());
    for i in 0..faces.len() {
        out.resize(faces.ends[i] as usize, i as u32);
    }
    out
}

/// How a vertex moves: shares of the smooth, the crease and the corner point, and the two neighbours the crease runs to.
#[derive(Clone, Copy)]
struct Rule {
    pub smooth: f64,
    pub crease: f64,
    pub corner: f64,
    pub along: [u32; 2],
}

/// One level: the mesh it starts from and its rules.
struct Step {
    topo: Topo,
    /// How sharp every edge point is, 0..1.
    edge_sharp: Vec<f64>,
    rules: Vec<Rule>,
    /// Edges and faces at every vertex.
    counts: Vec<[u32; 2]>,
}

/// Edges and faces at every vertex.
fn valence(t: &Topo) -> Vec<[u32; 2]> {
    let mut counts = vec![[0u32; 2]; t.nv];
    t.edges.iter().flatten().for_each(|&i| counts[i as usize][0] += 1);
    t.faces.flat.iter().for_each(|&i| counts[i as usize][1] += 1);
    counts
}

/// The vertex rules of a mesh whose edges have the user's sharpness `user`.
fn rules(t: &Topo, user: &[f64], counts: &[[u32; 2]], keep_corners: bool) -> Vec<Rule> {
    #[derive(Clone, Copy, Default)]
    struct Sharp {
        now: u32,
        after: u32,
        fading: f64,
        /// Neighbours along the sharp edges: the first two now, the first two that stay sharp.
        now_at: [u32; 2],
        after_at: [u32; 2],
        least: f64,
    }
    let mut sharp = vec![Sharp { least: f64::INFINITY, ..Default::default() }; t.nv];
    for (e, ends) in t.edges.iter().enumerate() {
        let s = if t.is_border(e) { f64::INFINITY } else { user[e] };
        for (v, other) in [(ends[0], ends[1]), (ends[1], ends[0])] {
            let x = &mut sharp[v as usize];
            x.least = x.least.min(user[e]);
            if s > 0.0 {
                if x.now < 2 {
                    x.now_at[x.now as usize] = other;
                }
                x.now += 1;
                if s > 1.0 {
                    if x.after < 2 {
                        x.after_at[x.after as usize] = other;
                    }
                    x.after += 1;
                } else {
                    x.fading += s;
                }
            }
        }
    }
    let kind = |k: u32| k.saturating_sub(1).min(2) as usize; // 0 smooth, 1 crease, 2 corner
    sharp
        .iter()
        .zip(counts)
        .map(|(x, &[edges, faces])| {
            let mut w = [0.0; 3];
            let (now, after) = (kind(x.now), kind(x.after));
            if edges == 0 || (keep_corners && faces == 1) {
                w[2] = 1.0;
            } else if faces == 1 {
                // the corner of an open patch rounds off, held back when both of its edges are creased on purpose
                w[2] = x.least.min(1.0);
                w[1] = 1.0 - w[2];
            } else if now == after {
                w[now] = 1.0;
            } else {
                let fade = x.fading / (x.now - x.after) as f64;
                w[now] = fade;
                w[after] += 1.0 - fade;
            }
            Rule { smooth: w[0], crease: w[1], corner: w[2], along: if after == 1 { x.after_at } else { x.now_at } }
        })
        .collect()
}

impl Step {
    fn new(topo: Topo, user: &[f64], keep_corners: bool) -> Step {
        let counts = valence(&topo);
        let rules = rules(&topo, user, &counts, keep_corners);
        let edge_sharp = (0..user.len()).map(|e| if topo.is_border(e) { 1.0 } else { user[e].min(1.0) }).collect();
        Step { topo, edge_sharp, rules, counts }
    }

    /// Values on the vertices of this level's mesh -> on those of the next. plain: vertices keep theirs, edge points are means.
    fn apply<T: Linear>(&self, a: &[T], plain: bool) -> Vec<T> {
        let t = &self.topo;
        let ne = t.edges.len();
        let mut out = Vec::with_capacity(t.nv + ne + t.faces.len());
        out.extend_from_slice(a);
        out.resize(t.nv + ne + t.faces.len(), T::default());
        let (own, points) = out.split_at_mut(t.nv);
        let (edge, face) = points.split_at_mut(ne);
        for (f, to) in t.faces.iter().zip(face.iter_mut()) {
            *to = f.iter().fold(T::default(), |s, &i| s + a[i as usize]) * (1.0 / f.len() as f64);
        }
        for (e, to) in edge.iter_mut().enumerate() {
            let [p, q] = t.edges[e].map(|i| a[i as usize]);
            let hard = self.edge_sharp[e];
            *to = (p + q) * 0.5;
            if !plain && hard < 1.0 {
                let [f, g] = t.sides[e].map(|i| face[i as usize]);
                *to = *to * ((1.0 - hard) * 0.5 + hard) + (f + g) * ((1.0 - hard) * 0.25);
            }
        }
        if plain {
            return out;
        }
        let mut near = vec![(T::default(), T::default()); t.nv]; // sums of the faces' points and of the neighbours
        for (f, &p) in t.faces.iter().zip(face.iter()) {
            f.iter().for_each(|&i| near[i as usize].0 = near[i as usize].0 + p);
        }
        for &[i, j] in &t.edges {
            near[i as usize].1 = near[i as usize].1 + a[j as usize];
            near[j as usize].1 = near[j as usize].1 + a[i as usize];
        }
        for (v, to) in own.iter_mut().enumerate() {
            let r = self.rules[v];
            if r.corner == 1.0 {
                continue;
            }
            let [n, nf] = self.counts[v].map(f64::from);
            let mut p = *to * (r.smooth * (n - 2.0) / n + 0.75 * r.crease + r.corner);
            if r.smooth > 0.0 {
                p = p + near[v].0 * (r.smooth / (n * nf)) + near[v].1 * (r.smooth / (n * n));
            }
            if r.crease > 0.0 {
                p = p + (a[r.along[0] as usize] + a[r.along[1] as usize]) * (0.125 * r.crease);
            }
            *to = p;
        }
        out
    }
}

/// What [`subdivide`] takes beside the cage and the levels.
#[derive(Clone, Copy, Debug)]
pub struct SubdivOpts<'a> {
    /// Semi-sharp creases on cage edges (either vertex order; the larger value counts), 0..1.
    pub creases: &'a [([u32; 2], f64)],
    /// Per face corner.
    pub uv: Option<&'a [DVec2]>,
    /// A boundary vertex used by exactly one face (the corner of an open patch) stays; false gives it the plain crease rule (it
    /// rounds off).
    pub keep_corners: bool,
    /// The creases are sharpness already (>= 0, neither mapped nor clamped).
    pub raw_sharpness: bool,
    /// Put the last level's vertices where they end up when subdivided for ever.
    pub limit: bool,
}

impl Default for SubdivOpts<'_> {
    fn default() -> Self {
        SubdivOpts { creases: &[], uv: None, keep_corners: true, raw_sharpness: false, limit: false }
    }
}

/// The fine mesh, and what made it.
pub struct Subdivided {
    pub verts: Vec<DVec3>,
    /// Quads, counter-clockwise from outside; the cage's own faces when levels = 0.
    pub faces: Faces,
    /// Per corner of `faces`.
    pub uv: Option<Vec<DVec2>>,
    /// The cage face every fine face came from (`face_mat` follows by it).
    pub face_parent: Vec<u32>,
    pub levels: usize,
    /// Vertices of the cage: the first so many fine vertices come from them.
    pub n_cage: usize,
    steps: Vec<Step>,
}

impl Subdivided {
    /// Carry data with one entry per CAGE vertex to the fine mesh. attr false: as positions move (positions and morph OFFSETS);
    /// true: plain means (vertex weights and other attributes that must not overshoot).
    pub fn apply<T: Linear>(&self, a: &[T], attr: bool) -> Result<Vec<T>> {
        let n = self.n_cage;
        ensure!(a.len() == n, "expected an array with {n} rows (one per cage vertex), got {}", a.len());
        let mut steps = self.steps.iter();
        let Some(first) = steps.next() else { return Ok(a.to_vec()) };
        Ok(steps.fold(first.apply(a, attr), |a, s| s.apply(&a, attr)))
    }

    /// Fine edges that lie along the given cage edges (to carry sharp edges): 2^levels per cage edge, in the order of the input
    /// (one given twice counts once) and along each edge from its first vertex to its second.
    pub fn map_edges(&self, edges: &[[u32; 2]]) -> Result<Vec<[u32; 2]>> {
        let mut seen = HashSet::with_capacity(edges.len());
        let mut out = Vec::with_capacity(edges.len() << self.levels);
        for &e in edges {
            ensure!(
                e[0] != e[1] && e.iter().all(|&i| (i as usize) < self.n_cage),
                "map_edges: vertex index out of range or zero-length edge"
            );
            let key = [e[0].min(e[1]), e[0].max(e[1])];
            if !seen.insert(key) {
                continue;
            }
            let mut chain = vec![e[0], e[1]];
            for s in &self.steps {
                let mut next = Vec::with_capacity(2 * chain.len());
                for w in chain.windows(2) {
                    let Some(mid) = s.topo.edge(w[0], w[1]) else {
                        bail!("map_edges: not an edge of the cage: ({}, {})", e[0], e[1]);
                    };
                    next.extend([w[0], s.topo.nv as u32 + mid]);
                }
                next.push(e[1]);
                chain = next;
            }
            out.extend(chain.windows(2).map(|w| [w[0], w[1]]));
        }
        Ok(out)
    }
}

fn check_faces(faces: &Faces, nv: usize) -> Result<()> {
    for (i, f) in faces.iter().enumerate() {
        ensure!(f.len() >= 3, "face {i} has {} vertices (need at least 3)", f.len());
        ensure!(
            f.iter().all(|&v| (v as usize) < nv),
            "face {i} uses a vertex index outside 0..{}: {f:?}",
            nv as i64 - 1
        );
        ensure!((1..f.len()).all(|k| !f[..k].contains(&f[k])), "face {i} repeats a vertex: {f:?}");
    }
    Ok(())
}

fn sharpness(topo: &Topo, creases: &[([u32; 2], f64)], raw: bool) -> Result<Vec<f64>> {
    let mut out = vec![0.0f64; topo.edges.len()];
    for &([a, b], c) in creases {
        ensure!(c.is_finite(), "crease values must be finite");
        let Some(e) = topo.edge(a, b) else {
            bail!("crease on a pair that is not an edge of the mesh: ({a}, {b})");
        };
        let s = if raw { c.max(0.0) } else { crease_to_sharpness(c) };
        out[e as usize] = out[e as usize].max(s);
    }
    Ok(out)
}

/// Catmull-Clark subdivision of a polygon cage with semi-sharp creases. Weld the cage first: coincident vertices along a seam make
/// an open boundary there. UV seams belong in the per-corner uv.
pub fn subdivide(verts: &[DVec3], faces: &Faces, levels: usize, o: SubdivOpts) -> Result<Subdivided> {
    check_faces(faces, verts.len())?;
    ensure!(levels == 0 || !faces.is_empty(), "cannot subdivide a mesh without faces");
    ensure!(o.creases.is_empty() || !faces.is_empty(), "creases given for a mesh without faces");
    check_uv(o.uv, faces)?;
    let mut topo = Topo::new(verts.len(), faces.clone());
    let mut sharp = sharpness(&topo, o.creases, o.raw_sharpness)?;
    if o.limit {
        sharp.iter_mut().filter(|s| **s >= FOREVER).for_each(|s| *s = f64::INFINITY);
    }
    let mut steps: Vec<Step> = Vec::with_capacity(levels);
    let mut parent: Vec<u32> = (0..faces.len() as u32).collect();
    let mut at = None;
    for level in 0..levels {
        let step = Step::new(topo, &sharp, o.keep_corners);
        parent = face_of_corner(&step.topo.faces).into_iter().map(|f| parent[f as usize]).collect();
        at = Some(step.apply(at.as_deref().unwrap_or(verts), false));
        let (nv, fine) = (at.as_ref().map_or(0, Vec::len), step.topo.child_faces());
        // the finest mesh needs its edges only for its limit surface
        if level + 1 == levels && !o.limit {
            topo = Topo { nv, faces: fine, edge_of: Vec::new(), edges: Vec::new(), sides: Vec::new() };
        } else {
            topo = Topo::new(nv, fine);
            sharp = step.topo.child_sharpness(&topo, &sharp);
            if o.limit && level + 1 >= CREASED {
                sharp.iter_mut().filter(|s| s.is_finite()).for_each(|s| *s = 0.0);
            }
        }
        steps.push(step);
    }
    let mut fine = at.unwrap_or_else(|| verts.to_vec());
    if o.limit && levels > 0 {
        fine = limit(&topo, &sharp, &fine, CREASED.saturating_sub(levels));
    }
    Ok(Subdivided {
        verts: fine,
        faces: topo.faces,
        uv: o.uv.map(|uv| steps.iter().fold(uv.to_vec(), |uv, s| uv_level(&s.topo.faces, &uv))),
        face_parent: parent,
        levels,
        n_cage: verts.len(),
        steps,
    })
}

/// Where the vertices of a mesh of quads end up when it is subdivided for ever.
///
/// A smooth vertex, one on a crease and a corner have a fixed mix of their neighbours for it. Where edges are still semi-sharp the
/// vertex and its ring are taken on `more` levels (a ring is made from the ring before it alone); what sharpness is left then
/// counts for nothing.
fn limit(t: &Topo, sharp: &[f64], p: &[DVec3], more: usize) -> Vec<DVec3> {
    let mut ring = vec![(DVec3::ZERO, DVec3::ZERO); t.nv]; // sums of the neighbours and of the corners across the faces
    let mut hard = vec![0u8; t.nv]; // edges that stay sharp
    let mut along = vec![[NONE; 2]; t.nv];
    let mut fading = vec![false; t.nv];
    for (e, &[a, b]) in t.edges.iter().enumerate() {
        let forever = t.is_border(e) || sharp[e].is_infinite();
        for (v, other) in [(a as usize, b), (b as usize, a)] {
            ring[v].0 += p[other as usize];
            if forever {
                if hard[v] < 2 {
                    along[v][hard[v] as usize] = other;
                }
                hard[v] = hard[v].saturating_add(1);
            } else if sharp[e] > 0.0 {
                fading[v] = true;
            }
        }
    }
    let mut count = vec![0u32; t.nv];
    for f in t.faces.flat.as_chunks::<4>().0 {
        for k in 0..4 {
            ring[f[k] as usize].1 += p[f[(k + 2) % 4] as usize];
            count[f[k] as usize] += 1;
        }
    }
    let mut out: Vec<DVec3> = (0..t.nv)
        .map(|v| match hard[v] {
            _ if count[v] == 0 => p[v],
            0 | 1 => {
                let n = count[v] as f64;
                (n * n * p[v] + 4.0 * ring[v].0 + ring[v].1) / (n * (n + 5.0))
            }
            2 => (4.0 * p[v] + p[along[v][0] as usize] + p[along[v][1] as usize]) / 6.0,
            _ => p[v],
        })
        .collect();
    if fading.contains(&true) {
        let mut local: Vec<Vec<[u32; 3]>> = vec![Vec::new(); t.nv]; // (edge in, vertex across, edge out) of each face
        for (i, f) in t.faces.flat.as_chunks::<4>().0.iter().enumerate() {
            for k in (0..4).filter(|&k| fading[f[k] as usize]) {
                local[f[k] as usize].push([t.edge_of[4 * i + k], f[(k + 2) % 4], t.edge_of[4 * i + (k + 3) % 4]]);
            }
        }
        for v in (0..t.nv).filter(|&v| fading[v]) {
            out[v] = Ring::new(t, sharp, p, v as u32, &local[v]).limit(more);
        }
    }
    out
}

/// Sharpness from which an edge is sharp for ever: a crease of 1.
const FOREVER: f64 = 10.0 - 1e-6;
/// The levels over which Blender's limit surface heeds a semi-sharp crease (its modifier's quality): from there on it is smooth,
/// however sharp the edge still was.
const CREASED: usize = 3;

/// A vertex with its neighbours and the faces round it.
struct Ring {
    p: DVec3,
    /// Neighbours: where, how sharp the edge there is, and the faces beside it.
    edges: Vec<(DVec3, f64, [usize; 2])>,
    /// The corner across each face, and the two edges it lies between.
    faces: Vec<(DVec3, [usize; 2])>,
}

impl Ring {
    fn new(t: &Topo, sharp: &[f64], p: &[DVec3], v: u32, local: &[[u32; 3]]) -> Ring {
        let mut ids: Vec<u32> = Vec::with_capacity(local.len() + 1);
        let mut edges = Vec::with_capacity(local.len() + 1);
        let mut place = |e: u32| {
            ids.iter().position(|&x| x == e).unwrap_or_else(|| {
                let [a, b] = t.edges[e as usize];
                let s = if t.is_border(e as usize) || sharp[e as usize].is_infinite() { f64::INFINITY } else { sharp[e as usize] };
                ids.push(e);
                edges.push((p[if a == v { b } else { a } as usize], s, [usize::MAX; 2]));
                ids.len() - 1
            })
        };
        let faces: Vec<(DVec3, [usize; 2])> =
            local.iter().map(|&[a, across, b]| (p[across as usize], [place(a), place(b)])).collect();
        for (i, f) in faces.iter().enumerate() {
            for e in f.1 {
                let sides = &mut edges[e].2;
                sides[(sides[0] != usize::MAX) as usize] = i;
            }
        }
        Ring { p: p[v as usize], edges, faces }
    }

    fn limit(mut self, more: usize) -> DVec3 {
        (0..more).for_each(|_| self.refine());
        let mut hard = self.edges.iter().filter(|e| e.1.is_infinite());
        match (hard.next(), hard.next(), hard.next()) {
            (Some(a), Some(b), None) => (4.0 * self.p + a.0 + b.0) / 6.0,
            (_, _, Some(_)) => self.p,
            _ => {
                let n = self.edges.len() as f64;
                let (e, f) = (self.edges.iter().map(|e| e.0).sum::<DVec3>(), self.faces.iter().map(|f| f.0).sum::<DVec3>());
                (n * n * self.p + 4.0 * e + f) / (n * (n + 5.0))
            }
        }
    }

    /// One level on.
    fn refine(&mut self) {
        let (p, n) = (self.p, self.edges.len() as f64);
        // the vertex: the rule of the edges sharp now, blended with that of those sharp after this level
        let kind = |k: usize| k.saturating_sub(1).min(2);
        let point = |least: f64, kind: usize| match kind {
            0 => {
                let (e, f) = self.edges.iter().fold((DVec3::ZERO, 0), |s, e| (s.0 + e.0, s.1 + 1));
                let across: DVec3 =
                    self.faces.iter().map(|f| (p + f.0 + self.edges[f.1[0]].0 + self.edges[f.1[1]].0) / 4.0).sum();
                p * (n - 2.0) / n + across / (n * self.faces.len() as f64) + e / (n * f as f64)
            }
            1 => 0.75 * p + self.edges.iter().filter(|e| e.1 > least).map(|e| e.0).sum::<DVec3>() * 0.125,
            _ => p,
        };
        let now = self.edges.iter().filter(|e| e.1 > 0.0).count();
        let after = self.edges.iter().filter(|e| e.1 > 1.0).count();
        let next = if kind(now) == kind(after) {
            point(if after == 2 { 1.0 } else { 0.0 }, kind(now))
        } else {
            let fade = self.edges.iter().filter(|e| e.1 > 0.0 && e.1 <= 1.0).map(|e| e.1).sum::<f64>() / (now - after) as f64;
            point(0.0, kind(now)) * fade + point(1.0, kind(after)) * (1.0 - fade)
        };
        for f in &mut self.faces {
            f.0 = (p + f.0 + self.edges[f.1[0]].0 + self.edges[f.1[1]].0) / 4.0;
        }
        for e in &mut self.edges {
            let middle = (p + e.0) / 2.0;
            if e.1 < 1.0 {
                let smooth = (p + e.0 + self.faces[e.2[0]].0 + self.faces[e.2[1]].0) / 4.0;
                e.0 = middle * e.1 + smooth * (1.0 - e.1);
            } else {
                e.0 = middle;
            }
            e.1 = (e.1 - 1.0).max(0.0);
        }
        self.p = next;
    }
}

/// By how many corners each fine face is turned to begin where Blender's does: a quad's fine faces lie in one grid and all begin
/// at the grid's same corner, a face of another number of corners has a grid at each of them. It says how they are cut into
/// triangles. `corners`: those of each coarse face.
fn grid_turns(corners: impl Iterator<Item = usize>, levels: usize) -> impl Iterator<Item = usize> {
    corners.flat_map(move |k| {
        let (grids, deep) = if k == 4 { (1, levels) } else { (k, levels - 1) };
        (0..grids).flat_map(move |_| (0..1usize << (2 * deep)).map(move |i| (0..deep).map(|l| i >> (2 * l)).sum::<usize>() % 4))
    })
}

/// The Subdivision Surface modifier: `levels` levels over the mesh's creases, the last put on the limit surface; the corners of an
/// open border round off. Fine faces take the material of the face they come from; the creases are used up. 0 levels leave the
/// mesh as it is.
///
/// Blender's own to within 1e-5 m, the triangles cut alike.
pub fn subsurf(mesh: &Mesh, levels: usize) -> Result<Mesh> {
    if levels == 0 || mesh.is_empty() {
        return Ok(mesh.clone());
    }
    let mut faces = Faces::with_capacity(mesh.nfaces(), 4 * mesh.q.len() + 3 * mesh.t.len());
    mesh.q.iter().for_each(|f| faces.push(*f));
    mesh.t.iter().for_each(|f| faces.push(*f));
    // a crease that is no edge of a face is nobody's, as in Blender
    let known: HashSet<[u32; 2]> =
        if mesh.creases.is_empty() { HashSet::new() } else { mesh.edges().into_iter().collect() };
    let creases: Vec<_> = mesh.creases.iter().filter(|(e, w)| *w > 0.0 && known.contains(e)).copied().collect();
    let sd = subdivide(&mesh.v, &faces, levels, SubdivOpts { creases: &creases, keep_corners: false, limit: true, ..Default::default() })?;
    let mat = |f: &u32| {
        let f = *f as usize;
        if f < mesh.q.len() { mesh.qm[f] } else { mesh.tm[f - mesh.q.len()] }
    };
    let uv = mesh.uv.as_ref().map(|uv| sd.apply(uv, true)).transpose()?;
    let mut q = sd.faces.flat.as_chunks::<4>().0.to_vec();
    q.iter_mut().zip(grid_turns(faces.iter().map(|f| f.len()), levels)).for_each(|(f, by)| f.rotate_right(by));
    Ok(Mesh {
        qm: sd.face_parent.iter().map(mat).collect(),
        q,
        v: sd.verts,
        uv,
        ..Default::default()
    })
}

/// [`subsurf`] for polygons of any size: material, shading, uv and colour are carried on, the creases used up.
pub fn subsurf_poly(p: &Poly, levels: usize) -> Result<Poly> {
    if levels == 0 || p.faces.is_empty() {
        return Ok(p.clone());
    }
    let sd = subdivide(&p.v, &p.faces, levels, SubdivOpts {
        creases: &p.creases, uv: p.uv.as_deref(), keep_corners: false, limit: true, ..Default::default()
    })?;
    let colour = match &p.colour {
        Some(c) => {
            let wide: Vec<glam::Vec4> = c.iter().map(|c| glam::Vec4::from_array(*c)).collect();
            let fine = subdivide_uv(&p.faces, &wide.iter().map(|c| c.as_dvec4()).collect::<Vec<_>>(), levels)?;
            Some(fine.iter().map(|c| c.as_vec4().to_array()).collect())
        }
        None => None,
    };
    let (mut faces, mut uv, mut colour) = (sd.faces, sd.uv, colour);
    for (f, by) in grid_turns(p.faces.iter().map(|f| f.len()), levels).enumerate().filter(|t| t.1 > 0) {
        let corners = 4 * f..4 * f + 4;
        faces.flat[corners.clone()].rotate_right(by);
        uv.iter_mut().for_each(|uv| uv[corners.clone()].rotate_right(by));
        colour.iter_mut().for_each(|c: &mut Vec<[f32; 4]>| c[corners.clone()].rotate_right(by));
    }
    let of = |f: &u32| *f as usize;
    Ok(Poly {
        mat: sd.face_parent.iter().map(|f| p.mat[of(f)]).collect(),
        smooth: sd.face_parent.iter().map(|f| p.smooth[of(f)]).collect(),
        v: sd.verts, faces, uv, colour, ..Default::default()
    })
}

/// Every edge longer than `edge` halved until none is, nothing moved: for bending what has long faces. Only faces with such edges
/// are split; a face with more than four corners that is wider than `edge` becomes triangles first. along: only how far an edge
/// reaches in this (unit) direction counts.
pub fn split_long(p: &Poly, edge: f64, along: Option<DVec3>) -> Result<Poly> {
    const MOST: usize = 1_000_000;
    let mut p = p.clone();
    (p.uv, p.colour) = (None, None);
    let long = |p: &Poly, a: u32, b: u32| {
        let [a, b] = [a, b].map(|i| p.v[i as usize]);
        along.map_or(a.distance(b), |d| (b - a).dot(d).abs()) > edge
    };
    let wide = |p: &Poly, f: &[u32]| {
        // a slanted edge is longer than it reaches along any axis, and one of a face left whole would be halved for ever
        if (0..f.len()).any(|k| long(p, f[k], f[(k + 1) % f.len()])) {
            return true;
        }
        let (lo, hi) = f.iter().map(|&i| p.v[i as usize]).fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(a, b), v| (a.min(v), b.max(v)));
        match along {
            None => (hi - lo).max_element() > edge,
            Some(d) => {
                let (lo, hi) = f.iter().map(|&i| p.v[i as usize].dot(d)).fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| (a.min(x), b.max(x)));
                hi - lo > edge
            }
        }
    };
    if p.faces.iter().any(|f| f.len() > 4 && wide(&p, f)) {
        let (tris, of) = p.triangles();
        let (mut faces, mut parent, mut k) = (Faces::default(), Vec::with_capacity(tris.len()), 0);
        for (i, f) in p.faces.iter().enumerate() {
            let cut = f.len() > 4 && wide(&p, f);
            if !cut {
                faces.push(f.iter().copied());
                parent.push(i);
            }
            while k < tris.len() && of[k] as usize == i {
                if cut {
                    faces.push(tris[k]);
                    parent.push(i);
                }
                k += 1;
            }
        }
        p = reparented(p, faces, &parent);
    }
    loop {
        let topo = Topo::new(p.v.len(), p.faces.clone());
        let first = p.v.len() as u32;
        // the middle of every long edge
        let mut middle = vec![u32::MAX; topo.edges.len()];
        for (e, m) in topo.edges.iter().zip(&mut middle) {
            if long(&p, e[0], e[1]) {
                let [a, b] = e.map(|i| p.v[i as usize]);
                *m = p.v.len() as u32;
                p.v.push((a + b) / 2.0);
            }
        }
        if p.v.len() as u32 == first {
            return Ok(p);
        }
        ensure!(p.faces.len() < MOST, "edges of {edge} m take more than {MOST} faces");
        let mid = |a: u32, b: u32| topo.edge(a, b).map(|e| middle[e as usize]).filter(|&m| m != u32::MAX);
        let (mut faces, mut parent) = (Faces::default(), Vec::with_capacity(p.faces.len() * 2));
        for (i, f) in p.faces.iter().enumerate() {
            let n = f.len();
            let halves: Vec<Option<u32>> = (0..n).map(|k| mid(f[k], f[(k + 1) % n])).collect();
            let before = faces.len();
            let count = halves.iter().flatten().count();
            // turned so that the pattern starts at a split edge after an unsplit one
            let turn = (0..n).find(|&k| halves[k].is_some() && halves[(k + n - 1) % n].is_none()).unwrap_or(0);
            let c = |k: usize| f[(turn + k) % n];
            let h = |k: usize| halves[(turn + k) % n].unwrap_or(u32::MAX);
            match (n, count) {
                (_, 0) => faces.push(f.iter().copied()),
                (3, 1) => [[c(0), h(0), c(2)], [h(0), c(1), c(2)]].into_iter().for_each(|t| faces.push(t)),
                (3, 2) => {
                    faces.push([h(0), c(1), h(1)]);
                    faces.push([c(0), h(0), h(1), c(2)]);
                }
                (3, _) => {
                    [[c(0), h(0), h(2)], [h(0), c(1), h(1)], [h(1), c(2), h(2)], [h(0), h(1), h(2)]].into_iter().for_each(|t| faces.push(t))
                }
                (4, 1) => [[c(0), h(0), c(3)], [h(0), c(1), c(2)], [h(0), c(2), c(3)]].into_iter().for_each(|t| faces.push(t)),
                (4, 2) if h(2) != u32::MAX => {
                    faces.push([c(0), h(0), h(2), c(3)]);
                    faces.push([h(0), c(1), c(2), h(2)]);
                }
                (4, 2) => {
                    [[h(0), c(1), h(1)], [c(0), h(0), c(3)], [h(0), h(1), c(3)], [h(1), c(2), c(3)]].into_iter().for_each(|t| faces.push(t))
                }
                (4, 3) => {
                    faces.push([c(0), h(0), h(2), c(3)]);
                    [[h(0), c(1), h(1)], [h(0), h(1), h(2)], [h(1), c(2), h(2)]].into_iter().for_each(|t| faces.push(t));
                }
                (4, _) => {
                    let o = p.v.len() as u32;
                    p.v.push(f.iter().map(|&i| p.v[i as usize]).sum::<DVec3>() / 4.0);
                    (0..4).for_each(|k| faces.push([c(k), h(k), o, h((k + 3) % 4)]));
                }
                // narrow all over, so none of its edges is long
                _ => faces.push(f.iter().copied()),
            }
            parent.resize(parent.len() + faces.len() - before, i);
        }
        let halved = |e: [u32; 2]| match mid(e[0], e[1]) {
            Some(m) => vec![[e[0], m], [e[1], m]],
            None => vec![e],
        };
        p.sharp = p.sharp.iter().flat_map(|&e| halved(e)).collect();
        p = reparented(p, faces, &parent);
    }
}

/// The same vertices with other faces, each with what its parent says.
fn reparented(p: Poly, faces: Faces, parent: &[usize]) -> Poly {
    let (mat, smooth) = parent.iter().map(|&i| (p.mat[i], p.smooth[i])).unzip();
    Poly { faces, mat, smooth, ..p }
}

fn check_uv<T>(uv: Option<&[T]>, faces: &Faces) -> Result<()> {
    let (n, got) = (faces.flat.len(), uv.map(<[T]>::len));
    ensure!(got.is_none_or(|k| k == n), "uv must have one row per face corner ({n}), got {}", got.unwrap_or(0));
    Ok(())
}

/// One level of linear subdivision within the faces of per-corner data.
fn uv_level<T: Linear>(faces: &Faces, uv: &[T]) -> Vec<T> {
    let mut out = Vec::with_capacity(4 * uv.len());
    for i in 0..faces.len() {
        let own = &uv[faces.span(i)];
        let k = own.len();
        let middle = own.iter().fold(T::default(), |s, &p| s + p) * (1.0 / k as f64);
        for j in 0..k {
            out.extend([own[j], (own[j] + own[(j + 1) % k]) * 0.5, middle, (own[(j + k - 1) % k] + own[j]) * 0.5]);
        }
    }
    out
}

/// Linear subdivision within the faces of per-corner data alone (no positions needed; any data: uv, colours): what [`subdivide`]
/// gives as its uv for the same faces and levels.
pub fn subdivide_uv<T: Linear>(faces: &Faces, uv: &[T], levels: usize) -> Result<Vec<T>> {
    if let Some(i) = faces.iter().position(|f| f.len() < 3) {
        bail!("face {i} has fewer than 3 vertices");
    }
    check_uv(Some(uv), faces)?;
    if levels == 0 {
        return Ok(uv.to_vec());
    }
    let mut out = uv_level(faces, uv);
    for _ in 1..levels {
        let quads: Faces = (0..out.len() as u32 / 4).map(|i| [4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3]).collect();
        out = uv_level(&quads, &out);
    }
    Ok(out)
}
