//! Screen type kept as shapes and the way they move. The bake evaluates every word of screen type on each frame it shows;
//! frame to frame, almost all of a word's change is a transform of each letter (and of each copy of a letter: an outline is
//! the letters grown by copies on a ring) of a fixed shape. So a word is held as geometries, each the prototype shapes of its
//! islands, every island one of them placed by a map, and per frame either one map more for the whole word or a map per
//! island, with the values its islands' attributes take. mkr's decoder is `mkr/mkr/src/screen_geo.rs`; [`decode`] here is the
//! reference it follows.
//!
//! Islands: the connected triangles of one material slot of a frame's drawn mesh, joined where they share one source vertex
//! (a vertex split for its corner data still joins them), numbered by their first triangle. Materialised order: the islands'
//! vertices island by island (each island's in drawn order), their triangles island by island (so grouped by slot).
//!
//! Prototypes: islands with the same vertex count, triangles (each island's own vertex numbers) and per-vertex attributes,
//! whose base positions one map takes onto each other within [`TOL`] (derived normals within [`NORMAL_TOL`]), share one
//! prototype: the first of them as the base frame has it.
//!
//! A map is a 4x4 M (rows, glTF axes) on q = (x, y, z, 1): x' = (M0 . q) / (M3 . q), y' = M1 . q, z' = (M2 . q) / (M3 . q); x
//! and z are screen type's plane, y its depth, which a tilt seen in perspective keeps; an affine map has M3 = (0, 0, 0, 1). A
//! bent map adds Q (3x3, rows) . (u^2, u v, v^2) to (x', y', z'), u = x - ox and v = z - oz, (ox, oy, oz) the island's
//! prototype's first vertex: a letter that turns or moves before the word is bent round a ring moves by no affine map, but by
//! one with quadratic terms to 1e-5 of a frame height. A frame's normals are the prototype's turned by the cofactor of the
//! map's Jacobian at each vertex (det(J) J^-T: normals follow the winding), then normalised.
//!
//! Fitting a frame of the geometry's topology, in 64 bits: one map of the whole word from the last islands pose's decoded
//! positions (affine, then projective), else a map per island from its prototype (affine; bent where that misses; then
//! projective); every map is rounded to 32 bits and decoded as mkr decodes it before its error is measured. A frame whose
//! islands miss [`TOL`] anywhere, or whose decoded normals miss the drawn ones by more than [`NORMAL_TOL`] (but on sliver
//! triangles, whose normals are rounding noise), or whose per-vertex attributes changed, or whose island attributes are not
//! one value per island, starts a new geometry (the same topology, this frame its base).
//!
//! Islands, prototypes and what a frame becomes grade A; maps grade B (their decoded points lie within [`TOL`] either way).

use anyhow::{Result, anyhow, bail};
use glam::DVec3;
use serde::{Serialize, Serializer};
use std::collections::HashMap;

/// World units (screen type: frame heights; 0.0108 px at 1080 lines, an edge pixel off by about two levels at most): 200
/// times the 32-bit rounding of evaluated positions (5e-8).
pub const TOL: f64 = 1e-5;
/// Radians (1.1 degrees): derived normals further from the drawn ones start a new geometry; 12 times the most the normals of
/// well-formed triangles stray off a flat word's plane (1.7e-3).
pub const NORMAL_TOL: f64 = 0.02;
/// A triangle whose height is under this share of the word's extent: its normal is rounding noise (any direction), so a
/// vertex only slivers use is not held to it.
const SLIVER: f64 = 256.0 * f32::EPSILON as f64;
/// Of a normal matrix: an island thinner than 1e-5 of its size is flat (its depth column ignored).
const RCOND: f64 = 1e-10;
/// Points of a whole word above which a projective fit is first tried on a sample.
const PROBE: usize = 4096;

/// A map's rows.
pub type Map = [[f64; 4]; 4];
/// A bent map's quadratic terms, rows.
pub type Bent = [[f64; 3]; 3];

const IDENTITY: Map = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

/// Which numbers some stored bytes are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    F32,
    U32,
    U8,
}

/// Where a word's arrays go: bytes in, their BYTE offset out.
pub type Put<'a> = dyn FnMut(&[u8], Kind) -> usize + 'a;

/// A value per drawn vertex.
#[derive(Clone, Copy, Debug)]
pub struct Attr<'a> {
    pub key: &'a str,
    pub comp: usize,
    pub data: &'a [f32],
}

/// What a frame draws: world positions and normals (glTF axes) and the attributes.
#[derive(Clone, Copy, Debug)]
pub struct Drawn<'a> {
    pub p: &'a [[f32; 3]],
    pub n: &'a [[f32; 3]],
    pub attrs: &'a [Attr<'a>],
}

/// How the drawn vertices hang together.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Topology {
    /// grouped by slot
    pub tris: Vec<[u32; 3]>,
    /// slot, first triangle, count
    pub slots: Vec<[usize; 3]>,
    /// the source vertex of each drawn vertex
    pub src: Vec<u32>,
}

// ----------------------------------------------------------------------------------------- islands and layout
/// The islands of a drawn mesh and its materialised order.
#[derive(Clone, Debug, Default)]
pub struct Layout {
    pub count: usize,
    /// each materialised vertex's drawn vertex
    pub src: Vec<u32>,
    /// each materialised vertex's island
    pub isl: Vec<u32>,
    /// each island's first vertex, and one more
    pub v0: Vec<usize>,
    /// each island's first triangle, and one more
    pub t0: Vec<usize>,
    /// in materialised order and vertex numbers
    pub tris: Vec<[u32; 3]>,
    /// each island's
    pub slot: Vec<usize>,
    /// slot, first, count of the materialised triangles
    pub slots: Vec<[usize; 3]>,
}

impl Layout {
    pub fn new(topo: &Topology) -> Layout {
        let nt = topo.tris.len();
        let mut slot_of = vec![0; nt];
        for [s, a, c] in &topo.slots {
            slot_of[*a..a + c].fill(*s);
        }
        // triangles that share a source vertex within a slot are joined
        let mut parent: Vec<u32> = (0..nt as u32).collect();
        fn root(p: &mut [u32], mut i: u32) -> u32 {
            while p[i as usize] != i {
                p[i as usize] = p[p[i as usize] as usize];
                i = p[i as usize];
            }
            i
        }
        let mut holds: HashMap<(usize, u32), u32> = HashMap::with_capacity(topo.src.len());
        for (t, tri) in topo.tris.iter().enumerate() {
            for v in tri {
                let first = *holds.entry((slot_of[t], topo.src[*v as usize])).or_insert(t as u32);
                let (a, b) = (root(&mut parent, first), root(&mut parent, t as u32));
                parent[a.max(b) as usize] = a.min(b);
            }
        }
        // a root is its island's first triangle: numbered as they come
        let mut out = Layout::default();
        let mut number = vec![0u32; nt];
        let of: Vec<u32> = (0..nt as u32)
            .map(|t| {
                let r = root(&mut parent, t);
                if r == t {
                    number[t as usize] = out.count as u32;
                    out.count += 1;
                    out.slot.push(slot_of[t as usize]);
                }
                number[r as usize]
            })
            .collect();
        let mut pairs: Vec<(u32, u32)> =
            topo.tris.iter().zip(&of).flat_map(|(tri, i)| tri.map(|v| (*i, v))).collect();
        pairs.sort_unstable();
        pairs.dedup();
        (out.isl, out.src) = pairs.iter().copied().unzip();
        let starts = |of: &[u32]| {
            let mut s = vec![0usize; out.count + 1];
            of.iter().for_each(|i| s[*i as usize + 1] += 1);
            (0..out.count).for_each(|i| s[i + 1] += s[i]);
            s
        };
        out.v0 = starts(&out.isl);
        out.t0 = starts(&of);
        let mut next = out.t0.clone();
        out.tris = vec![[0; 3]; nt];
        for (tri, i) in topo.tris.iter().zip(&of) {
            let own = &pairs[out.v0[*i as usize]..out.v0[*i as usize + 1]];
            let at = |v: u32| (out.v0[*i as usize] + own.binary_search(&(*i, v)).unwrap()) as u32;
            out.tris[next[*i as usize]] = tri.map(at);
            next[*i as usize] += 1;
        }
        for i in 0..out.count {
            let c = out.t0[i + 1] - out.t0[i];
            match out.slots.last_mut() {
                Some(last) if last[0] == out.slot[i] => last[2] += c,
                _ => out.slots.push([out.slot[i], out.t0[i], c]),
            }
        }
        out
    }
}

// ------------------------------------------------------------------------------------------------------- maps
fn narrow(m: &Map) -> Map {
    m.map(|r| r.map(|x| x as f32 as f64))
}

fn row(m: &[f64; 4], q: DVec3) -> f64 {
    m[0] * q.x + m[1] * q.y + m[2] * q.z + m[3]
}

/// A bent map's terms and the place they are about.
type Bend<'a> = Option<(&'a Bent, DVec3)>;

/// A point mapped as the decoder maps it.
fn apply(m: &Map, q: DVec3, bend: Bend) -> DVec3 {
    let w = row(&m[3], q);
    let mut out = DVec3::new(row(&m[0], q) / w, row(&m[1], q), row(&m[2], q) / w);
    if let Some((b, o)) = bend {
        let (u, v) = (q.x - o.x, q.z - o.z);
        let f = [u * u, u * v, v * v];
        out += DVec3::from(b.map(|r| r[0] * f[0] + r[1] * f[1] + r[2] * f[2]));
    }
    out
}

/// A normal at the point `q` turned by a map: by the cofactor of the map's Jacobian there, unnormalised.
fn turn(m: &Map, q: DVec3, n: DVec3, bend: Bend) -> DVec3 {
    let w = row(&m[3], q);
    let (x, z) = (row(&m[0], q) / w, row(&m[2], q) / w);
    let mut c: [DVec3; 3] =
        std::array::from_fn(|k| DVec3::new((m[0][k] - x * m[3][k]) / w, m[1][k], (m[2][k] - z * m[3][k]) / w));
    if let Some((b, o)) = bend {
        let (u, v) = (q.x - o.x, q.z - o.z);
        let col = |k: usize| DVec3::new(b[0][k], b[1][k], b[2][k]);
        c[0] += col(0) * (2.0 * u) + col(1) * v;
        c[2] += col(1) * u + col(2) * (2.0 * v);
    }
    n.x * c[1].cross(c[2]) + n.y * c[2].cross(c[0]) + n.z * c[0].cross(c[1])
}

fn unit(n: DVec3) -> DVec3 {
    n / n.length().max(1e-30)
}

fn is_affine(m: &Map) -> bool {
    m[3] == [0.0, 0.0, 0.0, 1.0]
}

fn matmul<const N: usize, const K: usize, const M: usize>(a: &[[f64; K]; N], b: &[[f64; M]; K]) -> [[f64; M]; N] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..K).map(|k| a[i][k] * b[k][j]).sum()))
}

/// The pseudo-inverse of a symmetric matrix: eigenvalues under `rcond` of the largest are taken for none (Jacobi's
/// rotations).
fn pinv<const N: usize>(mut a: [[f64; N]; N], rcond: f64) -> [[f64; N]; N] {
    let mut v: [[f64; N]; N] = std::array::from_fn(|i| std::array::from_fn(|j| (i == j) as u8 as f64));
    let whole: f64 = a.iter().flatten().map(|x| x * x).sum();
    for _ in 0..64 {
        let off: f64 = (0..N).flat_map(|i| (0..i).map(move |j| (i, j))).map(|(i, j)| a[i][j] * a[i][j]).sum();
        if off <= 1e-34 * whole {
            break;
        }
        for p in 0..N {
            for q in p + 1..N {
                if a[p][q] == 0.0 {
                    continue;
                }
                let th = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for r in &mut a {
                    (r[p], r[q]) = (c * r[p] - s * r[q], s * r[p] + c * r[q]);
                }
                for k in 0..N {
                    (a[p][k], a[q][k]) = (c * a[p][k] - s * a[q][k], s * a[p][k] + c * a[q][k]);
                }
                for r in &mut v {
                    (r[p], r[q]) = (c * r[p] - s * r[q], s * r[p] + c * r[q]);
                }
            }
        }
    }
    let most = (0..N).map(|i| a[i][i].abs()).fold(0.0, f64::max);
    let mut out = [[0.0; N]; N];
    for k in (0..N).filter(|&k| a[k][k].abs() > rcond * most) {
        for i in 0..N {
            for j in 0..N {
                out[i][j] += v[i][k] * v[j][k] / a[k][k];
            }
        }
    }
    out
}

/// Least-squares maps of groups of points onto targets, in coordinates centred and scaled per group. Group g holds the points
/// `v0[g]..v0[g + 1]`.
struct Fit {
    q: Vec<DVec3>,
    v0: Vec<usize>,
    c: Vec<DVec3>,
    s: Vec<f64>,
    inv: Vec<[[f64; 4]; 4]>,
    /// the inverse normal matrices of the bent maps' features, made when needed
    bent: Option<Vec<[[f64; 7]; 7]>>,
}

/// A frame's maps as decoded.
struct Maps {
    m: Vec<Map>,
    /// the quadratic terms, when a group has any
    bent: Option<Vec<Bent>>,
    /// each group's worst error
    err: Vec<f64>,
    /// the decoded points
    d: Vec<DVec3>,
}

impl Maps {
    fn bend(&self, g: usize, org: Option<&[DVec3]>) -> Bend<'_> {
        Some((&self.bent.as_ref()?[g], org?[g]))
    }
}

impl Fit {
    fn new(q: Vec<DVec3>, v0: Vec<usize>) -> Fit {
        let n = v0.len() - 1;
        let mut fit =
            Fit { q, v0, c: Vec::with_capacity(n), s: Vec::with_capacity(n), inv: Vec::with_capacity(n), bent: None };
        for g in 0..n {
            let q = &fit.q[fit.v0[g]..fit.v0[g + 1]];
            let count = q.len() as f64;
            let c = q.iter().sum::<DVec3>() / count;
            let s = (q.iter().map(|q| (*q - c).length_squared()).sum::<f64>() / count).sqrt();
            fit.c.push(c);
            fit.s.push(if s > 0.0 { s } else { 1.0 });
            let x = (0..q.len()).map(|v| fit.x(g, q[v]));
            let mut sum = [[0.0; 4]; 4];
            for x in x {
                for i in 0..4 {
                    for j in 0..4 {
                        sum[i][j] += x[i] * x[j];
                    }
                }
            }
            fit.inv.push(pinv(sum, RCOND));
        }
        fit
    }

    fn groups(&self) -> usize {
        self.v0.len() - 1
    }

    fn of(&self, g: usize) -> std::ops::Range<usize> {
        self.v0[g]..self.v0[g + 1]
    }

    /// A point of group `g` in its own coordinates.
    fn x(&self, g: usize, q: DVec3) -> [f64; 4] {
        let d = (q - self.c[g]) / self.s[g];
        [d.x, d.y, d.z, 1.0]
    }

    /// A map on group `g`'s own coordinates as a map on the points themselves.
    fn raw(&self, g: usize, h: &Map) -> Map {
        let (c, s) = (self.c[g], self.s[g]);
        h.map(|r| [r[0] / s, r[1] / s, r[2] / s, r[3] - (r[0] * c.x + r[1] * c.y + r[2] * c.z) / s])
    }

    fn affine(&self, g: usize, to: &[DVec3]) -> Map {
        let mut sum = [[0.0; 3]; 4];
        for (q, p) in self.q[self.of(g)].iter().zip(&to[self.of(g)]) {
            let x = self.x(g, *q);
            for i in 0..4 {
                for (s, p) in sum[i].iter_mut().zip(p.to_array()) {
                    *s += x[i] * p;
                }
            }
        }
        let sol = matmul(&self.inv[g], &sum);
        let row = |k: usize| [sol[0][k], sol[1][k], sol[2][k], sol[3][k]];
        self.raw(g, &[row(0), row(1), row(2), [0.0, 0.0, 0.0, 1.0]])
    }

    /// The features a bent map is made of.
    fn features(&self, g: usize, q: DVec3, o: DVec3) -> [f64; 7] {
        let d = (q - o) / self.s[g];
        [d.x, d.y, d.z, 1.0, d.x * d.x, d.x * d.z, d.z * d.z]
    }

    /// A bent map of group `g`, its quadratic terms about the origin `org[g]` (the same origins at every call), fitted on the
    /// group's own scale.
    fn quadratic(&mut self, g: usize, to: &[DVec3], org: &[DVec3]) -> (Map, Bent) {
        if self.bent.is_none() {
            let all = (0..self.groups())
                .map(|g| {
                    let mut sum = [[0.0; 7]; 7];
                    for q in &self.q[self.of(g)] {
                        let f = self.features(g, *q, org[g]);
                        for i in 0..7 {
                            for j in 0..7 {
                                sum[i][j] += f[i] * f[j];
                            }
                        }
                    }
                    pinv(sum, 1e-14)
                })
                .collect();
            self.bent = Some(all);
        }
        let mut sum = [[0.0; 3]; 7];
        for (q, p) in self.q[self.of(g)].iter().zip(&to[self.of(g)]) {
            let f = self.features(g, *q, org[g]);
            for i in 0..7 {
                for (s, p) in sum[i].iter_mut().zip(p.to_array()) {
                    *s += f[i] * p;
                }
            }
        }
        let a = matmul(&self.bent.as_ref().unwrap()[g], &sum);
        let (s, o) = (self.s[g], org[g]);
        let mut m = IDENTITY;
        let mut bent = [[0.0; 3]; 3];
        for r in 0..3 {
            let lin = [a[0][r] / s, a[1][r] / s, a[2][r] / s];
            m[r] = [lin[0], lin[1], lin[2], a[3][r] - (lin[0] * o.x + lin[1] * o.y + lin[2] * o.z)];
            bent[r] = [4, 5, 6].map(|k| a[k][r] / (s * s));
        }
        (m, bent)
    }

    /// A map of group `g`, x and z projective, y the affine map's: the algebraic fit in scaled coordinates, then once
    /// reweighted toward the geometric one.
    fn projective(&self, g: usize, to: &[DVec3], affine: &Map) -> Map {
        let (q, p) = (&self.q[self.of(g)], &to[self.of(g)]);
        let count = q.len() as f64;
        let (cx, cz) = (p.iter().map(|p| p.x).sum::<f64>() / count, p.iter().map(|p| p.z).sum::<f64>() / count);
        let spread = |p: &DVec3| (p.x - cx) * (p.x - cx) + (p.z - cz) * (p.z - cz);
        let so = (p.iter().map(spread).sum::<f64>() / count).sqrt();
        let so = if so == 0.0 { 1.0 } else { so };
        let mut m3 = [0.0, 0.0, 0.0, 1.0];
        let mut u = [0.0; 11];
        for round in 0..2 {
            let (mut n, mut b) = ([[0.0; 11]; 11], [0.0; 11]);
            for (q, p) in q.iter().zip(p) {
                let x = self.x(g, *q);
                let w = if round == 0 { 1.0 } else { (0..4).map(|k| x[k] * m3[k]).sum() };
                let ww = 1.0 / (w * w);
                for (at, e) in [(0, (p.x - cx) / so), (4, (p.z - cz) / so)] {
                    let mut r = [0.0; 11];
                    r[at..at + 4].copy_from_slice(&x);
                    (0..3).for_each(|k| r[8 + k] = -e * x[k]);
                    for i in 0..11 {
                        if r[i] == 0.0 {
                            continue;
                        }
                        let ri = r[i] * ww;
                        n[i].iter_mut().zip(&r).for_each(|(n, r)| *n += ri * r);
                        b[i] += ri * e;
                    }
                }
            }
            let inv = pinv(n, RCOND);
            u = inv.map(|r| r.iter().zip(&b).map(|(a, b)| a * b).sum());
            m3 = [u[8], u[9], u[10], 1.0];
        }
        let along = |from: usize, c: f64| std::array::from_fn(|k| so * u[from + k] + c * m3[k]);
        let mut m = self.raw(g, &[along(0, cx), [0.0; 4], along(4, cz), m3]);
        m[1] = affine[1];
        m
    }

    /// The worst error of group `g` under a map, its decoded points written into `d`.
    fn decode(&self, g: usize, to: &[DVec3], m: &Map, bend: Bend, d: &mut [DVec3]) -> f64 {
        let mut worst = 0.0f64;
        for v in self.of(g) {
            d[v] = apply(m, self.q[v], bend);
            worst = worst.max((d[v] - to[v]).length());
        }
        worst
    }

    /// Maps of every group onto `to`, affine where that is within `tol`, else bent (with origins `org`), else projective, each
    /// as 32 bits hold it. A whole word tries projective only when a sample of about 512 of its points fits one within 10
    /// `tol` (its letters moving apart do not).
    fn maps(&mut self, to: &[DVec3], org: Option<&[DVec3]>, tol: f64) -> Maps {
        let n = self.groups();
        let affine: Vec<Map> = (0..n).map(|g| self.affine(g, to)).collect();
        let mut d = vec![DVec3::ZERO; self.q.len()];
        let m: Vec<Map> = affine.iter().map(narrow).collect();
        let err = (0..n).map(|g| self.decode(g, to, &m[g], None, &mut d)).collect();
        let mut out = Maps { m, bent: None, err, d };
        let bad = |out: &Maps| (0..n).filter(|&g| !(out.err[g] <= tol)).collect::<Vec<_>>();
        if let Some(org) = org {
            let mut trial = vec![DVec3::ZERO; self.q.len()];
            for g in bad(&out) {
                let (m, bent) = self.quadratic(g, to, org);
                let (m, bent) = (narrow(&m), bent.map(|r| r.map(|x| x as f32 as f64)));
                let err = self.decode(g, to, &m, Some((&bent, org[g])), &mut trial);
                if err <= tol {
                    out.m[g] = m;
                    out.bent.get_or_insert_with(|| vec![[[0.0; 3]; 3]; n])[g] = bent;
                    out.err[g] = err;
                    let own = self.of(g);
                    out.d[own.clone()].copy_from_slice(&trial[own]);
                }
            }
        }
        let left = bad(&out);
        if left.is_empty() {
            return out;
        }
        if n == 1 && self.q.len() > PROBE {
            let some = |p: &[DVec3]| p.iter().step_by(self.q.len() / 512).copied().collect::<Vec<_>>();
            let (q, to) = (some(&self.q), some(to));
            let probe = Fit::new(q, vec![0, to.len()]);
            let m = narrow(&probe.projective(0, &to, &probe.affine(0, &to)));
            let mut seen = vec![DVec3::ZERO; to.len()];
            if probe.decode(0, &to, &m, None, &mut seen) > 10.0 * tol {
                return out;
            }
        }
        for g in left {
            out.m[g] = narrow(&self.projective(g, to, &affine[g]));
            out.err[g] = self.decode(g, to, &out.m[g], None, &mut out.d);
        }
        out
    }
}

// ----------------------------------------------------------------------------------------------- one geometry
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum PoseKind {
    /// a map per island
    Islands = 0,
    /// one of the whole word after another pose
    Word = 1,
    /// bent maps, one per island
    Bent = 2,
}

/// A frame of a [`Segment`].
#[derive(Clone, Debug)]
pub struct Pose {
    pub kind: PoseKind,
    /// from the prototypes, one per island; or one, after the islands pose of frame `after`
    pub maps: Vec<Map>,
    pub bent: Option<Vec<Bent>>,
    /// each island attribute's values, island after island; `None`: those of the pose it follows
    pub attrs: Option<Vec<Vec<f32>>>,
    pub err: f64,
    /// how many of its maps are projective
    pub projective: usize,
    pub after: usize,
    /// positions and turned normals of an islands pose, as its fit decoded them
    decoded: Option<(Vec<DVec3>, Vec<DVec3>)>,
}

impl Pose {
    /// The pose as the bake holds it.
    fn block(&self) -> Vec<u8> {
        let head = [self.kind as u32, self.attrs.is_some() as u32, self.after as u32, 0];
        let mut out: Vec<u8> = head.iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut put = |x: f64| out.extend((x as f32).to_le_bytes());
        self.maps.iter().flatten().flatten().for_each(|x| put(*x));
        self.bent.iter().flatten().flatten().flatten().for_each(|x| put(*x));
        out.extend(self.attrs.iter().flatten().flatten().flat_map(|x| x.to_le_bytes()));
        out
    }
}

/// The islands pose word poses follow.
struct Followed {
    frame: usize,
    n: Vec<DVec3>,
    fit: Fit,
    attrs: Vec<Vec<f32>>,
}

/// One geometry of a word, made from its base frame.
struct Segment {
    tol: f64,
    topo: Topology,
    layout: Layout,
    /// vertices not only sliver triangles use
    solid: Vec<bool>,
    /// the attributes with one value per island: key, components
    island_keys: Vec<(String, usize)>,
    /// the others, per materialised vertex: key, components, values
    vertex_keys: Vec<(String, usize, Vec<f32>)>,
    /// per island its prototype
    proto: Vec<u32>,
    /// the prototypes' first vertices and triangles, and one more
    pv0: Vec<usize>,
    pt0: Vec<usize>,
    p_pos: Vec<[f32; 3]>,
    p_nrm: Vec<[f32; 3]>,
    p_attr: Vec<Vec<f32>>,
    p_tris: Vec<[u32; 3]>,
    /// each vertex's normal in its prototype, and each island's bent maps' origin
    qn: Vec<DVec3>,
    org: Vec<DVec3>,
    fit: Fit,
    follows: Option<Followed>,
}

fn wide(p: &[f32; 3]) -> DVec3 {
    DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64)
}

/// The rows `at` of values of `comp` components.
fn gathered(data: &[f32], comp: usize, at: &[u32]) -> Vec<f32> {
    at.iter().flat_map(|v| &data[*v as usize * comp..][..comp]).copied().collect()
}

/// The one value each island's vertices share, or `None` when some island's differ.
fn per_island(values: &[f32], comp: usize, v0: &[usize]) -> Option<Vec<f32>> {
    let mut out = Vec::with_capacity((v0.len() - 1) * comp);
    for w in v0.windows(2) {
        let own = &values[w[0] * comp..w[1] * comp];
        let first = &own[..comp];
        if own.chunks_exact(comp).any(|r| r != first) {
            return None;
        }
        out.extend_from_slice(first);
    }
    Some(out)
}

/// Whether normals match the drawn ones within [`NORMAL_TOL`] (a zero normal stays zero).
fn normal_ok(n: DVec3, truth: DVec3) -> bool {
    let long = truth.length();
    if long > 0.5 { n.dot(truth) / long >= NORMAL_TOL.cos() } else { n.length_squared() < 1e-12 }
}

impl Segment {
    /// The geometry of a frame, and the frame's own pose in it.
    fn new(f: &Drawn, topo: Topology, tol: f64) -> (Segment, Pose) {
        let layout = Layout::new(&topo);
        let l = &layout;
        let n = l.count;
        let pm: Vec<DVec3> = l.src.iter().map(|v| wide(&f.p[*v as usize])).collect();
        let mut nm: Vec<DVec3> = l.src.iter().map(|v| wide(&f.n[*v as usize])).collect();
        // vertices only sliver triangles use: their normals are rounding noise; they take their island's
        let extent = pm.iter().map(|p| p.abs().max_element()).fold(1e-6, f64::max);
        let mut solid = vec![false; pm.len()];
        for t in &l.tris {
            let [a, b, c] = t.map(|v| pm[v as usize]);
            let area2 = (b - a).cross(c - a).length();
            let edge = (b - a).length().max((c - a).length()).max((c - b).length());
            if area2 >= SLIVER * extent * edge.max(1e-30) {
                t.iter().for_each(|v| solid[*v as usize] = true);
            }
        }
        for w in l.v0.windows(2) {
            let own = w[0]..w[1];
            if own.clone().all(|v| solid[v]) {
                continue;
            }
            let mean = unit(own.clone().filter(|&v| solid[v]).map(|v| nm[v]).sum());
            if mean.length_squared() > 0.5 {
                own.filter(|&v| !solid[v]).for_each(|v| nm[v] = mean);
            }
        }
        let (mut island_keys, mut base_vals, mut vertex_keys) = (Vec::new(), Vec::new(), Vec::new());
        for a in f.attrs {
            let own = gathered(a.data, a.comp, &l.src);
            match per_island(&own, a.comp, &l.v0) {
                Some(vals) => {
                    island_keys.push((a.key.to_string(), a.comp));
                    base_vals.push(vals);
                }
                None => vertex_keys.push((a.key.to_string(), a.comp, own)),
            }
        }
        // prototypes: islands alike in shape, triangles and per-vertex attributes, one map apart
        type Sign = (usize, Vec<[u32; 3]>, Vec<u32>);
        let mut at: HashMap<Sign, usize> = HashMap::new();
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for i in 0..n {
            let (lo, hi) = (l.v0[i], l.v0[i + 1]);
            let tris = l.tris[l.t0[i]..l.t0[i + 1]].iter().map(|t| t.map(|v| v - lo as u32)).collect();
            let vals = vertex_keys.iter().flat_map(|(_, c, v): &(_, usize, Vec<f32>)| &v[lo * c..hi * c]);
            let sign = (hi - lo, tris, vals.map(|x| x.to_bits()).collect());
            let g = *at.entry(sign).or_insert_with(|| {
                groups.push(Vec::new());
                groups.len() - 1
            });
            groups[g].push(i);
        }
        let mut proto_of: Vec<usize> = (0..n).collect();
        let mut base = vec![IDENTITY; n]; // the base frame: each island from its prototype
        let mut err = 0.0f64;
        for mut rest in groups {
            while rest.len() > 1 {
                let (p, cand) = (rest[0], &rest[1..]);
                let alike = alike(l, &pm, &nm, &solid, p, cand, tol);
                let mut left = Vec::new();
                for (i, a) in cand.iter().zip(alike) {
                    match a {
                        Some((m, e)) => {
                            proto_of[*i] = p;
                            base[*i] = m;
                            err = err.max(e);
                        }
                        None => left.push(*i),
                    }
                }
                rest = left;
            }
        }
        let protos: Vec<usize> = (0..n).filter(|&i| proto_of[i] == i).collect();
        let mut index = vec![0u32; n];
        protos.iter().enumerate().for_each(|(k, p)| index[*p] = k as u32);
        let proto: Vec<u32> = proto_of.iter().map(|p| index[*p]).collect();
        let (mut pv0, mut pt0) = (vec![0], vec![0]);
        let (mut p_pos, mut p_nrm, mut p_tris) = (Vec::new(), Vec::new(), Vec::new());
        let mut p_attr = vec![Vec::new(); vertex_keys.len()];
        for &p in &protos {
            let (lo, hi) = (l.v0[p], l.v0[p + 1]);
            p_pos.extend(pm[lo..hi].iter().map(|p| p.as_vec3().to_array()));
            p_nrm.extend(nm[lo..hi].iter().map(|n| n.as_vec3().to_array()));
            for (a, (_, c, v)) in p_attr.iter_mut().zip(&vertex_keys) {
                a.extend_from_slice(&v[lo * c..hi * c]);
            }
            p_tris.extend(l.tris[l.t0[p]..l.t0[p + 1]].iter().map(|t| t.map(|v| v - lo as u32)));
            pv0.push(p_pos.len());
            pt0.push(p_tris.len());
        }
        let from = |v: usize| {
            let i = l.isl[v] as usize;
            pv0[proto[i] as usize] + v - l.v0[i]
        };
        let q: Vec<DVec3> = (0..l.src.len()).map(|v| wide(&p_pos[from(v)])).collect();
        let qn = (0..l.src.len()).map(|v| wide(&p_nrm[from(v)])).collect();
        let org = proto.iter().map(|p| wide(&p_pos[pv0[*p as usize]])).collect();
        let fit = Fit::new(q, l.v0.clone());
        let pose = Pose {
            kind: PoseKind::Islands,
            maps: base,
            bent: None,
            attrs: Some(base_vals),
            err,
            projective: 0,
            after: 0,
            decoded: None,
        };
        let seg = Segment {
            tol, topo, solid, island_keys, vertex_keys, proto, pv0, pt0, p_pos, p_nrm, p_attr, p_tris, qn, org, fit, layout,
            follows: None,
        };
        (seg, pose)
    }

    /// Island attribute values of a frame, or `None` (per-vertex ones changed, island ones not one per island).
    fn values(&self, f: &Drawn) -> Option<Vec<Vec<f32>>> {
        let l = &self.layout;
        let find = |key: &str| f.attrs.iter().find(|a| a.key == key);
        for (key, comp, was) in &self.vertex_keys {
            let a = find(key).filter(|a| a.comp == *comp)?;
            let same = l.src.iter().zip(was.chunks_exact(*comp)).all(|(v, w)| &a.data[*v as usize * comp..][..*comp] == w);
            if !same {
                return None;
            }
        }
        let one = |(key, comp): &(String, usize)| {
            let a = find(key).filter(|a| a.comp == *comp)?;
            per_island(&gathered(a.data, *comp, &l.src), *comp, &l.v0)
        };
        self.island_keys.iter().map(one).collect()
    }

    /// The pose of a later frame of this topology, or `None`: a new geometry starts.
    fn pose(&mut self, f: &Drawn) -> Option<Pose> {
        let vals = self.values(f)?;
        let pm: Vec<DVec3> = self.layout.src.iter().map(|v| wide(&f.p[*v as usize])).collect();
        let nm: Vec<DVec3> = self.layout.src.iter().map(|v| wide(&f.n[*v as usize])).collect();
        self.word(&pm, &nm, &vals).or_else(|| self.islands(&pm, &nm, vals))
    }

    fn word(&mut self, pm: &[DVec3], nm: &[DVec3], vals: &[Vec<f32>]) -> Option<Pose> {
        let (tol, solid) = (self.tol, &self.solid);
        let r = self.follows.as_mut()?;
        let got = r.fit.maps(pm, None, tol);
        let m = got.m[0];
        let turned = |v: usize| unit(turn(&m, r.fit.q[v], r.n[v], None));
        if !(got.err[0] <= tol) || !(0..pm.len()).all(|v| !solid[v] || normal_ok(turned(v), nm[v])) {
            return None;
        }
        Some(Pose {
            kind: PoseKind::Word,
            maps: got.m,
            bent: None,
            attrs: (r.attrs != vals).then(|| vals.to_vec()),
            err: got.err[0],
            projective: !is_affine(&m) as usize,
            after: r.frame,
            decoded: None,
        })
    }

    fn islands(&mut self, pm: &[DVec3], nm: &[DVec3], vals: Vec<Vec<f32>>) -> Option<Pose> {
        let got = self.fit.maps(pm, Some(&self.org), self.tol);
        if got.err.iter().any(|e| !(*e <= self.tol)) {
            return None;
        }
        let turned: Vec<DVec3> = (0..pm.len())
            .map(|v| {
                let g = self.layout.isl[v] as usize;
                turn(&got.m[g], self.fit.q[v], self.qn[v], got.bend(g, Some(&self.org)))
            })
            .collect();
        if !(0..pm.len()).all(|v| !self.solid[v] || normal_ok(unit(turned[v]), nm[v])) {
            return None;
        }
        Some(Pose {
            kind: if got.bent.is_some() { PoseKind::Bent } else { PoseKind::Islands },
            projective: got.m.iter().filter(|m| !is_affine(m)).count(),
            err: got.err.iter().copied().fold(0.0, f64::max),
            maps: got.m,
            bent: got.bent,
            attrs: Some(vals),
            after: 0,
            decoded: Some((got.d, turned)),
        })
    }

    /// Frame `k` is stored with `pose`: an islands pose becomes the one word poses follow.
    fn held(&mut self, k: usize, pose: Pose) {
        if pose.kind == PoseKind::Word {
            return;
        }
        let (p, n) = pose.decoded.unwrap_or_else(|| {
            (0..self.fit.q.len())
                .map(|v| {
                    let g = self.layout.isl[v] as usize;
                    let bend = pose.bent.as_ref().map(|b| (&b[g], self.org[g]));
                    let q = self.fit.q[v];
                    (apply(&pose.maps[g], q, bend), turn(&pose.maps[g], q, self.qn[v], bend))
                })
                .unzip()
        });
        let v0 = vec![0, p.len()];
        self.follows = Some(Followed { frame: k, n, fit: Fit::new(p, v0), attrs: pose.attrs.unwrap_or_default() });
    }

    /// Writes the geometry's tables.
    fn write(&self, put: &mut Put) -> Geometry {
        let l = &self.layout;
        let table = |rows: Vec<[usize; 4]>| {
            rows.into_iter().flatten().flat_map(|x| (x as u32).to_le_bytes()).collect::<Vec<u8>>()
        };
        let pairs = |v: &[usize]| v.windows(2).map(|w| [w[0], w[1] - w[0]]).collect::<Vec<_>>();
        let protos = pairs(&self.pv0).into_iter().zip(pairs(&self.pt0)).map(|(v, t)| [v[0], v[1], t[0], t[1]]).collect();
        let islands = (0..l.count).map(|i| [self.proto[i] as usize, l.slot[i], l.v0[i], l.t0[i]]).collect();
        let at = put(&table(islands), Kind::U32);
        let mut attributes = vec![
            ("position".to_string(), Stored::new(put(bytemuck::cast_slice(&self.p_pos), Kind::F32), 3)),
            ("normal".to_string(), Stored::new(put(bytemuck::cast_slice(&self.p_nrm), Kind::F32), 3)),
        ];
        let mut seen: Vec<(usize, usize)> = Vec::new(); // an attribute, where it is
        for (i, (key, comp, _)) in self.vertex_keys.iter().enumerate() {
            let same = |j: &(usize, usize)| self.vertex_keys[j.0].1 == *comp && self.p_attr[j.0] == self.p_attr[i];
            let offset = seen.iter().find(|j| same(j)).map(|j| j.1).unwrap_or_else(|| {
                let at = put(bytemuck::cast_slice(&self.p_attr[i]), Kind::F32);
                seen.push((i, at));
                at
            });
            attributes.push((key.clone(), Stored::new(offset, *comp)));
        }
        Geometry {
            vertices: l.src.len(),
            triangles: Span { offset: at, count: l.tris.len() },
            slots: l.slots.clone(),
            attributes: Nothing {},
            fit: Fitted {
                protos: Protos {
                    count: self.pv0.len() - 1,
                    table: put(&table(protos), Kind::U32),
                    vertices: self.p_pos.len(),
                    attributes,
                    triangles: Span {
                        offset: put(bytemuck::cast_slice(&self.p_tris), Kind::U32),
                        count: self.p_tris.len(),
                    },
                },
                islands: Islands { count: l.count, table: at },
                attrs: self.island_keys.clone(),
            },
        }
    }
}

/// Which islands of `cand` one map takes island `p` onto (positions within `tol`, derived normals within [`NORMAL_TOL`]):
/// the map as 32 bits hold it, and its error.
fn alike(
    l: &Layout,
    pm: &[DVec3],
    nm: &[DVec3],
    solid: &[bool],
    p: usize,
    cand: &[usize],
    tol: f64,
) -> Vec<Option<(Map, f64)>> {
    let own = l.v0[p]..l.v0[p + 1];
    let size = own.len();
    let short = |v: DVec3| v.as_vec3().as_dvec3();
    let q: Vec<DVec3> = pm[own.clone()].iter().map(|p| short(*p)).collect();
    let mut one = Fit::new(q, vec![0, size]);
    cand.iter()
        .map(|&i| {
            let at = l.v0[i];
            let got = one.maps(&pm[at..at + size], None, tol);
            let turned = |v: usize| unit(turn(&got.m[0], one.q[v], short(nm[own.start + v]), None));
            let ok = got.err[0] <= tol
                && (0..size).all(|v| {
                    !(solid[own.start + v] && solid[at + v]) || normal_ok(turned(v), nm[at + v])
                });
            ok.then_some((got.m[0], got.err[0]))
        })
        .collect()
}

// ------------------------------------------------------------------------------------------------- the record
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Span {
    pub offset: usize,
    pub count: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Stored {
    pub offset: usize,
    pub comp: usize,
    #[serde(rename = "type")]
    pub kind: &'static str,
}

impl Stored {
    fn new(offset: usize, comp: usize) -> Self {
        Stored { offset, comp, kind: "f32" }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Nothing {}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Islands {
    pub count: usize,
    /// rows of prototype, slot, first vertex, first triangle
    pub table: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Protos {
    pub count: usize,
    /// rows of first vertex, vertices, first triangle, triangles
    pub table: usize,
    pub vertices: usize,
    #[serde(serialize_with = "as_map")]
    pub attributes: Vec<(String, Stored)>,
    pub triangles: Span,
}

fn as_map<S: Serializer>(rows: &[(String, Stored)], s: S) -> Result<S::Ok, S::Error> {
    s.collect_map(rows.iter().map(|(k, v)| (k, v)))
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Fitted {
    pub protos: Protos,
    pub islands: Islands,
    /// the island attributes a pose holds: key, components
    pub attrs: Vec<(String, usize)>,
}

/// A geometry's record; the offsets are BYTES.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Geometry {
    pub vertices: usize,
    pub triangles: Span,
    pub slots: Vec<[usize; 3]>,
    pub attributes: Nothing,
    pub fit: Fitted,
}

impl Geometry {
    /// The record with its offsets moved by `base`.
    pub fn relocate(&self, base: usize) -> Geometry {
        let mut g = self.clone();
        g.triangles.offset += base;
        g.fit.protos.table += base;
        g.fit.protos.triangles.offset += base;
        g.fit.protos.attributes.iter_mut().for_each(|a| a.1.offset += base);
        g.fit.islands.table += base;
        g
    }
}

/// A word's record: per frame its geometry and its pose's BYTE offset, -1 where it is hidden.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Record {
    pub geoms: Vec<Geometry>,
    pub frames: Vec<i64>,
    pub poses: Vec<i64>,
}

// ----------------------------------------------------------------------------------------------------- a word
/// What each frame of a word became.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Stats {
    pub frames: usize,
    pub word: usize,
    pub islands: usize,
    pub bent: usize,
    pub projective: usize,
    pub geoms: usize,
    pub refit: usize,
    pub err: f64,
}

/// What a frame became.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Became {
    Word,
    Islands,
    Bent,
    Geom,
}

/// A word's frames as fitted geometries.
pub struct Word {
    tol: f64,
    frames: Vec<i64>,
    poses: Vec<i64>,
    geoms: Vec<Geometry>,
    seg: Option<Segment>,
    /// the last pose stored and where
    last: Option<(Vec<u8>, usize)>,
    pub stats: Stats,
}

impl Word {
    /// A word of `n` frames.
    pub fn new(n: usize, tol: f64) -> Word {
        Word {
            tol,
            frames: vec![-1; n],
            poses: vec![-1; n],
            geoms: Vec::new(),
            seg: None,
            last: None,
            stats: Stats::default(),
        }
    }

    /// Frame `k` as it is drawn; `topo` when its topology is not the last frame's held (the first frame, the typewriter, a
    /// change of material). Arrays go to `put`.
    pub fn add(&mut self, k: usize, f: &Drawn, topo: Option<Topology>, put: &mut Put) -> Result<Became> {
        self.stats.frames += 1;
        let topo = match topo {
            Some(t) => t,
            None => {
                let seg = self.seg.as_mut().ok_or_else(|| anyhow!("a word's first frame says how it hangs together"))?;
                if let Some(pose) = seg.pose(f) {
                    let (count, became) = match pose.kind {
                        PoseKind::Word => (&mut self.stats.word, Became::Word),
                        PoseKind::Islands => (&mut self.stats.islands, Became::Islands),
                        PoseKind::Bent => (&mut self.stats.bent, Became::Bent),
                    };
                    *count += 1;
                    self.hold(k, pose, put);
                    return Ok(became);
                }
                self.stats.refit += 1;
                std::mem::take(&mut seg.topo)
            }
        };
        if f.p.len() != topo.src.len() || f.n.len() != topo.src.len() || topo.tris.is_empty() {
            bail!("a word of {} drawn vertices, {} normals and {} sources", f.p.len(), f.n.len(), topo.src.len());
        }
        let (seg, pose) = Segment::new(f, topo, self.tol);
        self.geoms.push(seg.write(put));
        self.seg = Some(seg);
        self.last = None;
        self.stats.geoms += 1;
        self.hold(k, pose, put);
        Ok(Became::Geom)
    }

    fn hold(&mut self, k: usize, pose: Pose, put: &mut Put) {
        let block = pose.block();
        let at = match &self.last {
            Some((last, at)) if *last == block => *at, // a frame that did not move: the same pose
            _ => {
                let at = put(&block, Kind::U8);
                self.last = Some((block, at));
                at
            }
        };
        self.frames[k] = self.geoms.len() as i64 - 1;
        self.poses[k] = at as i64;
        self.stats.projective += pose.projective;
        self.stats.err = self.stats.err.max(pose.err);
        if let Some(seg) = &mut self.seg {
            seg.held(k, pose);
        }
    }

    /// No frame comes after the last one added: drops the fitting state, keeping the records. A long clip holds hundreds of
    /// words, each done when its window ends.
    pub fn done(&mut self) {
        self.seg = None;
        self.last = None;
    }

    /// The word's record, its BYTE offsets moved by `base`.
    pub fn record(&self, base: usize) -> Record {
        Record {
            geoms: self.geoms.iter().map(|g| g.relocate(base)).collect(),
            frames: self.frames.clone(),
            poses: self.poses.iter().map(|p| if *p >= 0 { p + base as i64 } else { -1 }).collect(),
        }
    }
}

// --------------------------------------------------------------------------------------------------- decoding
/// A frame in materialised order.
#[derive(Clone, Debug, Default)]
pub struct Decoded {
    pub position: Vec<[f32; 3]>,
    pub normal: Vec<[f32; 3]>,
    /// key, components, values
    pub attrs: Vec<(String, usize, Vec<f32>)>,
    pub tris: Vec<[u32; 3]>,
    pub slots: Vec<[usize; 3]>,
}

fn u32s(lit: &[u8], at: usize, n: usize) -> Result<Vec<u32>> {
    let b = lit.get(at..at + 4 * n).ok_or_else(|| anyhow!("screen type past the end of its bytes"))?;
    Ok(b.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

fn f32s(lit: &[u8], at: usize, n: usize) -> Result<Vec<f32>> {
    Ok(u32s(lit, at, n)?.into_iter().map(f32::from_bits).collect())
}

struct Read {
    kind: u32,
    after: usize,
    maps: Vec<Map>,
    bent: Option<Vec<Bent>>,
    vals: Option<Vec<Vec<f32>>>,
}

fn read_pose(lit: &[u8], at: usize, islands: usize, attrs: &[(String, usize)]) -> Result<Read> {
    let head = u32s(lit, at, 4)?;
    let count = if head[0] == PoseKind::Word as u32 { 1 } else { islands };
    let mut o = at + 16;
    let mut next = |n: usize| {
        let v = f32s(lit, o, n);
        o += 4 * n;
        v
    };
    let rows = |v: Vec<f32>, w: usize| v.chunks_exact(w).map(|r| r.iter().map(|x| *x as f64).collect()).collect::<Vec<Vec<f64>>>();
    let maps = rows(next(16 * count)?, 16).iter().map(|r| std::array::from_fn(|i| std::array::from_fn(|j| r[4 * i + j]))).collect();
    let bent = if head[0] == PoseKind::Bent as u32 {
        let r = rows(next(9 * islands)?, 9);
        Some(r.iter().map(|r| std::array::from_fn(|i| std::array::from_fn(|j| r[3 * i + j]))).collect())
    } else {
        None
    };
    let vals = if head[1] != 0 {
        Some(attrs.iter().map(|(_, c)| next(islands * c)).collect::<Result<_>>()?)
    } else {
        None
    };
    Ok(Read { kind: head[0], after: head[2] as usize, maps, bent, vals })
}

/// Frame `k` of a word from the bake's bytes, or `None` where it is hidden: mkr's decoder, in 64 bits.
pub fn decode(lit: &[u8], rec: &Record, k: usize) -> Result<Option<Decoded>> {
    let (gi, at) = (rec.frames[k], rec.poses[k]);
    if gi < 0 || at < 0 {
        return Ok(None);
    }
    let g = &rec.geoms[gi as usize];
    let (pr, isl) = (&g.fit.protos, &g.fit.islands);
    let n = isl.count;
    let islands = u32s(lit, isl.table, 4 * n)?;
    let protos = u32s(lit, pr.table, 4 * pr.count)?;
    let proto = |i: usize| &protos[4 * islands[4 * i] as usize..][..4];
    let stored = |key: &str| {
        let a = pr.attributes.iter().find(|a| a.0 == key).ok_or_else(|| anyhow!("screen type without its {key}s"))?;
        f32s(lit, a.1.offset, pr.vertices * a.1.comp)
    };
    let points = |v: Vec<f32>| v.chunks_exact(3).map(|p| wide(&[p[0], p[1], p[2]])).collect::<Vec<_>>();
    let (p_pos, p_nrm) = (points(stored("position")?), points(stored("normal")?));
    let p_tris = u32s(lit, pr.triangles.offset, 3 * pr.triangles.count)?;
    let pose = read_pose(lit, at as usize, n, &g.fit.attrs)?;
    let first = if pose.kind == PoseKind::Word as u32 {
        Some(read_pose(lit, rec.poses[pose.after] as usize, n, &g.fit.attrs)?)
    } else {
        None
    };
    let own = first.as_ref().unwrap_or(&pose);
    let mut out = Decoded { slots: g.slots.clone(), ..Default::default() };
    let mut from = Vec::new();
    for i in 0..n {
        let t = proto(i);
        let org = p_pos[t[0] as usize];
        let bend = own.bent.as_ref().map(|b| (&b[i], org));
        for v in (t[0] as usize..).take(t[1] as usize) {
            let (mut p, mut nrm) = (apply(&own.maps[i], p_pos[v], bend), turn(&own.maps[i], p_pos[v], p_nrm[v], bend));
            if first.is_some() {
                (p, nrm) = (apply(&pose.maps[0], p, None), turn(&pose.maps[0], p, nrm, None));
            }
            out.position.push(p.as_vec3().to_array());
            out.normal.push(unit(nrm).as_vec3().to_array());
            from.push(v as u32);
        }
        let base = islands[4 * i + 2];
        let tris = &p_tris[3 * t[2] as usize..][..3 * t[3] as usize];
        out.tris.extend(tris.chunks_exact(3).map(|t| [t[0] + base, t[1] + base, t[2] + base]));
    }
    for (key, a) in pr.attributes.iter().filter(|a| a.0 != "position" && a.0 != "normal") {
        out.attrs.push((key.clone(), a.comp, gathered(&stored(key)?, a.comp, &from)));
    }
    let vals = pose.vals.as_ref().or(own.vals.as_ref()).ok_or_else(|| anyhow!("a pose without its values"))?;
    let counts: Vec<usize> = (0..n).map(|i| proto(i)[1] as usize).collect();
    for ((key, comp), vals) in g.fit.attrs.iter().zip(vals) {
        let rows = vals.chunks_exact(*comp).zip(&counts);
        out.attrs.push((key.clone(), *comp, rows.flat_map(|(r, c)| r.repeat(*c)).collect()));
    }
    Ok(Some(out))
}
