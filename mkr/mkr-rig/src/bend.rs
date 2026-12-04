//! The bend fit: the tables from which a renderer rebuilds Blender's corner normals of a deforming mesh (skinned or
//! shape-keyed) on every frame, computed without Blender (the bake's `lit.meshes[].bend`; the algorithm and its doc are
//! `mkmmd/core/bend.py`'s, whose numpy this is: the same inputs, the same choices, threaded over fans).
//!
//! - [`fans`]: Blender's corner fans of a mesh (`bend.fans`): the corners round one vertex joined across the smooth
//!   edges between them, each fan numbered by the rank of its least corner.
//! - [`Topology`]: what the fit and the rebuild read of a mesh and its fans (per fan its corners, edges, candidate
//!   frames); [`Topology::fit`] is `bend.fit` (alpha and beta per corner, each fan's reference and other edge picked
//!   on deformed shapes, a prior fit's edges kept while about as good); [`Topology::corner_normals`] the rebuild per
//!   corner of a fit on any shape.
//! - [`normals`]: `bend.normals`, the rebuild a renderer does from the bake's arrays ([`Tables`]).
//! - [`run`]: a whole build's fits (per bending mesh its fit frames' positions from `skin::SceneSkin` and corner normals
//!   from `meshcache::Normals`; reuse of the last fit of the same inputs from a store) and the native self-check (the
//!   fit's rebuild against `Normals` on the check frames); [`cli`]: `mkr-rig bend` (with the evaluator).
//!
//! Numerics are numpy's: 64-bit floats, the same operations in the same order (sums per fan in corner order,
//! `np.round(err, 6)` as `rint(err·1e6)/1e6`, Python's `%`), so that the integer choices are the reference's but where
//! two candidates' errors straddle a rounding step by an ulp.

use std::f64::consts::{PI, TAU};

use rayon::prelude::*;

use crate::math::DVec3;

/// A fan keeps the edge it had while that edge's rebuild is no worse than the best one's by this much a shape.
pub const KEEP: f64 = 0.1 * (PI / 180.0);

// ============================================================================================================ numbers

/// numpy's `np.einsum("ij,ij->i")` for one row: the products summed onto +0.0, so a sum of zeros is +0.0, never -0.0
/// (`atan2(-0.0, x < 0)` is -pi where numpy's is +pi: a corner on its fan's normal, whose beta is a tie, would get
/// beta 0.5 where Blender's fit gives 0).
#[inline]
fn dot(a: DVec3, b: DVec3) -> f64 {
    0.0 + a.x * b.x + a.y * b.y + a.z * b.z
}

/// numpy's `np.cross`.
#[inline]
fn cross(a: DVec3, b: DVec3) -> DVec3 {
    DVec3::new(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
}

/// numpy's `np.maximum` (NaN wins).
#[inline]
fn maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || a >= b { a } else { b }
}

/// `bend._unit`: `v / max(|v|, 1e-30)`.
#[inline]
fn unit(v: DVec3) -> DVec3 {
    let n = maximum((v.x * v.x + v.y * v.y + v.z * v.z).sqrt(), 1e-30);
    DVec3::new(v.x / n, v.y / n, v.z / n)
}

/// `bend._angle`: the angle between two vectors (NaN in, NaN out).
#[inline]
fn angle(a: DVec3, b: DVec3) -> f64 {
    dot(unit(a), unit(b)).clamp(-1.0, 1.0).acos()
}

/// Python's (numpy's) float `%`: the remainder with the divisor's sign.
#[inline]
fn pymod(a: f64, b: f64) -> f64 {
    let m = a % b;
    if m != 0.0 {
        if (b < 0.0) != (m < 0.0) { m + b } else { m }
    } else {
        0.0f64.copysign(b)
    }
}

/// `bend.frames` for one fan: the reference edge flattened onto the plane square to `ln` (`r`), `o = ln × r`, and
/// the span round `ln` from the reference to the other edge (a whole turn when they are one edge).
#[inline]
fn frame(p: &[DVec3], ln: DVec3, v: u32, reference: u32, other: u32) -> (DVec3, DVec3, f64) {
    let pv = p[v as usize];
    let flat = |w: u32| {
        let d = p[w as usize] - pv;
        unit(d - ln * dot(d, ln))
    };
    let (r, oth) = (flat(reference), flat(other));
    let o = cross(ln, r);
    let d = dot(r, oth).clamp(-1.0, 1.0);
    let span = if d >= 1.0 - 1e-6 {
        TAU
    } else if dot(o, oth) < 0.0 {
        TAU - d.acos()
    } else {
        d.acos()
    };
    (r, o, span)
}

/// `bend.custom` for one corner: alpha in units of `ra` (negative: past it, counted from a whole turn), beta in units
/// of `span`.
#[inline]
fn custom(ln: DVec3, ra: f64, r: DVec3, o: DVec3, span: f64, alpha: f64, beta: f64) -> DVec3 {
    let (sa, ca) = turn(ra, alpha).sin_cos();
    custom_at(ln, ca, sa, r, o, span, beta)
}

/// The angle from `ln` of a custom normal: alpha in units of `ra`.
#[inline]
fn turn(ra: f64, alpha: f64) -> f64 {
    if alpha >= 0.0 { alpha * ra } else { TAU + alpha * (TAU - ra) }
}

/// [`custom`] with that angle's cosine and sine given (one per fan when its candidates share it).
#[inline]
fn custom_at(ln: DVec3, ca: f64, sa: f64, r: DVec3, o: DVec3, span: f64, beta: f64) -> DVec3 {
    let b = beta * span;
    unit(ln * ca + (r * b.cos() + o * b.sin()) * sa)
}

/// The angle in degrees of each corner's `got` to `want`, NaN as 180 (`Lit.check`'s `degrees`).
pub fn degrees(got: &[DVec3], want: &[DVec3]) -> Vec<f64> {
    got.par_iter()
        .zip(want.par_iter())
        .map(|(&a, &b)| {
            let d = angle(a, b).to_degrees();
            if d.is_nan() { 180.0 } else { d }
        })
        .collect()
}

/// `[max, 99th, 99.9th percentile]` of `ang` (numpy's linear percentile), as `Lit.check` reports a mesh's normals;
/// zeros for none.
pub fn stats(ang: &mut [f64]) -> [f64; 3] {
    if ang.is_empty() {
        return [0.0; 3];
    }
    ang.par_sort_unstable_by(f64::total_cmp);
    let n = ang.len();
    let pct = |q: f64| {
        let x = (q / 100.0) * (n - 1) as f64;
        let i = x.floor();
        let t = x - i;
        let (i, j) = (i as usize, (i as usize + 1).min(n - 1));
        let (a, b) = (ang[i], ang[j]);
        let d = b - a;
        if t >= 0.5 { b - d * (1.0 - t) } else { a + d * t }
    };
    [ang[n - 1], pct(99.0), pct(99.9)]
}

// =============================================================================================================== fans

/// A mesh's corner fans (`bend.fans`).
#[derive(Debug, Clone, PartialEq)]
pub struct Fans {
    /// Each corner's fan, fans numbered by their least corner's rank.
    pub fan: Vec<u32>,
    pub count: usize,
    /// Per edge: between two smooth faces wound alike, not sharp (the fans join across it).
    pub smooth_edge: Vec<bool>,
    /// Each corner's next and previous corner in its face.
    pub next: Vec<u32>,
    pub prev: Vec<u32>,
}

fn find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let p = parent[parent[x as usize] as usize];
        parent[x as usize] = p;
        x = p;
    }
    x
}

/// The corner fans from a mesh's arrays: corner vertex `cv`, corner face `cpoly`, corner edge `ce`, face `start`
/// corner and corner count `tot`, per edge `sharp`, per face `smooth` (`bend.fans`).
pub fn fans(cv: &[u32], cpoly: &[u32], ce: &[u32], start: &[u32], tot: &[u32], sharp: &[bool], smooth: &[bool]) -> Fans {
    let (nl, ne) = (cv.len(), sharp.len());
    let mut next = vec![0u32; nl];
    let mut prev = vec![0u32; nl];
    for c in 0..nl {
        let f = cpoly[c] as usize;
        let (s, t) = (start[f], tot[f]);
        let at = c as u32 - s;
        next[c] = s + (at + 1) % t;
        prev[c] = s + (at + t - 1) % t;
    }
    // an edge of exactly two corners: the lesser is c1, the other c2
    let mut first = vec![u32::MAX; ne];
    let mut second = vec![u32::MAX; ne];
    let mut many = vec![false; ne];
    for (c, &e) in ce.iter().enumerate() {
        let e = e as usize;
        if first[e] == u32::MAX {
            first[e] = c as u32;
        } else if second[e] == u32::MAX {
            second[e] = c as u32;
        } else {
            many[e] = true;
        }
    }
    let mut smooth_edge = vec![false; ne];
    let mut parent: Vec<u32> = (0..nl as u32).collect();
    let join = |parent: &mut Vec<u32>, a: u32, b: u32| {
        let (ra, rb) = (find(parent, a), find(parent, b));
        if ra < rb {
            parent[rb as usize] = ra;
        } else if rb < ra {
            parent[ra as usize] = rb;
        }
    };
    for e in 0..ne {
        if second[e] == u32::MAX || many[e] {
            continue;
        }
        let (c1, c2) = (first[e] as usize, second[e] as usize);
        if sharp[e] || !smooth[cpoly[c1] as usize] || !smooth[cpoly[c2] as usize] || cv[c1] != cv[next[c2] as usize] {
            continue;
        }
        smooth_edge[e] = true;
        join(&mut parent, c1 as u32, next[c2]);
        join(&mut parent, next[c1], c2 as u32);
    }
    let mut fan = vec![0u32; nl];
    let mut count = 0u32;
    for c in 0..nl {
        let r = find(&mut parent, c as u32) as usize;
        if r == c {
            fan[c] = count;
            count += 1;
        } else {
            fan[c] = fan[r];
        }
    }
    Fans { fan, count: count as usize, smooth_edge, next, prev }
}

/// The fans of a mesh dump: `sharp_edge` per edge, a face smooth unless `sharp_face` (`bake_lit._fans`).
pub fn mesh_fans(mesh: &crate::meshcache::Mesh) -> Fans {
    let nf = mesh.face_offsets.len() - 1;
    let start = &mesh.face_offsets[..nf];
    let tot: Vec<u32> = mesh.face_offsets.windows(2).map(|w| w[1] - w[0]).collect();
    let cpoly = corner_faces(&mesh.face_offsets);
    let smooth: Vec<bool> = mesh.sharp_faces.iter().map(|&s| !s).collect();
    fans(&mesh.corner_verts, &cpoly, &mesh.corner_edges, start, &tot, &mesh.sharp_edges, &smooth)
}

/// Each corner's face from the faces' corner offsets.
pub fn corner_faces(face_offsets: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(*face_offsets.last().unwrap_or(&0) as usize);
    for (f, w) in face_offsets.windows(2).enumerate() {
        out.extend(std::iter::repeat_n(f as u32, (w[1] - w[0]) as usize));
    }
    out
}

/// A stable counting sort of `0..keys.len()` by `keys` (`< n`): (offsets `[n + 1]`, items).
fn csr(keys: &[u32], n: usize) -> (Vec<u32>, Vec<u32>) {
    let mut off = vec![0u32; n + 1];
    for &k in keys {
        off[k as usize + 1] += 1;
    }
    for i in 0..n {
        off[i + 1] += off[i];
    }
    let mut at = off.clone();
    let mut items = vec![0u32; keys.len()];
    for (i, &k) in keys.iter().enumerate() {
        items[at[k as usize] as usize] = i as u32;
        at[k as usize] += 1;
    }
    (off, items)
}

#[inline]
fn range(off: &[u32], i: usize) -> std::ops::Range<usize> {
    off[i] as usize..off[i + 1] as usize
}

// =============================================================================================================== fit

/// A deformed shape the fit lands on: positions per vertex and Blender's corner normals.
#[derive(Debug, Clone, Copy)]
pub struct Shape<'a> {
    pub positions: &'a [DVec3],
    pub normals: &'a [DVec3],
}

/// `bend.fit`'s result: per fan its vertex, reference and other edge (far vertices) and its edges (`edge_offsets`
/// into `edge_far`, by fan); per corner alpha and beta.
#[derive(Debug, Clone, PartialEq)]
pub struct Fit {
    pub vertex: Vec<u32>,
    pub reference: Vec<u32>,
    pub other: Vec<u32>,
    pub edge_offsets: Vec<u32>,
    pub edge_far: Vec<u32>,
    pub alpha: Vec<f64>,
    pub beta: Vec<f64>,
}

impl Fit {
    /// Each edge's fan (`edge_fan` of `bend.fit`).
    pub fn edge_fan(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.edge_far.len());
        for f in 0..self.vertex.len() {
            out.extend(std::iter::repeat_n(f as u32, range(&self.edge_offsets, f).len()));
        }
        out
    }
}

/// What the fit and the rebuild read of a mesh and its fans.
#[derive(Debug, Clone)]
pub struct Topology {
    pub nv: usize,
    pub cv: Vec<u32>,
    pub cpoly: Vec<u32>,
    pub face_offsets: Vec<u32>,
    pub fans: Fans,
    /// Per fan its corners, ascending.
    fan_offsets: Vec<u32>,
    fan_corners: Vec<u32>,
    /// Per fan: its least corner and that corner's vertex.
    c0: Vec<u32>,
    pub vertex: Vec<u32>,
    /// Per fan its edges by far vertex, ascending, and whether each is a boundary of the fan.
    edge_offsets: Vec<u32>,
    edge_far: Vec<u32>,
    /// Per fan its candidate frames (reference, other): a closed fan's every edge as both; an open fan's (two
    /// boundary edges) the two boundary edges each way.
    cand_offsets: Vec<u32>,
    cand: Vec<(u32, u32)>,
    /// Per fan the edge a tie falls to.
    first_ref: Vec<u32>,
}

impl Topology {
    /// From the mesh's arrays: `nv` vertices, corner vertex `cv` and edge `ce`, the faces' corner offsets and the
    /// fans of [`fans`].
    pub fn new(nv: usize, cv: &[u32], ce: &[u32], face_offsets: &[u32], fans: Fans) -> Topology {
        let nl = cv.len();
        let nfan = fans.count;
        let cpoly = corner_faces(face_offsets);
        let (fan_offsets, fan_corners) = csr(&fans.fan, nfan);
        let c0: Vec<u32> = (0..nfan).map(|f| fan_corners[fan_offsets[f] as usize]).collect();
        let vertex: Vec<u32> = c0.iter().map(|&c| cv[c as usize]).collect();
        let (next, prev, smooth) = (&fans.next, &fans.prev, &fans.smooth_edge);
        // each fan's edges: (far vertex, first position in [next ends ++ prev ends], its edge), the first of each far
        let per: Vec<(Vec<u32>, Vec<bool>, Vec<(u32, u32)>, u32)> = (0..nfan)
            .into_par_iter()
            .map(|f| {
                let corners = &fan_corners[range(&fan_offsets, f)];
                let mut e: Vec<(u32, usize, u32)> = Vec::with_capacity(2 * corners.len());
                for &c in corners {
                    let c = c as usize;
                    e.push((cv[next[c] as usize], c, ce[c]));
                    e.push((cv[prev[c] as usize], nl + c, ce[prev[c] as usize]));
                }
                e.sort_unstable_by_key(|&(far, at, _)| (far, at));
                e.dedup_by_key(|x| x.0);
                let far: Vec<u32> = e.iter().map(|x| x.0).collect();
                let bnd: Vec<bool> = e.iter().map(|x| !smooth[x.2 as usize]).collect();
                let nb = bnd.iter().filter(|&&b| b).count();
                let cand = if nb == 2 {
                    let mut b = far.iter().zip(&bnd).filter(|x| *x.1).map(|x| *x.0);
                    let (b0, b1) = (b.next().unwrap(), b.next().unwrap());
                    vec![(b0, b1), (b1, b0)]
                } else {
                    far.iter().map(|&w| (w, w)).collect()
                };
                let first_ref = if nb == 2 {
                    let c_in = corners.iter().map(|&c| c as usize).find(|&c| !smooth[ce[prev[c] as usize] as usize]);
                    cv[prev[c_in.unwrap_or(nl).min(nl - 1)] as usize]
                } else {
                    cv[next[corners[0] as usize] as usize]
                };
                (far, bnd, cand, first_ref)
            })
            .collect();
        let mut edge_offsets = Vec::with_capacity(nfan + 1);
        let mut cand_offsets = Vec::with_capacity(nfan + 1);
        let (mut edge_far, mut cand, mut first_ref) = (Vec::new(), Vec::new(), Vec::with_capacity(nfan));
        edge_offsets.push(0);
        cand_offsets.push(0);
        for (far, _, c, fr) in per {
            edge_far.extend(far);
            cand.extend(c);
            edge_offsets.push(edge_far.len() as u32);
            cand_offsets.push(cand.len() as u32);
            first_ref.push(fr);
        }
        Topology {
            nv,
            cv: cv.to_vec(),
            cpoly,
            face_offsets: face_offsets.to_vec(),
            fans,
            fan_offsets,
            fan_corners,
            c0,
            vertex,
            edge_offsets,
            edge_far,
            cand_offsets,
            cand,
            first_ref,
        }
    }

    /// A mesh dump's topology (its fans from [`mesh_fans`]).
    pub fn of_mesh(mesh: &crate::meshcache::Mesh) -> Topology {
        Topology::new(mesh.positions.len(), &mesh.corner_verts, &mesh.corner_edges, &mesh.face_offsets, mesh_fans(mesh))
    }

    pub fn fan_count(&self) -> usize {
        self.fans.count
    }
    pub fn corner_count(&self) -> usize {
        self.cv.len()
    }

    /// Faces' unit normals: their vector area (sum over corners of `p × p_next`) normalised.
    fn face_normals(&self, p: &[DVec3]) -> Vec<DVec3> {
        let (cv, next) = (&self.cv, &self.fans.next);
        (0..self.face_offsets.len() - 1)
            .into_par_iter()
            .map(|f| {
                let mut s = DVec3::ZERO;
                for c in range(&self.face_offsets, f) {
                    s += cross(p[cv[c] as usize], p[cv[next[c] as usize] as usize]);
                }
                unit(s)
            })
            .collect()
    }

    /// Per fan its `lnor` (`bend.lnor`) and the mean angle between it and the fan's edges (`bend.edge_angle`).
    fn shape(&self, p: &[DVec3]) -> (Vec<DVec3>, Vec<f64>) {
        let face_n = self.face_normals(p);
        let (cv, next, prev) = (&self.cv, &self.fans.next, &self.fans.prev);
        (0..self.fans.count)
            .into_par_iter()
            .map(|f| {
                let mut s = DVec3::ZERO;
                for &c in &self.fan_corners[range(&self.fan_offsets, f)] {
                    let c = c as usize;
                    let pc = p[cv[c] as usize];
                    let a = angle(p[cv[prev[c] as usize] as usize] - pc, p[cv[next[c] as usize] as usize] - pc);
                    s += face_n[self.cpoly[c] as usize] * a;
                }
                let ln = unit(s);
                let pv = p[self.vertex[f] as usize];
                let edges = &self.edge_far[range(&self.edge_offsets, f)];
                let mut sum = 0.0;
                for &w in edges {
                    sum += angle(p[w as usize] - pv, ln);
                }
                (ln, sum / edges.len().max(1) as f64)
            })
            .unzip()
    }

    /// `bend.fit`: alpha and beta per corner and each fan's frame, from the rest shape (`rest` per vertex, Blender's
    /// corner normals `rest_cn`) and the deformed `shapes` the reference edges are picked on; `prior`: the reference
    /// and other edge per fan of an earlier fit of this mesh (its fans' vertices the same), kept where within
    /// [`KEEP`] a shape of the best.
    pub fn fit(&self, rest: &[DVec3], rest_cn: &[DVec3], shapes: &[Shape], prior: Option<(&[u32], &[u32])>) -> Fit {
        let nfan = self.fans.count;
        let fan = &self.fans.fan;
        let (ln0, ra0) = self.shape(rest);
        let alpha: Vec<f64> = (0..self.cv.len())
            .into_par_iter()
            .map(|c| {
                let f = fan[c] as usize;
                let (a0, ra) = (angle(rest_cn[c], ln0[f]), ra0[f]);
                if a0 <= ra { a0 / maximum(ra, 1e-12) } else { -(TAU - a0) / (TAU - ra) }
            })
            .collect();
        // each candidate's beta of its fan's first corner
        let fan_of_cand: Vec<u32> = (0..nfan as u32)
            .flat_map(|f| std::iter::repeat_n(f, range(&self.cand_offsets, f as usize).len()))
            .collect();
        let beta_c: Vec<f64> = self
            .cand
            .par_iter()
            .zip(fan_of_cand.par_iter())
            .map(|(&(r_, o_), &f)| {
                let f = f as usize;
                let (r, o, span) = frame(rest, ln0[f], self.vertex[f], r_, o_);
                let first = rest_cn[self.c0[f] as usize];
                pymod(dot(o, first).atan2(dot(r, first)), TAU) / span
            })
            .collect();
        let mut err = vec![0.0f64; self.cand.len()];
        for s in shapes {
            let (ln, ra) = self.shape(s.positions);
            // the turn from lnor of each fan's first corner, the same for all of the fan's candidates
            let cs: Vec<(f64, f64)> = (0..nfan)
                .into_par_iter()
                .map(|f| {
                    let (sa, ca) = turn(ra[f], alpha[self.c0[f] as usize]).sin_cos();
                    (ca, sa)
                })
                .collect();
            err.par_iter_mut().zip(self.cand.par_iter()).zip(fan_of_cand.par_iter()).zip(beta_c.par_iter()).for_each(
                |(((e, &(r_, o_)), &f), &b)| {
                    let f = f as usize;
                    let c0 = self.c0[f] as usize;
                    let (r, o, span) = frame(s.positions, ln[f], self.vertex[f], r_, o_);
                    let n = custom_at(ln[f], cs[f].0, cs[f].1, r, o, span, b);
                    let a = angle(n, s.normals[c0]);
                    *e += if a.is_nan() { PI } else { a };
                },
            );
        }
        let keep = KEEP * shapes.len() as f64;
        let (reference, other): (Vec<u32>, Vec<u32>) = (0..nfan)
            .into_par_iter()
            .map(|f| {
                let cands = range(&self.cand_offsets, f);
                let best = err[cands.clone()].iter().fold(f64::INFINITY, |m, &e| if e < m { e } else { m });
                let key = |i: usize| {
                    let (r_, o_) = self.cand[i];
                    let held = prior.is_some_and(|(pr, po)| r_ == pr[f] && o_ == po[f] && err[i] <= best + keep);
                    (!held, (err[i] * 1e6).round_ties_even(), r_ != self.first_ref[f])
                };
                let mut pick = cands.start;
                let mut pk = key(pick);
                for i in cands.skip(1) {
                    let k = key(i);
                    if k.0 < pk.0 || (k.0 == pk.0 && (k.1 < pk.1 || (k.1 == pk.1 && k.2 < pk.2))) {
                        (pick, pk) = (i, k);
                    }
                }
                self.cand[pick]
            })
            .unzip();
        let fr: Vec<(DVec3, DVec3, f64)> =
            (0..nfan).into_par_iter().map(|f| frame(rest, ln0[f], self.vertex[f], reference[f], other[f])).collect();
        let beta: Vec<f64> = (0..self.cv.len())
            .into_par_iter()
            .map(|c| {
                let (r, o, span) = fr[fan[c] as usize];
                let n = rest_cn[c];
                pymod(dot(o, n).atan2(dot(r, n)), TAU) / span
            })
            .collect();
        Fit {
            vertex: self.vertex.clone(),
            reference,
            other,
            edge_offsets: self.edge_offsets.clone(),
            edge_far: self.edge_far.clone(),
            alpha,
            beta,
        }
    }

    /// The fit's normals rebuilt on shape `p` (positions per vertex), one per corner: what [`normals`] gives a
    /// corner's baked vertex, on Blender's own vertices.
    pub fn corner_normals(&self, fit: &Fit, p: &[DVec3]) -> Vec<DVec3> {
        let (ln, ra) = self.shape(p);
        let fr: Vec<(DVec3, DVec3, f64)> = (0..self.fans.count)
            .into_par_iter()
            .map(|f| frame(p, ln[f], self.vertex[f], fit.reference[f], fit.other[f]))
            .collect();
        (0..self.cv.len())
            .into_par_iter()
            .map(|c| {
                let f = self.fans.fan[c] as usize;
                let (r, o, span) = fr[f];
                custom(ln[f], ra[f], r, o, span, fit.alpha[c], fit.beta[c])
            })
            .collect()
    }
}

// ======================================================================================================= the rebuild

/// The bake's bend arrays of a mesh (`bake_lit`'s MESH `bend`, `bend.normals`' `b`): per vertex `fan`, `alpha`,
/// `beta`; per fan `center`, `reference`, `other` (vertices), its corners (face, previous vertex, next vertex) and
/// edges (far vertices) as offsets and items; per face its triangles.
#[derive(Debug, Clone, Copy)]
pub struct Tables<'a> {
    pub fan: &'a [u32],
    pub alpha: &'a [f64],
    pub beta: &'a [f64],
    pub center: &'a [u32],
    pub reference: &'a [u32],
    pub other: &'a [u32],
    pub corner_offsets: &'a [u32],
    pub corners: &'a [[u32; 3]],
    pub edge_offsets: &'a [u32],
    pub edges: &'a [u32],
    pub face_offsets: &'a [u32],
    pub faces: &'a [u32],
}

/// `bend.normals`: the normal of each vertex of a mesh at `p` with triangles `tris`, from its bend arrays.
pub fn normals(p: &[DVec3], tris: &[[u32; 3]], b: &Tables) -> Vec<DVec3> {
    let nfan = b.center.len();
    let face_n: Vec<DVec3> = (0..b.face_offsets.len() - 1)
        .into_par_iter()
        .map(|f| {
            let mut s = DVec3::ZERO;
            for &t in &b.faces[range(b.face_offsets, f)] {
                let [a, bb, c] = tris[t as usize];
                let p0 = p[a as usize];
                s += cross(p[bb as usize] - p0, p[c as usize] - p0);
            }
            unit(s)
        })
        .collect();
    let fr: Vec<(DVec3, f64, DVec3, DVec3, f64)> = (0..nfan)
        .into_par_iter()
        .map(|f| {
            let pc = p[b.center[f] as usize];
            let mut s = DVec3::ZERO;
            for &[face, pv, nx] in &b.corners[range(b.corner_offsets, f)] {
                let a = angle(p[pv as usize] - pc, p[nx as usize] - pc);
                s += face_n[face as usize] * a;
            }
            let ln = unit(s);
            let edges = &b.edges[range(b.edge_offsets, f)];
            let mut sum = 0.0;
            for &w in edges {
                sum += angle(p[w as usize] - pc, ln);
            }
            let ra = sum / edges.len().max(1) as f64;
            let (r, o, span) = frame(p, ln, b.center[f], b.reference[f], b.other[f]);
            (ln, ra, r, o, span)
        })
        .collect();
    (0..b.fan.len())
        .into_par_iter()
        .map(|v| {
            let (ln, ra, r, o, span) = fr[b.fan[v] as usize];
            custom(ln, ra, r, o, span, b.alpha[v], b.beta[v])
        })
        .collect()
}

#[cfg(feature = "skin")]
mod build;
#[cfg(feature = "skin")]
pub use build::*;
