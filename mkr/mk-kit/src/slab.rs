//! Outlines and plates (the Python's `props/electric_guitar_geo.py`): splines through control points, polygon queries, a
//! Delaunay fill and the closed plate with rolled edges that a guitar's body, a paper's cut-out and a card are made of.
//!
//! A plate with a concave, many-cornered outline cannot be filled as a fan or as shrunken rings, so its faces are
//! triangulated; one triangulation serves front and back. Plates lie in the x-z plane: the front faces -y, the thickness
//! runs along +y. Topology is grade A against the Python, positions grade B.

use glam::{DVec2, DVec3};
use mk_base::np;
use mk_base::rng::Rng;
use mk_geo::Mesh;
use mk_geo::shell::{mitre_offsets, polygon_area};
use std::f64::consts::FRAC_PI_2;

mod delaunay;
pub use delaunay::delaunay;

const EPS: f64 = 1e-12;

/// The closed polygon counter-clockwise.
pub fn ccw(p: &[DVec2]) -> Vec<DVec2> {
    let mut p = p.to_vec();
    if polygon_area(&p) <= 0.0 {
        p.reverse();
    }
    p
}

// =====================================================================================================================
// curves
// =====================================================================================================================
/// Centripetal Catmull-Rom between `p[1]` and `p[2]` at `t` in 0..1 (Barry-Goldman).
fn catmull_rom(p: [DVec2; 4], t: f64) -> DVec2 {
    let gap = |a: DVec2, b: DVec2| (b - a).length().max(EPS).sqrt();
    let t1 = gap(p[0], p[1]);
    let t2 = t1 + gap(p[1], p[2]);
    let t3 = t2 + gap(p[2], p[3]);
    let u = t1 + (t2 - t1) * t;
    let a1 = (t1 - u) / t1 * p[0] + u / t1 * p[1];
    let a2 = (t2 - u) / (t2 - t1) * p[1] + (u - t1) / (t2 - t1) * p[2];
    let a3 = (t3 - u) / (t3 - t2) * p[2] + (u - t2) / (t3 - t2) * p[3];
    let b1 = (t2 - u) / t2 * a1 + u / t2 * a2;
    let b2 = (t3 - u) / (t3 - t1) * a2 + (u - t1) / (t3 - t1) * a3;
    (t2 - u) / (t2 - t1) * b1 + (u - t1) / (t2 - t1) * b2
}

/// Dense points of the Catmull-Rom curve through `q`: closed (the last point is not repeated), or open with reflected end
/// points (both ends included).
fn curve(q: &[DVec2], closed: bool) -> Vec<DVec2> {
    const PER: usize = 24;
    let n = q.len();
    let at = |i: isize| -> DVec2 {
        if closed {
            q[i.rem_euclid(n as isize) as usize]
        } else if i < 0 {
            2.0 * q[0] - q[1]
        } else if i as usize >= n {
            2.0 * q[n - 1] - q[n - 2]
        } else {
            q[i as usize]
        }
    };
    let segments = if closed { n } else { n - 1 } as isize;
    let mut out = Vec::with_capacity(segments as usize * PER + 1);
    for i in 0..segments {
        let p = [at(i - 1), at(i), at(i + 1), at(i + 2)];
        out.extend((0..PER).map(|k| catmull_rom(p, k as f64 / PER as f64)));
    }
    if !closed {
        out.push(q[n - 1]);
    }
    out
}

/// How far along the polyline each of its points is (closed: and, last, its whole length).
pub fn lengths(p: &[DVec2], closed: bool) -> Vec<f64> {
    let mut s = Vec::with_capacity(p.len() + 1);
    let mut at = 0.0;
    s.push(0.0);
    let ends = p[1..].iter().chain(closed.then_some(&p[0]));
    for (a, b) in p.iter().zip(ends) {
        at += (*b - *a).length();
        s.push(at);
    }
    s
}

/// The polyline (`s` its [`lengths`]) at each of the rising lengths `at`; past its last point it goes on to the first.
pub fn along(p: &[DVec2], s: &[f64], at: impl Iterator<Item = f64>) -> Vec<DVec2> {
    let last = s.len() - 1;
    let point = |i: usize| p[if i == p.len() { 0 } else { i }];
    let mut j = 0;
    at.map(|q| {
        while j < last && s[j + 1] <= q {
            j += 1;
        }
        if j == last || s[j] == q {
            return point(j);
        }
        let (a, b) = (point(j), point(j + 1));
        (b - a) / (s[j + 1] - s[j]) * (q - s[j]) + a
    })
    .collect()
}

/// Points about every `step` along the closed polygon from its first point, `least` of them or more.
pub fn resample_closed(p: &[DVec2], step: f64, least: usize) -> Vec<DVec2> {
    let s = lengths(p, true);
    let whole = s[p.len()];
    let n = (np::rint(whole / step) as usize).max(least);
    along(p, &s, np::linspace(0.0, whole, n + 1).into_iter().take(n))
}

/// A closed smooth curve through the control `points`, sampled about every `spacing` metres (a closed polygon without the
/// first point repeated). `corners` are the points where the curve turns sharply: it is cut there into pieces that each
/// end at the corner, so the corners themselves are samples.
pub fn spline(points: &[DVec2], corners: &[usize], spacing: f64) -> Vec<DVec2> {
    let n = points.len();
    let mut corners: Vec<usize> = corners.iter().map(|c| c % n).collect();
    corners.sort_unstable();
    corners.dedup();
    if corners.is_empty() {
        return resample_closed(&curve(points, true), spacing, 2);
    }
    let mut out = Vec::new();
    let ends = corners[1..].iter().copied().chain([corners[0] + n]);
    for (&a, b) in corners.iter().zip(ends) {
        let piece: Vec<DVec2> = (a..=b).map(|i| points[i % n]).collect();
        let dense = curve(&piece, false);
        let s = lengths(&dense, false);
        let whole = s[s.len() - 1];
        let k = (np::rint(whole / spacing) as usize).max(2);
        out.extend(along(&dense, &s, np::linspace(0.0, whole, k + 1).into_iter().take(k)));
    }
    out
}

// =====================================================================================================================
// polygon queries
// =====================================================================================================================
/// The edges of the closed polygon, (from, to).
#[inline]
pub fn edges(p: &[DVec2]) -> impl Iterator<Item = (DVec2, DVec2)> + Clone + '_ {
    p.iter().copied().zip(p[1..].iter().copied().chain([p[0]]))
}

/// Is `q` inside the closed polygon (even-odd).
pub fn inside(q: DVec2, p: &[DVec2]) -> bool {
    edges(p).filter(|&(a, b)| crosses(q, a, b)).count() % 2 == 1
}

/// Distance from `q` to the closed polygon's edges.
pub fn distance(q: DVec2, p: &[DVec2]) -> f64 {
    edges(p).map(|(a, b)| square_to(q, a, b)).fold(f64::INFINITY, f64::min).sqrt()
}

/// A closed polygon's edges sorted by the rows they cross, for many questions about one polygon: [`inside`] and
/// [`distance`] of a point look at the edges near its row alone, with the same answer to the bit.
pub struct Rows<'a> {
    p: &'a [DVec2],
    from: f64,
    height: f64,
    /// Row k's edges (each by its first point) are `edges[starts[k]..starts[k + 1]]`.
    starts: Vec<u32>,
    edges: Vec<u32>,
}

impl<'a> Rows<'a> {
    pub fn new(p: &'a [DVec2]) -> Rows<'a> {
        let (lo, hi) = p.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), q| (lo.min(q.y), hi.max(q.y)));
        let count = (p.len() / 4).clamp(1, 512);
        let height = ((hi - lo) / count as f64).max(f64::MIN_POSITIVE);
        let mut r = Rows { p, from: lo, height, starts: vec![0; count + 1], edges: Vec::new() };
        let spans: Vec<(usize, usize)> = edges(p).map(|(a, b)| (r.row(a.y.min(b.y)), r.row(a.y.max(b.y)))).collect();
        for &(a, b) in &spans {
            (a..=b).for_each(|k| r.starts[k + 1] += 1);
        }
        for k in 0..count {
            r.starts[k + 1] += r.starts[k];
        }
        r.edges = vec![0; r.starts[count] as usize];
        let mut at = r.starts.clone();
        for (e, &(a, b)) in spans.iter().enumerate() {
            for k in a..=b {
                r.edges[at[k] as usize] = e as u32;
                at[k] += 1;
            }
        }
        r
    }

    /// The row `y` is in; the first or the last for one outside.
    fn row(&self, y: f64) -> usize {
        (((y - self.from) / self.height) as usize).min(self.starts.len() - 2)
    }

    fn crossing(&self, k: usize) -> impl Iterator<Item = (DVec2, DVec2)> + '_ {
        let n = self.p.len();
        self.edges[self.starts[k] as usize..self.starts[k + 1] as usize].iter().map(move |&e| {
            let e = e as usize;
            (self.p[e], self.p[if e + 1 == n { 0 } else { e + 1 }])
        })
    }

    /// [`inside`]
    pub fn inside(&self, q: DVec2) -> bool {
        self.crossing(self.row(q.y)).filter(|&(a, b)| crosses(q, a, b)).count() % 2 == 1
    }

    /// Whether [`distance`] is `margin` or more.
    pub fn clear(&self, q: DVec2, margin: f64) -> bool {
        let reach = margin * (1.0 + 1e-6) + 1e-12;
        (self.row(q.y - reach)..=self.row(q.y + reach)).all(|k| {
            self.crossing(k).all(|(a, b)| {
                a.x.max(b.x) < q.x - reach || a.x.min(b.x) > q.x + reach || square_to(q, a, b).sqrt() >= margin
            })
        })
    }
}

/// Whether the ray from `q` toward +x crosses the edge.
#[inline]
fn crosses(q: DVec2, a: DVec2, b: DVec2) -> bool {
    (a.y > q.y) != (b.y > q.y) && q.x < a.x + (q.y - a.y) * (b.x - a.x) / (b.y - a.y)
}

/// The square of the distance from `q` to the edge.
#[inline]
fn square_to(q: DVec2, a: DVec2, b: DVec2) -> f64 {
    let ab = b - a;
    let t = ((q - a).dot(ab) / ab.length_squared().max(EPS)).clamp(0.0, 1.0);
    (q - (a + t * ab)).length_squared()
}

/// Outward unit normals of the edges of a counter-clockwise closed polygon: edge i runs from point i to the next.
pub fn edge_normals(p: &[DVec2]) -> Vec<DVec2> {
    edges(p)
        .map(|(a, b)| {
            let n = DVec2::new(b.y - a.y, a.x - b.x);
            n / n.length().max(EPS)
        })
        .collect()
}

/// The polygon, counter-clockwise, moved `d` inward (negative: outward) along the mitre of every corner.
pub fn inset(p: &[DVec2], d: f64) -> Vec<DVec2> {
    let mut p = ccw(p);
    let m = mitre_offsets(&p);
    p.iter_mut().zip(m).for_each(|(p, m)| *p += d * m);
    p
}

// =====================================================================================================================
// filling
// =====================================================================================================================
/// A triangular lattice of points inside the polygon, at least `margin` from its edges (a hair of jitter, the same every
/// time, keeps four points from lying on one circle).
pub fn lattice(p: &[DVec2], spacing: f64, margin: f64) -> Vec<DVec2> {
    let (lo, hi) = p.iter().fold((DVec2::INFINITY, DVec2::NEG_INFINITY), |(lo, hi), &q| (lo.min(q), hi.max(q)));
    let h = spacing * 3f64.sqrt() / 2.0;
    let near = Rows::new(p);
    let mut rng = Rng::new(7);
    let mut out = Vec::new();
    let rows = [0.0, 0.5 * spacing].map(|shift| np::arange(lo.x + shift, hi.x + spacing, spacing));
    for (k, y) in np::arange(lo.y, hi.y + h, h).into_iter().enumerate() {
        for &x in &rows[k % 2] {
            let q = DVec2::new(
                x + (rng.random() - 0.5) * spacing * 1e-3,
                y + (rng.random() - 0.5) * spacing * 1e-3,
            );
            if near.inside(q) && near.clear(q, margin) {
                out.push(q);
            }
        }
    }
    out
}

pub(crate) fn centre(v: &[DVec2], t: &[u32; 3]) -> DVec2 {
    (v[t[0] as usize] + v[t[1] as usize] + v[t[2] as usize]) / 3.0
}

/// Triangles filling the closed counter-clockwise polygon: the first points are the ring itself (every ring edge is a
/// triangle edge), the others a lattice of `spacing` inside it, `margin * spacing` clear of the ring (0.7 is usual). The
/// triangles are counter-clockwise.
pub fn fill(ring: &[DVec2], spacing: f64, margin: f64) -> (Vec<DVec2>, Vec<[u32; 3]>) {
    let mut v = ring.to_vec();
    v.extend(lattice(ring, spacing, margin * spacing));
    let mut t = delaunay(&v, EPS);
    let near = Rows::new(ring);
    t.retain(|t| near.inside(centre(&v, t)));
    (v, t)
}

// =====================================================================================================================
// plates
// =====================================================================================================================
/// (how far inward, how far down) of a quarter round of radius `r` in `n` steps from the flat face to the wall.
pub fn fillet_profile(r: f64, n: usize) -> Vec<(f64, f64)> {
    np::linspace(FRAC_PI_2, 0.0, n + 1).into_iter().map(|a| (r * (1.0 - a.cos()), r * (1.0 - a.sin()))).collect()
}

/// What [`slab`] takes beside the outline and its two faces.
#[derive(Clone, Copy, Debug)]
pub struct SlabOpts<'a> {
    /// Radius of the rolled front and back edges.
    pub r: f64,
    /// Segments of a rolled edge (1: a chamfer).
    pub n: usize,
    /// Quad rows on the straight wall between them.
    pub wall: usize,
    /// The lattice of the faces' fill.
    pub spacing: f64,
    /// The front face and its rolled edge.
    pub mat: u16,
    /// The wall, a material for each row from the front (plies), or one for all; empty: `mat`.
    pub mat_wall: &'a [u16],
    /// The back face and its rolled edge; without it `mat`.
    pub mat_back: Option<u16>,
}

impl Default for SlabOpts<'_> {
    fn default() -> Self {
        SlabOpts { r: 0.004, n: 4, wall: 1, spacing: 0.009, mat: 0, mat_wall: &[], mat_back: None }
    }
}

/// A closed plate in the x-z plane: `outline` its polygon (x, z) at the wall, `top(x, z)` and `bottom(x, z)` the y of its
/// front (-y) and back (+y) faces, contours and all. The faces are triangles ([`fill`]), the rim quads.
pub fn slab(outline: &[DVec2], top: impl Fn(f64, f64) -> f64, bottom: impl Fn(f64, f64) -> f64, o: SlabOpts) -> Mesh {
    let w = ccw(outline);
    let m = w.len();
    let mitre = mitre_offsets(&w);
    let back = o.mat_back.unwrap_or(o.mat);
    let wall = |row: usize| match o.mat_wall {
        [] => o.mat,
        [one] => *one,
        each => each[row],
    };
    let round = fillet_profile(o.r, o.n);
    let inner: Vec<DVec2> = w.iter().zip(&mitre).map(|(&p, &q)| p + o.r * q).collect();
    let (v2, t2) = fill(&inner, o.spacing, 0.7);
    let ni = v2.len() - m;
    let rows = 2 * o.n + o.wall + 1;
    let mut v = Vec::with_capacity(rows * m + 2 * ni);
    for &(d, h) in &round {
        v.extend(w.iter().zip(&mitre).map(|(&p, &q)| {
            let p = p + d * q;
            DVec3::new(p.x, top(p.x, p.y) + h, p.y)
        }));
    }
    for k in 1..o.wall {
        let t = k as f64 / o.wall as f64;
        v.extend(w.iter().map(|p| {
            DVec3::new(p.x, (1.0 - t) * (top(p.x, p.y) + o.r) + t * (bottom(p.x, p.y) - o.r), p.y)
        }));
    }
    for &(d, h) in round.iter().rev() {
        v.extend(w.iter().zip(&mitre).map(|(&p, &q)| {
            let p = p + d * q;
            DVec3::new(p.x, bottom(p.x, p.y) - h, p.y)
        }));
    }
    let (mut q, mut qm) = (Vec::with_capacity((rows - 1) * m), Vec::with_capacity((rows - 1) * m));
    rim_quads(0, rows, m, &mut q);
    for k in 0..rows - 1 {
        let mat = if k < o.n { o.mat } else if k < o.n + o.wall { wall(k - o.n) } else { back };
        qm.resize(qm.len() + m, mat);
    }
    let base = (rows * m) as u32;
    v.extend(v2[m..].iter().map(|p| DVec3::new(p.x, top(p.x, p.y), p.y)));
    v.extend(v2[m..].iter().map(|p| DVec3::new(p.x, bottom(p.x, p.y), p.y)));
    let mut t = Vec::with_capacity(2 * t2.len());
    let id = |k: u32, ring: usize, inside: u32| if (k as usize) < m { (ring * m) as u32 + k } else { inside + k - m as u32 };
    t.extend(t2.iter().map(|f| facing(&v, f.map(|k| id(k, 0, base)), -1.0)));
    t.extend(t2.iter().map(|f| facing(&v, f.map(|k| id(k, rows - 1, base + ni as u32)), 1.0)));
    let mut tm = vec![o.mat; t2.len()];
    tm.resize(t.len(), back);
    outward(Mesh { v, q, t, qm, tm, uv: None, creases: Vec::new() })
}

/// The quads between `rows` rings of `m` points, the first point `off`.
pub(crate) fn rim_quads(off: u32, rows: usize, m: usize, out: &mut Vec<[u32; 4]>) {
    for k in 0..rows - 1 {
        let a = off + (k * m) as u32;
        let b = a + m as u32;
        out.extend((0..m as u32).map(|j| {
            let j2 = if j + 1 == m as u32 { 0 } else { j + 1 };
            [a + j, b + j, b + j2, a + j2]
        }));
    }
}

/// The triangle turned so that its normal points toward `y`.
pub(crate) fn facing(v: &[DVec3], t: [u32; 3], y: f64) -> [u32; 3] {
    let [a, b, c] = t.map(|k| v[k as usize]);
    if (b - a).cross(c - a).y * y < 0.0 { [t[2], t[1], t[0]] } else { t }
}

/// The mesh with its faces outward.
pub fn outward(m: Mesh) -> Mesh {
    if m.volume() > 0.0 { m } else { m.flip() }
}
