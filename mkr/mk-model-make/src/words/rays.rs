//! What a ray meets first among triangles.
//!
//! `t, i, u, v = first_hits(origin, rays, verts, tris)`: for every unit ray from `origin` how far it goes (inf: it meets
//! nothing), the triangle (-1) and where on it: v0 + u (v1 - v0) + v (v2 - v0).
//! `f = front(verts, tris)`, `i, bary = f.at(x, z)`: seen from the front (along +y), the triangle over every (x, z) that lies
//! foremost (-1: none) and the weights of its corners there.
//! `z, i = highest_under(xy, verts, tris, z_max)`: over every (x, y) the highest place of the triangles below `z_max` (-inf:
//! none) and the triangle there (-1).

use super::*;
use rayon::prelude::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

pub const WORDS: &[Word] = &[("first_hits", first_hits), ("front", front), ("highest_under", highest_under)];

pub const KIND: &str = "front";
pub const MEMBERS: &[&str] = &["at"];

/// From this many pairs on, on all cores.
const MANY: usize = 40_000;

fn first_hits(c: &Call) -> Res<Value> {
    c.only(&["origin", "rays", "verts", "tris"])?;
    let (origin, rays, verts) = (point(c, 0, "origin")?, points(c, 1, "rays")?, points(c, 2, "verts")?);
    let tris = triangles(c, 3, "tris", verts.len())?;
    struct Tri {
        rel: DVec3,
        e1: DVec3,
        e2: DVec3,
        q: DVec3,
        t: f64,
    }
    let tris: Vec<Tri> = tris
        .iter()
        .map(|t| {
            let [v0, v1, v2] = t.map(|v| verts[v as usize]);
            let (rel, e1, e2) = (origin - v0, v1 - v0, v2 - v0);
            let q = rel.cross(e1);
            Tri { rel, e1, e2, q, t: e2.dot(q) }
        })
        .collect();
    let on = |d: DVec3, k: &Tri| {
        let p = d.cross(k.e2);
        let det = k.e1.dot(p);
        let ok = det.abs() > 1e-14;
        let inv = if ok { 1.0 / det } else { 0.0 };
        (ok, k.rel.dot(p) * inv, d.dot(k.q) * inv, k.t * inv)
    };
    let cast = |d: &DVec3| {
        let (mut best, mut at) = (f64::INFINITY, 0);
        for (i, k) in tris.iter().enumerate() {
            let (ok, u, v, t) = on(*d, k);
            if ok && t < best && t > 1e-9 && u >= -1e-9 && v >= -1e-9 && u + v <= 1.0 + 1e-9 {
                (best, at) = (t, i);
            }
        }
        let (_, u, v, _) = tris.get(at).map_or((false, 0.0, 0.0, 0.0), |k| on(*d, k));
        (best, if best.is_finite() { at as i64 } else { -1 }, u, v)
    };
    let hits: Vec<_> = if rays.len() * tris.len() > MANY { rays.par_iter().map(cast).collect() } else { rays.iter().map(cast).collect() };
    Ok(Value::tuple(vec![
        of_floats(hits.iter().map(|h| h.0).collect()),
        of_ints(hits.iter().map(|h| h.1).collect()),
        of_floats(hits.iter().map(|h| h.2).collect()),
        of_floats(hits.iter().map(|h| h.3).collect()),
    ]))
}

/// A triangle seen from the front, or from above: its corners' (x, z) and y, or (x, y) and z, and the rectangle round it.
struct Flat {
    at: [[f64; 2]; 3],
    deep: [f64; 3],
    lo: [f64; 2],
    hi: [f64; 2],
}

/// Squares over the triangles, each with those that reach into it, in their order.
struct Grid {
    lo: [f64; 2],
    per: [f64; 2],
    n: usize,
    start: Vec<u32>,
    of: Vec<u32>,
}

impl Grid {
    fn new(tris: &[Flat]) -> Grid {
        let n = (tris.len() as f64).sqrt().ceil().clamp(1.0, 96.0) as usize;
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for t in tris {
            for a in 0..2 {
                lo[a] = lo[a].min(t.lo[a]);
                hi[a] = hi[a].max(t.hi[a]);
            }
        }
        let per = [0, 1].map(|a| if hi[a] > lo[a] { n as f64 / (hi[a] - lo[a]) } else { 0.0 });
        let mut g = Grid { lo, per, n, start: vec![0; n * n + 1], of: Vec::new() };
        let cells = |g: &Grid, t: &Flat| {
            let (a, b, n) = (g.cell(t.lo), g.cell(t.hi), g.n);
            (a[1]..=b[1]).flat_map(move |z| (a[0]..=b[0]).map(move |x| z * n + x))
        };
        for t in tris {
            for c in cells(&g, t) {
                g.start[c + 1] += 1;
            }
        }
        for i in 0..n * n {
            g.start[i + 1] += g.start[i];
        }
        let mut next = g.start.clone();
        g.of = vec![0; g.start[n * n] as usize];
        for (i, t) in tris.iter().enumerate() {
            for c in cells(&g, t) {
                g.of[next[c] as usize] = i as u32;
                next[c] += 1;
            }
        }
        g
    }

    fn cell(&self, p: [f64; 2]) -> [usize; 2] {
        [0, 1].map(|a| (((p[a] - self.lo[a]) * self.per[a]) as usize).min(self.n - 1))
    }

    fn over(&self, p: [f64; 2]) -> &[u32] {
        let [x, z] = self.cell(p);
        let c = z * self.n + x;
        &self.of[self.start[c] as usize..self.start[c + 1] as usize]
    }
}

/// Triangles seen from the front.
struct Front {
    tris: Vec<Flat>,
    grid: Option<Grid>,
}

fn front(c: &Call) -> Res<Value> {
    static NEXT: AtomicU64 = AtomicU64::new(1 << 42);
    c.only(&["verts", "tris"])?;
    let verts = points(c, 0, "verts")?;
    let flat = |t: &[u32; 3]| {
        let p = t.map(|v| verts[v as usize]);
        let at = p.map(|p| [p.x, p.z]);
        let of = |f: fn(f64, f64) -> f64| [0, 1].map(|a| f(f(at[0][a], at[1][a]), at[2][a]));
        Flat { at, deep: p.map(|p| p.y), lo: of(f64::min), hi: of(f64::max) }
    };
    let tris: Vec<Flat> = triangles(c, 1, "tris", verts.len())?.iter().map(flat).collect();
    let grid = (!tris.is_empty()).then(|| Grid::new(&tris));
    Ok(Handle::new(KIND, NEXT.fetch_add(1, Ordering::Relaxed), Arc::new(Front { tris, grid })).into())
}

pub fn method(of: &Handle, name: &str, c: &Call) -> Res<Option<Value>> {
    if name != "at" {
        return Ok(None);
    }
    c.only(&["x", "z"])?;
    let f = of.of::<Front>().ok_or_else(|| wrong("a front is needed"))?;
    let (x, z) = (floats(c, 0, "x")?, floats(c, 1, "z")?);
    if x.len() != z.len() {
        return Err(value_error("x and z are of different lengths"));
    }
    let (mut of, mut bary) = (vec![-1; x.len()], vec![[0.0; 3]; x.len()]);
    for i in 0..x.len() {
        let p = [x[i], z[i]];
        let mut front = f64::INFINITY;
        for &k in f.grid.iter().flat_map(|g| g.over(p)) {
            let t = &f.tris[k as usize];
            if !(p[0] >= t.lo[0] && p[0] <= t.hi[0] && p[1] >= t.lo[1] && p[1] <= t.hi[1]) {
                continue;
            }
            let [a, b, c] = t.at;
            let d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
            if d.abs() <= 1e-18 {
                continue;
            }
            let w0 = ((b[1] - c[1]) * (p[0] - c[0]) + (c[0] - b[0]) * (p[1] - c[1])) / d;
            let w1 = ((c[1] - a[1]) * (p[0] - c[0]) + (a[0] - c[0]) * (p[1] - c[1])) / d;
            let w2 = 1.0 - w0 - w1;
            let y = w0 * t.deep[0] + w1 * t.deep[1] + w2 * t.deep[2];
            if w0 >= -1e-9 && w1 >= -1e-9 && w2 >= -1e-9 && y < front {
                front = y;
                of[i] = k as i64;
                bary[i] = [w0, w1, w2];
            }
        }
    }
    Ok(Some(Value::tuple(vec![of_ints(of), of_rows(bary)])))
}

fn highest_under(c: &Call) -> Res<Value> {
    c.only(&["xy", "verts", "tris", "z_max"])?;
    let (xy, verts) = (rows::<2>(c, 0, "xy")?, points(c, 1, "verts")?);
    let top = c.need(3, "z_max")?.need_number("z_max")?;
    let flat = |t: &[u32; 3]| {
        let p = t.map(|v| verts[v as usize]);
        let at = p.map(|p| [p.x, p.y]);
        let (lo, hi) = (p[0].min(p[1]).min(p[2]), p[0].max(p[1]).max(p[2]));
        // a point a hair outside still counts
        let more = 1e-8 * (hi - lo) + 1e-12;
        Flat { at, deep: p.map(|p| p.z), lo: [lo.x - more.x, lo.y - more.y], hi: [hi.x + more.x, hi.y + more.y] }
    };
    let tris: Vec<Flat> = triangles(c, 2, "tris", verts.len())?.iter().map(flat).collect();
    let grid = Grid::new(&tris);
    let over = |p: &[f64; 2]| {
        let (mut best, mut at) = (f64::NEG_INFINITY, -1);
        for &k in grid.over(*p) {
            let t = &tris[k as usize];
            if !(p[0] >= t.lo[0] && p[0] <= t.hi[0] && p[1] >= t.lo[1] && p[1] <= t.hi[1]) {
                continue;
            }
            let [a, b, c] = t.at;
            let d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
            if d.abs() <= 1e-14 {
                continue;
            }
            let w0 = ((b[1] - c[1]) * (p[0] - c[0]) + (c[0] - b[0]) * (p[1] - c[1])) / d;
            let w1 = ((c[1] - a[1]) * (p[0] - c[0]) + (a[0] - c[0]) * (p[1] - c[1])) / d;
            let w2 = 1.0 - w0 - w1;
            let z = w0 * t.deep[0] + w1 * t.deep[1] + w2 * t.deep[2];
            if w0 >= -1e-9 && w1 >= -1e-9 && w2 >= -1e-9 && z < top && z > best {
                (best, at) = (z, k as i64);
            }
        }
        (best, at)
    };
    let (z, at) = xy.par_iter().with_min_len(256).map(over).unzip();
    Ok(Value::tuple(vec![of_floats(z), of_ints(at)]))
}
