//! A BVH over a mesh's polygons: what `mathutils.bvhtree.BVHTree.FromPolygons(vertices, polygons)` answers to
//! `find_nearest(point, distance)` and `ray_cast(origin, direction, distance)` (from its numbers,
//! tests/blender/skin_cases.py, `bvh_*.json`).
//!
//! As Blender: the vertices are held as 32-bit floats; a polygon of more than three corners is cut into triangles
//! (`FILL` below); a hit is the closest point of any triangle (`find_nearest`) or the first crossing along the ray
//! from either side (`ray_cast`, the direction normalised; the distance counted along it), strictly within the
//! limit; the index is the POLYGON's; the normal is the polygon's (`NORMAL` below). Where several triangles are
//! equally near, ours returns the lowest polygon index (`TIES` below).
//!
//! Built in parallel-free O(n log n): median splits on the longest axis of the triangles' centres, 4 triangles a
//! leaf.

use anyhow::{Result, ensure};

use crate::math::DVec3;

const LEAF: usize = 4;

#[derive(Debug, Clone, Copy)]
struct Node {
    lo: DVec3,
    hi: DVec3,
    /// A leaf: `count > 0`, its triangles `first .. first + count`; an inner node: its children `first`, `first + 1`.
    first: u32,
    count: u32,
}

/// What a query finds (Blender's `(location, normal, index, distance)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub location: DVec3,
    pub normal: DVec3,
    /// The polygon's index.
    pub index: usize,
    pub distance: f64,
}

/// The tree.
pub struct Bvh {
    /// In tree order.
    tris: Vec<[DVec3; 3]>,
    tri_poly: Vec<u32>,
    poly_normal: Vec<DVec3>,
    nodes: Vec<Node>,
}

fn f32v(p: DVec3) -> DVec3 {
    DVec3::new(p.x as f32 as f64, p.y as f32 as f64, p.z as f32 as f64)
}

impl Bvh {
    /// `BVHTree.FromPolygons(vertices, polygons)`: polygon f's corners are `corner_verts[face_offsets[f] ..
    /// face_offsets[f + 1]]`.
    pub fn from_polygons(vertices: &[DVec3], face_offsets: &[u32], corner_verts: &[u32]) -> Result<Bvh> {
        let v: Vec<DVec3> = vertices.iter().map(|&p| f32v(p)).collect();
        ensure!(corner_verts.iter().all(|&c| (c as usize) < v.len()), "a polygon's vertex out of range");
        let nf = face_offsets.len().saturating_sub(1);
        let mut tris = Vec::with_capacity(corner_verts.len());
        let mut tri_poly = Vec::with_capacity(corner_verts.len());
        let mut poly_normal = Vec::with_capacity(nf);
        let mut scratch = Vec::new();
        for f in 0..nf {
            let c = &corner_verts[face_offsets[f] as usize..face_offsets[f + 1] as usize];
            ensure!(c.len() >= 3, "polygon {f} has {} corners", c.len());
            // NORMAL: Newell's sum over the corners
            let mut n = DVec3::ZERO;
            for i in 0..c.len() {
                let (a, b) = (v[c[i] as usize], v[c[(i + 1) % c.len()] as usize]);
                n += DVec3::new((a.y - b.y) * (a.z + b.z), (a.z - b.z) * (a.x + b.x), (a.x - b.x) * (a.y + b.y));
            }
            let n = n.normalize_or_zero();
            poly_normal.push(n);
            let p: Vec<DVec3> = c.iter().map(|&i| v[i as usize]).collect();
            fill(&p, n, &mut scratch, |t| {
                tris.push(t);
                tri_poly.push(f as u32);
            });
        }
        Ok(Bvh::build(tris, tri_poly, poly_normal))
    }

    /// `BVHTree.FromPolygons(vertices, triangles, all_triangles=True)`.
    pub fn from_triangles(vertices: &[DVec3], triangles: &[[u32; 3]]) -> Result<Bvh> {
        let v: Vec<DVec3> = vertices.iter().map(|&p| f32v(p)).collect();
        ensure!(triangles.iter().flatten().all(|&c| (c as usize) < v.len()), "a triangle's vertex out of range");
        let tris: Vec<[DVec3; 3]> = triangles.iter().map(|t| [v[t[0] as usize], v[t[1] as usize], v[t[2] as usize]]).collect();
        let poly_normal = tris.iter().map(|t| (t[1] - t[0]).cross(t[2] - t[0]).normalize_or_zero()).collect();
        Ok(Bvh::build(tris, (0..triangles.len() as u32).collect(), poly_normal))
    }

    fn build(tris: Vec<[DVec3; 3]>, tri_poly: Vec<u32>, poly_normal: Vec<DVec3>) -> Bvh {
        let n = tris.len();
        let mut order: Vec<u32> = (0..n as u32).collect();
        let centre: Vec<DVec3> = tris.iter().map(|t| (t[0] + t[1] + t[2]) / 3.0).collect();
        let mut nodes = Vec::with_capacity(2 * n / LEAF + 2);
        nodes.push(Node { lo: DVec3::ZERO, hi: DVec3::ZERO, first: 0, count: 0 });
        // (node, start, end)
        let mut stack = vec![(0usize, 0usize, n)];
        while let Some((node, s, e)) = stack.pop() {
            let (mut lo, mut hi) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
            let (mut clo, mut chi) = (lo, hi);
            for &t in &order[s..e] {
                for p in &tris[t as usize] {
                    lo = lo.min(*p);
                    hi = hi.max(*p);
                }
                clo = clo.min(centre[t as usize]);
                chi = chi.max(centre[t as usize]);
            }
            // a margin: the 32-bit ray test may count a grazing hit that the box's own bounds would not
            let pad = (hi - lo) * 1e-6 + lo.abs().max(hi.abs()) * 1e-6 + DVec3::splat(1e-9);
            let (lo, hi) = (lo - pad, hi + pad);
            if e - s <= LEAF {
                nodes[node] = Node { lo, hi, first: s as u32, count: (e - s) as u32 };
                continue;
            }
            let ext = chi - clo;
            let axis = if ext.x >= ext.y && ext.x >= ext.z { 0 } else if ext.y >= ext.z { 1 } else { 2 };
            let mid = (s + e) / 2;
            order[s..e].select_nth_unstable_by(mid - s, |&a, &b| {
                centre[a as usize][axis].total_cmp(&centre[b as usize][axis])
            });
            let first = nodes.len();
            nodes.push(Node { lo: DVec3::ZERO, hi: DVec3::ZERO, first: 0, count: 0 });
            nodes.push(Node { lo: DVec3::ZERO, hi: DVec3::ZERO, first: 0, count: 0 });
            nodes[node] = Node { lo, hi, first: first as u32, count: 0 };
            stack.push((first, s, mid));
            stack.push((first + 1, mid, e));
        }
        let tris_sorted = order.iter().map(|&t| tris[t as usize]).collect();
        let poly_sorted = order.iter().map(|&t| tri_poly[t as usize]).collect();
        Bvh { tris: tris_sorted, tri_poly: poly_sorted, poly_normal, nodes }
    }

    pub fn triangle_count(&self) -> usize {
        self.tris.len()
    }

    /// `find_nearest(point, distance)`: the nearest point of the surface strictly within `distance`
    /// (`f64::INFINITY`: Blender's default).
    pub fn find_nearest(&self, point: DVec3, distance: f64) -> Option<Hit> {
        if self.tris.is_empty() {
            return None;
        }
        let mut best_d2 = distance * distance;
        let mut best: Option<(DVec3, u32)> = None;
        let mut stack = [0u32; 64];
        let mut top = 1;
        while top > 0 {
            top -= 1;
            let node = self.nodes[stack[top] as usize];
            let q = point.clamp(node.lo, node.hi);
            if (q - point).length_squared() > best_d2 {
                continue;
            }
            if node.count > 0 {
                for t in node.first..node.first + node.count {
                    let c = closest_on_triangle(point, &self.tris[t as usize]);
                    let d2 = (c - point).length_squared();
                    let poly = self.tri_poly[t as usize];
                    let better = match best {
                        None => d2 < best_d2,
                        Some((_, p)) => d2 < best_d2 || (d2 == best_d2 && poly < p), // TIES
                    };
                    if better {
                        best_d2 = d2;
                        best = Some((c, poly));
                    }
                }
            } else {
                // nearer child last (popped first)
                let (a, b) = (node.first, node.first + 1);
                let da = box_d2(point, &self.nodes[a as usize]);
                let db = box_d2(point, &self.nodes[b as usize]);
                let (near, far) = if da <= db { (a, b) } else { (b, a) };
                stack[top] = far;
                stack[top + 1] = near;
                top += 2;
            }
        }
        best.map(|(c, poly)| Hit {
            location: c,
            normal: self.poly_normal[poly as usize],
            index: poly as usize,
            distance: best_d2.sqrt(),
        })
    }

    /// `ray_cast(origin, direction, distance)`: the first crossing of the surface along the ray, strictly within
    /// `distance` of the origin (`f64::INFINITY`: Blender's default); `None` for a zero direction.
    pub fn ray_cast(&self, origin: DVec3, direction: DVec3, distance: f64) -> Option<Hit> {
        let dir = direction.normalize_or_zero();
        if dir == DVec3::ZERO || self.tris.is_empty() {
            return None;
        }
        let inv = DVec3::ONE / dir;
        let o32 = [origin.x as f32, origin.y as f32, origin.z as f32];
        let d32 = {
            let d = [direction.x as f32, direction.y as f32, direction.z as f32];
            // summed as Blender's numbers show (a ray grazing an edge hits or misses by this rounding)
            let n = (d[0] * d[0] + (d[1] * d[1] + d[2] * d[2])).sqrt();
            [d[0] / n, d[1] / n, d[2] / n]
        };
        let mut best_t = distance;
        let mut best: Option<u32> = None;
        let mut stack = [0u32; 64];
        let mut top = 1;
        while top > 0 {
            top -= 1;
            let node = self.nodes[stack[top] as usize];
            if box_enter(origin, inv, &node).is_none_or(|t| t > best_t) {
                continue;
            }
            if node.count > 0 {
                for t in node.first..node.first + node.count {
                    if let Some(d) = ray_triangle(o32, d32, &self.tris[t as usize]) {
                        let poly = self.tri_poly[t as usize];
                        let better = match best {
                            None => d < best_t,
                            Some(p) => d < best_t || (d == best_t && poly < p), // TIES
                        };
                        if better {
                            best_t = d;
                            best = Some(poly);
                        }
                    }
                }
            } else {
                let (a, b) = (node.first, node.first + 1);
                let ta = box_enter(origin, inv, &self.nodes[a as usize]).unwrap_or(f64::INFINITY);
                let tb = box_enter(origin, inv, &self.nodes[b as usize]).unwrap_or(f64::INFINITY);
                let (near, far) = if ta <= tb { (a, b) } else { (b, a) };
                stack[top] = far;
                stack[top + 1] = near;
                top += 2;
            }
        }
        best.map(|poly| Hit {
            location: origin + dir * best_t,
            normal: self.poly_normal[poly as usize],
            index: poly as usize,
            distance: best_t,
        })
    }
}

/// FILL: a polygon's triangles. A quad is cut along its corners 1–3, as Blender's hits on non-planar quads show
/// (along 0–2 when 1–3 runs outside it, a quad concave at corner 0 or 2 in its plane); a polygon of more corners
/// by clipping ears in its plane (`n` its normal), which for a planar polygon is the same surface as Blender's fill
/// but for a non-planar one is not its triangles (Blender's choice of ears is not reproduced: a hit on such a polygon
/// may lie off Blender's by up to the polygon's distance from flat).
fn fill(p: &[DVec3], n: DVec3, scratch: &mut Vec<usize>, mut out: impl FnMut([DVec3; 3])) {
    match p.len() {
        3 => out([p[0], p[1], p[2]]),
        4 => {
            // corners 0 and 2 on either side of the diagonal 1–3
            let d = p[3] - p[1];
            let s0 = d.cross(p[0] - p[1]).dot(n);
            let s2 = d.cross(p[2] - p[1]).dot(n);
            if s0 * s2 < 0.0 {
                out([p[0], p[1], p[3]]);
                out([p[1], p[2], p[3]]);
            } else {
                out([p[0], p[1], p[2]]);
                out([p[0], p[2], p[3]]);
            }
        }
        _ => {
            scratch.clear();
            scratch.extend(0..p.len());
            let convex = |a: DVec3, b: DVec3, c: DVec3| (b - a).cross(c - b).dot(n) > 0.0;
            let inside = |q: DVec3, a: DVec3, b: DVec3, c: DVec3| {
                (b - a).cross(q - a).dot(n) >= 0.0 && (c - b).cross(q - b).dot(n) >= 0.0 && (a - c).cross(q - c).dot(n) >= 0.0
            };
            while scratch.len() > 3 {
                let m = scratch.len();
                let ear = (0..m).find(|&i| {
                    let (a, b, c) = (p[scratch[(i + m - 1) % m]], p[scratch[i]], p[scratch[(i + 1) % m]]);
                    convex(a, b, c)
                        && scratch.iter().enumerate().all(|(j, &k)| {
                            j == i || j == (i + m - 1) % m || j == (i + 1) % m || !inside(p[k], a, b, c)
                        })
                });
                // a degenerate polygon (no ear): what is left as a fan
                let Some(i) = ear else { break };
                out([p[scratch[(i + m - 1) % m]], p[scratch[i]], p[scratch[(i + 1) % m]]]);
                scratch.remove(i);
            }
            for i in 1..scratch.len() - 1 {
                out([p[scratch[0]], p[scratch[i]], p[scratch[i + 1]]]);
            }
        }
    }
}

fn box_d2(p: DVec3, n: &Node) -> f64 {
    (p.clamp(n.lo, n.hi) - p).length_squared()
}

/// Where the ray enters the box (0 inside it), if it meets it ahead.
fn box_enter(o: DVec3, inv: DVec3, n: &Node) -> Option<f64> {
    let a = (n.lo - o) * inv;
    let b = (n.hi - o) * inv;
    // a 0 · ∞ (the ray in the slab's plane) is NaN: min/max ignore it
    let t0 = a.min(b);
    let t1 = a.max(b);
    let enter = t0.x.max(t0.y).max(t0.z).max(0.0);
    let exit = t1.x.min(t1.y).min(t1.z);
    (enter <= exit).then_some(enter)
}

/// The ray's distance to the triangle (either side), if it crosses it ahead of the origin: the watertight test
/// (Woop, Benthin and Wald 2013: edge functions in a frame sheared along the ray, so a ray through a shared edge
/// meets the triangles on both sides) in 32-bit floats, which is what Blender's hits and misses agree with on rays
/// grazing the cases' edges and vertices (a 64-bit test, or one with a tolerance, parts from it there).
fn ray_triangle(o: [f32; 3], d: [f32; 3], t: &[DVec3; 3]) -> Option<f64> {
    let ad = [d[0].abs(), d[1].abs(), d[2].abs()];
    let kz = if ad[0] >= ad[1] && ad[0] >= ad[2] { 0 } else if ad[1] >= ad[2] { 1 } else { 2 };
    let (mut kx, mut ky) = ((kz + 1) % 3, (kz + 2) % 3);
    if d[kz] < 0.0 {
        std::mem::swap(&mut kx, &mut ky);
    }
    let (sx, sy, sz) = (d[kx] / d[kz], d[ky] / d[kz], 1.0 / d[kz]);
    let rel = |p: DVec3| [p.x as f32 - o[0], p.y as f32 - o[1], p.z as f32 - o[2]];
    let (a, b, c) = (rel(t[0]), rel(t[1]), rel(t[2]));
    let (ax, ay) = (a[kx] - sx * a[kz], a[ky] - sy * a[kz]);
    let (bx, by) = (b[kx] - sx * b[kz], b[ky] - sy * b[kz]);
    let (cx, cy) = (c[kx] - sx * c[kz], c[ky] - sy * c[kz]);
    let u = cx * by - cy * bx;
    let v = ax * cy - ay * cx;
    let w = bx * ay - by * ax;
    if (u < 0.0 || v < 0.0 || w < 0.0) && (u > 0.0 || v > 0.0 || w > 0.0) {
        return None;
    }
    let det = u + v + w;
    if det == 0.0 {
        return None;
    }
    let dist = (u * sz * a[kz] + v * sz * b[kz] + w * sz * c[kz]) / det;
    (dist >= 0.0).then_some(dist as f64)
}

/// The point of triangle `t` nearest `p` (by the triangle's regions: vertices, edges, face).
fn closest_on_triangle(p: DVec3, t: &[DVec3; 3]) -> DVec3 {
    let (a, b, c) = (t[0], t[1], t[2]);
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    a + ab * (vb * denom) + ac * (vc * denom)
}
