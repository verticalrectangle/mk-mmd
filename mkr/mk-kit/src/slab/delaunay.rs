//! Delaunay triangulation (Bowyer and Watson's), the most expensive step of a plate: grade A, the Python's triangles in its order,
//! which decides on rounding where points lie in a line or on one circle. So every circle is asked, in the Python's own arithmetic;
//! a quick look at all of them in 32 bits says which few can hold a point at all.

use glam::{DVec2, Vec4};

/// The circle through three points (each with its square): its centre and its radius squared. `least`: what four times the area
/// of a flatter triangle counts as, so that three points in a line have a circle too.
#[inline]
fn circle((a, a2): (DVec2, f64), (b, b2): (DVec2, f64), (c, c2): (DVec2, f64), least: f64) -> (DVec2, f64) {
    let (bc, ca, ab) = (b - c, c - a, a - b);
    let d = 2.0 * (a.x * bc.y + b.x * ca.y + c.x * ab.y);
    let d = if d.abs() < least { least } else { d };
    let s = bc * a2 + ca * b2 + ab * c2;
    let u = DVec2::new(s.y, -s.x) / d;
    (u, (a - u).length_squared())
}

const LANES: usize = 8;
const NONE: u32 = u32::MAX;

/// Eight triangles' circles in columns, in 32 bits and a hair too large. A free place has less than no radius.
#[derive(Clone, Copy)]
struct Block {
    x: [Vec4; 2],
    y: [Vec4; 2],
    r2: [Vec4; 2],
}

/// A triangle, the places of those across its edges (from corner k to the next), and its circle: the radius squared, the centre.
#[derive(Clone, Copy)]
struct Tri {
    t: [u32; 3],
    across: [u32; 3],
    /// The point that took it out.
    gone: u32,
    r2: f64,
    u: DVec2,
}

/// The triangles whose circles a later point may still lie in. A quick look over the blocks leaves few to be measured.
struct Open {
    all: Vec<Tri>,
    blocks: Vec<Block>,
    /// Places without a triangle.
    free: Vec<u32>,
    /// Added to the radii squared: whatever rounding does to the points and centres in 32 bits.
    slack: f64,
}

impl Open {
    #[inline]
    fn put(&mut self, k: usize, r: Tri) {
        if k == self.all.len() {
            self.all.push(r);
            if k % LANES == 0 {
                self.blocks.push(Block { x: [Vec4::ZERO; 2], y: [Vec4::ZERO; 2], r2: [Vec4::NEG_ONE; 2] });
            }
        } else {
            self.all[k] = r;
        }
        let (b, half, l) = (&mut self.blocks[k / LANES], k % LANES / 4, k % 4);
        b.x[half][l] = r.u.x as f32;
        b.y[half][l] = r.u.y as f32;
        // (a + b)^2 <= a^2 (1 + s) + b^2 (1 + 1 / s), with s = 1e-4 and b = 4e-7 of the coordinates, the centre's at most the radius
        // more than the points'
        b.r2[half][l] = (r.r2 * 1.0003 + self.slack) as f32;
    }

    fn free(&mut self, k: u32) {
        self.all[k as usize].r2 = -1.0;
        self.blocks[k as usize / LANES].r2[k as usize % LANES / 4][k as usize % 4] = -1.0;
        self.free.push(k);
    }

    /// Marks the triangles whose circles hold `p`, point `me`, as gone and gives their places.
    #[inline]
    fn take(&mut self, p: DVec2, me: u32, out: &mut Vec<u32>) {
        let (px, py) = (Vec4::splat(p.x as f32), Vec4::splat(p.y as f32));
        out.clear();
        for (b, block) in self.blocks.iter().enumerate() {
            let half = |h: usize| {
                let (dx, dy) = (block.x[h] - px, block.y[h] - py);
                (dx * dx + dy * dy).cmple(block.r2[h]).bitmask()
            };
            let mut near = half(0) | half(1) << 4;
            while near != 0 {
                let k = b * LANES + near.trailing_zeros() as usize;
                near &= near - 1;
                let r = &mut self.all[k];
                let (dx, dy) = (r.u.x - p.x, r.u.y - p.y);
                if dx * dx + dy * dy < r.r2 {
                    r.gone = me;
                    out.push(k as u32);
                }
            }
        }
    }

    /// Take out the triangles whose circles end below `y`: no later point lies there.
    fn close(&mut self, y: f64, done: &mut Vec<[u32; 3]>) {
        for k in 0..self.all.len() {
            let Tri { t, across, r2, u, .. } = self.all[k];
            if r2 >= 0.0 && u.y < y && (y - u.y) * (y - u.y) > r2 * (1.0 + 1e-9) {
                done.push(t);
                for n in across.into_iter().filter(|&n| n != NONE) {
                    self.all[n as usize].across.iter_mut().filter(|a| **a == k as u32).for_each(|a| *a = NONE);
                }
                self.free(k as u32);
            }
        }
        if self.free.len() * 2 > self.all.len() {
            let mut to = vec![NONE; self.all.len()];
            let left: Vec<Tri> = self.all.iter().zip(&mut to).filter(|(r, _)| r.r2 >= 0.0).enumerate().map(|(k, (r, to))| {
                *to = k as u32;
                *r
            }).collect();
            self.all.clear();
            self.blocks.clear();
            self.free.clear();
            for (k, mut r) in left.into_iter().enumerate() {
                r.across.iter_mut().filter(|a| **a != NONE).for_each(|a| *a = to[*a as usize]);
                self.put(k, r);
            }
        }
    }
}

/// The edges only one of the triangles has, whatever the triangles are.
fn rim_of(tris: impl Iterator<Item = [u32; 3]>, rim: &mut Vec<([u32; 2], u32)>) {
    let mut all: Vec<([u32; 2], [u32; 2])> =
        tris.flat_map(|[a, b, c]| [[a, b], [b, c], [c, a]]).map(|e| ([e[0].min(e[1]), e[0].max(e[1])], e)).collect();
    all.sort_unstable_by_key(|e| e.0);
    rim.clear();
    rim.extend(all.chunk_by(|a, b| a.0 == b.0).filter(|c| c.len() == 1).map(|c| (c[0].1, NONE)));
}

/// Delaunay triangles of the points, counter-clockwise: each point, in the given order, cuts out the triangles whose
/// circle holds it and fans the hole to itself. In the order of the last point of each, then of the other two. `least` is
/// [`circle`]'s: 1e-12 for a plate.
pub fn delaunay(p: &[DVec2], least: f64) -> Vec<[u32; 3]> {
    let n = p.len();
    let (lo, hi) = p.iter().fold((DVec2::INFINITY, DVec2::NEG_INFINITY), |(lo, hi), &q| (lo.min(q), hi.max(q)));
    let c = 0.5 * (lo + hi);
    let r = (hi - lo).max_element().max(1e-9) * 1000.0;
    let around = [c + DVec2::new(-r, -0.7 * r), c + DVec2::new(r, -0.7 * r), c + DVec2::new(0.0, r)];
    let pts: Vec<(DVec2, f64)> = p.iter().chain(&around).map(|&q| (q, q.length_squared())).collect();
    let round = |t: [u32; 3], across: [u32; 3]| {
        let (u, r2) = circle(pts[t[0] as usize], pts[t[1] as usize], pts[t[2] as usize], least);
        Tri { t, across, gone: NONE, u, r2: r2 * (1.0 - 1e-10) }
    };
    // the lowest of the points from each on: a circle that ends below it is closed for good
    let mut lowest = vec![f64::INFINITY; n + 1];
    for i in (0..n).rev() {
        lowest[i] = lowest[i + 1].min(p[i].y);
    }

    let reach = lo.abs().max(hi.abs()).max_element();
    let mut open = Open { all: Vec::with_capacity(2 * n + 64), blocks: Vec::with_capacity(n / 4 + 8), free: Vec::new(), slack: 6e-8 * reach * reach };
    let mut done: Vec<[u32; 3]> = Vec::with_capacity(2 * n + 4);
    open.put(0, round([n as u32, n as u32 + 1, n as u32 + 2], [NONE; 3]));
    let mut hole: Vec<u32> = Vec::new();
    let mut rim: Vec<([u32; 2], u32)> = Vec::new();
    // for each corner the last point with a new triangle from there, and which
    let mut from: Vec<[u32; 2]> = vec![[NONE; 2]; n + 3];
    // two holes, or two parts of one, have met in a point: from there on an edge may have more than two triangles
    let mut pinched = false;
    for i in 0..n {
        let (p, me) = (pts[i].0, i as u32);
        if i % 64 == 63 {
            open.close(lowest[i], &mut done);
        }
        open.take(p, me, &mut hole);
        if pinched {
            rim_of(hole.iter().map(|&k| open.all[k as usize].t), &mut rim);
        } else {
            rim.clear();
            for &k in &hole {
                let Tri { t: [a, b, c], across, .. } = open.all[k as usize];
                for (e, next) in [[a, b], [b, c], [c, a]].into_iter().zip(across) {
                    if next == NONE || open.all[next as usize].gone != me {
                        rim.push((e, next));
                    }
                }
            }
        }
        for (j, &([a, b], next)) in rim.iter().enumerate() {
            let k = match hole.get(j) {
                Some(&k) => k,
                None => {
                    let k = open.free.pop().unwrap_or(open.all.len() as u32);
                    hole.push(k);
                    k
                }
            };
            open.put(k as usize, round([a, b, me], [next, NONE, NONE]));
            if next != NONE {
                let o = &mut open.all[next as usize];
                let side = if o.t[0] == b { 0 } else if o.t[1] == b { 1 } else { 2 };
                o.across[side] = k;
            }
            let from = &mut from[a as usize];
            pinched |= from[0] == me;
            *from = [me, k];
        }
        for k in hole.drain(rim.len()..) {
            open.free(k);
        }
        if !pinched {
            for (&([_, b], _), &k) in rim.iter().zip(&hole) {
                let next = from[b as usize][1];
                open.all[k as usize].across[1] = next;
                open.all[next as usize].across[2] = k;
            }
        }
    }
    done.extend(open.all.iter().filter(|r| r.r2 >= 0.0).map(|r| r.t));
    done.retain(|t| t.iter().all(|&k| (k as usize) < n));
    done.sort_unstable_by_key(|&[a, b, i]| (i, a.min(b), a.max(b)));
    done
}
