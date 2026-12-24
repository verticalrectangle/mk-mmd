//! The triangles of one form in a tree: rays, nearest points, and two forms against each other.
//!
//! The triangles are put in the order of a curve that fills space and cut into blocks of eight; a node covers eight
//! blocks or nodes in a row. So the tree is a few flat arrays, is made in one pass, and every step looks at eight boxes
//! or eight triangles at once.
use glam::{Mat3, Vec3};

use super::wide::{F8, N, V8, fast};

const INF: f32 = f32::INFINITY;

#[derive(Clone, Copy)]
struct Boxes {
    lo: V8,
    hi: V8,
}

#[derive(Clone, Copy)]
struct Block {
    a: V8,
    e1: V8,
    e2: V8,
    /// Its triangles; `u32::MAX` where the last block has none.
    id: [u32; N],
}

/// See the module.
pub struct Tree {
    blocks: Vec<Block>,
    /// The lowest level's boxes are the blocks', the next level's the nodes' below; the last level is one node.
    levels: Vec<Vec<Boxes>>,
    pub lo: Vec3,
    pub hi: Vec3,
}

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub t: f32,
    pub tri: u32,
}

/// A triangle.
pub type Tri = [Vec3; 3];

/// Where another form's frame lies in this one's.
#[derive(Clone, Copy, Debug)]
pub struct Pose {
    pub r: Mat3,
    pub t: Vec3,
}
impl Pose {
    #[inline]
    pub fn at(&self, p: Vec3) -> Vec3 {
        self.r * p + self.t
    }
    pub fn inverse(&self) -> Pose {
        let r = self.r.transpose();
        Pose { r, t: -(r * self.t) }
    }
}

fn spread(x: u32) -> u32 {
    let mut x = x & 0x3ff;
    x = (x | x << 16) & 0x030000ff;
    x = (x | x << 8) & 0x0300f00f;
    x = (x | x << 4) & 0x030c30c3;
    (x | x << 2) & 0x09249249
}

/// The triangles' order along the curve.
fn order(mid: &[Vec3], lo: Vec3, hi: Vec3) -> Vec<u32> {
    let k = 1023.0 / (hi - lo).max_element().max(1e-20);
    let mut a: Vec<(u32, u32)> = mid
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let q = (*m - lo) * k;
            (spread(q.x as u32) | spread(q.y as u32) << 1 | spread(q.z as u32) << 2, i as u32)
        })
        .collect();
    if a.len() < 256 {
        a.sort_unstable();
    } else {
        let mut b = vec![(0u32, 0u32); a.len()];
        for shift in [0, 10, 20] {
            let mut at = [0u32; 1025];
            a.iter().for_each(|x| at[(x.0 >> shift & 1023) as usize + 1] += 1);
            (0..1024).for_each(|i| at[i + 1] += at[i]);
            for x in &a {
                let slot = &mut at[(x.0 >> shift & 1023) as usize];
                b[*slot as usize] = *x;
                *slot += 1;
            }
            std::mem::swap(&mut a, &mut b);
        }
    }
    a.into_iter().map(|x| x.1).collect()
}

fn empty_boxes() -> Boxes {
    Boxes { lo: V8::all(Vec3::splat(INF)), hi: V8::all(Vec3::splat(-INF)) }
}

impl Tree {
    pub fn new(v: &[Vec3], tri: &[[u32; 3]]) -> Tree {
        let (mut lo, mut hi) = (Vec3::splat(INF), Vec3::splat(-INF));
        let mid: Vec<Vec3> = tri
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| v[i as usize]);
                lo = lo.min(a).min(b).min(c);
                hi = hi.max(a).max(b).max(c);
                (a + b + c) / 3.0
            })
            .collect();
        let order = if tri.is_empty() { Vec::new() } else { order(&mid, lo, hi) };
        let nil = V8::all(Vec3::ZERO);
        let mut blocks = Vec::with_capacity(tri.len().div_ceil(N));
        let mut up: Vec<(Vec3, Vec3)> = Vec::with_capacity(blocks.capacity());
        for ids in order.chunks(N) {
            // an unused place holds a point far off: no ray meets it and nothing is near it
            let mut b = Block { a: V8::all(Vec3::splat(1e18)), e1: nil, e2: nil, id: [u32::MAX; N] };
            let (mut l, mut h) = (Vec3::splat(INF), Vec3::splat(-INF));
            for (k, &i) in ids.iter().enumerate() {
                let [p, q, r] = tri[i as usize].map(|i| v[i as usize]);
                b.a.set(k, p);
                b.e1.set(k, q - p);
                b.e2.set(k, r - p);
                b.id[k] = i;
                l = l.min(p).min(q).min(r);
                h = h.max(p).max(q).max(r);
            }
            blocks.push(b);
            up.push((l, h));
        }
        let mut levels = Vec::new();
        while !up.is_empty() {
            let mut next = Vec::with_capacity(up.len().div_ceil(N));
            let mut level = Vec::with_capacity(next.capacity());
            for c in up.chunks(N) {
                let mut b = empty_boxes();
                let (mut l, mut h) = (Vec3::splat(INF), Vec3::splat(-INF));
                for (k, x) in c.iter().enumerate() {
                    b.lo.set(k, x.0);
                    b.hi.set(k, x.1);
                    l = l.min(x.0);
                    h = h.max(x.1);
                }
                level.push(b);
                next.push((l, h));
            }
            let done = level.len() == 1;
            levels.push(level);
            if done {
                break;
            }
            up = next;
        }
        Tree { blocks, levels, lo, hi }
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// The first triangle a ray meets between `from` and `to`; `keep` says which triangles count.
    pub fn ray(&self, o: Vec3, d: Vec3, from: f32, to: f32, keep: &dyn Fn(u32) -> bool) -> Option<Hit> {
        let mut best = Hit { t: to, tri: u32::MAX };
        walk_ray(self, o, d, &mut |h| {
            if h.t > from && h.t < best.t && keep(h.tri) {
                best = h;
            }
            best.t
        });
        (best.tri != u32::MAX).then_some(best)
    }

    /// Everything a ray meets, in no order.
    pub fn hits(&self, o: Vec3, d: Vec3, each: &mut dyn FnMut(Hit)) {
        walk_ray(self, o, d, &mut |h| {
            if h.t > 0.0 {
                each(h);
            }
            INF
        });
    }

    /// The nearest triangle no farther than `within`: it, the point on it and the distance.
    pub fn nearest(&self, p: Vec3, within: f32) -> Option<(u32, Vec3, f32)> {
        walk_near(self, p, within, &|_| true)
    }
    /// The same among the triangles that count.
    pub fn nearest_of(&self, p: Vec3, within: f32, keep: &dyn Fn(u32) -> bool) -> Option<(u32, Vec3, f32)> {
        walk_near(self, p, within, keep)
    }

    /// The blocks whose box is no farther than `within` from the box lo..hi.
    fn blocks_in(&self, lo: Vec3, hi: Vec3, within: f32, out: &mut Vec<u32>) {
        walk_box(self, lo, hi, (within * within).min(1e30), out);
    }

    pub fn blocks(&self) -> usize {
        self.blocks.len()
    }
    /// The triangles of block k (`u32::MAX` where it has fewer than eight).
    pub fn block(&self, k: usize) -> &[u32; N] {
        &self.blocks[k].id
    }

    /// The box of block k.
    pub fn block_box(&self, k: u32) -> (Vec3, Vec3) {
        let b = &self.levels[0][k as usize / N];
        (b.lo.get(k as usize % N), b.hi.get(k as usize % N))
    }
}

/// Eight triangles against a ray: where it meets each, or infinity. A hit on a shared edge may count for both.
#[inline(always)]
fn meet8(b: &Block, o: V8, d: V8) -> F8 {
    let p = d.cross(b.e2);
    let inv = b.e1.dot(p).recip_or_zero();
    let s = o - b.a;
    let u = s.dot(p) * inv;
    let q = s.cross(b.e1);
    let v = q.dot(d) * inv;
    let t = q.dot(b.e2) * inv;
    F8::of(|i| {
        let ok = (inv.0[i] != 0.0) & (u.0[i] >= 0.0) & (v.0[i] >= 0.0) & (u.0[i] + v.0[i] <= 1.0);
        if ok { t.0[i] } else { INF }
    })
}

fast! {
    fn walk_ray(tree: &Tree, o: Vec3, d: Vec3, each: &mut dyn FnMut(Hit) -> f32) {
        if tree.is_empty() {
            return;
        }
        let safe = |x: f32| if x.abs() < 1e-20 { 1e-20f32.copysign(x) } else { x };
        let inv = V8::all(Vec3::new(1.0 / safe(d.x), 1.0 / safe(d.y), 1.0 / safe(d.z)));
        let (o8, d8) = (V8::all(o), V8::all(d));
        let mut far = INF;
        let mut stack = [(0u32, 0u32, 0f32); 128];
        stack[0] = (tree.levels.len() as u32, 0, -INF);
        let mut n = 1;
        while n > 0 {
            n -= 1;
            let (level, k, near) = stack[n];
            if near > far {
                continue;
            }
            if level == 0 {
                let b = &tree.blocks[k as usize];
                let t = meet8(b, o8, d8);
                if t.0.iter().any(|t| *t < INF) {
                    for i in 0..N {
                        if t.0[i] < INF {
                            far = each(Hit { t: t.0[i], tri: b.id[i] });
                        }
                    }
                }
                continue;
            }
            let b = &tree.levels[level as usize - 1][k as usize];
            let (l, h) = (b.lo - o8, b.hi - o8);
            let (xa, xb) = (l.x * inv.x, h.x * inv.x);
            let (ya, yb) = (l.y * inv.y, h.y * inv.y);
            let (za, zb) = (l.z * inv.z, h.z * inv.z);
            let t0 = xa.min(xb).max(ya.min(yb)).max(za.min(zb)).max(F8::all(0.0));
            let t1 = xa.max(xb).min(ya.max(yb)).min(za.max(zb)) * F8::all(1.000001);
            // a hair of room, and never the empty places
            let mut m = t0.le(t1) & t0.le(F8::all(far)) & b.lo.x.le(b.hi.x);
            let first = n;
            while m != 0 {
                let i = m.trailing_zeros();
                m &= m - 1;
                let e = (level - 1, k * N as u32 + i, t0.0[i as usize]);
                let mut j = n;
                while j > first && stack[j - 1].2 < e.2 {
                    stack[j] = stack[j - 1];
                    j -= 1;
                }
                stack[j] = e;
                n += 1;
            }
        }
    }
}

/// The squared distance of p from each of eight triangles.
#[inline(always)]
fn near8(b: &Block, p: V8) -> F8 {
    let ap = p - b.a;
    let edge = |w: V8, e: V8| {
        let k = (w.dot(e) * e.dot(e).recip_or_zero()).max(F8::all(0.0)).min(F8::all(1.0));
        let r = w - e.scale(k);
        r.dot(r)
    };
    let e3 = b.e2 - b.e1;
    let bp = ap - b.e1;
    let rim = edge(ap, b.e1).min(edge(ap, b.e2)).min(edge(bp, e3));
    let n = b.e1.cross(b.e2);
    let h = ap.dot(n);
    let flat = h * h * n.dot(n).recip_or_zero();
    let s1 = b.e1.cross(ap).dot(n);
    let s2 = ap.cross(b.e2).dot(n);
    let s3 = e3.cross(bp).dot(n);
    let nn = n.dot(n);
    F8::of(|i| {
        let over = (s1.0[i] >= 0.0) & (s2.0[i] >= 0.0) & (s3.0[i] >= 0.0) & (nn.0[i] > 0.0);
        if over { flat.0[i] } else { rim.0[i] }
    })
}

#[inline(always)]
fn box_near8(b: &Boxes, p: V8) -> F8 {
    let zero = F8::all(0.0);
    let gap = |lo: F8, hi: F8, p: F8| (lo - p).max(p - hi).max(zero);
    let (x, y, z) = (gap(b.lo.x, b.hi.x, p.x), gap(b.lo.y, b.hi.y, p.y), gap(b.lo.z, b.hi.z, p.z));
    x * x + y * y + z * z
}

fast! {
    fn walk_near(tree: &Tree, p: Vec3, within: f32, keep: &dyn Fn(u32) -> bool) -> Option<(u32, Vec3, f32)> {
        if tree.is_empty() {
            return None;
        }
        let p8 = V8::all(p);
        // (an empty place is infinitely far, and must not pass for near when nothing bounds the search)
        let mut best = (within * within * 1.000001 + 1e-30).min(1e30);
        let mut at = (u32::MAX, 0usize);
        let mut stack = [(0u32, 0u32, 0f32); 128];
        stack[0] = (tree.levels.len() as u32, 0, 0.0);
        let mut n = 1;
        while n > 0 {
            n -= 1;
            let (level, k, near) = stack[n];
            if near > best {
                continue;
            }
            if level == 0 {
                let d = near8(&tree.blocks[k as usize], p8);
                for i in 0..N {
                    if d.0[i] < best && tree.blocks[k as usize].id[i] != u32::MAX && keep(tree.blocks[k as usize].id[i]) {
                        best = d.0[i];
                        at = (k, i);
                    }
                }
                continue;
            }
            let d = box_near8(&tree.levels[level as usize - 1][k as usize], p8);
            let mut m = d.le(F8::all(best));
            let first = n;
            while m != 0 {
                let i = m.trailing_zeros();
                m &= m - 1;
                let e = (level - 1, k * N as u32 + i, d.0[i as usize]);
                let mut j = n;
                while j > first && stack[j - 1].2 < e.2 {
                    stack[j] = stack[j - 1];
                    j -= 1;
                }
                stack[j] = e;
                n += 1;
            }
        }
        if at.0 == u32::MAX {
            return None;
        }
        let b = &tree.blocks[at.0 as usize];
        let (a, e1, e2) = (b.a.get(at.1), b.e1.get(at.1), b.e2.get(at.1));
        let q = near_point(p, [a, a + e1, a + e2]);
        Some((b.id[at.1], q, q.distance(p)))
    }
}

/// The squared distance of eight boxes from one.
#[inline(always)]
fn box_apart8(l: V8, h: V8, lo: V8, hi: V8) -> F8 {
    let zero = F8::all(0.0);
    let gap = |l: F8, h: F8, lo: F8, hi: F8| (l - hi).max(lo - h).max(zero);
    let (x, y, z) = (gap(l.x, h.x, lo.x, hi.x), gap(l.y, h.y, lo.y, hi.y), gap(l.z, h.z, lo.z, hi.z));
    x * x + y * y + z * z
}

fast! {
    fn walk_box(tree: &Tree, lo: Vec3, hi: Vec3, most: f32, out: &mut Vec<u32>) {
        if tree.is_empty() {
            return;
        }
        let (lo, hi) = (V8::all(lo), V8::all(hi));
        let mut stack = [(0u32, 0u32); 128];
        stack[0] = (tree.levels.len() as u32, 0);
        let mut n = 1;
        while n > 0 {
            n -= 1;
            let (level, k) = stack[n];
            if level == 0 {
                out.push(k);
                continue;
            }
            let b = &tree.levels[level as usize - 1][k as usize];
            let mut m = box_apart8(b.lo, b.hi, lo, hi).le(F8::all(most));
            while m != 0 {
                let i = m.trailing_zeros();
                m &= m - 1;
                stack[n] = (level - 1, k * N as u32 + i);
                n += 1;
            }
        }
    }
}

/// The point of a triangle nearest to p.
pub fn near_point(p: Vec3, [a, b, c]: Tri) -> Vec3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let n = ab.cross(ac);
    let nn = n.dot(n);
    if nn > 0.0 && ab.cross(ap).dot(n) >= 0.0 && ap.cross(ac).dot(n) >= 0.0 && (c - b).cross(p - b).dot(n) >= 0.0 {
        return p - n * (ap.dot(n) / nn);
    }
    let on = |a: Vec3, e: Vec3| a + e * ((p - a).dot(e) / e.dot(e).max(1e-30)).clamp(0.0, 1.0);
    [on(a, ab), on(a, ac), on(b, c - b)].into_iter().min_by(|x, y| x.distance_squared(p).total_cmp(&y.distance_squared(p))).unwrap()
}

/// The nearest points of two segments a..a+d and b..b+e.
fn segments(a: Vec3, d: Vec3, b: Vec3, e: Vec3) -> (Vec3, Vec3) {
    let r = a - b;
    let (dd, ee, f) = (d.dot(d).max(1e-30), e.dot(e).max(1e-30), e.dot(r));
    let (c, g) = (d.dot(r), d.dot(e));
    let den = dd * ee - g * g;
    let s = if den > 1e-12 * dd * ee { ((g * f - c * ee) / den).clamp(0.0, 1.0) } else { 0.0 };
    let t = (g * s + f) / ee;
    let (s, t) = if t < 0.0 {
        ((-c / dd).clamp(0.0, 1.0), 0.0)
    } else if t > 1.0 {
        (((g - c) / dd).clamp(0.0, 1.0), 1.0)
    } else {
        (s, t)
    };
    (a + d * s, b + e * t)
}

/// The nearest points of two triangles that do not cross.
fn triangles(p: &Tri, q: &Tri) -> (Vec3, Vec3) {
    let mut best = (p[0], q[0]);
    let mut least = INF;
    let mut take = |a: Vec3, b: Vec3| {
        let d = a.distance_squared(b);
        if d < least {
            (least, best) = (d, (a, b));
        }
    };
    p.iter().for_each(|&a| take(a, near_point(a, *q)));
    q.iter().for_each(|&b| take(near_point(b, *p), b));
    for i in 0..3 {
        for j in 0..3 {
            let (a, b) = segments(p[i], p[(i + 1) % 3] - p[i], q[j], q[(j + 1) % 3] - q[j]);
            take(a, b);
        }
    }
    best
}

/// Where the segment a..b goes through a triangle.
fn pierce(a: Vec3, b: Vec3, t: &Tri) -> Option<Vec3> {
    let d = b - a;
    let (e1, e2) = (t[1] - t[0], t[2] - t[0]);
    let p = d.cross(e2);
    let det = e1.dot(p);
    // a segment in the triangle's plane does not go through it
    if det.abs() <= 1e-7 * d.length() * e1.length() * e2.length() {
        return None;
    }
    let s = a - t[0];
    let u = s.dot(p) / det;
    let q = s.cross(e1);
    let v = q.dot(d) / det;
    let k = q.dot(e2) / det;
    (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && (0.0..=1.0).contains(&k)).then(|| a + d * k)
}

/// Where two triangles cross: the ends of their common line.
pub fn cross(p: &Tri, q: &Tri) -> Option<[Vec3; 2]> {
    let mut ends: Option<[Vec3; 2]> = None;
    for i in 0..3 {
        for (a, b, t) in [(p[i], p[(i + 1) % 3], q), (q[i], q[(i + 1) % 3], p)] {
            if let Some(x) = pierce(a, b, t) {
                match &mut ends {
                    None => ends = Some([x; 2]),
                    Some([first, last]) if x.distance_squared(*first) > last.distance_squared(*first) => *last = x,
                    Some(_) => {}
                }
            }
        }
    }
    ends
}

impl Block {
    fn tri(&self, i: usize) -> Tri {
        let a = self.a.get(i);
        [a, a + self.e1.get(i), a + self.e2.get(i)]
    }
}

/// The box lo..hi of another frame as a box of this one.
pub fn moved_box(pose: &Pose, lo: Vec3, hi: Vec3) -> (Vec3, Vec3) {
    let (c, h) = (pose.at((lo + hi) / 2.0), (hi - lo) / 2.0);
    let r = Mat3::from_cols(pose.r.x_axis.abs(), pose.r.y_axis.abs(), pose.r.z_axis.abs()) * h;
    (c - r, c + r)
}

/// Pairs of triangles, one of each form, no farther apart than `within`. `each(ta, tb, points)` gets the two nearest
/// points in `a`'s frame (the same point twice where they cross) and answers how near the next must be, a negative
/// number to stop; `skip(ta, tb)` leaves pairs out before they are measured, `blocks(ka, kb)` whole blocks of them
/// ([`Tree::block`]).
pub fn pairs(
    a: &Tree, b: &Tree, b_in_a: &Pose, within: f32, blocks: &dyn Fn(u32, u32) -> bool, skip: &dyn Fn(u32, u32) -> bool,
    each: &mut dyn FnMut(u32, u32, [Vec3; 2]) -> f32,
) {
    if a.is_empty() || b.is_empty() {
        return;
    }
    // the blocks of b that come near a
    let (lo, hi) = moved_box(&b_in_a.inverse(), a.lo, a.hi);
    let mut own = Vec::new();
    b.blocks_in(lo, hi, within, &mut own);
    pairs_of(a, b, b_in_a, within, own, blocks, skip, each);
}

/// [`pairs`] with some of b's blocks only.
#[expect(clippy::too_many_arguments, reason = "those of `pairs`, and the blocks")]
pub fn pairs_of(
    a: &Tree, b: &Tree, b_in_a: &Pose, within: f32, own: Vec<u32>, blocks: &dyn Fn(u32, u32) -> bool, skip: &dyn Fn(u32, u32) -> bool,
    each: &mut dyn FnMut(u32, u32, [Vec3; 2]) -> f32,
) {
    let mut within = within;
    // the nearest first
    let mut own: Vec<(f32, u32, Vec3, Vec3)> = own
        .into_iter()
        .map(|k| {
            let (lo, hi) = b.block_box(k);
            let (lo, hi) = moved_box(b_in_a, lo, hi);
            ((a.lo - hi).max(lo - a.hi).max(Vec3::ZERO).length(), k, lo, hi)
        })
        .collect();
    own.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
    let mut near = Vec::new();
    for (d, k, lo, hi) in own {
        if d > within {
            break;
        }
        near.clear();
        a.blocks_in(lo, hi, within, &mut near);
        near.retain(|&n| !blocks(n, k));
        if near.is_empty() {
            continue;
        }
        let block = &b.blocks[k as usize];
        for j in 0..N {
            if block.id[j] == u32::MAX {
                break;
            }
            let q = block.tri(j).map(|p| b_in_a.at(p));
            if !triangle_against(a, &near, &q, block.id[j], &mut within, skip, each) {
                return;
            }
        }
    }
}

/// The least distance of two trees' triangles that is no more than `most`, and where: looks close by first, then farther
/// out, so it never has to weigh all against all.
pub fn least(a: &Tree, b: &Tree, b_in_a: &Pose, most: f32, skip: &dyn Fn(u32, u32) -> bool) -> Option<(f32, [Vec3; 2])> {
    let size = (a.hi - a.lo).length().min((b.hi - b.lo).length()).max(1e-5);
    let (lo, hi) = moved_box(b_in_a, b.lo, b.hi);
    let apart = (a.lo - hi).max(lo - a.hi).max(Vec3::ZERO).length();
    let mut within = (apart + 0.02 * size).min(most);
    loop {
        let mut best: Option<(f32, [Vec3; 2])> = None;
        pairs(a, b, b_in_a, within, &|_, _| false, skip, &mut |_, _, [x, y]| {
            let d = x.distance(y);
            if best.is_none_or(|o| d < o.0) {
                best = Some((d, [x, y]));
            }
            if d > 0.0 { d } else { -1.0 }
        });
        if best.is_some() || within >= most {
            return best;
        }
        within = (within + 0.02 * size).min(most) * 2.0;
        within = within.min(most);
    }
}

/// One triangle against some blocks; false: stop.
fn triangle_against(
    a: &Tree, near: &[u32], q: &Tri, qi: u32, within: &mut f32, skip: &dyn Fn(u32, u32) -> bool,
    each: &mut dyn FnMut(u32, u32, [Vec3; 2]) -> f32,
) -> bool {
    let (lo, hi) = (q[0].min(q[1]).min(q[2]), q[0].max(q[1]).max(q[2]));
    for &k in near {
        let block = &a.blocks[k as usize];
        let apart = close8(block, lo, hi);
        for i in 0..N {
            let id = block.id[i];
            if apart.0[i] > *within * *within || id == u32::MAX || skip(id, qi) {
                continue;
            }
            let p = block.tri(i);
            let at = match if apart.0[i] > 0.0 { None } else { cross(&p, q) } {
                Some([x, y]) => [(x + y) / 2.0; 2],
                None => {
                    let (x, y) = triangles(&p, q);
                    if x.distance_squared(y) > *within * *within {
                        continue;
                    }
                    [x, y]
                }
            };
            *within = each(id, qi, at);
            if *within < 0.0 {
                return false;
            }
        }
    }
    true
}

fast! {
    /// The squared distances of eight triangles' boxes from the box lo..hi.
    fn close8(b: &Block, lo: Vec3, hi: Vec3) -> F8 {
        let (p, q) = (b.a + b.e1, b.a + b.e2);
        let low = V8 { x: b.a.x.min(p.x).min(q.x), y: b.a.y.min(p.y).min(q.y), z: b.a.z.min(p.z).min(q.z) };
        let high = V8 { x: b.a.x.max(p.x).max(q.x), y: b.a.y.max(p.y).max(q.y), z: b.a.z.max(p.z).max(q.z) };
        box_apart8(low, high, V8::all(lo), V8::all(hi))
    }
}

/// The triangles of `a` near the box lo..hi (some that are not may be among them).
pub fn in_box(a: &Tree, lo: Vec3, hi: Vec3, out: &mut Vec<u32>) {
    let mut blocks = Vec::new();
    a.blocks_in(lo, hi, 0.0, &mut blocks);
    for k in blocks {
        let b = &a.blocks[k as usize];
        let apart = close8(b, lo, hi);
        out.extend((0..N).filter(|&i| apart.0[i] <= 0.0 && b.id[i] != u32::MAX).map(|i| b.id[i]));
    }
}
