//! Custom corner normals as Blender stores them (two 16-bit angles in the space of each smooth fan) and gives them
//! back: what the bake reads of a mesh a stage made. The original's 32-bit arithmetic, step by step.

use crate::mesh::MeshData;

type V = [f32; 3];
const PI: f32 = std::f32::consts::PI;
const TAU: f32 = std::f32::consts::TAU;
/// Nearer than this two directions are one.
const SAME: f32 = 1.0 - 1e-4;
const NONE: u32 = u32::MAX;

/// What the normals are set from.
pub enum Custom<'a> {
    /// One a corner; a fan whose corners disagree is split by sharp edges.
    Corners(&'a [V]),
    /// One a vertex.
    Vertices(&'a [V]),
}

/// The corner normals of `m` after `custom` was stored.
pub fn stored(m: &MeshData, custom: Custom) -> Vec<V> {
    let t = Topology::of(m);
    let mut sharp = t.sharp.clone();
    loop {
        let fans = t.fans(&sharp);
        if let Custom::Corners(c) = custom
            && t.split(&fans, c, &mut sharp)
        {
            continue;
        }
        let mut out = vec![[0.0; 3]; t.verts.len()];
        for w in fans.start.windows(2) {
            let fan = &fans.corners[w[0] as usize..w[1] as usize];
            let mut sum = [0.0; 3];
            for &c in fan {
                sum = add(sum, match custom {
                    Custom::Corners(n) => n[c as usize],
                    Custom::Vertices(n) => n[t.verts[c as usize] as usize],
                });
            }
            if fan.len() > 1 {
                sum = scale(sum, 1.0 / fan.len() as f32);
            }
            let n = t.space(m, fan, &sharp).back(sum);
            for &c in fan {
                out[c as usize] = n;
            }
        }
        return out;
    }
}

/// Every vertex's normal, its faces' weighted by their area.
pub fn by_area(m: &MeshData) -> Vec<V> {
    let mut n = vec![[0.0f64; 3]; m.positions.len()];
    for w in m.face_offsets.windows(2) {
        let c = &m.corner_verts[w[0] as usize..w[1] as usize];
        let p = |i: usize| m.positions[c[i % c.len()] as usize].map(|x| x as f64);
        let mut f = [0.0; 3];
        for i in 0..c.len() {
            let (a, b) = (p(i), p(i + 1));
            for k in 0..3 {
                let (u, v) = ((k + 1) % 3, (k + 2) % 3);
                f[k] += a[u] * b[v] - a[v] * b[u];
            }
        }
        for &v in c {
            (0..3).for_each(|k| n[v as usize][k] += f[k] * 0.5);
        }
    }
    n.into_iter().map(|n| {
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-30);
        n.map(|x| (x / l) as f32)
    }).collect()
}

struct Topology<'a> {
    verts: &'a [u32],
    edges: &'a [u32],
    face: Vec<u32>,
    face_normals: Vec<V>,
    prev: Vec<u32>,
    next: Vec<u32>,
    /// The other corner of a corner's edge, when two share it.
    mate: Vec<u32>,
    /// Edges two faces do not share, or whose faces wind against each other.
    sharp: Vec<bool>,
}

/// Fan f's corners, in the order Blender walks them, are `corners[start[f] .. start[f + 1]]`.
struct Fans {
    start: Vec<u32>,
    corners: Vec<u32>,
}

/// The space a fan's normals are kept in.
struct Space {
    normal: V,
    along: V,
    across: V,
    alpha: f32,
    beta: f32,
}

impl<'a> Topology<'a> {
    fn of(m: &'a MeshData) -> Topology<'a> {
        let (verts, edges) = (&m.corner_verts[..], &m.corner_edges[..]);
        let n = verts.len();
        let (mut prev, mut next, mut face) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        let mut face_normals = Vec::with_capacity(m.faces());
        for (f, w) in m.face_offsets.windows(2).enumerate() {
            let mut sum = [0.0f32; 3];
            for c in w[0]..w[1] {
                prev.push(if c == w[0] { w[1] - 1 } else { c - 1 });
                next.push(if c + 1 == w[1] { w[0] } else { c + 1 });
                face.push(f as u32);
                let p = |c: u32| m.positions[verts[c as usize] as usize];
                let (a, b) = (p(prev[c as usize]), p(c));
                sum[0] += (a[1] - b[1]) * (a[2] + b[2]);
                sum[1] += (a[2] - b[2]) * (a[0] + b[0]);
                sum[2] += (a[0] - b[0]) * (a[1] + b[1]);
            }
            let d = dot(sum, sum);
            face_normals.push(if d > 1e-35 { scale(sum, 1.0 / d.sqrt()) } else { [0.0, 0.0, 1.0] });
        }
        let mut pair = vec![([NONE; 2], 0u32); m.edges.len()];
        for (c, &e) in edges.iter().enumerate() {
            let p = &mut pair[e as usize];
            if let Some(x) = p.0.get_mut(p.1 as usize) {
                *x = c as u32;
            }
            p.1 += 1;
        }
        let sharp = pair.iter().map(|(p, n)| *n != 2 || verts[p[0] as usize] == verts[p[1] as usize]).collect();
        let mate = edges.iter().enumerate().map(|(c, &e)| {
            let p = pair[e as usize].0;
            if p[0] == c as u32 { p[1] } else { p[0] }
        }).collect();
        Topology { verts, edges, face, face_normals, prev, next, mate, sharp }
    }
    fn edge(&self, c: u32) -> u32 {
        self.edges[c as usize]
    }
    /// The edge a corner's face comes to it by.
    fn edge_before(&self, c: u32) -> u32 {
        self.edge(self.prev[c as usize])
    }
    fn fans(&self, sharp: &[bool]) -> Fans {
        let n = self.verts.len();
        let mut f = Fans { start: vec![0], corners: Vec::with_capacity(n) };
        let mut seen = vec![false; n];
        // Those that begin at a sharp edge, then the ones around a whole vertex, from their first corner.
        for whole in [false, true] {
            for c in 0..n as u32 {
                if seen[c as usize] || (!whole && !sharp[self.edge(c) as usize]) {
                    continue;
                }
                let (first, mut k) = (self.edge(c), c);
                loop {
                    seen[k as usize] = true;
                    f.corners.push(k);
                    let e = self.edge_before(k);
                    if sharp[e as usize] || e == first {
                        break;
                    }
                    k = self.mate[self.prev[k as usize] as usize];
                }
                f.start.push(f.corners.len() as u32);
            }
        }
        f
    }
    /// Marks edges sharp where a fan's corners were given different normals; whether any was.
    fn split(&self, fans: &Fans, custom: &[V], sharp: &mut [bool]) -> bool {
        let mut any = false;
        for w in fans.start.windows(2) {
            let fan = &fans.corners[w[0] as usize..w[1] as usize];
            if fan.len() < 2 {
                continue;
            }
            let last = fan[fan.len() - 1];
            let (mut of, mut before) = (custom[last as usize], last);
            let mut mark = |c: u32, before: u32| {
                let e = self.edge(before);
                sharp[if e == self.edge_before(c) { e } else { self.edge(c) } as usize] = true;
                any = true;
            };
            for &c in fan.iter().rev().skip(1) {
                if dot(of, custom[c as usize]) < SAME {
                    mark(c, before);
                    of = custom[c as usize];
                }
                before = c;
            }
            if dot(of, custom[last as usize]) < SAME {
                mark(last, before);
            }
        }
        any
    }
    fn space(&self, m: &MeshData, fan: &[u32], sharp: &[bool]) -> Space {
        let p = |c: u32| m.positions[self.verts[c as usize] as usize];
        let (c0, first) = (fan[0], self.edge(fan[0]));
        let org = unit(sub(p(self.next[c0 as usize]), p(c0)));
        let to = |c: u32| unit(sub(p(self.prev[c as usize]), p(c)));
        let alone = sharp[first as usize] && sharp[self.edge_before(c0) as usize];
        let (mut normal, mut other) = ([0.0; 3], org);
        for &c in fan {
            let v = to(c);
            normal = add(normal, scale(self.face_normals[self.face[c as usize] as usize], acos(dot(v, other))));
            other = v;
        }
        normal = if alone { self.face_normals[self.face[c0 as usize] as usize] } else { unit(normal) };
        let (dr, da) = (dot(org, normal), dot(other, normal));
        let alpha = if alone {
            (acos(dr) + acos(da)) / 2.0
        } else {
            let (mut sum, mut n) = (0.0 + acos(dr), 1.0f32);
            for &c in fan {
                if self.edge_before(c) != first {
                    sum += acos(dot(to(c), normal));
                    n += 1.0;
                }
            }
            sum / n
        };
        let along = unit(sub(org, scale(normal, dr)));
        let across = unit(cross(normal, along));
        if dr.abs() >= SAME || da.abs() >= SAME {
            return Space { normal, along, across, alpha: 0.0, beta: 0.0 };
        }
        let end = unit(sub(other, scale(normal, da)));
        let turn = dot(along, end);
        let beta = match acos(turn) {
            _ if turn >= SAME => TAU,
            b if dot(across, end) < 0.0 => TAU - b,
            b => b,
        };
        Space { normal, along, across, alpha, beta }
    }
}

impl Space {
    /// `n` stored in this space and read back.
    fn back(&self, n: V) -> V {
        let near = (0..3).all(|k| (self.normal[k] - n[k]).abs() <= 1e-4);
        if near || n == [0.0; 3] || self.alpha == 0.0 || self.beta == 0.0 {
            return self.normal;
        }
        let cos = dot(self.normal, n);
        let a = acos(cos);
        let s0 = short(if a > self.alpha { -(TAU - a) / (TAU - self.alpha) } else { a / self.alpha });
        if s0 == 0 {
            return self.normal;
        }
        let flat = unit(add(scale(self.normal, -cos), n));
        let cos = dot(self.along, flat);
        let mut s1 = 0;
        if cos < SAME {
            let b = acos(cos);
            let b = if dot(self.across, flat) < 0.0 { TAU - b } else { b };
            s1 = short(if b > self.beta { -(TAU - b) / (TAU - self.beta) } else { b / self.beta });
        }
        let angle = |s: i32, of: f32| {
            let f = s as f32 / 32767.0;
            (if f > 0.0 { of } else { TAU - of }) * f
        };
        let (sin, cos) = sin_cos(angle(s0, self.alpha));
        let r = scale(self.normal, cos);
        if s1 == 0 {
            return add(r, scale(self.along, sin));
        }
        let (sb, cb) = sin_cos(angle(s1, self.beta));
        add(add(r, scale(self.along, sin * cb)), scale(self.across, sin * sb))
    }
}

fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn add(a: V, b: V) -> V {
    std::array::from_fn(|k| a[k] + b[k])
}
fn sub(a: V, b: V) -> V {
    std::array::from_fn(|k| a[k] - b[k])
}
fn scale(a: V, s: f32) -> V {
    a.map(|x| x * s)
}
fn cross(a: V, b: V) -> V {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
/// Zero for a vector without length.
fn unit(v: V) -> V {
    let d = dot(v, v);
    if d > 1e-35 { v.map(|x| x / d.sqrt()) } else { [0.0; 3] }
}
/// Blender's quick arc cosine.
fn acos(x: f32) -> f32 {
    let f = x.abs();
    let m = if f < 1.0 { 1.0 - (1.0 - f) } else { 1.0 };
    #[allow(clippy::excessive_precision)]
    let a = (1.0 - m).sqrt() * (1.5707963267 + m * (-0.213300989 + m * (0.077980478 + m * -0.02164095)));
    if x < 0.0 { PI - a } else { a }
}
/// 16 bits of a share of 1.
fn short(v: f32) -> i32 {
    (v * 32767.0 + 0.5).floor() as i32
}
/// Sine and cosine of 32-bit floats as numpy works them out (the original's bits).
fn sin_cos(x: f32) -> (f32, f32) {
    const MAGIC: f32 = 12582912.0;
    let q = (x * std::f32::consts::FRAC_2_PI + MAGIC) - MAGIC;
    let r = q.mul_add(-f32::from_bits(0x3fc90fd8), x);
    let r = q.mul_add(-f32::from_bits(0x34a8885a), r);
    let r = q.mul_add(-f32::from_bits(0x27c234c4), r);
    let r2 = r * r;
    let bits = f32::from_bits;
    let cos = bits(0x37cc730b).mul_add(r2, bits(0xbab6036e)).mul_add(r2, bits(0x3d2aaa9e)).mul_add(r2, -0.5).mul_add(r2, 1.0);
    let sin = bits(0x363e9dde).mul_add(r2, bits(0xb95035dd)).mul_add(r2, bits(0x3c0888cd)).mul_add(r2, bits(0xbe2aaaab)).mul_add(r2, 0.0);
    let sin = sin.mul_add(r, r);
    match q as i32 & 3 {
        0 => (sin, cos),
        1 => (cos, -sin),
        2 => (-sin, -cos),
        _ => (-cos, sin),
    }
}
