//! One form measured alone: its vertices joined, its edges, its pieces, which way its faces look, where it is open, its
//! volume. Kept by the form's hash, so it is made once for each shape a form ever has.
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use glam::{DVec3, Vec3};
use mk_geo::Poly;
use mk_geo::poly::fill;

use super::meet::{Flat, within};
use super::outline::Silhouette;
use super::tree::Tree;
use super::wall::{Mirror, Wall};

const NONE: u32 = u32::MAX;

/// An edge between two faces, or one face and nothing. Where more than two meet, each further pair is an edge more.
#[derive(Clone, Copy, Debug)]
pub struct Edge {
    pub a: u32,
    pub b: u32,
    /// The face that runs from a to b; the other, `u32::MAX` for none.
    pub f: [u32; 2],
    /// The other face runs from a to b as well: one of the two is turned round.
    pub same: bool,
}

/// How a rim lies to the surface it ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rim {
    /// The surface goes on round it: something is missing.
    Hole,
    /// The surface lies inside it: a sheet's own edge.
    Border,
    /// The end of something hollow.
    End,
    /// It encloses nothing: two edges that lie on each other without being joined.
    Seam,
}

#[derive(Clone, Debug)]
pub struct Loop {
    pub rim: Rim,
    pub at: Vec3,
    /// Its two widths, the longer first.
    pub size: [f32; 2],
    pub length: f32,
    pub edges: u32,
    pub piece: u32,
    /// Which way it looks, away from the form's inside.
    pub out: Vec3,
    /// The area of the faces along it, on average.
    pub face: f32,
    /// A dozen places on it.
    pub some: Vec<Vec3>,
    /// What a lid on it would add to its piece's volume.
    pub lid: f32,
}

/// Faces that hang together.
#[derive(Clone, Debug)]
pub struct Piece {
    pub tris: u32,
    pub area: f32,
    /// Below zero: inside out.
    pub volume: f32,
    /// The same with a lid on every rim.
    pub lidded: f32,
    /// Its middle by volume (by area when it is open).
    pub mid: Vec3,
    pub lo: Vec3,
    pub hi: Vec3,
    /// It has no rim.
    pub closed: bool,
    /// A flat or curved sheet: open all round, or two faces back to back.
    pub sheet: bool,
    /// One of its vertices.
    pub vertex: u32,
}

/// Something wrong with some faces.
#[derive(Clone, Debug)]
pub struct Faces {
    /// The pieces they are in.
    pub pieces: u32,
    pub count: u32,
    pub at: Vec3,
    pub area: f32,
}

/// See the module. Numbers are metres in the form's own frame, from its middle.
pub struct Body {
    /// The middle of the form's box in the form's frame: the zero of everything here.
    pub centre: DVec3,
    pub lo: Vec3,
    pub hi: Vec3,
    pub v: Vec<Vec3>,
    pub tri: Vec<[u32; 3]>,
    pub mat: Vec<u16>,
    /// Unit normals and the planes' distances, an array each.
    pub plane: [Vec<f32>; 4],
    pub area: Vec<f32>,
    pub edges: Vec<Edge>,
    /// The piece of each triangle.
    pub piece: Vec<u32>,
    pub pieces: Vec<Piece>,
    pub loops: Vec<Loop>,
    pub flipped: Option<Faces>,
    pub doubled: Option<Faces>,
    pub slivers: Option<Faces>,
    /// Faces that lie folded onto their neighbour.
    pub folded: Option<Faces>,
    /// Vertices that are not numbers.
    pub broken: u32,
    pub tree: Tree,
    /// The piece all triangles of a block of the tree belong to; `u32::MAX`: more than one.
    pub of_block: Vec<u32>,
    inner: OnceLock<Inner>,
    pub(super) wall: OnceLock<Option<Wall>>,
    pub(super) mirror: OnceLock<Mirror>,
    pub(super) sides: Mutex<HashMap<[i32; 3], Arc<Silhouette>>>,
}

/// What a cell holds, worked out first if it holds nothing. Not under the cell's lock: `make` may hand work to other
/// threads, and a thread that waits for them may pick up work that asks for the same cell.
pub(super) fn once<T>(cell: &OnceLock<T>, make: impl FnOnce() -> T) -> &T {
    if let Some(v) = cell.get() {
        return v;
    }
    let v = make();
    cell.get_or_init(|| v)
}

/// How a form's own pieces stand to each other.
pub struct Inner {
    /// For each piece one that it hangs together with.
    pub root: Vec<u32>,
    /// Faces of different pieces in one plane.
    pub flat: Option<Flat>,
}

/// Vertices closer than `eps` are one: each vertex's number, and the ones that are left.
fn weld(v: &[Vec3], eps: f32) -> (Vec<u32>, Vec<Vec3>) {
    let cell = 64.0 * eps;
    let size = (2 * v.len()).next_power_of_two().max(16);
    let hash = |c: [i32; 3]| {
        let h = (c[0] as u32).wrapping_mul(0x9e37_79b1) ^ (c[1] as u32).wrapping_mul(0x85eb_ca77) ^ (c[2] as u32).wrapping_mul(0xc2b2_ae3d);
        (h ^ h >> 15).wrapping_mul(0x2c1b_3c6d) as usize >> 3 & (size - 1)
    };
    let mut head = vec![NONE; size];
    let mut next: Vec<u32> = Vec::with_capacity(v.len());
    let mut out: Vec<Vec3> = Vec::with_capacity(v.len());
    let mut id = Vec::with_capacity(v.len());
    for &p in v {
        let q = p / cell;
        let c = q.floor();
        let f = q - c;
        let base = [c.x as i32, c.y as i32, c.z as i32];
        // the cells an equal point may be in: a neighbour's only when p is at the border
        let side = |f: f32| if f < 1.0 / 64.0 { -1 } else if f > 63.0 / 64.0 { 1 } else { 0 };
        let s = [side(f.x), side(f.y), side(f.z)];
        let mut found = NONE;
        'cells: for m in 0..8usize {
            if (0..3).any(|a| m >> a & 1 == 1 && s[a] == 0) {
                continue;
            }
            let c = std::array::from_fn(|a| base[a] + if m >> a & 1 == 1 { s[a] } else { 0 });
            let mut k = head[hash(c)];
            while k != NONE {
                if out[k as usize].distance_squared(p) <= eps * eps {
                    found = k;
                    break 'cells;
                }
                k = next[k as usize];
            }
        }
        if found == NONE {
            found = out.len() as u32;
            out.push(p);
            let h = &mut head[hash(base)];
            next.push(*h);
            *h = found;
        }
        id.push(found);
    }
    (id, out)
}

/// Sets that grow together.
pub struct Sets(Vec<u32>);
impl Sets {
    pub fn new(n: usize) -> Sets {
        Sets((0..n as u32).collect())
    }
    pub fn root(&mut self, mut i: u32) -> u32 {
        while self.0[i as usize] != i {
            let up = self.0[self.0[i as usize] as usize];
            self.0[i as usize] = up;
            i = up;
        }
        i
    }
    pub fn join(&mut self, a: u32, b: u32) -> bool {
        let (a, b) = (self.root(a), self.root(b));
        self.0[a.max(b) as usize] = a.min(b);
        a != b
    }
}

/// The edges, every pair of faces that meet; and the pairs of faces on the same three vertices.
fn edges(nv: usize, tri: &[[u32; 3]]) -> (Vec<Edge>, Vec<u32>) {
    // half edges by their lower vertex: (higher vertex, face, whether it runs from the lower)
    let mut at = vec![0u32; nv + 2];
    let sides = |t: &[u32; 3]| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])];
    tri.iter().for_each(|t| sides(t).iter().for_each(|(a, b)| at[*a.min(b) as usize + 2] += 1));
    (2..at.len()).for_each(|i| at[i] += at[i - 1]);
    let mut half = vec![(0u32, 0u32); 3 * tri.len()];
    for (f, t) in tri.iter().enumerate() {
        for (a, b) in sides(t) {
            let slot = &mut at[a.min(b) as usize + 1];
            half[*slot as usize] = (a.max(b), (f as u32) << 1 | (a < b) as u32);
            *slot += 1;
        }
    }
    let mut out = Vec::with_capacity(3 * tri.len() / 2 + 16);
    let mut twice = Vec::new();
    let third = |f: u32, a: u32, b: u32| tri[f as usize].into_iter().find(|&c| c != a && c != b);
    for a in 0..nv as u32 {
        let own = &mut half[at[a as usize] as usize..at[a as usize + 1] as usize];
        if own.len() > 12 {
            own.sort_unstable();
        } else {
            for i in 1..own.len() {
                let mut j = i;
                while j > 0 && own[j - 1] > own[j] {
                    own.swap(j - 1, j);
                    j -= 1;
                }
            }
        }
        let mut i = 0;
        while i < own.len() {
            let b = own[i].0;
            let mut n = i + 1;
            while n < own.len() && own[n].0 == b {
                n += 1;
            }
            let group = &mut own[i..n];
            i = n;
            let edge = |x: u32, y: u32| {
                let (fx, up) = (x >> 1, x & 1 == 1);
                let (p, q) = if up { (a, b) } else { (b, a) };
                if y == NONE { Edge { a: p, b: q, f: [fx, NONE], same: false } } else { Edge { a: p, b: q, f: [fx, y >> 1], same: x & 1 == y & 1 } }
            };
            match group {
                [x] => out.push(edge(x.1, NONE)),
                [x, y] if x.1 & 1 != y.1 & 1 => {
                    if third(x.1 >> 1, a, b) == third(y.1 >> 1, a, b) {
                        twice.push(x.1 >> 1);
                    }
                    out.push(edge(x.1, y.1));
                }
                _ => {
                    for k in 0..group.len() {
                        if group[..k].iter().any(|x| third(x.1 >> 1, a, b) == third(group[k].1 >> 1, a, b) && (x.1 ^ group[k].1) & 1 == 0) {
                            twice.push(group[k].1 >> 1 | 1 << 31);
                        }
                    }
                    // the ones that run up with the ones that run down, then what is left
                    let (up, down): (Vec<u32>, Vec<u32>) = group.iter().map(|x| x.1).partition(|x| x & 1 == 1);
                    let n = up.len().min(down.len());
                    (0..n).for_each(|k| out.push(edge(up[k], down[k])));
                    let rest = if up.len() > n { &up[n..] } else { &down[n..] };
                    rest.chunks(2).for_each(|c| out.push(edge(c[0], c.get(1).copied().unwrap_or(NONE))));
                }
            }
        }
    }
    (out, twice)
}

/// Faces that agree about which way is out, by piece; of each piece the smaller side is what is flipped.
fn turned(tri: usize, edges: &[Edge], area: &[f32], piece: &[u32], pieces: usize) -> Vec<bool> {
    let mut flip = vec![false; tri];
    if !edges.iter().any(|e| e.same) {
        return flip;
    }
    let mut seen = vec![false; tri];
    let mut next: Vec<Vec<(u32, bool)>> = vec![Vec::new(); tri];
    for e in edges.iter().filter(|e| e.f[1] != NONE) {
        next[e.f[0] as usize].push((e.f[1], e.same));
        next[e.f[1] as usize].push((e.f[0], e.same));
    }
    let mut turned = vec![[0f32; 2]; pieces];
    let mut stack = Vec::new();
    for f in 0..tri {
        if seen[f] {
            continue;
        }
        seen[f] = true;
        stack.push(f as u32);
        while let Some(f) = stack.pop() {
            let own = flip[f as usize];
            turned[piece[f as usize] as usize][own as usize] += area[f as usize];
            for &(g, same) in &next[f as usize] {
                if !seen[g as usize] {
                    seen[g as usize] = true;
                    flip[g as usize] = own ^ same;
                    stack.push(g);
                }
            }
        }
    }
    for (f, x) in flip.iter_mut().enumerate() {
        let [keep, other] = turned[piece[f] as usize];
        *x ^= other > keep;
    }
    flip
}

/// The rims, each walked along its edges.
fn loops(b: &Body) -> Vec<Loop> {
    let rim: Vec<&Edge> = b.edges.iter().filter(|e| e.f[1] == NONE).collect();
    if rim.is_empty() {
        return Vec::new();
    }
    let mut at: HashMap<u32, Vec<u32>> = HashMap::with_capacity(2 * rim.len());
    for (i, e) in rim.iter().enumerate() {
        at.entry(e.a).or_default().push(i as u32);
        at.entry(e.b).or_default().push(i as u32);
    }
    let mut used = vec![false; rim.len()];
    let mut out = Vec::new();
    for i in 0..rim.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let mut own = vec![i];
        let (start, mut end) = (rim[i].a, rim[i].b);
        while end != start {
            let piece = b.piece[rim[i].f[0] as usize];
            let Some(&k) = at[&end].iter().find(|&&k| !used[k as usize] && b.piece[rim[k as usize].f[0] as usize] == piece) else { break };
            used[k as usize] = true;
            own.push(k as usize);
            let e = rim[k as usize];
            end = if e.a == end { e.b } else { e.a };
        }
        out.push(rim_of(b, &own.iter().map(|&k| rim[k]).collect::<Vec<_>>()));
    }
    out
}

fn rim_of(b: &Body, own: &[&Edge]) -> Loop {
    let mut mid = Vec3::ZERO;
    let mut length = 0.0;
    for e in own {
        let (p, q) = (b.v[e.a as usize], b.v[e.b as usize]);
        let l = p.distance(q);
        mid += (p + q) / 2.0 * l;
        length += l;
    }
    mid /= length.max(1e-20);
    let (mut across, mut inward, mut out, mut face) = (Vec3::ZERO, 0.0, Vec3::ZERO, 0.0);
    for e in own {
        let (p, q) = (b.v[e.a as usize], b.v[e.b as usize]);
        across += (p - mid).cross(q - mid) / 2.0;
        // from the face over its edge into the open
        let away = (q - p).cross(b.normal(e.f[0])).normalize_or_zero() * p.distance(q);
        inward += away.dot((mid - (p + q) / 2.0).normalize_or_zero());
        out += away;
        face += b.area[e.f[0] as usize];
    }
    let area = across.length();
    let n = across.normalize_or_zero();
    // the loop's widths: across its longest chord, and square to it
    let far = own.iter().map(|e| b.v[e.a as usize] - mid).max_by(|x, y| x.length_squared().total_cmp(&y.length_squared())).unwrap_or(Vec3::X);
    let u = (far - n * far.dot(n)).normalize_or_zero();
    let w = n.cross(u);
    let wide = |d: Vec3| {
        let (lo, hi) = own.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), e| {
            let x = (b.v[e.a as usize] - mid).dot(d);
            (lo.min(x), hi.max(x))
        });
        hi - lo
    };
    let inward = inward / length.max(1e-20);
    let rim = if area < 2e-4 * length * length {
        Rim::Seam
    } else if inward > 0.5 {
        Rim::Hole
    } else if inward < -0.35 || area < 0.03 * length * length {
        // (a leaf's edge runs in and out so often that it has no side; the end of something hollow is round)
        Rim::Border
    } else {
        Rim::End
    };
    // a hole looks where the faces round it look, an end where they stop
    let out = match rim {
        Rim::End => n * out.dot(n).signum(),
        _ => own.iter().map(|e| b.normal(e.f[0])).sum::<Vec3>().normalize_or_zero(),
    };
    let (x, y) = (wide(u), wide(w));
    let from = b.v[b.pieces[b.piece[own[0].f[0] as usize] as usize].vertex as usize];
    Loop {
        rim, at: mid, size: [x.max(y), x.min(y)], length, edges: own.len() as u32, piece: b.piece[own[0].f[0] as usize], out,
        face: face / own.len() as f32, some: own.iter().step_by(own.len().div_ceil(12)).map(|e| b.v[e.a as usize]).collect(),
        lid: own.iter().map(|e| (b.v[e.b as usize] - from).dot((b.v[e.a as usize] - from).cross(mid - from))).sum::<f32>() / 6.0,
    }
}

fn gather(b: &Body, faces: impl Iterator<Item = u32>) -> Option<Faces> {
    // the place of the first piece's: the middle of several would be nowhere
    let mut o = Faces { pieces: 0, count: 0, at: Vec3::ZERO, area: 0.0 };
    let mut first = None;
    let mut within = std::collections::HashSet::new();
    let mut own = 0.0;
    for f in faces {
        let m = b.middle(f);
        let k = b.piece[f as usize];
        within.insert(k);
        o.count += 1;
        o.area += b.area[f as usize];
        if k == first.get_or_insert((m, k)).1 {
            o.at += m * b.area[f as usize];
            own += b.area[f as usize];
        }
    }
    o.pieces = within.len() as u32;
    o.at = if own > 0.0 { o.at / own } else { first?.0 };
    (o.count > 0).then_some(o)
}

impl Body {
    pub fn new(m: &Poly) -> Body {
        let good = |p: &DVec3| p.is_finite();
        // points no face uses are no part of the form
        let mut used = vec![false; m.v.len()];
        m.faces.flat.iter().for_each(|&i| used[i as usize] = true);
        if used.contains(&false) {
            let mut m = m.clone();
            m.compact();
            if m.v.len() < used.len() {
                return Body::new(&m);
            }
        }
        let broken = m.v.iter().filter(|p| !good(p)).count() as u32;
        let (lo, hi) = m.v.iter().filter(|p| good(p)).fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(l, h), &p| (l.min(p), h.max(p)));
        let centre = if lo.x <= hi.x { (lo + hi) / 2.0 } else { DVec3::ZERO };
        let raw: Vec<Vec3> = m.v.iter().map(|p| if good(p) { (*p - centre).as_vec3() } else { Vec3::ZERO }).collect();
        let half = if lo.x <= hi.x { ((hi - lo) / 2.0).as_vec3() } else { Vec3::ZERO };
        let mut v = raw;
        let n = m.faces.flat.len().saturating_sub(2 * m.faces.len());
        let (mut tri, mut mat) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for (f, &k) in m.faces.iter().zip(&m.mat) {
            match *f {
                [a, b, c] => tri.push([a, b, c]),
                [i, j, l, o] => {
                    let [a, b, c, d] = [i, j, l, o].map(|i| v[i as usize]);
                    // the diagonal that does not fold the quad
                    let folds = (b - a).cross(c - a).dot((c - a).cross(d - a)) < 0.0;
                    tri.extend(if folds { [[i, j, o], [j, l, o]] } else { [[i, j, l], [i, l, o]] });
                }
                _ if f.len() > 4 => {
                    let ring: Vec<DVec3> = f.iter().map(|&i| v[i as usize].as_dvec3()).collect();
                    tri.extend(fill(&ring).into_iter().map(|t| t.map(|i| f[i as usize])));
                }
                _ => {}
            }
            mat.resize(tri.len(), k);
        }
        let real = |t: &[u32; 3]| t[0] != t[1] && t[1] != t[2] && t[2] != t[0];
        if !tri.iter().all(real) {
            let mut keep = tri.iter().map(real);
            mat.retain(|_| keep.next().unwrap_or(true));
            tri.retain(real);
        }
        // Vertices that lie on each other are one, or every seam would be a hole. Only at a rim can that matter.
        let (mut edges_, mut twice) = edges(v.len(), &tri);
        let mut rim: Vec<u32> = edges_.iter().filter(|e| e.f[1] == NONE).flat_map(|e| [e.a, e.b]).collect();
        if !rim.is_empty() {
            rim.sort_unstable();
            rim.dedup();
            let eps = (half.length() * 4e-6).clamp(1e-7, 2e-5);
            let (id, kept) = weld(&rim.iter().map(|&i| v[i as usize]).collect::<Vec<_>>(), eps);
            if kept.len() < rim.len() {
                let mut first = vec![NONE; kept.len()];
                let mut to: Vec<u32> = (0..v.len() as u32).collect();
                for (i, k) in rim.iter().zip(&id) {
                    let f = &mut first[*k as usize];
                    if *f == NONE {
                        *f = *i;
                    }
                    to[*i as usize] = *f;
                }
                tri.iter_mut().for_each(|t| *t = t.map(|i| to[i as usize]));
                let mut keep = tri.iter().map(real);
                mat.retain(|_| keep.next().unwrap_or(true));
                tri.retain(real);
                (edges_, twice) = edges(v.len(), &tri);
            }
        }
        let edges = edges_;
        let mut plane: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::with_capacity(tri.len()));
        let mut area = Vec::with_capacity(tri.len());
        let mut slim = Vec::new();
        let mut tree = None;
        rayon::in_place_scope(|s| {
            s.spawn(|_| tree = Some(Tree::new(&v, &tri)));
            for t in &tri {
                let [a, b, c] = t.map(|i| v[i as usize]);
                let n = (b - a).cross(c - a);
                let long = a.distance_squared(b).max(b.distance_squared(c)).max(c.distance_squared(a));
                let nn = n.length_squared();
                // a thousand times longer than wide, and under a fiftieth of a millimetre wide
                if nn < 1e-6 * long * long && long > 1e-6 && nn < 4e-10 * long {
                    slim.push(area.len() as u32);
                }
                let l = nn.sqrt();
                let n = if l > 0.0 { n / l } else { Vec3::ZERO };
                plane[0].push(n.x);
                plane[1].push(n.y);
                plane[2].push(n.z);
                plane[3].push(n.dot(a));
                area.push(l / 2.0);
            }
        });
        let tree = tree.expect("the scope waits for it");
        let mut sets = Sets::new(v.len());
        for t in &tri {
            sets.join(t[0], t[1]);
            sets.join(t[1], t[2]);
        }
        let mut number = vec![NONE; v.len()];
        let mut pieces: Vec<Piece> = Vec::new();
        // by volume, by area, and the volume: from a point of the piece itself, or a pin's far from the middle is only noise
        let mut weight: Vec<([DVec3; 2], f64)> = Vec::new();
        let mut piece = Vec::with_capacity(tri.len());
        for (f, t) in tri.iter().enumerate() {
            let r = sets.root(t[0]) as usize;
            if number[r] == NONE {
                number[r] = pieces.len() as u32;
                pieces.push(Piece {
                    tris: 0, area: 0.0, volume: 0.0, lidded: 0.0, mid: Vec3::ZERO, lo: Vec3::INFINITY, hi: Vec3::NEG_INFINITY, closed: true, sheet: false,
                    vertex: t[0],
                });
                weight.push(([DVec3::ZERO; 2], 0.0));
            }
            let k = number[r] as usize;
            piece.push(k as u32);
            let p = &mut pieces[k];
            let [a, b, c] = t.map(|i| v[i as usize]);
            let from = v[p.vertex as usize];
            let [x, y, z] = [a, b, c].map(|q| (q - from).as_dvec3());
            let six = x.dot(y.cross(z));
            p.tris += 1;
            p.area += area[f];
            let (w, volume) = &mut weight[k];
            *volume += six / 6.0;
            w[0] += (x + y + z) * six;
            w[1] += (x + y + z) * area[f] as f64;
            p.lo = p.lo.min(a).min(b).min(c);
            p.hi = p.hi.max(a).max(b).max(c);
        }
        for e in &edges {
            if e.f[1] == NONE {
                pieces[piece[e.f[0] as usize] as usize].closed = false;
            }
        }
        let flip = turned(tri.len(), &edges, &area, &piece, pieces.len());
        // a volume means something only where the faces agree: the odd ones count as if they were turned back
        for f in (0..tri.len()).filter(|&f| flip[f]) {
            let k = piece[f] as usize;
            let from = v[pieces[k].vertex as usize];
            let [x, y, z] = tri[f].map(|i| (v[i as usize] - from).as_dvec3());
            let six = x.dot(y.cross(z));
            weight[k].1 -= six / 3.0;
            weight[k].0[0] -= (x + y + z) * six * 2.0;
        }
        for (p, (w, volume)) in pieces.iter_mut().zip(&weight) {
            p.volume = *volume as f32;
            // two faces back to back: hardly any thickness for its width (a wide floor of a few millimetres has some)
            p.sheet = 2.0 * p.volume.abs() / p.area.max(1e-20) < 1e-5 * p.area.sqrt();
            let mid = if p.closed && !p.sheet { w[0] / (24.0 * volume) } else { w[1] / (3.0 * p.area.max(1e-20) as f64) };
            p.mid = v[p.vertex as usize] + mid.as_vec3();
        }
        let of_block = (0..tree.blocks())
            .map(|k| {
                let ids = tree.block(k);
                let p = piece[ids[0] as usize];
                if ids.iter().all(|&i| i == NONE || piece[i as usize] == p) { p } else { NONE }
            })
            .collect();
        v.shrink_to_fit();
        let mut b = Body {
            centre, lo: -half, hi: half, v, tri, mat, plane, area, edges, piece, pieces, loops: Vec::new(), flipped: None,
            doubled: None, slivers: None, folded: None, broken, tree, of_block, inner: OnceLock::new(), wall: OnceLock::new(), mirror: OnceLock::new(),
            sides: Mutex::new(HashMap::new()),
        };
        b.loops = loops(&b);
        b.pieces.iter_mut().for_each(|p| p.lidded = p.volume);
        for l in &b.loops {
            b.pieces[l.piece as usize].lidded += l.lid;
        }
        for l in &b.loops {
            if l.rim == Rim::Border {
                b.pieces[l.piece as usize].sheet = true;
            }
        }
        // a piece whose only rims are seams is closed to the eye
        let mut open = vec![false; b.pieces.len()];
        b.loops.iter().filter(|l| l.rim != Rim::Seam).for_each(|l| open[l.piece as usize] = true);
        b.pieces.iter_mut().zip(open).for_each(|(p, o)| p.closed = !o);
        b.flipped = gather(&b, (0..flip.len()).filter(|&f| flip[f]).map(|f| f as u32));
        let mut same: Vec<u32> = twice.iter().filter(|f| *f >> 31 == 1).map(|f| f & !(1 << 31)).collect();
        same.sort_unstable();
        same.dedup();
        b.doubled = gather(&b, same.into_iter());
        if !slim.is_empty() {
            // one that lies flat beside its neighbour (a cut face in triangles) shades as the face does
            let own: std::collections::HashSet<u32> = slim.iter().copied().collect();
            let mut flat = std::collections::HashSet::new();
            for e in b.edges.iter().filter(|e| e.f[1] != NONE) {
                for (f, g) in [(e.f[0], e.f[1]), (e.f[1], e.f[0])] {
                    if own.contains(&f) && b.normal(f).dot(b.normal(g)) > 0.985 {
                        flat.insert(f);
                    }
                }
            }
            b.slivers = gather(&b, slim.into_iter().filter(|f| !flat.contains(f)));
        }
        let onto = b.edges.iter().filter(|e| e.f[1] != NONE && !e.same).filter(|e| {
            let [f, g] = e.f;
            if b.normal(f).dot(b.normal(g)) > -0.9999 || b.area[f as usize].min(b.area[g as usize]) < 1e-8 {
                return false;
            }
            let far = |f: u32| b.tri[f as usize].into_iter().find(|&c| c != e.a && c != e.b);
            // two faces on the same three points are a sheet with two sides, no fold
            far(f) != far(g) && !b.pieces[b.piece[f as usize] as usize].sheet
        });
        b.folded = gather(&b, onto.map(|e| e.f[1]).collect::<Vec<_>>().into_iter()).filter(|f| f.area > 1e-4 * b.area.iter().sum::<f32>());
        b
    }

    /// The same faces with their points elsewhere, for outlines and depth alone: points, planes, edges and the box are
    /// right; there is no tree, nothing is said of walls, rims or faults. None: a point it has is not among them.
    pub(crate) fn moved(&self, v: &[DVec3]) -> Option<Body> {
        if v.len() != self.v.len() || !v.iter().all(|p| p.is_finite()) {
            return None;
        }
        let (lo, hi) = v.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(l, h), &p| (l.min(p), h.max(p)));
        let centre = (lo + hi) / 2.0;
        let half = ((hi - lo) / 2.0).as_vec3();
        let v: Vec<Vec3> = v.iter().map(|p| (*p - centre).as_vec3()).collect();
        let mut plane: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::with_capacity(self.tri.len()));
        for t in &self.tri {
            let [a, b, c] = t.map(|i| v[i as usize]);
            let n = (b - a).cross(c - a).normalize_or_zero();
            for (p, x) in plane.iter_mut().zip([n.x, n.y, n.z, n.dot(a)]) {
                p.push(x);
            }
        }
        Some(Body {
            centre, lo: -half, hi: half, v, tri: self.tri.clone(), mat: Vec::new(), plane, area: Vec::new(), edges: self.edges.clone(),
            piece: Vec::new(), pieces: Vec::new(), loops: Vec::new(), flipped: None, doubled: None, slivers: None, folded: None, broken: 0,
            tree: Tree::new(&[], &[]), of_block: Vec::new(), inner: OnceLock::new(), wall: OnceLock::new(), mirror: OnceLock::new(),
            sides: Mutex::new(HashMap::new()),
        })
    }

    pub fn normal(&self, f: u32) -> Vec3 {
        let f = f as usize;
        Vec3::new(self.plane[0][f], self.plane[1][f], self.plane[2][f])
    }
    pub fn corners(&self, f: u32) -> [Vec3; 3] {
        self.tri[f as usize].map(|i| self.v[i as usize])
    }
    pub fn middle(&self, f: u32) -> Vec3 {
        let [a, b, c] = self.corners(f);
        (a + b + c) / 3.0
    }
    /// No rim anywhere.
    pub fn closed(&self) -> bool {
        self.pieces.iter().all(|p| p.closed)
    }
    /// Its pieces' volumes together (what overlaps counts twice), cavities taken off.
    pub fn volume(&self) -> f32 {
        self.pieces.iter().filter(|p| p.closed && !p.sheet).map(|p| p.volume).sum::<f32>().abs()
    }

    /// How many times p lies inside: 0 outside. `keep`: the faces that count.
    pub fn winding(&self, p: Vec3, keep: &dyn Fn(u32) -> bool) -> i32 {
        if p.cmplt(self.lo).any() || p.cmpgt(self.hi).any() {
            return 0;
        }
        let count = |d: Vec3| {
            let mut n = 0;
            self.tree.hits(p, d, &mut |h| {
                if keep(h.tri) {
                    n += if self.normal(h.tri).dot(d) > 0.0 { 1 } else { -1 };
                }
            });
            n
        };
        // a ray along an edge counts wrong: two that agree are believed, else a third
        let a = count(Vec3::new(0.2713, 0.5121, 0.8149));
        let b = count(Vec3::new(-0.6917, 0.3083, -0.6531));
        if a == b { a } else { count(Vec3::new(0.4361, -0.8123, 0.3873)) }
    }
    pub fn inner(&self) -> &Inner {
        once(&self.inner, || {
            let near = (0.002 * (self.hi - self.lo).length()).clamp(1e-4, 2e-3);
            let (mut sets, own) = if self.pieces.len() > 1 { within(self, near) } else { (Sets::new(1), None) };
            Inner { root: (0..self.pieces.len() as u32).map(|k| sets.root(k)).collect(), flat: own }
        })
    }
    /// Inside the form's closed pieces.
    pub fn holds(&self, p: Vec3) -> bool {
        self.winding(p, &|f| {
            let k = &self.pieces[self.piece[f as usize] as usize];
            k.closed && !k.sheet
        }) != 0
    }
    /// Whether the form has an inside at all.
    pub fn solid(&self) -> bool {
        self.pieces.iter().any(|p| p.closed && !p.sheet)
    }
}
