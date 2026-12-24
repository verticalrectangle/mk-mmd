//! Rounded edges: `bmesh.ops.bevel` and the Bevel modifier with offset width and a circular profile.
//!
//! Grade B: Blender's points within 1e-6 m or a thousandth of the width (recorded: 800 bevels of 1 to 64 segments), but for edges
//! between almost flat faces and faces that are not flat; its own order of vertices and faces.

use crate::geo::Faces;
use crate::poly::{Edges, Poly, edge_key};
use glam::{DMat3, DVec2, DVec3};
use std::collections::{HashMap, HashSet};
use std::f64::consts::{FRAC_PI_2, PI};

/// How edges are bevelled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BevelOpts {
    /// How far from the edge the new ones run, in each face.
    pub width: f64,
    pub segments: usize,
    /// Narrow the bevel so that no two meet (`clamp_overlap`; the modifier always does).
    pub clamp: bool,
}

impl BevelOpts {
    pub fn new(width: f64, segments: usize) -> BevelOpts {
        BevelOpts { width, segments, clamp: false }
    }
}

/// The edges whose two faces meet at more than `angle` radians, in Blender's order.
pub fn hard_edges(p: &Poly, angle: f64) -> Vec<[u32; 2]> {
    hard(p, &p.edges(), angle)
}

fn hard(p: &Poly, all: &Edges, angle: f64) -> Vec<[u32; 2]> {
    let normals: Vec<DVec3> = (0..p.faces.len()).map(|i| p.normal(i)).collect();
    let limit = angle.cos();
    let sharp = |e: u32| all.pair(e).is_some_and(|[a, b]| normals[a as usize].dot(normals[b as usize]) < limit);
    (0..all.ends.len() as u32).filter(|&e| sharp(e)).map(|e| all.ends[e as usize]).collect()
}

/// The Bevel modifier limited by angle: every edge whose faces meet at more than `angle` radians.
pub fn bevel_by_angle(p: &Poly, width: f64, segments: usize, angle: f64) -> Poly {
    let all = p.edges();
    let edges = hard(p, &all, angle);
    run(p, &all, &edges, BevelOpts { width, segments, clamp: true }).0
}

/// How far from an edge's other end a point that slides out along it stops, in metres (as measured in Blender).
const SHORT: f64 = 5e-5;

/// The faces round a vertex, counter-clockwise seen from outside: each is entered by its edge to `next` and left by the one to
/// `prev`, which the one after it is entered by.
struct Fan {
    /// Face, its corner here, and the vertices after and before it.
    faces: Vec<(u32, u32, u32, u32)>,
    closed: bool,
}

/// A run of faces between two bevelled edges.
struct Sector {
    /// Where the corners of its faces go.
    at: u32,
    /// The face its share of the corner patch belongs to.
    face: u32,
}

/// What a bevelled edge ends in at a vertex: segments + 1 vertices, counter-clockwise round it.
type Arc = Vec<u32>;

struct Builder<'a> {
    p: &'a Poly,
    normals: Vec<DVec3>,
    n: usize,
    v: Vec<DVec3>,
    /// (vertex, other end) -> the arc of that edge there.
    arcs: HashMap<(u32, u32), Arc>,
    /// (face, corner) -> what stands in the corner's place.
    corners: HashMap<(u32, u32), Vec<u32>>,
    /// Faces with such a corner.
    touched: Vec<bool>,
    /// Faces that close a vertex where one edge ends among many faces, and the face each belongs to.
    ends: Vec<(Vec<u32>, u32)>,
    faces: Faces,
    /// The old face every new one takes its material, shading and corner data from.
    from: Vec<u32>,
    /// A cube's corner rounded with these segments, once one is met.
    ball: Option<Vec<DVec3>>,
}

/// Bevel `edges` (vertex pairs; ones that do not have exactly two faces are left). Gives the mesh and which of its faces are new.
/// The old faces come first, in their order; the new ones take material, shading, uv and colour from the face they lie nearest to.
pub fn bevel(p: &Poly, edges: &[[u32; 2]], o: BevelOpts) -> (Poly, std::ops::Range<usize>) {
    run(p, &p.edges(), edges, o)
}

fn run(p: &Poly, all: &Edges, edges: &[[u32; 2]], o: BevelOpts) -> (Poly, std::ops::Range<usize>) {
    let wanted: HashSet<[u32; 2]> = edges.iter().map(|e| edge_key(e[0], e[1])).collect();
    let near: HashMap<[u32; 2], [u32; 2]> = (0..all.ends.len() as u32)
        .filter(|&e| wanted.contains(&all.ends[e as usize]))
        .filter_map(|e| all.pair(e).map(|f| (all.ends[e as usize], f)))
        .collect();
    let cut: HashSet<[u32; 2]> = near.keys().copied().collect();
    if cut.is_empty() || o.width <= 0.0 || o.segments == 0 {
        return (p.clone(), p.faces.len()..p.faces.len());
    }
    let fans = fans(p, &cut);
    let normals: Vec<DVec3> = (0..p.faces.len()).map(|i| p.normal(i)).collect();
    let mut b = Builder {
        p, normals, n: o.segments, v: p.v.clone(), arcs: HashMap::new(), corners: HashMap::new(), touched: vec![false; p.faces.len()], ends: Vec::new(),
        faces: Faces::with_capacity(p.faces.len(), p.faces.flat.len()), from: Vec::with_capacity(p.faces.len()), ball: None,
    };
    let width = if o.clamp { o.width.min(b.widest(&fans, &cut)) } else { o.width };
    for (v, fan) in &fans {
        b.vertex(*v, fan, &cut, width);
    }
    let made = b.old_faces(&cut);
    let first = b.faces.len();
    for (patch, face) in std::mem::take(&mut b.ends) {
        b.face(&patch, face);
    }
    b.strips(edges, &cut, &near);
    let patches = b.patches(&fans, &cut);
    for (f, face) in patches {
        b.face(&f, face);
    }
    let out = b.finish(made);
    let n = out.faces.len();
    (out, first..n)
}

/// The widest these edges can be bevelled before two bevels meet (infinite when nothing is in the way).
pub fn widest(p: &Poly, edges: &[[u32; 2]]) -> f64 {
    let all = p.edges();
    let wanted: HashSet<[u32; 2]> = edges.iter().map(|e| edge_key(e[0], e[1])).collect();
    let cut: HashSet<[u32; 2]> = (0..all.ends.len() as u32)
        .filter(|&e| wanted.contains(&all.ends[e as usize]) && all.pair(e).is_some())
        .map(|e| all.ends[e as usize])
        .collect();
    let normals: Vec<DVec3> = (0..p.faces.len()).map(|i| p.normal(i)).collect();
    let b = Builder {
        p, normals, n: 1, v: Vec::new(), arcs: HashMap::new(), corners: HashMap::new(), touched: Vec::new(), ends: Vec::new(),
        faces: Faces::default(), from: Vec::new(), ball: None,
    };
    b.widest(&fans(p, &cut), &cut)
}

/// The fans of every vertex a cut edge ends in, in rising order of vertices.
fn fans(p: &Poly, cut: &HashSet<[u32; 2]>) -> Vec<(u32, Fan)> {
    let mut place = vec![u32::MAX; p.v.len()];
    let mut ends: Vec<u32> = cut.iter().flatten().copied().collect();
    ends.sort_unstable();
    ends.dedup();
    ends.iter().enumerate().for_each(|(i, &v)| place[v as usize] = i as u32);
    let mut at: Vec<Vec<(u32, u32, u32, u32)>> = vec![Vec::with_capacity(4); ends.len()];
    for (i, f) in p.faces.iter().enumerate() {
        let n = f.len();
        for k in 0..n {
            if let Some(mine) = at.get_mut(place[f[k] as usize] as usize) {
                mine.push((i as u32, k as u32, f[(k + 1) % n], f[(k + n - 1) % n]));
            }
        }
    }
    let mut out = Vec::with_capacity(ends.len());
    for (v, mine) in ends.into_iter().zip(at) {
        // start at an open border when there is one
        let first = mine.iter().position(|a| !mine.iter().any(|b| b.3 == a.2)).unwrap_or(0);
        let mut faces = vec![mine[first]];
        let mut used = vec![false; mine.len()];
        used[first] = true;
        while let Some(i) = (0..mine.len()).find(|&i| !used[i] && mine[i].2 == faces[faces.len() - 1].3) {
            used[i] = true;
            faces.push(mine[i]);
        }
        let closed = faces.len() > 1 && faces[faces.len() - 1].3 == faces[0].2;
        out.push((v, Fan { faces, closed }));
    }
    out
}

impl Builder<'_> {
    fn dir(&self, v: u32, w: u32) -> DVec3 {
        (self.p.v[w as usize] - self.p.v[v as usize]).normalize_or_zero()
    }

    /// Where the bevelled edges enter a fan: places in its faces (face i is entered by edge i).
    fn cuts(&self, v: u32, fan: &Fan, cut: &HashSet<[u32; 2]>) -> Vec<usize> {
        (0..fan.faces.len())
            .filter(|&i| cut.contains(&edge_key(v, fan.faces[i].2)) && (fan.closed || i > 0))
            .collect()
    }

    /// The step from `v` to the point of the faces first..first + count between two bevelled edges, for width 1. An end that is
    /// no bevelled edge (None) is the border of an open fan.
    fn step(&self, v: u32, fan: &Fan, first: usize, count: usize, bevelled: [bool; 2]) -> DVec3 {
        let k = fan.faces.len();
        let (a, z) = (fan.faces[first % k], fan.faces[(first + count - 1) % k]);
        let (da, dz) = (self.dir(v, a.2), self.dir(v, z.3));
        let slide = |edge: DVec3, along: DVec3| {
            let s = edge.cross(along).length();
            (s > 1e-3).then(|| along / s)
        };
        let into = |face: u32, d: DVec3, side: f64| self.normals[face as usize].cross(d).normalize_or_zero() * side;
        let mitre = || {
            // within one face it lies in the plane of the two edges, which need not be the face's when that is not flat
            let turn = da.cross(dz);
            if count == 1 && turn.length() > 1e-3 && turn.dot(self.normals[a.0 as usize]) > 0.0 {
                return (da + dz) / turn.length();
            }
            let (na, nz) = (into(a.0, da, 1.0), into(z.0, dz, -1.0));
            (na + nz) / (1.0 + na.dot(nz)).max(0.05)
        };
        // an edge between two flat faces (from a hole's rim to the border, say) is no edge of the solid: only one that is leads
        // the point
        let flat = |i: usize| {
            let [m, n] = [i - 1, i].map(|j| self.normals[fan.faces[(first + j) % k].0 as usize]);
            m.dot(n) > 1.0 - 7e-5 // recorded: 0.60 degrees count as flat, 0.75 do not
        };
        match bevelled {
            [true, true] => {
                let mut real = (1..count).filter(|&i| !flat(i));
                let (Some(i), None) = (real.next(), real.next()) else { return mitre() };
                let along = self.dir(v, fan.faces[(first + i) % k].2);
                match (slide(da, along), slide(dz, along)) {
                    (Some(x), Some(y)) => (x + y) / 2.0,
                    (Some(x), None) | (None, Some(x)) => x,
                    _ => into(a.0, da, 1.0),
                }
            }
            [true, false] => slide(da, dz).unwrap_or_else(|| into(a.0, da, 1.0)),
            _ => slide(dz, da).unwrap_or_else(|| into(z.0, dz, -1.0)),
        }
    }

    /// The widest bevel at which no two of its edges meet: along every face edge the steps of its ends stay within it.
    fn widest(&self, fans: &[(u32, Fan)], cut: &HashSet<[u32; 2]>) -> f64 {
        let mut steps: HashMap<(u32, u32), DVec3> = HashMap::new(); // (face, corner) -> step
        for (v, fan) in fans {
            let cuts = self.cuts(*v, fan, cut);
            for (first, count, bevelled) in sectors(fan, &cuts) {
                if cuts.len() == 1 && fan.closed {
                    for (i, side) in [(first, [true, false]), (first + count - 1, [false, true])] {
                        let f = fan.faces[i % fan.faces.len()];
                        steps.insert((f.0, f.1), self.step(*v, fan, i, 1, side));
                    }
                    continue;
                }
                let s = self.step(*v, fan, first, count, bevelled);
                for i in first..first + count {
                    let f = fan.faces[i % fan.faces.len()];
                    steps.insert((f.0, f.1), s);
                }
            }
        }
        let mut widest = f64::INFINITY;
        let mut mine: Vec<u32> = steps.keys().map(|k| k.0).collect();
        mine.sort_unstable();
        mine.dedup();
        for i in mine {
            let f = &self.p.faces[i as usize];
            for k in 0..f.len() {
                let next = (k + 1) % f.len();
                let e = self.p.v[f[next] as usize] - self.p.v[f[k] as usize];
                let (len, d) = (e.length(), e.normalize_or_zero());
                let along = |k: usize, d: DVec3| steps.get(&(i, k as u32)).map_or(0.0, |s| s.dot(d));
                // how much nearer the ends come: two that slide the same way (a fold's, along its walls) never meet
                let both = along(k, d) + along(next, -d);
                if both > 1e-9 {
                    widest = widest.min(len / both);
                }
            }
        }
        widest
    }

    /// The points round a vertex, the arcs of its bevelled edges and what stands in its faces' corners.
    fn vertex(&mut self, v: u32, fan: &Fan, cut: &HashSet<[u32; 2]>, width: f64) {
        let cuts = self.cuts(v, fan, cut);
        let k = fan.faces.len();
        let at = self.p.v[v as usize];
        if cuts.is_empty() {
            return;
        }
        if cuts.len() == 1 && fan.closed {
            // the edge ends here: its two sides run out on the edges beside it
            let i = cuts[0];
            let w = fan.faces[i].2;
            let after = self.point(at + width * self.step(v, fan, i, 1, [true, false]));
            let before = if k == 2 { after } else { self.point(at + width * self.step(v, fan, i + k - 1, 1, [false, true])) };
            // among many faces it lies in the plane of its two ends and the vertex
            let arc = self.arc(v, &[w][..usize::from(k <= 3)], before, after);
            if k == 3 {
                // it lies in the face the edge runs into, slid there along the edge
                let d = self.dir(v, w);
                let n = (self.v[after as usize] - at).cross(self.v[before as usize] - at).normalize_or_zero();
                let lean = d.dot(n);
                if lean.abs() > 1e-3 {
                    for &q in &arc[1..self.n] {
                        let q = &mut self.v[q as usize];
                        *q -= d * ((*q - at).dot(n) / lean);
                    }
                }
            }
            let corner = |j: usize| (fan.faces[(i + j) % k].0, fan.faces[(i + j) % k].1);
            self.stand(corner(0), vec![after]);
            self.stand(corner(k - 1), vec![before]);
            match k {
                0..3 => {}
                3 => {
                    self.stand(corner(1), arc.clone());
                }
                _ => {
                    // the edges beyond, between the two beside it: each gets a point of its own, out by the width (or just short of
                    // its other end)
                    let mut round = vec![after];
                    for j in 2..=k - 2 {
                        let edge = self.p.v[fan.faces[(i + j) % k].2 as usize] - at;
                        let len = edge.length();
                        round.push(self.point(at + edge / len.max(1e-300) * width.min((len - SHORT).max(0.0))));
                    }
                    round.push(before);
                    for j in 1..=k - 2 {
                        self.stand(corner(j), vec![round[j], round[j - 1]]);
                    }
                    let face = fan.faces[i].0;
                    if k == 4 {
                        arc.windows(2).for_each(|a| self.ends.push((vec![a[0], a[1], round[1]], face)));
                    } else {
                        let mut end = arc.clone();
                        end.extend(&round[1..k - 2]);
                        self.ends.push((end, face));
                    }
                }
            }
            self.arcs.insert((v, w), arc);
            return;
        }
        let mut points = Vec::new();
        for (first, count, bevelled) in sectors(fan, &cuts) {
            let s = self.point(at + width * self.step(v, fan, first, count, bevelled));
            points.push(s);
            for i in first..first + count {
                let f = fan.faces[i % k];
                self.stand((f.0, f.1), vec![s]);
            }
        }
        // sector i of a closed fan starts at bevelled edge i; of an open one it ends there
        let n = points.len();
        for (i, &c) in cuts.iter().enumerate() {
            let (before, after) = if fan.closed { (points[(i + n - 1) % n], points[i]) } else { (points[i], points[i + 1]) };
            let w = fan.faces[c].2;
            let two = fan.closed && cuts.len() == 2;
            if two && i == 1 {
                let mut arc = self.arcs[&(v, fan.faces[cuts[0]].2)].clone();
                arc.reverse();
                self.arcs.insert((v, w), arc);
                continue;
            }
            // two edges share the arc, which bends about the vertex; where Blender finds no plane through the ends and the vertex (a
            // bevel of about a millimetre or less) about both edges
            let (one, other) = (self.v[before as usize] - at, self.v[after as usize] - at);
            let about = [w, fan.faces[cuts[cuts.len() - 1]].2];
            let about = match two || cuts.len() == 1 {
                false => &about[..1],
                true if two && one.cross(other).length() < 1e-6 => &about,
                true => &[],
            };
            let arc = self.arc(v, about, before, after);
            self.arcs.insert((v, w), arc);
        }
    }

    /// Put `points` in the place of a face's corner.
    fn stand(&mut self, corner: (u32, u32), points: Vec<u32>) {
        self.touched[corner.0 as usize] = true;
        self.corners.insert(corner, points);
    }

    fn point(&mut self, p: DVec3) -> u32 {
        self.v.push(p);
        self.v.len() as u32 - 1
    }

    /// A rounded end at `v`, from `a` to `b`: a quarter turn that leaves both along the faces, so it bends about the edges to `about`
    /// themselves, or about the vertex when none is named (two bevelled edges share the arc).
    fn arc(&mut self, v: u32, about: &[u32], a: u32, b: u32) -> Arc {
        if a == b {
            return vec![a; self.n + 1];
        }
        let (pa, pb, at) = (self.v[a as usize], self.v[b as usize], self.p.v[v as usize]);
        let on = |w: &u32| {
            let d = self.dir(v, *w);
            d * ((pa - at).dot(d) + (pb - at).dot(d)) / 2.0
        };
        let middle = at + about.iter().map(on).sum::<DVec3>() / about.len().max(1) as f64;
        let c = pa + pb - middle;
        let mut out = vec![a];
        for i in 1..self.n {
            let (s, t) = (FRAC_PI_2 * i as f64 / self.n as f64).sin_cos();
            out.push(self.point(c + (pa - c) * t + (pb - c) * s));
        }
        out.push(b);
        out
    }

    fn face(&mut self, corners: &[u32], from: u32) {
        let mut f: Vec<u32> = Vec::with_capacity(corners.len());
        for &c in corners {
            if f.last() != Some(&c) {
                f.push(c);
            }
        }
        while f.len() > 1 && f[0] == f[f.len() - 1] {
            f.pop();
        }
        if f.len() > 2 {
            self.faces.push(f);
            self.from.push(from);
        }
    }

    /// The old faces with their corners replaced. Answers the sharp edges they carry on.
    fn old_faces(&mut self, cut: &HashSet<[u32; 2]>) -> HashSet<[u32; 2]> {
        let mut sharp = HashSet::new();
        for i in 0..self.p.faces.len() {
            let f = &self.p.faces[i];
            self.from.push(i as u32);
            if !self.touched[i] {
                self.faces.push(f.iter().copied());
                if !self.p.sharp.is_empty() {
                    let all = (0..f.len()).map(|k| edge_key(f[k], f[(k + 1) % f.len()]));
                    sharp.extend(all.filter(|e| self.p.sharp.contains(e)));
                }
                continue;
            }
            let mut ring = Vec::with_capacity(f.len() + 2);
            let mut ends = Vec::with_capacity(f.len());
            for (k, &v) in f.iter().enumerate() {
                let start = ring.len();
                match self.corners.get(&(i as u32, k as u32)) {
                    Some(c) => ring.extend_from_slice(c),
                    None => ring.push(v),
                }
                ends.push((ring[start], ring[ring.len() - 1]));
            }
            for k in 0..f.len() {
                let next = (k + 1) % f.len();
                let e = edge_key(f[k], f[next]);
                if self.p.sharp.contains(&e) && !cut.contains(&e) {
                    sharp.insert(edge_key(ends[k].1, ends[next].0));
                }
            }
            self.faces.push(ring);
        }
        sharp
    }

    /// The rounded edges.
    fn strips(&mut self, edges: &[[u32; 2]], cut: &HashSet<[u32; 2]>, near: &HashMap<[u32; 2], [u32; 2]>) {
        let mut done = HashSet::with_capacity(edges.len());
        for e in edges {
            let e = edge_key(e[0], e[1]);
            if !cut.contains(&e) || !done.insert(e) {
                continue;
            }
            let [v, w] = e;
            let (Some(a), Some(b)) = (self.arcs.get(&(v, w)).cloned(), self.arcs.get(&(w, v)).cloned()) else { continue };
            // the face that runs v -> w lies after the arc at v
            let runs = |f: u32| {
                let f = &self.p.faces[f as usize];
                (0..f.len()).any(|k| f[k] == v && f[(k + 1) % f.len()] == w)
            };
            let [x, y] = near[&e];
            let (before, after) = if runs(x) { (y, x) } else { (x, y) };
            for t in 0..self.n {
                let from = if 2 * t + 1 < self.n || (2 * t + 1 == self.n && before < after) { before } else { after };
                self.face(&[a[t + 1], a[t], b[self.n - t], b[self.n - t - 1]], from);
            }
        }
    }

    /// The faces that fill the corners where three or more bevelled edges meet.
    fn patches(&mut self, fans: &[(u32, Fan)], cut: &HashSet<[u32; 2]>) -> Vec<(Vec<u32>, u32)> {
        let mut out = Vec::new();
        for (v, fan) in fans {
            let cuts = self.cuts(*v, fan, cut);
            if !fan.closed || cuts.len() < 3 {
                continue;
            }
            // side i runs from sector i to the next one
            let k = cuts.len();
            let sides: Vec<Arc> = (0..k).map(|i| self.arcs[&(*v, fan.faces[cuts[(i + 1) % k]].2)].clone()).collect();
            let sectors: Vec<Sector> =
                (0..k).map(|i| Sector { at: sides[i][0], face: fan.faces[cuts[i]].0 }).collect();
            // how far each edge turns, outwards or inwards
            let turns: Vec<f64> = cuts.iter().map(|&c| {
                let [a, b] = [c + fan.faces.len() - 1, c].map(|i| self.normals[fan.faces[i % fan.faces.len()].0 as usize]);
                a.cross(b).dot(self.dir(*v, fan.faces[c].2)).atan2(a.dot(b))
            }).collect();
            self.patch(*v, &sectors, &sides, &turns, &mut out);
        }
        out
    }

    /// Fill the ring of arcs round `v`: each sector gets a square grid from its point to the middle.
    fn patch(&mut self, v: u32, sectors: &[Sector], sides: &[Arc], turns: &[f64], out: &mut Vec<(Vec<u32>, u32)>) {
        let (k, n) = (sectors.len(), self.n);
        let h = n / 2;
        if n == 1 {
            out.push((sectors.iter().map(|s| s.at).collect(), sectors[0].face));
            return;
        }
        let corner = self.p.v[v as usize];
        let point: Vec<DVec3> = sectors.iter().map(|s| self.v[s.at as usize]).collect();
        let net = if boxed(turns) {
            // the ball's corner bent to this one: its axes end in the sectors' points, its cube's corner in the vertex
            let centre = (point[0] + point[1] + point[2] - corner) / 2.0;
            let unit = self.ball.get_or_insert_with(|| ball_corner(n));
            let axes = [0, 1, 2].map(|s| point[s] - centre);
            let bent = |s: usize| {
                let (a, b, c) = (axes[s], axes[(s + 1) % 3], axes[(s + 2) % 3]);
                unit.iter().map(move |u| centre + a * u.x + b * u.y + c * u.z)
            };
            (0..3).flat_map(bent).collect()
        } else {
            let rims: Vec<Quarter> = (0..k)
                .map(|s| {
                    let (a, b, half) = (point[s], point[(s + 1) % k], self.v[sides[s][h.max(1)] as usize]);
                    let (sin, cos) = (FRAC_PI_2 * h.max(1) as f64 / n as f64).sin_cos();
                    Quarter { a, b, c: (half - a * cos - b * sin) / (1.0 - cos - sin) }
                })
                .collect();
            let full = fullness(n);
            corner_net(&rims, n, point.iter().sum::<DVec3>() / k as f64 * (1.0 - full) + corner * full)
        };
        let place = |s: usize, i: usize, j: usize| net[(s * (h + 1) + i) * (h + 1) + j];
        for s in (0..k).filter(|&s| sides[s][0] != sides[s][n]) {
            for i in 1..n {
                self.v[sides[s][i] as usize] = if i <= h { place(s, i, 0) } else { place((s + 1) % k, 0, n - i) };
            }
        }
        // grid[s][(i, j)]: i steps towards the next sector, j towards the one before
        let mut grid = vec![vec![0u32; (h + 1) * (h + 1)]; k];
        let even = n % 2 == 0;
        for s in 0..k {
            for i in 0..=h {
                for j in 0..=h {
                    grid[s][i * (h + 1) + j] = if j == 0 {
                        sides[s][i]
                    } else if i == 0 {
                        sides[(s + k - 1) % k][n - j]
                    } else if even && i == h && j == h && s > 0 {
                        grid[0][h * (h + 1) + h]
                    } else if even && j == h && s > 0 {
                        grid[s - 1][h * (h + 1) + i] // the spoke it shares with the sector before
                    } else if even && i == h && s + 1 == k {
                        grid[0][j * (h + 1) + h]
                    } else {
                        self.point(place(s, i, j))
                    };
                }
            }
        }
        let at = |s: usize, i: usize, j: usize| grid[s % k][i * (h + 1) + j];
        for (s, sector) in sectors.iter().enumerate() {
            for i in 0..h {
                for j in 0..h {
                    out.push((vec![at(s, i, j), at(s, i + 1, j), at(s, i + 1, j + 1), at(s, i, j + 1)], sector.face));
                }
            }
            if !even {
                for j in 0..h {
                    out.push((vec![at(s, h, j), at(s + 1, j, h), at(s + 1, j + 1, h), at(s, h, j + 1)], sector.face));
                }
            }
        }
        if !even {
            out.push(((0..k).map(|s| at(s, h, h)).collect(), sectors[0].face));
        }
    }

    /// The mesh, its new faces' data taken from the faces they came from: uv carried on as it runs over that face.
    fn finish(self, sharp: HashSet<[u32; 2]>) -> Poly {
        let p = self.p;
        let mut out = Poly {
            v: self.v,
            mat: self.from.iter().map(|&f| p.mat[f as usize]).collect(),
            smooth: self.from.iter().map(|&f| p.smooth[f as usize]).collect(),
            faces: self.faces,
            sharp,
            ..Default::default()
        };
        if let Some(uv) = &p.uv {
            let mut maps: HashMap<u32, (DVec3, DMat3, DVec2, DVec2, DVec2)> = HashMap::new();
            let mut all = Vec::with_capacity(out.faces.flat.len());
            for (i, f) in out.faces.iter().enumerate() {
                let from = self.from[i];
                let (o, inverse, uv0, du, dv) =
                    *maps.entry(from).or_insert_with(|| plane_map(p, from as usize, &uv[p.faces.span(from as usize)]));
                all.extend(f.iter().map(|&c| {
                    let q = inverse * (out.v[c as usize] - o);
                    uv0 + du * q.x + dv * q.y
                }));
            }
            out.uv = Some(all);
        }
        if let Some(colour) = &p.colour {
            // the corner nearest to it
            let mut all = Vec::with_capacity(out.faces.flat.len());
            for (i, f) in out.faces.iter().enumerate() {
                let from = self.from[i] as usize;
                let (own, at) = (&p.faces[from], p.faces.span(from).start);
                all.extend(f.iter().map(|&c| {
                    let d = |k: usize| (p.v[own[k] as usize] - out.v[c as usize]).length_squared();
                    let k = (0..own.len()).fold(0, |best, k| if d(k) < d(best) { k } else { best });
                    colour[at + k]
                }));
            }
            out.colour = Some(all);
        }
        out.compact();
        out
    }
}

/// How uv runs over a face: an origin, the inverse of its frame, and the uv there and along its two axes.
fn plane_map(p: &Poly, face: usize, uv: &[DVec2]) -> (DVec3, DMat3, DVec2, DVec2, DVec2) {
    let f = &p.faces[face];
    let at = |k: usize| p.v[f[k] as usize];
    // the corner pair that spans the most
    let (mut best, mut pair) = (0.0, (1, 2));
    for a in 1..f.len() {
        for b in a + 1..f.len() {
            let area = (at(a) - at(0)).cross(at(b) - at(0)).length();
            if area > best {
                (best, pair) = (area, (a, b));
            }
        }
    }
    let (x, y) = (at(pair.0) - at(0), at(pair.1) - at(0));
    if best <= 0.0 {
        return (at(0), DMat3::ZERO, uv[0], DVec2::ZERO, DVec2::ZERO);
    }
    (at(0), DMat3::from_cols(x, y, x.cross(y)).inverse(), uv[0], uv[pair.0] - uv[0], uv[pair.1] - uv[0])
}

/// The runs of faces between the bevelled edges of a fan: (first face, how many, is each end a bevelled edge).
fn sectors(fan: &Fan, cuts: &[usize]) -> Vec<(usize, usize, [bool; 2])> {
    let k = fan.faces.len();
    if fan.closed {
        return (0..cuts.len())
            .map(|i| {
                let next = if i + 1 < cuts.len() { cuts[i + 1] } else { cuts[0] + k };
                (cuts[i], next - cuts[i], [true, true])
            })
            .collect();
    }
    let ends: Vec<usize> = [0].into_iter().chain(cuts.iter().copied()).chain([k]).collect();
    ends.windows(2).enumerate().map(|(i, w)| (w[0], w[1] - w[0], [i > 0, i + 2 < ends.len()])).collect()
}

/// Whether a corner is near enough a box's to be rounded as one: three edges that all turn outwards, or all inwards, each by 45 to
/// 135 degrees, together by 225 to 315.
fn boxed(turns: &[f64]) -> bool {
    let sum = turns.iter().sum::<f64>().abs().to_degrees();
    turns.len() == 3 && (225.0..=315.0).contains(&sum) && turns.iter().all(|t| (45.0..=135.0).contains(&(t * turns[0].signum()).to_degrees()))
}

/// A quarter turn from `a` to `b` round `c`, as an ellipse when they do not stand square.
struct Quarter {
    a: DVec3,
    b: DVec3,
    c: DVec3,
}

impl Quarter {
    /// Step i of n.
    fn at(&self, i: usize, n: usize) -> DVec3 {
        let (sin, cos) = (FRAC_PI_2 * i as f64 / n as f64).sin_cos();
        self.c + (self.a - self.c) * cos + (self.b - self.c) * sin
    }

    /// Where the points of n steps lie among those of `fine`: at the same share of the length. In steps of the finer one.
    fn places(&self, n: usize, fine: usize) -> Vec<f64> {
        let lengths = |n: usize| {
            let mut sum = 0.0;
            let mut last = self.a;
            let mut out = vec![0.0; n + 1];
            for (i, o) in out.iter_mut().enumerate().skip(1) {
                let p = self.at(i, n);
                sum += p.distance(last);
                (*o, last) = (sum, p);
            }
            out.iter_mut().for_each(|x| *x /= sum.max(1e-300));
            out
        };
        let far = lengths(fine);
        let mut k = 0;
        lengths(n)
            .into_iter()
            .map(|x| {
                while k + 1 < fine && far[k + 1] < x {
                    k += 1;
                }
                k as f64 + ((x - far[k]) / (far[k + 1] - far[k]).max(1e-300)).min(1.0)
            })
            .collect()
    }
}

/// A corner's surface while it is divided: k sectors of (h + 1)^2 points, i steps along the sector's own rim, j along the one before.
struct Net {
    k: usize,
    h: usize,
    p: Vec<DVec3>,
}

impl Net {
    fn place(&self, s: usize, i: usize, j: usize) -> usize {
        (s * (self.h + 1) + i) * (self.h + 1) + j
    }

    /// The point (i, j) of sector s; one step over the middle line it is the next sector's or the one's before.
    fn at(&self, s: usize, i: usize, j: usize) -> DVec3 {
        let h = self.h;
        self.p[if i > h {
            self.place((s + 1) % self.k, j, 2 * h - i)
        } else if j > h {
            self.place((s + self.k - 1) % self.k, 2 * h - j, i)
        } else {
            self.place(s, i, j)
        }]
    }

    fn face(&self, s: usize, i: usize, j: usize) -> DVec3 {
        (self.at(s, i, j) + self.at(s, i + 1, j) + self.at(s, i, j + 1) + self.at(s, i + 1, j + 1)) / 4.0
    }

    /// Twice as many steps: Catmull and Clark's surface inside (with Sabin's weights where the sectors meet), the rims themselves on
    /// the border. The rims' points as far as their middle are pulled out first, by what the division takes back.
    fn divide(mut self, rims: &[Quarter]) -> Net {
        let (k, h) = (self.k, self.h);
        for (s, rim) in rims.iter().enumerate() {
            for i in 1..=h {
                let p = (rim.at(i, 2 * h) * 4.0 - (rim.at(i - 1, 2 * h) + rim.at(i + 1, 2 * h)) / 2.0) / 3.0;
                let here = self.place(s, i, 0);
                self.p[here] = p;
                if i == h {
                    let there = self.place((s + 1) % k, 0, h);
                    self.p[there] = p;
                }
            }
        }
        let middle = {
            let mean = |f: &dyn Fn(usize) -> DVec3| (0..k).map(f).sum::<DVec3>() / k as f64;
            let edges = mean(&|s| (self.at(s, h, h) + self.at(s, h, h - 1) + self.face(s, h - 1, h - 1) + self.face(s, h, h - 1)) / 4.0);
            edges + (self.at(0, h, h) - mean(&|s| self.face(s, h - 1, h - 1))) * sabin(k)
        };
        let mut out = Net { k, h: 2 * h, p: Vec::with_capacity(k * (2 * h + 1) * (2 * h + 1)) };
        for s in 0..k {
            for a in 0..=2 * h {
                for b in 0..=2 * h {
                    let (i, j) = (a / 2, b / 2);
                    out.p.push(match (a % 2, b % 2) {
                        _ if b == 0 => rims[s].at(a, 4 * h),
                        _ if a == 0 => rims[(s + k - 1) % k].at(4 * h - b, 4 * h),
                        (1, 1) => self.face(s, i, j),
                        (1, _) => (self.at(s, i, j) + self.at(s, i + 1, j) + self.face(s, i, j - 1) + self.face(s, i, j)) / 4.0,
                        (_, 1) => (self.at(s, i, j) + self.at(s, i, j + 1) + self.face(s, i - 1, j) + self.face(s, i, j)) / 4.0,
                        _ if i == h && j == h => middle,
                        _ => {
                            let faces = self.face(s, i - 1, j - 1) + self.face(s, i, j - 1) + self.face(s, i - 1, j) + self.face(s, i, j);
                            let ends = self.at(s, i - 1, j) + self.at(s, i + 1, j) + self.at(s, i, j - 1) + self.at(s, i, j + 1);
                            (faces + ends) / 16.0 + self.at(s, i, j) / 2.0
                        }
                    });
                }
            }
        }
        out
    }
}

/// How much of the middle stays where it is when k sectors divide: Sabin's weight for a bounded bend there.
fn sabin(k: usize) -> f64 {
    let c = (PI / k as f64).cos();
    // the one real root of x^3 + (4 c^2 - 3) x - 2 c
    let mut x = 2.0;
    for _ in 0..40 {
        x -= (x * x * x + (4.0 * c * c - 3.0) * x - 2.0 * c) / (3.0 * x * x + 4.0 * c * c - 3.0);
    }
    (c * x + 2.0 * c * c - 1.0) / (x * x * (c * x + 1.0))
}

/// The surface between the rims of a rounded corner, n steps to a rim: divided from one point in the middle to the next power of
/// two, then drawn with n steps, each at the share of its rim's length it had. The points of every sector's grid, sector by sector,
/// i along its own rim, j along the one before.
fn corner_net(rims: &[Quarter], n: usize, middle: DVec3) -> Vec<DVec3> {
    let (k, h) = (rims.len(), n / 2);
    let mut net = Net { k, h: 1, p: Vec::with_capacity(4 * k) };
    for s in 0..k {
        net.p.extend([rims[s].a, rims[(s + k - 1) % k].at(1, 2), rims[s].at(1, 2), middle]);
    }
    while net.h == 1 || net.h * 2 < n {
        net = net.divide(rims);
    }
    let fine = 2 * net.h;
    if fine == n {
        return net.p;
    }
    let places: Vec<Vec<f64>> = rims.iter().map(|r| if n == 2 { vec![0.0, 2.0, 4.0] } else { r.places(n, fine) }).collect();
    let mut out = vec![DVec3::ZERO; k * (h + 1) * (h + 1)];
    let at = |s: usize, i: usize, j: usize| (s * (h + 1) + i) * (h + 1) + j;
    for s in 0..k {
        for i in 0..=h {
            for j in 0..=h {
                if n % 2 == 0 && j == h {
                    continue; // on the line shared with the sector before, which gives it
                }
                let (x, y) = (places[s][i], fine as f64 - places[(s + k - 1) % k][n - j]);
                let (a, b) = (x as usize, y as usize);
                let (u, v) = (x - a as f64, y - b as f64);
                let row = |b: usize| if u > 0.0 { net.at(s, a, b).lerp(net.at(s, a + 1, b), u) } else { net.at(s, a, b) };
                out[at(s, i, j)] = if v > 0.0 { row(b).lerp(row(b + 1), v) } else { row(b) };
            }
        }
    }
    if n % 2 == 0 {
        for s in 0..k {
            for i in 0..h {
                out[at(s, i, h)] = out[at((s + k - 1) % k, h, i)];
            }
            out[at(s, h, h)] = net.at(0, net.h, net.h);
        }
    }
    out
}

/// A sector's grid on a cube's corner rounded with n steps: on the unit sphere, x along the sector's own axis, y the next one's, z
/// the one's before.
fn ball_corner(n: usize) -> Vec<DVec3> {
    let axes = [DVec3::X, DVec3::Y, DVec3::Z];
    let rims = [0, 1, 2].map(|s| Quarter { a: axes[s], b: axes[(s + 1) % 3], c: DVec3::ZERO });
    let mut net = corner_net(&rims, n, DVec3::splat(1.4 / 3f64.sqrt()));
    net.truncate((n / 2 + 1) * (n / 2 + 1));
    net.iter_mut().for_each(|p| *p = p.normalize());
    net
}

/// How far the point a corner's surface begins with lies from the middle of its sectors' points towards the corner itself. Blender's
/// numbers, measured for 2 to 32 steps.
fn fullness(n: usize) -> f64 {
    const FEW: [f64; 10] = [0.559, 0.642, 0.551, 0.646, 0.624, 0.646, 0.619, 0.647, 0.639, 0.647];
    match n {
        0..12 => FEW[n.max(2) - 2],
        _ if n % 2 == 0 => 0.5987 - 3e-6 * n as f64,
        _ => 0.57575 + 1.52e-4 * n as f64,
    }
}
