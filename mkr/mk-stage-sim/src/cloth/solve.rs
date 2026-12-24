//! A garment's cloth copy simulated: extended position-based dynamics (small steps, a few sweeps each), in the world.
//!
//! The copy's rest lengths are those of its goal (where the armature carries it) on every frame, so a pose never strains it.
//! What is pinned rides its goal, the rest is pulled toward it by its hold, falls, and is kept off the body's skin, which rubs.
//! The table's numbers are per vertex and per mean edge: a spring of stiffness `k` over cloth of mean edge `l` pulls `k / l` N/m,
//! times [`TIGHT`] or [`HELD`], set so that a garment trails its goal as far as it does in Blender's cloth with the same numbers.
//!
//! Springs are taken one after another and contacts each for itself: the same input gives the same bits on any machine.

use glam::DVec3;
use mk_base::xf::{BVHTree, Hit, Vector3};
use rayon::prelude::*;
use serde_json::{Value, json};

/// The cloth's numbers (`[cloth.<cast>]`, over the garment's own in rig.json).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Small steps a frame.
    pub quality: f64,
    /// kg a vertex.
    pub mass: f64,
    pub tension: f64,
    pub shear: f64,
    pub bending: f64,
    pub air: f64,
    /// The gap it keeps off the body (m).
    pub distance: f64,
    /// How much the free cloth is held where the armature carries it.
    pub hold: f64,
    /// How hard what is held is pulled back there.
    pub grip: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { quality: 8.0, mass: 0.3, tension: 10.0, shear: 5.0, bending: 0.5, air: 1.0, distance: 0.003, hold: 0.3, grip: 1.0 }
    }
}

/// What a spring's stiffness counts for against stretching and shearing, and a hold's. Cloth that hardly stretches and is held
/// loosely creases where it has too much length; the other way round it lies smooth like rubber.
const TIGHT: f64 = 300.0;
const HELD: f64 = 24.0;
/// How often a small step goes over the springs against stretching and shearing.
const SWEEPS: usize = 6;
/// How much of its speed against what it follows (its rest length, its goal) a spring or a hold loses, in seconds of its own
/// stiffness.
const DAMPING: f64 = 0.01;
/// The body's own thickness (m), beside the cloth's `distance`.
const SKIN: f64 = 0.001;
/// How far (m) from the skin a vertex looks for it, how deep inside it is still brought back out, and so how far it may go in
/// a small step beside its goal.
const NEAR: f64 = 0.02;
/// The share of the push off the skin that rubbing may take of the slide along it.
const FRICTION: f64 = 0.5;
/// m/s² down.
const GRAVITY: f64 = 9.81;

/// Faces of `k` corners each (3 or 4), one after another.
#[derive(Clone, Debug, Default)]
pub struct Faces {
    pub k: usize,
    pub corners: Vec<u32>,
}

impl Faces {
    pub fn iter(&self) -> impl Iterator<Item = &[u32]> {
        self.corners.chunks_exact(self.k)
    }

    /// Its edges, each once (low, high), in order.
    pub fn edges(&self) -> Vec<[u32; 2]> {
        let mut out: Vec<[u32; 2]> = self.iter().flat_map(|f| (0..f.len()).map(move |i| pair(f[i], f[(i + 1) % f.len()]))).collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Triangles, a quad cut on its first diagonal.
    pub fn triangles(&self) -> Vec<[u32; 3]> {
        self.iter().flat_map(|f| (1..f.len() - 1).map(move |i| [f[0], f[i], f[i + 1]])).collect()
    }
}

fn pair(a: u32, b: u32) -> [u32; 2] {
    [a.min(b), a.max(b)]
}

/// Points of `n` vertices on every frame, frame after frame.
#[derive(Clone, Debug, Default)]
pub struct Frames {
    pub n: usize,
    pub at: Vec<DVec3>,
}

impl Frames {
    pub fn frame(&self, f: usize) -> &[DVec3] {
        &self.at[f * self.n..][..self.n]
    }

    pub fn len(&self) -> usize {
        self.at.len() / self.n.max(1)
    }

    pub fn is_empty(&self) -> bool {
        self.at.is_empty()
    }
}

/// What is simulated, over the build's frames in the world.
pub struct Cloth<'a> {
    pub faces: &'a Faces,
    /// Each vertex's share the armature carries; from 1 on it rides its goal.
    pub pins: &'a [f32],
    /// Each vertex's own hold, at least.
    pub holds: &'a [f32],
    pub collides: &'a [u8],
    /// Vertices of different panels sewn to each other: held as far apart as their goals are, as an edge is.
    pub seams: &'a [[u32; 2]],
    pub goal: &'a Frames,
    pub body: &'a Frames,
    pub skin: &'a [[u32; 3]],
    pub fps: f64,
}

/// Springs of one kind: their ends, how long each is at rest at a frame's start and end, and how much each gives (1 / N/m).
struct Springs {
    ends: Vec<[u32; 2]>,
    rests: Vec<[f64; 2]>,
    gives: f64,
}

/// The pairs that stand across each inner edge: two triangles' far corners, a strip of quads' next corners along.
fn across(faces: &Faces) -> Vec<[u32; 2]> {
    let mut sides: Vec<([u32; 2], [u32; 2])> = Vec::new(); // the edge, and what follows its low and high ends in the face
    for f in faces.iter() {
        let n = f.len();
        for i in 0..n {
            let (a, b) = (f[i], f[(i + 1) % n]);
            let (by_a, by_b) = (f[(i + n - 1) % n], f[(i + 2) % n]);
            sides.push((pair(a, b), if a < b { [by_a, by_b] } else { [by_b, by_a] }));
        }
    }
    sides.sort_unstable();
    let mut out: Vec<[u32; 2]> = sides
        .windows(2)
        .filter(|w| w[0].0 == w[1].0)
        .flat_map(|w| [0, 1].map(|k| pair(w[0].1[k], w[1].1[k])))
        .filter(|p| p[0] != p[1])
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// The nearest point of a triangle and its shares of the corners.
fn nearest(p: DVec3, t: [DVec3; 3]) -> (DVec3, [f64; 3]) {
    let [a, b, c] = t;
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    let at = |w: [f64; 3]| (a * w[0] + b * w[1] + c * w[2], w);
    if d1 <= 0.0 && d2 <= 0.0 {
        return at([1.0, 0.0, 0.0]);
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return at([0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return at([1.0 - v, v, 0.0]);
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return at([0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return at([1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return at([0.0, 1.0 - w, w]);
    }
    let s = 1.0 / (va + vb + vc);
    at([va * s, vb * s, vc * s])
}

/// Vertex normals of triangles (weighted by area), and which triangles have a side on the skin's open edge.
pub fn normals(p: &[DVec3], t: &[[u32; 3]]) -> Vec<DVec3> {
    let mut out = vec![DVec3::ZERO; p.len()];
    for t in t {
        let [a, b, c] = t.map(|i| p[i as usize]);
        let n = (b - a).cross(c - a);
        t.iter().for_each(|&i| out[i as usize] += n);
    }
    out.iter().map(|n| n.normalize_or_zero()).collect()
}

fn rim(t: &[[u32; 3]]) -> Vec<bool> {
    let side = |t: &[u32; 3], k: usize| pair(t[k], t[(k + 1) % 3]);
    let mut all: Vec<[u32; 2]> = t.iter().flat_map(|t| (0..3).map(move |k| side(t, k))).collect();
    all.sort_unstable();
    let once = |e: [u32; 2]| all.partition_point(|x| *x <= e) - all.partition_point(|x| *x < e) == 1;
    t.iter().map(|t| (0..3).any(|k| once(side(t, k)))).collect()
}

/// The skin's triangles in a grid of [`NEAR`]-sized cells, each in every cell its box, that much wider, touches.
struct Grid {
    lo: DVec3,
    size: [usize; 3],
    starts: Vec<u32>,
    held: Vec<u32>,
}

impl Grid {
    fn cell(&self, p: DVec3) -> Option<usize> {
        let c = ((p - self.lo) / NEAR).floor();
        let inside = c.cmpge(DVec3::ZERO).all() && c.x < self.size[0] as f64 && c.y < self.size[1] as f64 && c.z < self.size[2] as f64;
        inside.then(|| (c.z as usize * self.size[1] + c.y as usize) * self.size[0] + c.x as usize)
    }

    fn new(p: &[DVec3], t: &[[u32; 3]]) -> Grid {
        let boxes: Vec<(DVec3, DVec3)> = t
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| p[i as usize]);
                (a.min(b).min(c) - NEAR, a.max(b).max(c) + NEAR)
            })
            .collect();
        let lo = boxes.iter().fold(DVec3::INFINITY, |m, b| m.min(b.0));
        let hi = boxes.iter().fold(DVec3::NEG_INFINITY, |m, b| m.max(b.1));
        if boxes.is_empty() || !(hi - lo).is_finite() {
            return Grid { lo: DVec3::ZERO, size: [0; 3], starts: vec![0], held: Vec::new() };
        }
        let size = ((hi - lo) / NEAR).floor().to_array().map(|x| x as usize + 1);
        let mut grid = Grid { lo, size, starts: vec![0; size.iter().product::<usize>() + 1], held: Vec::new() };
        let each = |put: &mut dyn FnMut(usize, u32)| {
            for (i, (a, b)) in boxes.iter().enumerate() {
                let [a, b] = [a, b].map(|p| ((*p - lo) / NEAR).floor().to_array().map(|x| x as usize));
                for z in a[2]..=b[2].min(size[2] - 1) {
                    for y in a[1]..=b[1].min(size[1] - 1) {
                        for x in a[0]..=b[0].min(size[0] - 1) {
                            put((z * size[1] + y) * size[0] + x, i as u32);
                        }
                    }
                }
            }
        };
        each(&mut |c, _| grid.starts[c + 1] += 1);
        for c in 1..grid.starts.len() {
            grid.starts[c] += grid.starts[c - 1];
        }
        let mut next = grid.starts.clone();
        grid.held = vec![0; *grid.starts.last().expect("one at least") as usize];
        each(&mut |c, i| {
            grid.held[next[c] as usize] = i;
            next[c] += 1;
        });
        grid
    }

    fn near(&self, p: DVec3) -> &[u32] {
        self.cell(p).map_or(&[], |c| &self.held[self.starts[c] as usize..self.starts[c + 1] as usize])
    }
}

/// The cloth on every frame, from its goal at rest on the first.
pub fn simulate(c: &Cloth, s: &Settings) -> Frames {
    let n = c.goal.n;
    let frames = c.goal.len();
    let mut out = Frames { n, at: Vec::with_capacity(c.goal.at.len()) };
    if frames == 0 || n == 0 {
        return out;
    }
    let edges = c.faces.edges();
    let first = c.goal.frame(0);
    let mean = edges.iter().map(|e| first[e[0] as usize].distance(first[e[1] as usize])).sum::<f64>() / edges.len().max(1) as f64;
    let mean = mean.max(1e-6);
    let pinned: Vec<bool> = c.pins.iter().map(|p| *p >= 1.0).collect();
    let loose = |e: &[u32; 2]| !(pinned[e[0] as usize] && pinned[e[1] as usize]);
    let springs = |mut ends: Vec<[u32; 2]>, stiffness: f64| {
        ends.retain(loose);
        let rests = ends.iter().map(|e| [first[e[0] as usize].distance(first[e[1] as usize]); 2]).collect();
        Springs { ends, rests, gives: mean / stiffness.max(1e-9) }
    };
    let diagonals: Vec<[u32; 2]> = if c.faces.k == 4 { c.faces.iter().flat_map(|f| [pair(f[0], f[2]), pair(f[1], f[3])]).collect() } else { Vec::new() };
    let sewn = [edges.as_slice(), c.seams].concat();
    let mut kinds = [springs(across(c.faces), s.bending), springs(diagonals, s.shear * TIGHT), springs(sewn, s.tension * TIGHT)];
    let mut pushed = kinds.each_ref().map(|k| vec![0.0; k.ends.len()]);
    let light: Vec<f64> = pinned.iter().map(|p| if *p { 0.0 } else { 1.0 / s.mass.max(1e-6) }).collect();
    let held: Vec<f64> = c
        .pins
        .iter()
        .zip(c.holds)
        .map(|(p, h)| {
            let p = f64::from(*p);
            (p + (1.0 - p) * f64::from(*h).max(s.hold)) * s.grip * HELD / mean
        })
        .collect();
    let touching: Vec<usize> = (0..n).filter(|&i| !pinned[i] && c.collides[i] > 0).collect();
    let open = rim(c.skin);
    let gap = s.distance + SKIN;

    let steps = s.quality.max(4.0).round() as usize;
    let dt = 1.0 / (c.fps * steps as f64);
    let slowed = (-0.1 * s.air.max(0.0) * dt / s.mass.max(1e-6)).exp();
    let mut x = first.to_vec();
    let mut was = x.clone();
    let mut v = vec![DVec3::ZERO; n];
    let (mut goal, mut body, mut body_was) = (first.to_vec(), c.body.frame(0).to_vec(), c.body.frame(0).to_vec());
    let mut goal_was = goal.clone();
    let mut freed: Vec<DVec3> = Vec::with_capacity(touching.len());
    out.at.extend_from_slice(&x);
    let between = |to: &mut [DVec3], a: &[DVec3], b: &[DVec3], t: f64| {
        to.iter_mut().zip(a.iter().zip(b)).for_each(|(o, (a, b))| *o = a.lerp(*b, t));
    };
    for f in 1..frames {
        let ([g0, g1], [b0, b1]) = ([c.goal.frame(f - 1), c.goal.frame(f)], [c.body.frame(f - 1), c.body.frame(f)]);
        for kind in &mut kinds {
            for (r, e) in kind.rests.iter_mut().zip(&kind.ends) {
                *r = [r[1], g1[e[0] as usize].distance(g1[e[1] as usize])];
            }
        }
        for k in 0..steps {
            let t = (k + 1) as f64 / steps as f64;
            std::mem::swap(&mut goal, &mut goal_was);
            between(&mut goal, g0, g1, t);
            std::mem::swap(&mut body, &mut body_was);
            between(&mut body, b0, b1, t);
            for i in 0..n {
                was[i] = x[i];
                if pinned[i] {
                    x[i] = goal[i];
                } else {
                    v[i].z -= GRAVITY * dt;
                    v[i] *= slowed;
                    x[i] += v[i] * dt;
                    // the hold: a spring of its own to where the armature carries it
                    let pull = held[i] * dt * dt;
                    let lost = pull * DAMPING / dt;
                    let ahead = (x[i] - was[i]) - (goal[i] - goal_was[i]);
                    let back = (goal[i] - x[i]) * pull - ahead * lost;
                    x[i] += back / (1.0 / light[i] + pull + lost);
                }
            }
            let relax = |x: &mut [DVec3], kind: &Springs, pushed: &mut [f64]| {
                let soft = kind.gives / (dt * dt);
                let lost = DAMPING / dt;
                for ((&[a, b], [r0, r1]), sum) in kind.ends.iter().zip(&kind.rests).zip(pushed) {
                    let (a, b) = (a as usize, b as usize);
                    let d = x[a] - x[b];
                    let long = d.length();
                    if long < 1e-12 {
                        continue;
                    }
                    let (rest, grown) = (r0 + (r1 - r0) * t, (r1 - r0) / steps as f64);
                    let moved = d.dot(d - (was[a] - was[b])) / long - grown;
                    let push = -((long - rest) + soft * *sum + lost * moved) / ((1.0 + lost) * (light[a] + light[b]) + soft);
                    *sum += push;
                    let by = d * (push / long);
                    x[a] += by * light[a];
                    x[b] -= by * light[b];
                }
            };
            let [bends, tight @ ..] = &kinds;
            pushed.iter_mut().for_each(|p| p.fill(0.0));
            relax(&mut x, bends, &mut pushed[0]);
            for _ in 0..SWEEPS {
                tight.iter().zip(&mut pushed[1..]).for_each(|(kind, sum)| relax(&mut x, kind, sum));
            }
            // each vertex off the skin for itself: the nearest triangle, those whose ball is farther than it not measured
            let skin_normals = normals(&body, c.skin);
            let grid = Grid::new(&body, c.skin);
            let ball = |t: &[u32; 3]| {
                let t = t.map(|k| body[k as usize]);
                let middle = (t[0] + t[1] + t[2]) / 3.0;
                (middle, t.iter().map(|p| p.distance_squared(middle)).fold(0.0, f64::max).sqrt())
            };
            let balls: Vec<(DVec3, f64)> = c.skin.iter().map(ball).collect();
            let off = |&i: &usize| {
                let with = was[i] + (goal[i] - goal_was[i]);
                let at = with + (x[i] - with).clamp_length_max(NEAR);
                let mut best: Option<(f64, DVec3, [f64; 3], u32)> = None;
                let mut reach = NEAR;
                for &t in grid.near(at) {
                    let (middle, size) = balls[t as usize];
                    if at.distance_squared(middle) > (reach + size) * (reach + size) {
                        continue;
                    }
                    let (p, w) = nearest(at, c.skin[t as usize].map(|k| body[k as usize]));
                    let d = p.distance(at);
                    if d < reach {
                        reach = d;
                        best = Some((d, p, w, t));
                    }
                }
                let Some((d, p, w, t)) = best else { return at };
                let corners = c.skin[t as usize].map(|k| k as usize);
                let mixed = |of: &[DVec3]| corners.iter().zip(w).map(|(&k, w)| of[k] * w).sum::<DVec3>();
                let out = mixed(&skin_normals).normalize_or_zero();
                let inside = (at - p).dot(out) < 0.0;
                if out == DVec3::ZERO || (inside && open[t as usize]) || (!inside && d >= gap) {
                    return at;
                }
                // off the skin: straight away from it where the cloth is outside, back out along its normal from within
                let to = if inside || d < 1e-9 { p + out * gap } else { p + (at - p) * (gap / d) };
                let slid = (to - was[i]) - (p - mixed(&body_was));
                let slid = slid - out * slid.dot(out);
                let far = slid.length();
                let rubbed = if far > 1e-12 { slid * (FRICTION * to.distance(at) / far).min(1.0) } else { DVec3::ZERO };
                to - rubbed
            };
            touching.par_iter().with_min_len(200).map(off).collect_into_vec(&mut freed);
            touching.iter().zip(&freed).for_each(|(&i, p)| x[i] = *p);
            for i in 0..n {
                v[i] = (x[i] - was[i]) / dt;
            }
        }
        out.at.extend_from_slice(&x);
    }
    out
}

fn py(x: f64, digits: usize) -> f64 {
    mk_base::np::py_round(x, digits)
}

/// The value `q` of the way through sorted values, between its neighbours.
fn quantile(sorted: &[f64], q: f64) -> f64 {
    let at = q * (sorted.len() - 1) as f64;
    let (lo, hi) = (at.floor() as usize, at.ceil() as usize);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (at - lo as f64)
}

/// What the simulation did over the clip's frames (`from..`, `first` the number of frame 0 here): how deep the free cloth
/// that collides goes into the body (mm) and where, the share of its vertex-frames deeper than 2 mm, how far the free cloth
/// trails its goal (mm: the middle, 99 of 100, the most), the largest change of a vertex's frame-to-frame motion of the free
/// cloth and of the pinned (mm), the most an edge with a free end stretches beyond its goal (%).
pub fn checks(x: &Frames, c: &Cloth, from: usize, first: i64) -> anyhow::Result<Value> {
    let clip: Vec<usize> = (from.min(x.len().saturating_sub(1))..x.len()).collect();
    let free: Vec<usize> = (0..x.n).filter(|&i| c.pins[i] < 0.5).collect();
    let fixed: Vec<usize> = (0..x.n).filter(|&i| c.pins[i] >= 0.5).collect();
    let touch: Vec<usize> = free.iter().copied().filter(|&i| c.collides[i] > 0).collect();
    let open = rim(c.skin);
    let narrow = |p: &DVec3| Vector3::from(*p);
    let wide = |p: [f32; 3]| DVec3::from(p.map(f64::from));
    let deep = clip
        .par_iter()
        .map(|&f| {
            let points: Vec<Vector3> = c.body.frame(f).iter().map(narrow).collect();
            let tree = BVHTree::from_polygons(&points, c.skin, 0.0)?;
            let (mut most, mut over) = ((0.0f64, f, usize::MAX), 0usize);
            for &i in &touch {
                let p = x.frame(f)[i];
                let Some(hit) = tree.find_nearest(narrow(&p), None) else { continue };
                // inside: behind every face that meets at the nearest point (a hem folded inward has one facing either way)
                let behind = |h: &Hit| !open[h.index as usize] && (p - wide(h.location)).dot(wide(h.normal)) < 0.0;
                if behind(&hit) && tree.find_nearest_range(narrow(&p), hit.distance * (1.0 + 1e-5) + 1e-7).iter().all(behind) {
                    let d = f64::from(hit.distance);
                    over += usize::from(d > 0.002);
                    if d > most.0 {
                        most = (d, f, i);
                    }
                }
            }
            Ok((most, over))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let over: usize = deep.iter().map(|d| d.1).sum();
    let most = deep.iter().map(|d| d.0).fold((0.0, clip[0], usize::MAX), |m, d| if d.0 > m.0 { d } else { m });
    let jump = |of: &[usize]| {
        let of_frame = |w: &[usize]| {
            let [a, b, d] = [w[0], w[1], w[2]].map(|f| x.frame(f));
            of.iter().map(|&i| (d[i] - 2.0 * b[i] + a[i]).length()).fold(0.0, f64::max)
        };
        clip.windows(3).map(of_frame).fold(0.0, f64::max)
    };
    let mut lag: Vec<f64> = clip.par_iter().flat_map_iter(|&f| free.iter().map(move |&i| x.frame(f)[i].distance(c.goal.frame(f)[i]))).collect();
    lag.par_sort_unstable_by(f64::total_cmp);
    let edges: Vec<[u32; 2]> = c.faces.edges().into_iter().filter(|e| e.iter().any(|&i| c.pins[i as usize] < 0.5)).collect();
    let stretched = |e: &[u32; 2]| {
        let long = |of: &Frames, f: usize| of.frame(f)[e[0] as usize].distance(of.frame(f)[e[1] as usize]);
        clip.iter().map(|&f| long(x, f) / long(c.goal, f).max(1e-9)).fold(0.0, f64::max)
    };
    let ratio: Vec<f64> = edges.par_iter().map(stretched).collect();
    let worst = (0..edges.len()).fold(0, |m, i| if ratio[i] > ratio[m] { i } else { m });
    Ok(json!({
        "pen_mm": py(most.0 * 1e3, 2),
        "pen_frame": first + most.1 as i64,
        "pen_vertex": if most.2 == usize::MAX { -1 } else { most.2 as i64 },
        "pen_over_2mm": py(over as f64 / (clip.len() * touch.len()).max(1) as f64, 5),
        "lag_mm": if lag.is_empty() { Vec::new() } else { [0.5, 0.99, 1.0].map(|q| py(quantile(&lag, q) * 1e3, 1)).to_vec() },
        "jerk_mm": py(jump(&free) * 1e3, 2),
        "jerk_pinned_mm": py(jump(&fixed) * 1e3, 2),
        "stretch_pct": edges.get(worst).map_or(0.0, |_| py((ratio[worst] - 1.0) * 100.0, 1)),
        "stretch_edge": edges.get(worst).map_or(Vec::new(), |e| e.to_vec()),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A square sheet of `n` x `n` quads, `size` m wide, level at height `z`.
    fn sheet(n: usize, size: f64, z: f64) -> (Vec<DVec3>, Faces) {
        let m = n + 1;
        let at = |k: usize| (k as f64 / n as f64 - 0.5) * size;
        let points = (0..m * m).map(|i| DVec3::new(at(i % m), at(i / m), z)).collect();
        let quad = |i: usize| [i, i + 1, i + m + 1, i + m].map(|i| i as u32);
        let corners = (0..m * m).filter(|i| i % m < n && i / m < n).flat_map(quad).collect();
        (points, Faces { k: 4, corners })
    }

    fn still(p: &[DVec3], frames: usize) -> Frames {
        Frames { n: p.len(), at: p.iter().copied().cycle().take(p.len() * frames).collect() }
    }

    /// A round body of radius `r` about the origin, closed: one point at each pole.
    fn ball(r: f64) -> (Vec<DVec3>, Vec<[u32; 3]>) {
        let (rows, cols) = (24u32, 48u32);
        let index = |i: u32, j: u32| match i {
            0 => 0,
            i if i == rows => (rows - 1) * cols + 1,
            i => (i - 1) * cols + j % cols + 1,
        };
        let mut points = vec![DVec3::ZERO; ((rows - 1) * cols + 2) as usize];
        let mut t = Vec::new();
        for i in 0..=rows {
            for j in 0..cols {
                let (a, b) = (std::f64::consts::PI * f64::from(i) / f64::from(rows), std::f64::consts::TAU * f64::from(j) / f64::from(cols));
                points[index(i, j) as usize] = DVec3::new(a.sin() * b.cos(), a.sin() * b.sin(), a.cos()) * r;
                if i < rows {
                    let [a, b, c, d] = [index(i, j), index(i + 1, j), index(i + 1, j + 1), index(i, j + 1)];
                    t.extend([[a, b, c], [a, c, d]].into_iter().filter(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0]));
                }
            }
        }
        (points, t)
    }

    #[test]
    fn a_dropped_sheet_rests_on_the_body_and_never_enters_it() {
        let (points, faces) = sheet(20, 0.4, 0.13);
        let (body, skin) = ball(0.12);
        let n = points.len();
        let (goal, body) = (still(&points, 60), still(&body, 60));
        let c = Cloth { faces: &faces, pins: &vec![0.0; n], holds: &vec![0.0; n], collides: &vec![1; n], seams: &[], goal: &goal, body: &body, skin: &skin, fps: 30.0 };
        let x = simulate(&c, &Settings { hold: 0.0, ..Settings::default() });
        let deepest = x.at.iter().map(|p| 0.12 - p.length()).fold(f64::NEG_INFINITY, f64::max);
        assert!(deepest < 0.001, "{deepest} m into the body");
        assert!(x.frame(59)[n / 2].z > 0.11, "the middle stays on top");
        assert!(x.frame(59)[0].z < 0.05, "the corners hang down");
    }

    #[test]
    fn what_is_pinned_rides_its_goal() {
        let (points, faces) = sheet(6, 0.3, 1.0);
        let n = points.len();
        let mut goal = still(&points, 20);
        goal.at.iter_mut().enumerate().for_each(|(i, p)| p.x += 0.02 * (i / n) as f64);
        let pins: Vec<f32> = points.iter().map(|p| f32::from(p.y > 0.14)).collect();
        let body = Frames { n: 0, at: Vec::new() };
        let c = Cloth { faces: &faces, pins: &pins, holds: &vec![0.0; n], collides: &vec![0; n], seams: &[], goal: &goal, body: &body, skin: &[], fps: 30.0 };
        let x = simulate(&c, &Settings { hold: 0.0, ..Settings::default() });
        for f in 0..20 {
            for i in (0..n).filter(|&i| pins[i] >= 1.0) {
                assert_eq!(x.frame(f)[i], goal.frame(f)[i]);
            }
        }
    }
}
