//! Two forms against each other: how near, how deep, through or inside, resting; and which pieces hang together.
use glam::{DVec3, Vec3};
use rayon::prelude::*;

use super::Placed;
use super::body::{Body, Sets};
use super::tree::{Pose, Tree, cross, in_box, moved_box, pairs, pairs_of};

/// Faces nearer than this in one plane fight for the picture.
const FLAT: f32 = 3e-5;

/// How two forms stand to each other. Places are the world's, lengths metres.
#[derive(Clone, Debug)]
pub struct Meet {
    pub a: usize,
    pub b: usize,
    /// The least distance; 0 when they touch or cross.
    pub gap: f64,
    /// Where they are nearest, or the middle of where they cross.
    pub at: DVec3,
    pub crosses: bool,
    /// In how many separate places they cross.
    pub places: u32,
    /// How deep the surface of one goes under the other's, which one's, and where.
    pub sunk: f64,
    pub sunk_form: usize,
    pub sunk_at: DVec3,
    /// A form that comes out of the other again.
    pub through: Option<Through>,
    /// This one lies wholly inside the other.
    pub inside: Option<usize>,
    /// This one stands on the other.
    pub rests: Option<usize>,
    /// Joined in one place, they come close again in another and do not meet: which form, how far off, where.
    pub short: Option<(usize, f64, DVec3)>,
}

#[derive(Clone, Copy, Debug)]
pub struct Through {
    pub form: usize,
    /// The smallest part that comes out: how far it stands out and where.
    pub out: f64,
    pub at: DVec3,
    /// Its share of its piece's surface.
    pub share: f32,
    /// The parts of the form outside the other.
    pub parts: u32,
}

impl Meet {
    /// The same between the same two forms under other numbers (`a` still the lower one's).
    pub fn renumbered(mut self, a: usize, b: usize) -> Meet {
        let turn = |i: usize| if i == self.a { a } else { b };
        self.sunk_form = turn(self.sunk_form);
        self.inside = self.inside.map(turn);
        self.rests = self.rests.map(turn);
        self.short = self.short.map(|(i, d, p)| (turn(i), d, p));
        self.through = self.through.map(|t| Through { form: turn(t.form), ..t });
        (self.a, self.b) = (a, b);
        self
    }
}

/// b's frame in a's.
pub fn pose(a: &Placed, b: &Placed) -> Pose {
    let back = a.turn.transpose();
    Pose { r: (back * b.turn).as_mat3(), t: (back * (b.at - a.at)).as_vec3() }
}

/// How far places are from a form, one after another: none is farther than the last one was and the way between them, so
/// only what is that near is looked at.
#[derive(Default)]
pub struct Reach(Option<(Vec3, f32)>);
impl Reach {
    pub fn of(&mut self, tree: &Tree, p: Vec3) -> Option<f32> {
        let most = self.0.map_or(f32::INFINITY, |(q, d)| (d + q.distance(p)) * 1.0001 + 1e-6);
        let d = tree.nearest(p, most)?.2;
        self.0 = Some((p, d));
        Some(d)
    }
}

/// What part of a form lies in the other once the faces that cross it are taken away.
struct Cut {
    /// (how deep, the point, in the form's own frame)
    deepest: Option<(f32, Vec3)>,
    /// (share of its piece's surface, how far it stands out, the point, the piece), each part outside
    outside: Vec<(f32, f32, Vec3, u32)>,
    places: u32,
}

/// `crossing`: the faces of a that cross b, each once.
fn cut(a: &Body, b: &Body, a_in_b: &Pose, crossing: &[u32]) -> Cut {
    let mut sets = Sets::new(a.v.len());
    let mut hit = vec![false; a.tri.len()];
    crossing.iter().for_each(|&f| hit[f as usize] = true);
    let mut touched = vec![false; a.pieces.len()];
    crossing.iter().for_each(|&f| touched[a.piece[f as usize] as usize] = true);
    let ours = |f: usize| touched[a.piece[f] as usize];
    for (f, t) in a.tri.iter().enumerate() {
        if !hit[f] && ours(f) {
            sets.join(t[0], t[1]);
            sets.join(t[1], t[2]);
        }
    }
    // the parts, each with its surface and a few of its vertices
    let mut number = vec![u32::MAX; a.v.len()];
    let mut parts: Vec<(f32, Vec<u32>, u32)> = Vec::new();
    for (f, t) in a.tri.iter().enumerate() {
        if hit[f] || !ours(f) {
            continue;
        }
        let r = sets.root(t[0]) as usize;
        if number[r] == u32::MAX {
            number[r] = parts.len() as u32;
            parts.push((0.0, Vec::new(), 0));
        }
        let p = &mut parts[number[r] as usize];
        p.0 += a.area[f];
        p.1.push(f as u32);
    }
    let mut out = Cut { deepest: None, outside: Vec::new(), places: 0 };
    let solid = b.solid();
    for (area, faces, _) in &parts {
        let first = a.v[a.tri[faces[0] as usize][0] as usize];
        // many small parts share what one big part gets
        let step = faces.len().div_ceil((600 / parts.len()).clamp(4, 160));
        let mut far = (0f32, first);
        let mut reach = Reach::default();
        for &f in faces.iter().step_by(step) {
            for i in a.tri[f as usize] {
                let p = a_in_b.at(a.v[i as usize]);
                // most vertices are farther in than the ones by the rim, so a glance is enough
                if let Some(d) = reach.of(&b.tree, p)
                    && d > far.0
                {
                    far = (d, a.v[i as usize]);
                }
                if step > 1 {
                    break;
                }
            }
        }
        // asked where it is farthest from the surface: a corner that touches it is neither in nor out
        if solid && b.holds(a_in_b.at(far.1)) {
            if out.deepest.is_none_or(|x| far.0 > x.0) {
                out.deepest = Some(far);
            }
        } else {
            let k = a.piece[faces[0] as usize];
            out.outside.push((area / a.pieces[k as usize].area.max(1e-20), far.0, far.1, k));
        }
    }
    let mut own = Sets::new(a.v.len());
    let mut seen = std::collections::HashSet::new();
    for &f in crossing {
        let t = a.tri[f as usize];
        own.join(t[0], t[1]);
        own.join(t[1], t[2]);
    }
    crossing.iter().for_each(|&f| {
        seen.insert(own.root(a.tri[f as usize][0]));
    });
    out.places = seen.len() as u32;
    out
}

/// Where a form that meets another comes near it a second time and stops short. `joints`: where they meet, `to_a`: from
/// `own`'s frame to theirs, `crossing`: the faces that do (another piece that never touches is another matter).
#[expect(clippy::too_many_arguments, reason = "two forms, their frames and two lengths")]
fn short(
    own: &Body, other: &Body, pose: &Pose, joints: &[Vec3], to_a: Option<&Pose>, crossing: &[u32], near: f32, far: f32,
) -> Option<(f32, Vec3)> {
    let size = own.lo.distance(own.hi);
    let far = far.min(0.05 * size);
    let mut best: Option<(f32, Vec3, f32)> = None;
    let mut most = 0f32;
    let mut joined = vec![false; own.pieces.len()];
    crossing.iter().for_each(|&f| joined[own.piece[f as usize] as usize] = true);
    for (f, t) in own.tri.iter().enumerate().step_by(own.tri.len().div_ceil(600)) {
        if !joined[own.piece[f] as usize] {
            continue;
        }
        let v = own.v[t[0] as usize];
        let q = to_a.map_or(v, |t| t.at(v));
        let away = joints.iter().map(|j| j.distance_squared(q)).fold(f32::INFINITY, f32::min).sqrt();
        if away < 0.25 * size {
            continue;
        }
        match other.tree.nearest(pose.at(v), best.map_or(far, |b| b.0)) {
            Some((_, _, d)) => best = Some((d, v, away)),
            None => most = most.max(away),
        }
    }
    let (d, p, away) = best?;
    // nearest right by the joint: it only leaves slowly. And in between it must have been away
    (d > near && away > 0.32 * size && most > 0.0 && !other.holds(pose.at(p))).then_some((d, p))
}

/// Looks at two forms. `far`: a gap wider than this is none of anyone's business; `near`: closer than this they touch.
pub fn meet(forms: &[Placed], ia: usize, ib: usize, near: f64, far: f64) -> Option<Meet> {
    let (pa, pb) = (&forms[ia], &forms[ib]);
    let (a, b) = (&*pa.body, &*pb.body);
    let b_in_a = pose(pa, pb);
    let a_in_b = b_in_a.inverse();
    let mut best = (f32::INFINITY, [Vec3::ZERO; 2]);
    let mut crossings: Vec<(u32, u32, Vec3)> = Vec::new();
    // no farther than some corners of the one are from the other: what is beyond need not be weighed
    let mut least = far as f32;
    for (own, other, pose) in [(a, b, &a_in_b), (b, a, &b_in_a)] {
        for v in own.v.iter().step_by(own.v.len().div_ceil(64).max(1)) {
            if let Some((_, _, d)) = other.tree.nearest(pose.at(*v), least) {
                least = d;
            }
        }
    }
    let least = (least * 1.0001 + 1e-6).min(far as f32);
    pairs(&a.tree, &b.tree, &b_in_a, least, &|_, _| false, &|_, _| false, &mut |f, g, [x, y]| {
        let d = x.distance(y);
        if d < best.0 {
            best = (d, [x, y]);
        }
        if d <= 1e-7 {
            crossings.push((f, g, x));
            return 0.0;
        }
        best.0
    });
    let mut m = Meet {
        a: ia, b: ib, gap: best.0 as f64, at: DVec3::ZERO, crosses: false, places: 0, sunk: 0.0, sunk_form: ia, sunk_at: DVec3::ZERO,
        through: None, inside: None, rests: None, short: None,
    };
    if best.0 > far as f32 {
        // nothing near: one may still lie in the other
        let first = |b: &Body| b.tri.first().map(|t| b.v[t[0] as usize]);
        if b.solid() && first(a).is_some_and(|p| b.holds(a_in_b.at(p))) {
            m.inside = Some(ia);
        } else if a.solid() && first(b).is_some_and(|p| a.holds(b_in_a.at(p))) {
            m.inside = Some(ib);
        } else {
            return None;
        }
        let i = m.inside.unwrap_or(ia);
        m.at = forms[i].at;
        m.gap = far;
        return Some(m);
    }
    m.at = pa.world((best.1[0] + best.1[1]) / 2.0);
    if !crossings.is_empty() {
        m.gap = 0.0;
        let mid = crossings.iter().map(|c| c.2).sum::<Vec3>() / crossings.len() as f32;
        m.at = pa.world(mid);
        let unique = |side: usize| {
            let mut v: Vec<u32> = crossings.iter().map(|c| if side == 0 { c.0 } else { c.1 }).collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        let (ua, ub) = (unique(0), unique(1));
        let (ca, cb) = rayon::join(|| cut(a, b, &a_in_b, &ua), || cut(b, a, &b_in_a, &ub));
        m.places = ca.places.max(cb.places);
        for (i, c, p) in [(ia, &ca, pa), (ib, &cb, pb)] {
            if let Some((d, at)) = c.deepest
                && d as f64 > m.sunk
            {
                (m.sunk, m.sunk_form, m.sunk_at) = (d as f64, i, p.world(at));
            }
        }
        // big faces that cross have no corner inside: between two places where a face crosses it runs under the other
        crossings.sort_unstable_by_key(|c| c.0);
        for (other, side, i) in [(b, 0, ia), (a, 1, ib)] {
            if !other.solid() {
                continue;
            }
            crossings.sort_unstable_by_key(|c| if side == 0 { c.0 } else { c.1 });
            let mut left = 256;
            let mut reach = Reach::default();
            for w in crossings.chunk_by(|x, y| if side == 0 { x.0 == y.0 } else { x.1 == y.1 }) {
                for k in 0..w.len().min(6) {
                    let (p, q) = (w[k].2, w[(k + w.len() / 2) % w.len()].2);
                    let mid = (p + q) / 2.0;
                    if left == 0 || p.distance(q) < 4.0 * m.sunk as f32 {
                        continue;
                    }
                    left -= 1;
                    let there = if side == 0 { a_in_b.at(mid) } else { mid };
                    if let Some(d) = reach.of(&other.tree, there)
                        && d as f64 > m.sunk
                        && other.holds(there)
                    {
                        (m.sunk, m.sunk_form, m.sunk_at) = (d as f64, i, pa.world(mid));
                    }
                }
            }
        }
        // and a big face may dip its middle in: a few places on those that are big beside the depth found so far
        let so_far = m.sunk;
        let dips = |own: &Body, other: &Body, pose: &Pose, faces: &[u32]| -> Option<(f64, Vec3)> {
            if !other.solid() {
                return None;
            }
            let mut best: Option<(f64, Vec3)> = None;
            let mut reach = Reach::default();
            for &f in faces.iter().filter(|&&f| own.area[f as usize].sqrt() as f64 > 4.0 * so_far).take(48) {
                let [x, y, z] = own.corners(f);
                for k in 0..15 {
                    let (u, w) = ([1.0, 3.0, 5.0, 7.0, 9.0, 1.0, 3.0, 5.0, 7.0, 1.0, 3.0, 5.0, 1.0, 3.0, 1.0][k] / 11.0, [1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0, 5.0, 5.0, 5.0, 7.0, 7.0, 9.0][k] / 11.0);
                    let at = x + (y - x) * u + (z - x) * w;
                    let there = pose.at(at);
                    if let Some(d) = reach.of(&other.tree, there)
                        && d as f64 > best.map_or(so_far, |b| b.0)
                        && other.holds(there)
                    {
                        best = Some((d as f64, at));
                    }
                }
            }
            best
        };
        let (da, db) = rayon::join(|| dips(a, b, &a_in_b, &ua), || dips(b, a, &b_in_a, &ub));
        for (d, p, i) in [(da, pa, ia), (db, pb, ib)] {
            if let Some((d, at)) = d
                && d > m.sunk
            {
                (m.sunk, m.sunk_form, m.sunk_at) = (d, i, p.world(at));
            }
        }
        m.crosses = m.sunk > 2e-5 || !(a.solid() && b.solid());
        if m.sunk > 2e-5 {
            let joints: Vec<Vec3> = crossings.iter().step_by(crossings.len().div_ceil(64)).map(|c| c.2).collect();
            let area = |b: &Body| b.area.iter().sum::<f32>();
            m.short = if area(a) < area(b) { short(a, b, &a_in_b, &joints, None, &ua, near as f32, far as f32) } else { short(b, a, &b_in_a, &joints, Some(&b_in_a), &ub, near as f32, far as f32) }
                .map(|(d, v)| if area(a) < area(b) { (ia, d as f64, pa.world(v)) } else { (ib, d as f64, pb.world(v)) });
        }
        for (i, c, p, other) in [(ia, &ca, pa, b), (ib, &cb, pb, a)] {
            if !m.crosses || !other.solid() {
                continue;
            }
            // a piece in two or more parts with the other form between them
            let mut parts: Vec<_> = c.outside.iter().filter(|x| x.1 as f64 > near.max(1e-4)).collect();
            parts.sort_by(|x, y| x.3.cmp(&y.3).then(x.0.total_cmp(&y.0)));
            for own in parts.chunk_by(|x, y| x.3 == y.3).filter(|o| o.len() > 1) {
                let least = own[0];
                let t = Through { form: i, out: least.1 as f64, at: p.world(least.2), share: least.0, parts: own.len() as u32 };
                if m.through.is_none_or(|o| t.parts > o.parts || (t.parts == o.parts && t.share < o.share)) {
                    m.through = Some(t);
                }
            }
        }
        let outside = |c: &Cut| c.outside.iter().any(|x| x.1 > 2e-5);
        if m.crosses && a.solid() && b.solid() && !outside(&ca) && ca.deepest.is_some() && a.pieces.len() == 1 {
            m.inside = Some(ia);
        } else if m.crosses && a.solid() && b.solid() && !outside(&cb) && cb.deepest.is_some() && b.pieces.len() == 1 {
            m.inside = Some(ib);
        }
    } else {
        let first = |b: &Body| b.v[b.tri[0][0] as usize];
        if b.solid() && b.holds(a_in_b.at(first(a))) {
            m.inside = Some(ia);
        } else if a.solid() && a.holds(b_in_a.at(first(b))) {
            m.inside = Some(ib);
        }
    }
    if m.gap <= near && m.inside.is_none() && m.sunk < 0.05 * a.lo.distance(a.hi).min(b.lo.distance(b.hi)) as f64 {
        let (la, lb) = (pa.span(DVec3::Z), pb.span(DVec3::Z));
        // where they touch: the bottom of one, the top or a ledge of the other
        let on = |low: [f64; 2], p: &Placed| {
            let up = |f: u32| (p.turn * p.body.normal(f).as_dvec3()).z > 0.7;
            m.at.z - low[0] <= (2.0 * near).max(1.5 * m.sunk) && {
                let q = p.local(m.at);
                p.body.tree.nearest(q, (4.0 * near + 2.0 * m.sunk) as f32).is_some_and(|n| up(n.0))
            }
        };
        if on(la, pb) {
            m.rests = Some(ia);
        } else if on(lb, pa) {
            m.rests = Some(ib);
        }
    }
    Some(m)
}

/// The volume two forms share, and its middle.
pub fn overlap(pa: &Placed, pb: &Placed) -> Option<(f64, DVec3)> {
    let (a, b) = (&*pa.body, &*pb.body);
    if !a.solid() || !b.solid() {
        return None;
    }
    let b_in_a = pose(pa, pb);
    let a_in_b = b_in_a.inverse();
    let (l, h) = moved_box(&b_in_a, b.lo, b.hi);
    let (lo, hi) = (a.lo.max(l), a.hi.min(h));
    if lo.cmpge(hi).any() {
        return None;
    }
    const N: usize = 40;
    // along the shortest side, so the columns are many where the shapes are fine
    let s = hi - lo;
    let axis = if s.x <= s.y && s.x <= s.z { 0 } else if s.y <= s.z { 1 } else { 2 };
    let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
    let mut d = Vec3::ZERO;
    d[axis] = 1.0;
    let turned = a_in_b.r * d;
    let from = lo[axis].min(l[axis]).min(a.lo[axis]) - 1e-3 * (a.hi - a.lo).length() - 1e-6;
    let (sum, mid) = (0..N * N)
        .into_par_iter()
        .with_min_len(100)
        .map_init(Vec::new, |hits: &mut Vec<(f32, i32, i32)>, k| {
            let mut o = Vec3::ZERO;
            o[axis] = from;
            o[u] = lo[u] + s[u] * ((k % N) as f32 + 0.5) / N as f32;
            // no column on a seam of the grid the shapes themselves were made on
            o[w] = lo[w] + s[w] * ((k / N) as f32 + 0.5 + 0.013 * (k % 7) as f32) / N as f32;
            hits.clear();
            let solid = |b: &Body, f: u32| {
                let p = &b.pieces[b.piece[f as usize] as usize];
                p.closed && !p.sheet
            };
            a.tree.hits(o, d, &mut |x| {
                if solid(a, x.tri) {
                    hits.push((x.t, if a.normal(x.tri)[axis] < 0.0 { 1 } else { -1 }, 0));
                }
            });
            b.tree.hits(a_in_b.at(o), turned, &mut |x| {
                if solid(b, x.tri) {
                    hits.push((x.t, 0, if b.normal(x.tri).dot(turned) < 0.0 { 1 } else { -1 }));
                }
            });
            hits.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
            let (mut na, mut nb, mut len, mut at) = (0, 0, 0f32, 0f32);
            for i in 0..hits.len() {
                na += hits[i].1;
                nb += hits[i].2;
                if na > 0 && nb > 0 && i + 1 < hits.len() {
                    let step = hits[i + 1].0 - hits[i].0;
                    len += step;
                    at += step * (hits[i + 1].0 + hits[i].0) / 2.0;
                }
            }
            (len as f64, (o * len + d * at).as_dvec3())
        })
        .reduce(|| (0.0, DVec3::ZERO), |x, y| (x.0 + y.0, x.1 + y.1));
    let cell = (s[u] * s[w]) as f64 / (N * N) as f64;
    (sum > 0.0).then(|| (sum * cell, pa.turn * (mid / sum) + pa.at))
}

/// Faces of two forms that lie in one plane and look the same way.
#[derive(Clone, Copy, Debug)]
pub struct Flat {
    pub area: f32,
    /// In the first form's frame.
    pub at: Vec3,
    pub mats: [u16; 2],
}

/// The area two triangles in one plane share, and its middle.
fn shared(p: [Vec3; 3], q: [Vec3; 3], n: Vec3) -> (f32, Vec3) {
    let mut poly: Vec<Vec3> = p.to_vec();
    for i in 0..3 {
        let (a, e) = (q[i], q[(i + 1) % 3] - q[i]);
        let side = n.cross(e).normalize_or_zero();
        let mut next = Vec::with_capacity(poly.len() + 1);
        for k in 0..poly.len() {
            let (x, y) = (poly[k], poly[(k + 1) % poly.len()]);
            let (dx, dy) = ((x - a).dot(side), (y - a).dot(side));
            if dx >= 0.0 {
                next.push(x);
            }
            if (dx >= 0.0) != (dy >= 0.0) {
                next.push(x + (y - x) * (dx / (dx - dy)));
            }
        }
        poly = next;
        if poly.len() < 3 {
            return (0.0, Vec3::ZERO);
        }
    }
    let area: f32 = (1..poly.len() - 1).map(|i| (poly[i] - poly[0]).cross(poly[i + 1] - poly[0]).dot(n) / 2.0).sum();
    (area, poly.iter().sum::<Vec3>() / poly.len() as f32)
}

/// Faces of a and b in one plane, looking the same way, more than a speck of them: what flickers. Two of one material
/// (`differ` says no) look the same whichever wins.
pub fn flat(a: &Body, b: &Body, b_in_a: &Pose, differ: &(dyn Fn(u16, u16) -> bool + Sync)) -> Option<Flat> {
    let mut all = Vec::new();
    let skip = |f: u32, g: u32| !differ(a.mat[f as usize], b.mat[g as usize]) || a.normal(f).dot(b_in_a.r * b.normal(g)) < 0.99995;
    pairs(&a.tree, &b.tree, b_in_a, FLAT, &|_, _| false, &skip, &mut |f, g, _| {
        all.extend(shares(a, b, b_in_a, f, g));
        FLAT
    });
    seen(a, b, b_in_a, all)
}

/// What a face of each shares when they lie in one plane.
fn shares(a: &Body, b: &Body, b_in_a: &Pose, f: u32, g: u32) -> Option<(f32, Vec3, Vec3, [u16; 2])> {
    let (p, n) = (a.corners(f), a.normal(f));
    let q = b.corners(g).map(|x| b_in_a.at(x));
    if !q.iter().all(|x| (*x - p[0]).dot(n).abs() < FLAT) && !p.iter().all(|x| (*x - q[0]).dot(n).abs() < FLAT) {
        return None;
    }
    let (area, at) = shared(p, q, n);
    (area > 0.0).then_some((area, at, n, [a.mat[f as usize], b.mat[g as usize]]))
}

/// The part of it that nothing hides.
fn seen(a: &Body, b: &Body, b_in_a: &Pose, mut all: Vec<(f32, Vec3, Vec3, [u16; 2])>) -> Option<Flat> {
    // the largest are enough to tell
    all.sort_unstable_by(|x, y| y.0.total_cmp(&x.0));
    all.truncate(200);
    let back = b_in_a.inverse();
    let mut o = Flat { area: 0.0, at: Vec3::ZERO, mats: [0; 2] };
    for (area, at, n, mats) in all {
        let over = at + n * (4.0 * FLAT);
        if !a.holds(over) && !b.holds(back.at(over)) {
            if o.area == 0.0 {
                o.mats = mats;
            }
            o.at += at * area;
            o.area += area;
        }
    }
    (o.area > 0.0).then(|| Flat { at: o.at / o.area, ..o })
}

/// A form's own pieces against each other: what hangs together (nearer than `near`), and faces of two materials in one
/// plane.
pub fn within(b: &Body, near: f32) -> (Sets, Option<Flat>) {
    let n = b.pieces.len();
    let mut sets = Sets::new(n);
    // only where a block lies in another piece's box can two pieces meet
    let few = n <= 64;
    let own: Vec<u32> = (0..b.tree.blocks() as u32)
        .filter(|&k| {
            let p = b.of_block[k as usize];
            let (lo, hi) = b.tree.block_box(k);
            !few || p == u32::MAX || b.pieces.iter().enumerate().any(|(i, q)| i as u32 != p && q.lo.cmple(hi + near).all() && lo.cmple(q.hi + near).all())
        })
        .collect();
    let here = Pose { r: glam::Mat3::IDENTITY, t: Vec3::ZERO };
    let parts: Vec<(Sets, Vec<_>)> = own
        .par_chunks(own.len().div_ceil(24).max(32))
        .map(|own| {
            let cell = std::cell::RefCell::new(Sets::new(n));
            let mut all = Vec::new();
            let piece = |f: u32| b.piece[f as usize];
            let flat = |f: u32, g: u32| f < g && b.mat[f as usize] != b.mat[g as usize] && b.normal(f).dot(b.normal(g)) >= 0.99995;
            let same = |p: u32, q: u32| {
                let mut s = cell.borrow_mut();
                s.root(p) == s.root(q)
            };
            let blocks = |k: u32, l: u32| {
                let p = b.of_block[k as usize];
                p != u32::MAX && p == b.of_block[l as usize]
            };
            let skip = |f: u32, g: u32| piece(f) == piece(g) || (!flat(f, g) && same(piece(f), piece(g)));
            pairs_of(&b.tree, &b.tree, &here, near, own.to_vec(), &blocks, &skip, &mut |f, g, [x, y]| {
                cell.borrow_mut().join(piece(f), piece(g));
                if flat(f, g) && x.distance(y) <= FLAT {
                    all.extend(shares(b, b, &here, f, g));
                }
                near
            });
            (cell.into_inner(), all)
        })
        .collect();
    let mut all = Vec::new();
    for (mut s, x) in parts {
        (0..n as u32).for_each(|i| {
            sets.join(i, s.root(i));
        });
        all.extend(x);
    }
    (sets, seen(b, b, &here, all))
}

/// Joins what hangs together: the pieces of two forms no farther apart than `near`. `at`: the first number of either
/// form's pieces in `sets`.
pub fn join(a: &Body, b: &Body, b_in_a: &Pose, near: f32, at: [u32; 2], sets: &mut Sets) {
    let cell = std::cell::RefCell::new(sets);
    let same = |p: u32, q: u32| {
        let mut s = cell.borrow_mut();
        s.root(at[0] + p) == s.root(at[1] + q)
    };
    let skip = |f: u32, g: u32| same(a.piece[f as usize], b.piece[g as usize]);
    let single = a.pieces.len() == 1 && b.pieces.len() == 1;
    if single && same(0, 0) {
        return;
    }
    let blocks = |k: u32, l: u32| {
        let (p, q) = (a.of_block[k as usize], b.of_block[l as usize]);
        p != u32::MAX && q != u32::MAX && same(p, q)
    };
    pairs(&a.tree, &b.tree, b_in_a, near, &blocks, &skip, &mut |f, g, _| {
        cell.borrow_mut().join(at[0] + a.piece[f as usize], at[1] + b.piece[g as usize]);
        if single { -1.0 } else { near }
    });
}

/// Whether two forms' faces cross at all inside a box (a form against itself: where it goes through itself).
pub fn folds(b: &Body) -> Option<Vec3> {
    let mut near = Vec::new();
    for f in 0..b.tri.len() as u32 {
        let p = b.corners(f);
        let (lo, hi) = (p[0].min(p[1]).min(p[2]), p[0].max(p[1]).max(p[2]));
        near.clear();
        in_box(&b.tree, lo, hi, &mut near);
        for &g in near.iter().filter(|g| **g > f && b.piece[**g as usize] == b.piece[f as usize]) {
            if b.tri[g as usize].iter().any(|i| b.tri[f as usize].contains(i)) {
                continue;
            }
            if let Some([x, y]) = cross(&p, &b.corners(g))
                && x.distance_squared(y) > 0.0
            {
                return Some((x + y) / 2.0);
            }
        }
    }
    None
}
