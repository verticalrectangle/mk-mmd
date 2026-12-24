//! Solids put together: one cut out of another (the Boolean modifier's DIFFERENCE), joined to it, or what both share.
//!
//! Grade C: the same solid as Blender's exact solver gives, faces cut into polygons along the same curves, its own order.
//!
//! How: every point where an edge of one mesh passes through a triangle of the other is made once and shared by all faces it
//! touches, so the pieces fit without gaps. A face that is cut is split into polygons along its curves; which of them stay
//! follows from the side they lie on. Faces no curve touches follow their neighbours. The second solid is blown up by a
//! millionth first: a cutter that ends flush with the body's surface opens it instead of leaving a skin, and two solids that
//! only touch become one. When a curve does not close or the result has a hole, the same is tried again a little askew.

use crate::field;
use crate::mesh::Cells;
use crate::poly::{Poly, edge_key, triangles};
use crate::probe::Probe;
use crate::solid::Solid;
use anyhow::{Result, bail};
use glam::{DVec2, DVec3};
use std::collections::HashMap;

/// What is made of two solids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// Everything in either.
    Union,
    /// The first without the second.
    Cut,
    /// What lies in both.
    Intersect,
}

/// `body` without the insides of `cutters`, one after another. cut_mat: the material of the faces the cuts leave (None: the
/// cutters' own). The body's faces keep material, shading, uv and colour. A cutter must be closed and outward.
pub fn difference(body: &Poly, cutters: &[Poly], cut_mat: Option<u16>) -> Result<Poly> {
    let mut out: Option<Poly> = None;
    for (i, c) in cutters.iter().enumerate() {
        out = match combine(out.as_ref().unwrap_or(body), c, Op::Cut, cut_mat) {
            Ok(p) => Some(p),
            Err(e) => bail!("cutter {i}: {e}"),
        };
    }
    Ok(out.unwrap_or_else(|| body.clone()))
}

/// Two solids made one. b_mat: the material of the faces that come from `b` (None: their own). Faces keep their data.
pub fn combine(a: &Poly, b: &Poly, op: Op, b_mat: Option<u16>) -> Result<Poly> {
    let b = welded(b);
    let sound = b.is_closed() && a.is_closed();
    let mut trouble = None;
    for skew in SKEWS {
        match cut(a, &b, op, b_mat, skew) {
            Ok(p) if !sound || p.faces.is_empty() || p.is_closed() => return Ok(p),
            Ok(p) => trouble = trouble.or(Some(Ok(p))),
            Err(e) => trouble = trouble.or(Some(Err(e))),
        }
    }
    if sound && let Ok(p) = from_distances(a, &b, op, b_mat) {
        return Ok(p);
    }
    match trouble {
        Some(Ok(p)) => bail!("the two surfaces meet in {} places that do not close", open_edges(&p)),
        Some(Err(e)) => Err(e),
        None => bail!("nothing to combine"),
    }
}

/// The same from the two solids' distances, for surfaces too tangled to be cut along each other: closed whatever they are, its
/// faces new (a hundredth of the size), each in the material of the surface it lies on.
fn from_distances(a: &Poly, b: &Poly, op: Op, b_mat: Option<u16>) -> Result<Poly> {
    let (sa, sb) = (Solid::from_poly(a), Solid::from_poly(b));
    let ((alo, ahi), (blo, bhi)) = (sa.bounds(), sb.bounds());
    let (lo, hi) = match op {
        Op::Union => (alo.min(blo), ahi.max(bhi)),
        Op::Cut => (alo, ahi),
        Op::Intersect => (alo.max(blo), ahi.min(bhi)),
    };
    let cell = (hi - lo).max_element() / 120.0;
    let f = |p: DVec3| {
        let (x, y) = (sa.distance(p), sb.distance(p));
        match op {
            Op::Union => x.min(y),
            Op::Cut => x.max(-y),
            Op::Intersect => x.max(y),
        }
    };
    let mut out = field::contour(&f, lo - cell, hi + cell, cell, Some(1.0))?;
    let ((_, fa), (_, fb)) = (a.triangles(), b.triangles());
    for i in 0..out.faces.len() {
        let p = out.centre(i);
        let (Some(x), Some(y)) = (sa.nearest(p), sb.nearest(p)) else { continue };
        out.mat[i] = if x.d.abs() <= y.d.abs() {
            a.mat[fa[x.face as usize] as usize]
        } else {
            b_mat.unwrap_or(b.mat[fb[y.face as usize] as usize])
        };
    }
    Ok(out)
}

/// Directions a solid is moved in by a millionth of its size, so that no edge of it runs along an edge of the other.
const SKEWS: [DVec3; 5] = [
    DVec3::new(0.0137, -0.0091, 0.0113),
    DVec3::new(-0.071, 0.113, 0.059),
    DVec3::new(0.31, 0.17, -0.23),
    DVec3::new(-0.57, -0.83, 0.71),
    DVec3::new(1.9, -1.3, -2.3),
];

fn open_edges(p: &Poly) -> usize {
    let e = p.edges();
    (0..e.ends.len() as u32).filter(|&i| e.pair(i).is_none()).count()
}

/// A mesh with its faces as triangles.
struct Side<'a> {
    p: &'a Poly,
    v: Vec<DVec3>,
    tris: Vec<[u32; 3]>,
    /// The face of each triangle.
    of: Vec<u32>,
}

impl<'a> Side<'a> {
    fn new(p: &'a Poly, v: Vec<DVec3>) -> Side<'a> {
        let (tris, of) = triangles(&p.faces, &v);
        Side { p, v, tris, of }
    }

    fn corners(&self, t: usize) -> [DVec3; 3] {
        self.tris[t].map(|i| self.v[i as usize])
    }

    fn normal(&self, t: usize) -> DVec3 {
        let [a, b, c] = self.corners(t);
        (b - a).cross(c - a)
    }
}

/// Six times the volume of a tetrahedron: positive when `d` lies behind the counter-clockwise triangle a, b, c.
#[inline]
fn volume(a: DVec3, b: DVec3, c: DVec3, d: DVec3) -> f64 {
    (a - d).dot((b - d).cross(c - d))
}

/// Whether one of two triangles lies on one side of the other's plane: most that are near each other do.
#[inline]
fn apart(a: &[DVec3; 3], b: &[DVec3; 3]) -> bool {
    let one_side = |[x, y, z]: &[DVec3; 3], p: &[DVec3; 3]| {
        let s = p.map(|p| volume(*x, *y, *z, p) > 0.0);
        s[0] == s[1] && s[1] == s[2]
    };
    one_side(b, a) || one_side(a, b)
}

/// Where the edge `e` of `a` goes through the triangle `t` of `b`. The numbers are taken in one order for all faces that share
/// the edge or the triangle's sides, so they all get the same answer.
fn pierce(a: &Side, e: [u32; 2], b: &Side, t: usize) -> Option<DVec3> {
    let [p, q] = e.map(|i| a.v[i as usize]);
    let ids = b.tris[t];
    let [x, y, z] = b.corners(t);
    let (sp, sq) = (volume(x, y, z, p), volume(x, y, z, q));
    if (sp > 0.0) == (sq > 0.0) {
        return None;
    }
    let side = |i: usize, j: usize| {
        let (m, n) = (ids[i].min(ids[j]), ids[i].max(ids[j]));
        let s = volume(p, q, b.v[m as usize], b.v[n as usize]) > 0.0;
        s == (ids[i] < ids[j])
    };
    let s = side(0, 1);
    if side(1, 2) != s || side(2, 0) != s {
        return None;
    }
    Some(p + (q - p) * (sp / (sp - sq)))
}

/// The curves on the faces of one side: per face its pieces of curve, directed so that what lies on their left is inside the
/// other solid.
type Curves = HashMap<u32, Vec<[u32; 2]>>;

/// The points on the edges of a side's faces: how far along (from the lower vertex) and which.
type OnEdges = HashMap<[u32; 2], Vec<(f64, u32)>>;

/// Where the surfaces of two meshes pass through each other.
struct Meeting {
    points: Vec<DVec3>,
    /// The curves on the faces of each, and the points on their edges.
    on_body: Curves,
    on_cutter: Curves,
    edge_body: OnEdges,
    edge_cutter: OnEdges,
    /// Every piece of curve: its two points (the body's side of the second solid on the right), and the triangle of each mesh.
    pieces: Vec<([u32; 2], [u32; 2])>,
}

fn meet(b: &Side, c: &Side) -> Meeting {
    let (lo, hi) = bounds(&c.v);
    let tree = Probe::new(&c.v, &c.tris);

    let mut points: Vec<DVec3> = Vec::new();
    // an edge of the body (0) or the cutter (1) and a triangle of the other -> the point
    let mut made: HashMap<(u8, [u32; 2], u32), Option<u32>> = HashMap::new();
    let (mut on_body, mut on_cutter): (Curves, Curves) = (HashMap::new(), HashMap::new());
    let (mut edge_body, mut edge_cutter): (OnEdges, OnEdges) = (HashMap::new(), HashMap::new());
    let mut pieces = Vec::new();
    let mut near = Vec::new();
    for t in 0..b.tris.len() {
        let k = b.corners(t);
        let (tlo, thi) = (k[0].min(k[1]).min(k[2]), k[0].max(k[1]).max(k[2]));
        if tlo.cmpgt(hi).any() || thi.cmplt(lo).any() {
            continue;
        }
        near.clear();
        tree.overlapping(tlo, thi, &mut near);
        for &u in &near {
            if apart(&k, &c.corners(u as usize)) {
                continue;
            }
            let mut ends: [Option<u32>; 2] = [None; 2];
            let mut found = 0;
            let mut cross = |which: u8, a: &Side, ta: usize, o: &Side, to: usize, on: &mut OnEdges| {
                for i in 0..3 {
                    let e = edge_key(a.tris[ta][i], a.tris[ta][(i + 1) % 3]);
                    let id = *made.entry((which, e, to as u32)).or_insert_with(|| {
                        pierce(a, e, o, to).map(|p| {
                            let [x, y] = e.map(|i| a.v[i as usize]);
                            points.push(p);
                            let id = points.len() as u32 - 1;
                            on.entry(e).or_default().push(((p - x).length_squared() / (y - x).length_squared(), id));
                            id
                        })
                    });
                    if let Some(id) = id {
                        if found < 2 {
                            ends[found] = Some(id);
                        }
                        found += 1;
                    }
                }
            };
            cross(0, b, t, c, u as usize, &mut edge_body);
            cross(1, c, u as usize, b, t, &mut edge_cutter);
            let [Some(p), Some(q)] = ends else { continue };
            // along nb x nc the cutter's inside lies on the body face's left, the body's on the cutter face's right
            let d = b.normal(t).cross(c.normal(u as usize));
            let forward = (points[q as usize] - points[p as usize]).dot(d) > 0.0;
            let (p, q) = if forward { (p, q) } else { (q, p) };
            pieces.push(([p, q], [t as u32, u]));
        }
    }
    let pieces = straightened(pieces, &points, b, c);
    for &([p, q], [t, u]) in &pieces {
        on_body.entry(b.of[t as usize]).or_default().push([p, q]);
        on_cutter.entry(c.of[u as usize]).or_default().push([q, p]);
    }
    Meeting { points, on_body, on_cutter, edge_body, edge_cutter, pieces }
}

/// The pieces without the points where a line only crosses a diagonal of a flat face: it runs straight on there, and a point left
/// beside a real corner would make an edge of no length to speak of.
fn straightened(pieces: Vec<([u32; 2], [u32; 2])>, points: &[DVec3], b: &Side, c: &Side) -> Vec<([u32; 2], [u32; 2])> {
    const NONE: u32 = u32::MAX;
    let mut leave = vec![NONE; points.len()];
    let mut reach = vec![NONE; points.len()];
    for (i, ([p, q], _)) in pieces.iter().enumerate().filter(|x| x.1.0[0] != x.1.0[1]) {
        // a point with more than one piece on a side stays
        for (at, table) in [(*p, &mut leave), (*q, &mut reach)] {
            let t = &mut table[at as usize];
            *t = if *t == NONE { i as u32 } else { NONE - 1 };
        }
    }
    let faces = |i: u32| {
        let [t, u] = pieces[i as usize].1;
        (b.of[t as usize], c.of[u as usize])
    };
    let through = |p: u32| {
        let (i, j) = (reach[p as usize], leave[p as usize]);
        if i >= NONE - 1 || j >= NONE - 1 || i == j || faces(i) != faces(j) {
            return false;
        }
        let [a, m, z] = [pieces[i as usize].0[0], p, pieces[j as usize].0[1]].map(|k| points[k as usize]);
        let (x, y) = (m - a, z - m);
        // its distance from the straight line, against the line's length
        let line = z - a;
        x.dot(y) >= 0.0 && x.cross(line).length() <= 1e-7 * line.length_squared()
    };
    let gone: Vec<bool> = (0..points.len() as u32).map(through).collect();
    let mut out = Vec::with_capacity(pieces.len());
    for &([p, mut q], of) in &pieces {
        if gone[p as usize] && p != q {
            continue; // part of the one before it
        }
        while gone[q as usize] && p != q {
            q = pieces[leave[q as usize] as usize].0[1];
        }
        out.push(([p, q], of));
    }
    out
}

/// A line along which two surfaces meet: at every point the normals of both.
#[derive(Clone, Debug)]
pub struct Seam {
    pub points: Vec<DVec3>,
    pub a: Vec<DVec3>,
    pub b: Vec<DVec3>,
    /// The last point joins the first.
    pub closed: bool,
}

/// The lines along which the surfaces of `a` and `b` meet, with the normals each has there (its faces' own).
pub fn seams(a: &Poly, b: &Poly) -> Vec<Seam> {
    if a.faces.is_empty() || b.faces.is_empty() {
        return Vec::new();
    }
    let b = welded(b);
    let (sa, sb) = (Side::new(a, a.v.clone()), Side::new(&b, blown_up(&b, SKEWS[0])));
    let m = meet(&sa, &sb);
    // pieces leaving and reaching every point
    let mut leave: HashMap<u32, usize> = HashMap::with_capacity(m.pieces.len());
    let mut reached: HashMap<u32, usize> = HashMap::with_capacity(m.pieces.len());
    for (i, (p, _)) in m.pieces.iter().enumerate().filter(|x| x.1.0[0] != x.1.0[1]) {
        leave.insert(p[0], i);
        reached.insert(p[1], i);
    }
    let mut used = vec![false; m.pieces.len()];
    let mut out = Vec::new();
    // open lines from their beginnings first, then the rings
    let starts = (0..m.pieces.len()).filter(|&i| !reached.contains_key(&m.pieces[i].0[0])).chain(0..m.pieces.len());
    for first in starts.collect::<Vec<_>>() {
        if used[first] || m.pieces[first].0[0] == m.pieces[first].0[1] {
            continue;
        }
        let mut line = Seam { points: Vec::new(), a: Vec::new(), b: Vec::new(), closed: false };
        let mut at = Some(first);
        while let Some(i) = at.filter(|&i| !used[i]) {
            used[i] = true;
            let ([p, _], [t, u]) = m.pieces[i];
            line.points.push(m.points[p as usize]);
            line.a.push(sa.normal(t as usize).normalize_or_zero());
            line.b.push(sb.normal(u as usize).normalize_or_zero());
            at = leave.get(&m.pieces[i].0[1]).copied();
        }
        line.closed = at == Some(first);
        out.push(line);
    }
    out
}

fn cut(body: &Poly, cutter: &Poly, op: Op, cut_mat: Option<u16>, skew: DVec3) -> Result<Poly> {
    if body.faces.is_empty() || cutter.faces.is_empty() {
        return Ok(match op {
            Op::Union if body.faces.is_empty() => cutter.clone(),
            Op::Intersect => Poly::default(),
            _ => body.clone(),
        });
    }
    let b = Side::new(body, body.v.clone());
    let c = Side::new(cutter, blown_up(cutter, skew));
    let Meeting { points, on_body, on_cutter, mut edge_body, mut edge_cutter, .. } = meet(&b, &c);

    let (nb, nc) = (b.v.len() as u32, c.v.len() as u32);
    let mut out = Poly { v: b.v.clone(), ..Default::default() };
    out.v.extend_from_slice(&c.v);
    out.v.extend_from_slice(&points);
    let mut maker = Maker { out, points: nb + nc, uv: body.uv.is_some(), colour: body.colour.is_some() };
    // what stays of each: the part inside the other or outside it; and whether it is turned round
    let (b_inside, c_inside) = (op == Op::Intersect, op != Op::Union);
    maker.side(&b, &c, &on_body, &mut edge_body, 0, b_inside, false, None)?;
    maker.side(&c, &b, &on_cutter, &mut edge_cutter, nb, c_inside, op == Op::Cut, cut_mat)?;
    let mut out = maker.out;
    out.sharp = body.sharp.clone();
    out.compact();
    Ok(out)
}

/// The cutter with vertices in one place made one: its rounded edges may have shrunk to nothing, and their two sides must move
/// as one.
fn welded(p: &Poly) -> Poly {
    let mut seen = Cells::with_capacity(p.v.len());
    let mut out = Poly::default();
    let to: Vec<u32> = p
        .v
        .iter()
        .map(|v| {
            let n = out.v.len() as u32;
            let at = seen.find_or_add((*v / 1e-9).to_array().map(|x| x.round_ties_even() as i64), n);
            if at == n {
                out.v.push(*v);
            }
            at
        })
        .collect();
    for (i, f) in p.faces.iter().enumerate() {
        let mut ring: Vec<u32> = f.iter().map(|&k| to[k as usize]).collect();
        ring.dedup();
        while ring.len() > 1 && ring[0] == ring[ring.len() - 1] {
            ring.pop();
        }
        if ring.len() > 2 {
            out.face(&ring, p.mat[i], p.smooth[i]);
        }
    }
    out
}

/// The cutter's vertices moved outward by a millionth of its size.
fn blown_up(p: &Poly, skew: DVec3) -> Vec<DVec3> {
    let mut n = vec![DVec3::ZERO; p.v.len()];
    for (i, f) in p.faces.iter().enumerate() {
        let k = p.normal(i);
        f.iter().for_each(|&v| n[v as usize] += k);
    }
    let (lo, hi) = bounds(&p.v);
    let by = (hi - lo).max_element() * 1e-6;
    p.v.iter().zip(&n).map(|(&v, n)| v + (n.normalize_or_zero() + skew) * by).collect()
}

fn bounds(v: &[DVec3]) -> (DVec3, DVec3) {
    v.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), &p| (lo.min(p), hi.max(p)))
}

struct Maker {
    out: Poly,
    /// Where the new points begin.
    points: u32,
    uv: bool,
    colour: bool,
}

impl Maker {
    /// What stays of one side: what lies in the other solid (`inside`) or outside it. off: where its vertices begin; mat: the
    /// faces' new material (None: their own).
    #[allow(clippy::too_many_arguments)]
    fn side(
        &mut self, me: &Side, other: &Side, curves: &Curves, on: &mut OnEdges, off: u32, inside: bool, turned: bool,
        mat: Option<u16>,
    ) -> Result<()> {
        on.values_mut().for_each(|p| p.sort_by(|a, b| a.0.total_cmp(&b.0)));
        let n = me.p.faces.len();
        // cut faces: their pieces, and what each uncut edge of theirs says about the face beyond it
        let mut pieces: HashMap<u32, Vec<Vec<u32>>> = HashMap::with_capacity(curves.len());
        // 1 stays, -1 goes; what the other solid's box does not touch lies outside it
        let (lo, hi) = bounds(&other.v);
        let mut state: Vec<i8> = (0..n)
            .map(|i| {
                let (a, b) = me.p.faces[i].iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(a, b), &k| {
                    let p = me.v[k as usize];
                    (a.min(p), b.max(p))
                });
                if !(a.cmpgt(hi).any() || b.cmplt(lo).any()) { 0 } else if inside { -1 } else { 1 }
            })
            .collect();
        let mine: Vec<u32> = (0..n as u32).filter(|&f| state[f as usize] == 0).collect();
        let mut known: HashMap<[u32; 2], i8> = HashMap::new();
        for (&f, lines) in curves {
            let ring = &me.p.faces[f as usize];
            let mut border = Vec::with_capacity(ring.len() + 4);
            for k in 0..ring.len() {
                let (a, b) = (ring[k], ring[(k + 1) % ring.len()]);
                border.push(a + off);
                if let Some(p) = on.get(&edge_key(a, b)) {
                    let ids = p.iter().map(|x| x.1 + self.points);
                    if a < b { border.extend(ids) } else { border.extend(ids.rev()) }
                }
            }
            let lines: Vec<[u32; 2]> = lines.iter().map(|l| l.map(|p| p + self.points)).collect();
            let normal = me.p.face_vector(f as usize);
            let mut kept = Vec::new();
            for (piece, within) in split(&self.out.v, &border, &lines, normal)? {
                let stays = within == inside;
                for k in 0..piece.len() {
                    let (a, b) = (piece[k], piece[(k + 1) % piece.len()]);
                    if a < self.points && b < self.points {
                        known.insert(edge_key(a - off, b - off), if stays { 1 } else { -1 });
                    }
                }
                if stays {
                    kept.push(piece);
                }
            }
            pieces.insert(f, kept);
            state[f as usize] = 1;
        }
        // the rest follows its neighbours; a shell no curve touches is asked for as a whole
        let near = Neighbours::new(me.p, &mine);
        let mut stack: Vec<u32> = Vec::new();
        let edges = |f: usize| {
            let r = &me.p.faces[f];
            (0..r.len()).map(move |k| edge_key(r[k], r[(k + 1) % r.len()]))
        };
        if !known.is_empty() {
            for f in mine.iter().map(|&f| f as usize) {
                if state[f] == 0
                    && let Some(s) = edges(f).find_map(|e| known.get(&e))
                {
                    state[f] = *s;
                    stack.push(f as u32);
                }
            }
        }
        let mut tree: Option<Probe> = None;
        for i in 0..=mine.len() {
            while let Some(f) = stack.pop() {
                for g in near.of(f) {
                    if state[*g as usize] == 0 {
                        state[*g as usize] = state[f as usize];
                        stack.push(*g);
                    }
                }
            }
            let Some(first) = mine.get(i).map(|&f| f as usize) else { break };
            if state[first] == 0 {
                let tree = tree.get_or_insert_with(|| Probe::new(&other.v, &other.tris));
                state[first] = if within(other, tree, me.p.centre_of(first, &me.v)) == inside { 1 } else { -1 };
                stack.push(first as u32);
            }
        }
        for f in (0..n).filter(|&f| state[f] > 0) {
            let rings = match pieces.remove(&(f as u32)) {
                Some(p) => p,
                None => vec![me.p.faces[f].iter().map(|v| v + off).collect()],
            };
            for mut ring in rings {
                if turned {
                    ring.reverse();
                }
                self.face(me, f, &ring, off, mat);
            }
        }
        Ok(())
    }

    fn face(&mut self, me: &Side, f: usize, ring: &[u32], off: u32, mat: Option<u16>) {
        let own = &me.p.faces[f];
        self.out.faces.push(ring.iter().copied());
        self.out.mat.push(mat.unwrap_or(me.p.mat[f]));
        self.out.smooth.push(me.p.smooth[f]);
        if !self.uv && !self.colour {
            return;
        }
        // a corner of the old face keeps its data, a new point gets what the face has there
        let at = me.p.faces.span(f).start;
        let weights: Vec<Vec<f64>> = ring
            .iter()
            .map(|&v| {
                let mut w = vec![0.0; own.len()];
                match own.iter().position(|&o| o + off == v) {
                    Some(k) => w[k] = 1.0,
                    None => corner_shares(self.out.v[v as usize], own, &me.v, &mut w),
                }
                w
            })
            .collect();
        if self.uv {
            let to = self.out.uv.get_or_insert_with(Vec::new);
            to.extend(weights.iter().map(|w| match &me.p.uv {
                Some(uv) => w.iter().enumerate().map(|(k, &w)| uv[at + k] * w).sum::<DVec2>(),
                None => DVec2::ZERO,
            }));
        }
        if self.colour {
            let to = self.out.colour.get_or_insert_with(Vec::new);
            to.extend(weights.iter().map(|w| match &me.p.colour {
                Some(c) => std::array::from_fn(|i| w.iter().enumerate().map(|(k, &w)| c[at + k][i] * w as f32).sum()),
                None => [0.0; 4],
            }));
        }
    }
}

/// How much of each corner of a face a point in it takes (mean value coordinates).
fn corner_shares(p: DVec3, face: &[u32], v: &[DVec3], w: &mut [f64]) {
    let n = face.len();
    let d: Vec<DVec3> = face.iter().map(|&i| v[i as usize] - p).collect();
    let half = |k: usize| {
        let (a, b) = (d[k], d[(k + 1) % n]);
        let s = a.length() * b.length() + a.dot(b);
        if s > 0.0 { a.cross(b).length() / s } else { 1e12 } // on the edge between them
    };
    let mut sum = 0.0;
    for k in 0..n {
        w[k] = (half((k + n - 1) % n) + half(k)) / d[k].length().max(1e-300);
        sum += w[k];
    }
    w.iter_mut().for_each(|w| *w /= sum);
}

/// The faces of some that share an edge with each of them.
struct Neighbours {
    start: Vec<u32>,
    faces: Vec<u32>,
}

impl Neighbours {
    fn new(p: &Poly, some: &[u32]) -> Neighbours {
        let mut sides: Vec<(u64, u32)> = Vec::with_capacity(4 * some.len());
        for &i in some {
            let f = &p.faces[i as usize];
            for k in 0..f.len() {
                let [a, b] = edge_key(f[k], f[(k + 1) % f.len()]);
                sides.push(((a as u64) << 32 | b as u64, i));
            }
        }
        sides.sort_unstable();
        let pairs = || sides.chunk_by(|a, b| a.0 == b.0).flat_map(|run| run.windows(2).map(|w| (w[0].1, w[1].1)));
        let mut start = vec![0u32; p.faces.len() + 1];
        pairs().for_each(|(a, b)| {
            start[a as usize + 1] += 1;
            start[b as usize + 1] += 1;
        });
        (0..p.faces.len()).for_each(|i| start[i + 1] += start[i]);
        let (mut at, mut faces) = (start.clone(), vec![0u32; start[p.faces.len()] as usize]);
        pairs().for_each(|(a, b)| {
            for (x, y) in [(a, b), (b, a)] {
                faces[at[x as usize] as usize] = y;
                at[x as usize] += 1;
            }
        });
        Neighbours { start, faces }
    }

    fn of(&self, f: u32) -> &[u32] {
        &self.faces[self.start[f as usize] as usize..self.start[f as usize + 1] as usize]
    }
}

/// Whether a point lies in a closed solid: the first face it sees along an odd direction shows it its back.
fn within(s: &Side, tree: &Probe, p: DVec3) -> bool {
    let d = DVec3::new(0.5377, 0.2913, 0.7911);
    tree.ray(p, d).is_some_and(|h| s.normal(h.face as usize).dot(d) > 0.0)
}

/// Split a face along curves. border: its corners and the points on its edges; lines: pieces of curve between points, directed.
/// Gives polygons wound like the face and whether each lies left of the curves that bound it.
fn split(v: &[DVec3], border: &[u32], lines: &[[u32; 2]], normal: DVec3) -> Result<Vec<(Vec<u32>, bool)>> {
    // the face laid flat
    let z = normal.normalize_or_zero();
    let x = z.any_orthonormal_vector();
    let y = z.cross(x);
    let o = v[border[0] as usize];
    let flat = |i: u32| {
        let p = v[i as usize] - o;
        DVec2::new(p.dot(x), p.dot(y))
    };
    // half edges: the border one way, the curves both
    let mut half: Vec<(u32, u32, i8)> = Vec::with_capacity(border.len() + 2 * lines.len());
    for k in 0..border.len() {
        half.push((border[k], border[(k + 1) % border.len()], 0));
    }
    for &[a, b] in lines {
        if a != b {
            half.extend([(a, b, 1), (b, a, -1)]);
        }
    }
    let mut leave: HashMap<u32, Vec<usize>> = HashMap::with_capacity(half.len());
    half.iter().enumerate().for_each(|(i, h)| leave.entry(h.0).or_default().push(i));
    let mut used = vec![false; half.len()];
    let (mut outer, mut holes) = (Vec::new(), Vec::new());
    for first in 0..half.len() {
        if used[first] {
            continue;
        }
        let (mut ring, mut left) = (Vec::new(), 0i32);
        let mut h = first;
        loop {
            used[h] = true;
            ring.push(half[h].0);
            left += half[h].2 as i32;
            let (a, b, _) = half[h];
            // turn as far left as there is a way: the piece stays on the left
            let back = flat(a) - flat(b);
            let turn = |i: &usize| {
                let d = flat(half[*i].1) - flat(b);
                let t = back.perp_dot(d).atan2(back.dot(d)); // from the way back, counter-clockwise
                if t <= 0.0 { t + std::f64::consts::TAU } else { t }
            };
            let next = leave.get(&b).into_iter().flatten().copied().filter(|i| !used[*i] || *i == first);
            let ways: Vec<usize> = next.filter(|i| half[*i].1 != a || leave[&b].len() == 1).collect();
            let Some(n) = ways.into_iter().max_by(|i, j| turn(i).total_cmp(&turn(j))) else {
                bail!("a cut that does not close: is the cutter a closed solid?");
            };
            if n == first {
                break;
            }
            h = n;
        }
        let area: f64 = (0..ring.len()).map(|k| flat(ring[k]).perp_dot(flat(ring[(k + 1) % ring.len()]))).sum();
        if area > 0.0 { outer.push((ring, left > 0, area)) } else { holes.push(ring) }
    }
    let mut out = Vec::with_capacity(outer.len());
    let mut own: Vec<Vec<Vec<u32>>> = vec![Vec::new(); outer.len()];
    for hole in holes {
        // the smallest polygon round it
        let p = flat(hole[0]);
        let round = (0..outer.len())
            .filter(|&i| !hole.iter().all(|h| outer[i].0.contains(h)) && contains(&outer[i].0, p, &flat))
            .min_by(|&i, &j| outer[i].2.total_cmp(&outer[j].2));
        if let Some(i) = round {
            own[i].push(hole);
        }
    }
    for ((ring, left, _), holes) in outer.into_iter().zip(own) {
        if holes.is_empty() {
            out.push((ring, left));
            continue;
        }
        // a hole lies right of a curve when the piece round it is the outside
        let left = left || {
            let h = &holes[0];
            half.iter().any(|e| e.2 == 1 && e.0 == h[0] && e.1 == h[1 % h.len()])
        };
        out.extend(open(ring, holes, &flat).into_iter().map(|p| (p, left)));
    }
    Ok(out)
}

fn contains(ring: &[u32], p: DVec2, flat: &impl Fn(u32) -> DVec2) -> bool {
    let mut odd = false;
    for k in 0..ring.len() {
        let (a, b) = (flat(ring[k]), flat(ring[(k + 1) % ring.len()]));
        if (a.y > p.y) != (b.y > p.y) && p.x < a.x + (b.x - a.x) * (p.y - a.y) / (b.y - a.y) {
            odd = !odd;
        }
    }
    odd
}

/// A polygon with holes as convex polygons: joined to its holes, cut into triangles, and those put together again while they
/// stay convex.
fn open(mut ring: Vec<u32>, mut holes: Vec<Vec<u32>>, flat: &impl Fn(u32) -> DVec2) -> Vec<Vec<u32>> {
    let right = |h: &[u32]| h.iter().map(|&i| flat(i).x).fold(f64::NEG_INFINITY, f64::max);
    holes.sort_by(|a, b| right(b).total_cmp(&right(a)));
    for i in 0..holes.len() {
        // from the hole's rightmost point to the nearest corner it sees
        let h = &holes[i];
        let k = (0..h.len()).max_by(|&a, &b| flat(h[a]).x.total_cmp(&flat(h[b]).x)).unwrap_or(0);
        let p = flat(h[k]);
        let clear = |q: DVec2| {
            let crosses = |r: &[u32]| {
                (0..r.len()).any(|j| {
                    let (a, b) = (flat(r[j]), flat(r[(j + 1) % r.len()]));
                    if a == p || b == p || a == q || b == q {
                        return false;
                    }
                    let side = |a: DVec2, b: DVec2, c: DVec2| (b - a).perp_dot(c - a);
                    side(p, q, a) * side(p, q, b) <= 0.0 && side(a, b, p) * side(a, b, q) <= 0.0
                })
            };
            !crosses(&ring) && !holes[i..].iter().any(|h| crosses(h))
        };
        let mut order: Vec<usize> = (0..ring.len()).collect();
        order.sort_by(|&a, &b| flat(ring[a]).distance_squared(p).total_cmp(&flat(ring[b]).distance_squared(p)));
        // a corner that stands twice in the ring (at a bridge) is taken where the hole lies inside its angle
        let opens = |j: usize| {
            let n = ring.len();
            let (a, b, c) = (flat(ring[(j + n - 1) % n]), flat(ring[j]), flat(ring[(j + 1) % n]));
            let (out, back, to) = (c - b, a - b, p - b);
            let angle = |d: DVec2| {
                let t = out.perp_dot(d).atan2(out.dot(d));
                if t < 0.0 { t + std::f64::consts::TAU } else { t }
            };
            angle(to) <= angle(back)
        };
        let j = order.iter().copied().find(|&j| opens(j) && clear(flat(ring[j]))).unwrap_or(order[0]);
        let bridge: Vec<u32> = (0..=h.len()).map(|n| h[(k + n) % h.len()]).chain([ring[j]]).collect();
        ring.splice(j + 1..j + 1, bridge);
    }
    convex(ears(&ring, flat), flat)
}

/// A simple polygon (it may touch itself along bridges) as triangles.
fn ears(ring: &[u32], flat: &impl Fn(u32) -> DVec2) -> Vec<Vec<u32>> {
    let mut r = ring.to_vec();
    let mut out = Vec::with_capacity(r.len());
    let turn = |a: DVec2, b: DVec2, c: DVec2| (b - a).perp_dot(c - b);
    let mut at = 0;
    while r.len() > 3 {
        let n = r.len();
        let ear = |i: usize| {
            let [ia, ib, ic] = [r[(i + n - 1) % n], r[i], r[(i + 1) % n]];
            let (a, b, c) = (flat(ia), flat(ib), flat(ic));
            turn(a, b, c) > 0.0
                && !r.iter().any(|&q| {
                    let p = flat(q);
                    q != ia && q != ib && q != ic && turn(a, b, p) >= 0.0 && turn(b, c, p) >= 0.0 && turn(c, a, p) >= 0.0
                })
        };
        let i = (at..at + n).map(|i| i % n).find(|&i| ear(i)).unwrap_or(at % n);
        let t = vec![r[(i + n - 1) % n], r[i], r[(i + 1) % n]];
        if turn(flat(t[0]), flat(t[1]), flat(t[2])) > 0.0 {
            out.push(t);
        }
        r.remove(i);
        at = i + 1;
    }
    out.push(r);
    out
}

/// Put polygons together across the edges they share while the result stays convex.
fn convex(mut parts: Vec<Vec<u32>>, flat: &impl Fn(u32) -> DVec2) -> Vec<Vec<u32>> {
    let mut i = 0;
    while i < parts.len() {
        let mut k = 0;
        while k < parts[i].len() {
            let (a, b) = (parts[i][k], parts[i][(k + 1) % parts[i].len()]);
            let other = (i + 1..parts.len()).find_map(|j| {
                let p = &parts[j];
                (0..p.len()).find(|&m| p[m] == b && p[(m + 1) % p.len()] == a).map(|m| (j, m))
            });
            if let Some((j, m)) = other {
                let (p, q) = (&parts[i], &parts[j]);
                let mut joined: Vec<u32> = (0..p.len()).map(|n| p[(k + 1 + n) % p.len()]).collect(); // b ... a
                joined.extend((2..q.len()).map(|n| q[(m + n) % q.len()])); // what lies between a and b beyond
                let n = joined.len();
                let bends = |s: usize| {
                    let [x, y, z] = [joined[(s + n - 1) % n], joined[s % n], joined[(s + 1) % n]].map(flat);
                    (y - x).perp_dot(z - y) >= 0.0
                };
                if bends(0) && bends(p.len() - 1) {
                    parts[i] = joined;
                    parts.swap_remove(j);
                    k = 0;
                    continue;
                }
            }
            k += 1;
        }
        i += 1;
    }
    parts
}

impl Poly {
    fn centre_of(&self, i: usize, v: &[DVec3]) -> DVec3 {
        let f = &self.faces[i];
        f.iter().map(|&k| v[k as usize]).sum::<DVec3>() / f.len() as f64
    }
}
