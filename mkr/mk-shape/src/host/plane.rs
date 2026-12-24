//! `geo`: searches in the plane. What a file would ask by holding every point against every edge, with the very same answer
//! to the last bit: a search only chooses which pairs are looked at, and the sum done on a pair is the one the Python did.
//!
//! - `geo.distance(Q, poly)`: from each point to the nearest edge of a closed outline.
//! - `geo.inside(Q, poly)`: whether each point is inside it (even-odd).
//! - `geo.crossings(poly)`: where it crosses itself.
//! - `geo.raster(poly, x0, z0, px, w, h)`: how much of each pixel it covers.
//! - `geo.delaunay(P)`: triangles between points.

use std::cell::Cell;

use glam::DVec2;
use mk_kit::slab;

use super::geo::Take;
use crate::eyes::wide::fast;
use crate::lang::{Array, Call, Res, Value, value_error};

pub(super) const WORDS: &[&str] = &["crossings", "delaunay", "distance", "inside", "raster"];

/// `None`: it is none of these.
pub(super) fn word(name: &str, call: &Call) -> Res<Option<Value>> {
    let a = Take(call);
    Ok(Some(match name {
        // (Q, poly, least, closed, edges, from_start): the points Q (..., 2) and an outline (n, 2). `least`: the square of the
        // length a shorter edge counts as; `closed=False`: a path, no edge from its last point to the first; `edges=False`:
        // to its points alone. `from_start`: the way from an edge's first point, less the way along the edge, and not from
        // the nearest point on it: the same but for the last bit
        "distance" => {
            call.only(&["Q", "poly", "least", "closed", "edges", "from_start"])?;
            let p = outline(a.need(1, "poly")?, "poly")?;
            let kind = if !a.flag(4, "edges", true)? {
                Kind::Points
            } else if a.flag(3, "closed", true)? {
                Kind::Closed
            } else {
                Kind::Open
            };
            if ways(&p, kind).next().is_none() {
                return Err(value_error("distance: an outline without edges"));
            }
            let (least, from_start) = (a.num(2, "least", 1e-12)?, a.flag(5, "from_start", false)?);
            points(a.need(0, "Q")?, "Q", |q, shape| Array::floats(distances(q, &p, kind, least, from_start), shape).value())?
        }
        // (Q, poly, least): `least`: the height an edge of less counts as having
        "inside" => {
            call.only(&["Q", "poly", "least"])?;
            let (p, least) = (outline(a.need(1, "poly")?, "poly")?, a.num(2, "least", 0.0)?);
            points(a.need(0, "Q")?, "Q", |q, shape| Array::from(inside(q, &p, least), shape).value())?
        }
        // (poly): [(i, j, t)]: edge i crosses the later edge j, no neighbour of it, at the share t of its length
        "crossings" => {
            call.only(&["poly"])?;
            let all = crossings(&outline(a.need(0, "poly")?, "poly")?);
            all.into_iter().map(|(i, j, t)| Value::tuple(vec![i.into(), j.into(), t.into()])).collect::<Vec<_>>().into()
        }
        // (poly, x0, z0, px, w, h, ss): (h, w) shares 0 to 1, the top row first, of ss x ss samples a pixel
        "raster" => {
            call.only(&["poly", "x0", "z0", "px", "w", "h", "ss"])?;
            let (p, px, ss) = (outline(a.need(0, "poly")?, "poly")?, a.req(3, "px")?, a.whole(6, "ss", 4)?);
            if !(px > 0.0 && ss > 0) {
                return Err(value_error(format!("raster: pixels of {px} m, {ss} x {ss} samples each")));
            }
            let [w, h] = [a.need(4, "w")?.need_whole("w")?, a.need(5, "h")?.need_whole("h")?].map(|n| n.max(0) as usize);
            Array::floats(raster(&p, DVec2::new(a.req(1, "x0")?, a.req(2, "z0")?), px, [w, h], ss), &[h, w]).value()
        }
        // (P): (k, 3) numbers of the points (n, 2), counter-clockwise, no point inside the circle of a triangle
        "delaunay" => {
            call.only(&["P"])?;
            let t = slab::delaunay(&outline(a.need(0, "P")?, "P")?, 1e-18);
            Array::ints(t.iter().flatten().map(|&i| i.into()).collect(), &[t.len(), 3]).value()
        }
        _ => return Ok(None),
    }))
}

/// The points of an array (..., 2), and the shape of what is said of each.
fn points<R>(v: &Value, what: &str, f: impl FnOnce(&[[f64; 2]], &[usize]) -> R) -> Res<R> {
    let a = Array::of(v)?;
    let Some((2, shape)) = a.shape().split_last() else {
        return Err(value_error(format!("{what}: points of two numbers are needed, not an array of shape {:?}", a.shape())));
    };
    Ok(match a.kind() {
        crate::lang::array::Kind::Float => a.read(|v: &[f64]| f(v.as_chunks().0, shape)),
        _ => f(a.to_floats().as_chunks().0, shape),
    })
}
fn outline(v: &Value, what: &str) -> Res<Vec<DVec2>> {
    points(v, what, |p, _| p.iter().map(|p| DVec2::from(*p)).collect())
}

// =====================================================================================================================
// what lies near, in the order of the outline
// =====================================================================================================================
/// Boxes round ever shorter runs of an outline's edges, since what follows on an outline lies near.
struct Runs(Vec<Run>);

/// The runs lie one after another as they are gone through: a run, then its two halves.
struct Run {
    lo: DVec2,
    hi: DVec2,
    /// Its edges.
    from: usize,
    to: usize,
    /// The run after it and all its parts.
    next: usize,
}

/// A box round two; a number that is none is passed over.
fn wider(a: (DVec2, DVec2), b: &(DVec2, DVec2)) -> (DVec2, DVec2) {
    (DVec2::new(a.0.x.min(b.0.x), a.0.y.min(b.0.y)), DVec2::new(a.1.x.max(b.1.x), a.1.y.max(b.1.y)))
}

impl Runs {
    /// Edges a run is not parted below.
    const SHORT: usize = 8;

    fn new(boxes: &[(DVec2, DVec2)]) -> Runs {
        let mut r = Runs(Vec::with_capacity(boxes.len()));
        if !boxes.is_empty() {
            r.part(boxes, 0, boxes.len());
        }
        r
    }
    fn part(&mut self, boxes: &[(DVec2, DVec2)], from: usize, to: usize) -> (DVec2, DVec2) {
        let me = self.0.len();
        self.0.push(Run { lo: DVec2::ZERO, hi: DVec2::ZERO, from, to, next: 0 });
        let (lo, hi) = if to - from <= Runs::SHORT {
            boxes[from..to].iter().fold((DVec2::INFINITY, DVec2::NEG_INFINITY), wider)
        } else {
            let half = from + (to - from).div_ceil(2 * Runs::SHORT) * Runs::SHORT;
            let a = self.part(boxes, from, half);
            wider(a, &self.part(boxes, half, to))
        };
        self.0[me] = Run { lo, hi, from, to, next: self.0.len() };
        (lo, hi)
    }
    /// The short runs that `may` hold something, in the outline's order; a run it is false for is passed with all its parts.
    fn each(&self, mut may: impl FnMut(&Run) -> bool, mut take: impl FnMut(usize, usize)) {
        let mut i = 0;
        while let Some(r) = self.0.get(i) {
            if !may(r) {
                i = r.next;
                continue;
            }
            i += 1;
            if r.next == i {
                take(r.from, r.to);
            }
        }
    }
}

/// The edges of the closed outline.
fn edges(p: &[DVec2]) -> impl Iterator<Item = (DVec2, DVec2)> + Clone + '_ {
    p.iter().copied().zip(p.iter().copied().cycle().skip(1))
}
fn boxes(ends: impl Iterator<Item = (DVec2, DVec2)>) -> Vec<(DVec2, DVec2)> {
    ends.map(|(a, b)| wider((a, a), &(b, b))).collect()
}

// =====================================================================================================================
// distance
// =====================================================================================================================
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Closed,
    Open,
    Points,
}

/// The first point of each edge and the way to its end: none, for the points alone.
fn ways(p: &[DVec2], kind: Kind) -> impl Iterator<Item = (DVec2, DVec2)> + Clone + '_ {
    let n = if kind == Kind::Open { p.len().saturating_sub(1) } else { p.len() };
    edges(p).take(n).map(move |(a, b)| (a, if kind == Kind::Points { DVec2::ZERO } else { b - a }))
}
/// The square of the length of an edge, `least` for less.
fn square(ab: DVec2, least: f64) -> f64 {
    floor(ab.x * ab.x + ab.y * ab.y, least)
}
/// The square of the way from a point to an edge.
#[inline(always)]
fn square_to(q: DVec2, a: DVec2, ab: DVec2, square: f64, from_start: bool) -> f64 {
    let (px, py) = (q.x - a.x, q.y - a.y);
    let t = (px * ab.x + py * ab.y) / square;
    let t = if t < 0.0 { 0.0 } else { t };
    let t = if t > 1.0 { 1.0 } else { t };
    let (dx, dy) = if from_start { (px - t * ab.x, py - t * ab.y) } else { (q.x - (a.x + t * ab.x), q.y - (a.y + t * ab.y)) };
    dx * dx + dy * dy
}

/// From each point to the nearest edge.
fn distances(q: &[[f64; 2]], p: &[DVec2], kind: Kind, least: f64, from_start: bool) -> Vec<f64> {
    // a few points are not worth sorting the outline for; and squares without end, or what is no number, are met by every
    // pair, where what is none stays none
    let far = if q.len() < FEW { f64::INFINITY } else { farthest(q.iter().copied().chain(p.iter().map(|p| p.to_array()))) };
    if far > 1e100 {
        let nearer = |a: f64, b: f64| if !a.is_nan() && (b.is_nan() || b < a) { b } else { a };
        let each = ways(p, kind).map(|(a, ab)| (a, ab, square(ab, least)));
        return q.iter().map(|&q| each.clone().fold(f64::INFINITY, |d, (a, ab, s)| nearer(d, square_to(q.into(), a, ab, s, from_start))).sqrt()).collect();
    }
    searched(q, &Edges::new(p, kind, least), far, from_start)
}
/// Fewer points than this are held against every edge.
const FEW: usize = 16;

struct Edges {
    a: Vec<DVec2>,
    ab: Vec<DVec2>,
    square: Vec<f64>,
    runs: Runs,
    /// About how long the short runs are.
    grain: f64,
}

impl Edges {
    fn new(p: &[DVec2], kind: Kind, least: f64) -> Edges {
        let (a, ab): (Vec<_>, Vec<_>) = ways(p, kind).unzip();
        let runs = Runs::new(&boxes(a.iter().zip(&ab).map(|(a, ab)| (*a, *a + *ab))));
        let short = runs.0.iter().enumerate().filter(|(i, r)| r.next == i + 1).map(|(_, r)| (r.hi - r.lo).max_element());
        let (sum, count) = short.fold((0.0, 0.0), |(s, n), x| (s + x, n + 1.0));
        Edges { square: ab.iter().map(|ab| square(*ab, least)).collect(), a, ab, runs, grain: sum / count }
    }
}
/// numpy's `maximum`: no number stays none.
fn floor(x: f64, least: f64) -> f64 {
    if x < least { least } else { x }
}
/// The greatest size of a number among them; without end if one is none.
fn farthest(p: impl Iterator<Item = [f64; 2]>) -> f64 {
    p.flatten().fold(0.0, |far, x| if x.is_nan() { f64::INFINITY } else { x.abs().max(far) })
}

/// Points that are asked about together.
const BLOCK: usize = 8;

struct Block {
    x: [f64; BLOCK],
    y: [f64; BLOCK],
    /// The square of the way to the nearest edge so far.
    best: [f64; BLOCK],
}

fast! {
    /// Holds a block's points against edges; the greatest of their squares after.
    fn meet(b: &mut Block, a: &[DVec2], ab: &[DVec2], square: &[f64], from_start: bool) -> f64 {
        for ((a, ab), square) in a.iter().zip(ab).zip(square) {
            for i in 0..BLOCK {
                let d = square_to(DVec2::new(b.x[i], b.y[i]), *a, *ab, *square, from_start);
                b.best[i] = if d < b.best[i] { d } else { b.best[i] };
            }
        }
        b.best.iter().fold(0.0, |m, d| if *d > m { *d } else { m })
    }
}

/// [`distances`], of points the numbers of which and of whose edges are no greater than `far`.
fn searched(q: &[[f64; 2]], e: &Edges, far: f64, from_start: bool) -> Vec<f64> {
    let mut out = Vec::with_capacity(q.len());
    // what rounding may put a point of an edge beside it, and more
    let slack = far * 1e-14;
    // the edges that were nearest to the points before: a first reach for the next
    let mut near = (0, e.runs.0.iter().map(|r| r.to).min().unwrap_or(0));
    let mut rest = q;
    while !rest.is_empty() {
        // as many as lie together
        let mut n = rest.len().min(BLOCK);
        let (mut lo, mut hi);
        loop {
            (lo, hi) = rest[..n].iter().fold((DVec2::INFINITY, DVec2::NEG_INFINITY), |(lo, hi), q| (lo.min(DVec2::from(*q)), hi.max(DVec2::from(*q))));
            if n <= 4 || (hi - lo).max_element() <= 2.0 * e.grain {
                break;
            }
            n = n.div_ceil(2);
        }
        let (now, later) = rest.split_at(n);
        rest = later;
        // the last once more where there are fewer
        let at = |k: usize| std::array::from_fn(|i| now[i.min(n - 1)][k]);
        let mut b = Block { x: at(0), y: at(1), best: [f64::INFINITY; BLOCK] };
        let mut against = |from: usize, to: usize| meet(&mut b, &e.a[from..to], &e.ab[from..to], &e.square[from..to], from_start);
        let first = near;
        let reach = Cell::new(against(first.0, first.1));
        e.runs.each(
            |r| {
                let gap = ((r.lo - hi).max(lo - r.hi) - slack).max(DVec2::ZERO);
                gap.x * gap.x + gap.y * gap.y <= reach.get()
            },
            |from, to| {
                if from != first.0 {
                    let now = against(from, to);
                    if now < reach.get() {
                        reach.set(now);
                        near = (from, to);
                    }
                }
            },
        );
        out.extend(b.best[..n].iter().map(|d| d.sqrt()));
    }
    out
}

// =====================================================================================================================
// inside, crossings, raster
// =====================================================================================================================
/// Where the edge crosses the row at `y`, one of its ends being above it and one not.
fn at_row(a: DVec2, b: DVec2, y: f64, least: f64) -> f64 {
    let rise = b.y - a.y;
    a.x + (y - a.y) * (b.x - a.x) / if rise.abs() < least { least } else { rise }
}

/// Whether an odd number of edges cross the point's row beyond it.
fn inside(q: &[[f64; 2]], p: &[DVec2], least: f64) -> Vec<bool> {
    if q.len() < FEW {
        let beyond = |x: f64, y: f64| edges(p).filter(|&(a, b)| (a.y > y) != (b.y > y) && x < at_row(a, b, y, least)).count();
        return q.iter().map(|&[x, y]| beyond(x, y) % 2 == 1).collect();
    }
    let runs = Runs::new(&boxes(edges(p)));
    // points in rows are common: the crossings of the last row asked about
    let (mut row, mut found) = (f64::NAN, Vec::new());
    q.iter().map(|&[x, y]| {
        if y != row {
            row = y;
            found.clear();
            runs.each(|r| r.lo.y <= y && y < r.hi.y, |from, to| {
                for i in from..to {
                    let (a, b) = (p[i], p[if i + 1 == p.len() { 0 } else { i + 1 }]);
                    if (a.y > y) != (b.y > y) {
                        found.push(at_row(a, b, y, least));
                    }
                }
            });
        }
        found.iter().filter(|&&c| x < c).count() % 2 == 1
    }).collect()
}

/// Every pair of edges i < j that are not neighbours and cross, by i and then j, and where along i.
fn crossings(p: &[DVec2]) -> Vec<(usize, usize, f64)> {
    let (n, boxes) = (p.len(), boxes(edges(p)));
    let runs = Runs::new(&boxes);
    let way = |i: usize| (p[i], p[if i + 1 == n { 0 } else { i + 1 }] - p[i]);
    let mut out = Vec::new();
    for (i, &(lo, hi)) in boxes.iter().enumerate() {
        let (a, r) = way(i);
        let meets = |l: DVec2, h: DVec2| lo.x <= h.x && l.x <= hi.x && lo.y <= h.y && l.y <= hi.y;
        runs.each(|r| r.to > i + 2 && meets(r.lo, r.hi), |from, to| {
            for j in from.max(i + 2)..to {
                if !meets(boxes[j].0, boxes[j].1) || (i == 0 && j == n - 1) {
                    continue;
                }
                let (c, s) = way(j);
                let (q, den) = (c - a, r.x * s.y - r.y * s.x);
                if den.abs() > 1e-18 {
                    let (t, u) = ((q.x * s.y - q.y * s.x) / den, (q.x * r.y - q.y * r.x) / den);
                    if t > 0.0 && t < 1.0 && u > 0.0 && u < 1.0 {
                        out.push((i, j, t));
                    }
                }
            }
        });
    }
    out
}

/// The share of each pixel that the outline covers (even-odd), by the samples in it.
fn raster(p: &[DVec2], from: DVec2, px: f64, [w, h]: [usize; 2], ss: usize) -> Vec<f64> {
    let samples = |n: usize, from: f64| (0..n * ss).map(|k| from + (k as f64 + 0.5) * px / ss as f64).collect::<Vec<f64>>();
    let (xs, ys) = (samples(w, from.x), samples(h, from.y));
    // the crossings of every row of samples, each row's by x
    let mut found: Vec<(usize, f64)> = Vec::new();
    for (a, b) in edges(p) {
        let (lo, hi) = (a.y.min(b.y), a.y.max(b.y));
        for k in ys.partition_point(|y| *y < lo)..ys.partition_point(|y| *y < hi) {
            found.push((k, at_row(a, b, ys[k], 0.0)));
        }
    }
    found.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let mut out = vec![0.0; w * h];
    for row in found.chunk_by(|a, b| a.0 == b.0) {
        let at = (h - 1 - row[0].0 / ss) * w;
        let out = &mut out[at..at + w];
        for pair in row.as_chunks::<2>().0 {
            let [i, j] = pair.map(|(_, c)| xs.partition_point(|x| *x <= c));
            let mut i = i;
            while i < j {
                let end = j.min((i / ss + 1) * ss);
                out[i / ss] += (end - i) as f64;
                i = end;
            }
        }
    }
    let all = (ss * ss) as f64;
    out.iter_mut().for_each(|x| *x /= all);
    out
}
