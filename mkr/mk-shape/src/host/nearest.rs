//! Nearest points for the character maker's files.
//!
//! `t = kdtree(points)` (scipy's `cKDTree` in the Python):
//! - `t.query(p)`: the distances and places of the nearest points; with `k` the k nearest of each, near to far.
//! - `t.query_ball_point(p, r)`: the places of the points within `r` (one, or one for each), least place first;
//!   `return_sorted=False`: as they lie in the tree.
//!
//! The tree is laid out and gone through as scipy's is, down to its library's way of finding a median, because of ties: of
//! two triangles that share an edge, or the mirrored two on either side of her, the Python takes whichever scipy tells
//! first, and what follows (whose weights a vertex gets) hangs on it.
//!
//! `edge_distance(verts, faces, start)`: the shortest way along a mesh's edges from the vertices `start` to every vertex, and
//! which of them each is nearest to (inf and -1 where none reaches).

use crate::lang::{Array, Call, Handle, Res, Value, type_error, value_error};
use glam::DVec3;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::ops::Range;

pub(super) const WORDS: &[&str] = &["edge_distance", "kdtree"];
pub(super) const MEMBERS: &[&str] = &["query", "query_ball_point"];
pub(super) const KIND: &str = "tree";

/// Runs this short are gone through point by point.
const LEAF: usize = 16;

/// A k-d tree over points.
#[derive(Debug)]
pub struct Tree {
    points: Vec<DVec3>,
    /// The places of the points, near ones together: what every node has is a run of it.
    at: Vec<u32>,
    /// The first is the whole.
    nodes: Vec<Node>,
    low: DVec3,
    high: DVec3,
}

#[derive(Debug)]
struct Node {
    run: Range<usize>,
    /// The axis it is parted across and where; none for a leaf.
    split: Option<(usize, f64)>,
    /// The nodes of the points under that, and of the others.
    parts: [usize; 2],
}

impl Tree {
    pub fn new(points: Vec<DVec3>) -> Tree {
        let start = (DVec3::INFINITY, DVec3::NEG_INFINITY);
        let (low, high) = points.iter().fold(start, |(lo, hi), p| (lo.min(*p), hi.max(*p)));
        let mut tree = Tree { at: (0..points.len() as u32).collect(), points, nodes: Vec::new(), low, high };
        tree.part(0..tree.at.len());
        tree
    }

    fn part(&mut self, run: Range<usize>) -> usize {
        let me = self.nodes.len();
        self.nodes.push(Node { run: run.clone(), split: None, parts: [0; 2] });
        if run.len() <= LEAF {
            return me;
        }
        let points = &self.points;
        let at = &mut self.at[run.clone()];
        let start = (DVec3::INFINITY, DVec3::NEG_INFINITY);
        let (lo, hi) = at.iter().map(|&i| points[i as usize]).fold(start, |(lo, hi), p| (lo.min(p), hi.max(p)));
        // across the way it is longest
        let long = (hi - lo).to_array();
        let axis = (0..3).fold(0, |a, b| if long[b] > long[a] { b } else { a });
        if long[axis] <= 0.0 {
            return me;
        }
        let along = |i: u32| points[i as usize][axis];
        let half = at.len() / 2;
        select(at, half, along);
        let mut split = along(at[half]);
        let mut under = parted(&mut at[..half], |i| along(i) < split);
        if under == 0 {
            // the median is the least there is
            split = at.iter().map(|&i| along(i)).fold(f64::INFINITY, f64::min).next_up();
            under = parted(at, |i| along(i) < split);
        }
        let parts = [self.part(run.start..run.start + under), self.part(run.start + under..run.end)];
        self.nodes[me].split = Some((axis, split));
        self.nodes[me].parts = parts;
        me
    }

    fn squared(&self, p: DVec3, i: u32) -> f64 {
        let d = self.points[i as usize] - p;
        d.x * d.x + d.y * d.y + d.z * d.z
    }

    /// The `k` nearest points, near to far: squared distance and place.
    pub fn nearest(&self, p: DVec3, k: usize) -> Vec<(f64, u32)> {
        let mut found: Heap<u32> = Heap(Vec::with_capacity(k + 1));
        let mut wait: Heap<(usize, [f64; 3])> = Heap(Vec::new());
        let mut reach = f64::INFINITY;
        let out = (self.low - p).max(p - self.high).max(DVec3::ZERO);
        let mut sides = (out * out).to_array();
        let mut far = sides[0] + sides[1] + sides[2];
        let mut node = 0;
        loop {
            let Node { run, split, parts } = &self.nodes[node];
            let Some((axis, split)) = *split else {
                for &i in &self.at[run.clone()] {
                    let d = self.squared(p, i);
                    if d < reach {
                        if found.0.len() == k {
                            found.pop();
                        }
                        found.push(-d, i);
                        if found.0.len() == k {
                            reach = -found.0[0].0;
                        }
                    }
                }
                let Some((f, (n, s))) = wait.pop() else { break };
                (far, node, sides) = (f, n, s);
                continue;
            };
            if far > reach {
                break;
            }
            let (near, other) = if p[axis] < split { (parts[0], parts[1]) } else { (parts[1], parts[0]) };
            let side = (p[axis] - split) * (p[axis] - split);
            let mut beyond = sides;
            let away = far + (side - beyond[axis]);
            beyond[axis] = side;
            // rounding can put the other side nearer
            let mut later = (away, other, beyond);
            node = near;
            if far > away {
                later = (far, near, sides);
                (far, node, sides) = (away, other, beyond);
            }
            if later.0 <= reach {
                wait.push(later.0, (later.1, later.2));
            }
        }
        let mut out: Vec<_> = std::iter::from_fn(|| found.pop()).map(|(d, i)| (-d, i)).collect();
        out.reverse();
        out
    }

    /// The places of the points as they lie in the tree.
    pub fn order(&self) -> &[u32] {
        &self.at
    }

    /// The places of the points within `r` of `p` as they lie in the tree.
    fn within(&self, p: DVec3, r: f64) -> Vec<u32> {
        let mut out = Vec::new();
        self.go(0, p, r, &mut out);
        out
    }

    fn go(&self, node: usize, p: DVec3, r: f64, out: &mut Vec<u32>) {
        let Node { run, split, parts } = &self.nodes[node];
        let Some((axis, split)) = *split else {
            out.extend(self.at[run.clone()].iter().filter(|i| self.squared(p, **i) <= r * r));
            return;
        };
        let off = p[axis] - split;
        if off <= r {
            self.go(parts[0], p, r, out);
        }
        if -off <= r {
            self.go(parts[1], p, r, out);
        }
    }
}

/// The smallest on top; which of two alike comes first is scipy's heap's choice.
struct Heap<T>(Vec<(f64, T)>);
impl<T> Heap<T> {
    fn push(&mut self, key: f64, what: T) {
        let h = &mut self.0;
        h.push((key, what));
        let mut i = h.len() - 1;
        while i > 0 && h[i].0 < h[(i - 1) / 2].0 {
            h.swap(i, (i - 1) / 2);
            i = (i - 1) / 2;
        }
    }
    fn pop(&mut self) -> Option<(f64, T)> {
        let h = &mut self.0;
        if h.is_empty() {
            return None;
        }
        let top = h.swap_remove(0);
        let mut i = 0;
        loop {
            let (j, k) = (2 * i + 1, 2 * i + 2);
            let less = |a: usize| a < h.len() && h[i].0 > h[a].0;
            if !less(j) && !less(k) {
                return Some(top);
            }
            let l = if k < h.len() && h[j].0 > h[k].0 { k } else { j };
            h.swap(i, l);
            i = l;
        }
    }
}

/// Brings the item that belongs at `nth` there, the smaller ones before it: the steps of C++'s `nth_element` as GNU's
/// library takes them, so that the others come to lie as they do there.
fn select(at: &mut [u32], nth: usize, key: impl Fn(u32) -> f64) {
    let less = |a: u32, b: u32| key(a) < key(b);
    let (mut from, mut to) = (0, at.len());
    let mut turns = 2 * at.len().ilog2();
    while to - from > 3 {
        if turns == 0 {
            at[from..to].sort_by(|a, b| key(*a).total_cmp(&key(*b)));
            return;
        }
        turns -= 1;
        // the middle one of three goes first
        let (a, b, c) = (from + 1, from + (to - from) / 2, to - 1);
        let (x, y, z) = (at[a], at[b], at[c]);
        let pick = match (less(x, y), less(y, z), less(x, z)) {
            (true, true, _) | (false, false, false) => b,
            (true, false, true) | (false, true, false) => c,
            _ => a,
        };
        at.swap(from, pick);
        let middle = at[from];
        let (mut i, mut j) = (from + 1, to);
        loop {
            while less(at[i], middle) {
                i += 1;
            }
            j -= 1;
            while less(middle, at[j]) {
                j -= 1;
            }
            if i >= j {
                break;
            }
            at.swap(i, j);
            i += 1;
        }
        if i <= nth { from = i } else { to = i }
    }
    for i in from + 1..to {
        let mut j = i;
        while j > from && less(at[j], at[j - 1]) {
            at.swap(j, j - 1);
            j -= 1;
        }
    }
}

/// The items that are `first` before the others, as C++'s `partition` does it; how many.
fn parted(at: &mut [u32], first: impl Fn(u32) -> bool) -> usize {
    let (mut i, mut j) = (0, at.len());
    loop {
        while i < j && first(at[i]) {
            i += 1;
        }
        if i == j {
            return i;
        }
        j -= 1;
        while i < j && !first(at[j]) {
            j -= 1;
        }
        if i == j {
            return i;
        }
        at.swap(i, j);
        i += 1;
    }
}

/// The same; points of two numbers lie at height 0.
fn flat_too(v: &Value, what: &str) -> Res<(Vec<DVec3>, bool)> {
    let a = Array::of(v)?;
    match a.shape() {
        [2] | [_, 2] => Ok((a.to_floats().chunks_exact(2).map(|p| DVec3::new(p[0], p[1], 0.0)).collect(), a.rank() == 1)),
        _ => points(v, what),
    }
}
/// Points (n, 3), or one point (3,), and whether it is one.
fn points(v: &Value, what: &str) -> Res<(Vec<DVec3>, bool)> {
    let a = Array::of(v)?;
    match a.shape() {
        [3] | [_, 3] => Ok((a.to_floats().chunks_exact(3).map(DVec3::from_slice).collect(), a.rank() == 1)),
        s => Err(value_error(format!("{what}: points of three numbers are needed, not an array of shape {s:?}"))),
    }
}

/// A way that ends at `v`; the shortest is the greatest, for the heap.
#[derive(PartialEq)]
struct Way(f64, u32);
impl Eq for Way {}
impl PartialOrd for Way {
    fn partial_cmp(&self, o: &Way) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Way {
    fn cmp(&self, o: &Way) -> Ordering {
        o.0.total_cmp(&self.0).then(o.1.cmp(&self.1))
    }
}

fn edge_distance(call: &Call) -> Res<Value> {
    call.only(&["verts", "faces", "start"])?;
    let (verts, _) = points(call.need(0, "verts")?, "verts")?;
    let place = |v: f64| -> Res<usize> {
        if v >= 0.0 && (v as usize) < verts.len() { Ok(v as usize) } else { Err(value_error(format!("there is no vertex {v}"))) }
    };
    let mut near: Vec<Vec<(u32, f64)>> = vec![Vec::new(); verts.len()];
    for f in call.need(1, "faces")?.items()? {
        let f = f.numbers("faces")?.into_iter().map(place).collect::<Res<Vec<_>>>()?;
        for (i, &a) in f.iter().enumerate() {
            let b = f[(i + 1) % f.len()];
            let d = verts[a].distance(verts[b]);
            near[a].push((b as u32, d));
            near[b].push((a as u32, d));
        }
    }
    let (mut way, mut owner) = (vec![f64::INFINITY; verts.len()], vec![-1; verts.len()]);
    let mut heap = BinaryHeap::new();
    for v in call.need(2, "start")?.numbers("start")? {
        let v = place(v)?;
        (way[v], owner[v]) = (0.0, v as i64);
        heap.push(Way(0.0, v as u32));
    }
    while let Some(Way(d, a)) = heap.pop() {
        if d > way[a as usize] {
            continue;
        }
        for &(b, e) in &near[a as usize] {
            if d + e < way[b as usize] {
                (way[b as usize], owner[b as usize]) = (d + e, owner[a as usize]);
                heap.push(Way(d + e, b));
            }
        }
    }
    let n = [verts.len()];
    Ok(Value::tuple(vec![Array::floats(way, &n).value(), Array::ints(owner, &n).value()]))
}

pub(super) fn word(name: &str, call: &Call) -> Res<Value> {
    if name == "edge_distance" {
        return edge_distance(call);
    }
    call.only(&["points"])?;
    let tree = Tree::new(flat_too(call.need(0, "points")?, "points")?.0);
    Ok(Handle::new(KIND, super::NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed), std::sync::Arc::new(tree)).into())
}

pub(super) fn method(of: &Handle, name: &str, call: &Call) -> Res<Option<Value>> {
    let Some(tree) = of.of::<Tree>() else { return Ok(None) };
    match name {
        "query" => {
            call.only(&["x", "k"])?;
            let (p, one) = flat_too(call.need(0, "x")?, "x")?;
            let k = call.get(1, "k").map_or(Ok(1), |k| k.need_whole("k"))? as usize;
            if k == 0 || k > tree.points.len() {
                return Err(value_error(format!("k is {k}, the tree has {} points", tree.points.len())));
            }
            let found: Vec<(f64, i64)> = p
                .par_iter()
                .with_min_len(256)
                .flat_map_iter(|p| tree.nearest(*p, k).into_iter().map(|(d, i)| (d.sqrt(), i as i64)))
                .collect();
            let (d, i): (Vec<f64>, Vec<i64>) = found.into_iter().unzip();
            if one && k == 1 {
                return Ok(Some(Value::tuple(vec![d[0].into(), i[0].into()])));
            }
            let shape: Vec<usize> = (!one).then_some(p.len()).into_iter().chain((k > 1).then_some(k)).collect();
            Ok(Some(Value::tuple(vec![Array::floats(d, &shape).value(), Array::ints(i, &shape).value()])))
        }
        "query_ball_point" => {
            call.only(&["x", "r", "return_sorted"])?;
            let (p, one) = flat_too(call.need(0, "x")?, "x")?;
            let r = call.need(1, "r")?;
            let r = r.number().map_or_else(|| r.numbers("r"), |r| Ok(vec![r; p.len()]))?;
            if r.len() != p.len() {
                return Err(type_error(format!("r: {} reaches for {} points", r.len(), p.len())));
            }
            let sorted = call.get(2, "return_sorted").map_or(Ok(true), |v| v.truthy())?;
            let found: Vec<Vec<u32>> = p
                .par_iter()
                .zip(&r)
                .with_min_len(64)
                .map(|(p, r)| {
                    let mut out = tree.within(*p, *r);
                    if sorted {
                        out.sort_unstable();
                    }
                    out
                })
                .collect();
            let mut lists = found.into_iter().map(|l| Value::from(l.into_iter().map(|i| Value::Int(i as i64)).collect::<Vec<_>>()));
            Ok(Some(if one { lists.next().unwrap() } else { lists.collect::<Vec<_>>().into() }))
        }
        _ => Ok(None),
    }
}
