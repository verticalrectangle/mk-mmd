//! The strands solver's engine: the dynamics of strands (its doc comment describes the model; the
//! kernels here are its numba engine's, in the same order) on the processor.
//!
//! A solve is serial in time and narrow, so it is split by what never touches: chains tied into a sheet are one
//! [`Group`], small ones are put together, and each group runs through every frame on one thread. Inside a group four
//! chains stand side by side in vector lanes, row by row from their roots ([`Pack`]).
//!
//! Most of the work is finding which shapes push which segment. A segment that was last seen `clear` of everything needs
//! no look until it and the shapes together have moved that far ([`Cull`]); one that is near keeps the list of the
//! shapes about it until the same measure says another could have come in ([`List`]). Both skip only what cannot push,
//! so the results are those of trying every shape every time.
//!
//! 64-bit floats, as the reference: the same results to rounding until a contact amplifies the difference. Two sums are
//! cut differently from numba's: a shape counts in the soft union when it lies within `REACH` of the nearest (its weight
//! is under e^-18 beyond), where numba asks 25 times it of the shape's bounding ball; and what weighs little is worked
//! out in 32-bit floats. Either is a push's 1e-6 at most, mostly far less. Grade B.

use std::ops::Range;

use crate::geom::{self, Kind, M3, SAMPLES, Shape, V3};
use crate::simd::{self as v, F, G, P, W, all3, lane, set_lane};
use crate::strands_setup::{Air, Model, Tie};
use crate::team::Board;
use crate::wind::Mode;

/// Soft-union width (m): creases between shapes fill this much.
pub const SMOOTH: f64 = 0.01;
/// Constraint and collision rounds a substep, and length sweeps a round.
const ITERS: usize = 4;
const SWEEPS: usize = 4;
/// The share of a length correction handed to the parent as velocity.
const FTL_DAMP: f64 = 1.0;
/// The most velocity (m/s) a push may give, a particle may have against its rest shape, a rest-shape target against its
/// anchor.
const PUSH_SPEED: f64 = 0.25;
const MAX_SPEED: f64 = 2.5;
const TARGET_SPEED: f64 = 6.0;
/// The largest single push (m); the most a point nearer the root is levered; the push that counts as touching.
const PUSH_CAP: f64 = 0.03;
const LEVER_CAP: f64 = 1.5;
/// The lever of each of a segment's points, 1 over its share of the way.
const LEVERS: F = F([LEVER_CAP, LEVER_CAP, 1.0, 0.0]);
const _: () = assert!(1.0 / SAMPLES[1] >= LEVER_CAP);
const CONTACT_EPS: f64 = 1e-7;
/// A shape this much (m) farther than the nearest weighs under e^-18 in the soft union: left out.
pub const REACH: f64 = 18.0 * SMOOTH;
/// One this much farther weighs under a twentieth of the nearest: its share is worked out in 32-bit floats.
const SLIGHT: f64 = 3.0 * SMOOTH;
/// The floor this much (m) nearer than the nearest shape is what the shapes are measured from.
const DEEP: f64 = 300.0 * SMOOTH;
/// How far (m) a segment and the shapes may move before its list is made again.
const MARGIN: f64 = 0.08;
/// A segment is never called clear by more than this (m), so what its list leaves out stays far beyond the nearest.
const CLEAR_MOST: f64 = 0.1;
/// The settle's damping (1/s).
const HEAVY: f64 = 30.0;
/// Groups smaller than this many segments are put together.
const SMALL: usize = 96;

type M = [F; 9];

/// What a group recorded: per frame and bone (its own order, `bones`) the particle, the bone's turn, how deep the
/// deepest of its points lies in a shape (0 or less: clear) and that shape.
pub struct Record {
    pub bones: Vec<usize>,
    pub x: Vec<V3>,
    pub q: Vec<[f64; 4]>,
    pub depth: Vec<f64>,
    pub shape: Vec<u32>,
}

/// Chains that advance together.
#[derive(Clone, Debug)]
pub struct Group {
    pub chains: Vec<usize>,
    pub links: Vec<usize>,
    pub shear: Vec<usize>,
    pub heads: Vec<usize>,
    /// About how much work a frame is.
    pub weight: usize,
}

/// The groups of a model: chains joined by ties stay together, small sets share a group.
pub fn groups(m: &Model) -> Vec<Group> {
    let mut chain_of = vec![0; m.bones.len()];
    for (c, list) in m.chains.iter().enumerate() {
        for &b in list {
            chain_of[b] = c;
        }
    }
    let mut top: Vec<usize> = (0..m.chains.len()).collect();
    fn find(top: &mut [usize], mut c: usize) -> usize {
        while top[c] != c {
            top[c] = top[top[c]];
            c = top[c];
        }
        c
    }
    for t in &m.links {
        let (a, b) = (find(&mut top, chain_of[t.a]), find(&mut top, chain_of[t.b]));
        top[a] = b;
    }
    let mut sets: Vec<Vec<usize>> = vec![Vec::new(); m.chains.len()];
    for c in 0..m.chains.len() {
        let t = find(&mut top, c);
        sets[t].push(c);
    }
    let mut size = vec![0; m.chains.len()];
    for t in &m.links {
        size[find(&mut top, chain_of[t.a])] += 1;
    }
    let mut sets: Vec<(usize, Vec<usize>)> = sets
        .into_iter()
        .enumerate()
        .filter(|s| !s.1.is_empty())
        .map(|(t, s)| (size[t] + s.iter().map(|&c| m.chains[c].len()).sum::<usize>(), s))
        .collect();
    sets.sort_by_key(|s| std::cmp::Reverse(s.0));
    let mut bins: Vec<(usize, Vec<usize>)> = Vec::new();
    for (w, s) in sets {
        match bins.iter_mut().find(|b| b.0 + w <= SMALL) {
            Some(b) => {
                b.0 += w;
                b.1.extend(s);
            }
            None => bins.push((w, s)),
        }
    }
    bins.into_iter()
        .map(|(weight, mut chains)| {
            chains.sort();
            let mine = |b: usize| chains.binary_search(&chain_of[b]).is_ok();
            let of = |ties: &[Tie]| (0..ties.len()).filter(|&i| mine(ties[i].a)).collect::<Vec<_>>();
            Group { links: of(&m.links), shear: of(&m.shear), heads: of(&m.shear_heads), chains, weight }
        })
        .collect()
}

/// Up to four chains side by side: their rows in the group's arrays, the longest chain's many.
struct Pack {
    chains: [usize; W],
    /// The source each one's anchor is, in the group's list.
    src: [usize; W],
    rows: Range<usize>,
    /// The anchors on this substep and on the last: the roots' heads and the frames' turns.
    head: P,
    turn: M,
    head_last: P,
    turn_last: M,
    carry: F,
    carries: bool,
}

/// A row's constants. A lane whose chain is shorter has `on` 0 and takes no part.
#[derive(Clone, Copy)]
struct Row {
    len: F,
    dir: P,
    alpha: F,
    decay: F,
    wgain: F,
    stick: F,
    sdecay: F,
    bend_cos: F,
    /// 1 - bend_cos^2, rooted.
    bend_sin: F,
    on: F,
}

/// Until when a block of segments is clear: where they were seen, and the measure of the shapes' travel at which they,
/// standing still, could first be pushed.
#[derive(Clone, Copy)]
struct Cull {
    head: P,
    tip: P,
    until: F,
}

/// The shapes near a segment as it was when they were looked up.
#[derive(Clone, Default)]
struct List {
    /// The nearest first: the shape and how far it was from the nearest of the segment's points.
    near: Vec<(u32, f64)>,
    head: V3,
    tip: V3,
    travel: f64,
    made: bool,
}

/// A segment that meets shapes.
struct Seg {
    radius: f64,
    list: List,
    /// Which of the group's shapes it meets, a bit each.
    meets: Vec<u8>,
}

/// A segment that may be pushed: where it is, and how much nearer than its list says a shape may have come.
#[derive(Clone, Copy)]
struct Try {
    seg: u32,
    moved: f64,
    head: V3,
    tip: V3,
}

/// What became of it: how far it is clear of the union (less than 0: it is pushed), the push, and whether it touches.
#[derive(Clone, Copy)]
struct Found {
    clear: f64,
    push: V3,
    touch: bool,
}

/// How many tries a helping thread takes at a time.
const PIECE: usize = 6;

/// A round of tries, as threads share it.
struct Tries<'a, 'b> {
    sim: &'b Sim<'a>,
    found: *mut Found,
}

/// Try piece `i` of the [`Tries`] at `what`.
///
/// # Safety
/// `what` is a `Tries` that lives until every piece is done, its `found` has room for one a try, each piece runs once,
/// and the processor has AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
unsafe fn try_piece(what: *const (), i: usize) {
    // SAFETY: the caller's word; the pieces' places in `found` do not overlap.
    unsafe {
        let t = &*what.cast::<Tries>();
        let tries = &t.sim.tries[i * PIECE..];
        for (k, one) in tries.iter().take(PIECE).enumerate() {
            t.found.add(i * PIECE + k).write(t.sim.try_segment(one));
        }
    }
}

/// A shape's distance from the three points of a segment (a lane each; the fourth repeats the third), and the way out:
/// `out` over `len`.
#[derive(Clone, Copy)]
struct Near {
    dist: F,
    out: P,
    len: F,
}

/// A ball too far away to weigh anything.
const NOWHERE: G = G([1e6, 1e6, 1e6, 0.0, 0.0, 0.0, 0.0, 1.0]);

/// A source's frame: the columns of its turn and its place, the fourth lane 0.
#[derive(Clone, Copy, Default)]
struct Frame {
    c: [F; 3],
    p: F,
}

/// Four sources: their frames before and after (quaternions w x y z, places), as they are now, and their shapes' reach.
#[derive(Clone, Copy, Default)]
struct Four {
    qa: [F; 4],
    qb: [F; 4],
    pa: P,
    pb: P,
    r: M,
    p: P,
    reach: F,
}

impl Frame {
    /// `v` turned as the frame is.
    #[inline(always)]
    fn turned(&self, v: F) -> F {
        self.c[2].mul_add(v.spread::<2>(), self.c[1].mul_add(v.spread::<1>(), self.c[0] * v.spread::<0>()))
    }
}

/// The two ends of a tied pair's cloth: their particles' places, and at the roots of their chains the (pack, lane) of
/// each instead of the row above. Both stand in the same row.
struct Ends {
    a: usize,
    b: usize,
    root: Option<[(usize, usize); 2]>,
}

struct TieAt {
    a: usize,
    b: usize,
    d0: f64,
    k: f64,
}

/// The state of one group.
struct Sim<'a> {
    m: &'a Model,
    /// Where other threads may help.
    board: &'a Board,
    // ---- sources and shapes
    /// The model's sources this group reads, and how far from its own origin each one's shapes reach.
    src: Vec<usize>,
    reach: Vec<f64>,
    frames: Vec<Frame>,
    /// The same four by four, between the two frames `between` they were last read for.
    fours: Vec<Four>,
    between: (usize, usize),
    /// The group's shapes: `ids` in the model; the first `caps.len()` are spheres and capsules, `solids` the others.
    ids: Vec<u32>,
    local: Vec<(usize, F, F)>,
    caps: Vec<[F; 2]>,
    /// The same from the group's origin, in 32-bit floats.
    slim: Vec<G>,
    solids: Vec<(usize, Shape, Shape)>,
    /// The balls about the shapes on this substep, worked out when first asked for.
    balls: Vec<[F; 4]>,
    ball_r: Vec<f64>,
    balls_fresh: bool,
    floor: Option<f64>,
    /// The place the travel is measured against (a source that goes with the group), and the travel.
    origin: usize,
    at: V3,
    travel: f64,
    // ---- chains
    packs: Vec<Pack>,
    /// (pack, lane) of each of the model's chains.
    chain_at: Vec<(usize, usize)>,
    rows: Vec<Row>,
    /// Each row's lengths, and a half where a lane takes part.
    spans: Vec<[F; 2]>,
    x: Vec<P>,
    v: Vec<P>,
    d: Vec<M>,
    tgt: Vec<P>,
    tgt_last: Vec<P>,
    before: Vec<P>,
    p: Vec<P>,
    pushed: Vec<P>,
    wind_at: Vec<P>,
    corr: Vec<P>,
    touch: Vec<F>,
    heavy: f64,
    // ---- ties, as places in the arrays
    links: Vec<TieAt>,
    shear: Vec<TieAt>,
    heads: Vec<(usize, (usize, usize), f64, f64)>,
    link_ends: Vec<Ends>,
    /// Which of the model's links each is.
    link_seg: Vec<usize>,
    // ---- collisions: the bones' rows, then blocks of links
    segs: Vec<Seg>,
    culls: Vec<Cull>,
    link_head: Vec<P>,
    link_tip: Vec<P>,
    /// The segments to try in this round, and what comes of each.
    tries: Vec<Try>,
    found: Vec<Found>,
    cut: f64,
    /// The recorded bones, their (row, lane), and the place in the record of each (row, lane).
    bones: Vec<usize>,
    out: Vec<(usize, usize)>,
    index: Vec<usize>,
}

/// Run a group through every frame. The second record is a loop's second run, from its frame on.
///
/// # Safety
/// The processor must have AVX2 and FMA (`simd::check`).
#[target_feature(enable = "avx2,fma")]
pub unsafe fn run(m: &Model, g: &Group, board: &Board) -> (Record, Option<Record>) {
    run_as(m, g, board)
}

#[inline(always)]
fn run_as(m: &Model, g: &Group, board: &Board) -> (Record, Option<Record>) {
    let mut s = Sim::new(m, g, board);
    let sub = m.input.spec.substeps;
    let mut rec = s.record_for(m.frames);
    s.sources(0, 0, 1.0);
    s.hold_anchors();
    for _ in 0..m.settle_steps {
        s.substep(&m.air[0], true);
    }
    if let Some(w) = &m.wind {
        let v0 = all3(w.carrier_at(0.0)); // the settle was done in the carrier's frame
        for (v, r) in s.v.iter_mut().zip(&s.rows) {
            *v = v::add(*v, v::mul(v0, r.on));
        }
    }
    s.record(&mut rec);
    let mut again = None;
    let mut from = 0;
    loop {
        let to = again.as_mut().unwrap_or(&mut rec);
        for k in from..m.frames - 1 {
            for i in 1..=sub {
                s.sources(k, k + 1, i as f64 / sub as f64);
                s.substep(&m.air[1 + k * sub + i - 1], false);
            }
            s.record(to);
        }
        let Some(k) = m.loop_at.filter(|_| again.is_none()) else { break };
        // the state the last frame left goes on from the loop's frame (the anchors' last place with it)
        s.sources(k, k, 1.0);
        s.record(again.insert(s.record_for(m.frames - k)));
        s.restore_last();
        from = k;
    }
    (rec, again)
}

#[inline(always)]
fn mul_mv(m: &M, a: P) -> P {
    [v::dot([m[0], m[1], m[2]], a), v::dot([m[3], m[4], m[5]], a), v::dot([m[6], m[7], m[8]], a)]
}
#[inline(always)]
fn tmul_mv(m: &M, a: P) -> P {
    [v::dot([m[0], m[3], m[6]], a), v::dot([m[1], m[4], m[7]], a), v::dot([m[2], m[5], m[8]], a)]
}
// (No closures from here on where it is hot: a closure is not compiled for the caller's vector unit.)
#[inline(always)]
fn row_mm(a: &M, r: usize, b: &M) -> P {
    let [x, y, z] = [a[r], a[r + 1], a[r + 2]];
    [v::dot([x, y, z], [b[0], b[3], b[6]]), v::dot([x, y, z], [b[1], b[4], b[7]]), v::dot([x, y, z], [b[2], b[5], b[8]])]
}
#[inline(always)]
fn mul_mm(a: &M, b: &M) -> M {
    let ([c, d, e], [f, g, h], [i, j, k]) = (row_mm(a, 0, b), row_mm(a, 3, b), row_mm(a, 6, b));
    [c, d, e, f, g, h, i, j, k]
}
#[inline(always)]
fn transposed(m: &M) -> M {
    [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]
}
/// The most a vector may be scaled by to be no longer than `most`: 1 at most.
#[inline(always)]
fn cap(most: F, a: P) -> F {
    (most / v::dot(a, a).sqrt().max(F::all(1e-12))).min(F::ONE)
}
#[inline(always)]
fn over(a: P, dt: F) -> P {
    [a[0] / dt, a[1] / dt, a[2] / dt]
}
/// What a shape `far` beyond the nearest weighs in the union.
#[inline(always)]
fn weight(far: F) -> F {
    (far * (-1.0 / SMOOTH)).max(F::all(-80.0)).exp()
}
fn mat_all(m: &M3) -> M {
    m.map(F::all)
}
#[inline(always)]
fn mat_lane(m: &M, i: usize) -> M3 {
    std::array::from_fn(|k| m[k].0[i])
}

/// The flat index of the first number of (row, lane) in an array of `P`; the next components lie W apart.
#[inline(always)]
fn flat(row: usize, lane: usize) -> usize {
    row * 3 * W + lane
}
#[inline(always)]
fn numbers(p: &mut [P]) -> &mut [f64] {
    let n = p.len() * 3 * W;
    // SAFETY: `P` is three `F`s, an `F` is repr(C) four f64 with no padding, so the slice is `n` f64 in a row.
    unsafe { std::slice::from_raw_parts_mut(p.as_mut_ptr().cast(), n) }
}

/// Move the particles at `a` and `b` (flat places) to their distance, by `k` of the error.
#[inline(always)]
fn tie(p: &mut [f64], t: &TieAt) {
    let (a, b) = (t.a, t.b);
    let d = [p[b] - p[a], p[b + W] - p[a + W], p[b + 2 * W] - p[a + 2 * W]];
    let dist = geom::norm(d);
    let f = 0.5 * t.k * (dist - t.d0) / dist.max(1e-12);
    for i in 0..3 {
        p[a + i * W] += d[i] * f;
        p[b + i * W] -= d[i] * f;
    }
}

/// `r` turned by the share `s` of its angle about the same axis.
fn turn_share(r: &M3, s: f64) -> M3 {
    let k = [0.5 * (r[7] - r[5]), 0.5 * (r[2] - r[6]), 0.5 * (r[3] - r[1])];
    let sn = geom::norm(k);
    let a = s * sn.atan2(0.5 * (r[0] + r[4] + r[8] - 1.0));
    let [x, y, z] = k.map(|v| v / sn.max(1e-300));
    let (sa, ca) = (a.sin(), 1.0 - a.cos());
    [
        1.0 - ca * (z * z + y * y),
        -sa * z + ca * x * y,
        sa * y + ca * x * z,
        sa * z + ca * x * y,
        1.0 - ca * (z * z + x * x),
        -sa * x + ca * y * z,
        -sa * y + ca * x * z,
        sa * x + ca * y * z,
        1.0 - ca * (y * y + x * x),
    ]
}

/// One segment of a sweep: both ends move, by half its error each. `span`: its length, and a half where a lane takes
/// part.
#[inline(always)]
fn relax_one(from: &mut P, to: &mut P, span: &[F; 2]) {
    let d = v::sub(*to, *from);
    let len = v::dot(d, d).sqrt().max(F::all(1e-12));
    let c = v::mul(d, (len - span[0]) / len * span[1]);
    *to = v::sub(*to, c);
    *from = v::add(*from, c);
}

/// The sweeps of one round over a pack's segment lengths: Gauss-Seidel from root to tip, both ends of a segment move
/// but a root's head. The four sweeps run staggered, each two rows behind the one before (it needs what that one has
/// done with), so that they overlap in the processor; the order of every pair of moves that touch is kept.
#[inline(always)]
fn relax(p: &mut [P], head: P, spans: &[[F; 2]]) {
    const _: () = assert!(SWEEPS == 4);
    let n = p.len();
    let mut t = 0;
    while t < n + 2 * (SWEEPS - 1) {
        if t >= 7 && t < n {
            let ([a, b, c, d, e, f, g, h], [_, s1, _, s3, _, s5, _, s7]) =
                (p[t - 7..].first_chunk_mut().unwrap(), spans[t - 7..].first_chunk().unwrap());
            relax_one(g, h, s7);
            relax_one(e, f, s5);
            relax_one(c, d, s3);
            relax_one(a, b, s1);
        } else {
            for s in 0..SWEEPS {
                if t < 2 * s || t - 2 * s >= n {
                    continue;
                }
                let r = t - 2 * s;
                if r == 0 {
                    // the head stays: the first particle takes the whole error
                    let mut fixed = head;
                    relax_one(&mut fixed, &mut p[0], &[spans[0][0], spans[0][1] + spans[0][1]]);
                } else {
                    let (a, b) = p.split_at_mut(r);
                    relax_one(&mut a[r - 1], &mut b[0], &spans[r]);
                }
            }
        }
        t += 1;
    }
}

/// Root to tip: each segment's rest-shape target (its rest direction in its parent's frame), the pull toward it
/// (`pull`) or the turn back into the cone about it (`bend`: the rest of the strand goes along), and the bone's frame.
#[inline(always)]
fn shape_pass(p: &mut [P], head: P, turn: &M, rows: &[Row], d: &mut [M], tgt: &mut [P], pull: bool, bend: bool) {
    let mut shift = [F::ZERO; 3];
    let tiny = F::all(1e-12);
    for r in 0..rows.len() {
        let c = &rows[r];
        let (from, dp) = if r == 0 { (head, *turn) } else { (p[r - 1], d[r - 1]) };
        let mut at = p[r];
        if bend && r > 0 {
            at = v::add(at, shift);
        }
        let t = mul_mv(&dp, c.dir);
        let to = v::add(from, v::mul(t, c.len));
        tgt[r] = to;
        if pull {
            at = v::add(at, v::mul(v::sub(to, at), c.alpha));
        }
        let e = v::sub(at, from);
        let n = v::dot(e, e).sqrt().max(tiny);
        let mut u = [e[0] / n, e[1] / n, e[2] / n];
        if bend {
            let cs = v::dot(u, t);
            let over = cs.lt(c.bend_cos).and(F::all(-1.0).lt(c.bend_cos)).and(F::ZERO.lt(c.on));
            if over.bits() != 0 {
                let mut w = v::sub(u, v::mul(t, cs));
                let mut wn = v::dot(w, w).sqrt();
                for i in 0..W {
                    if wn.0[i] < 1e-9 {
                        // turned right round: bend toward any side
                        let t = lane(&t, i);
                        let side = if t[2].abs() < 0.9 { [t[1], -t[0], 0.0] } else { [0.0, t[2], -t[1]] };
                        set_lane(&mut w, i, side);
                        wn.0[i] = geom::norm(side);
                    }
                }
                let rim = v::add(v::mul(t, c.bend_cos), v::mul(w, c.bend_sin / wn));
                let new = v::add(from, v::mul(rim, n));
                shift = over.pick3(v::add(shift, v::sub(new, at)), shift);
                at = over.pick3(new, at);
                u = over.pick3(rim, u);
            }
        }
        p[r] = at;
        // the least turn that takes the rest direction to where the segment points, in the parent's frame
        let b = tmul_mv(&dp, u);
        let bn = v::dot(b, b).sqrt().max(tiny);
        let b = [b[0] / bn, b[1] / bn, b[2] / bn];
        let a = c.dir;
        let [x, y, z] = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let cs = v::dot(a, b);
        let s = F::ONE / (cs + 1.0).max(F::all(1e-9));
        let (xs, ys, zs) = (x * s, y * s, z * s);
        let (xy, xz, yz) = (xs * y, xs * z, ys * z);
        let (xx, yy, zz) = (xs * x, ys * y, zs * z);
        let mut rot = [F::ONE - (zz + yy), xy - z, xz + y, xy + z, F::ONE - (zz + xx), yz - x, xz - y, yz + x, F::ONE - (yy + xx)];
        if cs.lt(F::all(-0.99999)).bits() != 0 {
            for i in 0..W {
                if cs.0[i] < -0.99999 {
                    // opposite: a half turn about any axis across it
                    let a = lane(&a, i);
                    let k = geom::unit(geom::cross(a, if a[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] }));
                    for j in 0..9 {
                        rot[j].0[i] = 2.0 * k[j / 3] * k[j % 3] - if j % 4 == 0 { 1.0 } else { 0.0 };
                    }
                }
            }
        }
        d[r] = mul_mm(&dp, &rot);
    }
}

/// The air's velocity at `x`: its mean and the waves of the turbulence.
#[inline(always)]
fn air_at(x: P, air: &Air, modes: &[Mode]) -> P {
    let mut u = all3(air.mean);
    for w in modes {
        // the wave's phase at the drift's origin is the same for every particle
        let ph = w.phase + w.omega * air.t - geom::dot(w.k, air.drift);
        let c = (x[0] * w.k[0] + x[1] * w.k[1] + x[2] * w.k[2] + ph).cos();
        u = [u[0] + c * w.a[0], u[1] + c * w.a[1], u[2] + c * w.a[2]];
    }
    u
}

impl<'a> Sim<'a> {
    fn new(m: &'a Model, g: &Group, board: &'a Board) -> Sim<'a> {
        let k = m.shapes.items.len();
        // ---- the shapes any of the group's segments meets
        let bones: Vec<usize> = g.chains.iter().flat_map(|&c| m.chains[c].iter().copied()).collect();
        let mut used = vec![false; k];
        for row in bones.iter().map(|&b| &m.enable[b * k..][..k]).chain(g.links.iter().map(|&l| &m.link_enable[l * k..][..k])) {
            for (u, &e) in used.iter_mut().zip(row) {
                *u |= e;
            }
        }
        let ids: Vec<u32> = (0..k as u32).filter(|&i| used[i as usize]).collect();
        let mut at_src = vec![usize::MAX; m.sources];
        let (mut src, mut reach) = (Vec::new(), Vec::new());
        let mut source = |s: usize, far: f64| {
            if at_src[s] == usize::MAX {
                at_src[s] = src.len();
                src.push(s);
                reach.push(0.0);
            }
            let i = at_src[s];
            reach[i] = f64::max(reach[i], far);
            i
        };
        let anchors: Vec<usize> = g.chains.iter().map(|&c| source(m.anchor[c].0, 0.0)).collect();
        let (mut local, mut solids, mut ball_r) = (Vec::new(), Vec::new(), Vec::new());
        for &i in &ids {
            let s = m.shapes.items[i as usize];
            ball_r.push(s.bound());
            match s.kind {
                Kind::Sphere | Kind::Capsule => {
                    let ab = geom::sub(s.b, s.c);
                    let at = source(s.src, geom::norm(s.c).max(geom::norm(s.b)));
                    let inv = 1.0 / geom::dot(ab, ab).max(1e-12);
                    local.push((at, F([s.c[0], s.c[1], s.c[2], s.r]), F([ab[0], ab[1], ab[2], inv])));
                }
                _ => solids.push((source(s.src, geom::norm(s.c) + s.bound()), s, s)),
            }
        }
        // ---- the chains, the longest first, four to a pack
        let mut order: Vec<usize> = (0..g.chains.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(m.chains[g.chains[i]].len()));
        let mut chain_at = vec![(0, 0); m.chains.len()];
        let mut place = vec![(0, 0); m.bones.len()];
        let (mut packs, mut rows): (Vec<Pack>, Vec<Row>) = (Vec::new(), Vec::new());
        let none = Row {
            len: F::ZERO,
            dir: [F::ZERO, F::ZERO, F::ONE],
            alpha: F::ZERO,
            decay: F::ZERO,
            wgain: F::ZERO,
            stick: F::ZERO,
            sdecay: F::ZERO,
            bend_cos: F::all(-2.0),
            bend_sin: F::ZERO,
            on: F::ZERO,
        };
        let (mut x, mut d) = (Vec::new(), Vec::new());
        for four in order.chunks(W) {
            let first = rows.len();
            let deep = m.chains[g.chains[four[0]]].len();
            rows.resize(first + deep, none);
            x.resize(first + deep, [F::ZERO; 3]);
            d.resize(first + deep, mat_all(&geom::EYE));
            let mut pack = Pack {
                chains: [usize::MAX; W],
                src: [0; W],
                rows: first..first + deep,
                head: [F::ZERO; 3],
                turn: mat_all(&geom::EYE),
                head_last: [F::ZERO; 3],
                turn_last: mat_all(&geom::EYE),
                carry: F::ZERO,
                carries: false,
            };
            for (l, &i) in four.iter().enumerate() {
                let c = g.chains[i];
                chain_at[c] = (packs.len(), l);
                pack.chains[l] = c;
                pack.src[l] = anchors[i];
                pack.carry.0[l] = m.carry[c];
                pack.carries |= m.carry[c] > 0.0;
                for (r, &b) in m.chains[c].iter().enumerate() {
                    let r = first + r;
                    place[b] = (r, l);
                    let (k, row) = (&m.bones[b], &mut rows[r]);
                    row.len.0[l] = k.len;
                    set_lane(&mut row.dir, l, k.dir);
                    row.alpha.0[l] = k.alpha;
                    row.decay.0[l] = k.decay;
                    row.wgain.0[l] = k.wgain;
                    row.stick.0[l] = k.stick;
                    row.sdecay.0[l] = k.sdecay;
                    row.bend_cos.0[l] = k.bend_cos;
                    row.bend_sin.0[l] = (1.0 - k.bend_cos * k.bend_cos).max(0.0).sqrt();
                    row.on.0[l] = 1.0;
                    set_lane(&mut x[r], l, m.x0[b]);
                    for j in 0..9 {
                        d[r][j].0[l] = m.d0[b][j];
                    }
                }
            }
            packs.push(pack);
        }
        let n = rows.len();
        let mut s = Sim {
            m,
            board,
            origin: anchors[0],
            frames: vec![Frame::default(); src.len().next_multiple_of(W)],
            fours: vec![Four::default(); src.len().div_ceil(W)],
            between: (usize::MAX, 0),
            src,
            reach,
            caps: vec![[F::ZERO; 2]; local.len()],
            slim: vec![G::ZERO; local.len()],
            balls: vec![[F::ZERO; 4]; ids.len().div_ceil(W)],
            ball_r,
            balls_fresh: false,
            ids,
            local,
            solids,
            floor: m.shapes.floor,
            at: [0.0; 3],
            travel: 0.0,
            packs,
            chain_at,
            spans: rows.iter().map(|r| [r.len, r.on * 0.5]).collect(),
            rows,
            tgt: x.clone(),
            tgt_last: x.clone(),
            before: x.clone(),
            p: x.clone(),
            v: vec![[F::ZERO; 3]; n],
            pushed: vec![[F::ZERO; 3]; n],
            wind_at: vec![[F::ZERO; 3]; n],
            corr: vec![[F::ZERO; 3]; n],
            touch: vec![F::ZERO; n],
            x,
            d,
            heavy: (-HEAVY * m.dt).exp(),
            links: Vec::new(),
            shear: Vec::new(),
            heads: Vec::new(),
            link_ends: Vec::new(),
            link_seg: Vec::new(),
            segs: Vec::new(),
            culls: Vec::new(),
            link_head: Vec::new(),
            link_tip: Vec::new(),
            tries: Vec::new(),
            found: Vec::new(),
            cut: SMOOTH * (m.shapes_total as f64 + 1.0).ln() + 1e-6 + REACH,
            index: Vec::new(),
            out: bones.iter().map(|&b| place[b]).collect(),
            bones: bones.clone(),
        };
        let at = |t: &Tie| {
            let ((ra, la), (rb, lb)) = (place[t.a], place[t.b]);
            TieAt { a: flat(ra, la), b: flat(rb, lb), d0: t.d0, k: t.k }
        };
        s.links = g.links.iter().map(|&l| at(&m.links[l])).collect();
        s.shear = g.shear.iter().map(|&l| at(&m.shear[l])).collect();
        s.heads = g
            .heads
            .iter()
            .map(|&l| {
                let t = &m.shear_heads[l];
                let (r, l) = place[t.a];
                (flat(r, l), s.chain_at[t.b], t.d0, t.k)
            })
            .collect();
        // ---- segments: every row's four, then the links whose cloth collides or is measured
        let meets = |row: &[bool]| -> Vec<u8> {
            s.ids.chunks(W).map(|c| c.iter().enumerate().fold(0, |b, (i, &k)| b | (row[k as usize] as u8) << i)).collect()
        };
        let empty = || Seg { radius: 0.0, list: List::default(), meets: Vec::new() };
        let mut segs: Vec<Seg> = (0..n * W).map(|_| empty()).collect();
        for &b in &bones {
            let (r, l) = place[b];
            segs[r * W + l] = Seg { radius: m.bones[b].radius, list: List::default(), meets: meets(&m.enable[b * k..][..k]) };
        }
        let mut on: Vec<bool> = (0..n * W).map(|i| s.rows[i / W].on.0[i % W] > 0.0).collect();
        for &l in &g.links {
            segs.push(Seg { radius: m.link_radius[l], list: List::default(), meets: meets(&m.link_enable[l * k..][..k]) });
            on.push(true);
            s.link_seg.push(l);
            let t = &m.links[l];
            let ((ra, la), (rb, lb)) = (place[t.a], place[t.b]);
            let pack = |r: usize| s.packs.iter().position(|p| p.rows.start == r);
            let root = pack(ra).zip(pack(rb)).map(|(a, b)| [(a, la), (b, lb)]);
            s.link_ends.push(Ends { a: flat(ra, la), b: flat(rb, lb), root });
        }
        while segs.len() % W != 0 {
            segs.push(empty());
            on.push(false);
        }
        s.segs = segs;
        let far = |i: usize| if on[i] { f64::NEG_INFINITY } else { f64::INFINITY };
        s.culls = (0..on.len() / W)
            .map(|b| Cull { head: [F::ZERO; 3], tip: [F::ZERO; 3], until: F(std::array::from_fn(|l| far(b * W + l))) })
            .collect();
        s.link_head = vec![[F::ZERO; 3]; g.links.len().div_ceil(W)];
        s.link_tip = s.link_head.clone();
        s.index = vec![usize::MAX; n * W];
        for (k, &(r, l)) in s.out.iter().enumerate() {
            s.index[r * W + l] = k;
        }
        s
    }

    fn record_for(&self, frames: usize) -> Record {
        let n = frames * self.out.len();
        Record { bones: self.bones.clone(), x: Vec::with_capacity(n), q: Vec::with_capacity(n), depth: Vec::with_capacity(n), shape: Vec::with_capacity(n) }
    }

    /// The anchors stand where they are: they did not move this substep.
    fn hold_anchors(&mut self) {
        for p in &mut self.packs {
            (p.head_last, p.turn_last) = (p.head, p.turn);
        }
    }

    /// After a look at another frame: the anchors of the last substep are the ones before it again.
    fn restore_last(&mut self) {
        for p in &mut self.packs {
            (p.head, p.turn) = (p.head_last, p.turn_last);
        }
    }

    /// Put the sources, the anchors and the shapes where they are `w` of the way from frame `a` to frame `b`; how far
    /// any shape has moved against the group goes onto `travel`.
    #[inline(always)]
    fn sources(&mut self, a: usize, b: usize, w: f64) {
        let m = self.m;
        let (pa, pb) = (&m.input.src_pos[a * m.sources..][..m.sources], &m.input.src_pos[b * m.sources..][..m.sources]);
        let (qa, qb) = (&m.input.src_quat[a * m.sources..][..m.sources], &m.input.src_quat[b * m.sources..][..m.sources]);
        let lerp = |a: f64, b: f64| a * (1.0 - w) + b * w;
        let o = self.src[self.origin];
        let at: V3 = std::array::from_fn(|i| lerp(pa[o][i], pb[o][i]));
        let gone = geom::sub(at, self.at);
        self.at = at;
        if self.between != (a, b) {
            self.between = (a, b);
            for i in 0..W * self.fours.len() {
                let (f, l) = (&mut self.fours[i / W], i % W);
                let i = i.min(self.src.len() - 1); // (the last again where a four is not full)
                let s = self.src[i];
                for k in 0..4 {
                    (f.qa[k].0[l], f.qb[k].0[l]) = (qa[s][k], qb[s][k]);
                }
                set_lane(&mut f.pa, l, pa[s]);
                set_lane(&mut f.pb, l, pb[s]);
                f.reach.0[l] = self.reach[i];
            }
        }
        let went = all3(gone);
        let (u, w4) = (F::all(1.0 - w), F::all(w));
        let mut most = if self.floor.is_some() { F::all(gone[2].abs()) } else { F::ZERO };
        for (f, frames) in self.fours.iter_mut().zip(self.frames.chunks_exact_mut(W)) {
            let q = [
                f.qa[0] * u + f.qb[0] * w4,
                f.qa[1] * u + f.qb[1] * w4,
                f.qa[2] * u + f.qb[2] * w4,
                f.qa[3] * u + f.qb[3] * w4,
            ];
            let n = F::ONE / (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt().max(F::all(1e-12));
            let [qw, x, y, z] = [q[0] * n, q[1] * n, q[2] * n, q[3] * n];
            let (x2, y2, z2) = (x + x, y + y, z + z);
            let one = F::ONE;
            let r = [
                one - (y * y2 + z * z2),
                x * y2 - qw * z2,
                x * z2 + qw * y2,
                x * y2 + qw * z2,
                one - (x * x2 + z * z2),
                y * z2 - qw * x2,
                x * z2 - qw * y2,
                y * z2 + qw * x2,
                one - (x * x2 + y * y2),
            ];
            let p = v::add(v::mul(f.pa, u), v::mul(f.pb, w4));
            // a turn moves a point by at most the difference's norm (its Frobenius norm over root two) times its reach
            let dp = v::sub(v::sub(p, f.p), went);
            let mut turned = F::ZERO;
            for k in 0..9 {
                let d = r[k] - f.r[k];
                turned = d.mul_add(d, turned);
            }
            most = most.max(v::dot(dp, dp).sqrt() + (turned * 0.5).sqrt() * f.reach);
            (f.p, f.r) = (p, r);
            let c0 = v::transposed([r[0], r[3], r[6], F::ZERO]);
            let c1 = v::transposed([r[1], r[4], r[7], F::ZERO]);
            let c2 = v::transposed([r[2], r[5], r[8], F::ZERO]);
            let p = v::transposed([p[0], p[1], p[2], F::ZERO]);
            for l in 0..W {
                frames[l] = Frame { c: [c0[l], c1[l], c2[l]], p: p[l] };
            }
        }
        self.travel += most.most() * 1.000001;
        let origin = F([at[0], at[1], at[2], 0.0]);
        for ((cap, slim), &(s, a, ab)) in self.caps.iter_mut().zip(&mut self.slim).zip(&self.local) {
            let f = &self.frames[s];
            // (the columns' fourth lane is 0: a's radius and ab's inverse square stay in theirs)
            *cap = [f.turned(a) + f.p + F([0.0, 0.0, 0.0, a.0[3]]), f.turned(ab) + F([0.0, 0.0, 0.0, ab.0[3]])];
            let near = cap[0] - origin;
            *slim = G::of(near, cap[1]);
        }
        for (s, own, world) in &mut self.solids {
            let f = &self.frames[*s];
            let r = std::array::from_fn(|i| f.c[i % 3].0[i / 3]);
            *world = own.world(&r, [f.p.0[0], f.p.0[1], f.p.0[2]]);
        }
        self.balls_fresh = false;
        for p in &mut self.packs {
            (p.head_last, p.turn_last) = (p.head, p.turn);
            for (l, &c) in p.chains.iter().enumerate() {
                if c == usize::MAX {
                    continue;
                }
                let (_, local, back) = &m.anchor[c];
                let f = &self.frames[p.src[l]];
                let r: M3 = std::array::from_fn(|i| f.c[i % 3].0[i / 3]);
                set_lane(&mut p.head, l, geom::add([f.p.0[0], f.p.0[1], f.p.0[2]], geom::mul_v(&r, *local)));
                let d = geom::mul(&r, back);
                for j in 0..9 {
                    p.turn[j].0[l] = d[j];
                }
            }
        }
    }

    #[inline(always)]
    fn substep(&mut self, air: &Air, settling: bool) {
        let m = self.m;
        let dt = m.dt;
        let wind = m.wind.as_ref();
        let modes: &[Mode] = wind.filter(|w| w.turbulence != 0.0).map_or(&[], |w| &w.modes);
        if settling {
            self.hold_anchors();
        }
        self.before.copy_from_slice(&self.tgt_last);
        for pack in &self.packs {
            let r = pack.rows.clone();
            if pack.carries && !settling {
                carry(pack, &mut self.x[r.clone()], &mut self.tgt_last[r.clone()], &mut self.v[r.clone()]);
            }
            for i in r.clone() {
                let c = &self.rows[i];
                let decay = if settling { F::all(self.heavy) } else { c.decay };
                let mut vel = v::mul(self.v[i], decay);
                if wind.is_some() {
                    let u = air_at(self.x[i], air, modes);
                    self.wind_at[i] = u;
                    vel = v::add(vel, v::mul(u, c.wgain));
                }
                let mut p = v::add(self.x[i], v::mul(vel, F::all(dt)));
                p[2] += F::all(air.fall);
                self.p[i] = p;
                self.pushed[i] = [F::ZERO; 3];
                self.touch[i] = F::ZERO;
            }
            shape_pass(&mut self.p[r.clone()], pack.head, &pack.turn, &self.rows[r.clone()], &mut self.d[r.clone()], &mut self.tgt[r], true, false);
        }
        for _ in 0..ITERS {
            for pack in &self.packs {
                let r = pack.rows.clone();
                relax(&mut self.p[r.clone()], pack.head, &self.spans[r]);
            }
            let p = numbers(&mut self.p);
            for t in self.links.iter().chain(&self.shear) {
                tie(p, t);
            }
            for &(a, (pack, l), d0, k) in &self.heads {
                let h = lane(&self.packs[pack].head, l);
                let d = [h[0] - p[a], h[1] - p[a + W], h[2] - p[a + 2 * W]];
                let dist = geom::norm(d);
                let f = k * (dist - d0) / dist.max(1e-12);
                for i in 0..3 {
                    p[a + i * W] += d[i] * f;
                }
            }
            self.collide();
        }
        for pi in 0..self.packs.len() {
            self.settle_pack(pi, air, wind.is_some());
        }
    }

    /// A pack's exact lengths, bone frames and new velocities; the particles become the state.
    #[inline(always)]
    fn settle_pack(&mut self, pi: usize, air: &Air, wind: bool) {
        let pack = &self.packs[pi];
        let rows = pack.rows.clone();
        let tiny = F::all(1e-12);
        let mut from = pack.head;
        for i in rows.clone() {
            // follow the leader: each particle goes to its distance from its parent
            let d = v::sub(self.p[i], from);
            let f = self.rows[i].len / v::dot(d, d).sqrt().max(tiny);
            let new = v::add(from, v::mul(d, f));
            self.corr[i] = v::mul(v::sub(new, self.p[i]), self.rows[i].on);
            self.p[i] = new;
            from = new;
        }
        let r = rows.clone();
        shape_pass(&mut self.p[r.clone()], pack.head, &pack.turn, &self.rows[r.clone()], &mut self.d[r.clone()], &mut self.tgt[r], false, self.m.bends);
        let back = transposed(&pack.turn_last);
        let turn = mul_mm(&pack.turn, &back); // the anchor's turn over this substep
        let dt = F::all(self.m.dt);
        let one = F::ONE;
        let car = all3(air.carrier);
        for i in rows.clone() {
            let c = &self.rows[i];
            let mut moved = v::sub(self.p[i], self.x[i]);
            if i + 1 < rows.end {
                moved = v::sub(moved, v::mul(self.corr[i + 1], F::all(FTL_DAMP))); // a child's move pulls its parent
            }
            let mut vn = over(moved, dt);
            let vp = over(self.pushed[i], dt); // a push moves a lock but may not launch it
            vn = v::sub(vn, v::mul(vp, one - cap(F::all(PUSH_SPEED), vp)));
            let vt = over(v::sub(self.tgt[i], self.tgt_last[i]), dt);
            // the target riding rigidly with the anchor instead: it is held near that
            let o = v::sub(self.before[i], pack.head_last);
            let rigid = over(v::sub(v::add(pack.head, mul_mv(&turn, o)), self.tgt_last[i]), dt);
            let e = v::sub(vt, rigid);
            let vt = v::add(rigid, v::mul(e, cap(F::all(TARGET_SPEED), e)));
            let mut rel = v::mul(v::sub(vn, vt), c.sdecay);
            let mut most = F::all(MAX_SPEED);
            if wind {
                let a = v::sub(self.wind_at[i], car);
                most += v::dot(a, a).sqrt();
            }
            rel = v::mul(rel, cap(most, rel));
            vn = v::add(vt, rel);
            self.tgt_last[i] = self.tgt[i];
            let held = v::add(car, v::mul(v::sub(vn, car), c.stick)); // friction slows it against the carrier
            vn = F::ZERO.lt(self.touch[i]).pick3(held, vn);
            self.v[i] = v::mul(vn, c.on);
            self.x[i] = self.p[i];
        }
    }

    // ---------------------------------------------------------------- collisions
    /// Every segment's push, then every tied pair's cloth's: worked out from where all stand, then applied.
    #[inline(always)]
    fn collide(&mut self) {
        self.tries.clear();
        for pi in 0..self.packs.len() {
            let rows = self.packs[pi].rows.clone();
            let mut head = self.packs[pi].head;
            for r in rows {
                let tip = self.p[r];
                self.block(r, head, tip);
                head = tip;
            }
        }
        self.try_all();
        for (t, f) in self.tries.iter().zip(&self.found) {
            if f.clear < 0.0 {
                let (r, l) = (t.seg as usize / W, t.seg as usize % W);
                for i in 0..3 {
                    self.p[r][i].0[l] += f.push[i];
                    self.pushed[r][i].0[l] += f.push[i];
                }
                if f.touch {
                    self.touch[r].0[l] = 1.0;
                }
            }
        }
        if self.link_ends.is_empty() {
            return;
        }
        self.tries.clear();
        self.link_segments(false);
        let first = self.rows.len();
        for b in 0..self.link_head.len() {
            self.block(first + b, self.link_head[b], self.link_tip[b]);
        }
        self.try_all();
        let (p, pushed) = (numbers(&mut self.p), numbers(&mut self.pushed));
        for (t, f) in self.tries.iter().zip(&self.found) {
            let l = t.seg as usize - first * W;
            if f.clear < 0.0 && self.m.link_mid[self.link_seg[l]] {
                let e = &self.link_ends[l];
                for at in [e.a, e.b] {
                    for i in 0..3 {
                        p[at + i * W] += f.push[i];
                        pushed[at + i * W] += f.push[i];
                    }
                    if f.touch {
                        self.touch[at / (3 * W)].0[at % W] = 1.0;
                    }
                }
            }
        }
    }

    /// Work out every try, alone or with help, and note until when each segment is clear.
    #[inline(always)]
    fn try_all(&mut self) {
        let n = self.tries.len();
        let mut found = std::mem::take(&mut self.found);
        found.clear();
        if n > 2 * PIECE {
            found.reserve(n);
            let t = Tries { sim: self, found: found.as_mut_ptr() };
            // SAFETY: `t` and what it borrows stay as they are until `share` is back, with every place up to n written;
            // the features were asked for before this code was entered.
            unsafe {
                self.board.share(n.div_ceil(PIECE), (&raw const t).cast(), try_piece);
                found.set_len(n);
            }
        } else {
            for t in &self.tries {
                found.push(self.try_segment(t));
            }
        }
        self.found = found;
        for (t, f) in self.tries.iter().zip(&self.found) {
            let (c, l) = (&mut self.culls[t.seg as usize / W], t.seg as usize % W);
            // the union's distance changes no faster than the segment and the shapes move
            c.until.0[l] = self.travel + f.clear - 2e-6;
            set_lane(&mut c.head, l, geom::sub(t.head, self.at));
            set_lane(&mut c.tip, l, geom::sub(t.tip, self.at));
        }
    }

    /// The links' segments: between the middles of their two heads and of their two particles (of the state when
    /// `settled`, else of the moving particles).
    #[inline(always)]
    fn link_segments(&mut self, settled: bool) {
        let q = if settled { numbers(&mut self.x) } else { numbers(&mut self.p) };
        for (i, e) in self.link_ends.iter().enumerate() {
            let (b, l) = (i / W, i % W);
            for c in 0..3 {
                let two = match e.root {
                    Some([(pa, la), (pb, lb)]) => self.packs[pa].head[c].0[la] + self.packs[pb].head[c].0[lb],
                    None => q[e.a - 3 * W + c * W] + q[e.b - 3 * W + c * W],
                };
                self.link_head[b][c].0[l] = 0.5 * two;
                self.link_tip[b][c].0[l] = 0.5 * (q[e.a + c * W] + q[e.b + c * W]);
            }
        }
    }

    /// Whether each of a block's segments may be pushed: not while it and the shapes have moved less than it was clear.
    #[inline(always)]
    fn suspects(&self, b: usize, head: P, tip: P) -> u32 {
        let c = &self.culls[b];
        let at = all3(self.at);
        let dh = v::sub(v::sub(head, at), c.head);
        let dt = v::sub(v::sub(tip, at), c.tip);
        let far = v::dot(dh, dh).max(v::dot(dt, dt));
        let left = c.until - F::all(self.travel);
        !F::ZERO.lt(left).and(far.lt(left * left)).bits() & ((1 << W) - 1)
    }

    #[inline(always)]
    fn block(&mut self, b: usize, head: P, tip: P) {
        let mut bits = self.suspects(b, head, tip);
        while bits != 0 {
            let l = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let (head, tip) = (lane(&head, l), lane(&tip, l));
            let moved = self.look_up(b * W + l, head, tip);
            self.tries.push(Try { seg: (b * W + l) as u32, moved, head, tip });
        }
    }

    /// The three points of a segment.
    #[inline(always)]
    fn points(head: V3, tip: V3) -> P {
        let f = F([SAMPLES[0], SAMPLES[1], SAMPLES[2], SAMPLES[2]]);
        [
            f.mul_add(F::all(tip[0] - head[0]), F::all(head[0])),
            f.mul_add(F::all(tip[1] - head[1]), F::all(head[1])),
            f.mul_add(F::all(tip[2] - head[2]), F::all(head[2])),
        ]
    }

    /// Shape `i`'s distance from the points `x` of radius `r`.
    #[inline(always)]
    fn dist(&self, i: usize, x: P, r: f64) -> Near {
        if let Some(&[a, ab]) = self.caps.get(i) {
            let ab3 = [ab.spread::<0>(), ab.spread::<1>(), ab.spread::<2>()];
            let e = [x[0] - a.spread::<0>(), x[1] - a.spread::<1>(), x[2] - a.spread::<2>()];
            let t = (v::dot(e, ab3) * ab.spread::<3>()).max(F::ZERO).min(F::ONE);
            let d = [t.off(ab3[0], e[0]), t.off(ab3[1], e[1]), t.off(ab3[2], e[2])];
            let n = v::dot(d, d).sqrt();
            return Near { dist: n - (a.spread::<3>() + r), out: d, len: n.max(F::all(1e-9)) };
        }
        solid_dist(&self.solids[i - self.caps.len()].2, x, r)
    }

    /// Add a solid's share to a union measured from `zero`.
    #[inline(always)]
    fn add_solid(&self, i: u32, x: P, r: f64, zero: F, sum: &mut F, out: &mut P) {
        let n = self.dist(i as usize, x, r);
        let w = weight(n.dist - zero);
        *sum += w;
        *out = v::add(*out, v::mul(n.out, w / n.len));
    }

    /// Make sure segment `s`'s list holds every shape that could count. Returns how much nearer than the list says a
    /// shape may have come.
    #[inline(always)]
    fn look_up(&mut self, s: usize, head: V3, tip: V3) -> f64 {
        let (h, t) = (geom::sub(head, self.at), geom::sub(tip, self.at));
        let l = &self.segs[s].list;
        if l.made {
            let moved = |a: V3, b: V3| geom::dot(geom::sub(a, b), geom::sub(a, b));
            let moved = moved(h, l.head).max(moved(t, l.tip)).sqrt() + (self.travel - l.travel);
            if moved <= MARGIN {
                return moved;
            }
        }
        self.list(s, head, tip);
        let travel = self.travel;
        let l = &mut self.segs[s].list;
        (l.head, l.tip, l.travel, l.made) = (h, t, travel, true);
        0.0
    }

    #[inline(always)]
    fn list(&mut self, s: usize, head: V3, tip: V3) {
        let n = self.ids.len();
        if !self.balls_fresh {
            for i in 0..n {
                let c = match self.caps.get(i) {
                    Some([a, ab]) => *a + *ab * 0.5,
                    None => {
                        let c = self.solids[i - self.caps.len()].2.c;
                        F([c[0], c[1], c[2], 0.0])
                    }
                };
                let b = &mut self.balls[i / W];
                for k in 0..3 {
                    b[k].0[i % W] = c.0[k];
                }
                b[3].0[i % W] = self.ball_r[i];
            }
            self.balls_fresh = true;
        }
        let r = self.segs[s].radius;
        let mid = all3(geom::scale(geom::add(head, tip), 0.5));
        let most = self.cut + MARGIN;
        let far = most + 0.5 * geom::norm(geom::sub(tip, head)) + r;
        let x = Self::points(head, tip);
        let mut near = std::mem::take(&mut self.segs[s].list.near);
        near.clear();
        for (b, ball) in self.balls.iter().enumerate() {
            let d = v::sub(mid, [ball[0], ball[1], ball[2]]);
            let lim = ball[3] + far;
            let mut bits = v::dot(d, d).lt(lim * lim).bits() & self.segs[s].meets[b] as u32;
            while bits != 0 {
                let i = b * W + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let dist = self.dist(i, x, r).dist.least();
                if dist <= most {
                    near.push((i as u32, dist));
                }
            }
        }
        near.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        self.segs[s].list.near = near;
    }

    /// The push of segment `s`: of its points the one pushed hardest, by the smooth union of the shapes (a log-sum-exp
    /// soft minimum of the distances, so its way out turns smoothly in a crease).
    #[inline(always)]
    fn try_segment(&self, t: &Try) -> Found {
        let (s, moved, head, tip) = (t.seg as usize, t.moved, t.head, t.tip);
        let r = self.segs[s].radius;
        let x = Self::points(head, tip);
        let list = &self.segs[s].list.near;
        // Each shape weighs e^(-its distance / SMOOTH), measured from `zero`, about the nearest's distance.
        let (mut sum, mut out) = (F::ZERO, [F::ZERO; 3]);
        let mut zero = F::all(f64::INFINITY);
        let mut rest = &list[..];
        if let Some((first, others)) = list.split_first() {
            let n = self.dist(first.0 as usize, x, r);
            zero = n.dist;
            sum = F::ONE;
            out = over(n.out, n.len);
            rest = others;
        }
        let mut least = zero;
        if let Some(z) = self.floor {
            let d = x[2] - (z + r);
            if list.is_empty() {
                zero = d;
            }
            // far under the floor: measured from the floor, for the weights to stay within the numbers' range
            let deep = d.lt(zero - DEEP);
            if deep.bits() != 0 {
                let from = deep.pick(d, zero);
                let w = weight(zero - from);
                sum = sum * w;
                out = v::mul(out, w);
                zero = from;
            }
            least = least.min(d);
            let w = weight(d - zero);
            sum += w;
            out[2] += w;
        }
        while let Some((first, others)) = rest.split_first() {
            if first.1 - moved > least.most() + SLIGHT {
                break;
            }
            let n = self.dist(first.0 as usize, x, r);
            least = n.dist.min(least);
            let w = weight(n.dist - zero);
            sum += w;
            let w = w / n.len;
            out = [n.out[0].mul_add(w, out[0]), n.out[1].mul_add(w, out[1]), n.out[2].mul_add(w, out[2])];
            rest = others;
        }
        // those that weigh little, two at a time; the list is in the order of their distances
        let farthest = least.most() + REACH + moved;
        let xs = [G::twice(x[0] - self.at[0]), G::twice(x[1] - self.at[1]), G::twice(x[2] - self.at[2])];
        let floor = G::twice(zero + r);
        let (mut sum2, mut out2) = (G::ZERO, [G::ZERO; 3]);
        while let Some(first) = rest.first().filter(|n| n.1 <= farthest) {
            let (Some(&p), q) = (self.slim.get(first.0 as usize), rest.get(1)) else {
                self.add_solid(first.0, x, r, zero, &mut sum, &mut out);
                rest = &rest[1..];
                continue;
            };
            let q = q.and_then(|q| self.slim.get(q.0 as usize)).copied();
            rest = &rest[if q.is_some() { 2 } else { 1 }..];
            let q = q.unwrap_or(NOWHERE);
            let (a, b) = (G::firsts(p, q), G::seconds(p, q));
            let ab = [b.spread::<0>(), b.spread::<1>(), b.spread::<2>()];
            let e = [xs[0] - a.spread::<0>(), xs[1] - a.spread::<1>(), xs[2] - a.spread::<2>()];
            let t = e[2].mul_add(ab[2], e[1].mul_add(ab[1], e[0] * ab[0])) * b.spread::<3>();
            let t = t.max(G::ZERO).min(G::all(1.0));
            let d = [t.off(ab[0], e[0]), t.off(ab[1], e[1]), t.off(ab[2], e[2])];
            let n = d[2].mul_add(d[2], d[1].mul_add(d[1], d[0] * d[0])).sqrt();
            let far = (n - a.spread::<3>()) - floor;
            let w = (far * G::all(-1.0 / SMOOTH as f32)).max(G::all(-80.0)).exp();
            sum2 = sum2 + w;
            let w = w / n; // (they are centimetres away: n is no zero)
            out2 = [d[0].mul_add(w, out2[0]), d[1].mul_add(w, out2[1]), d[2].mul_add(w, out2[2])];
        }
        sum += sum2.halves();
        out = [out[0] + out2[0].halves(), out[1] + out2[1].halves(), out[2] + out2[2].halves()];
        let soft = zero - sum.ln() * SMOOTH; // (nothing about: no number, and `min` below takes the other)
        // of the points the one pushed hardest; one nearer the root has a longer lever, up to a cap
        let mags = (-soft).max(F::ZERO) * LEVERS;
        let mut k = 0;
        for i in 1..3 {
            if mags.0[i] > mags.0[k] {
                k = i;
            }
        }
        let mag = mags.0[k];
        let push = if mag > 0.0 {
            let o = lane(&out, k);
            geom::scale(o, mag.min(PUSH_CAP) / geom::norm(o).max(1e-12))
        } else {
            [0.0; 3]
        };
        Found { clear: soft.min(F::all(CLEAR_MOST)).least(), push, touch: mag > CONTACT_EPS }
    }

    /// How deep the deepest point of segment `s` lies in a shape, and which (the floor: the model's shape count).
    #[inline(always)]
    fn measure(&mut self, s: usize, head: V3, tip: V3) -> (f64, u32) {
        let moved = self.look_up(s, head, tip);
        let r = self.segs[s].radius;
        let x = Self::points(head, tip);
        let (mut deep, mut who) = (F::all(f64::NEG_INFINITY), [u32::MAX; W]);
        let mut take = |pen: F, id: u32| {
            for i in 0..W {
                if pen.0[i] > deep.0[i] {
                    (deep.0[i], who[i]) = (pen.0[i], id);
                }
            }
        };
        for &(i, was) in &self.segs[s].list.near {
            if was - moved > 0.0 {
                break; // neither this shape nor those after it can hold a point
            }
            take(-self.dist(i as usize, x, r).dist, self.ids[i as usize]);
        }
        if let Some(z) = self.floor {
            take(F::all(z + r) - x[2], self.m.shapes.items.len() as u32);
        }
        let mut k = 0;
        for i in 1..3 {
            if deep.0[i] > deep.0[k] {
                k = i;
            }
        }
        (deep.0[k], who[k])
    }

    /// Keep the state as the record's next frame.
    #[inline(always)]
    fn record(&mut self, rec: &mut Record) {
        let first = rec.depth.len();
        let n = self.out.len();
        rec.depth.resize(first + n, f64::NEG_INFINITY);
        rec.shape.resize(first + n, u32::MAX);
        for k in 0..n {
            let (r, l) = self.out[k];
            rec.x.push(lane(&self.x[r], l));
            rec.q.push(geom::mat_to_quat(&mat_lane(&self.d[r], l)));
        }
        for pi in 0..self.packs.len() {
            let mut head = self.packs[pi].head;
            for r in self.packs[pi].rows.clone() {
                let tip = self.x[r];
                let mut bits = self.suspects(r, head, tip);
                while bits != 0 {
                    let l = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let k = first + self.index[r * W + l];
                    (rec.depth[k], rec.shape[k]) = self.measure(r * W + l, lane(&head, l), lane(&tip, l));
                }
                head = tip;
            }
        }
        if self.link_ends.is_empty() {
            return;
        }
        self.link_segments(true); // the cloth between chains counts for its first particle
        for b in 0..self.link_head.len() {
            let (head, tip) = (self.link_head[b], self.link_tip[b]);
            let mut bits = self.suspects(self.rows.len() + b, head, tip);
            while bits != 0 {
                let l = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let (d, w) = self.measure((self.rows.len() + b) * W + l, lane(&head, l), lane(&tip, l));
                let a = self.link_ends[b * W + l].a;
                let k = first + self.index[a / (3 * W) * W + a % W];
                if d > rec.depth[k] {
                    (rec.depth[k], rec.shape[k]) = (d, w);
                }
            }
        }
    }
}

/// Carry a pack's chains along by their share of their anchors' move since the last substep: particles and rest-shape
/// targets turn about each root and shift with it, velocities turn. They feel only the rest.
#[inline(always)]
fn carry(pack: &Pack, x: &mut [P], tgt: &mut [P], vel: &mut [P]) {
    let back = transposed(&pack.turn_last);
    let turn = mul_mm(&pack.turn, &back);
    let mut rot = mat_all(&geom::EYE);
    for l in 0..W {
        if pack.carry.0[l] > 0.0 {
            let r = turn_share(&mat_lane(&turn, l), pack.carry.0[l]);
            for j in 0..9 {
                rot[j].0[l] = r[j];
            }
        }
    }
    let on = F::ZERO.lt(pack.carry);
    let o = pack.head_last;
    let shift = v::add(o, v::mul(v::sub(pack.head, o), pack.carry));
    for i in 0..x.len() {
        x[i] = on.pick3(v::add(shift, mul_mv(&rot, v::sub(x[i], o))), x[i]);
        tgt[i] = on.pick3(v::add(shift, mul_mv(&rot, v::sub(tgt[i], o))), tgt[i]);
        vel[i] = on.pick3(mul_mv(&rot, vel[i]), vel[i]);
    }
}

/// How far the points `x` of radius `r` are from a box or a cylinder.
#[inline(always)]
fn solid_dist(s: &Shape, x: P, r: f64) -> Near {
    let m = mat_all(&s.m);
    let l = tmul_mv(&m, v::sub(x, all3(s.c)));
    let e = if s.kind == Kind::Box {
        let mut e = l;
        for k in 0..3 {
            let h = F::all((s.half[k] - s.rnd).max(1e-6));
            e[k] = l[k] - l[k].max(-h).min(h);
        }
        e
    } else {
        let (rc, hh) = (F::all((s.r - s.rnd).max(1e-6)), F::all((s.half[2] - s.rnd).max(1e-6)));
        let rad = (l[0] * l[0] + l[1] * l[1]).sqrt();
        let q = rad.min(rc) / rad.max(F::all(1e-9));
        [q.off(l[0], l[0]), q.off(l[1], l[1]), l[2] - l[2].max(-hh).min(hh)]
    };
    let n = v::dot(e, e).sqrt();
    if n.least() > 1e-9 {
        return Near { dist: n - (r + s.rnd), out: mul_mv(&m, e), len: n };
    }
    // a point inside leaves by the nearest face
    let mut near = Near { dist: F::ZERO, out: [F::ZERO; 3], len: F::ONE };
    for i in 0..W {
        let (pen, n) = s.depth(lane(&x, i), r);
        near.dist.0[i] = -pen;
        set_lane(&mut near.out, i, n);
    }
    near
}
