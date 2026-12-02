// The cord solver (mkmmd/solvers/cable.py: Rope.step with its rounds, the floor's friction, the taut pass and the
// bodies, and the body depth of Rope.measure) on the GPU in 64-bit floats, as numpy steps it: one workgroup per cord, a
// thread per particle (per pair in the length rounds), every row (a substep) of every cord in the same dispatches,
// covering the rows [span.x, span.y). The plug's path on every substep, the bodies' world geometry on every frame and
// the model's constants come from the plan (mkmmd/solvers/cable_gpu.py), worked out by cable.py's own code; the taut
// pass, a walk from the plug down the cord, is the first thread's.
//
// The state (particles, their previous positions, the far end's held points) lives in `st` between dispatches and in
// workgroup memory while a dispatch runs. Records: every frame's particles and their body depth (Rope.measure's: the
// deepest penetration of a particle past ANCHOR_FREE into a body, 0 if none).

const WG: u32 = 128u;
const MAXN: u32 = 512u;            // particles of a cord (lib.rs: cable::MAXN)
const MAXPIN: u32 = 8u;            // held points at its far end
const PER: u32 = MAXN / WG;
const HW: u32 = 16u;               // header words a cord
const SH: u32 = 16u;               // floats a body a frame: centre or a (3), rotation row-major or b (9), sizes (4)

// header words (lib.rs: cable::pack)
const H_N: u32 = 0u;
const H_PIN: u32 = 1u;
const H_NK: u32 = 2u;
const H_NROWS: u32 = 3u;
const H_SETTLE: u32 = 4u;
const H_SUB: u32 = 5u;
const H_ITERS: u32 = 6u;
const H_EVERY: u32 = 7u;
const H_FLOOR: u32 = 8u;
const O_CF: u32 = 9u;
const O_ROW: u32 = 10u;
const O_SHAPE: u32 = 11u;
const O_KIND: u32 = 12u;
const O_ST: u32 = 13u;
const O_OUT: u32 = 14u;
// constants (cf from O_CF; each body's reach follows them)
const C_L: u32 = 0u;
const C_R: u32 = 1u;
const C_RM: u32 = 2u;
const C_FLOOR: u32 = 3u;
const C_DECAY: u32 = 4u;
const C_GDT2: u32 = 5u;
const C_LIM: u32 = 6u;
const C_SLIM: u32 = 7u;
const C_HANG: u32 = 8u;
const C_DRAG: u32 = 9u;
const C_LYING: u32 = 10u;
const C_BEND: u32 = 11u;
const C_FREE: u32 = 12u;
const C_TOUCH: u32 = 13u;
const NCF: u32 = 14u;

@group(0) @binding(0) var<storage, read> hdr: array<u32>;
@group(0) @binding(1) var<storage, read> cf: array<f64>;
@group(0) @binding(2) var<storage, read> rows: array<f64>;
@group(0) @binding(3) var<storage, read> shp: array<f64>;
@group(0) @binding(4) var<storage, read> kinds: array<u32>;
@group(0) @binding(5) var<storage, read_write> st: array<f64>;
@group(0) @binding(6) var<storage, read_write> outb: array<f64>;
@group(0) @binding(7) var<uniform> span: vec4<u32>;

var<workgroup> X: array<vec3<f64>, MAXN>;
var<workgroup> PV: array<vec3<f64>, MAXN>;
var<workgroup> M: array<vec3<f64>, MAXN>;          // the bend's midpoint offsets (inner particles)
var<workgroup> TL: array<vec3<f64>, MAXPIN>;
var<workgroup> U: array<u32, HW>;
var<workgroup> u_rows: u32;
var<workgroup> u_iters: u32;
var<workgroup> u_moved: u32;
var<workgroup> u_over: array<atomic<u32>, MAXN / 32u>;    // the taut pass's particles over the one above them

// Each thread's particles' near bodies: those the particle would touch were it GUARD thicker (gathered on a frame's
// first row and a dispatch's, and again for a particle that has since moved GUARD). A body's distance from its core
// changes no faster than the particle moves, so until then no other body can touch it, and only these are worked;
// past MW words of bodies every body is.
const MW: u32 = 4u;
const GUARD: f64 = 0.03;
var<private> near: array<u32, PER * MW>;
var<private> near_at: array<vec3<f64>, PER>;
var<private> near_f: u32 = 0xffffffffu;

fn hf(i: u32) -> f64 { return cf[U[O_CF] + i]; }

fn held(i: u32) -> bool { return i < 2u || i >= U[H_N] - U[H_PIN]; }

fn norm3(d: vec3<f64>) -> f64 { return sqrt(d.x * d.x + d.y * d.y + d.z * d.z); }

fn sv(o: u32) -> vec3<f64> { return vec3<f64>(shp[o], shp[o + 1u], shp[o + 2u]); }

// ---------------------------------------------------------------- bodies (geom.penetration, a body at a time)
struct Hit {
    pen: f64,
    n: vec3<f64>,
}

fn rot_t(b: u32, v: vec3<f64>) -> vec3<f64> {          // the body's rotation transposed times v (world -> its axes)
    return vec3<f64>(shp[b + 3u] * v.x + shp[b + 6u] * v.y + shp[b + 9u] * v.z,
                     shp[b + 4u] * v.x + shp[b + 7u] * v.y + shp[b + 10u] * v.z,
                     shp[b + 5u] * v.x + shp[b + 8u] * v.y + shp[b + 11u] * v.z);
}

fn rot(b: u32, v: vec3<f64>) -> vec3<f64> {
    return vec3<f64>(shp[b + 3u] * v.x + shp[b + 4u] * v.y + shp[b + 5u] * v.z,
                     shp[b + 6u] * v.x + shp[b + 7u] * v.y + shp[b + 8u] * v.z,
                     shp[b + 9u] * v.x + shp[b + 10u] * v.y + shp[b + 11u] * v.z);
}

// Whether a point of radius r is within body k's reach (its bounding radius from its centre, cf after the constants;
// a capsule's centre is its middle): beyond it, its penetration is below 0.
fn reaches(k: u32, fb: u32, p: vec3<f64>, r: f64) -> bool {
    let b = fb + SH * k;
    let q = p - sv(select(b, b + 6u, kinds[U[O_KIND] + k] == 1u));
    let reach = cf[U[O_CF] + NCF + k] + r;
    return q.x * q.x + q.y * q.y + q.z * q.z <= reach * reach;
}

// 1 / sqrt(q) for a normal q > 0: the 32-bit estimate and two Newton steps in 64 bits, to a few roundings of the
// correctly rounded value (the card has no fast 64-bit square root or division: Mesa's are long sequences of fma with
// their special cases).
fn rsq64(q: f64) -> f64 {
    var y = f64(inverseSqrt(f32(q)));
    let h = 0.5 * q;
    y = y * (1.5 - h * y * y);
    return y * (1.5 - h * y * y);
}

// (|d|, 1 / max(|d|, 1e-9)) from q = |d|^2, to a few roundings of numpy's sqrt and division.
fn dist_inv(q: f64) -> vec2<f64> {
    if (q <= 1e-18) { return vec2<f64>(sqrt(q), 1e9); }
    let inv = rsq64(q);
    return vec2<f64>(q * inv, inv);
}

fn dot3(d: vec3<f64>) -> f64 { return d.x * d.x + d.y * d.y + d.z * d.z; }

// Whether a point q = dist^2 from a body's core may be deeper in it than the deepest so far: dist < lim (the body's
// clearance less that depth).
fn may_beat(q: f64, lim: f64) -> bool { return lim > 0.0 && q < lim * lim * (1.0 + 1e-9); }

// The penetration of a point of radius r into body k (> 0 inside) and the way out of it, when deeper than `best`;
// pen -1 when not (worked no further).
fn body(k: u32, fb: u32, p: vec3<f64>, r: f64, best: f64) -> Hit {
    let no = Hit(-1.0, vec3<f64>(0.0));
    let b = fb + SH * k;
    let kd = kinds[U[O_KIND] + k];
    if (kd <= 1u) {                                     // sphere: c, R; capsule: a, b, R, 1 / |b - a|^2
        var d = p - sv(b);
        if (kd == 1u) {
            let ab = sv(b + 3u) - sv(b);
            d = d - clamp((d.x * ab.x + d.y * ab.y + d.z * ab.z) * shp[b + 13u], 0.0, 1.0) * ab;
        }
        let q = dot3(d);
        let reach = shp[b + 12u] + r;
        if (!may_beat(q, reach - best)) { return no; }
        let di = dist_inv(q);
        return Hit(reach - di.x, d * di.y);
    }
    let loc = rot_t(b, p - sv(b));                      // box: half (3), rounded by rnd
    let rnd = shp[b + 15u];
    let hb = max(vec3<f64>(shp[b + 12u], shp[b + 13u], shp[b + 14u]) - rnd, vec3<f64>(1e-6));
    let clear = r + rnd;
    let d = loc - clamp(loc, -hb, hb);
    let q = dot3(d);
    if (q > 1e-18) {
        if (!may_beat(q, clear - best)) { return no; }
        let di = dist_inv(q);
        return Hit(clear - di.x, rot(b, d * di.y));
    }
    let gap = hb - abs(loc);                            // inside: out by the nearest face
    var ax = 0u;
    if (gap.y < gap[ax]) { ax = 1u; }
    if (gap.z < gap[ax]) { ax = 2u; }
    var n_in = vec3<f64>(0.0);
    n_in[ax] = select(1.0lf, -1.0lf, loc[ax] < 0.0);
    return Hit(gap[ax] + clear, rot(b, n_in));
}

fn near_one(q: u32, fb: u32, p: vec3<f64>) {
    let r = hf(C_R) + GUARD;
    near_at[q] = p;
    for (var w = 0u; w < MW; w++) { near[q * MW + w] = 0u; }
    for (var k = 0u; k < U[H_NK]; k++) {
        if (reaches(k, fb, p, r) && body(k, fb, p, r, 0.0).pen > 0.0) { near[q * MW + k / 32u] |= 1u << (k % 32u); }
    }
}

fn gather(lid: u32, fb: u32) {
    if (U[H_NK] > 32u * MW) { return; }
    for (var q = 0u; q < PER; q++) {
        let i = lid + q * WG;
        if (i >= U[H_N]) { break; }
        near_one(q, fb, X[i]);
    }
}

// The body particle i (at p, of radius r <= C_R) is deepest in, the first of the deepest in the plan's order (geom's
// argmax over the kinds in turn), and how deep; depth 0 if in none.
fn deepest(i: u32, fb: u32, p: vec3<f64>, r: f64) -> Hit {
    var best = Hit(0.0, vec3<f64>(0.0));
    if (U[H_NK] > 32u * MW) {
        for (var k = 0u; k < U[H_NK]; k++) {
            if (reaches(k, fb, p, r)) {
                let h = body(k, fb, p, r, best.pen);
                if (h.pen > best.pen) { best = h; }
            }
        }
        return best;
    }
    let q = i / WG;
    if (dot3(p - near_at[q]) > GUARD * GUARD) { near_one(q, fb, p); }
    for (var w = 0u; w < MW; w++) {
        var bits = near[q * MW + w];
        while (bits != 0u) {
            let k = 32u * w + firstTrailingBit(bits);
            bits &= bits - 1u;
            let h = body(k, fb, p, r, best.pen);
            if (h.pen > best.pen) { best = h; }
        }
    }
    return best;
}

// Rope._bodies for particle i: pushed out of the body it is deepest in.
fn bodies(i: u32, fb: u32) {
    if (held(i) || f64(i) * hf(C_L) <= hf(C_FREE)) { return; }
    let p = X[i];
    let h = deepest(i, fb, p, hf(C_R));
    if (h.pen > 0.0) { X[i] = p + h.n * h.pen; }
}

fn floor_one(i: u32) {
    if (U[H_FLOOR] == 0u || held(i)) { return; }
    let z = hf(C_FLOOR) + hf(C_R);
    if (X[i].z < z) { X[i].z = z; }
}

// ---------------------------------------------------------------- one substep (Rope.step)
// Rope._lengths, the pairs of one parity. Each pair's share c = (ln - L) / (ln s) is worked as (q - L^2) / ((ln + L) ln s)
// in 32-bit floats from the 64-bit q - L^2 (what cancels stays exact): c to 1e-7 of itself, the particles' moves to
// 1e-7 of theirs, their positions in 64 bits (a 64-bit square root and division are long sequences on the card).
fn lengths(lid: u32, par: u32) {
    let n = U[H_N];
    let L = hf(C_L);
    let L2 = L * L;
    let L32 = f32(L);
    for (var j = lid; 2u * j + par + 1u < n; j += WG) {
        let i = 2u * j + par;
        let wa = !held(i);
        let wb = !held(i + 1u);
        if (!wa && !wb) { continue; }
        let d = X[i + 1u] - X[i];
        let q = dot3(d);
        if (q <= 1e-24) { continue; }
        let s = select(0.0, 1.0, wa) + select(0.0, 1.0, wb);
        let ln = sqrt(f32(q));
        let c = f64(f32(q - L2) / ((ln + L32) * ln * s));
        if (wa) { X[i] = X[i] + c * d; }
        if (wb) { X[i + 1u] = X[i + 1u] - c * d; }
    }
}

// Rope._tethers: no particle further from the plug, nor from the far end's first held point, than its cord's length.
fn tethers(lid: u32) {
    let n = U[H_N];
    let k = n - U[H_PIN];
    let L = hf(C_L);
    let head = X[0];
    let foot = X[k];
    for (var i = lid; i < n; i += WG) {
        if (held(i)) { continue; }
        var p = X[i];
        let arc_h = f64(i) * L;
        var d = p - head;
        var q = dot3(d);
        if (q > arc_h * arc_h * (1.0 - 1e-9)) {                 // (no square root for what is well within)
            let di = dist_inv(q);
            if (di.x > arc_h && di.x > 1e-12) { p = head + d * (arc_h * di.y); }
        }
        let arc_t = f64(k - i) * L;
        d = p - foot;
        q = dot3(d);
        if (q > arc_t * arc_t * (1.0 - 1e-9)) {
            let di = dist_inv(q);
            if (di.x > arc_t && di.x > 1e-12) { p = foot + d * (arc_t * di.y); }
        }
        X[i] = p;
    }
}

fn mid_off(j: u32) -> vec3<f64> { return 0.5 * (X[j - 1u] + X[j + 1u]) - X[j]; }

// Rope._bend's shift of particle i from the offsets of its own and its neighbours' midpoints (M): (2/3) of its own, less
// a third of each neighbour's (m / 3 as m * (1/3): to a rounding).
fn bend_dx(i: u32, n: u32) -> vec3<f64> {
    var v = (2.0 / 3.0) * M[i];
    if (i + 2u < n) { v = v - M[i + 1u] * (1.0 / 3.0); }
    if (i >= 2u) { v = v - M[i - 1u] * (1.0 / 3.0); }
    return v;
}

fn step(lid: u32, row: u32, fb: u32) {
    let n = U[H_N];
    let pin = U[H_PIN];
    let k = n - pin;
    let L = hf(C_L);
    let rb = U[O_ROW] + 6u * row;
    let plug = vec3<f64>(rows[rb], rows[rb + 1u], rows[rb + 2u]);
    let dir = vec3<f64>(rows[rb + 3u], rows[rb + 4u], rows[rb + 5u]);
    let decay = hf(C_DECAY);
    let g = vec3<f64>(0.0, 0.0, hf(C_GDT2));
    for (var i = lid; i < n; i += WG) {                 // verlet prediction, the held points put back
        let x = X[i];
        var p = x + (x - PV[i]) * decay + g;
        if (i == 0u) { p = plug; }
        if (i == 1u) { p = plug + dir * L; }
        if (i >= k) { p = TL[i - k]; }
        PV[i] = x;
        X[i] = p;
    }
    workgroupBarrier();
    let iters = workgroupUniformLoad(&u_iters);
    let every = U[H_EVERY];
    let have = U[H_NK] > 0u;
    let bend = hf(C_BEND);
    for (var it = 0u; it < iters; it++) {
        lengths(lid, 0u);
        workgroupBarrier();
        lengths(lid, 1u);
        workgroupBarrier();
        tethers(lid);
        workgroupBarrier();
        for (var i = max(lid, 1u); i + 1u < n; i += WG) { M[i] = mid_off(i); }    // Rope._bend: a weak pull toward
        workgroupBarrier();                                                         // the neighbours' midpoint
        let collide = have && (it % every == every - 1u || it == iters - 1u);
        for (var q = 0u; q < PER; q++) {
            let i = lid + q * WG;
            if (i >= n) { break; }
            if (!held(i)) { X[i] = X[i] + bend * bend_dx(i, n); }
            floor_one(i);
            if (collide && (span.z & 1u) == 0u) { bodies(i, fb); }
        }
        workgroupBarrier();
    }
    if (U[H_FLOOR] != 0u) {                             // Coulomb friction on the floor
        let touch = hf(C_TOUCH);
        let lim = hf(C_LIM);
        let slim = hf(C_SLIM);
        for (var i = lid; i < n; i += WG) {
            let x = X[i];
            if (held(i) || x.z > touch) { continue; }
            let slide = x.xy - PV[i].xy;
            let q = slide.x * slide.x + slide.y * slide.y;
            var keep = 0.0lf;
            if (q >= slim * slim * (1.0 - 1e-9)) {
                let si = dist_inv(q);
                if (si.x >= slim) { keep = max(si.x - lim, 0.0) * si.y; }
            }
            X[i] = vec3<f64>(PV[i].xy + slide * keep, x.z);
        }
    }
    workgroupBarrier();
    if ((span.z & 2u) == 0u) { taut(lid); } else if (lid == 0u) { u_moved = 0u; }
    if (workgroupUniformLoad(&u_moved) != 0u) {
        for (var i = lid; i < n; i += WG) {
            floor_one(i);
            if (have) { bodies(i, fb); }
        }
    }
    workgroupBarrier();
}

// Whether the taut pass brings particle i (at x) in behind the one above it: further than a segment and TAUT of one
// from it (DRAG_AT of one when it lies on the floor). Returns (the distance, the share of it it is brought to; 0 if not).
fn over(x: vec3<f64>, above: vec3<f64>) -> vec2<f64> {
    let on = U[H_FLOOR] != 0u && x.z - hf(C_R) <= hf(C_LYING);
    let thr = select(hf(C_HANG), hf(C_DRAG), on);
    let dd = x - above;
    let q = dot3(dd);
    if (q <= thr * thr * (1.0 - 1e-9)) { return vec2<f64>(0.0); }     // (no square root for what is well within)
    let di = dist_inv(q);
    if (di.x > thr) { return vec2<f64>(di.x, select(hf(C_L), thr, on) * di.y); }
    return vec2<f64>(0.0);
}

// The first particle from `at` on that the taut pass's check found over the one above it (n if none).
fn next_over(at: u32, n: u32) -> u32 {
    for (var w = at / 32u; 32u * w < n; w++) {
        var bits = atomicLoad(&u_over[w]);
        if (w == at / 32u) { bits &= ~0u << (at % 32u); }
        if (bits != 0u) { return min(32u * w + firstTrailingBit(bits), n); }
    }
    return n;
}

// Rope._taut: the far end dragged when the plug is further from it than the cord is long (the first thread), then
// from the plug down, a particle `over` the one above it brought back onto it. Every thread checks its particles
// against the ones above them; the walk is the first thread's, from each particle found over through those it moves:
// a particle it leaves is where it was, so the ones below it stand as found until the next one over. Sets u_moved:
// whether anything moved.
fn taut(lid: u32) {
    let n = U[H_N];
    let k = n - U[H_PIN];
    let L = hf(C_L);
    let floor = U[H_FLOOR] != 0u;
    if (lid == 0u) {
        u_moved = 0u;
        var d = X[0] - X[k];
        let short = norm3(d) - L * f64(k);
        if (short > 0.0) {
            if (floor) { d.z = 0.0; }
            let ln = norm3(d);
            if (ln > 1e-9) {
                let mv = d / ln * min(short, L);
                for (var j = 0u; j < U[H_PIN]; j++) {
                    TL[j] = TL[j] + mv;
                    X[k + j] = TL[j];
                }
                u_moved = 1u;
            }
        }
    }
    if (lid < MAXN / 32u) { atomicStore(&u_over[lid], 0u); }
    workgroupBarrier();
    for (var i = max(lid, 2u); i < n; i += WG) {
        if (over(X[i], X[i - 1u]).x > 0.0) { atomicOr(&u_over[i / 32u], 1u << (i % 32u)); }
    }
    workgroupBarrier();
    if (lid != 0u) { return; }
    var i = next_over(2u, n);
    while (i < n) {
        var above = X[i - 1u];
        loop {
            let x = X[i];
            let o = over(x, above);
            if (o.x <= 0.0) { break; }
            above = above + (x - above) * o.y;
            PV[i] = PV[i] + (above - x);
            X[i] = above;
            u_moved = 1u;
            i++;
            if (i >= n) { break; }
        }
        i = next_over(i + 1u, n);
    }
    if (u_moved != 0u) {
        for (var j = 0u; j < U[H_PIN]; j++) {
            var x = X[k + j];
            if (floor) { x.z = hf(C_FLOOR) + hf(C_R); }
            X[k + j] = x;
            TL[j] = x;
        }
    }
}

// Rope.measure's body depth of particle i (radius without the collision margin), with its position.
fn record(lid: u32, slot: u32, fb: u32) {
    let n = U[H_N];
    let rm = hf(C_RM);
    for (var i = lid; i < n; i += WG) {
        let p = X[i];
        var dep = 0.0lf;
        if (f64(i) * hf(C_L) > hf(C_FREE) && U[H_NK] > 0u) { dep = deepest(i, fb, p, rm).pen; }
        let o = U[O_OUT] + 4u * (slot * n + i);
        outb[o] = p.x;
        outb[o + 1u] = p.y;
        outb[o + 2u] = p.z;
        outb[o + 3u] = dep;
    }
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let base = wid.x * HW;
    if (lid < HW) { U[lid] = hdr[base + lid]; }
    if (lid == 0u) {
        u_rows = hdr[base + H_NROWS];
        u_iters = hdr[base + H_ITERS];
    }
    let nrows = workgroupUniformLoad(&u_rows);
    let n = U[H_N];
    let pin = U[H_PIN];
    let so = U[O_ST];
    for (var i = lid; i < n; i += WG) {
        X[i] = vec3<f64>(st[so + 3u * i], st[so + 3u * i + 1u], st[so + 3u * i + 2u]);
        let o = so + 3u * (n + i);
        PV[i] = vec3<f64>(st[o], st[o + 1u], st[o + 2u]);
    }
    if (lid < pin) {
        let o = so + 3u * (2u * n + lid);
        TL[lid] = vec3<f64>(st[o], st[o + 1u], st[o + 2u]);
    }
    workgroupBarrier();
    let settle = U[H_SETTLE];
    let sub = U[H_SUB];
    let per_frame = 16u * U[H_NK];
    let r1 = min(span.y, nrows);
    for (var r = span.x; r < r1; r++) {
        var f = 0u;
        if (r >= settle) { f = (r - settle) / sub; }
        let fb = U[O_SHAPE] + per_frame * f;
        if (f != near_f) {
            gather(lid, fb);
            near_f = f;
        }
        step(lid, r, fb);
        if (r >= settle && (r - settle) % sub == sub - 1u) {
            record(lid, f, fb);
        }
    }
    workgroupBarrier();
    for (var i = lid; i < n; i += WG) {
        let x = X[i];
        st[so + 3u * i] = x.x;
        st[so + 3u * i + 1u] = x.y;
        st[so + 3u * i + 2u] = x.z;
        let o = so + 3u * (n + i);
        let pv = PV[i];
        st[o] = pv.x;
        st[o + 1u] = pv.y;
        st[o + 2u] = pv.z;
    }
    if (lid < pin) {
        let o = so + 3u * (2u * n + lid);
        st[o] = TL[lid].x;
        st[o + 1u] = TL[lid].y;
        st[o + 2u] = TL[lid].z;
    }
}
