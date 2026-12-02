// The strap solver (mkmmd/solvers/strap.py: Band.step, its verlet prediction with the motion relative to a run's ends
// dying, the bend, and the rounds of segment lengths, the band's length to either end of its run and her surface) on the
// GPU in 64-bit floats, as numpy steps it: one workgroup per strap, every row (a substep) of every strap in the same
// dispatches, covering the rows [span.x, span.y). Where the prop and her skin put the points, her skin under each point
// and the way out of her there on every frame, and the model's constants come from the plan
// (mkmmd/solvers/strap_gpu.py), worked out by strap.py's own code; a substep's are taken between two frames here as
// strap.simulate takes them.
//
// The state (the points and the free ones' previous positions) lives in `st` between dispatches and in workgroup memory
// while a dispatch runs. A held or carried point is where its target put it, so its position is also the target of the
// substep before. Records: the points on every frame.

const WG: u32 = 64u;
const MAXN: u32 = 256u;            // points of a strap (lib.rs: strap::MAXN)
const HW: u32 = 16u;               // header words a strap
const PF: u32 = 10u;               // floats a point a frame: target (3), her skin under it (3), the way out of her (3),
                                   // 1 where she is under it (else 0)

// header words (lib.rs: strap::run)
const H_N: u32 = 0u;
const H_NROWS: u32 = 1u;
const H_SETTLE: u32 = 2u;
const H_SUB: u32 = 3u;
const H_ITERS: u32 = 4u;
const H_NFREE: u32 = 5u;
const H_NP0: u32 = 6u;
const H_NP1: u32 = 7u;
const O_CF: u32 = 8u;              // the constants, the substeps' weights, then per point L, u, sa, sb (cf)
const O_IX: u32 = 9u;              // per point a, b and whether it is free, the free points, the pairs of each parity (ix)
const O_FR: u32 = 10u;             // the frames (frm)
const O_ST: u32 = 11u;             // the state (st)
const O_OUT: u32 = 12u;            // the records (outb)
// constants
const C_DECAY: u32 = 0u;
const C_GDT2: u32 = 1u;
const C_BEND: u32 = 2u;
const C_STANDOFF: u32 = 3u;
const NCF: u32 = 4u;

@group(0) @binding(0) var<storage, read> hdr: array<u32>;
@group(0) @binding(1) var<storage, read> cf: array<f64>;
@group(0) @binding(2) var<storage, read> ix: array<u32>;
@group(0) @binding(3) var<storage, read> frm: array<f64>;
@group(0) @binding(4) var<storage, read_write> st: array<f64>;
@group(0) @binding(5) var<storage, read_write> outb: array<f64>;
@group(0) @binding(6) var<uniform> span: vec4<u32>;

var<workgroup> X: array<vec3<f64>, MAXN>;
var<workgroup> XP: array<vec3<f64>, MAXN>;         // the free points' previous positions
var<workgroup> MV: array<vec3<f64>, MAXN>;         // what the held and carried points did this substep; then the bend's
var<workgroup> UN: array<vec3<f64>, MAXN>;         // her skin under each free point (by its place among the free) ...
var<workgroup> UP: array<vec3<f64>, MAXN>;         // ... and the way out of her there
var<workgroup> HAS: array<u32, MAXN>;              // ... where she is under it
var<workgroup> FREE: array<u32, MAXN>;
var<workgroup> U: array<u32, HW>;
var<workgroup> u_rows: u32;
var<workgroup> u_iters: u32;

fn hf(i: u32) -> f64 { return cf[U[O_CF] + i]; }

fn fv(o: u32) -> vec3<f64> { return vec3<f64>(frm[o], frm[o + 1u], frm[o + 2u]); }

fn dot3(d: vec3<f64>) -> f64 { return d.x * d.x + d.y * d.y + d.z * d.z; }

// 1 / sqrt(q) for a normal q > 0: the 32-bit estimate and two Newton steps in 64 bits, to a few roundings of the
// correctly rounded value (the card has no fast 64-bit square root or division: Mesa's are long sequences of fma).
fn rsq64(q: f64) -> f64 {
    var y = f64(inverseSqrt(f32(q)));
    let h = 0.5 * q;
    y = y * (1.5 - h * y * y);
    return y * (1.5 - h * y * y);
}

// strap._unit: v / max(|v|, 1e-12).
fn unit(v: vec3<f64>) -> vec3<f64> {
    let q = dot3(v);
    if (q <= 1e-24) { return v * 1e12; }
    return v * rsq64(q);
}

// The band's length from a free point p to a run's end e: never farther than `far` (> 0).
fn tether(p: vec3<f64>, e: vec3<f64>, far: f64) -> vec3<f64> {
    let d = p - e;
    let q = dot3(d);
    if (q <= far * far * (1.0 - 1e-9)) { return p; }        // (no square root for what is well within)
    let inv = rsq64(q);
    let dist = q * inv;
    if (dist <= far) { return p; }
    return p - d * ((dist - far) * inv);
}

// Band.step's segment lengths, the pairs of one parity (neither end of a pair moves another pair's). Each pair's share
// c = (ln - L) / (ln s) is worked as (q - L^2) / ((ln + L) ln s) in 32-bit floats from the 64-bit q - L^2 (what cancels
// stays exact): c to 1e-7 of itself, the points' moves to 1e-7 of theirs, their positions in 64 bits (a 64-bit square
// root and division are long sequences on the card).
fn pairs(lid: u32, par: u32) {
    let n = U[H_N];
    let ixo = U[O_IX] + 3u * n + U[H_NFREE] + select(0u, U[H_NP0], par == 1u);
    let lo = U[O_CF] + NCF + U[H_SUB];
    for (var j = lid; j < U[H_NP0 + par]; j += WG) {
        let i = ix[ixo + j];
        let wa = FREE[i] != 0u;
        let wb = FREE[i + 1u] != 0u;
        let d = X[i + 1u] - X[i];
        let q = dot3(d);
        let L = cf[lo + i];
        let s = select(0.0, 1.0, wa) + select(0.0, 1.0, wb);
        var c: f64;
        if (q > 1e-18) {
            let ln = sqrt(f32(q));
            c = f64(f32(q - L * L) / ((ln + f32(L)) * ln * s));
        } else {
            c = (1e-9 - L) * 1e9 / f64(s);
        }
        if (wa) { X[i] = X[i] + c * d; }
        if (wb) { X[i + 1u] = X[i + 1u] - c * d; }
    }
}

// ---------------------------------------------------------------- one substep (Band.step)
fn step(lid: u32, r: u32) {
    let n = U[H_N];
    let nf = U[H_NFREE];
    let settle = U[H_SETTLE];
    let sub = U[H_SUB];
    let ixo = U[O_IX];
    let co = U[O_CF] + NCF + sub;                       // L, u, sa, sb
    let settling = r < settle;                          // the first frame held: its targets as they are
    var fb = 0u;
    var w = 0.0lf;
    if (!settling) {
        fb = (r - settle) / sub;
        w = hf(NCF + (r - settle) % sub);
    }
    let pb = U[O_FR] + PF * n * fb;
    let pa = U[O_FR] + PF * n * select(fb - 1u, 0u, fb == 0u);    // the frame before (the first's: itself)
    for (var i = lid; i < n; i += WG) {                 // the held and carried points go where they are put
        if (FREE[i] != 0u) { continue; }
        var t = fv(pb + PF * i);
        if (!settling) {
            let ta = fv(pa + PF * i);
            t = ta + (t - ta) * w;
        }
        MV[i] = t - X[i];
        X[i] = t;
    }
    workgroupBarrier();
    let decay = hf(C_DECAY);
    let g = hf(C_GDT2);
    for (var k = lid; k < nf; k += WG) {                // verlet prediction, the motion relative to the run's ends dying
        let i = ix[ixo + 3u * n + k];
        let u = cf[co + n + i];
        let rf = MV[ix[ixo + i]] * (1.0 - u) + MV[ix[ixo + n + i]] * u;
        let x = X[i];
        let v = rf + (x - XP[i] - rf) * decay;
        var p = x + v;
        p.z = p.z + g;
        XP[i] = x;
        X[i] = p;
        let ob = pb + PF * i;                           // her skin under it now, and the way out of her
        let oa = pa + PF * i;
        var has = frm[ob + 9u] != 0.0;
        if (settling) {
            UN[k] = fv(ob + 3u);
            UP[k] = fv(ob + 6u);
        } else {
            has = has && frm[oa + 9u] != 0.0;
            let ua = fv(oa + 3u);
            UN[k] = ua + (fv(ob + 3u) - ua) * w;
            let va = fv(oa + 6u);
            UP[k] = unit(va + (fv(ob + 6u) - va) * w);
        }
        HAS[k] = select(0u, 1u, has);
    }
    workgroupBarrier();
    let bend = hf(C_BEND);
    for (var k = lid; k < nf; k += WG) {                // a weak pull toward the neighbours' midpoint (from where all were)
        let i = ix[ixo + 3u * n + k];
        let x = X[i];
        MV[i] = x + bend * (0.5 * (X[i - 1u] + X[i + 1u]) - x);
    }
    workgroupBarrier();
    for (var k = lid; k < nf; k += WG) {
        let i = ix[ixo + 3u * n + k];
        X[i] = MV[i];
    }
    workgroupBarrier();
    let iters = workgroupUniformLoad(&u_iters);
    let standoff = hf(C_STANDOFF);
    for (var it = 0u; it < iters; it++) {
        pairs(lid, 0u);
        workgroupBarrier();
        pairs(lid, 1u);
        workgroupBarrier();
        for (var k = lid; k < nf; k += WG) {            // the band's length to either end of its run, then her surface
            let i = ix[ixo + 3u * n + k];
            var p = tether(X[i], X[ix[ixo + i]], cf[co + 2u * n + i]);
            p = tether(p, X[ix[ixo + n + i]], cf[co + 3u * n + i]);
            if (HAS[k] != 0u) {
                let up = UP[k];
                let short = standoff - dot(p - UN[k], up);
                if (short > 0.0) { p = p + up * short; }
            }
            X[i] = p;
        }
        workgroupBarrier();
    }
}

fn record(lid: u32, f: u32) {
    let n = U[H_N];
    for (var i = lid; i < n; i += WG) {
        let o = U[O_OUT] + 3u * (f * n + i);
        let p = X[i];
        outb[o] = p.x;
        outb[o + 1u] = p.y;
        outb[o + 2u] = p.z;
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
    let so = U[O_ST];
    for (var i = lid; i < n; i += WG) {
        X[i] = vec3<f64>(st[so + 3u * i], st[so + 3u * i + 1u], st[so + 3u * i + 2u]);
        let o = so + 3u * (n + i);
        XP[i] = vec3<f64>(st[o], st[o + 1u], st[o + 2u]);
        FREE[i] = ix[U[O_IX] + 2u * n + i];
    }
    workgroupBarrier();
    let settle = U[H_SETTLE];
    let sub = U[H_SUB];
    let r1 = min(span.y, nrows);
    for (var r = span.x; r < r1; r++) {
        step(lid, r);
        if (r >= settle && (r - settle) % sub == sub - 1u) {
            record(lid, (r - settle) / sub);
        }
    }
    workgroupBarrier();
    for (var i = lid; i < n; i += WG) {
        let x = X[i];
        st[so + 3u * i] = x.x;
        st[so + 3u * i + 1u] = x.y;
        st[so + 3u * i + 2u] = x.z;
        let o = so + 3u * (n + i);
        let xp = XP[i];
        st[o] = xp.x;
        st[o + 1u] = xp.y;
        st[o + 2u] = xp.z;
    }
}
