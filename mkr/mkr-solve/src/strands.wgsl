// The strands solver (mkmmd/solvers/strands.py, the numba engine's _nb_advance) on the GPU in 32-bit floats: one
// workgroup per solve, every row of its program (a substep, a record, or both) in order, the dispatch covering the rows
// [span.x, span.y) of every solve. The functions below are the numba kernels of the same names, one thread per chain for
// the passes along a strand (Gauss-Seidel root to tip: the shape passes, relax, project, the velocities), one per bone
// for the collision pushes and the records, one per tie of a colour class for the lateral and shear ties (no particle
// twice in a class: the class at once is the class in order).
//
// Positions are relative to a per-frame origin (the first chain's anchor source on the frame of the row being worked:
// a solve may stand hundreds of metres from the world's origin, where a float's step is tens of micrometres): sources
// come as hi + lo float pairs, the state moves along when a row's frame differs from the state's. Records keep the
// origin frame they were written in (outu at O_ORG) for the host to add back in doubles.
//
// Memory: the state of a chain's bones lives in `st` and is only touched by the chain's thread; what threads share
// within a substep (the particles under constraint, their pushes, the roots, the shapes' world geometry of the row)
// lives in workgroup memory. A segment's candidates are gathered once a row with MARGIN to spare and narrowed every
// iteration by the gather's own test, so each iteration's list is the full gather's.

const WG: u32 = 256u;
const MAXB: u32 = 256u;            // bones of a solve (one thread each)
const MAXC: u32 = 128u;            // chains
const MAXK: u32 = 512u;            // shapes (their geometry of the row in workgroup memory)
const MARGIN: f32 = 0.02;          // metres a segment's middle and half length may move before it gathers again
const SLACK: f32 = 1e-5;           // metres a bound must clear by to skip a shape (rounding of bound and distance)
const MAXL: u32 = 256u;            // lateral links
const HW: u32 = 64u;               // header words per solve

const SMOOTH: f32 = 0.01;
const ITERS: u32 = 4u;
const PUSH_SPEED: f32 = 0.25;
const MAX_SPEED: f32 = 2.5;
const TARGET_SPEED: f32 = 6.0;
const PUSH_CAP: f32 = 0.03;
const LEVER_CAP: f32 = 1.5;
const CONTACT_EPS: f32 = 1e-7;
const BIG: f32 = 3.0e38;

// header words (lib.rs: Hdr)
const H_NB: u32 = 0u;
const H_NC: u32 = 1u;
const H_NK: u32 = 2u;
const H_NL: u32 = 3u;
const H_NSA: u32 = 4u;
const H_NHA: u32 = 5u;
const H_NROWS: u32 = 6u;
const H_NWORDS: u32 = 7u;
const H_F: u32 = 8u;
const H_NSRC: u32 = 9u;
const H_OSRC: u32 = 10u;
const H_FLAGS: u32 = 11u;
const H_NLR: u32 = 12u;
const H_NSR: u32 = 13u;
const H_NHR: u32 = 14u;
const H_NMODES: u32 = 15u;
const O_BONE: u32 = 16u;
const O_CHAIN: u32 = 17u;
const O_SHAPE: u32 = 18u;
const O_SRCB: u32 = 19u;
const O_ROW: u32 = 20u;
const O_WIND: u32 = 21u;
const O_LINK: u32 = 22u;
const O_SA: u32 = 23u;
const O_HA: u32 = 24u;
const O_MODES: u32 = 25u;
const O_IBONE: u32 = 26u;
const O_EN: u32 = 27u;
const O_ICHAIN: u32 = 28u;
const O_ISHAPE: u32 = 29u;
const O_ILINK: u32 = 30u;
const O_LEN: u32 = 31u;
const O_ISA: u32 = 32u;
const O_IHA: u32 = 33u;
const O_RUNS: u32 = 34u;
const O_INC: u32 = 35u;
const O_SB: u32 = 36u;
const O_SC: u32 = 37u;
const O_SG: u32 = 38u;
const O_SCR: u32 = 39u;
const O_CAND: u32 = 40u;
const O_OUT: u32 = 41u;
const O_WHO: u32 = 42u;
const O_ORG: u32 = 43u;
const H_SWEEPS: u32 = 45u;
const H_DT: u32 = 48u;
const H_FTL: u32 = 49u;
const H_TPUSH: u32 = 50u;
const H_CUT: u32 = 51u;
const H_FLOOR_HI: u32 = 52u;
const H_FLOOR_LO: u32 = 53u;
const H_SAMP: u32 = 54u;           // three samples along a segment
const H_V0: u32 = 57u;             // the start velocity (the carrier's on the first frame)

const F_WIND: u32 = 1u;
const F_TURB: u32 = 2u;
const F_FLOOR: u32 = 4u;
const F_CARRIES: u32 = 8u;
const F_BENDS: u32 = 16u;

const R_STEP: u32 = 1u;
const R_SETTLE: u32 = 2u;
const R_REC: u32 = 4u;
const R_START: u32 = 8u;

// state vec4s per bone (st at O_SB + 10 j) and per chain (st at O_SC + 4 c)
const S_X: u32 = 0u;
const S_V: u32 = 1u;
const S_TGTP: u32 = 2u;
const S_TGT: u32 = 3u;
const S_D: u32 = 4u;               // three columns
const S_UB: u32 = 7u;
const S_BEF: u32 = 8u;
const S_CORR: u32 = 9u;

@group(0) @binding(0) var<storage, read> hdr: array<u32>;
@group(0) @binding(1) var<storage, read> rows: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> cf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> ci: array<u32>;
@group(0) @binding(4) var<storage, read> srcb: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> windb: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> st: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> stu: array<u32>;
@group(0) @binding(8) var<storage, read_write> cand: array<u32>;
@group(0) @binding(9) var<storage, read_write> outv: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read_write> outu: array<u32>;
@group(0) @binding(11) var<uniform> span: vec4<u32>;   // rows [x, y); z: phases left out (MKR_SOLVE_SKIP, timing only)

var<workgroup> U: array<u32, 72>;                  // the solve's header (HW words) and the row
var<workgroup> P: array<vec4<f32>, MAXB>;          // particles under constraint
var<workgroup> PUSHED: array<vec4<f32>, MAXB>;     // pushes so far this substep; w: touching
var<workgroup> PUSH: array<vec4<f32>, MAXB>;       // this iteration's push; w: touching
var<workgroup> H0: array<vec4<f32>, MAXC>;         // chain roots on this row
var<workgroup> LP: array<vec4<f32>, MAXL>;         // link pushes (w: touching); in records (depth, who)
var<workgroup> SG: array<vec4<f32>, 2048>;         // per shape (MAXK): (centre | end a, bounding radius), (end b | axis
                                                   // x, R | half x | R), (axis y, half y | hh), (axis z, half z)
var<workgroup> SKR: array<vec2<f32>, MAXK>;        // per shape: kind, rounding
var<workgroup> BC0: array<vec4<f32>, MAXB>;        // per bone: rest direction on the parent, length
var<workgroup> u_flags: u32;
var<workgroup> u_korg: u32;
var<workgroup> u_rows: u32;                        // rows, links, link / shear / head colour classes: main loads
                                                   // them uniformly (their loops and branches hold barriers)
var<workgroup> u_nl: u32;
var<workgroup> u_nlr: u32;
var<workgroup> u_nsr: u32;
var<workgroup> u_nhr: u32;

var<private> H0c: vec3<f32>;                       // a chain thread's root and anchor frame on this row
var<private> Dac: mat3x3<f32>;
var<private> FZ: f32;                              // the floor's height relative to this row's origin

fn hf(i: u32) -> f32 {
    return bitcast<f32>(U[i]);
}

fn flag(f: u32) -> bool {
    return (U[H_FLAGS] & f) != 0u;
}

// ---------------------------------------------------------------- rotations
fn quat_mat(q: vec4<f32>) -> mat3x3<f32> {         // q = (w, x, y, z), unit: geom.quat_to_mat
    let w = q.x;
    let x = q.y;
    let y = q.z;
    let z = q.w;
    return mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)),
        vec3<f32>(2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w)),
        vec3<f32>(2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)));
}

fn mat_quat(m: mat3x3<f32>) -> vec4<f32> {         // geom.mat_to_quat (Shepperd), m[col][row]
    let r00 = m[0].x;
    let r11 = m[1].y;
    let r22 = m[2].z;
    let r01 = m[1].x;
    let r10 = m[0].y;
    let r02 = m[2].x;
    let r20 = m[0].z;
    let r12 = m[2].y;
    let r21 = m[1].z;
    let tr = r00 + r11 + r22;
    var which = 0u;
    var best = tr;
    if (r00 > best) { which = 1u; best = r00; }
    if (r11 > best) { which = 2u; best = r11; }
    if (r22 > best) { which = 3u; }
    var q: vec4<f32>;
    if (which == 0u) {
        let s = 2.0 * sqrt(max(1.0 + tr, 1e-12));
        q = vec4<f32>(0.25 * s, (r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s);
    } else if (which == 1u) {
        let s = 2.0 * sqrt(max(1.0 + r00 - r11 - r22, 1e-12));
        q = vec4<f32>((r21 - r12) / s, 0.25 * s, (r01 + r10) / s, (r02 + r20) / s);
    } else if (which == 2u) {
        let s = 2.0 * sqrt(max(1.0 - r00 + r11 - r22, 1e-12));
        q = vec4<f32>((r02 - r20) / s, (r01 + r10) / s, 0.25 * s, (r12 + r21) / s);
    } else {
        let s = 2.0 * sqrt(max(1.0 - r00 - r11 + r22, 1e-12));
        q = vec4<f32>((r10 - r01) / s, (r02 + r20) / s, (r12 + r21) / s, 0.25 * s);
    }
    return q / length(q);
}

fn skew(v: vec3<f32>) -> mat3x3<f32> {             // K @ x = v x x
    return mat3x3<f32>(vec3<f32>(0.0, v.z, -v.y), vec3<f32>(-v.z, 0.0, v.x), vec3<f32>(v.y, -v.x, 0.0));
}

fn eye() -> mat3x3<f32> {
    return mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
}

// _nb_min_rot_mul without the product: the least turn taking unit a to the direction bb
fn min_rot(a: vec3<f32>, bb: vec3<f32>) -> mat3x3<f32> {
    let b = bb / max(length(bb), 1e-12);
    let v = cross(a, b);
    let c = dot(a, b);
    if (c < -0.99999) {                            // opposite: half turn about any axis perpendicular to a
        var e = vec3<f32>(1.0, 0.0, 0.0);
        if (abs(a.x) >= 0.9) { e = vec3<f32>(0.0, 1.0, 0.0); }
        let k = normalize(cross(a, e));
        return mat3x3<f32>(2.0 * k * k.x - vec3<f32>(1.0, 0.0, 0.0), 2.0 * k * k.y - vec3<f32>(0.0, 1.0, 0.0),
                           2.0 * k * k.z - vec3<f32>(0.0, 0.0, 1.0));
    }
    let K = skew(v);
    let s = 1.0 / max(1.0 + c, 1e-9);
    return (eye() + K) + (K * K) * s;
}

// _nb_turn_share: R turned by the share s of its angle about the same axis
fn turn_share(R: mat3x3<f32>, s: f32) -> mat3x3<f32> {
    let v = 0.5 * vec3<f32>(R[1].z - R[2].y, R[2].x - R[0].z, R[0].y - R[1].x);
    let sn = length(v);
    let a = s * atan2(sn, 0.5 * (R[0].x + R[1].y + R[2].z - 1.0));
    let K = skew(v / max(sn, 1e-30));
    return eye() + sin(a) * K + (1.0 - cos(a)) * (K * K);
}

// ---------------------------------------------------------------- kinematics of a row
struct Frame {
    R: mat3x3<f32>,
    p: vec3<f32>,
}

fn src_index(k: u32, s: u32) -> u32 {
    return U[O_SRCB] + (k * U[H_NSRC] + s) * 3u;
}

// source s's position on frame k relative to the origin of frame ko
fn rel_pos(k: u32, s: u32, ko: u32) -> vec3<f32> {
    let i = src_index(k, s);
    let o = src_index(ko, U[H_OSRC]);
    return (srcb[i].xyz - srcb[o].xyz) + (srcb[i + 1u].xyz - srcb[o + 1u].xyz);
}

// the origin of frame ka less the origin of frame kb
fn origin_delta(ka: u32, kb: u32) -> vec3<f32> {
    let a = src_index(ka, U[H_OSRC]);
    let b = src_index(kb, U[H_OSRC]);
    return (srcb[a].xyz - srcb[b].xyz) + (srcb[a + 1u].xyz - srcb[b + 1u].xyz);
}

// _Model.block for one source: its frame at frame k + w (rotations nlerped, positions lerped), origin frame k
fn src_at(s: u32, k: u32, w: f32) -> Frame {
    let k1 = min(k + 1u, U[H_F] - 1u);
    var q = srcb[src_index(k, s) + 2u] * (1.0 - w) + srcb[src_index(k1, s) + 2u] * w;
    q = q / length(q);
    let p = rel_pos(k, s, k) * (1.0 - w) + rel_pos(k1, s, k) * w;
    return Frame(quat_mat(q), p);
}

fn kinematics(k: u32, tau: f32, ko: u32, lid: u32) {
    let nk = U[H_NK];
    for (var s = lid; s < nk; s += WG) {            // the shapes' world geometry
        let kind = ci[U[O_ISHAPE] + 2u * s];
        let fr = src_at(ci[U[O_ISHAPE] + 2u * s + 1u], k, tau);
        let b = U[O_SHAPE] + 6u * s;
        let sk = cf[b];
        let ex = cf[b + 1u];
        SG[4u * s] = vec4<f32>(fr.p + fr.R * cf[b + 2u].xyz, ex.y);
        if (kind == 0u) {
            SG[4u * s + 1u] = vec4<f32>(0.0, 0.0, 0.0, sk.x);
        } else if (kind == 1u) {
            SG[4u * s + 1u] = vec4<f32>(fr.p + fr.R * cf[b + 3u].xyz, sk.x);
        } else if (kind == 2u) {
            SG[4u * s + 1u] = vec4<f32>(fr.R * cf[b + 3u].xyz, sk.y);
            SG[4u * s + 2u] = vec4<f32>(fr.R * cf[b + 4u].xyz, sk.z);
            SG[4u * s + 3u] = vec4<f32>(fr.R * cf[b + 5u].xyz, sk.w);
        } else {
            SG[4u * s + 1u] = vec4<f32>(fr.R * cf[b + 3u].xyz, sk.x);
            SG[4u * s + 2u] = vec4<f32>(fr.R * cf[b + 4u].xyz, sk.y);
            SG[4u * s + 3u] = vec4<f32>(fr.R * cf[b + 5u].xyz, 0.0);
        }
        SKR[s] = vec2<f32>(f32(kind), ex.x);
    }
    let o = src_index(k, U[H_OSRC]);
    FZ = (hf(H_FLOOR_HI) - srcb[o].z) + (hf(H_FLOOR_LO) - srcb[o + 1u].z);
    if (lid < U[H_NC]) {                            // the chain's root and anchor frame
        let c = lid;
        let fr = src_at(ci[U[O_ICHAIN] + 4u * c + 2u], k, tau);
        let cc = U[O_CHAIN] + 4u * c;
        H0c = fr.p + fr.R * cf[cc].xyz;
        Dac = fr.R * mat3x3<f32>(cf[cc + 1u].xyz, cf[cc + 2u].xyz, cf[cc + 3u].xyz);
        H0[c] = vec4<f32>(H0c, 0.0);
        if (k != ko) {                              // the state moves to this row's origin
            let d = origin_delta(ko, k);
            let j0 = ci[U[O_ICHAIN] + 4u * c];
            let n = ci[U[O_ICHAIN] + 4u * c + 1u];
            for (var jj = 0u; jj < n; jj++) {
                let sb = U[O_SB] + 10u * (j0 + jj);
                let x = st[sb + S_X].xyz + d;
                st[sb + S_X] = vec4<f32>(x, 0.0);
                st[sb + S_TGTP] = vec4<f32>(st[sb + S_TGTP].xyz + d, 0.0);
                P[j0 + jj] = vec4<f32>(x, 0.0);             // P holds the particles between rows
            }
            let sc = U[O_SC] + 4u * c;
            st[sc] = vec4<f32>(st[sc].xyz + d, 0.0);
        }
    }
}

// ---------------------------------------------------------------- shapes against points
fn bit(base: u32, k: u32) -> bool {
    return (ci[base + (k >> 5u)] & (1u << (k & 31u))) != 0u;
}

// a shape's world geometry on this row, read once for every point tested against it
struct Shp {
    g0: vec4<f32>,
    g1: vec4<f32>,
    g2: vec4<f32>,
    g3: vec4<f32>,
    kind: u32,
    rnd: f32,
}

fn shape(k: u32) -> Shp {
    let kr = SKR[k];
    let kind = u32(kr.x);
    var s = Shp(SG[4u * k], SG[4u * k + 1u], vec4<f32>(0.0), vec4<f32>(0.0), kind, kr.y);
    if (kind >= 2u) {
        s.g2 = SG[4u * k + 2u];
        s.g3 = SG[4u * k + 3u];
    }
    return s;
}

// _nb_dist: (signed distance, push direction) of a particle at x of radius r to shape k
fn sdist(k: u32, x: vec3<f32>, r: f32) -> vec4<f32> {
    return sd(shape(k), x, r);
}

fn sd(s: Shp, x: vec3<f32>, r: f32) -> vec4<f32> {
    let kind = s.kind;
    let g0 = s.g0;
    let g1 = s.g1;
    if (kind == 0u) {
        let d = x - g0.xyz;
        let dist = length(d);
        return vec4<f32>(-(g1.w + r - dist), d / max(dist, 1e-9));
    }
    if (kind == 1u) {
        let a = g0.xyz;
        let ab = g1.xyz - a;
        let t = min(max(dot(x - a, ab) / max(dot(ab, ab), 1e-12), 0.0), 1.0);
        let d = x - (a + t * ab);
        let dist = length(d);
        return vec4<f32>(-(g1.w + r - dist), d / max(dist, 1e-9));
    }
    let g2 = s.g2;
    let g3 = s.g3;
    let d = x - g0.xyz;
    let c0 = g1.xyz;
    let c1 = g2.xyz;
    let c2 = g3.xyz;
    let l = vec3<f32>(dot(c0, d), dot(c1, d), dot(c2, d));       // the point in the shape's axes
    let rnd = s.rnd;
    let clear = r + rnd;
    var pen: f32;
    var n: vec3<f32>;
    if (kind == 2u) {                                            // box with rounded edges
        let h = max(vec3<f32>(g1.w, g2.w, g3.w) - vec3<f32>(rnd), vec3<f32>(1e-6));
        let e = l - min(max(l, -h), h);
        let dist = length(e);
        if (dist > 1e-9) {
            pen = clear - dist;
            n = e / max(dist, 1e-9);
        } else {                                                 // inside: leave by the nearest face
            let gp = h - abs(l);
            var ax = 0u;
            var gm = gp.x;
            var lv = l.x;
            if (gp.y < gm) { ax = 1u; gm = gp.y; lv = l.y; }
            if (gp.z < gm) { ax = 2u; gm = gp.z; lv = l.z; }
            var sg = 1.0;
            if (lv < 0.0) { sg = -1.0; }
            pen = gm + clear;
            n = vec3<f32>(select(0.0, sg, ax == 0u), select(0.0, sg, ax == 1u), select(0.0, sg, ax == 2u));
        }
    } else {                                                     // cylinder (axis z) with rounded rims
        let rc = max(g1.w - rnd, 1e-6);
        let hh = max(g2.w - rnd, 1e-6);
        let rad = sqrt(l.x * l.x + l.y * l.y);
        let den = max(rad, 1e-9);
        let rx = l.x / den;
        let ry = l.y / den;
        let qr = min(rad, rc);
        let e = vec3<f32>(l.x - rx * qr, l.y - ry * qr, l.z - min(max(l.z, -hh), hh));
        let dist = length(e);
        if (dist > 1e-9) {
            pen = clear - dist;
            n = e / max(dist, 1e-9);
        } else {
            let side = rc - rad;
            let top = hh - abs(l.z);
            pen = min(side, top) + clear;
            if (side < top) {
                n = vec3<f32>(rx, ry, 0.0);
            } else {
                n = vec3<f32>(0.0, 0.0, select(-1.0, 1.0, l.z >= 0.0));
            }
        }
    }
    return vec4<f32>(-pen, c0 * n.x + c1 * n.y + c2 * n.z);
}

// _nb_gather: enabled shapes (mask at mb) whose bounding sphere comes within `cut` of the segment h -> p (radius r) go
// to cand[cb..]; returns (how many, how many within tnear)
fn gather(h: vec3<f32>, p: vec3<f32>, r: f32, mb: u32, cb: u32, cut: f32, tnear: f32) -> vec2<u32> {
    let m = 0.5 * (h + p);
    let hl = 0.5 * length(p - h);
    var n = 0u;
    var near = 0u;
    let nw = U[H_NWORDS];
    let nk = U[H_NK];
    for (var w = 0u; w < nw; w++) {
        var bits = ci[mb + w];
        while (bits != 0u) {
            let b = firstTrailingBit(bits);
            bits &= bits - 1u;
            let k = 32u * w + b;
            if (k >= nk) { break; }
            let lb = bound(k, m, hl, r);
            if (lb <= cut) {
                cand[cb + n] = k;
                n += 1u;
                if (lb <= tnear) { near += 1u; }
            }
        }
    }
    return vec2<u32>(n, near);
}

// a segment's lower bound on its distance to shape k (_nb_gather's test): its middle m and half length hl, radius r
fn bound(k: u32, m: vec3<f32>, hl: f32, r: f32) -> f32 {
    let g0 = SG[4u * k];
    var c = g0.xyz;
    if (SKR[k].x == 1.0) { c = 0.5 * (g0.xyz + SG[4u * k + 1u].xyz); }   // a capsule's middle
    return length(m - c) - g0.w - hl - r;
}

// a segment's wide candidate list on this iteration (bone or link thread): kept from an earlier gather (cut + MARGIN)
// while the segment's middle and half length stay within the margin of that gather's, else gathered again (w: that
// gather's middle and half length, wn: how many it took, 0xffffffff: gather now). Every shape the full gather would
// take (cut) is on it, in shape order: tested against `cut` again where it is used, it gives the same candidates.
fn wide(h: vec3<f32>, p: vec3<f32>, r: f32, mb: u32, wb: u32, w: ptr<function, vec4<f32>>,
        wn: ptr<function, u32>) -> u32 {
    let m = 0.5 * (h + p);
    let hl = 0.5 * length(p - h);
    if (*wn == 0xffffffffu || length(m - (*w).xyz) + abs(hl - (*w).w) > MARGIN - 1e-4) {
        *wn = gather(h, p, r, mb, wb, hf(H_CUT) + MARGIN, -1.0).x;
        *w = vec4<f32>(m, hl);
    }
    return *wn;
}

// how many shapes of the list cand[lb..lb+ln] come within tnear of the segment (_nb_gather's `near`)
fn near_count(h: vec3<f32>, p: vec3<f32>, r: f32, lb: u32, ln: u32, tnear: f32) -> u32 {
    let m = 0.5 * (h + p);
    let hl = 0.5 * length(p - h);
    var near = 0u;
    for (var i = 0u; i < ln; i++) {
        if (bound(cand[lb + i], m, hl, r) <= tnear) { near += 1u; }
    }
    return near;
}

fn floor_s(x: vec3<f32>, r: f32) -> f32 {
    return -(FZ + r - x.z);
}

// _nb_push: the collision push of a segment h -> p (the sample pushed hardest, by the soft union of its candidates and
// the floor); w: touching. The candidates are the shapes of cand[lb..lb+ln] within `cut`, in list order; the three
// samples are worked side by side (each shape read once a pass), each in numba's order. A shape's bound is a lower
// bound of every sample's distance to it: one bound more than SLACK past every sample's nearest cannot be any sample's
// nearest, and one bound 36 SMOOTH + SLACK past them adds nothing to any sum (numba skips it there): neither is read.
fn soft_push(h: vec3<f32>, p: vec3<f32>, r: f32, lb: u32, ln: u32, cut: f32) -> vec4<f32> {
    let fl = flag(F_FLOOR);
    let m = 0.5 * (h + p);
    let hl = 0.5 * length(p - h);
    let f = vec3<f32>(hf(H_SAMP), hf(H_SAMP + 1u), hf(H_SAMP + 2u));
    let x0 = h + f.x * (p - h);
    let x1 = h + f.y * (p - h);
    let x2 = h + f.z * (p - h);
    var smin = vec3<f32>(BIG);
    if (fl) { smin = vec3<f32>(floor_s(x0, r), floor_s(x1, r), floor_s(x2, r)); }
    var nc = 0u;
    var kn = 0u;
    if (ln > 0u) { kn = cand[lb]; }
    for (var i = 0u; i < ln; i++) {
        let k = kn;
        if (i + 1u < ln) { kn = cand[lb + i + 1u]; }
        let lbk = bound(k, m, hl, r);
        if (lbk > cut) { continue; }
        nc += 1u;
        if (lbk > max(smin.x, max(smin.y, smin.z)) + SLACK) { continue; }
        let s = shape(k);
        smin = min(smin, vec3<f32>(sd(s, x0, r).x, sd(s, x1, r).x, sd(s, x2, r).x));
    }
    let far = max(smin.x, max(smin.y, smin.z)) + 36.0 * SMOOTH + SLACK;
    var best = -1.0;
    var bv = vec3<f32>(0.0);
    if (nc > 0u || fl) {
        var se = vec3<f32>(0.0);
        var n0 = vec3<f32>(0.0);
        var n1 = vec3<f32>(0.0);
        var n2 = vec3<f32>(0.0);
        if (ln > 0u) { kn = cand[lb]; }
        for (var i = 0u; i < ln; i++) {
            let k = kn;
            if (i + 1u < ln) { kn = cand[lb + i + 1u]; }
            let lbk = bound(k, m, hl, r);
            if (lbk > cut || lbk > far) { continue; }
            let s = shape(k);
            let d0 = sd(s, x0, r);
            let d1 = sd(s, x1, r);
            let d2 = sd(s, x2, r);
            let dd = vec3<f32>(d0.x, d1.x, d2.x) - smin;
            if (dd.x < 36.0 * SMOOTH) {                          // e^-36 vanishes next to the nearest shape's 1
                let e = exp(-dd.x / SMOOTH);
                se.x += e;
                n0 += e * d0.yzw;
            }
            if (dd.y < 36.0 * SMOOTH) {
                let e = exp(-dd.y / SMOOTH);
                se.y += e;
                n1 += e * d1.yzw;
            }
            if (dd.z < 36.0 * SMOOTH) {
                let e = exp(-dd.z / SMOOTH);
                se.z += e;
                n2 += e * d2.yzw;
            }
        }
        if (fl) {
            let dd = vec3<f32>(floor_s(x0, r), floor_s(x1, r), floor_s(x2, r)) - smin;
            let up = vec3<f32>(0.0, 0.0, 1.0);
            if (dd.x < 36.0 * SMOOTH) { let e = exp(-dd.x / SMOOTH); se.x += e; n0 += e * up; }
            if (dd.y < 36.0 * SMOOTH) { let e = exp(-dd.y / SMOOTH); se.y += e; n1 += e * up; }
            if (dd.z < 36.0 * SMOOTH) { let e = exp(-dd.z / SMOOTH); se.z += e; n2 += e * up; }
        }
        let soft = smin - SMOOTH * log(se);
        let lev = max(-soft, vec3<f32>(0.0)) * min(1.0 / f, vec3<f32>(LEVER_CAP));
        let v0 = n0 / max(length(n0), 1e-12) * lev.x;
        let v1 = n1 / max(length(n1), 1e-12) * lev.y;
        let v2 = n2 / max(length(n2), 1e-12) * lev.z;
        best = length(v0);
        bv = v0;
        if (length(v1) > best) { best = length(v1); bv = v1; }
        if (length(v2) > best) { best = length(v2); bv = v2; }
    } else {
        best = 0.0;
    }
    let sc = min(best, PUSH_CAP) / max(best, 1e-12);
    return vec4<f32>(bv * sc, select(0.0, 1.0, best > CONTACT_EPS));
}

// _nb_measure: deepest penetration of a segment's points (-BIG: no shape near) and its shape (the floor is nk), over
// the candidates cand[cb..cb+nc], the three samples side by side
fn measure(h: vec3<f32>, p: vec3<f32>, r: f32, cb: u32, nc: u32) -> vec2<f32> {
    let fl = flag(F_FLOOR);
    let f = vec3<f32>(hf(H_SAMP), hf(H_SAMP + 1u), hf(H_SAMP + 2u));
    let x0 = h + f.x * (p - h);
    let x1 = h + f.y * (p - h);
    let x2 = h + f.z * (p - h);
    var smin = vec3<f32>(BIG);
    var imin = vec3<u32>(0xffffffffu);
    var cap = vec3<f32>(BIG);                       // the floor's distances: no shape beyond them is the deepest
    if (fl) { cap = vec3<f32>(floor_s(x0, r), floor_s(x1, r), floor_s(x2, r)); }
    let m = 0.5 * (h + p);
    let hl = 0.5 * length(p - h);
    for (var i = 0u; i < nc; i++) {
        let k = cand[cb + i];
        let top = min(smin, cap);
        if (bound(k, m, hl, r) > max(top.x, max(top.y, top.z)) + SLACK) { continue; }   // nobody's nearest (soft_push)
        let s = shape(k);
        let d = vec3<f32>(sd(s, x0, r).x, sd(s, x1, r).x, sd(s, x2, r).x);
        if (d.x < smin.x) { smin.x = d.x; imin.x = k; }
        if (d.y < smin.y) { smin.y = d.y; imin.y = k; }
        if (d.z < smin.z) { smin.z = d.z; imin.z = k; }
    }
    if (fl) {
        let d = vec3<f32>(floor_s(x0, r), floor_s(x1, r), floor_s(x2, r));
        if (d.x < smin.x) { smin.x = d.x; imin.x = U[H_NK]; }
        if (d.y < smin.y) { smin.y = d.y; imin.y = U[H_NK]; }
        if (d.z < smin.z) { smin.z = d.z; imin.z = U[H_NK]; }
    }
    var best = -BIG;
    var who = 0xffffffffu;
    if (nc > 0u || fl) {
        if (-smin.x > best) { best = -smin.x; who = imin.x; }
        if (-smin.y > best) { best = -smin.y; who = imin.y; }
        if (-smin.z > best) { best = -smin.z; who = imin.z; }
    }
    return vec2<f32>(best, bitcast<f32>(who));
}

// ---------------------------------------------------------------- along a chain (one thread a chain)
fn bone_c(j: u32, i: u32) -> vec4<f32> {           // per bone: (d0, L), (alpha, rr, wgain, stick), (sdec, decay, heavy, bcos)
    if (i == 0u) { return BC0[j]; }                 // the first, read at every step along a chain: workgroup memory
    return cf[U[O_BONE] + 3u * j + i];
}

fn sb(j: u32) -> u32 {
    return U[O_SB] + 10u * j;
}

fn getD(j: u32) -> mat3x3<f32> {
    let b = sb(j) + S_D;
    return mat3x3<f32>(st[b].xyz, st[b + 1u].xyz, st[b + 2u].xyz);
}

fn setD(j: u32, m: mat3x3<f32>) {
    let b = sb(j) + S_D;
    st[b] = vec4<f32>(m[0], 0.0);
    st[b + 1u] = vec4<f32>(m[1], 0.0);
    st[b + 2u] = vec4<f32>(m[2], 0.0);
}

// _nb_shape_pass: root to tip, each segment's rest-shape target, optionally pulled toward it or turned back within
// bend_max of it (the rest of the strand goes along), and the bone frames
fn shape_pass(j0: u32, n: u32, pull: bool, bend: bool) {
    var sh = vec3<f32>(0.0);
    var hd = H0c;
    var Dp = Dac;
    for (var jj = 0u; jj < n; jj++) {
        let j = j0 + jj;
        if (jj > 0u && bend) { P[j] = vec4<f32>(P[j].xyz + sh, 0.0); }   // hd: the particle before (set below)
        let c0 = bone_c(j, 0u);
        let a = c0.xyz;
        let t = Dp * a;
        let tg = hd + c0.w * t;
        st[sb(j) + S_TGT] = vec4<f32>(tg, 0.0);
        var pj = P[j].xyz;
        if (pull) { pj += bone_c(j, 1u).x * (tg - pj); }
        let dv = pj - hd;
        let nn = max(length(dv), 1e-12);
        var u = dv / nn;
        if (bend) {
            let cm = bone_c(j, 2u).w;
            let c = dot(u, t);
            if (cm > -1.0 && c < cm) {                           // outside the cone: turn it back onto its rim
                var w = u - c * t;
                var wn = length(w);
                if (wn < 1e-9) {                                 // turned right round: bend toward any side
                    if (abs(t.z) < 0.9) { w = vec3<f32>(t.y, -t.x, 0.0); } else { w = vec3<f32>(0.0, t.z, -t.y); }
                    wn = length(w);
                }
                let f = sqrt(1.0 - cm * cm) / wn;
                u = cm * t + f * w;
                let nw = hd + u * nn;
                sh += nw - pj;
                pj = nw;
            }
        }
        P[j] = vec4<f32>(pj, 0.0);
        hd = pj;
        let D = Dp * min_rot(a, transpose(Dp) * u);
        setD(j, D);
        Dp = D;
    }
}

// _nb_air: the air's velocity at x on wind row wr
fn air(x: vec3<f32>, wr: u32) -> vec3<f32> {
    let b = U[O_WIND] + 6u * wr;
    var u = windb[b].xyz;
    if (flag(F_TURB)) {
        let nm = U[H_NMODES];
        let om = U[O_MODES];
        for (var m = 0u; m < nm; m++) {
            let a = dot(cf[om + 2u * m].xyz, x) + windb[b + 2u + m / 4u][m % 4u];
            u += cf[om + 2u * m + 1u].xyz * cos(a);
        }
    }
    return u;
}

fn chain_of(c: u32) -> vec2<u32> {                 // (first bone, bones)
    return vec2<u32>(ci[U[O_ICHAIN] + 4u * c], ci[U[O_ICHAIN] + 4u * c + 1u]);
}

// the targets before any carry; _nb_carry; the carried particles into P for the air (pre_air)
fn chain_carry(c: u32) {
    let ch = chain_of(c);
    let j0 = ch.x;
    let n = ch.y;
    for (var jj = 0u; jj < n; jj++) {
        st[sb(j0 + jj) + S_BEF] = st[sb(j0 + jj) + S_TGTP];
    }
    let carry = cf[U[O_CHAIN] + 4u * c].w;
    if (flag(F_CARRIES) && carry > 0.0) {
        let sc = U[O_SC] + 4u * c;
        let hp = st[sc].xyz;
        let Dap = mat3x3<f32>(st[sc + 1u].xyz, st[sc + 2u].xyz, st[sc + 3u].xyz);
        let Rf = turn_share(Dac * transpose(Dap), carry);
        let shv = hp + carry * (H0c - hp);
        for (var jj = 0u; jj < n; jj++) {
            let b = sb(j0 + jj);
            let x = shv + Rf * (st[b + S_X].xyz - hp);
            st[b + S_X] = vec4<f32>(x, 0.0);
            st[b + S_TGTP] = vec4<f32>(shv + Rf * (st[b + S_TGTP].xyz - hp), 0.0);
            st[b + S_V] = vec4<f32>(Rf * st[b + S_V].xyz, 0.0);
            P[j0 + jj] = vec4<f32>(x, 0.0);
        }
    }
}

// _nb_pre (the air at each particle already in PUSH: pre_air)
fn chain_pre(c: u32, settle: bool, wr: u32) {
    let ch = chain_of(c);
    let j0 = ch.x;
    let n = ch.y;
    let gz = windb[U[O_WIND] + 6u * wr].w;
    let dt = hf(H_DT);
    let wind = flag(F_WIND);
    for (var jj = 0u; jj < n; jj++) {
        let j = j0 + jj;
        let b = sb(j);
        let x = st[b + S_X].xyz;
        var v = st[b + S_V].xyz;
        let c2 = bone_c(j, 2u);
        var dec = c2.y;
        if (settle) { dec = c2.z; }
        if (wind) {
            let u = PUSH[j].xyz;
            st[b + S_UB] = vec4<f32>(u, 0.0);
            v = v * dec + u * bone_c(j, 1u).z;
        } else {
            v = v * dec;
        }
        st[b + S_V] = vec4<f32>(v, 0.0);
        var p = x + v * dt;
        p.z = (x.z + v.z * dt) + gz;
        P[j] = vec4<f32>(p, 0.0);
        PUSHED[j] = vec4<f32>(0.0);
    }
    shape_pass(j0, n, true, false);                  // no cone on the pull pass
}

// _nb_relax, `sweeps` times
fn relax(c: u32) {
    let ch = chain_of(c);
    let j0 = ch.x;
    let n = ch.y;
    let sweeps = U[H_SWEEPS];
    for (var sw = 0u; sw < sweeps; sw++) {
        var hd = H0c;                                // the particle before, carried (its last move is this step's)
        var nxt = P[j0];                             // the particle of this step, read a step ahead (no step writes
        for (var jj = 0u; jj < n; jj++) {            // the particle after it)
            let j = j0 + jj;
            var cur = nxt.xyz;
            let lj = BC0[j].w;
            if (jj + 1u < n) { nxt = P[j + 1u]; }
            let d = cur - hd;
            let nn = max(length(d), 1e-12);
            let cc = d * ((nn - lj) / nn);
            if (jj == 0u) {
                cur = cur - cc;
            } else {
                cur = cur - 0.5 * cc;
                P[j - 1u] = vec4<f32>(hd + 0.5 * cc, 0.0);
            }
            hd = cur;
        }
        if (n > 0u) { P[j0 + n - 1u] = vec4<f32>(hd, 0.0); }
    }
}

// _nb_post: exact lengths, the bone frames, the velocities; the particles become the state
fn chain_post(c: u32, wr: u32) {
    let ch = chain_of(c);
    let j0 = ch.x;
    let n = ch.y;
    var hd = H0c;
    for (var jj = 0u; jj < n; jj++) {                // _nb_project
        let j = j0 + jj;
        let pj = P[j].xyz;
        let d = pj - hd;
        let nw = hd + d * (bone_c(j, 0u).w / max(length(d), 1e-12));
        st[sb(j) + S_CORR] = vec4<f32>(nw - pj, 0.0);
        P[j] = vec4<f32>(nw, 0.0);
        hd = nw;
    }
    shape_pass(j0, n, false, flag(F_BENDS));
    let sc = U[O_SC] + 4u * c;
    let hq = st[sc].xyz;
    let Daq = mat3x3<f32>(st[sc + 1u].xyz, st[sc + 2u].xyz, st[sc + 3u].xyz);
    let T = Dac * transpose(Daq);                    // the anchor's turn over this substep
    let dt = hf(H_DT);
    let ftl = hf(H_FTL);
    let wind = flag(F_WIND);
    let wcar = windb[U[O_WIND] + 6u * wr + 1u].xyz;
    for (var jj = 0u; jj < n; jj++) {
        let j = j0 + jj;
        let b = sb(j);
        let p = P[j].xyz;
        var vn = (p - st[b + S_X].xyz) / dt;
        if (jj + 1u < n) {                           // dynamic FTL: the child's move pulls its parent
            vn = vn - ftl * st[sb(j + 1u) + S_CORR].xyz / dt;
        }
        let vp = PUSHED[j].xyz / dt;
        let fp = 1.0 - min(1.0, PUSH_SPEED / max(length(vp), 1e-12));
        vn = vn - vp * fp;
        let tg = st[b + S_TGT].xyz;
        let tp = st[b + S_TGTP].xyz;
        var vt = (tg - tp) / dt;
        let rig = (H0c + T * (st[b + S_BEF].xyz - hq) - tp) / dt;   // riding rigidly with the anchor instead
        let e = vt - rig;
        vt = rig + e * min(1.0, TARGET_SPEED / max(length(e), 1e-12));
        let c2 = bone_c(j, 2u);
        vn = vt + (vn - vt) * c2.x;
        let rel = length(vn - vt);
        var cap = MAX_SPEED;
        if (wind) { cap = MAX_SPEED + length(st[b + S_UB].xyz - wcar); }
        vn = vt + (vn - vt) * min(1.0, cap / max(rel, 1e-12));
        st[b + S_TGTP] = vec4<f32>(tg, 0.0);
        if (PUSHED[j].w > 0.5) {
            var cc = vec3<f32>(0.0);
            if (wind) { cc = wcar; }
            vn = cc + (vn - cc) * bone_c(j, 1u).w;
        }
        st[b + S_V] = vec4<f32>(vn, 0.0);
        st[b + S_X] = vec4<f32>(p, 0.0);
    }
    st[sc] = vec4<f32>(H0c, 0.0);                    // the next substep starts from where the anchor is now
    st[sc + 1u] = vec4<f32>(Dac[0], 0.0);
    st[sc + 2u] = vec4<f32>(Dac[1], 0.0);
    st[sc + 3u] = vec4<f32>(Dac[2], 0.0);
}

// ---------------------------------------------------------------- one thread a bone, a link, a tie
fn head_of(j: u32) -> vec3<f32> {                  // _nb_head: where bone j's segment starts
    let ib = U[O_IBONE] + 2u * j;
    if (ci[ib + 1u] == 0u) { return H0[ci[ib]].xyz; }
    return P[j - 1u].xyz;
}

fn bone_push(j: u32, w: ptr<function, vec4<f32>>, wn: ptr<function, u32>) {   // _nb_chain_push for one bone
    let h = head_of(j);
    let p = P[j].xyz;
    let r = bone_c(j, 1u).y;
    let wb = U[O_CAND] + 2u * j * U[H_NK];
    let ln = wide(h, p, r, U[O_EN] + j * U[H_NWORDS], wb, w, wn);
    let tpush = hf(H_TPUSH);
    var near = near_count(h, p, r, wb, ln, tpush);
    if (flag(F_FLOOR) && min(h.z, p.z) - FZ - r <= tpush) { near += 1u; }
    var out = vec4<f32>(0.0);
    if (near > 0u) { out = soft_push(h, p, r, wb, ln, hf(H_CUT)); }
    PUSH[j] = out;
}

fn link_seg(l: u32) -> array<vec3<f32>, 2> {       // _nb_link_seg on the particles P
    let a = ci[U[O_ILINK] + 2u * l];
    let b = ci[U[O_ILINK] + 2u * l + 1u];
    return array<vec3<f32>, 2>(0.5 * (head_of(a) + head_of(b)), 0.5 * (P[a].xyz + P[b].xyz));
}

fn mid_push(l: u32, w: ptr<function, vec4<f32>>, wn: ptr<function, u32>) {    // _nb_mid's push of link l
    var out = vec4<f32>(0.0);
    let lc = cf[U[O_LINK] + l];
    if (lc.w > 0.5) {
        let sg = link_seg(l);
        let wb = U[O_CAND] + 2u * (U[H_NB] + l) * U[H_NK];
        let ln = wide(sg[0], sg[1], lc.z, U[O_LEN] + l * U[H_NWORDS], wb, w, wn);
        let tpush = hf(H_TPUSH);
        var near = near_count(sg[0], sg[1], lc.z, wb, ln, tpush);
        if (flag(F_FLOOR) && min(sg[0].z, sg[1].z) - FZ - lc.z <= tpush) { near += 1u; }
        if (near > 0u) { out = soft_push(sg[0], sg[1], lc.z, wb, ln, hf(H_CUT)); }
    }
    LP[l] = out;
}

fn mid_apply(j: u32) {                             // the link pushes of particle j, in link order
    let nb = U[H_NB];
    let e0 = ci[U[O_INC] + j];
    let e1 = ci[U[O_INC] + j + 1u];
    for (var e = e0; e < e1; e++) {
        let l = ci[U[O_INC] + nb + 1u + e] & 0x7fffffffu;
        let lp = LP[l];
        P[j] = vec4<f32>(P[j].xyz + lp.xyz, 0.0);
        var w = PUSHED[j].w;
        if (lp.w > 0.5) { w = 1.0; }
        PUSHED[j] = vec4<f32>(PUSHED[j].xyz + lp.xyz, w);
    }
}

fn tie(a: u32, b: u32, d0: f32, k: f32) {          // _nb_lateral for one pair
    let d = P[b].xyz - P[a].xyz;
    let dist = length(d);
    let f = 0.5 * k * (dist - d0) / max(dist, 1e-12);
    P[a] = vec4<f32>(P[a].xyz + d * f, 0.0);
    P[b] = vec4<f32>(P[b].xyz - d * f, 0.0);
}

fn run_of(q: u32) -> vec2<u32> {
    return vec2<u32>(ci[U[O_RUNS] + 2u * q], ci[U[O_RUNS] + 2u * q + 1u]);
}

// ---------------------------------------------------------------- a substep, a record
fn step(lid: u32, settle: bool, wr: u32, nl: u32, nlr: u32, nsr: u32, nhr: u32) {
    let nc = U[H_NC];
    let nb = U[H_NB];
    if (lid < nc) { chain_carry(lid); }
    workgroupBarrier();
    if (flag(F_WIND) && lid < nb && (span.z & 64u) == 0u) {   // _nb_air, every particle
        PUSH[lid] = vec4<f32>(air(P[lid].xyz, wr), 0.0);
    }
    workgroupBarrier();
    if (lid < nc) { chain_pre(lid, settle, wr); }
    workgroupBarrier();
    var wbone = vec4<f32>(0.0);                       // this thread's bone's and link's wide gathers (candidates)
    var nbone = 0xffffffffu;
    var wlink = vec4<f32>(0.0);
    var nlink = 0xffffffffu;
    for (var it = 0u; it < ITERS; it++) {            // lengths, lateral and shear ties, collisions
        if (lid < nc && (span.z & 4u) == 0u) { relax(lid); }
        workgroupBarrier();
        for (var q = 0u; q < select(nlr, 0u, (span.z & 8u) != 0u); q++) {
            let rn = run_of(q);
            if (lid < rn.y - rn.x) {
                let l = rn.x + lid;
                let lc = cf[U[O_LINK] + l];
                tie(ci[U[O_ILINK] + 2u * l], ci[U[O_ILINK] + 2u * l + 1u], lc.x, lc.y);
            }
            workgroupBarrier();
        }
        for (var q = 0u; q < select(nsr, 0u, (span.z & 8u) != 0u); q++) {
            let rn = run_of(nlr + q);
            if (lid < rn.y - rn.x) {
                let i = rn.x + lid;
                let sc = cf[U[O_SA] + i];
                tie(ci[U[O_ISA] + 2u * i], ci[U[O_ISA] + 2u * i + 1u], sc.x, sc.y);
            }
            workgroupBarrier();
        }
        for (var q = 0u; q < select(nhr, 0u, (span.z & 8u) != 0u); q++) {             // _nb_shear_heads: the particle alone moves
            let rn = run_of(nlr + nsr + q);
            if (lid < rn.y - rn.x) {
                let i = rn.x + lid;
                let a = ci[U[O_IHA] + 2u * i];
                let hc = cf[U[O_HA] + i];
                let d = H0[ci[U[O_IHA] + 2u * i + 1u]].xyz - P[a].xyz;
                let dist = length(d);
                P[a] = vec4<f32>(P[a].xyz + d * (hc.y * (dist - hc.x) / max(dist, 1e-12)), 0.0);
            }
            workgroupBarrier();
        }
        if (lid < nb && (span.z & 1u) == 0u) { bone_push(lid, &wbone, &nbone); }
        workgroupBarrier();
        if (lid < nb) {                               // _nb_apply
            let ps = PUSH[lid];
            P[lid] = vec4<f32>(P[lid].xyz + ps.xyz, 0.0);
            var w = PUSHED[lid].w;
            if (ps.w > 0.5) { w = 1.0; }
            PUSHED[lid] = vec4<f32>(PUSHED[lid].xyz + ps.xyz, w);
        }
        workgroupBarrier();
        if (nl > 0u && (span.z & 2u) == 0u) {        // the cloth between chains, pushed out by its two particles
            if (lid < nl) { mid_push(lid, &wlink, &nlink); }
            workgroupBarrier();
            if (lid < nb) { mid_apply(lid); }
            workgroupBarrier();
        }
    }
    if (lid < nc) { chain_post(lid, wr); }
    workgroupBarrier();
}

// _nb_record and _nb_record_links: the state as record `slot`
fn record(lid: u32, slot: u32, nl: u32) {
    let nc = U[H_NC];
    let nb = U[H_NB];
    if (lid < nc) {
        let ch = chain_of(lid);
        for (var jj = 0u; jj < ch.y; jj++) {
            let j = ch.x + jj;
            P[j] = vec4<f32>(st[sb(j) + S_X].xyz, 0.0);
            outv[U[O_OUT] + 2u * (slot * nb + j) + 1u] = mat_quat(getD(j));
        }
    }
    workgroupBarrier();
    var dep = -BIG;
    var who = 0xffffffffu;
    if (lid < nb) {
        let h = head_of(lid);
        let p = P[lid].xyz;
        let r = bone_c(lid, 1u).y;
        let cb = U[O_CAND] + (2u * lid + 1u) * U[H_NK];
        let g = gather(h, p, r, U[O_EN] + lid * U[H_NWORDS], cb, 0.0, 0.0);
        let m = measure(h, p, r, cb, g.x);
        dep = m.x;
        who = bitcast<u32>(m.y);
    }
    if (nl > 0u) {
        if (lid < nl) {
            let lc = cf[U[O_LINK] + lid];
            let sg = link_seg(lid);
            let cb = U[O_CAND] + (2u * (nb + lid) + 1u) * U[H_NK];
            let g = gather(sg[0], sg[1], lc.z, U[O_LEN] + lid * U[H_NWORDS], cb, 0.0, 0.0);
            let m = measure(sg[0], sg[1], lc.z, cb, g.x);
            LP[lid] = vec4<f32>(m.x, m.y, 0.0, 0.0);
        }
        workgroupBarrier();
        if (lid < nb) {                               // the cloth counts for the first particle of each link
            let e0 = ci[U[O_INC] + lid];
            let e1 = ci[U[O_INC] + lid + 1u];
            for (var e = e0; e < e1; e++) {
                let ent = ci[U[O_INC] + nb + 1u + e];
                if ((ent & 0x80000000u) != 0u) {
                    let lp = LP[ent & 0x7fffffffu];
                    if (lp.x > dep) {
                        dep = lp.x;
                        who = bitcast<u32>(lp.y);
                    }
                }
            }
        }
    }
    if (lid < nb) {
        outv[U[O_OUT] + 2u * (slot * nb + lid)] = vec4<f32>(P[lid].xyz, dep);
        outu[U[O_WHO] + slot * nb + lid] = who;
    }
    if (lid == 0u) { outu[U[O_ORG] + slot] = u_korg; }
    workgroupBarrier();
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let base = wid.x * HW;
    if (lid < HW) { U[lid] = hdr[base + lid]; }
    if (lid == 0u) {
        u_korg = stu[hdr[base + O_SG]];
        u_rows = hdr[base + H_NROWS];
        u_nl = hdr[base + H_NL];
        u_nlr = hdr[base + H_NLR];
        u_nsr = hdr[base + H_NSR];
        u_nhr = hdr[base + H_NHR];
    }
    let nrows = workgroupUniformLoad(&u_rows);
    let nl = workgroupUniformLoad(&u_nl);
    let nlr = workgroupUniformLoad(&u_nlr);
    let nsr = workgroupUniformLoad(&u_nsr);
    let nhr = workgroupUniformLoad(&u_nhr);
    for (var j = lid; j < U[H_NB]; j += WG) { BC0[j] = cf[U[O_BONE] + 3u * j]; }
    if (lid < U[H_NC]) {                              // P holds the particles between rows (the state's X)
        let ch = chain_of(lid);
        for (var jj = 0u; jj < ch.y; jj++) { P[ch.x + jj] = vec4<f32>(st[sb(ch.x + jj) + S_X].xyz, 0.0); }
    }
    workgroupBarrier();
    let r1 = min(span.y, nrows);
    for (var r = span.x; r < r1; r++) {
        if (lid == 0u) {
            let rw = rows[U[O_ROW] + r];
            U[64] = rw.x;
            U[65] = rw.y;
            U[66] = rw.z;
            u_flags = rw.w;
        }
        let fl = workgroupUniformLoad(&u_flags);
        let k = U[64];
        let tau = bitcast<f32>(U[65]);
        let wr = U[66];
        let ko = u_korg;
        workgroupBarrier();                           // everyone has the state's origin before it changes
        kinematics(k, tau, ko, lid);
        if (lid == 0u) { u_korg = k; }
        workgroupBarrier();
        if ((fl & R_STEP) != 0u) {
            step(lid, (fl & R_SETTLE) != 0u, wr, nl, nlr, nsr, nhr);
        }
        if ((fl & R_START) != 0u && lid < U[H_NC]) {  // leave the settle: move on with the carrier
            let ch = chain_of(lid);
            let v0 = vec3<f32>(hf(H_V0), hf(H_V0 + 1u), hf(H_V0 + 2u));
            for (var jj = 0u; jj < ch.y; jj++) {
                let b = sb(ch.x + jj);
                st[b + S_V] = vec4<f32>(st[b + S_V].xyz + v0, 0.0);
            }
        }
        if ((fl & R_REC) != 0u && (span.z & 16u) == 0u) {
            record(lid, fl >> 8u, nl);
        }
    }
    if (lid == 0u) { stu[U[O_SG]] = u_korg; }
}
