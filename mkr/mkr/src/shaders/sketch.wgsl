// A vector look drawn as line art in pencil, finished on the GPU (sketch.rs, sketch_gpu.rs): shotstyle's
// _vector_slots (the lines) and _sketch (the strokes, the hatch, the dense graphite) on the passes at twice the frame's
// size, then compose_vector's box down, the type laid over it and the 8-bit frame, as numpy works them out.
//
// The masks live as bits of one word a pixel, in two halves of `flags` (a dilation reads one and writes the other).

struct Frame {
    size: vec4<u32>,     // passes' width, height; the frame's width, height
    misc: vec4<u32>,     // the least lit shade byte (256: none), entries of the id table, whether type is laid over, hatch
    px: vec4<f32>,       // boil px, a stroke's alpha, 0 (keep's unknowable zero), half a px at 1080
    hatch: vec4<f32>,    // hatch: px * sqrt 2, px; grain; dense hatch px
    dense: vec4<f32>,    // the dense strokes' width test
    paper: vec4<f32>,
    pen: vec4<f32>,      // ink - paper
    mult: vec4<u32>,     // PCG64's multiplier, least significant word first
    depth: vec4<f32>,    // depth_breaks' step and rel, each as two float32 (hi, lo)
    fill: vec4<u32>,     // a flat fill (1; 0 a pencil), whether the texture pass is there
    bg: vec4<f32>,       // a flat fill's background, line and inner colours
    line: vec4<f32>,
    inner: vec4<f32>,
}

// a flat fill's tone (cutout.rs Palette): kind, cel, brightness steps, first colour, first step table, grey, last band
struct Tone {
    kind: u32,
    cel: u32,
    steps: u32,
    first: u32,
    table: u32,
    grey: u32,
    last: u32,
    pad: u32,
}

struct Op {
    a: vec4<u32>,
    b: vec4<u32>,
    f: vec4<f32>,
    c: vec4<u32>,
}

// a stroke of the sketch: its wobble's grids a.y, a.z (c.x columns, row table c.y, column table c.z). A plain one: its
// number a.x, its pressure's grid b.x (c.w columns, tables a.w, b.w: `noise`); a dense one (b.z = 1): the angle
// (f.x, f.y) = (cos, sin). b.y: 1 + the grain's field it takes, 0 none
struct Stroke {
    a: vec4<u32>,
    b: vec4<u32>,
    f: vec4<f32>,
    c: vec4<u32>,
}

@group(0) @binding(0) var<uniform> fr: Frame;
@group(0) @binding(1) var<storage, read_write> idb: array<u32>;
@group(0) @binding(2) var<storage, read_write> depthb: array<f32>;
@group(0) @binding(3) var<storage, read_write> shadeb: array<u32>;
@group(0) @binding(4) var<storage, read_write> typeb: array<u32>;
@group(0) @binding(5) var<storage, read> idinfo: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> flags: array<u32>;
// the strokes laid on, in order (`inked`)
@group(0) @binding(7) var<storage, read> strokes: array<Stroke>;
@group(0) @binding(8) var<storage, read_write> grain: array<f32>;
@group(0) @binding(9) var<storage, read> grids: array<f32>;
@group(0) @binding(10) var<storage, read> axes: array<vec4<u32>>;
@group(0) @binding(11) var<storage, read> states: array<vec4<u32>>;
@group(0) @binding(12) var<storage, read_write> out8: array<u32>;
@group(0) @binding(13) var<storage, read> units: array<f32>;
@group(0) @binding(14) var<storage, read_write> found: array<atomic<u32>>;
@group(0) @binding(15) var<storage, read> texb: array<u32>;
@group(0) @binding(16) var<storage, read> tones: array<Tone>;
@group(0) @binding(17) var<storage, read> colors: array<vec4<f32>>;
@group(0) @binding(18) var<storage, read> steps: array<u32>;

@group(1) @binding(0) var ids_tex: texture_2d<u32>;
@group(1) @binding(1) var depth_tex: texture_2d<f32>;

var<immediate> op: Op;

// the masks, a plane of bits each in `flags`: pixel x of a row is bit x % 32 of its word x / 32
const COVER: u32 = 0u;          // a figure is there (id > 0)
const EOUT: u32 = 1u;           // edges(cover)
const EIN: u32 = 2u;            // (edges(groups) | depth_breaks) & cover
const LIT0: u32 = 3u;           // shade at or over the look's shadow
const DENSE_C: u32 = 4u;        // the sketch's `dense` takes the material
const NOHATCH: u32 = 5u;        // `dense` or `bare` takes it: no plain hatch
const LIT: u32 = 9u;            // _lit: opened and closed (6 to 8: on the way)
const DIN: u32 = 10u;
const DCOV: u32 = 11u;
const DOUT: u32 = 12u;
const LINES: u32 = 13u;         // the outline or an inner line (slots 1 and 2)
const DLINES: u32 = 14u;
const DENSE: u32 = 15u;         // shaded close: dense, a hair off its lines
const SHADOW: u32 = 16u;        // hatched: covered, not lit, plain

// A value the driver must take as it is: a product rounded to float32 before what it is added to, as numpy rounds it
// (the driver may fuse a multiply and an add into one fma). A select on a uniform it cannot know keeps it apart.
fn keep(x: f32) -> f32 {
    return select(x, 0.0, fr.px.z != 0.0);
}

fn keep3(x: vec3<f32>) -> vec3<f32> {
    return select(x, vec3<f32>(0.0), fr.px.z != 0.0);
}

fn npix() -> u32 {
    return fr.size.x * fr.size.y;
}

fn row_words() -> u32 {
    return (fr.size.x + 31u) >> 5u;
}

// where word 0 of row 0 of a plane is
fn plane(p: u32) -> u32 {
    return p * row_words() * fr.size.y;
}

fn bit(p: u32, x: u32, y: u32) -> bool {
    return ((flags[plane(p) + y * row_words() + (x >> 5u)] >> (x & 31u)) & 1u) != 0u;
}

// the bits of word `wx` of a row that are pixels
fn valid(wx: u32) -> u32 {
    let past = (wx + 1u) * 32u;
    return select((1u << (fr.size.x & 31u)) - 1u, 0xffffffffu, past <= fr.size.x);
}

// ------------------------------------------------------------------------------------------------ the passes
// the id pass's targets as the pass file holds them (ids, depth in metres), before later passes draw into them: their
// size a.x, a.y (the frame record is written when the job is finished, after this)
@compute @workgroup_size(16, 16)
fn take(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= op.a.x || id.y >= op.a.y { return; }
    let i = id.y * op.a.x + id.x;
    idb[i] = textureLoad(ids_tex, vec2<i32>(id.xy), 0).x;
    depthb[i] = textureLoad(depth_tex, vec2<i32>(id.xy), 0).x;
}

fn group_of(i: u32) -> u32 {
    return idinfo[idb[i]].x;
}

// ---------------------------------------------------------------------------------------- exact float arithmetic
// a + b as an unevaluated sum (hi, lo), exactly (Knuth's two-sum)
fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = keep(a + b);
    let bb = keep(s - a);
    let e = keep(a - keep(s - bb)) + keep(b - bb);
    return vec2<f32>(s, e);
}

// a * b as (hi, lo), exactly
fn two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = keep(a * b);
    return vec2<f32>(p, fma(a, b, -p));
}

// depth_breaks between three covered pixels: |z0 - 2 z1 + z2| > step + rel * z1, worked in float64 there: here the
// left side exactly and the right side to some 44 bits, as unevaluated sums
fn breaks(z0: f32, z1: f32, z2: f32) -> bool {
    let s = two_sum(z0, z2);
    let t = two_sum(s.x, -2.0 * z1);
    var hi = t.x;
    var lo = keep(t.y + s.y);
    if hi < 0.0 || (hi == 0.0 && lo < 0.0) {
        hi = -hi;
        lo = -lo;
    }
    let p = two_prod(fr.depth.z, z1);
    let plo = keep(p.y + keep(fr.depth.w * z1));
    let q = two_sum(fr.depth.x, p.x);
    let qlo = keep(q.y + keep(fr.depth.y + plo));
    let d = two_sum(hi, -q.x);
    return keep(d.x + keep(d.y + keep(lo - qlo))) > 0.0;
}

// the masks a pixel starts with, a bit each (COVER to NOHATCH)
fn starts(x: u32, y: u32) -> u32 {
    let w = fr.size.x;
    let h = fr.size.y;
    let i = y * w + x;
    let mid = idb[i];
    let cover = mid > 0u;
    let g = idinfo[mid].x;
    var bits = 0u;
    if cover { bits |= 1u << COVER; }
    var eo = false;
    var eg = false;
    if x + 1u < w {
        let r = idb[i + 1u];
        eo = eo || ((r > 0u) != cover);
        eg = eg || (idinfo[r].x != g);
    }
    if y + 1u < h {
        let d = idb[i + w];
        eo = eo || ((d > 0u) != cover);
        eg = eg || (idinfo[d].x != g);
    }
    if eo { bits |= 1u << EOUT; }
    var inner = eg;
    if cover && !inner && x >= 1u && x + 1u < w && idb[i - 1u] > 0u && idb[i + 1u] > 0u {
        inner = breaks(depthb[i - 1u], depthb[i], depthb[i + 1u]);
    }
    if cover && !inner && y >= 1u && y + 1u < h && idb[i - w] > 0u && idb[i + w] > 0u {
        inner = breaks(depthb[i - w], depthb[i], depthb[i + w]);
    }
    if inner && cover { bits |= 1u << EIN; }
    if (shadeb[i] & 255u) >= fr.misc.x { bits |= 1u << LIT0; }
    let cls = idinfo[mid].y;
    if cls == 1u { bits |= 1u << DENSE_C; }
    if cls != 0u { bits |= 1u << NOHATCH; }
    return bits;
}

// a thread a pixel (neighbours read together), a group 8 words of a column: its bits gathered, then written
const FIRST: u32 = 6u;          // the planes `starts` makes, COVER to NOHATCH
var<workgroup> gathered: array<atomic<u32>, 48>;        // FIRST * 8

@compute @workgroup_size(32, 8)
fn prep(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_id) at: vec3<u32>) {
    if id.x < fr.size.x && id.y < fr.size.y {
        let b = starts(id.x, id.y);
        for (var p = 0u; p < FIRST; p++) {
            if ((b >> p) & 1u) != 0u { atomicOr(&gathered[p * 8u + at.y], 1u << at.x); }
        }
    }
    workgroupBarrier();
    if at.x < FIRST && id.y < fr.size.y {
        flags[plane(at.x) + id.y * row_words() + (id.x >> 5u)] = atomicLoad(&gathered[at.x * 8u + at.y]);
    }
}

// word `wx` of a row of the mask being dilated (its first word flags[row]), inverted with b.x
fn source(row: u32, wx: u32) -> u32 {
    let v = flags[row + wx];
    return select(v, ~v & valid(wx), op.b.x != 0u);
}

// dilate_round: plane a.x (inverted with b.x) dilated by a square of b.z px then b.w steps of a cross, into plane a.y
// (inverted with b.y): every row within reach, its pixels spread sideways as far as the disc is wide there
@compute @workgroup_size(8, 8)
fn dilate(@builtin(global_invocation_id) id: vec3<u32>) {
    let ww = row_words();
    if id.x >= ww || id.y >= fr.size.y { return; }
    let sq = i32(op.b.z);
    let st = i32(op.b.w);
    let y = i32(id.y);
    let first = plane(op.a.x);
    var hit = 0u;
    for (var dy = max(-(sq + st), -y); dy <= min(sq + st, i32(fr.size.y) - 1 - y); dy++) {
        let span = sq + st - max(abs(dy) - sq, 0);
        let row = first + u32(y + dy) * ww;
        var c = source(row, id.x);
        for (var a = 0; a < min(span, 31);) {           // what the word itself holds, the spread doubled each time
            let s = min(2 * a + 1, min(span, 31) - a);
            c |= (c << u32(s)) | (c >> u32(s));
            a += s;
        }
        hit |= c;
        for (var j = 1; 32 * j - 31 <= span; j++) {     // of the words beside it the nearest pixel alone matters
            if id.x + u32(j) < ww {
                let v = source(row, id.x + u32(j));
                if v != 0u {
                    let t = i32(firstTrailingBit(v)) + 32 * j - span;
                    if t <= 31 { hit |= 0xffffffffu << u32(max(t, 0)); }
                }
            }
            if id.x >= u32(j) {
                let v = source(row, id.x - u32(j));
                if v != 0u {
                    let t = i32(firstLeadingBit(v)) - 32 * j + span;
                    if t >= 0 { hit |= 0xffffffffu >> u32(31 - min(t, 31)); }
                }
            }
        }
        if hit == 0xffffffffu { break; }
    }
    flags[plane(op.a.y) + id.y * ww + id.x] = select(hit, ~hit, op.b.y != 0u) & valid(id.x);
}

// the lines (slots 1 and 2) and what is hatched
@compute @workgroup_size(8, 8)
fn marks(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= row_words() || id.y >= fr.size.y { return; }
    let i = id.y * row_words() + id.x;
    flags[plane(LINES) + i] = (flags[plane(DIN) + i] & flags[plane(DCOV) + i]) | flags[plane(DOUT) + i];
    var shadow = 0u;
    if fr.misc.w != 0u { shadow = flags[plane(COVER) + i] & ~flags[plane(LIT) + i] & ~flags[plane(NOHATCH) + i]; }
    flags[plane(SHADOW) + i] = shadow;
}

// the dense graphite: a dense material a hair off its lines; found[0] says there is some
@compute @workgroup_size(8, 8)
fn dense_marks(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= row_words() || id.y >= fr.size.y { return; }
    let i = id.y * row_words() + id.x;
    let v = flags[plane(DENSE_C) + i] & ~flags[plane(DLINES) + i];
    flags[plane(DENSE) + i] = v;
    if v != 0u { atomicOr(&found[0], 1u); }
}

// ---------------------------------------------------------------------------------------------- numpy's PCG64
// a * b as (lo, hi) words
fn mul_wide(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    return vec2<u32>((p00 & 0xffffu) | (mid << 16u), p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u));
}

// a + b, and what it carries over
fn add(a: u32, b: u32) -> vec2<u32> {
    let s = a + b;
    return vec2<u32>(s, select(0u, 1u, s < a));
}

// s * m + inc modulo 2^128 (the products by the words they start at)
fn mad128(s: vec4<u32>, m: vec4<u32>, inc: vec4<u32>) -> vec4<u32> {
    let p00 = mul_wide(s.x, m.x);
    let p01 = mul_wide(s.x, m.y);
    let p10 = mul_wide(s.y, m.x);
    let p02 = mul_wide(s.x, m.z);
    let p11 = mul_wide(s.y, m.y);
    let p20 = mul_wide(s.z, m.x);
    let r0 = add(p00.x, inc.x);
    var t = add(p00.y, r0.y);
    var c1 = t.y;
    t = add(t.x, p01.x);
    c1 += t.y;
    t = add(t.x, p10.x);
    c1 += t.y;
    t = add(t.x, inc.y);
    c1 += t.y;
    let r1 = t.x;
    t = add(p01.y, c1);
    var c2 = t.y;
    t = add(t.x, p10.y);
    c2 += t.y;
    t = add(t.x, p02.x);
    c2 += t.y;
    t = add(t.x, p11.x);
    c2 += t.y;
    t = add(t.x, p20.x);
    c2 += t.y;
    t = add(t.x, inc.z);
    c2 += t.y;
    let r3 = p02.y + p11.y + p20.y + s.x * m.w + s.y * m.z + s.z * m.y + s.w * m.x + inc.w + c2;
    return vec4<u32>(r0.x, r1, t.x, r3);
}

// the generator's step
fn pcg_step(s: vec4<u32>, inc: vec4<u32>) -> vec4<u32> {
    return mad128(s, fr.mult, inc);
}

// XSL-RR: the 64-bit draw of a state, as (lo, hi) words
fn pcg_out(s: vec4<u32>) -> vec2<u32> {
    var lo = s.z ^ s.x;
    var hi = s.w ^ s.y;
    var rot = s.w >> 26u;
    if rot >= 32u {
        let t = lo;
        lo = hi;
        hi = t;
        rot -= 32u;
    }
    if rot == 0u {
        return vec2<u32>(lo, hi);
    }
    return vec2<u32>((lo >> rot) | (hi << (32u - rot)), (hi >> rot) | (lo << (32u - rot)));
}

// rng.random((H, W), dtype=float32): a 64-bit draw makes two pixels' values, its low word first. A thread takes the
// CHUNK draws from states[a.x + chunk] (the state before its first), the increment c, into the grain's field a.y.
// The group's draws are gathered first and written side by side: each thread's own run lies 512 bytes from the next's.
const CHUNK: u32 = 64u;
const RUNS: u32 = 64u;
var<workgroup> drawn_bits: array<u32, 8192>;     // RUNS * CHUNK * 2

@compute @workgroup_size(64)
fn grain_fill(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) run: u32) {
    let n = npix();
    let at = op.a.y * n;
    let first = group.x * RUNS * CHUNK * 2u;            // the group's first float
    if first + run * CHUNK * 2u < n {
        var s = states[op.a.x + group.x * RUNS + run];
        for (var k = 0u; k < CHUNK; k++) {
            s = pcg_step(s, op.c);
            let v = pcg_out(s);
            drawn_bits[2u * (run * CHUNK + k)] = v.x >> 8u;
            drawn_bits[2u * (run * CHUNK + k) + 1u] = v.y >> 8u;
        }
    }
    workgroupBarrier();
    for (var k = 0u; k < 2u * CHUNK; k++) {
        let i = k * RUNS + run;
        if first + i < n {
            grain[at + first + i] = f32(drawn_bits[i]) * (1.0 / 16777216.0);
        }
    }
}

// ------------------------------------------------------------------------------------------------- the strokes
// _smooth_noise at a pixel: grid `g` (its first value at grids[g.x], g.y columns), the row and column tables at
// axes[g.z + y] and axes[g.w + x] (cell, weight of the cell, weight of the next): numpy's two float32 matrix products,
// each a sum of two products the CPU's BLAS fuses into one fma
fn noise(g: vec4<u32>, y: u32, x: u32) -> f32 {
    let ty = axes[g.z + y];
    let tx = axes[g.w + x];
    let y0 = bitcast<f32>(ty.y);
    let y1 = bitcast<f32>(ty.z);
    let x0 = bitcast<f32>(tx.y);
    let x1 = bitcast<f32>(tx.z);
    let r0 = g.x + ty.x * g.y + tx.x;
    let r1 = r0 + g.y;
    let t0 = fma(y1, grids[r1], keep(y0 * grids[r0]));
    let t1 = fma(y1, grids[r1 + 1u], keep(y0 * grids[r0 + 1u]));
    return fma(x1, t1, keep(x0 * t0));
}

// a / b rounded as float32 division is (the driver's may be off by an ulp or two): the quotient whose remainder is least
fn div(a: f32, b: f32) -> f32 {
    var q = a / b;
    for (var k = 0; k < 3; k++) {
        let r = fma(-q, b, a);
        let up = bitcast<f32>(bitcast<u32>(q) + 1u);
        let down = bitcast<f32>(bitcast<u32>(q) - 1u);
        let other = select(down, up, (r > 0.0) == (q > 0.0));
        if q == 0.0 || abs(fma(-other, b, a)) >= abs(r) { break; }
        q = other;
    }
    return q;
}

// _warp's source pixel: the nearest to (y + dy, x + dx), inside the passes
fn warped(y: u32, x: u32, dy: f32, dx: f32) -> vec2<u32> {
    let yy = u32(clamp(round(f32(y) + dy), 0.0, f32(fr.size.y - 1u)));
    let xx = u32(clamp(round(f32(x) + dx), 0.0, f32(fr.size.x - 1u)));
    return vec2<u32>(xx, yy);
}

// how much of a plain stroke is on a pixel before its grain: a line, or the hatch in the shadow
fn plain(s: Stroke, x: u32, y: u32) -> f32 {
    let dy = keep(noise(vec4<u32>(s.a.y, s.c.x, s.c.y, s.c.z), y, x) * fr.px.x);
    let dx = keep(noise(vec4<u32>(s.a.z, s.c.x, s.c.y, s.c.z), y, x) * fr.px.x);
    let src = warped(y, x, dy, dx);
    var a = select(0.0, 1.0, bit(LINES, src.x, src.y));
    if a == 0.0 && fr.misc.w != 0u && bit(SHADOW, src.x, src.y) {
        let xs = f32(x) + dx;
        let ys = f32(y) + dy;
        let v = select(xs - ys, xs + ys, s.a.x % 2u == 0u);
        let u = div(v, fr.hatch.x);
        if abs(u - round(u)) * fr.hatch.y < fr.px.w { a = 0.6; }
    }
    if a == 0.0 { return 0.0; }
    let p = noise(vec4<u32>(s.b.x, s.c.w, s.a.w, s.b.w), y, x);
    return a * keep(fr.px.y * (0.8 + keep(0.2 * p)));
}

// how much of a dense pass's close strokes
fn close(s: Stroke, x: u32, y: u32) -> f32 {
    let dy = keep(noise(vec4<u32>(s.a.y, s.c.x, s.c.y, s.c.z), y, x) * fr.px.x);
    let dx = keep(noise(vec4<u32>(s.a.z, s.c.x, s.c.y, s.c.z), y, x) * fr.px.x);
    let src = warped(y, x, dy, dx);
    if !bit(DENSE, src.x, src.y) { return 0.0; }
    let xs = f32(x) + dx;
    let ys = f32(y) + dy;
    let u = div(keep(xs * s.f.x) + keep(ys * s.f.y), fr.hatch.w);
    return select(0.0, 0.8, abs(u - round(u)) * fr.hatch.w < fr.dense.x);
}

// the ink of the `op.a.x` strokes on a pixel, one laid over the next (one that leaves none there changes nothing: ink
// is 1 less a float32, which taken from 1 and back is itself)
fn inked(x: u32, y: u32) -> f32 {
    let dense = atomicLoad(&found[0]) != 0u;
    var ink = 0.0;
    for (var k = 0u; k < op.a.x; k++) {
        let s = strokes[k];
        var a = 0.0;
        if s.b.z == 0u {
            a = plain(s, x, y);
        } else if dense {
            a = close(s, x, y);
        }
        if a == 0.0 { continue; }
        if s.b.y != 0u {
            a *= 1.0 - keep(fr.hatch.z * grain[(s.b.y - 1u) * npix() + y * fr.size.x + x]);
        }
        ink = 1.0 - keep((1.0 - ink) * (1.0 - a));
    }
    return ink;
}

// ------------------------------------------------------------------------------------------------ the frame
// _vector_slots and _flat: a flat fill's pass pixel, the outline over the inner lines over the tones' fills
fn filled(x: u32, y: u32) -> vec3<f32> {
    if bit(DOUT, x, y) { return fr.line.rgb; }
    if bit(DIN, x, y) && bit(DCOV, x, y) { return fr.inner.rgb; }
    return toned(x, y);
}

// a surface's tone at a pass pixel: flat, lit or in shadow, drawn (the band the texture's brightness picks, the last only
// for texels greyer than `grey`), cel (times the texture); the background where there is none
fn toned(x: u32, y: u32) -> vec3<f32> {
    let i = y * fr.size.x + x;
    let id = idb[i];
    if id == 0u { return fr.bg.rgb; }
    let t = tones[idinfo[id].y];
    var tc = vec3<u32>(0u);
    if fr.fill.y != 0u {
        let v = texb[i];
        tc = vec3<u32>(v & 255u, (v >> 8u) & 255u, (v >> 16u) & 255u);
    }
    let c = vec3<f32>(units[tc.x], units[tc.y], units[tc.z]);
    var band = 0u;
    if t.kind == 1u {
        band = select(1u, 0u, bit(LIT, x, y));
    } else if t.kind == 2u {
        for (var k = 0u; k < t.steps; k++) {
            if tc.z >= steps[t.table + k * 65536u + tc.x * 256u + tc.y] {
                band += 1u;
            }
        }
        let hi = max(max(c.x, c.y), c.z);
        let lo = min(min(c.x, c.y), c.z);
        if band == t.last && (hi - lo) >= bitcast<f32>(t.grey) * max(hi, 1e-6) {
            band = t.last - 1u;
        }
    }
    var col = colors[t.first + band].rgb;
    if t.cel != 0u {
        col = col * c;
    }
    return col;
}

fn drawn(x: u32, y: u32) -> vec3<f32> {
    if fr.fill.x != 0u {
        return filled(x, y);
    }
    return fr.paper.rgb + keep3(fr.pen.rgb * inked(x, y));
}

fn type_byte(i: u32) -> u32 {
    return (typeb[i >> 2u] >> (8u * (i & 3u))) & 255u;
}

// each pixel drawn (a pencil's `op.a.x` strokes), compose_vector's box down (numpy's order: ((p00 + p01) + p10) + p11,
// over 4), the type laid over it, 8 bits
@compute @workgroup_size(16, 16)
fn finish(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= fr.size.z || id.y >= fr.size.w { return; }
    let x = 2u * id.x;
    let y = 2u * id.y;
    var c = ((drawn(x, y) + drawn(x + 1u, y)) + drawn(x, y + 1u)) + drawn(x + 1u, y + 1u);
    c = c / 4.0;
    let o = id.y * fr.size.z + id.x;
    if fr.misc.z != 0u {
        let t = vec4<f32>(units[type_byte(4u * o)], units[type_byte(4u * o + 1u)], units[type_byte(4u * o + 2u)],
                          units[type_byte(4u * o + 3u)]);
        let a = clamp(t.w, 0.0, 1.0);
        c = keep3(c * (1.0 - a)) + keep3(t.rgb * a);
    }
    let v = vec3<u32>(keep3(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0) + 0.5);
    out8[o] = v.x | (v.y << 8u) | (v.z << 16u) | (255u << 24u);
}
