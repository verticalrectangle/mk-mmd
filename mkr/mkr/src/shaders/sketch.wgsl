// A vector look drawn as line art in pencil, finished on the GPU (sketch.rs, sketch_gpu.rs): mkmmd.core.shotstyle's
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
    fill: vec4<u32>,     // a flat fill (1; 0 a pencil), whether the texture pass is there, the masks' last half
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

@group(0) @binding(0) var<uniform> fr: Frame;
@group(0) @binding(1) var<storage, read_write> idb: array<u32>;
@group(0) @binding(2) var<storage, read_write> depthb: array<f32>;
@group(0) @binding(3) var<storage, read_write> shadeb: array<u32>;
@group(0) @binding(4) var<storage, read_write> typeb: array<u32>;
@group(0) @binding(5) var<storage, read> idinfo: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> flags: array<u32>;
@group(0) @binding(7) var<storage, read_write> ink: array<f32>;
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

// the bits of a pixel's word
const COVER: u32 = 1u;          // a figure is there (id > 0)
const EOUT: u32 = 2u;           // edges(cover)
const EIN: u32 = 4u;            // (edges(groups) | depth_breaks) & cover
const LIT0: u32 = 8u;           // shade at or over the look's shadow
const DENSE_C: u32 = 16u;       // the sketch's `dense` takes the material
const NOHATCH: u32 = 32u;       // `dense` or `bare` takes it: no plain hatch
const LIT: u32 = 2048u;         // _lit: opened and closed
const DIN: u32 = 4096u;
const DCOV: u32 = 8192u;
const DOUT: u32 = 16384u;
const LINES: u32 = 32768u;      // the outline or an inner line (slots 1 and 2)
const DLINES: u32 = 65536u;
const DENSE: u32 = 131072u;     // shaded close: dense, a hair off its lines
const SHADOW: u32 = 262144u;    // hatched: covered, not lit, plain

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

fn at(id: vec3<u32>) -> u32 {
    return id.y * fr.size.x + id.x;
}

fn inside(id: vec3<u32>) -> bool {
    return id.x < fr.size.x && id.y < fr.size.y;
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

// the bits a pixel starts with
@compute @workgroup_size(16, 16)
fn prep(@builtin(global_invocation_id) id: vec3<u32>) {
    if !inside(id) { return; }
    let i = at(id);
    let w = fr.size.x;
    let h = fr.size.y;
    let mid = idb[i];
    let cover = mid > 0u;
    let g = idinfo[mid].x;
    var bits = 0u;
    if cover { bits |= COVER; }
    var eo = false;
    var eg = false;
    if id.x + 1u < w {
        let r = idb[i + 1u];
        eo = eo || ((r > 0u) != cover);
        eg = eg || (idinfo[r].x != g);
    }
    if id.y + 1u < h {
        let d = idb[i + w];
        eo = eo || ((d > 0u) != cover);
        eg = eg || (idinfo[d].x != g);
    }
    if eo { bits |= EOUT; }
    var inner = eg;
    if cover && !inner && id.x >= 1u && id.x + 1u < w && idb[i - 1u] > 0u && idb[i + 1u] > 0u {
        inner = breaks(depthb[i - 1u], depthb[i], depthb[i + 1u]);
    }
    if cover && !inner && id.y >= 1u && id.y + 1u < h && idb[i - w] > 0u && idb[i + w] > 0u {
        inner = breaks(depthb[i - w], depthb[i], depthb[i + w]);
    }
    if inner && cover { bits |= EIN; }
    if (shadeb[i] & 255u) >= fr.misc.x { bits |= LIT0; }
    let cls = idinfo[mid].y;
    if cls == 1u { bits |= DENSE_C; }
    if cls != 0u { bits |= NOHATCH; }
    flags[i] = bits;
}

// dilate_round: bit a.x (inverted with b.x) of the half a.z dilated by a square of b.z px then b.w steps of a cross,
// into bit a.y (inverted with b.y) of the other half; every other bit copied
@compute @workgroup_size(16, 16)
fn dilate(@builtin(global_invocation_id) id: vec3<u32>) {
    if !inside(id) { return; }
    let n = npix();
    let src = op.a.z * n;
    let dst = (1u - op.a.z) * n;
    let i = at(id);
    let sq = i32(op.b.z);
    let st = i32(op.b.w);
    let r = sq + st;
    let y = i32(id.y);
    let x = i32(id.x);
    let h = i32(fr.size.y);
    let w = i32(fr.size.x);
    var hit = false;
    for (var dy = -r; dy <= r && !hit; dy++) {
        let yy = y + dy;
        if yy < 0 || yy >= h { continue; }
        let ey = max(abs(dy) - sq, 0);
        let room = st - ey;
        if room < 0 { continue; }
        let span = sq + room;
        for (var dx = -span; dx <= span; dx++) {
            let xx = x + dx;
            if xx < 0 || xx >= w { continue; }
            let v = (flags[src + u32(yy) * fr.size.x + u32(xx)] & op.a.x) != 0u;
            if v != (op.b.x != 0u) {
                hit = true;
                break;
            }
        }
    }
    if op.b.y != 0u { hit = !hit; }
    var word = flags[src + i] & ~op.a.y;
    if hit { word |= op.a.y; }
    flags[dst + i] = word;
}

// the lines (slots 1 and 2) and what is hatched, in the half a.z
@compute @workgroup_size(16, 16)
fn marks(@builtin(global_invocation_id) id: vec3<u32>) {
    if !inside(id) { return; }
    let i = op.a.z * npix() + at(id);
    var word = flags[i];
    if ((word & DIN) != 0u && (word & DCOV) != 0u) || (word & DOUT) != 0u { word |= LINES; }
    if fr.misc.w != 0u && (word & COVER) != 0u && (word & LIT) == 0u && (word & NOHATCH) == 0u { word |= SHADOW; }
    flags[i] = word;
}

// the dense graphite: a dense material a hair off its lines, in the half a.z; found[0] counts it
@compute @workgroup_size(16, 16)
fn dense_marks(@builtin(global_invocation_id) id: vec3<u32>) {
    if !inside(id) { return; }
    let i = op.a.z * npix() + at(id);
    var word = flags[i];
    if (word & DENSE_C) != 0u && (word & DLINES) == 0u {
        flags[i] = word | DENSE;
        atomicAdd(&found[0], 1u);
    }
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

// the generator's step: state * multiplier + increment, modulo 2^128
fn pcg_step(s: vec4<u32>, inc: vec4<u32>) -> vec4<u32> {
    var r = array<u32, 4>(0u, 0u, 0u, 0u);
    let a = array<u32, 4>(s.x, s.y, s.z, s.w);
    let m = array<u32, 4>(fr.mult.x, fr.mult.y, fr.mult.z, fr.mult.w);
    for (var i = 0u; i < 4u; i++) {
        var carry = 0u;
        for (var j = 0u; i + j < 4u; j++) {
            let k = i + j;
            let p = mul_wide(a[i], m[j]);
            let s1 = r[k] + p.x;
            let c1 = select(0u, 1u, s1 < p.x);
            let s2 = s1 + carry;
            let c2 = select(0u, 1u, s2 < s1);
            r[k] = s2;
            carry = p.y + c1 + c2;
        }
    }
    let i = array<u32, 4>(inc.x, inc.y, inc.z, inc.w);
    var carry = 0u;
    for (var k = 0u; k < 4u; k++) {
        let s1 = r[k] + i[k];
        let c1 = select(0u, 1u, s1 < i[k]);
        let s2 = s1 + carry;
        let c2 = select(0u, 1u, s2 < s1);
        r[k] = s2;
        carry = c1 + c2;
    }
    return vec4<u32>(r[0], r[1], r[2], r[3]);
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
// CHUNK draws from states[a.x + chunk] (the state before its first), the increment c.
const CHUNK: u32 = 64u;

@compute @workgroup_size(64)
fn grain_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = npix();
    let first = gid.x * CHUNK;
    if 2u * first >= n { return; }
    var s = states[op.a.x + gid.x];
    for (var k = 0u; k < CHUNK; k++) {
        let d = first + k;
        if 2u * d >= n { break; }
        s = pcg_step(s, op.c);
        let v = pcg_out(s);
        grain[2u * d] = f32(v.x >> 8u) * (1.0 / 16777216.0);
        if 2u * d + 1u < n {
            grain[2u * d + 1u] = f32(v.y >> 8u) * (1.0 / 16777216.0);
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
fn warped(y: u32, x: u32, dy: f32, dx: f32) -> u32 {
    let yy = u32(clamp(round(f32(y) + dy), 0.0, f32(fr.size.y - 1u)));
    let xx = u32(clamp(round(f32(x) + dx), 0.0, f32(fr.size.x - 1u)));
    return yy * fr.size.x + xx;
}

// the ink of one sketch stroke (pass a.x): its wobble's grids a.y, a.z (c.x columns, row table c.y, column table c.z),
// its pressure's b.x (c.w columns, tables a.w, b.w: `noise`), the grain when b.y, the flags' half b.z
@compute @workgroup_size(16, 16)
fn stroke(@builtin(global_invocation_id) id: vec3<u32>) {
    if !inside(id) { return; }
    let i = at(id);
    let dy = keep(noise(vec4<u32>(op.a.y, op.c.x, op.c.y, op.c.z), id.y, id.x) * fr.px.x);
    let dx = keep(noise(vec4<u32>(op.a.z, op.c.x, op.c.y, op.c.z), id.y, id.x) * fr.px.x);
    let src = flags[op.b.z * npix() + warped(id.y, id.x, dy, dx)];
    var a = select(0.0, 1.0, (src & LINES) != 0u);
    if fr.misc.w != 0u {
        let xs = f32(id.x) + dx;
        let ys = f32(id.y) + dy;
        let v = select(xs - ys, xs + ys, op.a.x % 2u == 0u);
        let u = div(v, fr.hatch.x);
        let on = abs(u - round(u)) * fr.hatch.y < fr.px.w && (src & SHADOW) != 0u;
        a = max(a, select(0.0, 1.0, on) * 0.6);
    }
    let p = noise(vec4<u32>(op.b.x, op.c.w, op.a.w, op.b.w), id.y, id.x);
    a *= keep(fr.px.y * (0.8 + keep(0.2 * p)));
    if op.b.y != 0u {
        a *= 1.0 - keep(fr.hatch.z * grain[i]);
    }
    ink[i] = 1.0 - keep((1.0 - ink[i]) * (1.0 - a));
}

// one dense pass (a.x) of close strokes at the angle (f.x, f.y) = (cos, sin): its wobble's grids a.y, a.z (c as a
// stroke's), the grain when b.y, the flags' half b.z; nothing when no pixel is dense
@compute @workgroup_size(16, 16)
fn dense(@builtin(global_invocation_id) id: vec3<u32>) {
    if !inside(id) || atomicLoad(&found[0]) == 0u { return; }
    let i = at(id);
    let dy = keep(noise(vec4<u32>(op.a.y, op.c.x, op.c.y, op.c.z), id.y, id.x) * fr.px.x);
    let dx = keep(noise(vec4<u32>(op.a.z, op.c.x, op.c.y, op.c.z), id.y, id.x) * fr.px.x);
    let src = flags[op.b.z * npix() + warped(id.y, id.x, dy, dx)];
    let xs = f32(id.x) + dx;
    let ys = f32(id.y) + dy;
    let u = div(keep(xs * op.f.x) + keep(ys * op.f.y), fr.hatch.w);
    let on = abs(u - round(u)) * fr.hatch.w < fr.dense.x && (src & DENSE) != 0u;
    var a = select(0.0, 0.8, on);
    if op.b.y != 0u {
        a *= 1.0 - keep(fr.hatch.z * grain[i]);
    }
    ink[i] = 1.0 - keep((1.0 - ink[i]) * (1.0 - a));
}

// ------------------------------------------------------------------------------------------------ the frame
// _vector_slots and _flat: a flat fill's pass pixel, the outline over the inner lines over the tones' fills (flat, lit
// or in shadow, drawn: the band the texture's brightness picks, the last only for texels greyer than `grey`; cel: times
// the texture)
fn filled(i: u32) -> vec3<f32> {
    let word = flags[fr.fill.z * npix() + i];
    if (word & DOUT) != 0u { return fr.line.rgb; }
    if (word & DIN) != 0u && (word & DCOV) != 0u { return fr.inner.rgb; }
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
        band = select(1u, 0u, (word & LIT) != 0u);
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

fn drawn(i: u32) -> vec3<f32> {
    if fr.fill.x != 0u {
        return filled(i);
    }
    return fr.paper.rgb + keep3(fr.pen.rgb * ink[i]);
}

fn type_byte(i: u32) -> u32 {
    return (typeb[i >> 2u] >> (8u * (i & 3u))) & 255u;
}

// compose_vector's box down (numpy's order: ((p00 + p01) + p10) + p11, over 4), the type laid over it, 8 bits
@compute @workgroup_size(16, 16)
fn finish(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= fr.size.z || id.y >= fr.size.w { return; }
    let i = (2u * id.y) * fr.size.x + 2u * id.x;
    var c = ((drawn(i) + drawn(i + 1u)) + drawn(i + fr.size.x)) + drawn(i + fr.size.x + 1u);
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
