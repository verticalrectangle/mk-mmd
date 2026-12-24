// A picture made of coats laid on a page (sheet.rs says of what, sheet_gpu.rs records the passes). Goes after sketch.wgsl,
// whose masks, tones, exact arithmetic and random generator it draws with.
//
// The random fields are as large as the box of what they lie on, which only the GPU knows: `bound` and `bound_parts` find
// the boxes, `settle` their fields' places, `roll` draws them, each thread jumping to its own run of a generator's draws.
// Then `trace` draws each stroke's lines as bits, `near` finds the surface nearest the camera above and below a pixel, and
// `lay` lays the coats.

struct Sheet {
    count: vec4<u32>,       // coats, those of the drawing (0: none), entries of a cell's ramp, the passes given (a bit each)
    page: vec4<f32>,
    far: vec4<u32>,         // the drawing's margin about its box, the parts' about theirs, rows `near` looks at each way, glows
    reach: vec4<u32>,       // the passes' first planes for WORN .. OWN are fixed; the rolls of a coat's parts; words a plane; -
}

struct Coat {
    what: vec4<u32>,        // on, its pass (a drawing's: its first roll), channel, channel less it (NONE: none)
    how: vec4<u32>,         // paint, laid in the gap, part of the figure, form of the wax (0: solid)
    line: vec4<u32>,        // lines: marks' plane, blur px, whether the hatch leans the other way; key: grow px
    num: vec4<f32>,         // share, full, floor, px of wander
    rgb: vec4<f32>,         // the paint (on the figure); w: hatch px * sqrt 2 (0: none)
    off: vec4<f32>,         // the paint off the figure
    from_: vec4<f32>,       // a key's colours, w: its length squared
    to: vec4<f32>,
    wax: vec4<f32>,         // pressure, tooth, soft, strokes' pitch px
    drift: vec4<f32>,       // the drift's two, the body's two
    edge: vec4<f32>,        // where the form's edge begins and is whole; a ridge's gain and roughness; strokes' wander, -
}

// a generator and the fields it draws one after another
struct Roll {
    state: vec4<u32>,
    inc: vec4<u32>,
    cells: vec4<u32>,       // the kinds of cell of its fields (NONE: no more)
    at: vec4<u32>,          // where its first value goes in `values`, the box it lies on
    lean: vec4<f32>,        // cosine and sine of its strokes
}

struct Glow {
    color: vec4<f32>,       // and its share
    place: vec4<f32>,       // at, size
}

const NONE: u32 = 0xffffffffu;
const ON_SURFACES: u32 = 0u;
const ON_LINES: u32 = 1u;
const ON_PASS: u32 = 2u;
const ON_KEY: u32 = 3u;
const PAINT_TONES: u32 = 0u;
const PAINT_INKS: u32 = 1u;
const PAINT_OWN: u32 = 2u;
const PAINT_RGB: u32 = 3u;
const PAINT_REVERSED: u32 = 4u;
const PASS_KNOCK: u32 = 3u;
const PASS_SCREEN: u32 = 4u;

// more planes of `flags`: what a stroke is drawn from (lines, and shadow when it is hatched), as far as a stroke of it
// reaches, as far as that stroke's ink is looked for
const WORN: u32 = 17u;
const REACH: u32 = 18u;
const OWN: u32 = 19u;

@group(1) @binding(0) var<uniform> sh: Sheet;
@group(1) @binding(1) var<storage, read> coats: array<Coat>;
@group(1) @binding(2) var<storage, read> glows: array<Glow>;
// per material id: its part (a roll of each surfaces' coat), its ink
@group(1) @binding(3) var<storage, read> parts: array<vec2<u32>>;
@group(1) @binding(4) var<storage, read> inks: array<vec4<f32>>;
@group(1) @binding(5) var<storage, read> rolls: array<Roll>;
// multiplier and sum of n steps of the generator: n = 0, 16 .. 255 * 16, then n = 0, 4096, ..
@group(1) @binding(6) var<storage, read> jumps: array<vec4<u32>>;
// per kind of cell, the cells along n pixels
@group(1) @binding(7) var<storage, read> spans: array<u32>;
// per kind of cell, per pixel: the cell, its weight and the next's
@group(1) @binding(8) var<storage, read> ramps: array<vec4<u32>>;
@group(1) @binding(9) var<storage, read> tooth: array<f32>;
// box 0 the drawing's, then a part's each: left, top, right, bottom as found
@group(1) @binding(10) var<storage, read_write> found_boxes: array<atomic<u32>>;
// left, top, width, height with their margins
@group(1) @binding(11) var<storage, read_write> boxes: array<vec4<u32>>;
// four a roll: first value, columns, kind of cell, values
@group(1) @binding(12) var<storage, read_write> fields: array<vec4<u32>>;
@group(1) @binding(13) var<storage, read_write> values: array<f32>;
@group(1) @binding(14) var<storage, read_write> marks_of: array<u32>;
@group(1) @binding(15) var<storage, read_write> nearest: array<u32>;
@group(1) @binding(16) var<storage, read_write> pics: array<u32>;

// ------------------------------------------------------------------------------------------------- the boxes
var<workgroup> low: array<atomic<u32>, 2>;
var<workgroup> high: array<atomic<u32>, 2>;

// WORN, and the box round the lines and the surfaces
@compute @workgroup_size(8, 8)
fn bound(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) at: u32) {
    if at == 0u {
        atomicStore(&low[0], NONE);
        atomicStore(&low[1], NONE);
        atomicStore(&high[0], 0u);
        atomicStore(&high[1], 0u);
    }
    workgroupBarrier();
    if id.x < row_words() && id.y < fr.size.y {
        let i = id.y * row_words() + id.x;
        let lines = flags[plane(LINES) + i];
        let cover = flags[plane(COVER) + i];
        flags[plane(WORN) + i] = lines | select(0u, cover & ~flags[plane(LIT) + i], op.a.x != 0u);
        let v = lines | cover;
        if v != 0u {
            atomicMin(&low[0], 32u * id.x + firstTrailingBit(v));
            atomicMin(&low[1], id.y);
            atomicMax(&high[0], 32u * id.x + firstLeadingBit(v));
            atomicMax(&high[1], id.y);
        }
    }
    workgroupBarrier();
    if at == 0u && atomicLoad(&low[0]) != NONE {
        atomicMin(&found_boxes[0], atomicLoad(&low[0]));
        atomicMin(&found_boxes[1], atomicLoad(&low[1]));
        atomicMax(&found_boxes[2], atomicLoad(&high[0]));
        atomicMax(&found_boxes[3], atomicLoad(&high[1]));
    }
}

// the part a pixel shows (NONE: none)
fn part_at(x: i32, y: i32) -> u32 {
    if x < 0 || y < 0 || x >= i32(fr.size.x) || y >= i32(fr.size.y) { return NONE; }
    let v = idb[u32(y) * fr.size.x + u32(x)];
    return select(parts[v].x, NONE, v == 0u);
}

// each part's box, from the pixels at its edges
@compute @workgroup_size(8, 8)
fn bound_parts(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = i32(id.x);
    let y = i32(id.y);
    let g = part_at(x, y);
    if g == NONE { return; }
    let b = 4u * (1u + g);
    if part_at(x - 1, y) != g { atomicMin(&found_boxes[b], id.x); }
    if part_at(x, y - 1) != g { atomicMin(&found_boxes[b + 1u], id.y); }
    if part_at(x + 1, y) != g { atomicMax(&found_boxes[b + 2u], id.x); }
    if part_at(x, y + 1) != g { atomicMax(&found_boxes[b + 3u], id.y); }
}

fn span(kind: u32, n: u32) -> u32 {
    return spans[kind * (sh.count.z + 1u) + n];
}

// a box with its margin inside the passes (nothing: no width), and the places of the fields drawn on it: a thread a
// roll or a box
@compute @workgroup_size(64)
fn settle_boxes(@builtin(global_invocation_id) id: vec3<u32>) {
    let b = id.x;
    if b >= op.a.x { return; }
    let x0 = atomicLoad(&found_boxes[4u * b]);
    let y0 = atomicLoad(&found_boxes[4u * b + 1u]);
    if x0 == NONE {
        boxes[b] = vec4<u32>(0u);
        return;
    }
    let m = select(sh.far.y, sh.far.x, b == 0u);
    let lo = vec2<u32>(x0, y0) - min(vec2<u32>(x0, y0), vec2<u32>(m));
    let hi = min(vec2<u32>(atomicLoad(&found_boxes[4u * b + 2u]), atomicLoad(&found_boxes[4u * b + 3u])) + m + 1u, fr.size.xy);
    boxes[b] = vec4<u32>(lo, hi - lo);
}

@compute @workgroup_size(64)
fn settle_fields(@builtin(global_invocation_id) id: vec3<u32>) {
    let r = id.x;
    if r >= op.a.x { return; }
    let roll = rolls[r];
    let size = boxes[roll.at.y].zw;
    var at = roll.at.x;
    for (var k = 0u; k < 4u; k++) {
        let kind = roll.cells[k];
        var n = 0u;
        var cols = 0u;
        if kind != NONE && size.x > 0u {
            cols = span(kind, size.x);
            n = cols * span(kind, size.y);
        }
        fields[4u * r + k] = vec4<u32>(at, cols, kind, n);
        at += n;
    }
}

// ------------------------------------------------------------------------------------------------- the fields
// rng.uniform(-1, 1) as float32 of a 64-bit draw: its upper 53 bits less 2^52, over 2^52, rounded to even
fn spread(v: vec2<u32>) -> f32 {
    var lo = (v.x >> 11u) | (v.y << 21u);
    var hi = v.y >> 11u;
    let positive = (hi & 0x100000u) != 0u;
    if positive {
        hi &= 0xfffffu;
    } else {
        hi = 0x100000u - hi - select(0u, 1u, lo != 0u);
        lo = 0u - lo;
    }
    var lead = countLeadingZeros(hi);
    var top = 0u;
    var rest = 0u;
    if hi == 0u {
        if lo == 0u { return 0.0; }
        let z = countLeadingZeros(lo);
        lead = 32u + z;
        top = lo << z;
    } else {
        top = (hi << lead) | (lo >> (32u - lead));      // hi is under 2^21: lead is 11 or more
        rest = lo << lead;
    }
    let low = top & 0xffu;
    var m = top >> 8u;
    if low > 0x80u || (low == 0x80u && (rest != 0u || (m & 1u) != 0u)) { m += 1u; }
    let f = f32(m) * bitcast<f32>((127u - 12u - lead) << 23u);
    return select(-f, f, positive);
}

const STRIDE: u32 = 16u;        // draws a thread makes
const NEAR_JUMPS: u32 = 256u;   // jumps of STRIDE draws in the first table

fn jumped(state: vec4<u32>, inc: vec4<u32>, j: u32) -> vec4<u32> {
    let s = mad128(state, jumps[2u * j], vec4<u32>(0u));
    return mad128(inc, jumps[2u * j + 1u], s);
}

@compute @workgroup_size(64)
fn roll(@builtin(global_invocation_id) id: vec3<u32>) {
    let r = op.a.x + id.y;
    let first = fields[4u * r].x;
    let last = fields[4u * r + 3u];
    let n = last.x + last.w - first;
    let at = id.x * STRIDE;
    if at >= n { return; }
    let inc = rolls[r].inc;
    var s = jumped(rolls[r].state, inc, NEAR_JUMPS + id.x / NEAR_JUMPS);
    s = jumped(s, inc, id.x % NEAR_JUMPS);
    for (var k = 0u; k < STRIDE && at + k < n; k++) {
        s = pcg_step(s, inc);
        values[first + at + k] = spread(pcg_out(s));
    }
}

// a field's value at a pixel of its box: down its columns, then along (kind 0 as shotstyle._smooth_noise's matrix
// products are summed, the rest as crayon.noise)
fn field(f: vec4<u32>, x: u32, y: u32) -> f32 {
    let ty = ramps[f.z * sh.count.z + y];
    let tx = ramps[f.z * sh.count.z + x];
    let y0 = bitcast<f32>(ty.y);
    let y1 = bitcast<f32>(ty.z);
    let x0 = bitcast<f32>(tx.y);
    let x1 = bitcast<f32>(tx.z);
    let a = f.x + ty.x * f.y + tx.x;
    let b = a + f.y;
    if f.z == 0u {
        let t0 = fma(y1, values[b], keep(y0 * values[a]));
        let t1 = fma(y1, values[b + 1u], keep(y0 * values[a + 1u]));
        return fma(x1, t1, keep(x0 * t0));
    }
    let t0 = keep(values[a] * y0) + keep(values[b] * y1);
    let t1 = keep(values[a + 1u] * y0) + keep(values[b + 1u] * y1);
    return keep(t0 * x0) + keep(t1 * x1);
}

// ------------------------------------------------------------------------------------------------- the strokes
// where a hand drawing pixel (x, y) of the box takes it from: how far it wandered (down, across)
fn wander(c: Coat, x: u32, y: u32) -> vec2<f32> {
    return vec2<f32>(keep(field(fields[4u * c.what.y], x, y) * c.num.w), keep(field(fields[4u * c.what.y + 1u], x, y) * c.num.w));
}

fn drawn_from(b: vec4<u32>, x: u32, y: u32, d: vec2<f32>) -> vec2<u32> {
    let yy = u32(clamp(round(f32(y) + d.x), 0.0, f32(b.w - 1u)));
    let xx = u32(clamp(round(f32(x) + d.y), 0.0, f32(b.z - 1u)));
    return b.xy + vec2<u32>(xx, yy);
}

fn traced(c: Coat, b: vec4<u32>, px: u32, py: u32) -> bool {
    if !bit(REACH, px, py) { return false; }
    let x = px - b.x;
    let y = py - b.y;
    if px < b.x || py < b.y || x >= b.z || y >= b.w { return false; }
    let d = wander(c, x, y);
    let from_ = drawn_from(b, x, y, d);
    if bit(LINES, from_.x, from_.y) { return true; }
    if c.rgb.w == 0.0 || !bit(COVER, from_.x, from_.y) || bit(LIT, from_.x, from_.y) { return false; }
    let xs = f32(x) + d.y;
    let ys = f32(y) + d.x;
    let u = div(select(xs + ys, xs - ys, c.line.z != 0u), c.rgb.w);
    return abs(u - round(u)) < 0.2;
}

// the lines of coat a.x as its hand draws them
@compute @workgroup_size(32, 8)
fn trace(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_id) at: vec3<u32>) {
    let c = coats[op.a.x];
    if id.x < fr.size.x && id.y < fr.size.y && traced(c, boxes[0], id.x, id.y) {
        atomicOr(&gathered[at.y], 1u << at.x);
    }
    workgroupBarrier();
    if at.x == 0u && id.y < fr.size.y {
        marks_of[plane(c.line.x) + id.y * row_words() + (id.x >> 5u)] = atomicLoad(&gathered[at.y]);
    }
}

fn mark(p: u32, x: u32, y: u32) -> bool {
    return ((marks_of[p + y * row_words() + (x >> 5u)] >> (x & 31u)) & 1u) != 0u;
}

// how many of the marks x0 .. x1 of a row (inside the passes) are set
fn marks_in(row: u32, x0: u32, x1: u32) -> u32 {
    let w0 = x0 >> 5u;
    let w1 = x1 >> 5u;
    let first = 0xffffffffu << (x0 & 31u);
    let last = 0xffffffffu >> (31u - (x1 & 31u));
    if w0 == w1 { return countOneBits(marks_of[row + w0] & first & last); }
    var n = countOneBits(marks_of[row + w0] & first) + countOneBits(marks_of[row + w1] & last);
    for (var w = w0 + 1u; w < w1; w++) { n += countOneBits(marks_of[row + w]); }
    return n;
}

fn held(v: i32, n: u32) -> i32 {
    return clamp(v, 0, i32(n) - 1);
}

// a row's marks boxed r px each way twice (times (2r + 1)^2), what is past the box's ends taken as its ends
fn row_twice(p: u32, b: vec4<u32>, x: i32, y: i32, r: i32) -> u32 {
    let row = p + (b.y + u32(y)) * row_words();
    let n = i32(b.z);
    if x >= 2 * r && x + 2 * r < n {
        let c = b.x + u32(x);
        if marks_in(row, c - 2u * u32(r), c + 2u * u32(r)) == 0u { return 0u; }
        var s = 0u;
        for (var d = -r; d <= r; d++) { s += marks_in(row, u32(i32(c) + d - r), u32(i32(c) + d + r)); }
        return s;
    }
    var s = 0u;
    for (var d = -r; d <= r; d++) {
        let m = held(x + d, b.z);
        for (var e = -r; e <= r; e++) { s += select(0u, 1u, mark(p, b.x + u32(held(m + e, b.z)), b.y + u32(y))); }
    }
    return s;
}

// a coat's lines boxed r px each way, twice (crayon.blur): 1 deep inside a line, less toward its edge
fn ridge(c: Coat, b: vec4<u32>, ux: u32, uy: u32) -> f32 {
    let p = plane(c.line.x);
    let r = i32(c.line.y);
    let x = i32(ux);
    let y = i32(uy);
    var s = 0u;
    if y >= 2 * r && y + 2 * r < i32(b.w) {
        for (var d = -2 * r; d <= 2 * r; d++) { s += u32(2 * r + 1 - abs(d)) * row_twice(p, b, x, y + d, r); }
    } else {
        for (var d = -r; d <= r; d++) {
            let m = held(y + d, b.w);
            for (var e = -r; e <= r; e++) { s += row_twice(p, b, x, held(m + e, b.w), r); }
        }
    }
    let n = f32(2 * r + 1);
    return f32(s) / (n * n * n * n);
}

fn rise(a: f32, b: f32, x: f32) -> f32 {
    let u = clamp(div(x - a, max(b - a, 1e-6)), 0.0, 1.0);
    return keep(u * u) * (3.0 - 2.0 * u);
}

// what the tooth at pass pixel i takes of a wax pressed `press` hard
fn waxed(c: Coat, press: f32, i: u32) -> f32 {
    return rise(keep(1.0 - press) - c.wax.z, keep(1.0 - press) + c.wax.z, tooth[i]);
}

// how much of a coat of the drawing lies on a pass pixel
fn cover_drawn(c: Coat, px: u32, py: u32) -> f32 {
    let i = py * fr.size.x + px;
    if c.what.x == ON_SURFACES {
        if !bit(COVER, px, py) || bit(LINES, px, py) { return 0.0; }
        if c.how.w == 0u { return c.num.x; }
        let r = c.what.y + parts[idb[i]].x;
        let b = boxes[rolls[r].at.y];
        let x = px - b.x;
        let y = py - b.y;
        let at = keep(f32(x) * rolls[r].lean.x) + keep(f32(y) * rolls[r].lean.y);
        let u = div(at, c.wax.w) + keep(c.edge.z * field(fields[4u * r], x, y));
        let line = 1.0 - abs(2.0 * (u - floor(u)) - 1.0);
        var press = keep(c.wax.x * (c.drift.z + keep(c.drift.w * rise(c.edge.x, c.edge.y, line))));
        press = keep(press * (c.drift.x + keep(c.drift.y * field(fields[4u * r + 1u], x, y))));
        return keep((1.0 - c.wax.y) + c.wax.y * waxed(c, press, i)) * c.num.x;
    }
    if !bit(REACH, px, py) { return 0.0; }
    let b = boxes[0];
    let x = px - b.x;
    let y = py - b.y;
    if px < b.x || py < b.y || x >= b.z || y >= b.w { return 0.0; }
    if c.how.w == 0u { return select(0.0, c.num.x, mark(plane(c.line.x), px, py)); }
    let deep = ridge(c, b, x, y);
    if deep == 0.0 { return 0.0; }
    let r = 4u * c.what.y;
    let inside = rise(c.edge.x, c.edge.y, deep + keep(c.edge.w * field(fields[r + 2u], x, y)));
    if inside == 0.0 { return 0.0; }
    var press = keep(c.wax.x * (c.drift.x + keep(c.drift.y * field(fields[r + 3u], x, y))));
    press = keep(press * (c.drift.z + keep(c.drift.w * min(keep(deep * c.edge.z), 1.0))));
    return keep(inside * ((1.0 - c.wax.y) + keep(c.wax.y * waxed(c, press, i)))) * c.num.x;
}

// ------------------------------------------------------------------------------------------------- the inks
// 1 + the row of the surface nearest the camera of those far.z px above and below (0: none)
@compute @workgroup_size(8, 8)
fn near(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= fr.size.x || id.y >= fr.size.y || !bit(OWN, id.x, id.y) { return; }
    let k = sh.far.z;
    var best = 0u;
    var z = 0.0;
    for (var y = id.y - min(k, id.y); y <= min(id.y + k, fr.size.y - 1u); y++) {
        let i = y * fr.size.x + id.x;
        if idb[i] != 0u && (best == 0u || depthb[i] < z) {
            best = y + 1u;
            z = depthb[i];
        }
    }
    nearest[id.y * fr.size.x + id.x] = best;
}

// the ink of the surface nearest the camera round a pass pixel
fn ink_at(p: vec2<u32>) -> vec3<f32> {
    if arrayLength(&inks) < 2u { return inks[0].rgb; }
    let k = sh.far.z;
    var id = 0u;
    var z = 0.0;
    for (var x = p.x - min(k, p.x); x <= min(p.x + k, fr.size.x - 1u); x++) {
        let row = nearest[p.y * fr.size.x + x];
        if row == 0u { continue; }
        let i = (row - 1u) * fr.size.x + x;
        if id == 0u || depthb[i] < z {
            id = idb[i];
            z = depthb[i];
        }
    }
    return inks[parts[id].y].rgb;
}

// ------------------------------------------------------------------------------------------------- the frame
fn under(c: vec3<f32>, paint: vec3<f32>, a: f32) -> vec3<f32> {
    return keep3(c * (1.0 - a)) + keep3(paint * a);
}

fn drawing_at(page: vec3<f32>, px: u32, py: u32) -> vec3<f32> {
    var c = page;
    for (var k = 0u; k < sh.count.y; k++) {
        let coat = coats[k];
        let a = cover_drawn(coat, px, py);
        if a == 0.0 { continue; }
        var paint = coat.rgb.rgb;
        if coat.how.x == PAINT_TONES {
            paint = toned(px, py);
        } else if coat.how.x == PAINT_INKS {
            let b = boxes[0];
            paint = ink_at(drawn_from(b, px - b.x, py - b.y, wander(coat, px - b.x, py - b.y)));
        }
        c = under(c, paint, a);
    }
    return c;
}

fn page_at(x: u32, y: u32) -> vec3<f32> {
    var c = sh.page.rgb;
    let p = (vec2<f32>(f32(x), f32(y)) + 0.5) / vec2<f32>(fr.size.zw);
    for (var k = 0u; k < sh.far.w; k++) {
        let g = glows[k];
        let d = (p - g.place.xy) / g.place.zw;
        c += (g.color.rgb - c) * (exp(-(d.x * d.x + d.y * d.y)) * g.color.w);
    }
    return c;
}

// a pass at a frame pixel: straight RGBA, 0 where the job drew none
fn pass_at(p: u32, o: u32) -> vec4<f32> {
    if ((sh.count.w >> p) & 1u) == 0u { return vec4<f32>(0.0); }
    let v = pics[p * fr.size.z * fr.size.w + o];
    return vec4<f32>(units[v & 255u], units[(v >> 8u) & 255u], units[(v >> 16u) & 255u], units[v >> 24u]);
}

// how far a pass pixel's colour is a key's
fn keyed(c: Coat, x: u32, y: u32) -> f32 {
    let v = pass_at(c.what.y, y * fr.size.z + x);
    let share = clamp(dot(v.rgb - c.from_.rgb, c.to.rgb - c.from_.rgb) / c.from_.w, 0.0, 1.0);
    return clamp(v.w / c.num.y, 0.0, 1.0) * clamp((share - c.num.z) / (1.0 - c.num.z), 0.0, 1.0);
}

fn cover_frame(c: Coat, x: u32, y: u32) -> f32 {
    let o = y * fr.size.z + x;
    if c.what.x == ON_KEY {
        if ((sh.count.w >> c.what.y) & 1u) == 0u { return 0.0; }
        let g = c.line.x;
        var a = 0.0;
        for (var v = y - min(g, y); v <= min(y + g, fr.size.w - 1u); v++) {
            for (var u = x - min(g, x); u <= min(x + g, fr.size.z - 1u); u++) { a = max(a, keyed(c, u, v)); }
        }
        return a * c.num.x;
    }
    var v = pass_at(c.what.y, o);
    if c.what.y == PASS_KNOCK { v = max(v, pass_at(PASS_SCREEN, o)); }
    var a = v[c.what.z];
    if c.what.w != NONE { a -= v[c.what.w]; }
    return clamp(a / c.num.y, 0.0, 1.0) * c.num.x;
}

@compute @workgroup_size(16, 16)
fn lay(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= fr.size.z || id.y >= fr.size.w { return; }
    let page = page_at(id.x, id.y);
    var c = page;
    if sh.count.y > 0u {
        let x = 2u * id.x;
        let y = 2u * id.y;
        c = ((drawing_at(page, x, y) + drawing_at(page, x + 1u, y)) + drawing_at(page, x, y + 1u)) + drawing_at(page, x + 1u, y + 1u);
        c = c / 4.0;
    }
    let o = id.y * fr.size.z + id.x;
    var figure = 0.0;
    for (var k = sh.count.y; k < sh.count.x; k++) {
        let coat = coats[k];
        var a = cover_frame(coat, id.x, id.y);
        if coat.how.y != 0u { a = min(a, 1.0 - figure); }
        if a == 0.0 { continue; }
        var paint = coat.rgb.rgb;
        if coat.how.x == PAINT_OWN {
            paint = pass_at(coat.what.y, o).rgb;
        } else if coat.how.x == PAINT_REVERSED {
            paint = keep3(paint * figure) + keep3(coat.off.rgb * (1.0 - figure));
        }
        if coat.how.y != 0u {
            c += keep3((paint - page) * a);
        } else {
            c = under(c, paint, a);
        }
        if coat.how.z != 0u { figure = clamp(figure + a, 0.0, 1.0); }
    }
    let v = vec3<u32>(keep3(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0) + 0.5);
    out8[o] = v.x | (v.y << 8u) | (v.z << 16u) | (255u << 24u);
}
