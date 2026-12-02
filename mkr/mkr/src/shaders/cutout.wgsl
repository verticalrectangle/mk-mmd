// The vector look's construction-paper cut-out (cutout_gpu.rs; mkmmd.core.cutout is the reference): the look's flat
// fills from the passes, the scissors' cut, the rim, the drop shadow and the pieces laid far to near, each with its
// shadow, then boxed down to the frame and written as 8-bit RGBA. The float steps are numpy's (float32, in its order).
//
// Coordinates: `pass` pixels are the passes' (twice the frame's size); `box` pixels are the figure's box (Frame.bbox),
// where every buffer but the passes, the lit mask and the frame lives; an Op's window is in box pixels (or pass pixels
// for the lit mask, frame pixels for the finish).

struct Frame {
    bg: vec4<f32>,
    rim: vec4<f32>,
    shc: vec4<f32>,
    size: vec4<u32>,   // pass w, pass h, frame w, frame h
    bbox: vec4<u32>,   // box x0, y0, w, h in pass pixels
    misc: vec4<u32>,   // the pieces' sheet's width, has tex, has type, the least lit shade byte
    misc2: vec4<u32>,  // material ids, box capacity (the second half of the mask and blur buffers), pass pixels,
                       // a look that tucks (1; 0 not)
    fl: vec4<f32>,     // rough px (float32), grain, tuck metres
}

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
    win: vec4<u32>,    // x0, y0, x1, y1 (end excluded)
    a: vec4<i32>,
    b: vec4<i32>,
    f: vec4<f32>,
}

const NONE: u32 = 0xffffffffu;
const PAD: u32 = 64u;
const FLAT: u32 = 0u;
const LIT: u32 = 1u;

@group(0) @binding(0) var<uniform> fr: Frame;
@group(0) @binding(1) var<storage, read> idb: array<u32>;
@group(0) @binding(2) var<storage, read> shadeb: array<u32>;
@group(0) @binding(3) var<storage, read> texb: array<u32>;
@group(0) @binding(4) var<storage, read> typeb: array<u32>;
@group(0) @binding(5) var<storage, read> idinfo: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read> tones: array<Tone>;
@group(0) @binding(7) var<storage, read> colors: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> steps: array<u32>;
@group(0) @binding(9) var<storage, read> units: array<f32>;
@group(0) @binding(10) var<storage, read_write> lit: array<u32>;
@group(0) @binding(11) var<storage, read> sgrid: array<f32>;
@group(0) @binding(12) var<storage, read> saxes: array<vec2<u32>>;
@group(0) @binding(13) var<storage, read> fgrid: array<f32>;
@group(0) @binding(14) var<storage, read> faxes: array<vec2<u32>>;
@group(0) @binding(15) var<storage, read> noises: array<vec4<u32>>;
@group(0) @binding(16) var<storage, read_write> wsrc: array<u32>;
@group(0) @binding(17) var<storage, read_write> pw: array<u32>;
@group(0) @binding(18) var<storage, read_write> texf: array<f32>;
@group(0) @binding(19) var<storage, read_write> pic: array<vec4<f32>>;
@group(0) @binding(20) var<storage, read_write> mask: array<u32>;
@group(0) @binding(21) var<storage, read_write> srcb: array<u32>;
@group(0) @binding(22) var<storage, read_write> stamp: array<u32>;
@group(0) @binding(23) var<storage, read_write> sbuf: array<f32>;
@group(0) @binding(24) var<storage, read_write> bboxes: array<atomic<u32>>;
@group(0) @binding(25) var<storage, read_write> out8: array<u32>;
// a look that tucks (fr.misc2.w; fl.z its metres): the depth pass (float32 metres a pass pixel), the shadows' carried
// depth
@group(0) @binding(26) var<storage, read> depthb: array<f32>;
@group(0) @binding(27) var<storage, read_write> wbuf: array<f32>;
// and per box pixel 1 + the place in the order of the piece whose colour lies there, and the depth that colour carries
@group(0) @binding(28) var<storage, read_write> topb: array<u32>;
@group(0) @binding(29) var<storage, read_write> ztopb: array<f32>;
// each group's `nearer` (metres, float32), taken off the depths a look that tucks compares
@group(0) @binding(30) var<storage, read> biasb: array<f32>;

var<immediate> op: Op;

// ------------------------------------------------------------------------------------------------ the passes
fn byte_at(i: u32, which: u32) -> u32 {
    switch which {
        case 0u: { return (shadeb[i >> 2u] >> (8u * (i & 3u))) & 255u; }
        case 1u: { return (texb[i >> 2u] >> (8u * (i & 3u))) & 255u; }
        default: { return (typeb[i >> 2u] >> (8u * (i & 3u))) & 255u; }
    }
}

// every id is one the tables hold: cutout.rs (Plan::new) stops on one they do not, as the CPU look does
fn id_at(i: u32) -> u32 {
    return (idb[i >> 1u] >> (16u * (i & 1u))) & 0xffffu;
}

fn group_at(i: u32) -> u32 {
    return idinfo[id_at(i)].x;
}



fn is_lit(i: u32) -> bool {
    return lit[i] != 0u;
}

// _vector_slots and _flat: a pass pixel's fill colour
fn flat(i: u32) -> vec3<f32> {
    let id = id_at(i);
    if id == 0u {
        return fr.bg.rgb;
    }
    let t = tones[idinfo[id].y];
    var band = 0u;
    var tc = vec3<u32>(0u);
    if fr.misc.y != 0u {
        tc = vec3<u32>(byte_at(3u * i, 1u), byte_at(3u * i + 1u, 1u), byte_at(3u * i + 2u, 1u));
    }
    let c = vec3<f32>(units[tc.x], units[tc.y], units[tc.z]);
    if t.kind == FLAT {
        band = 0u;
    } else if t.kind == LIT {
        band = select(1u, 0u, is_lit(i));
    } else {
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

// ------------------------------------------------------------------------------------------------ rounding
// A product rounded to float32 before what it is added to, as numpy rounds it: the driver may fuse a multiply and an
// add into one fma, rounded once, and a scissors' cut that falls exactly between two pixels then goes the other way.
// A select on a uniform it cannot know (fl.w is always 0) keeps the product apart.
fn keep(x: f32) -> f32 {
    return select(x, 0.0, fr.fl.w != 0.0);
}

fn keep3(x: vec3<f32>) -> vec3<f32> {
    return select(x, vec3<f32>(0.0), fr.fl.w != 0.0);
}

// ------------------------------------------------------------------------------------------------ the noise
// crayon.noise: the grid blended along y, then along x (rows[:, ix] * (1 - fx) + rows[:, ix + 1] * fx)
fn blend(a: f32, b: f32, f: f32) -> f32 {
    return keep(a * (1.0 - f)) + keep(b * f);
}

fn snoise(n: u32, y: u32, x: u32) -> f32 {
    let d = noises[n];
    let ty = saxes[d.z + y];
    let tx = saxes[d.w + x];
    let fy = bitcast<f32>(ty.y);
    let fx = bitcast<f32>(tx.y);
    let g0 = d.x + ty.x * d.y + tx.x;
    let g1 = g0 + d.y;
    return blend(blend(sgrid[g0], sgrid[g1], fy), blend(sgrid[g0 + 1u], sgrid[g1 + 1u], fy), fx);
}

fn fnoise(n: u32, y: u32, x: u32) -> f32 {
    let d = noises[n];
    let ty = faxes[d.z + y];
    let tx = faxes[d.w + x];
    let fy = bitcast<f32>(ty.y);
    let fx = bitcast<f32>(tx.y);
    let g0 = d.x + ty.x * d.y + tx.x;
    let g1 = g0 + d.y;
    return blend(blend(fgrid[g0], fgrid[g1], fy), blend(fgrid[g0 + 1u], fgrid[g1 + 1u], fy), fx);
}

// crayon.fibres' sum (`amount` of the mottle, the fibres and the fine grain)
fn fibre_sum(amount: f32, mottle: f32, fib: f32, fine: f32) -> f32 {
    return 1.0 + keep(amount * (keep(0.035 * mottle) + keep(0.06 * fib) + keep(0.03 * fine)));
}

// crayon.fibres: the background's sheet (noises 0..3, `grain` of it), at a pass pixel
fn sheet(y: u32, x: u32) -> f32 {
    return fibre_sum(fr.fl.y, snoise(0u, y, x), snoise(1u, y, x) * snoise(2u, y, x), snoise(3u, y, x));
}

fn background(y: u32, x: u32) -> vec3<f32> {
    return fr.bg.rgb * sheet(y, x);
}

// ------------------------------------------------------------------------------------------------ helpers
fn in_win(x: i32, y: i32) -> bool {
    return x >= i32(op.win.x) && y >= i32(op.win.y) && x < i32(op.win.z) && y < i32(op.win.w);
}

fn at(id: vec3<u32>) -> vec2<u32> {
    return id.xy + op.win.xy;
}

fn inside(p: vec2<u32>) -> bool {
    return p.x < op.win.z && p.y < op.win.w;
}

fn bi(p: vec2<u32>) -> u32 {
    return p.y * fr.bbox.z + p.x;
}

// ------------------------------------------------------------------------------------------------ the lit mask
// The shade pass's lit pixels (the least lit byte or more), opened and closed: dilate_round(m, 2)'s octagon (|dx|,
// |dy| <= 2, |dx| + |dy| <= 3) eroded, dilated, dilated, eroded, what lies outside the pass counting for nothing. Only
// where the pieces' colours are read from (the box): a workgroup a tile of the passes (win.xy: the box's first), the
// tile and the 8 px the four steps reach round it held a bit a pixel, a word a row (a row's ends wrong only as deep
// as the steps reach, the tile itself exact).
var<workgroup> lta: array<atomic<u32>, 32>;
var<workgroup> ltb: array<atomic<u32>, 32>;

fn lt_load(which: u32, row: u32) -> u32 {
    if which == 0u { return atomicLoad(&lta[row]); }
    return atomicLoad(&ltb[row]);
}

fn lt_store(which: u32, row: u32, v: u32) {
    if which == 0u { atomicStore(&lta[row], v); } else { atomicStore(&ltb[row], v); }
}

// the bits of the region's row `row` (from pass pixel o) inside the pass
fn pass_bits(o: vec2<i32>, row: i32) -> u32 {
    let y = o.y + row;
    if y < 0 || y >= i32(fr.size.y) { return 0u; }
    let lo = max(-o.x, 0);
    let hi = min(i32(fr.size.x) - o.x, 32);
    if hi <= lo { return 0u; }
    let upto = select((1u << u32(hi)) - 1u, 0xffffffffu, hi >= 32);
    return upto & ~((1u << u32(lo)) - 1u);
}

@compute @workgroup_size(16, 16)
fn lit_tile(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t0 = vec2<i32>((wg.xy + op.win.xy) * 16u);
    let o = t0 - 8;
    if li < 32u { atomicStore(&lta[li], 0u); }
    workgroupBarrier();
    for (var k = li; k < 1024u; k += 256u) {
        let p = o + vec2<i32>(i32(k % 32u), i32(k / 32u));
        if p.x >= 0 && p.y >= 0 && p.x < i32(fr.size.x) && p.y < i32(fr.size.y)
           && byte_at(u32(p.y) * fr.size.x + u32(p.x), 0u) >= fr.misc.w {
            atomicOr(&lta[k / 32u], 1u << (k % 32u));
        }
    }
    workgroupBarrier();
    for (var step = 0u; step < 4u; step++) {
        if li < 32u {
            // an erosion is the dilation of what is not lit, the pass's outside left out of both
            let erode = step == 0u || step == 3u;
            var v = 0u;
            for (var dy = -2; dy <= 2; dy++) {
                let row = i32(li) + dy;
                if row < 0 || row >= 32 { continue; }
                var m = lt_load(step % 2u, u32(row));
                m = select(m, ~m, erode) & pass_bits(o, row);
                v |= m | (m << 1u) | (m >> 1u);
                if abs(dy) < 2 { v |= (m << 2u) | (m >> 2u); }
            }
            lt_store(1u - step % 2u, li, select(v, ~v, erode) & pass_bits(o, i32(li)));
        }
        workgroupBarrier();
    }
    let p = t0 + vec2<i32>(i32(li % 16u), i32(li / 16u));
    let b = vec2<i32>(fr.bbox.xy);
    if all(p >= b) && all(p < b + vec2<i32>(fr.bbox.zw)) {
        lit[u32(p.y) * fr.size.x + u32(p.x)] = (lt_load(0u, li / 16u + 8u) >> (li % 16u + 8u)) & 1u;
    }
}

// ------------------------------------------------------------------------------------------------ the figure's box
// the pieces' sheet (crayon.fibres, noises 8..11, the whole of it) over the box and its pad
@compute @workgroup_size(16, 16)
fn paper_sheet(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = at(id);
    if !inside(p) { return; }
    let fib = fnoise(9u, p.y, p.x) * fnoise(10u, p.y, p.x);
    texf[p.y * fr.misc.x + p.x] = fibre_sum(1.0, fnoise(8u, p.y, p.x), fib, fnoise(11u, p.y, p.x));
}

// _warped: each box pixel takes the pass pixel the scissors' wander (noises 4, 5 for dy, 6, 7 for dx) puts there; the
// box of each piece once cut, gathered per tile (workgroup) first: a tile's own box of each group its pixels hold
// (open addressing on the group, at most 256 of 512 slots), then once per tile and group into the global boxes (the
// same integers as an atomic a pixel, without a piece's pixels contending for its four addresses)
var<workgroup> wb_key: array<atomic<u32>, 512>;       // a group (0: a free slot)
var<workgroup> wb_box: array<atomic<u32>, 2048>;      // per slot: x0, y0, x1, y1

fn wb_slot(g: u32) -> u32 {
    var s = (g * 2654435761u) >> 23u;
    loop {
        let r = atomicCompareExchangeWeak(&wb_key[s], 0u, g);
        if r.exchanged || r.old_value == g {
            return s;
        }
        if r.old_value != 0u {
            s = (s + 1u) & 511u;
        }
    }
    return s;
}

@compute @workgroup_size(16, 16)
fn warp(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    for (var s = li; s < 512u; s += 256u) {
        atomicStore(&wb_key[s], 0u);
        atomicStore(&wb_box[4u * s], NONE);
        atomicStore(&wb_box[4u * s + 1u], NONE);
        atomicStore(&wb_box[4u * s + 2u], 0u);
        atomicStore(&wb_box[4u * s + 3u], 0u);
    }
    workgroupBarrier();
    let p = at(id);
    if inside(p) {
        let rough = fr.fl.x;
        let dy = keep((keep(0.7 * fnoise(4u, p.y, p.x)) + keep(0.3 * fnoise(5u, p.y, p.x))) * rough);
        let dx = keep((keep(0.7 * fnoise(6u, p.y, p.x)) + keep(0.3 * fnoise(7u, p.y, p.x))) * rough);
        let yy = u32(clamp(round(f32(p.y) + dy), 0.0, f32(fr.bbox.w - 1u)));
        let xx = u32(clamp(round(f32(p.x) + dx), 0.0, f32(fr.bbox.z - 1u)));
        let s = (fr.bbox.y + yy) * fr.size.x + fr.bbox.x + xx;
        let i = bi(p);
        wsrc[i] = s;
        let g = group_at(s);
        pw[i] = g;
        if g > 0u {
            let k = 4u * wb_slot(g);
            atomicMin(&wb_box[k], p.x);
            atomicMin(&wb_box[k + 1u], p.y);
            atomicMax(&wb_box[k + 2u], p.x);
            atomicMax(&wb_box[k + 3u], p.y);
        }
    }
    workgroupBarrier();
    for (var s = li; s < 512u; s += 256u) {
        let g = atomicLoad(&wb_key[s]);
        if g != 0u {
            atomicMin(&bboxes[4u * g], atomicLoad(&wb_box[4u * s]));
            atomicMin(&bboxes[4u * g + 1u], atomicLoad(&wb_box[4u * s + 1u]));
            atomicMax(&bboxes[4u * g + 2u], atomicLoad(&wb_box[4u * s + 2u]));
            atomicMax(&bboxes[4u * g + 3u], atomicLoad(&wb_box[4u * s + 3u]));
        }
    }
}

// the background's paper under the figure
@compute @workgroup_size(16, 16)
fn pic_init(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = at(id);
    if !inside(p) { return; }
    pic[bi(p)] = vec4<f32>(background(fr.bbox.y + p.y, fr.bbox.x + p.x), 0.0);
    if fr.misc2.w != 0u {
        topb[bi(p)] = 0u;
        ztopb[bi(p)] = 0.0;
    }
}

// the figure's mask (a.x 0) or piece a.x's (with the colours it starts from: its own pixels), into the first half
@compute @workgroup_size(16, 16)
fn mask_init(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = at(id);
    if !inside(p) { return; }
    let i = bi(p);
    let g = u32(op.a.x);
    let m = select(pw[i] > 0u, pw[i] == g, g > 0u);
    mask[i] = select(0u, 1u, m);
    if g > 0u {
        srcb[i] = select(NONE, i, m);
        stamp[i] = select(NONE, 0u, m);
    }
}

fn half(which: i32) -> u32 {
    return select(0u, fr.misc2.y, which != 0);
}

// shotstyle.dilate's square: a.x px along x (a.y 0) or y (a.y 1), from half a.z into the other, inside the window
@compute @workgroup_size(16, 16)
fn dil_square(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = at(id);
    if !inside(p) { return; }
    let src0 = half(op.a.z);
    let dst0 = half(1 - op.a.z);
    var hit = false;
    for (var k = -op.a.x; k <= op.a.x; k++) {
        let x = i32(p.x) + select(0, k, op.a.y == 0);
        let y = i32(p.y) + select(k, 0, op.a.y == 0);
        if in_win(x, y) && mask[src0 + u32(y) * fr.bbox.z + u32(x)] != 0u {
            hit = true;
            break;
        }
    }
    mask[dst0 + bi(p)] = select(0u, 1u, hit);
}

// dilate_round's step of a cross, from half a.z into the other, inside the window
@compute @workgroup_size(16, 16)
fn dil_cross(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = at(id);
    if !inside(p) { return; }
    let src0 = half(op.a.z);
    let dst0 = half(1 - op.a.z);
    let x = i32(p.x);
    let y = i32(p.y);
    var hit = mask[src0 + bi(p)] != 0u;
    var d = array<vec2<i32>, 4>(vec2<i32>(1, 0), vec2<i32>(-1, 0), vec2<i32>(0, 1), vec2<i32>(0, -1));
    for (var k = 0; k < 4; k++) {
        let q = vec2<i32>(x, y) + d[k];
        if in_win(q.x, q.y) && mask[src0 + u32(q.y) * fr.bbox.z + u32(q.x)] != 0u {
            hit = true;
        }
    }
    mask[dst0 + bi(p)] = select(0u, 1u, hit);
}

// _spread's step in direction (a.x, a.y), sub-step a.z: a pixel of the grown piece (half b.x) without a colour takes
// its neighbour's, if that one had it before this sub-step
@compute @workgroup_size(16, 16)
fn spread(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = at(id);
    if !inside(p) { return; }
    let i = bi(p);
    if mask[half(op.b.x) + i] == 0u || stamp[i] != NONE { return; }
    let sx = i32(p.x) - op.a.x;
    let sy = i32(p.y) - op.a.y;
    if !in_win(sx, sy) { return; }
    let j = u32(sy) * fr.bbox.z + u32(sx);
    if stamp[j] < u32(op.a.z) {
        srcb[i] = srcb[j];
        stamp[i] = u32(op.a.z);
    }
}

// a mask (half b.x) shifted by (a.z, a.w) and that by the shadow's (a.x, a.y), in the window: what is boxed into a
// shadow, into the first half of the blur buffer; with b.y (a look that tucks) the depth the piece carries there too
@compute @workgroup_size(16, 16)
fn cast_mask(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = at(id);
    if !inside(p) { return; }
    let q = vec2<i32>(p) - op.a.xy;
    let r = q - op.a.zw;
    var v = 0.0;
    var z = 0.0;
    if in_win(q.x, q.y) && in_win(r.x, r.y) && mask[half(op.b.x) + u32(r.y) * fr.bbox.z + u32(r.x)] != 0u {
        v = 1.0;
        if op.b.y != 0 {
            z = carried(u32(r.y) * fr.bbox.z + u32(r.x));
        }
    }
    sbuf[bi(p)] = v;
    if op.b.y != 0 {
        wbuf[bi(p)] = z;
    }
}

// crayon.blur's box of b.x px each way along x (b.y 0) or y (b.y 1), the window's edges held, from half b.z to the other;
// with b.w the shadow's carried depth alike
@compute @workgroup_size(16, 16)
fn blur(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = at(id);
    if !inside(p) { return; }
    let src0 = half(op.b.z);
    let dst0 = half(1 - op.b.z);
    let r = op.b.x;
    var sum = 0.0;
    var wsum = 0.0;
    for (var k = -r; k <= r; k++) {
        var x = i32(p.x);
        var y = i32(p.y);
        if op.b.y == 0 {
            x = clamp(x + k, i32(op.win.x), i32(op.win.z) - 1);
        } else {
            y = clamp(y + k, i32(op.win.y), i32(op.win.w) - 1);
        }
        sum += sbuf[src0 + u32(y) * fr.bbox.z + u32(x)];
        if op.b.w != 0 {
            wsum += wbuf[src0 + u32(y) * fr.bbox.z + u32(x)];
        }
    }
    sbuf[dst0 + bi(p)] = sum / f32(2 * r + 1);
    if op.b.w != 0 {
        wbuf[dst0 + bi(p)] = wsum / f32(2 * r + 1);
    }
}

fn shade(c: vec3<f32>, a: f32) -> vec3<f32> {
    return keep3(c * (1.0 - a)) + keep3(fr.shc.rgb * a);
}

fn shadowed(c: vec3<f32>, i: u32) -> vec3<f32> {
    return shade(c, keep(op.f.x * sbuf[half(op.b.z) + i]));
}

// a look that tucks: the depth of the surface under box pixel j; the depth a piece carries to pixel j of its grown mask
// (its source pixel's, 0 where the spread did not reach); whether box pixel i is a surface of another piece than g
// nearer than depth `z` by more than the look's `tuck`. Every depth less its piece's `nearer`.
fn surf(j: u32) -> f32 {
    return depthb[wsrc[j]] - biasb[pw[j]];
}

fn carried(j: u32) -> f32 {
    let s = srcb[j];
    if s == NONE {
        return 0.0;
    }
    return surf(s);
}

fn tucks(i: u32, g: u32, z: f32) -> bool {
    return fr.misc2.w != 0u && pw[i] != g && pw[i] > 0u && surf(i) < z - fr.fl.z;
}

fn paper(p: vec2<u32>, oy: i32, ox: i32) -> f32 {
    let grain = fr.fl.y;
    return 1.0 + keep(grain * (texf[(p.y + u32(oy)) * fr.misc.x + p.x + u32(ox)] - 1.0));
}

// the figure's drop shadow (b.y: one, its blur in half b.z, alpha f.x) and its rim (b.w: one, the figure in half b.x,
// its paper at (a.x, a.y))
@compute @workgroup_size(16, 16)
fn figure(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = at(id);
    if !inside(p) { return; }
    let i = bi(p);
    var c = pic[i].rgb;
    if op.b.y != 0 {
        c = shadowed(c, i);
    }
    if op.b.w != 0 && mask[half(op.b.x) + i] != 0u {
        c = fr.rim.rgb * paper(p, op.a.x, op.a.y);
    }
    pic[i] = vec4<f32>(c, 0.0);
}

// a piece (b.w): its shadow on what is under it (b.y: one, blurred in half b.z, alpha f.x), then the piece itself where
// its grown mask (half b.x) is once lifted by (a.x, a.y), in its colours carried out to its margin, on its paper at
// (a.z, a.w). In a look that tucks neither lies on another piece's surface nearer than the depth they carry there, and
// the piece's place (1 + its place in the order: f.y's bits) and that depth are kept where its colour lies; the second
// pass (f.z one) lays its growth and shadow again where a piece laid after it covered them and lies farther there.
@compute @workgroup_size(16, 16)
fn piece(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = at(id);
    if !inside(p) { return; }
    let i = bi(p);
    let g = u32(op.b.w);
    let tuck = fr.misc2.w != 0u;
    let place = bitcast<u32>(op.f.y);
    let again = op.f.z != 0.0;
    var later = false;
    var zt = 0.0;
    if again {
        later = topb[i] > place;
        zt = ztopb[i];
    }
    var c = pic[i].rgb;
    if op.b.y != 0 {
        let s = sbuf[half(op.b.z) + i];
        var a = keep(op.f.x * s);
        if tuck {
            var caster = 0.0;
            if s > 0.0 {
                caster = wbuf[half(op.b.z) + i] / s;
            }
            if again {
                if !(later && zt > caster + fr.fl.z) {
                    a = 0.0;
                }
            } else if tucks(i, g, caster) {
                a = 0.0;
            }
        }
        c = shade(c, a);
    }
    let q = vec2<i32>(p) - op.a.xy;
    if in_win(q.x, q.y) {
        let j = u32(q.y) * fr.bbox.z + u32(q.x);
        if mask[half(op.b.x) + j] != 0u {
            var z = 0.0;
            if tuck {
                z = carried(j);
            }
            var lays = true;
            if again {
                lays = pw[i] != g && later && zt > z + fr.fl.z && z > 0.0;
            } else if tuck {
                lays = !tucks(i, g, z);
            }
            if lays {
                var s = srcb[j];
                if s == NONE { s = j; }
                c = flat(wsrc[s]) * paper(p, op.a.z, op.a.w);
                if tuck {
                    if !again {
                        topb[i] = place;
                    }
                    ztopb[i] = z;
                }
            }
        }
    }
    pic[i] = vec4<f32>(c, 0.0);
}

// ------------------------------------------------------------------------------------------------ the frame
// compose_vector's box down (numpy's order: ((p00 + p01) + p10) + p11, over 4), the type laid over it, 8 bits
fn composed(y: u32, x: u32) -> vec3<f32> {
    let b = fr.bbox;
    if x >= b.x && y >= b.y && x < b.x + b.z && y < b.y + b.w {
        return pic[(y - b.y) * b.z + (x - b.x)].rgb;
    }
    return background(y, x);
}

@compute @workgroup_size(16, 16)
fn finish(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = at(id);
    if !inside(p) { return; }
    let y = 2u * p.y;
    let x = 2u * p.x;
    var c = ((composed(y, x) + composed(y, x + 1u)) + composed(y + 1u, x)) + composed(y + 1u, x + 1u);
    c = c / 4.0;
    let o = p.y * fr.size.z + p.x;
    if fr.misc.z != 0u {
        let t = vec4<f32>(units[byte_at(4u * o, 2u)], units[byte_at(4u * o + 1u, 2u)], units[byte_at(4u * o + 2u, 2u)],
                          units[byte_at(4u * o + 3u, 2u)]);
        let a = clamp(t.w, 0.0, 1.0);
        c = keep3(c * (1.0 - a)) + keep3(t.rgb * a);
    }
    let v = vec3<u32>(keep3(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0) + 0.5);
    out8[o] = v.x | (v.y << 8u) | (v.z << 16u) | (255u << 24u);
}
