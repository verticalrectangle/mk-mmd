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
                       // words of a tile's groups (tpres)
    fl: vec4<f32>,     // rough px (float32), grain, tuck metres
    misc3: vec4<u32>,  // a look that tucks (1; 0 not), its pieces laid step by step (the places kept: 1; 0 not)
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
@group(0) @binding(26) var<storage, read_write> tuni: array<u32>;
@group(0) @binding(27) var<storage, read_write> tpres: array<u32>;
// a look that tucks (fr.misc3.x; fl.z its metres): the depth pass (float32 metres a pass pixel); laid step by step the
// shadows' carried depth, and per box pixel 1 + the place in the order of the piece whose colour lies there and the
// depth that colour carries; each group's `nearer` (metres, float32), taken off the depths a look that tucks compares
@group(0) @binding(28) var<storage, read> depthb: array<f32>;
@group(0) @binding(29) var<storage, read_write> wbuf: array<f32>;
@group(0) @binding(30) var<storage, read_write> topb: array<u32>;
@group(0) @binding(31) var<storage, read_write> ztopb: array<f32>;
@group(0) @binding(32) var<storage, read> biasb: array<f32>;

// the pieces laid all at once (lay_grow, lay_cast, lay_compose): each piece far to near, the entries of the two
// dispatches (piece, tile x, tile y, slot), per tile of the box the pieces that touch it far to near (offsets, then
// (piece, shadow slot) pairs), the grown masks (16 words a slot, a word a row) and colours' pixels (a word a pixel) of
// each piece's tiles, the shadows (a float a pixel) of each piece's shadow tiles, and what each grown-mask and shadow
// slot holds (gflag, cflag: a tile of nothing, of all, or worked out pixel by pixel in the slot's words); in a look
// that tucks, the depth each shadow's caster carries, boxed as the shadow (cdepth: a float a pixel)
struct LayPiece {
    win: vec4<u32>,    // its window: x0, y0, x1, y1 (end excluded), box pixels
    gt: vec4<u32>,     // its grown mask's tiles: first x, first y, across, down
    info: vec4<i32>,   // its group, its lift (x, y), its first grown-mask slot
    paper: vec4<u32>,  // where its paper is cut from the sheet (oy, ox)
}

@group(1) @binding(0) var<storage, read> lp: array<LayPiece>;
@group(1) @binding(1) var<storage, read> lent: array<vec4<u32>>;
@group(1) @binding(2) var<storage, read> llist: array<u32>;
@group(1) @binding(3) var<storage, read_write> gmask: array<u32>;
@group(1) @binding(4) var<storage, read_write> gsrc: array<u32>;
@group(1) @binding(5) var<storage, read_write> cshadow: array<f32>;
@group(1) @binding(6) var<storage, read_write> gflag: array<u32>;
@group(1) @binding(7) var<storage, read_write> cflag: array<u32>;
@group(1) @binding(8) var<storage, read_write> cdepth: array<f32>;

const EMPTY: u32 = 0u;
const FULL: u32 = 1u;
const MIXED: u32 = 2u;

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

// p held inside window w (x0, y0, x1, y1): what a shift brings in from past the window repeats the line on its border,
// as cutout._shifted holds it (a window's side inside the frame has nothing on its border: only the frame's sides hold)
fn hold(p: vec2<i32>, w: vec4<u32>) -> vec2<i32> {
    return clamp(p, vec2<i32>(w.xy), vec2<i32>(w.zw) - vec2<i32>(1));
}

// the pixels region r (x0, y0, x1, y1) takes from when it reads d back, held inside window w
fn held(r: vec4<i32>, d: vec2<i32>, w: vec4<u32>) -> vec4<i32> {
    return vec4<i32>(hold(r.xy - d, w), hold(r.zw - vec2<i32>(1) - d, w) + vec2<i32>(1));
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
var<workgroup> wb_lo: atomic<u32>;                    // the tile's least and greatest group (0 past the box)
var<workgroup> wb_hi: atomic<u32>;
var<workgroup> wb_pres: array<atomic<u32>, 256>;     // the tile's groups, a bit each (misc2.w words, 256 at most here)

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
fn warp(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32,
        @builtin(workgroup_id) wg: vec3<u32>) {
    for (var s = li; s < 512u; s += 256u) {
        atomicStore(&wb_key[s], 0u);
        atomicStore(&wb_box[4u * s], NONE);
        atomicStore(&wb_box[4u * s + 1u], NONE);
        atomicStore(&wb_box[4u * s + 2u], 0u);
        atomicStore(&wb_box[4u * s + 3u], 0u);
    }
    atomicStore(&wb_pres[li], 0u);
    if li == 0u {
        atomicStore(&wb_lo, NONE);
        atomicStore(&wb_hi, 0u);
    }
    workgroupBarrier();
    let p = at(id);
    var gv = 0u;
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
        gv = g;
        if g > 0u {
            let k = 4u * wb_slot(g);
            atomicMin(&wb_box[k], p.x);
            atomicMin(&wb_box[k + 1u], p.y);
            atomicMax(&wb_box[k + 2u], p.x);
            atomicMax(&wb_box[k + 3u], p.y);
        }
    }
    // a pixel past the box counts as no group: only a whole tile can be one piece's alone
    atomicMin(&wb_lo, gv);
    atomicMax(&wb_hi, gv);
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
    // the tile's summary for the laying (lay_grow): the one group all its pixels hold (0: none such), and the groups
    // it holds, a bit each (misc2.w words a tile)
    let t = wg.y * ((fr.bbox.z + 15u) / 16u) + wg.x;
    if li == 0u {
        let lo = atomicLoad(&wb_lo);
        tuni[t] = select(0u, lo, lo == atomicLoad(&wb_hi));
    }
    if fr.misc2.w <= 256u {
        // each thread its two slots' groups into the tile's bits, then a thread a word out
        for (var s = li; s < 512u; s += 256u) {
            let g = atomicLoad(&wb_key[s]);
            if g != 0u {
                atomicOr(&wb_pres[g / 32u], 1u << (g % 32u));
            }
        }
        workgroupBarrier();
        if li < fr.misc2.w {
            tpres[t * fr.misc2.w + li] = atomicLoad(&wb_pres[li]);
        }
    } else {
        for (var w = li; w < fr.misc2.w; w += 256u) {
            var v = 0u;
            for (var s = 0u; s < 512u; s++) {
                let g = atomicLoad(&wb_key[s]);
                if g != 0u && g / 32u == w {
                    v |= 1u << (g % 32u);
                }
            }
            tpres[t * fr.misc2.w + w] = v;
        }
    }
}

// the background's paper under the figure
@compute @workgroup_size(16, 16)
fn pic_init(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = at(id);
    if !inside(p) { return; }
    pic[bi(p)] = vec4<f32>(background(fr.bbox.y + p.y, fr.bbox.x + p.x), 0.0);
    if fr.misc3.y != 0u {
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

// The figure's mask grown a bit a pixel (the box's rows in words of 32 px, two halves one after the other in `stamp`,
// which the figure does not use otherwise): the same pixels as mask_init, dil_square and dil_cross over the whole box
// (a word a thread, the box's right edge left out), then unpacked into the first half of `mask` (fig_unpack).
fn fb_words() -> u32 {
    return (fr.bbox.z + 31u) / 32u;
}

fn fb(which: u32, row: i32, wi: i32) -> u32 {
    let n = fb_words();
    if row < 0 || row >= i32(fr.bbox.w) || wi < 0 || wi >= i32(n) { return 0u; }
    return stamp[which * n * fr.bbox.w + u32(row) * n + u32(wi)];
}

// the row's bits from pixel 32 wi + s on
fn fb_shift(which: u32, row: i32, wi: i32, s: i32) -> u32 {
    let q = wi + (s >> 5u);
    let b = u32(s & 31);
    let lo = fb(which, row, q);
    if b == 0u { return lo; }
    return (lo >> b) | (fb(which, row, q + 1) << (32u - b));
}

// a.x: 0 the figure's own pixels, 1 the square a.y px along x, 2 along y, 3 a step of the cross; from half a.z into
// the other (the figure's own pixels into the first)
@compute @workgroup_size(64)
fn fig_grow(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = fb_words();
    let k = id.y * 4194304u + id.x;
    if k >= n * fr.bbox.w { return; }
    let row = i32(k / n);
    let wi = i32(k % n);
    let src = u32(op.a.z);
    var v = 0u;
    if op.a.x == 0 {
        let x0 = u32(wi) * 32u;
        for (var b = 0u; b < 32u; b++) {
            if x0 + b < fr.bbox.z && pw[u32(row) * fr.bbox.z + x0 + b] > 0u {
                v |= 1u << b;
            }
        }
    } else if op.a.x == 1 {
        v = fb(src, row, wi);
        for (var s = 1; s <= op.a.y; s++) {
            v |= fb_shift(src, row, wi, s) | fb_shift(src, row, wi, -s);
        }
    } else if op.a.x == 2 {
        for (var s = -op.a.y; s <= op.a.y; s++) {
            v |= fb(src, row + s, wi);
        }
    } else {
        v = fb(src, row, wi) | fb_shift(src, row, wi, 1) | fb_shift(src, row, wi, -1) | fb(src, row - 1, wi)
            | fb(src, row + 1, wi);
    }
    let left = i32(fr.bbox.z) - wi * 32;
    let within = select((1u << u32(max(left, 0))) - 1u, 0xffffffffu, left >= 32);
    let dst = select(1u - src, 0u, op.a.x == 0);
    stamp[dst * n * fr.bbox.w + k] = v & within;
}

// the grown figure (half a.z of the bits) into the first half of `mask`
@compute @workgroup_size(16, 16)
fn fig_unpack(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = at(id);
    if !inside(p) { return; }
    mask[bi(p)] = (fb(u32(op.a.z), i32(p.y), i32(p.x / 32u)) >> (p.x % 32u)) & 1u;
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
    let q = hold(vec2<i32>(p) - op.a.xy, op.win);
    let r = hold(q - op.a.zw, op.win);
    var v = 0.0;
    var z = 0.0;
    if mask[half(op.b.x) + u32(r.y) * fr.bbox.z + u32(r.x)] != 0u {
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
    return fr.misc3.x != 0u && pw[i] != g && pw[i] > 0u && surf(i) < z - fr.fl.z;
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
    let tuck = fr.misc3.x != 0u;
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
    let q = hold(vec2<i32>(p) - op.a.xy, op.win);
    {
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

// ------------------------------------------------------------------------------------------------ the pieces at once
// Every piece's grown mask and colours (lay_grow) and shadow (lay_cast) a tile at a time, all pieces' tiles in one
// dispatch each, to the same numbers as mask_init .. blur (above): each tile over a region round it held in workgroup
// memory whose rim is wrong only as deep as its steps reach (the region reaches past them: cutout_gpu.rs by_tiles), so
// that the tile is exact. Then lay_compose lays them as `piece` does, every pixel walking the pieces that touch its
// tile far to near: a piece's shadow where it reaches (exactly nothing elsewhere: c * 1 + 0), then the piece itself.

fn in_w(p: vec2<i32>, w: vec4<u32>) -> bool {
    return p.x >= i32(w.x) && p.y >= i32(w.y) && p.x < i32(w.z) && p.y < i32(w.w);
}

fn bix(p: vec2<i32>) -> u32 {
    return u32(p.y) * fr.bbox.z + u32(p.x);
}

// the entry a workgroup of lay_grow or lay_cast takes (win.x: the first, win.y: the end), NONE past them
fn lay_entry(wg: vec3<u32>) -> u32 {
    let e = op.win.x + wg.y * 32768u + wg.x;
    return select(NONE, e, e < op.win.y);
}

// the slot of the grown-mask tile of piece `pc` that holds box pixel s (NONE outside its tiles)
fn gslot(pc: LayPiece, s: vec2<i32>) -> u32 {
    let t = vec2<u32>(s) >> vec2<u32>(4u);
    if t.x < pc.gt.x || t.y < pc.gt.y || t.x - pc.gt.x >= pc.gt.z || t.y - pc.gt.y >= pc.gt.w {
        return NONE;
    }
    return u32(pc.info.w) + (t.y - pc.gt.y) * pc.gt.z + t.x - pc.gt.x;
}

// whether piece pixel s of slot `slot` is grown (a slot all or nothing holds no words)
fn grown_in(slot: u32, s: vec2<i32>) -> bool {
    if slot == NONE { return false; }
    let f = gflag[slot];
    if f != MIXED { return f == FULL; }
    return ((gmask[slot * 16u + (u32(s.y) & 15u)] >> (u32(s.x) & 15u)) & 1u) != 0u;
}

// the pass pixel whose colour grown pixel s of slot `slot` takes (NONE: its own; a tile all the piece's own takes its own)
fn grown_src(slot: u32, s: vec2<i32>) -> u32 {
    if gflag[slot] == FULL { return NONE; }
    return gsrc[slot * 256u + (u32(s.y) & 15u) * 16u + (u32(s.x) & 15u)];
}

// a look that tucks: the depth grown pixel s of slot `slot` carries (its source pixel's surface; 0 where the spread did
// not reach), as `carried` takes it
fn carried_at(slot: u32, s: vec2<i32>) -> f32 {
    if gflag[slot] == FULL { return surf(bix(s)); }
    let j = gsrc[slot * 256u + (u32(s.y) & 15u) * 16u + (u32(s.x) & 15u)];
    if j == NONE { return 0.0; }
    return surf(j);
}

var<workgroup> fastw: u32;
var<workgroup> spreads: atomic<u32>;

const GW: u32 = 4u;          // words a row of lay_grow's region (128 px a side at most)
const SMAX: u32 = 48u;       // the spread's region, px a side at most
var<workgroup> gma: array<atomic<u32>, 512>;
var<workgroup> gmb: array<atomic<u32>, 512>;
var<workgroup> ssrc: array<u32, 2304>;
var<workgroup> sstamp: array<u32, 2304>;

fn g_load(which: u32, k: u32) -> u32 {
    if which == 0u { return atomicLoad(&gma[k]); }
    return atomicLoad(&gmb[k]);
}

fn g_store(which: u32, k: u32, v: u32) {
    if which == 0u { atomicStore(&gma[k], v); } else { atomicStore(&gmb[k], v); }
}

// word wi of the region's row (nothing past its sides)
fn g_word(which: u32, row: i32, wi: i32, side: u32) -> u32 {
    if row < 0 || row >= i32(side) || wi < 0 || wi >= i32((side + 31u) / 32u) { return 0u; }
    return g_load(which, u32(row) * GW + u32(wi));
}

// the region's row from pixel 32 wi + s on, 32 bits
fn g_shift(which: u32, row: i32, wi: i32, s: i32, side: u32) -> u32 {
    let q = wi + (s >> 5u);
    let b = u32(s & 31);
    let lo = g_word(which, row, q, side);
    if b == 0u { return lo; }
    return (lo >> b) | (g_word(which, row, q + 1, side) << (32u - b));
}

// the bits of the region's word (row, wi) inside window w (the region from box pixel o, `side` px a side)
fn w_word(o: vec2<i32>, row: u32, wi: u32, side: u32, w: vec4<u32>) -> u32 {
    let y = o.y + i32(row);
    if y < i32(w.y) || y >= i32(w.w) { return 0u; }
    let lo = max(i32(w.x) - o.x, i32(32u * wi));
    let hi = min(min(i32(w.z) - o.x, i32(side)), i32(32u * wi + 32u));
    if hi <= lo { return 0u; }
    let a = u32(lo) - 32u * wi;
    let b = u32(hi) - 32u * wi;
    let upto = select((1u << b) - 1u, 0xffffffffu, b >= 32u);
    return upto & ~((1u << a) - 1u);
}

// a step of the growth from half `src` of the region into the other, as dil_square (r px along x: kind 0, along y:
// kind 1) and dil_cross (kind 2) take it: only the window's pixels hold anything
fn grow_step(kind: u32, src: u32, r: i32, o: vec2<i32>, side: u32, w: vec4<u32>, li: u32) {
    let nw = (side + 31u) / 32u;
    for (var k = li; k < side * nw; k += 256u) {
        let row = i32(k / nw);
        let wi = i32(k % nw);
        var v = g_word(src, row, wi, side);
        if kind == 0u {
            for (var s = 1; s <= r; s++) {
                v |= g_shift(src, row, wi, s, side) | g_shift(src, row, wi, -s, side);
            }
        } else if kind == 1u {
            for (var s = 1; s <= r; s++) {
                v |= g_word(src, row - s, wi, side) | g_word(src, row + s, wi, side);
            }
        } else {
            v |= g_shift(src, row, wi, 1, side) | g_shift(src, row, wi, -1, side) | g_word(src, row - 1, wi, side)
                 | g_word(src, row + 1, wi, side);
        }
        g_store(1u - src, u32(row) * GW + u32(wi), v & w_word(o, u32(row), u32(wi), side, w));
    }
}

// mask_init, dilate (a.x px of square, a.y steps of a cross) and spread (a.z steps) of one tile of a piece's grown
// mask, over the tile and a.w px round it (the growth's and the spread's reach together): the tile's grown mask and
// its colours' pixels into the entry's slot
@compute @workgroup_size(16, 16)
fn lay_grow(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let e = lay_entry(wg);
    if e == NONE { return; }
    let en = lent[e];
    let pc = lp[en.x];
    let g = u32(pc.info.x);
    let w = pc.win;
    let t0 = vec2<i32>(en.yz * 16u);
    let nspread = u32(op.a.z);
    let apron = op.a.w;
    let o = t0 - apron;
    let side = 16u + 2u * u32(apron);
    let nw = (side + 31u) / 32u;
    // a tile all the piece's own is all grown in its own colours; one that no step reaches from the piece's pixels
    // (none in it or the tiles round it, when the growth reaches 16 px at most) is empty: their slots hold no words
    if li == 0u {
        let ntx = (fr.bbox.z + 15u) / 16u;
        let nty = (fr.bbox.w + 15u) / 16u;
        var f = MIXED;
        if tuni[en.z * ntx + en.y] == g {
            f = FULL;
        } else if op.a.x + op.a.y <= 16 {
            var near = false;
            for (var ty = max(i32(en.z) - 1, 0); ty <= min(i32(en.z) + 1, i32(nty) - 1); ty++) {
                for (var tx = max(i32(en.y) - 1, 0); tx <= min(i32(en.y) + 1, i32(ntx) - 1); tx++) {
                    let bits = tpres[(u32(ty) * ntx + u32(tx)) * fr.misc2.w + g / 32u];
                    near = near || ((bits >> (g % 32u)) & 1u) != 0u;
                }
            }
            f = select(EMPTY, MIXED, near);
        }
        gflag[en.w] = f;
        fastw = f;
        atomicStore(&spreads, 0u);
    }
    if workgroupUniformLoad(&fastw) != MIXED { return; }
    for (var k = li; k < side * nw; k += 256u) {
        atomicStore(&gma[(k / nw) * GW + k % nw], 0u);
    }
    workgroupBarrier();
    for (var k = li; k < side * side; k += 256u) {
        let lx = k % side;
        let ly = k / side;
        let p = o + vec2<i32>(i32(lx), i32(ly));
        if in_w(p, w) && pw[bix(p)] == g {
            atomicOr(&gma[ly * GW + (lx >> 5u)], 1u << (lx & 31u));
        }
    }
    workgroupBarrier();
    var cur = 0u;
    if op.a.x > 0 {
        for (var axis = 0u; axis < 2u; axis++) {
            grow_step(axis, cur, op.a.x, o, side, w, li);
            cur = 1u - cur;
            workgroupBarrier();
        }
    }
    for (var s = 0; s < op.a.y; s++) {
        grow_step(2u, cur, 1, o, side, w, li);
        cur = 1u - cur;
        workgroupBarrier();
    }
    // the spread changes only pixels grown and not the piece's own; a tile none of whose pixels is such keeps its own
    // pixels' sources as they start (every read of gsrc is of a grown pixel): no spread
    let cp = t0 + vec2<i32>(i32(li % 16u), i32(li / 16u));
    let cown = in_w(cp, w) && pw[bix(cp)] == g;
    let cx = li % 16u + u32(apron);
    let cy = li / 16u + u32(apron);
    if ((g_load(cur, cy * GW + (cx >> 5u)) >> (cx & 31u)) & 1u) != 0u && !cown {
        atomicOr(&spreads, 1u);
    }
    workgroupBarrier();
    if li == 0u {
        fastw = atomicLoad(&spreads);
    }
    if workgroupUniformLoad(&fastw) == 0u {
        if li < 16u {
            gmask[en.w * 16u + li] = g_shift(cur, i32(li) + apron, 0, apron, side) & 0xffffu;
        }
        gsrc[en.w * 256u + li] = select(NONE, bix(cp), cown);
        return;
    }
    // the colours start from the piece's own pixels and step out over its grown mask (the tile and nspread px round it)
    let so = t0 - i32(nspread);
    let sside = 16u + 2u * nspread;
    let gofs = u32(apron) - nspread;
    for (var k = li; k < sside * sside; k += 256u) {
        let p = so + vec2<i32>(i32(k % sside), i32(k / sside));
        let own = in_w(p, w) && pw[bix(p)] == g;
        let j = (k / sside) * SMAX + k % sside;
        ssrc[j] = select(NONE, bix(p), own);
        sstamp[j] = select(NONE, 0u, own);
    }
    workgroupBarrier();
    var dirs = array<vec2<i32>, 4>(vec2<i32>(1, 0), vec2<i32>(-1, 0), vec2<i32>(0, 1), vec2<i32>(0, -1));
    // a round only over the pixels that can still reach the tile in the rounds left (the tile and nspread - st px
    // round it): a value moves at most a pixel each way a round, so the tile's sources are those of the whole region
    for (var st = 0u; st < nspread; st++) {
        let rs = sside - 2u * st;
        for (var d = 0u; d < 4u; d++) {
            let dxy = dirs[d];
            let mark = 1u + 4u * st + d;
            for (var k = li; k < rs * rs; k += 256u) {
                let lx = k % rs + st;
                let ly = k / rs + st;
                let i = ly * SMAX + lx;
                let gx = lx + gofs;
                let gy = ly + gofs;
                if ((g_load(cur, gy * GW + (gx >> 5u)) >> (gx & 31u)) & 1u) == 0u || sstamp[i] != NONE { continue; }
                let sx = i32(lx) - dxy.x;
                let sy = i32(ly) - dxy.y;
                if sx < 0 || sy < 0 || sx >= i32(sside) || sy >= i32(sside) { continue; }
                let j = u32(sy) * SMAX + u32(sx);
                if sstamp[j] < mark {
                    ssrc[i] = ssrc[j];
                    sstamp[i] = mark;
                }
            }
            workgroupBarrier();
        }
    }
    if li < 16u {
        gmask[en.w * 16u + li] = g_shift(cur, i32(li) + apron, 0, apron, side) & 0xffffu;
    }
    gsrc[en.w * 256u + li] = ssrc[(li / 16u + nspread) * SMAX + li % 16u + nspread];
}

const CMAX: u32 = 48u;       // the shadow's region, px a side at most
var<workgroup> cba: array<f32, 2304>;
var<workgroup> cbb: array<f32, 2304>;

fn c_load(which: u32, k: u32) -> f32 {
    if which == 0u { return cba[k]; }
    return cbb[k];
}

fn c_store(which: u32, k: u32, v: f32) {
    if which == 0u { cba[k] = v; } else { cbb[k] = v; }
}

// cast_mask of one tile's region (from box pixel co, `cside` px a side) into cba: piece pc's grown mask lifted and
// shifted by `shift`, 1 where it lies (with `depth`: the depth it carries there), 0 elsewhere
fn c_cast(pc: LayPiece, co: vec2<i32>, cside: u32, shift: vec2<i32>, depth: bool, li: u32) {
    let w = pc.win;
    let lift = pc.info.yz;
    for (var k = li; k < cside * cside; k += 256u) {
        let q = hold(co + vec2<i32>(i32(k % cside), i32(k / cside)) - shift, w);
        let s = hold(q - lift, w);
        var v = 0.0;
        {
            let slot = gslot(pc, s);
            if grown_in(slot, s) {
                if depth {
                    v = carried_at(slot, s);
                } else {
                    v = 1.0;
                }
            }
        }
        cba[(k / cside) * CMAX + k % cside] = v;
    }
    workgroupBarrier();
}

// blur's box of r px each way down the columns, along the rows, twice, the window's edges held, over the region in
// cba (the result in cba again). The tile (2 r px in from the region's sides) is all that is read of the result: the
// last pass, along the rows, is worked out on the tile alone and the one before it, down the columns, on the tile's
// rows alone (each reads its own row or column only)
fn c_blur(co: vec2<i32>, cside: u32, r: i32, w: vec4<u32>, li: u32) {
    if r > 0 {
        let c0 = 2u * u32(r);
        for (var step = 0u; step < 4u; step++) {
            let src = step % 2u;
            let rows0 = select(0u, c0, step >= 2u);
            let nrows = select(cside, 16u, step >= 2u);
            let cols0 = select(0u, c0, step == 3u);
            let ncols = select(cside, 16u, step == 3u);
            for (var k = li; k < nrows * ncols; k += 256u) {
                let lx = i32(cols0 + k % ncols);
                let ly = i32(rows0 + k / ncols);
                var sum = 0.0;
                for (var j = -r; j <= r; j++) {
                    var x = co.x + lx;
                    var y = co.y + ly;
                    if src == 0u {
                        y = clamp(y + j, i32(w.y), i32(w.w) - 1);
                    } else {
                        x = clamp(x + j, i32(w.x), i32(w.z) - 1);
                    }
                    let sx = x - co.x;
                    let sy = y - co.y;
                    if sx >= 0 && sy >= 0 && sx < i32(cside) && sy < i32(cside) {
                        sum += c_load(src, u32(sy) * CMAX + u32(sx));
                    }
                }
                c_store(1u - src, u32(ly) * CMAX + u32(lx), sum / f32(2 * r + 1));
            }
            workgroupBarrier();
        }
    }
}

// cast_mask and blur of one tile of a piece's shadow (its grown mask shifted by its lift and the shadow's b.xy, boxed
// b.z px each way twice, the window's edges held) over the tile and 2 b.z px round it: the tile into the entry's slot
@compute @workgroup_size(16, 16)
fn lay_cast(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let e = lay_entry(wg);
    if e == NONE { return; }
    let en = lent[e];
    let pc = lp[en.x];
    let w = pc.win;
    let lift = pc.info.yz;
    let shift = op.b.xy;
    let r = op.b.z;
    let t0 = vec2<i32>(en.yz * 16u);
    let co = t0 - 2 * r;
    let cside = 16u + 4u * u32(r);
    // a region (the tile and 2 r px round it) whose pixels all cast exactly 1 (it, it moved by the shadow and that by
    // the lift inside the window, the piece grown all over the last) or all 0 (the piece grown nowhere under it) boxes
    // to that again: the slot holds no words
    if li == 0u {
        let rg = vec4<i32>(co, co + vec2<i32>(i32(cside)));
        let qr = held(rg, shift, w);
        let sr = held(qr, lift, w);
        var some = false;
        var whole = true;
        for (var ty = sr.y >> 4u; ty <= (sr.w - 1) >> 4u; ty++) {
            for (var tx = sr.x >> 4u; tx <= (sr.z - 1) >> 4u; tx++) {
                var f = EMPTY;
                if tx >= 0 && ty >= 0 {
                    let slot = gslot(pc, vec2<i32>(tx, ty) * 16);
                    if slot != NONE { f = gflag[slot]; }
                }
                some = some || f != EMPTY;
                whole = whole && f == FULL;
            }
        }
        var f = MIXED;
        if !some {
            f = EMPTY;
        } else if whole {
            f = FULL;
        }
        cflag[en.w] = f;
        fastw = f;
    }
    // a region that casts nothing is done; one that casts all is too, but in a look that tucks the depth its caster
    // carries is still boxed (into cdepth, as the shadow is boxed into cshadow)
    let f = workgroupUniformLoad(&fastw);
    let tuck = fr.misc3.x != 0u;
    if f == EMPTY || (f == FULL && !tuck) { return; }
    let at = (li / 16u + 2u * u32(r)) * CMAX + li % 16u + 2u * u32(r);
    if f == MIXED {
        c_cast(pc, co, cside, shift, false, li);
        c_blur(co, cside, r, w, li);
        cshadow[en.w * 256u + li] = cba[at];
        workgroupBarrier();
    }
    if tuck {
        c_cast(pc, co, cside, shift, true, li);
        c_blur(co, cside, r, w, li);
        cdepth[en.w * 256u + li] = cba[at];
    }
}

// every piece laid on a tile of the box (win.x: tiles across, win.y: tiles), far to near: its shadow (f.x its alpha)
// on what is under it, then the piece where its grown mask is once lifted, in its colours, on its paper. A piece
// covers all laid before it, its own shadow too: the nearest piece over the pixel is found first (near to far), and
// only the shadows of those nearer than it are laid on its colour (the same numbers as laying them all in turn). In a
// look that tucks neither a piece nor its shadow lies on another piece's surface nearer than the depth they carry
// (`tucks`: the nearest piece found is the nearest that lies there), and then the pieces before that one lay their
// growth and shadow again, in turn, where what lies there is farther than the depth they carry (`piece` with f.z).
@compute @workgroup_size(16, 16)
fn lay_compose(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t = wg.y * op.win.x + wg.x;
    let n0 = llist[t];
    let n1 = llist[t + 1u];
    if n0 == n1 { return; }
    let p = vec2<i32>(wg.xy * 16u) + vec2<i32>(i32(li % 16u), i32(li / 16u));
    if p.x >= i32(fr.bbox.z) || p.y >= i32(fr.bbox.w) { return; }
    let i = bix(p);
    let items = op.win.y + 1u;
    let tuck = fr.misc3.x != 0u;
    var first = n0;
    var top = NONE;
    var src = 0u;
    var zt = 0.0;
    for (var n = n1; n > n0; n--) {
        let pc = lp[llist[items + 2u * (n - 1u)]];
        let q = hold(p - pc.info.yz, pc.win);
        if in_w(p, pc.win) {
            let slot = gslot(pc, q);
            if grown_in(slot, q) {
                if tuck {
                    let z = carried_at(slot, q);
                    if tucks(i, u32(pc.info.x), z) { continue; }
                    zt = z;
                }
                src = grown_src(slot, q);
                if src == NONE { src = bix(q); }
                top = n - 1u;
                first = n;
                break;
            }
        }
    }
    var c: vec3<f32>;
    if top == NONE {
        c = pic[i].rgb;
    } else {
        let pc = lp[llist[items + 2u * top]];
        c = flat(wsrc[src]) * paper(vec2<u32>(p), i32(pc.paper.x), i32(pc.paper.y));
    }
    for (var n = first; n < n1; n++) {
        let pc = lp[llist[items + 2u * n]];
        let cs = llist[items + 2u * n + 1u];
        if cs != NONE && in_w(p, pc.win) {
            let cf = cflag[cs];
            if cf != EMPTY {
                let s = select(cshadow[cs * 256u + li], 1.0, cf == FULL);
                var a = keep(op.f.x * s);
                if tuck && s > 0.0 && tucks(i, u32(pc.info.x), keep(cdepth[cs * 256u + li] / s)) {
                    a = 0.0;
                }
                c = shade(c, a);
            }
        }
    }
    if tuck && top != NONE {
        for (var n = n0; n < top; n++) {
            let pc = lp[llist[items + 2u * n]];
            let g = u32(pc.info.x);
            if !in_w(p, pc.win) { continue; }
            let cs = llist[items + 2u * n + 1u];
            if cs != NONE {
                let cf = cflag[cs];
                if cf != EMPTY {
                    let s = select(cshadow[cs * 256u + li], 1.0, cf == FULL);
                    if s > 0.0 && zt > keep(cdepth[cs * 256u + li] / s) + fr.fl.z {
                        c = shade(c, keep(op.f.x * s));
                    }
                }
            }
            let q = hold(p - pc.info.yz, pc.win);
            if pw[i] != g {
                let slot = gslot(pc, q);
                if grown_in(slot, q) {
                    let z = carried_at(slot, q);
                    if zt > z + fr.fl.z && z > 0.0 {
                        var s2 = grown_src(slot, q);
                        if s2 == NONE { s2 = bix(q); }
                        c = flat(wsrc[s2]) * paper(vec2<u32>(p), i32(pc.paper.x), i32(pc.paper.y));
                        zt = z;
                    }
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
