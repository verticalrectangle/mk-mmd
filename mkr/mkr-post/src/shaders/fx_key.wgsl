// key (mkmmd.colorkey; FrameFx._key): a colour of the picture keyed out and what lies behind laid in plane by plane.
//   matte_now    each pixel's distance from the key colour (`distance`: RGB, chroma or luma) and its three planes'
//                mattes (`matte`: each at its own tolerance, a hard step or soft, crushed into bands), into `acc`
//                (the mattes in xyz, the distance in w)
//   matte_trail  a cut frame before (`pic`, packed) keyed at its own tolerance (P.tol, P.cx, P.cy), the mattes kept as bytes as
//                the CPU path keeps them (round(a * 255)) and weighed by fade ** j (P.factor): the strongest of the
//                trail and the matte so far
//   lay          the picture with what shows through (`lay`): the back (a colour, packed pixels or the picture) times
//                the gain laid in by each plane's matte, the spill's stain, kept to the mask's region, clipped, mixed
//                in by the strength
//   drift_planes with a drift, what lay made (`laid`) moved plane by plane: each pixel's red, green and blue read D.r,
//                D.g, D.b px back (bilinearly between pixels, the frame's edge repeated), its fourth component its own
// Each step in numpy's order and float32.
//
// A grown key (KeyFx._key_grown: mkmmd.colorkey key_mattes, key_ember) is read in blocks of G.b px (a grid of G.gw x
// G.gh cells; 1 px: every pixel its own):
//   grid         each cell's tolerance (key_mattes' T): the tolerance less `spread` for every frame height its middle
//                lies past the front (front_past: a ring, a line in from an edge, a wedge; or how far past `reach` it lies
//                from a figure's outline, `odist`: fx/contours.rs field), plus the noise (noise_field:
//                the lattice resized as cv2.resize resizes it through IPP, `noise_at`); and the frame heights past the
//                front and past its leading edge (the ember's), in `grid`
//   means        each cell's mean colour as distance420 reads the picture (`src`, or `pic` with G.which 1): the means of
//                r - y and b - y (read420) or of the picture (a chroma key), in `means`
//   matte_grown  each pixel's distance (distance420: its own luma; a block's chroma and its own luma; a block's
//                colour) and mattes at its cell's tolerance, into `acc`; matte_grown_trail keys a cut frame before so
//                and keeps the strongest of its bytes, as matte_trail
//   ember_cells  key_ember's block means (block_mean: the hole, the distance, the tolerance, weighed by the mask's
//                work) and how short of keying each cell is, whether it is of the hole (and any cell at all, `flag`)
//   ember_rows, ember_cols  ember_of on the cells: the chamfer distance to the hole (DIST_L2, mask 5, worked out as
//                the least of its paths), the hole's share of the box round each cell (cv2.blur, the edge repeated),
//                each cell's alpha and colour, and its light for the glow
//   ember_lay    the picture laid (lay without the mask) with the ember over it and its light screened over that, then
//                kept to the mask's region and mixed in by the strength
// Blocks round a figure a `ground` mask keeps (KeyFx.key_round, own_distance; R, the `round_*` kernels): where the
// cut-out look may draw the figure or cast its shadow (`drawn`: its coverage past R.cut swept out to its shadow and
// dilated), its body (past R.half, eroded) and each pixel's nearest body pixel within the guard (an exact Euclidean
// nearest-seed transform, the column's nearest then the row's least dx^2 + dy^2: OpenCV's labelled chamfer distance
// is not reproduced), the paper the key takes as it is dilated by the shadow's reach; then matte_grown_round reads
// each pixel of a block the drawn region touches alone (own_distance), the rest as matte_grown does.
// The exact sums: `exact` keeps a float32 product or sum from fusing into what follows (numpy rounds each), `sqrt_rn`
// and `div_rn` round as numpy does, and a block's mean sums its rows as numpy does (`block_sum`, `block_sum3`).

struct Params {
    w: u32,
    h: u32,
    space: u32,         // 0 rgb, 1 chroma, 2 luma
    bands: u32,         // 0: smooth
    hard: u32,          // 1: no soft edge (a plane is keyed or not)
    masked: u32,        // 0 none, 1 the figure, 2 the ground
    back: u32,          // 0 a colour, 1 the pixels of `pic`, 2 the picture, 3 the plane `plane` (a sky, a clip layer)
    spill: u32,
    mixed: u32,         // 1: s < 1
    grown: u32,         // 1: the tolerance is its cell's (`grid`)
    pad1: u32,
    pad2: u32,
    inv: f32,           // 1 / soft
    bscale: f32,        // 1 / bands
    factor: f32,        // a trail frame's fade ** j / 255
    amount: f32,        // the spill's
    edge: f32,          // the spill's soft + reach
    sinv: f32,
    s: f32,             // the strength and 1 - it
    s1: f32,
    icr: f32,
    tol: f32,           // the tolerance before the spread, + soft
    soft: f32,
    spread: f32,        // the spread / the frame's height: tolerance lost per px from the centre (0: none)
    cx: f32,            // the spread's centre (px)
    cy: f32,
    pad3: f32,
    pad4: f32,
    split: vec4<f32>,   // each plane's tolerance offset
    color: vec4<f32>,   // the key colour
    refs: vec4<f32>,    // its luma, its Cb and Cr (the scales applied), 1 / the Cb scale
    gain: vec4<f32>,
    flat: vec4<f32>,    // the flat back
    stain: vec4<f32>,   // the spill's colour
}

// A grown key's numbers (fx/key.rs Grown; mkmmd.gpufx.key).
struct Grown {
    gw: u32,            // the grid of cells
    gh: u32,
    b: u32,             // a cell's px
    dist: u32,          // 0 each pixel's own distance, 1 read420 (rgb in blocks), 2 a block's colour (chroma)
    front: u32,         // 0 none, 1 a ring, 2 a line in from an edge, 3 a wedge, 4 a figure's outline (`odist`)
    edge: u32,          // 0 top, 1 bottom, 2 left, 3 right
    noise: u32,         // 1: the lattice's noise
    nx: u32,            // the lattice
    ny: u32,
    ytab: u32,          // where the rows' entries start in `tabs`
    which: u32,         // means: 0 the picture, 1 `pic`
    work: u32,          // the ember: 0 no mask, 1 the figure's coverage, 2 what it leaves
    zero: u32,          // 0, unknown to the compiler: keeps a product from fusing into a sum
    reach_c: u32,       // the ember: the farthest a cell's distance is looked for (cells)
    box_r: u32,         // the ember: the box its share is summed over, cells either side
    ncol: u32,          // the ember's colours
    tol: f32,           // float32 of the tolerance before the front
    spread: f32,
    cx: f32,            // the front: its centre (px), or the edge's base (cx)
    cy: f32,
    inv_h: f32,         // 1 / the frame's height
    reach: f32,         // a ring's or a line's reach, a wedge's tip (reach x its length)
    ux: f32,            // a wedge's way and its half angle's cosine and sine
    uy: f32,
    ca: f32,
    sa: f32,
    lead: u32,          // the ember's leading edge: 0 none, 1 the front itself, 2 a wedge's tip
    amount: f32,        // the noise's
    third: f32,         // float32 of 1 / 3
    l0: f32,            // float32 of BT.709's luma weights, 1 / the green one
    l1: f32,
    l2: f32,
    il1: f32,
    soft: f32,          // the key's soft, float32
    e_inv: f32,         // the ember: 1 / its reach in cells, 1 / its colour reach, 1 / its width (frame heights)
    e_short: f32,
    e_width: f32,
    speck: f32,         // float32 of EMBER_SPECK and of 1 / (EMBER_WHOLE - EMBER_SPECK)
    whole: f32,
    glow: f32,          // the ember's glow
    box_n: f32,         // (2 box_r + 1)^2
    fw: u32,            // the frame (an outline front reads `odist` at a cell's middle)
    fh: u32,
    pad: f32,
    colors: array<vec4<f32>, 4>,
}

// Round a kept figure (fx/key.rs Round; mkmmd.gpufx.key, from KeyFx.key_round and own_distance's constants).
struct Round {
    w: u32,
    h: u32,
    body: u32,          // px: the body's erosion either side (cv2.erode's square)
    drawn: u32,         // px: the drawn region's dilation either side
    paper: u32,         // px: the paper's dilation either side (the shadow's reach)
    reach: u32,         // px: how far a nearest body pixel is looked for (the guard, floored)
    nsweep: u32,        // the shadow sweep's shifts in `rtab`
    pad0: u32,
    guard2: f32,        // the guard squared: a nearest body pixel counts within it
    lo: f32,            // float32 of 1 - the shadow's alpha
    cc: f32,            // float32 of 1 / (c . c)
    cut: f32,           // the coverage past which the figure is drawn (0.02)
    half: f32,          // ... and from which it is its body (0.5)
    pad1: f32,
    pad2: f32,
    pad3: f32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> acc: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> pic: array<u32>;
@group(0) @binding(5) var<storage, read> fig: array<u32>;
@group(0) @binding(6) var<storage, read> lut: array<f32>;
@group(0) @binding(7) var<uniform> G: Grown;
@group(0) @binding(8) var<storage, read_write> grid: array<vec4<f32>>;     // a cell's T, past the front, past its lead
@group(0) @binding(9) var<storage, read> lattice: array<f32>;
@group(0) @binding(10) var<storage, read> tabs: array<u32>;              // the noise resize's columns then rows
@group(0) @binding(11) var<storage, read_write> means: array<vec4<f32>>;  // a cell's mean colour (G.dist 1, 2)
@group(0) @binding(12) var<storage, read_write> cells: array<vec4<f32>>;  // the ember: hole, short, lead, work
@group(0) @binding(13) var<storage, read_write> rows: array<vec4<f32>>;   // the ember: a row's nearest hole, sums
@group(0) @binding(14) var<storage, read_write> light: array<vec4<f32>>;  // the ember: colour and alpha; its light
@group(0) @binding(15) var<storage, read_write> flag: array<atomic<u32>>; // the ember: any cell of the hole
@group(0) @binding(16) var<storage, read> plane: array<vec4<f32>>;     // a sky's picture or a clip layer behind
@group(0) @binding(17) var<uniform> R: Round;
@group(0) @binding(18) var<storage, read_write> rb1: array<u32>;   // round: per-pixel bits (passes in turn)
@group(0) @binding(19) var<storage, read_write> rb2: array<u32>;
@group(0) @binding(20) var<storage, read_write> rb3: array<u32>;   // round: the drawn region (`zone`)
@group(0) @binding(21) var<storage, read_write> rnear: array<i32>; // round: the nearest body pixel up or down the column
@group(0) @binding(22) var<storage, read_write> rfin: array<u32>;  // round: the nearest body pixel within the guard
@group(0) @binding(23) var<storage, read> rtab: array<vec2<i32>>;  // round: the shadow sweep's shifts
@group(0) @binding(24) var<storage, read_write> rcell: array<u32>; // round: a block the drawn region touches

// The planes drifting apart (fx/key.rs DParams): plane c moved by its offset (px, x right, y down) in r, g, b's xy;
// `n` copies of a trail in `dtrail` (two each: the red and green offsets, then the blue's and the weight).
struct Drift {
    w: u32,
    h: u32,
    n: u32,
    pad1: u32,
    r: vec4<f32>,
    g: vec4<f32>,
    b: vec4<f32>,
}

@group(0) @binding(25) var<uniform> D: Drift;
@group(0) @binding(26) var<storage, read> laid: array<vec4<f32>>;      // what lay made, before the planes drift
@group(0) @binding(27) var<storage, read> odist: array<f32>;           // an outline front: px from the figure
@group(0) @binding(28) var<storage, read> dtrail: array<vec4<f32>>;    // a drift's trail: offsets and weights
@group(0) @binding(30) var<storage, read> was: array<vec4<f32>>;       // grow: the mattes before
@group(0) @binding(31) var<uniform> GR: vec4<f32>;                     // grow: px the mattes reach (x)

fn unpacked(p: u32) -> vec3<f32> {
    return vec3<f32>(lut[p & 255u], lut[(p >> 8u) & 255u], lut[(p >> 16u) & 255u]);
}

// mkmmd.colorkey.distance
fn distance(c: vec3<f32>) -> f32 {
    if (P.space == 0u) {
        let d = c - P.color.xyz;
        return sqrt((d.x * d.x + d.y * d.y + d.z * d.z) * 0.3333333333333333);
    }
    let y = luma(c);
    if (P.space == 2u) {
        return abs(y - P.refs.x);
    }
    let cb = (c.z - y) * P.refs.w - P.refs.y;
    let cr = (c.x - y) * P.icr - P.refs.z;
    return sqrt(cb * cb + cr * cr);
}

// The tolerance at pixel (x, y) (KeyFx.key_spread: the spread's share of its distance from the centre taken off).
fn tolerance(x: u32, y: u32) -> f32 {
    if (P.spread == 0.0) {
        return P.tol;
    }
    let xs = f32(x) - P.cx;
    let ys = f32(y) - P.cy;
    return P.tol - sqrt(xs * xs + ys * ys) * P.spread;
}

// The tolerance lay stains by at pixel (x, y): a grown key's is its cell's.
fn lay_tolerance(x: u32, y: u32) -> f32 {
    if (P.grown == 1u) {
        return grid[cell_of(x, y)].x;
    }
    return tolerance(x, y);
}

// mkmmd.colorkey.matte, at tolerance `tol`
fn matte(d: f32, tol: f32) -> vec3<f32> {
    let t = vec3<f32>(tol) + P.split.xyz;
    var a: vec3<f32>;
    if (P.hard == 1u) {
        a = select(vec3<f32>(0.0), vec3<f32>(1.0), vec3<f32>(d) <= t);
    } else {
        a = clamp(((t + P.soft) - d) * P.inv, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    if (P.bands > 0u) {
        a = round(a * f32(P.bands)) * P.bscale;
    }
    return a;
}

// grow: each plane's matte the most of it within GR.x px (a disc), so a rim of a paler key colour round what is keyed
// is keyed too; the distance as it was
@compute @workgroup_size(16, 16)
fn grow_matte(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let r = GR.x;
    let n = i32(ceil(r));
    let i = id.y * P.w + id.x;
    var m = was[i].xyz;
    for (var j = -n; j <= n; j = j + 1) {
        for (var k = -n; k <= n; k = k + 1) {
            let x = i32(id.x) + k;
            let y = i32(id.y) + j;
            if (f32(j * j + k * k) > r * r || x < 0 || y < 0 || x >= i32(P.w) || y >= i32(P.h)) {
                continue;
            }
            m = max(m, was[u32(y) * P.w + u32(x)].xyz);
        }
    }
    acc[i] = vec4<f32>(m, was[i].w);
}

@compute @workgroup_size(16, 16)
fn matte_now(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let d = distance(src[i].xyz);
    acc[i] = vec4<f32>(matte(d, tolerance(id.x, id.y)), d);
}

@compute @workgroup_size(16, 16)
fn matte_trail(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let a = round(matte(distance(unpacked(pic[i])), tolerance(id.x, id.y)) * 255.0);
    let before = acc[i];
    acc[i] = vec4<f32>(max(before.xyz, a * P.factor), before.w);
}

// The work of the mask at pixel i: the figure's coverage, or what it leaves.
fn work_at(i: u32, masked: u32) -> f32 {
    let k = lut[fig[i] & 255u];
    return select(1.0 - k, k, masked == 1u);
}

// lay; with P.mixed 2 (a grown key's ember follows) the picture laid alone: not kept to the mask, not mixed
@compute @workgroup_size(16, 16)
fn lay(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let img = src[i];
    let m = acc[i];
    let a = m.xyz;
    var back = P.flat.xyz;
    if (P.back == 1u) {
        back = unpacked(pic[i]);
    } else if (P.back == 2u) {
        back = img.xyz;
    } else if (P.back == 3u) {
        back = plane[i].xyz;
    }
    let b = back * P.gain.xyz;
    var out = img.xyz + (b - img.xyz) * a;
    if (P.spill == 1u) {
        var s = clamp(((lay_tolerance(id.x, id.y) + P.edge) - m.w) * P.sinv, 0.0, 1.0);
        s = s * (P.amount * (1.0 - max(a.x, max(a.y, a.z))));
        out = out + (P.stain.xyz - out) * s;
    }
    if (P.mixed == 2u) {
        dst[i] = vec4<f32>(clamp(out, vec3<f32>(0.0), vec3<f32>(1.0)), img.w);
        return;
    }
    if (P.masked != 0u) {
        out = img.xyz + (out - img.xyz) * work_at(i, P.masked);
    }
    out = clamp(out, vec3<f32>(0.0), vec3<f32>(1.0));
    if (P.mixed == 1u) {
        out = img.xyz * P.s1 + out * P.s;
    }
    dst[i] = vec4<f32>(out, img.w);
}

// What lay made at (x, y), the frame's edge repeated past it.
fn laid_at(x: i32, y: i32) -> vec4<f32> {
    let xx = u32(clamp(x, 0, i32(D.w) - 1));
    let yy = u32(clamp(y, 0, i32(D.h) - 1));
    return laid[yy * D.w + xx];
}

// What lay made at (qx, qy) px, bilinearly between its pixels (a whole place: that pixel exactly).
fn laid_near(qx: f32, qy: f32) -> vec4<f32> {
    let x0 = floor(qx);
    let y0 = floor(qy);
    let fx = qx - x0;
    let fy = qy - y0;
    let ix = i32(x0);
    let iy = i32(y0);
    let a = laid_at(ix, iy);
    if (fx == 0.0 && fy == 0.0) {
        return a;
    }
    let top = mix(a, laid_at(ix + 1, iy), fx);
    let bottom = mix(laid_at(ix, iy + 1), laid_at(ix + 1, iy + 1), fx);
    return mix(top, bottom, fy);
}

@compute @workgroup_size(16, 16)
fn drift_planes(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= D.w || id.y >= D.h) {
        return;
    }
    let p = vec2<f32>(f32(id.x), f32(id.y));
    var r = laid_near(p.x - D.r.x, p.y - D.r.y).x;
    var g = laid_near(p.x - D.g.x, p.y - D.g.y).y;
    var b = laid_near(p.x - D.b.x, p.y - D.b.y).z;
    for (var j = 0u; j < D.n; j = j + 1u) {        // the trail: the planes where they were, the brightest kept
        let rg = dtrail[2u * j];
        let bw = dtrail[2u * j + 1u];
        r = max(r, bw.z * laid_near(p.x - rg.x, p.y - rg.y).x);
        g = max(g, bw.z * laid_near(p.x - rg.z, p.y - rg.w).y);
        b = max(b, bw.z * laid_near(p.x - bw.x, p.y - bw.y).z);
    }
    let i = id.y * D.w + id.x;
    dst[i] = vec4<f32>(r, g, b, laid[i].w);
}

// ================================================================================================= grown keys
// x rounded to float32 on its own: what is computed from it is not fused with what made it.
fn exact(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ G.zero);
}

fn exact3(v: vec3<f32>) -> vec3<f32> {
    return bitcast<vec3<f32>>(bitcast<vec3<u32>>(v) ^ vec3<u32>(G.zero));
}

// sqrt(x) correctly rounded (x >= 0), as numpy's: the GPU's root moved to the float whose half-way points round it
// bracket x (the residual x - c^2 is exact by fma near the answer, and a whole number of the root's ulp squared).
fn sqrt_rn(x: f32) -> f32 {
    if (x <= 0.0) {
        return x;
    }
    var c = sqrt(x);
    for (var k = 0u; k < 4u; k = k + 1u) {
        let r = fma(-c, c, x);
        let up = bitcast<f32>(bitcast<u32>(c) + 1u) - c;
        let dn = c - bitcast<f32>(bitcast<u32>(c) - 1u);
        if (r > exact(c * up)) {
            c = bitcast<f32>(bitcast<u32>(c) + 1u);
        } else if (r <= -exact(c * dn)) {
            c = bitcast<f32>(bitcast<u32>(c) - 1u);
        } else {
            break;
        }
    }
    return c;
}

// a / b correctly rounded (b > 0): of the floats round the GPU's quotient, the one whose exact residual a - c b is
// smallest (the even one on a tie).
fn div_rn(a0: f32, b: f32) -> f32 {
    let a = abs(a0);
    let q = bitcast<u32>(a / b);
    var best = bitcast<f32>(q);
    var err = abs(fma(-best, b, a));
    for (var d = 0u; d < 5u; d = d + 1u) {
        if (d == 2u || (d < 2u && q < 2u - d)) {
            continue;
        }
        let c = bitcast<f32>(q + d - 2u);
        let e = abs(fma(-c, b, a));
        if (e < err || (e == err && (bitcast<u32>(c) & 1u) == 0u)) {
            best = c;
            err = e;
        }
    }
    return select(best, -best, a0 < 0.0);
}

// numpy's luma of a picture (img @ LUMA): each product and sum rounded on its own.
fn luma_np(c: vec3<f32>) -> f32 {
    return exact(exact(exact(c.x * G.l0) + exact(c.y * G.l1)) + exact(c.z * G.l2));
}

// mkmmd.colorkey.distance in numpy's order (each product and sum rounded, the roots correctly rounded).
fn distance_np(c: vec3<f32>) -> f32 {
    if (P.space == 0u) {
        let d = exact3(c - P.color.xyz);
        return sqrt_rn(exact(exact(exact(exact(d.x * d.x) + exact(d.y * d.y)) + exact(d.z * d.z)) * G.third));
    }
    let y = luma_np(c);
    if (P.space == 2u) {
        return abs(y - P.refs.x);
    }
    let cb = exact(exact(exact(c.z - y) * P.refs.w) - P.refs.y);
    let cr = exact(exact(exact(c.x - y) * P.icr) - P.refs.z);
    return sqrt_rn(exact(exact(cb * cb) + exact(cr * cr)));
}

fn cell_of(x: u32, y: u32) -> u32 {
    return (y / G.b) * G.gw + x / G.b;
}

// ---------------------------------------------------------------- the noise (cv2.resize, INTER_CUBIC, through IPP)
// A resize's entry per output (fx/key.rs noise_tab): its kind (0 inner, in a run of four; 1 inner, past the last run;
// 2 by the edge), its first tap's px less one, the four weights.
fn tab_kind(e: u32) -> u32 {
    return tabs[e * 6u];
}

fn tab_at(e: u32) -> i32 {
    return bitcast<i32>(tabs[e * 6u + 1u]);
}

fn tab_w(e: u32) -> vec4<f32> {
    let o = e * 6u + 2u;
    return vec4<f32>(bitcast<f32>(tabs[o]), bitcast<f32>(tabs[o + 1u]), bitcast<f32>(tabs[o + 2u]),
                     bitcast<f32>(tabs[o + 3u]));
}

fn lat(j: i32, i: i32) -> f32 {
    let jj = clamp(j, 0, i32(G.ny) - 1);
    let ii = clamp(i, 0, i32(G.nx) - 1);
    return lattice[u32(jj) * G.nx + u32(ii)];
}

// The four taps of a row of the lattice (row j, from column s - 1).
fn taps(j: i32, s: i32) -> vec4<f32> {
    return vec4<f32>(lat(j, s - 1), lat(j, s), lat(j, s + 1), lat(j, s + 2));
}

// IPP's sums of four products: in pairs (taps 0 and 1, 2 and 3; past a row's last run of four 0 and 2, 1 and 3), as
// fused chains from tap 1 or tap 0 (by the edge), or fused pairs (the inner rows).
fn pairs01(w: vec4<f32>, v: vec4<f32>) -> f32 {
    return exact(exact(exact(w.x * v.x) + exact(w.y * v.y)) + exact(exact(w.z * v.z) + exact(w.w * v.w)));
}

fn pairs02(w: vec4<f32>, v: vec4<f32>) -> f32 {
    return exact(exact(exact(w.x * v.x) + exact(w.z * v.z)) + exact(exact(w.y * v.y) + exact(w.w * v.w)));
}

fn chain1(w: vec4<f32>, v: vec4<f32>) -> f32 {
    return fma(w.w, v.w, fma(w.z, v.z, fma(w.x, v.x, exact(w.y * v.y))));
}

fn chain0(w: vec4<f32>, v: vec4<f32>) -> f32 {
    return fma(w.w, v.w, fma(w.z, v.z, fma(w.y, v.y, exact(w.x * v.x))));
}

fn fused(w: vec4<f32>, v: vec4<f32>) -> f32 {
    return exact(fma(w.x, v.x, exact(w.y * v.y)) + fma(w.z, v.z, exact(w.w * v.w)));
}

// mkmmd.colorkey.noise_field at cell (i, j): the inner cells as IPP's separable passes work them (rows summed in pairs,
// then the four rows by fused pairs), the cells by the edge as its border code (each row a fused chain, then pairs).
fn noise_at(i: u32, j: u32) -> f32 {
    let ex = j;
    let ey = G.ytab + i;
    let kx = tab_kind(ex);
    let ky = tab_kind(ey);
    let sx = tab_at(ex);
    let sy = tab_at(ey);
    let wx = tab_w(ex);
    let wy = tab_w(ey);
    if (kx < 2u && ky < 2u) {
        var r: vec4<f32>;
        for (var k = 0; k < 4; k = k + 1) {
            let v = taps(sy - 1 + k, sx);
            r[k] = select(pairs01(wx, v), pairs02(wx, v), kx == 1u);
        }
        return fused(wy, r);
    }
    var r: vec4<f32>;
    for (var k = 0; k < 4; k = k + 1) {
        let v = taps(sy - 1 + k, sx);
        r[k] = select(chain0(wx, v), chain1(wx, v), k == 1 || k == 2);
    }
    return pairs02(wy, r);
}

// ---------------------------------------------------------------- the front (mkmmd.colorkey.front_past)
// Frame heights the point (x, y) lies past the front (with `lead` a wedge's tip alone).
fn past_at(x: f32, y: f32, lead: bool) -> f32 {
    if (G.front == 4u) {
        let xi = min(u32(max(round(x), 0.0)), G.fw - 1u);
        let yi = min(u32(max(round(y), 0.0)), G.fh - 1u);
        return odist[yi * G.fw + xi] * G.inv_h - G.reach;
    }
    if (G.front == 2u) {
        var r: f32;
        if (G.edge == 0u) {
            r = exact(y + 0.5);
        } else if (G.edge == 1u) {
            r = exact(G.cx - y);
        } else if (G.edge == 2u) {
            r = exact(x + 0.5);
        } else {
            r = exact(G.cx - x);
        }
        return exact(exact(r * G.inv_h) - G.reach);
    }
    let dx = exact(x - G.cx);
    let dy = exact(y - G.cy);
    let r = sqrt_rn(exact(exact(dx * dx) + exact(dy * dy)));
    if (G.front == 1u) {
        return exact(exact(r * G.inv_h) - G.reach);
    }
    if (lead) {
        return exact(exact(r - G.reach) * G.inv_h);
    }
    let along = exact(exact(dx * G.ux) + exact(dy * G.uy));
    let across = abs(exact(exact(dy * G.ux) - exact(dx * G.uy)));
    var side = exact(exact(across * G.ca) - exact(along * G.sa));
    if (exact(exact(along * G.ca) + exact(across * G.sa)) < 0.0) {
        side = r;
    }
    return exact(max(exact(r - G.reach), side) * G.inv_h);
}

// key_mattes' tolerance of each cell (and key_past's frame heights past the front and its lead, for the ember).
@compute @workgroup_size(16, 16)
fn grid_t(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= G.gw || id.y >= G.gh) {
        return;
    }
    let mid = f32((G.b - 1u)) * 0.5;
    let x = exact(f32(id.x * G.b) + mid);
    let y = exact(f32(id.y * G.b) + mid);
    var t = exact(G.tol);
    var past = 0.0;
    var lead = 0.0;
    if (G.front != 0u) {
        past = past_at(x, y, false);
        lead = select(past, past_at(x, y, true), G.lead == 2u);
        t = exact(t - exact(G.spread * max(past, 0.0)));
    }
    if (G.noise == 1u) {
        t = exact(t + exact(G.amount * noise_at(id.y, id.x)));
    }
    grid[id.y * G.gw + id.x] = vec4<f32>(t, past, lead, 0.0);
}

// ---------------------------------------------------------------- the distance in blocks (distance420)
fn picture_at(x: u32, y: u32) -> vec3<f32> {
    let i = min(y, P.h - 1u) * P.w + min(x, P.w - 1u);      // a block cut short by the edge: the edge repeated
    if (G.which == 1u) {
        return unpacked(pic[i]);
    }
    return src[i].xyz;
}

// A cell's means as block_mean works them on a picture of planes (the block's pixels summed in raster order), in
// float32: read420's (r - y, b - y) or the picture's colour.
@compute @workgroup_size(16, 16)
fn means_of(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= G.gw || id.y >= G.gh) {
        return;
    }
    var s = vec3<f32>(0.0);
    for (var dy = 0u; dy < G.b; dy = dy + 1u) {
        for (var dx = 0u; dx < G.b; dx = dx + 1u) {
            let c = picture_at(id.x * G.b + dx, id.y * G.b + dy);
            var v = c;
            if (G.dist == 1u) {
                let y = luma_np(c);
                v = vec3<f32>(exact(c.x - y), exact(c.z - y), 0.0);
            }
            s = exact3(s + v);
        }
    }
    let n = f32(G.b * G.b);
    means[id.y * G.gw + id.x] = vec4<f32>(div_rn(s.x, n), div_rn(s.y, n), div_rn(s.z, n), 0.0);
}

// distance420 at pixel (x, y) of colour c: its own (luma, or no blocks), read420's, or its block's colour's.
fn distance420(c: vec3<f32>, x: u32, y: u32) -> f32 {
    if (G.dist == 0u) {
        return distance_np(c);
    }
    let m = means[cell_of(x, y)];
    if (G.dist == 2u) {
        return distance_np(m.xyz);
    }
    let l = luma_np(c);
    let r = exact(l + m.x);
    let bl = exact(l + m.y);
    let g = exact(exact(exact(l - exact(G.l0 * r)) - exact(G.l2 * bl)) * G.il1);
    return distance_np(vec3<f32>(r, g, bl));
}

@compute @workgroup_size(16, 16)
fn matte_grown(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let d = distance420(src[i].xyz, id.x, id.y);
    let t = grid[cell_of(id.x, id.y)].x;
    acc[i] = vec4<f32>(matte(d, t), d);
}

@compute @workgroup_size(16, 16)
fn matte_grown_trail(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let d = distance420(unpacked(pic[i]), id.x, id.y);
    let a = round(matte(d, grid[cell_of(id.x, id.y)].x) * 255.0);
    let before = acc[i];
    acc[i] = vec4<f32>(max(before.xyz, exact3(a * P.factor)), before.w);
}

// ---------------------------------------------------------------- the ember (key_ember, ember_of)
// What block_mean sums at pixel (x, y) (the edge repeated past it): 0 the hole (the mattes' largest), 1 the distance,
// 2 the tolerance, 3 the mask's work; 4 .. 6 those times the work.
fn ember_val(what: u32, x0: u32, y0: u32) -> f32 {
    let x = min(x0, P.w - 1u);
    let y = min(y0, P.h - 1u);
    let i = y * P.w + x;
    let k = what % 4u;
    var v: f32;
    if (k == 0u) {
        let a = acc[i].xyz;
        v = max(a.x, max(a.y, a.z));
    } else if (k == 1u) {
        v = acc[i].w;
    } else if (k == 2u) {
        v = grid[cell_of(x, y)].x;
    } else {
        v = work_at(i, G.work);
    }
    if (what >= 4u) {
        v = exact(v * work_at(i, G.work));
    }
    return v;
}

// numpy's pairwise sum of a block's row (n <= 128 px: eight running sums, then pairs, then the rest in order).
fn row_sum(what: u32, x0: u32, y: u32) -> f32 {
    let n = G.b;
    if (n < 8u) {
        var s = 0.0;
        for (var k = 0u; k < n; k = k + 1u) {
            s = exact(s + ember_val(what, x0 + k, y));
        }
        return s;
    }
    var r: array<f32, 8>;
    for (var k = 0u; k < 8u; k = k + 1u) {
        r[k] = ember_val(what, x0 + k, y);
    }
    let m = n - n % 8u;
    for (var i = 8u; i < m; i = i + 8u) {
        for (var k = 0u; k < 8u; k = k + 1u) {
            r[k] = exact(r[k] + ember_val(what, x0 + i + k, y));
        }
    }
    var s = exact(exact(exact(r[0] + r[1]) + exact(r[2] + r[3])) + exact(exact(r[4] + r[5]) + exact(r[6] + r[7])));
    for (var i = m; i < n; i = i + 1u) {
        s = exact(s + ember_val(what, x0 + i, y));
    }
    return s;
}

// block_mean of one plane over cell (cx, cy): its rows' sums in order, over the block's px, correctly rounded.
fn block_mean1(what: u32, cx: u32, cy: u32) -> f32 {
    var s = 0.0;
    for (var r = 0u; r < G.b; r = r + 1u) {
        s = exact(s + row_sum(what, cx * G.b, cy * G.b + r));
    }
    return div_rn(s, f32(G.b * G.b));
}

// block_mean(x, b, by): the mean of x weighed by the work where the block holds any of it, else the plain mean.
fn block_mean_by(what: u32, cx: u32, cy: u32, n: f32) -> f32 {
    if (G.work == 0u) {
        return block_mean1(what, cx, cy);
    }
    if (n > 1e-4) {
        return div_rn(block_mean1(what + 4u, cx, cy), n);
    }
    return block_mean1(what, cx, cy);
}

@compute @workgroup_size(16, 16)
fn ember_cells(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= G.gw || id.y >= G.gh) {
        return;
    }
    let c = id.y * G.gw + id.x;
    var hole: f32;
    var d: f32;
    var tol: f32;
    var work = 1.0;
    if (G.b == 1u) {
        hole = ember_val(0u, id.x, id.y);
        d = ember_val(1u, id.x, id.y);
        tol = ember_val(2u, id.x, id.y);
        if (G.work != 0u) {
            work = ember_val(3u, id.x, id.y);
        }
    } else {
        if (G.work != 0u) {
            work = block_mean1(3u, id.x, id.y);
        }
        hole = block_mean_by(0u, id.x, id.y, work);
        d = block_mean_by(1u, id.x, id.y, work);
        tol = block_mean_by(2u, id.x, id.y, work);
    }
    var short = exact(exact(d - tol) - G.soft);
    let g = grid[c];
    if (G.front != 0u) {
        short = exact(short - exact(G.spread * max(g.y, 0.0)));
    }
    let seed = hole >= 0.5;
    if (seed) {
        atomicOr(&flag[0], 1u);
    }
    cells[c] = vec4<f32>(select(0.0, 1.0, seed), short, g.z, work);
}

// The chamfer distance (cv2.DIST_L2, mask 5: 1, 1.4, 2.1969) of a step of dx, dy cells: its knight's moves, its
// diagonal and straight ones.
fn chamfer(dx: f32, dy: f32) -> f32 {
    let p = max(dx, dy);
    let q = min(dx, dy);
    if (p >= 2.0 * q) {
        return q * 2.1969 + (p - 2.0 * q);
    }
    return (p - q) * 2.1969 + (2.0 * q - p) * 1.4;
}

// Each cell's nearest cell of the hole along its row (within G.reach_c), and the box sums along it of the hole (times
// the work) and the work, the row's edge repeated.
@compute @workgroup_size(16, 16)
fn ember_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= G.gw || id.y >= G.gh) {
        return;
    }
    let row = id.y * G.gw;
    var near = 1.0e9;
    let x = i32(id.x);
    let reach = i32(G.reach_c);
    for (var dx = -reach; dx <= reach; dx = dx + 1) {
        let xx = x + dx;
        if (xx >= 0 && xx < i32(G.gw) && cells[row + u32(xx)].x > 0.5) {
            near = min(near, f32(abs(dx)));
        }
    }
    var hw = 0.0;
    var w = 0.0;
    let br = i32(G.box_r);
    for (var dx = -br; dx <= br; dx = dx + 1) {
        let c = cells[row + u32(clamp(x + dx, 0, i32(G.gw) - 1))];
        hw = hw + c.x * c.w;
        w = w + c.w;
    }
    rows[row + id.x] = vec4<f32>(near, hw, w, 0.0);
}

// np.interp of u over the ember's colours spread evenly over 0 .. 1.
fn ember_colour(u: f32) -> vec3<f32> {
    let n = G.ncol;
    if (n == 1u) {
        return G.colors[0].xyz;
    }
    let p = u * f32(n - 1u);
    let k = min(u32(floor(p)), n - 2u);
    let t = p - f32(k);
    return G.colors[k].xyz + (G.colors[k + 1u].xyz - G.colors[k].xyz) * t;
}

// ember_of on each cell: its distance to the hole (the least over the rows round it), the hole's share of the box
// round it, its alpha and colour (`light`: colour and alpha; `means`: its light, for the glow).
@compute @workgroup_size(16, 16)
fn ember_cols(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= G.gw || id.y >= G.gh) {
        return;
    }
    let c = id.y * G.gw + id.x;
    let y = i32(id.y);
    let reach = i32(G.reach_c);
    var dist = 1.0e9;
    for (var dy = -reach; dy <= reach; dy = dy + 1) {
        let yy = y + dy;
        if (yy >= 0 && yy < i32(G.gh)) {
            let near = rows[u32(yy) * G.gw + id.x].x;
            if (near < 1.0e8) {
                dist = min(dist, chamfer(near, f32(abs(dy))));
            }
        }
    }
    var hw = 0.0;
    var w = 0.0;
    let br = i32(G.box_r);
    for (var dy = -br; dy <= br; dy = dy + 1) {
        let r = rows[u32(clamp(y + dy, 0, i32(G.gh) - 1)) * G.gw + id.x];
        hw = hw + r.y;
        w = w + r.z;
    }
    var share = hw / G.box_n;
    if (G.work != 0u) {
        share = (hw / G.box_n) / max(w / G.box_n, 1e-6);
    }
    let me = cells[c];
    let u = clamp((dist - 0.5) * G.e_inv, 0.0, 1.0);
    var alpha = (1.0 - u) * clamp(1.0 - me.y * G.e_short, 0.0, 1.0);
    alpha = alpha * clamp((share - G.speck) * G.whole, 0.0, 1.0);
    if (G.lead != 0u) {
        alpha = alpha * clamp(1.0 + me.z * G.e_width, 0.0, 1.0);
    }
    if (me.x > 0.5) {
        alpha = 0.0;
    }
    let colour = ember_colour(u);
    light[c] = vec4<f32>(colour, alpha);
    means[c] = vec4<f32>(colour * alpha, 0.0);
}

// The glow's light at pixel (x, y) (`means`: the cells' light, blurred): its cell's, or bilinear between the cells
// round it (cv2.resize, INTER_LINEAR, to the grid's size in px).
fn glow_at(x: u32, y: u32) -> vec3<f32> {
    if (G.b == 1u) {
        return means[y * G.gw + x].xyz;
    }
    let inv = 1.0 / f32(G.b);
    var fx = (f32(x) + 0.5) * inv - 0.5;
    var fy = (f32(y) + 0.5) * inv - 0.5;
    var sx = i32(floor(fx));
    var sy = i32(floor(fy));
    fx = fx - f32(sx);
    fy = fy - f32(sy);
    if (sx < 0) {
        sx = 0;
        fx = 0.0;
    }
    if (sx >= i32(G.gw) - 1) {
        sx = i32(G.gw) - 1;
        fx = 0.0;
    }
    if (sy < 0) {
        sy = 0;
        fy = 0.0;
    }
    if (sy >= i32(G.gh) - 1) {
        sy = i32(G.gh) - 1;
        fy = 0.0;
    }
    let x1 = u32(min(sx + 1, i32(G.gw) - 1));
    let y1 = u32(min(sy + 1, i32(G.gh) - 1));
    let a = means[u32(sy) * G.gw + u32(sx)].xyz * (1.0 - fx) + means[u32(sy) * G.gw + x1].xyz * fx;
    let b = means[y1 * G.gw + u32(sx)].xyz * (1.0 - fx) + means[y1 * G.gw + x1].xyz * fx;
    return a * (1.0 - fy) + b * fy;
}

// The laid picture (`dst`: lay's, not kept to the mask) with the ember over it and its light screened over that, kept
// to the mask's region over the picture as it reached the key (`src`) and mixed in (P.mixed 1).
@compute @workgroup_size(16, 16)
fn ember_lay(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let img = src[i];
    var out = dst[i].xyz;
    if (atomicLoad(&flag[0]) != 0u) {
        let e = light[cell_of(id.x, id.y)];
        out = out + (e.xyz - out) * e.w;
        let g = clamp(glow_at(id.x, id.y) * G.glow, vec3<f32>(0.0), vec3<f32>(1.0));
        out = clamp(1.0 - (1.0 - out) * (1.0 - g), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    if (G.work != 0u) {
        out = img.xyz + (out - img.xyz) * work_at(i, G.work);
    }
    if (P.mixed != 0u) {
        out = img.xyz * P.s1 + out * P.s;
    }
    dst[i] = vec4<f32>(out, img.w);
}

// ================================================================================================= round a kept figure
const NONE: i32 = 0x40000000;
const FAR: f32 = 1000.0;

fn fig_at(x: u32, y: u32) -> f32 {
    return lut[fig[y * R.w + x] & 255u];
}

// rb1: bit 0 the figure's body (coverage R.half or more) all along the row within R.body (the erosion's rows; the
// frame's edge erodes nothing, as cv2.erode's border), bit 1 the figure drawn here (coverage past R.cut).
@compute @workgroup_size(16, 16)
fn round_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= R.w || id.y >= R.h) {
        return;
    }
    let x0 = u32(max(i32(id.x) - i32(R.body), 0));
    let x1 = min(id.x + R.body, R.w - 1u);
    var full = 1u;
    for (var x = x0; x <= x1; x = x + 1u) {
        if (fig_at(x, id.y) < R.half) {
            full = 0u;
            break;
        }
    }
    rb1[id.y * R.w + id.x] = full | select(0u, 2u, fig_at(id.x, id.y) > R.cut);
}

// rb2: bit 0 the body (the erosion's columns), bit 1 the drawn figure swept out to its shadow (drawn here or a shift
// back from here, the shifts' sources inside the frame: mkmmd.colorkey.drawn's loop).
@compute @workgroup_size(16, 16)
fn round_cols(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= R.w || id.y >= R.h) {
        return;
    }
    let y0 = u32(max(i32(id.y) - i32(R.body), 0));
    let y1 = min(id.y + R.body, R.h - 1u);
    var full = 1u;
    for (var y = y0; y <= y1; y = y + 1u) {
        if ((rb1[y * R.w + id.x] & 1u) == 0u) {
            full = 0u;
            break;
        }
    }
    var swept = (rb1[id.y * R.w + id.x] >> 1u) & 1u;
    for (var j = 0u; j < R.nsweep && swept == 0u; j = j + 1u) {
        let s = rtab[j];
        let x = i32(id.x) - s.x;
        let y = i32(id.y) - s.y;
        if (x >= 0 && y >= 0 && x < i32(R.w) && y < i32(R.h)) {
            swept = (rb1[u32(y) * R.w + u32(x)] >> 1u) & 1u;
        }
    }
    rb2[id.y * R.w + id.x] = full | (swept << 1u);
}

// rb1: the swept figure dilated along the row by R.drawn; rnear: the nearest body pixel up or down the column within
// R.reach (its dy; the one above first at the same distance), NONE without one.
@compute @workgroup_size(16, 16)
fn round_near_cols(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= R.w || id.y >= R.h) {
        return;
    }
    let i = id.y * R.w + id.x;
    let x0 = u32(max(i32(id.x) - i32(R.drawn), 0));
    let x1 = min(id.x + R.drawn, R.w - 1u);
    var hit = 0u;
    for (var x = x0; x <= x1 && hit == 0u; x = x + 1u) {
        hit = (rb2[id.y * R.w + x] >> 1u) & 1u;
    }
    rb1[i] = hit;
    var dy = NONE;
    for (var d = 0u; d <= R.reach; d = d + 1u) {
        if (id.y >= d && (rb2[(id.y - d) * R.w + id.x] & 1u) == 1u) {
            dy = -i32(d);
            break;
        }
        if (id.y + d < R.h && (rb2[(id.y + d) * R.w + id.x] & 1u) == 1u) {
            dy = i32(d);
            break;
        }
    }
    rnear[i] = dy;
}

// rb3: the drawn region (rb1 dilated down the column by R.drawn); rfin: the nearest body pixel (its index) where it
// lies within the guard, the least dx^2 + dy^2 over the columns' nearest (the leftmost at the same distance), else
// 0xffffffff.
@compute @workgroup_size(16, 16)
fn round_zone(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= R.w || id.y >= R.h) {
        return;
    }
    let i = id.y * R.w + id.x;
    let y0 = u32(max(i32(id.y) - i32(R.drawn), 0));
    let y1 = min(id.y + R.drawn, R.h - 1u);
    var hit = 0u;
    for (var y = y0; y <= y1 && hit == 0u; y = y + 1u) {
        hit = rb1[y * R.w + id.x];
    }
    rb3[i] = hit;
    let x0 = u32(max(i32(id.x) - i32(R.reach), 0));
    let x1 = min(id.x + R.reach, R.w - 1u);
    var best = 0x7fffffff;
    var at = 0xffffffffu;
    for (var x = x0; x <= x1; x = x + 1u) {
        let dy = rnear[id.y * R.w + x];
        if (dy != NONE) {
            let dx = i32(x) - i32(id.x);
            let d2 = dx * dx + dy * dy;
            if (d2 < best) {
                best = d2;
                at = u32(i32(id.y) + dy) * R.w + x;
            }
        }
    }
    rfin[i] = select(0xffffffffu, at, at != 0xffffffffu && f32(best) <= R.guard2);
}

// rcell: whether a block holds any of the drawn region (block_mean(zone) > 0: a block cut short by the edge, its own
// pixels).
@compute @workgroup_size(16, 16)
fn round_cells(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= G.gw || id.y >= G.gh) {
        return;
    }
    var hit = 0u;
    for (var dy = 0u; dy < G.b && hit == 0u; dy = dy + 1u) {
        let y = id.y * G.b + dy;
        for (var dx = 0u; dx < G.b && y < R.h; dx = dx + 1u) {
            let x = id.x * G.b + dx;
            if (x < R.w) {
                hit = hit | rb3[y * R.w + x];
            }
        }
    }
    rcell[id.y * G.gw + id.x] = hit;
}

// rb1: the paper the key takes as it is (each pixel's own distance within its reach: its cell's tolerance + soft).
@compute @workgroup_size(16, 16)
fn round_lit(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let reach = exact(grid[cell_of(id.x, id.y)].x + G.soft);
    rb1[i] = select(0u, 1u, distance_np(src[i].xyz) <= reach);
}

// rb2: rb1 dilated along the row by R.paper.
@compute @workgroup_size(16, 16)
fn round_paper_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= R.w || id.y >= R.h) {
        return;
    }
    let x0 = u32(max(i32(id.x) - i32(R.paper), 0));
    let x1 = min(id.x + R.paper, R.w - 1u);
    var hit = 0u;
    for (var x = x0; x <= x1 && hit == 0u; x = x + 1u) {
        hit = rb1[id.y * R.w + x];
    }
    rb2[id.y * R.w + id.x] = hit;
}

// rb1: rb2 dilated down the column by R.paper: the paper within the shadow's reach.
@compute @workgroup_size(16, 16)
fn round_paper_cols(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= R.w || id.y >= R.h) {
        return;
    }
    let y0 = u32(max(i32(id.y) - i32(R.paper), 0));
    let y1 = min(id.y + R.paper, R.h - 1u);
    var hit = 0u;
    for (var y = y0; y <= y1 && hit == 0u; y = y + 1u) {
        hit = rb2[y * R.w + id.x];
    }
    rb1[id.y * R.w + id.x] = hit;
}

// mkmmd.colorkey.distance(d, (0, 0, 0), "rgb") in numpy's order.
fn rgb_np(d: vec3<f32>) -> f32 {
    return sqrt_rn(exact(exact(exact(exact(d.x * d.x) + exact(d.y * d.y)) + exact(d.z * d.z)) * G.third));
}

// mkmmd.colorkey.own_distance at pixel i (colour p, its cell's tolerance t): the key colour in the look's shadow
// (the pixel brightened back by its share of light), the figure's own colour (its nearest body pixel's, past the
// key's reach there) never keying.
fn own_distance(p: vec3<f32>, i: u32, t: f32) -> f32 {
    let col = P.color.xyz;
    let reach = exact(t + G.soft);
    let pc = exact(exact(exact(p.x * col.x) + exact(p.y * col.y)) + exact(p.z * col.z));
    let s = clamp(exact(pc * R.cc), R.lo, 1.0);
    let lit = distance_np(p);
    let dark = distance_np(vec3<f32>(div_rn(p.x, s), div_rn(p.y, s), div_rn(p.z, s)));
    var hers = FAR;
    let at = rfin[i];
    if (at != 0xffffffffu) {
        let q = src[at].xyz;
        if (distance_np(q) > reach) {
            hers = rgb_np(exact3(p - q));
        }
    }
    if (rb3[i] != 0u && rb1[i] != 0u && dark < lit && rgb_np(exact3(p - exact3(s * col))) < hers) {
        return dark;
    }
    if (rgb_np(exact3(p - col)) < hers) {
        return lit;
    }
    return FAR;
}

// matte_grown with the blocks round a kept figure read pixel by pixel (key_mattes: own_distance where a block holds
// any of the drawn region).
@compute @workgroup_size(16, 16)
fn matte_grown_round(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let c = cell_of(id.x, id.y);
    let p = src[i].xyz;
    let t = grid[c].x;
    var d: f32;
    if (rcell[c] == 0u) {
        d = distance420(p, id.x, id.y);
    } else {
        d = own_distance(p, i, t);
    }
    acc[i] = vec4<f32>(matte(d, t), d);
}
