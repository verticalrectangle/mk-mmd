// stitch (fx/stitch.rs; mkmmd.gpufx.stitch): the picture as counted cross-stitch on cloth.
//   sample  per cell: the floss most of the cell's pixels are nearest to (in OKLab: the floss keep their saturation),
//           the cloth where it is the ground colour or the bare layer covers the cell; full cross where the `full`
//           layer covers the cell (or everywhere without one), half stitch elsewhere; how far the needle has come
//           (patch after patch out from the start's, `order`; each patch row by row): the first pass lays the half
//           stitches over the whole picture (coverage 0 .. 0.9), the return pass crosses the full ones a tenth behind;
//           into `fresh` (x floss or -1 cloth or -2 the picture, y the step that stitched it, z the legs, w 1 full)
//   clean   per cell: a half-stitch cell none of whose four neighbours shares its floss, three of them agreeing,
//           takes theirs (no confetti in the ground), into `state`
//   blocks  per block of slipping cells: slipping or not this hold (a draw against the level; with a `full` layer her
//           blocks more, the ground fewer), its whole-cell drag along the cells' motion (`motion`, px at the flow's
//           scale), the fraction carried on in `blocks`; her blocks: one or two whole cells along it, nothing carried
//   carry   per cell: a slipping block's cell takes the stitches the cell its drag comes from had (`held`; her blocks:
//           that cell's on this frame, out of register), else its own, into `state`
//   floats  per cell: the longest float that lets it go: runs along a row in patches of rows that let go together
//           (satin: the picture's colours combed sideways) on the notes (`notes`: note, age, strength), each the
//           floss of its anchor, running the other way from the anchor's motion, never near the spared point; over
//           the half stitch (with a `full` layer) fewer and longer, only near what is built or where the picture moves; into
//           `fl` (first and last cell, floss (+100 on the anchor), sag px)
//   draw    per pixel: the cloth (an even-weave, small dark holes at the cells' corners), each cell's stitch (one or
//           two legs with a thread's roundness, a twist of light, shadow at the holes and on the cloth), the floats
//           over it (two strands to a row) with their shadows, the kept objects laid over as a couched thread, all
//           mixed over the picture by P.mix; the wash thins full cross to half stitch to bare cloth from the light,
//           what is built (grown a few cells, ragged) later and the spared point on it last

struct Params {
    cloth: vec4<f32>,
    ground: vec4<f32>,      // rgb, tolerance in w
    light: vec4<f32>,       // the wash's light: the sunlit cloth's colour, the floss fades toward it
    w: u32,
    h: u32,
    gw: u32,
    gh: u32,
    cell: f32,
    ox: f32,
    oy: f32,
    mix: f32,
    ncolors: u32,
    seed: u32,
    step: u32,
    flags: u32,             // 1 ground, 2 keep, 4 bare, 8 floats, 16 slip, 32 wash, 64 motion read, 128 full layer
    c0: u32,                // the needle's start column
    pad3: u32,
    coverage: f32,
    total: f32,             // past the needle's last cell (fx/stitch.rs: rows)
    fl_level: f32,
    fl_length: f32,
    fl_sag: f32,
    fl_share: f32,
    fl_dir: i32,
    nnotes: u32,
    lmax: u32,
    mscale: f32,            // motion px per flow unit
    slip: f32,
    block: u32,
    hold: u32,
    bw: u32,
    wash: f32,
    wash_x: f32,            // the light's direction (from the cloth toward the light, y down)
    wash_y: f32,
    spread: f32,
    bh: u32,
    spare_r: f32,           // px: no float within this of the spared point, the wash reaches it last (0: none)
    spare_x: f32,
    spare_y: f32,
    nhalf: u32,             // the floss of the half stitch after the full cross's (0: the same floss)
    nlight: u32,            // the light's ramp: stops after the floss in `pal` (0: P.light alone)
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> keep: array<u32>;
@group(0) @binding(4) var<storage, read> lut: array<f32>;
@group(0) @binding(5) var<storage, read> bare: array<u32>;
@group(0) @binding(6) var<storage, read_write> fresh: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> held: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> motion: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> fl: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read> pal: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read> notes: array<vec4<f32>>;
@group(0) @binding(12) var<storage, read_write> blocks: array<vec4<f32>>;
@group(0) @binding(13) var<storage, read_write> state: array<vec4<f32>>;
@group(0) @binding(14) var<storage, read> state_in: array<vec4<f32>>;
@group(0) @binding(15) var<storage, read> rows: array<vec4<f32>>;  // each row's start, 1 / speed, left and right lag
@group(0) @binding(16) var<storage, read> full: array<u32>;

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

// a number in 0..1 drawn from four whole numbers
fn rnd(a: u32, b: u32, c: u32, d: u32) -> f32 {
    return f32(pcg(pcg(pcg(pcg(a) ^ b) ^ c) ^ d) >> 8u) / 16777216.0;
}

// a smooth noise over cells, 0..1, a lattice point every `sx` x `sy` cells, drawn for `k`
fn field(x: f32, y: f32, sx: f32, sy: f32, k: u32) -> f32 {
    let p = vec2<f32>(x / sx, y / sy);
    let i = floor(p);
    let f = p - i;
    let s = f * f * (3.0 - 2.0 * f);
    let ix = u32(i32(i.x) + 4096);
    let iy = u32(i32(i.y) + 4096);
    let a = rnd(P.seed, k, ix, iy);
    let b = rnd(P.seed, k, ix + 1u, iy);
    let c = rnd(P.seed, k, ix, iy + 1u);
    let d = rnd(P.seed, k, ix + 1u, iy + 1u);
    return mix(mix(a, b, s.x), mix(c, d, s.x), s.y);
}

fn layer(which: u32, x: i32, y: i32) -> f32 {
    let cx = u32(clamp(x, 0, i32(P.w) - 1));
    let cy = u32(clamp(y, 0, i32(P.h) - 1));
    let i = cy * P.w + cx;
    if (which == 0u) {
        return lut[keep[i] & 255u];
    }
    if (which == 1u) {
        return lut[bare[i] & 255u];
    }
    return lut[full[i] & 255u];
}

fn pix(x: i32, y: i32) -> vec3<f32> {
    let cx = u32(clamp(x, 0, i32(P.w) - 1));
    let cy = u32(clamp(y, 0, i32(P.h) - 1));
    return src[cy * P.w + cx].xyz;
}

fn oklab(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((max(c, vec3<f32>(0.0)) + 0.055) / 1.055, vec3<f32>(2.4));
    let r = select(hi, lo, c <= vec3<f32>(0.04045));
    let l = 0.4122214708 * r.x + 0.5363325363 * r.y + 0.0514459929 * r.z;
    let m = 0.2119034982 * r.x + 0.6806995451 * r.y + 0.1073969566 * r.z;
    let s = 0.0883024619 * r.x + 0.2817188376 * r.y + 0.6299787005 * r.z;
    let q = pow(max(vec3<f32>(l, m, s), vec3<f32>(0.0)), vec3<f32>(1.0 / 3.0));
    return vec3<f32>(0.2104542553 * q.x + 0.7936177850 * q.y - 0.0040720468 * q.z,
                     1.9779984951 * q.x - 2.4285922050 * q.y + 0.4505937099 * q.z,
                     0.0259040371 * q.x + 0.7827717662 * q.y - 0.8086757660 * q.z);
}

// whether the needle has come to cell (x, y) at `p` (0..1) of a pass: each row its own front, set off in turn out from
// the start's row (alternately above and below), running out from the start's column, one side ahead of the other
// (alternately left and right), each at its own pace: a ragged stair
fn reached(x: u32, y: u32, p: f32) -> bool {
    let r = rows[y];
    let d = f32(abs(i32(x) - i32(P.c0)));
    let lag = select(r.w, r.z, i32(x) < i32(P.c0));
    return r.x + (d + lag) * r.y < p * P.total;
}

@compute @workgroup_size(16, 16)
fn sample(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.gw || id.y >= P.gh) {
        return;
    }
    let ci = id.y * P.gw + id.x;
    let x0 = P.ox + f32(id.x) * P.cell;
    let y0 = P.oy + f32(id.y) * P.cell;
    let px0 = i32(ceil(x0 - 0.5));
    let px1 = i32(ceil(x0 + P.cell - 0.5));
    let py0 = i32(ceil(y0 - 0.5));
    let py1 = i32(ceil(y0 + P.cell - 0.5));
    // full cross where the full layer covers the cell, its floss its own; half stitch elsewhere, its floss the rest
    var cov = 0.0;
    var n = 0.0;
    var isfull = 1.0;
    let haslayer = (P.flags & 128u) != 0u;
    if (haslayer) {
        for (var py = py0; py < py1; py++) {
            for (var px = px0; px < px1; px++) {
                cov += layer(2u, px, py);
                n += 1.0;
            }
        }
        isfull = select(0.0, 1.0, cov / max(n, 1.0) >= 0.35);
    }
    var k0 = 0u;
    var k1 = P.ncolors;
    if (isfull < 0.5 && P.nhalf > 0u) {
        k0 = P.ncolors;
        k1 = P.ncolors + P.nhalf;
    }
    var labs: array<vec3<f32>, 24>;
    for (var k = k0; k < k1; k++) {
        labs[k] = oklab(pal[k].xyz);
    }
    var votes: array<u32, 24>;
    var close: array<u32, 24>;                  // votes from pixels truly that floss's tone (not an edge's blend)
    var acc = vec3<f32>(0.0);
    var lsum = 0.0;
    var m = 0u;
    for (var py = py0; py < py1; py++) {
        for (var px = px0; px < px1; px++) {
            let c = pix(px, py);
            acc += c;
            if (haslayer && isfull > 0.5 && layer(2u, px, py) < 0.35) {   // the threshold that makes the cell built
                continue;                       // a built cell takes its colour from what is built in it alone
            }
            if ((P.flags & 2u) != 0u && (layer(0u, px, py) > 0.0 || layer(0u, px - 2, py) > 0.0
                || layer(0u, px + 2, py) > 0.0 || layer(0u, px, py - 2) > 0.0 || layer(0u, px, py + 2) > 0.0)) {
                continue;                       // the kept thread and its soft edge never vote: it is never cells
            }
            let l = oklab(c);
            lsum += l.x;
            m += 1u;
            var best = 1e9;
            var bi = k0;
            for (var k = k0; k < k1; k++) {
                let d = l - labs[k];
                let e = dot(d, d);
                if (e < best) {
                    best = e;
                    bi = k;
                }
            }
            votes[bi] += 1u;
            if (best < 0.0036) {
                close[bi] += 1u;
            }
        }
    }
    var win = k0;
    var most = 0u;
    for (var k = k0; k < k1; k++) {
        if (votes[k] > most) {
            most = votes[k];
            win = k;
        }
    }
    // in what is built a small tone that stands out (saturated, or dark against the rest: an eye's red, a lash
    // line) wins its cell from a quarter of it, when a sixth of the cell truly is that tone (an edge's blend that
    // happens to fall nearest a saturated floss never does)
    if (isfull > 0.5) {
        let lw = labs[win];
        var accent = length(lw.yz) * 2.0;
        for (var k = k0; k < k1; k++) {
            if (k != win && f32(votes[k]) * 4.0 >= f32(m) && f32(close[k]) * 6.0 >= f32(m) && votes[k] > 0u) {
                let lk = labs[k];
                let a = length(lk.yz) * 2.0 + max(lw.x - lk.x - 0.25, 0.0) * 2.0;
                if (a > accent + 0.08) {
                    accent = a;
                    win = k;
                }
            }
        }
    }
    var idx = f32(win);
    n = f32((py1 - py0) * (px1 - px0));
    let mean = acc / max(n, 1.0);
    var bareCell = false;
    if ((P.flags & 1u) != 0u) {
        let d = mean - P.ground.xyz;
        bareCell = sqrt(dot(d, d) / 3.0) <= P.ground.w;
    }
    if ((P.flags & 4u) != 0u) {
        bareCell = bareCell || layer(1u, i32(x0 + 0.5 * P.cell), i32(y0 + 0.5 * P.cell)) >= 0.5;
    }
    if (m == 0u && (P.flags & 2u) != 0u) {
        bareCell = true;                        // a cell all thread: the cloth under it
    }
    if (bareCell) {
        idx = -1.0;
    }
    // the half pass over the coverage up to 1 - LAG, the return pass a tenth of the coverage right behind it (what is
    // built is never left half stitched: whole again just after the front leaves it); keyed down it unpicks the same
    // way, each cell's top stroke a tenth before its bottom one
    let lag = 0.1;
    var legs = 0.0;
    if (reached(id.x, id.y, clamp(P.coverage / (1.0 - lag), 0.0, 1.0))) {
        legs = 1.0;
        if (isfull > 0.0 && reached(id.x, id.y, clamp((P.coverage - lag) / (1.0 - lag), 0.0, 1.0))) {
            legs = 2.0;
        }
    }
    if (legs == 0.0) {
        idx = -2.0;
    }
    fresh[ci] = vec4<f32>(idx, f32(P.step), legs, isfull);
}

@compute @workgroup_size(16, 16)
fn clean(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.gw || id.y >= P.gh) {
        return;
    }
    let ci = id.y * P.gw + id.x;
    var s = fresh[ci];
    if (s.x >= 0.0 && s.w < 0.5 && id.x > 0u && id.y > 0u && id.x + 1u < P.gw && id.y + 1u < P.gh) {
        let a = fresh[ci - 1u].x;
        let b = fresh[ci + 1u].x;
        let c = fresh[ci - P.gw].x;
        let d = fresh[ci + P.gw].x;
        if (a != s.x && b != s.x && c != s.x && d != s.x) {
            let na = select(0, 1, a == b) + select(0, 1, a == c) + select(0, 1, a == d);
            let nb = select(0, 1, b == c) + select(0, 1, b == d);
            if (na >= 2 && a >= 0.0) {
                s.x = a;
            } else if (nb >= 2 && b >= 0.0) {
                s.x = b;
            }
        }
    }
    state[ci] = s;
}

// the chance block (bx, by) slips this hold: with a `full` layer, what is built slips more (her blocks are the mosh),
// the half-stitched ground less; y 1 when most of the block is built
fn slip_chance(bx: u32, by: u32) -> vec2<f32> {
    if ((P.flags & 128u) == 0u) {
        return vec2<f32>(P.slip, 0.0);
    }
    var n = 0.0;
    var built = 0.0;
    for (var j = 0u; j < P.block; j++) {
        for (var i = 0u; i < P.block; i++) {
            let cx = bx * P.block + i;
            let cy = by * P.block + j;
            if (cx < P.gw && cy < P.gh) {
                built += select(0.0, 1.0, (fresh[cy * P.gw + cx].w % 2.0) > 0.5);
                n += 1.0;
            }
        }
    }
    let onher = built > 0.5 * n;
    return vec2<f32>(select(P.slip * 0.4, min(P.slip * 1.6, 1.0), onher), select(0.0, 1.0, onher));
}

@compute @workgroup_size(16, 16)
fn blocks_step(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.bw || id.y >= P.bh) {
        return;
    }
    let bi = id.y * P.bw + id.x;
    let epoch = P.step / P.hold;
    let b = blocks[bi];
    var m = vec2<f32>(0.0);
    var n = 0.0;
    for (var j = 0u; j < P.block; j++) {
        for (var i = 0u; i < P.block; i++) {
            let cx = id.x * P.block + i;
            let cy = id.y * P.block + j;
            if (cx < P.gw && cy < P.gh) {
                m += motion[cy * P.gw + cx].xy;
                n += 1.0;
            }
        }
    }
    let ch = slip_chance(id.x, id.y);
    let onher = ch.y > 0.5;
    if (rnd(P.seed, 0x5117u, bi, epoch) >= ch.x) {
        blocks[bi] = vec4<f32>(0.0);
        return;
    }
    if ((P.flags & 64u) == 0u) {
        m = vec2<f32>(0.0);
    }
    var drag = m / max(n, 1.0) * P.mscale / P.cell;
    if (onher) {
        // her blocks stand one or two whole cells off along her motion (the floats' way when she hardly moves), out
        // of register with the picture this hold: the check's squares broken at the block's edges
        var a = vec2<f32>(f32(select(P.fl_dir, 1, P.fl_dir == 0)), 0.0);
        if (length(drag) >= 0.1) {
            a = select(vec2<f32>(0.0, sign(drag.y)), vec2<f32>(sign(drag.x), 0.0), abs(drag.x) >= abs(drag.y));
        }
        let k = select(1.0, 2.0, rnd(P.seed, 0x511Au, bi, epoch) < 0.7);
        blocks[bi] = vec4<f32>(0.0, 0.0, a * k);
        return;
    }
    let mv = drag + b.xy;     // cells, with what was carried on
    let whole = round(mv);
    blocks[bi] = vec4<f32>(mv - whole, whole);
}

@compute @workgroup_size(16, 16)
fn carry(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.gw || id.y >= P.gh) {
        return;
    }
    let ci = id.y * P.gw + id.x;
    var s = fresh[ci];
    if ((P.flags & 16u) != 0u && s.x > -2.0) {
        let bx = id.x / P.block;
        let by = id.y / P.block;
        let bi = by * P.bw + bx;
        let epoch = P.step / P.hold;
        let bc = vec2<f32>(P.ox + (f32(bx * P.block) + 0.5 * f32(P.block)) * P.cell,
                           P.oy + (f32(by * P.block) + 0.5 * f32(P.block)) * P.cell);
        // no block reaching into the spared distance (its corner, not only its centre)
        let near = P.spare_r > 0.0
            && length(bc - vec2<f32>(P.spare_x, P.spare_y)) < P.spare_r + 0.71 * f32(P.block) * P.cell;
        let ch = slip_chance(bx, by);
        if (!near && rnd(P.seed, 0x5117u, bi, epoch) < ch.x) {
            let sh = blocks[bi].zw;
            let fx = i32(id.x) - i32(sh.x);
            let fy = i32(id.y) - i32(sh.y);
            if (fx >= 0 && fy >= 0 && fx < i32(P.gw) && fy < i32(P.gh)) {
                // her blocks: this frame's stitches a cell or two off; the ground's: the held ones dragged on
                let h = select(held[u32(fy) * P.gw + u32(fx)], fresh[u32(fy) * P.gw + u32(fx)], ch.y > 0.5);
                if (h.x > -2.0 && !((s.w % 2.0) > 0.5 && (h.w % 2.0) < 0.5)) {   // on her: only her stitches
                    s = h;
                    s.w += 2.0;                 // slipped: its block's edges catch the light and cast a shadow
                }
            }
        }
    }
    state[ci] = s;
}

// the direction (-1, 1) a float anchored at cell (x, y) runs: the other way from the cell's motion, `fl_dir` when it
// hardly moves
fn trail(x: u32, y: u32) -> i32 {
    if ((P.flags & 64u) != 0u) {
        let mx = motion[y * P.gw + x].x * P.mscale;
        if (abs(mx) > 0.15 * P.cell) {
            return select(1, -1, mx > 0.0);
        }
    }
    return P.fl_dir;
}

// whether a run of cells x0 .. x1 on row y comes within the spared distance of the spared point
fn spared(x0: i32, x1: i32, y: u32) -> bool {
    if (P.spare_r <= 0.0) {
        return false;
    }
    let xa = P.ox + f32(x0) * P.cell;
    let xb = P.ox + f32(x1 + 1) * P.cell;
    let yc = P.oy + (f32(y) + 0.5) * P.cell;
    let nx = clamp(P.spare_x, xa, xb);
    return length(vec2<f32>(nx - P.spare_x, yc - P.spare_y)) < P.spare_r;
}

// whether a cell of what is built lies within six cells of (x, y) (a sparse ring of probes)
fn near_built(x: i32, y: u32) -> bool {
    let probes = array<vec2<i32>, 14>(vec2(2, 0), vec2(-2, 0), vec2(4, 0), vec2(-4, 0), vec2(6, 0), vec2(-6, 0),
                                      vec2(0, 2), vec2(0, -2), vec2(0, 4), vec2(0, -4), vec2(3, 3), vec2(-3, 3),
                                      vec2(3, -3), vec2(-3, -3));
    for (var k = 0; k < 14; k++) {
        let px = x + probes[k].x;
        let py = i32(y) + probes[k].y;
        if (px >= 0 && px < i32(P.gw) && py >= 0 && py < i32(P.gh)
            && (state_in[u32(py) * P.gw + u32(px)].w % 2.0) > 0.5) {
            return true;
        }
    }
    return false;
}

// whether the picture at cell (x, y) moves a quarter of a cell or more since the frame before
fn moving(x: u32, y: u32) -> bool {
    return (P.flags & 64u) != 0u && length(motion[y * P.gw + x].xy) * P.mscale > 0.25 * P.cell;
}

// the signed length in cells of the float anchored at (x, y) on note k (0: none)
fn float_len(x: i32, y: u32, k: u32) -> i32 {
    if (x < 0 || x >= i32(P.gw)) {
        return 0;
    }
    let n = notes[k];
    let j = u32(n.x);
    let a = state_in[y * P.gw + u32(x)];
    if (a.x < 0.0) {
        return 0;
    }
    // over the half-stitched picture (with a `full` layer): fewer, longer runs, and only near what is built or where
    // the picture moves (a road under her, never a still sky)
    var often = 1.0;
    var longer = 1.0;
    if ((a.w % 2.0) < 0.5) {
        if (!near_built(x, y) && !moving(u32(x), y)) {
            return 0;
        }
        often = 0.4;
        longer = 1.8;
    }
    // satin: patches of rows let go together, more and larger as the level rises
    let q = clamp(P.fl_share * P.fl_level * min(n.z, 1.5), 0.0, 1.0);
    let region = field(f32(x), f32(y), 9.0, 4.0, 0xF100u + j);
    let inside = select(0.0, clamp((region - (1.0 - 0.7 * sqrt(q))) / 0.1, 0.0, 1.0), q > 0.0);
    if (rnd(P.seed, 0xF10Au + j, y * P.gw + u32(x), 1u) >= 0.35 * inside * often) {
        return 0;
    }
    let d = trail(u32(x), y);
    let r = rnd(P.seed, 0xF10Bu + j, y * P.gw + u32(x), 2u);
    let l = P.fl_length * P.fl_level * longer * (0.4 + 0.6 * r) * (0.6 + 0.4 * min(n.z, 1.5));
    let len = clamp(i32(round(l)), 2, i32(P.lmax));
    let e = clamp(x + len * d, 0, i32(P.gw) - 1);
    if (e == x || spared(min(x, e), max(x, e), y)) {
        return 0;
    }
    return e - x;
}

@compute @workgroup_size(16, 16)
fn floats(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.gw || id.y >= P.gh) {
        return;
    }
    let ci = id.y * P.gw + id.x;
    var best = vec4<f32>(0.0, -1.0, -1.0, 0.0);
    var bl = 0;
    let x = i32(id.x);
    for (var k = 0u; k < P.nnotes; k++) {
        for (var d = 0; d <= i32(P.lmax); d++) {
            for (var side = -1; side <= 1; side += 2) {
                let ax = x - side * d;        // an anchor running `side` covers this cell d cells on
                let l = float_len(ax, id.y, k);
                if (l != 0 && (d == 0 || (l > 0) == (side > 0)) && abs(l) >= d && abs(l) > bl) {
                    bl = abs(l);
                    let e = ax + l;
                    let a = state_in[id.y * P.gw + u32(ax)];
                    let age = notes[k].y;
                    let sag = min(P.fl_sag * P.cell * f32(bl) / max(P.fl_length, 1.0), P.cell / 3.0)
                        * (0.6 + 0.4 * min(age * 4.0, 1.0));
                    let mine = select(0.0, 100.0, d == 0);     // the anchor keeps its stitch: 100 more
                    best = vec4<f32>(f32(min(ax, e)), f32(max(ax, e)), a.x + mine, max(sag, 0.01));
                }
                if (d == 0) {
                    break;
                }
            }
        }
    }
    fl[ci] = best;
}

// the cloth at cell coordinates (u, v): an even-weave of low contrast, a small dark hole at each corner
fn cloth_at(u: f32, v: f32, aa: f32, lit: vec3<f32>) -> vec3<f32> {
    let a = floor(u * 4.0);
    let b = floor(v * 4.0);
    let over = (i32(a + b) & 1) == 0;
    let warp = 0.5 + 0.5 * cos(6.2831853 * (u * 4.0 - 0.5));
    let weft = 0.5 + 0.5 * cos(6.2831853 * (v * 4.0 - 0.5));
    let tex = select(weft, warp, over);
    var c = lit * (0.95 + 0.07 * tex);
    let du = min(u, 1.0 - u);
    let dv = min(v, 1.0 - v);
    let r = length(vec2<f32>(du, dv));
    let hole = 1.0 - smoothstep(0.075 - aa, 0.075 + aa, r);
    let rim = 1.0 - smoothstep(0.09, 0.2, r);
    c *= 1.0 - 0.10 * rim;
    return mix(c, lit * 0.72, hole);                // the cloth's own colour in shadow, never black
}

struct Stroke {
    d: f32,      // distance from the stroke's middle line, cell units
    t: f32,      // 0..1 along it
    a: f32,      // signed across, -1..1 of the half width
}

fn stroke(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, hw: f32) -> Stroke {
    let ab = b - a;
    let t = clamp(dot(p - a, ab) / dot(ab, ab), 0.0, 1.0);
    let q = a + ab * t;
    let n = normalize(vec2<f32>(-ab.y, ab.x));
    var s: Stroke;
    s.d = length(p - q);
    s.t = t;
    s.a = dot(p - q, n) / hw;
    return s;
}

// a thread's colour at a point of a stroke: round, a twist of light along it, darker where it dives into a hole
fn thread(col: vec3<f32>, s: Stroke, hw: f32, len: f32) -> vec3<f32> {
    let n = sqrt(max(1.0 - s.a * s.a, 0.0));
    let twist = 0.5 + 0.5 * sin(6.2831853 * (s.t * len / (hw * 1.25) + s.a * 0.55));
    let lightside = 0.5 - 0.5 * s.a;            // lit from above left
    var c = col * (0.62 + 0.34 * n + 0.08 * lightside) * (0.88 + 0.12 * twist);
    c += col * 0.18 * pow(n, 6.0) * twist + vec3<f32>(0.035) * (pow(n, 2.0) * twist + pow(n, 8.0));
    let end = min(s.t, 1.0 - s.t) * len;
    c *= mix(0.7, 1.0, smoothstep(0.0, 0.14, end));
    return c;
}

// the cloth's colour as the light reaches it (0 the night's cloth .. 1 full light): through the ramp's stops (the
// dawn's own colours: never a straight mix of plum into cream)
fn ramp(t: f32) -> vec3<f32> {
    if (P.nlight == 0u) {
        return mix(P.cloth.xyz, P.light.xyz, t);
    }
    let k0 = P.ncolors + P.nhalf;
    let x = clamp(t, 0.0, 1.0) * f32(P.nlight);
    let i = min(u32(floor(x)), P.nlight - 1u);
    var a = P.cloth.xyz;
    if (i > 0u) {
        a = pal[k0 + i - 1u].xyz;
    }
    return mix(a, pal[k0 + i].xyz, x - f32(i));
}

fn floss(i: f32) -> vec3<f32> {
    return pal[u32(clamp(i, 0.0, f32(P.ncolors + P.nhalf - 1u)))].xyz;
}

// whether cell (cx, cy) lies on what is built grown by one to three cells, the reach drawn per cell (a ragged,
// stitch-wise edge)
fn on_figure(cx: u32, cy: u32) -> bool {
    let reach = 1.2 + 1.8 * rnd(P.seed, 0xA6u, cy * P.gw + cx, 0u);
    for (var dy = -3; dy <= 3; dy++) {
        let y = i32(cy) + dy;
        if (y < 0 || y >= i32(P.gh)) {
            continue;
        }
        for (var dx = -3; dx <= 3; dx++) {
            let x = i32(cx) + dx;
            if (x < 0 || x >= i32(P.gw) || length(vec2<f32>(f32(dx), f32(dy))) > reach) {
                continue;
            }
            if ((state_in[u32(y) * P.gw + u32(x)].w % 2.0) > 0.5) {
                return true;
            }
        }
    }
    return false;
}

// the wash at cell (cx, cy): 0 none .. 1 bare cloth, nearer the light first; what is built (grown a little, ragged)
// later, and on it the spared point (her face) last; nothing with a rim: off the figure the light is the light's alone
fn wash_at(cx: u32, cy: u32, r: f32) -> f32 {
    if ((P.flags & 32u) == 0u) {
        return 0.0;
    }
    let p = vec2<f32>((f32(cx) + 0.5) / f32(P.gw) - 0.5, (f32(cy) + 0.5) / f32(P.gh) - 0.5);
    let toward = 0.5 - dot(p, vec2<f32>(P.wash_x, P.wash_y));      // 0 on the light's side, 1 across
    var w = P.wash * (1.0 + P.spread) - P.spread * toward + (r - 0.5) * 0.12;
    if (w <= 0.0) {
        return 0.0;
    }
    if ((P.flags & 128u) != 0u) {                   // without a `full` layer the whole picture is the figure
        if (!on_figure(cx, cy)) {
            return min(w, 1.0);
        }
        w -= 0.55;
    }
    if (P.spare_r > 0.0) {
        let c = vec2<f32>(P.ox + (f32(cx) + 0.5) * P.cell, P.oy + (f32(cy) + 0.5) * P.cell);
        let near = 1.0 - smoothstep(P.spare_r * 0.5, P.spare_r * 2.5, length(c - vec2<f32>(P.spare_x, P.spare_y)));
        w -= 0.7 * near;                            // her face last: it keeps its stitches and its colours longest
    }
    return clamp(w, 0.0, 1.0);
}

@compute @workgroup_size(16, 16)
fn draw(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let orig = src[i];
    let px = vec2<f32>(f32(id.x) + 0.5, f32(id.y) + 0.5);
    let gx = (px.x - P.ox) / P.cell;
    let gy = (px.y - P.oy) / P.cell;
    let cx = u32(clamp(floor(gx), 0.0, f32(P.gw - 1u)));
    let cy = u32(clamp(floor(gy), 0.0, f32(P.gh - 1u)));
    let u = gx - f32(cx);
    let v = gy - f32(cy);
    let aa = 0.7 / P.cell;
    let s = state_in[cy * P.gw + cx];
    if (s.x <= -2.0) {
        dst[i] = orig;
        return;
    }
    let cell = cy * P.gw + cx;
    let step = u32(s.y);
    let r0 = rnd(P.seed, step, cell, 11u);
    let r1 = rnd(P.seed, step, cell, 12u);
    let r2 = rnd(P.seed, step, cell, 13u);
    let r3 = rnd(P.seed, step, cell, 14u);
    let r4 = rnd(P.seed, step, cell, 15u);
    let wv = wash_at(cx, cy, rnd(P.seed, 0xA5u, cell, 0u));
    // the wash: the morning arriving from the light's side: the cloth sunlit, the floss fading toward the light, then
    // thinning to half stitch, then bare (sunlit) cloth
    let sun = smoothstep(0.0, 0.55, wv);
    let lit = ramp(sun);
    var c = cloth_at(u, v, aa, lit);
    let fl0 = fl[cell];
    let let_go = fl0.z >= 0.0 && fl0.z < 100.0;       // in a float's run, not its anchor: the stitch let go
    var legs = s.z;
    if (wv > 0.8) {
        legs = 0.0;
    } else if (wv > 0.5) {
        legs = min(legs, 1.0);
    }
    let isfull = (s.w % 2.0) > 0.5;
    if (s.x >= 0.0 && !let_go && legs > 0.0) {
        let col = mix(floss(s.x) * (0.96 + 0.08 * r0), ramp(max(sun, 0.35)), smoothstep(0.1, 0.6, wv) * 0.4);
        let thick = select(0.2, 0.245, isfull);     // full cross: the under stroke's ends show, the specks small
        let hw = thick * (0.95 + 0.1 * r1);
        let e = select(0.06, 0.03, isfull);
        let j = 0.035;
        let a1 = vec2<f32>(e + j * (r2 - 0.5), 1.0 - e + j * (r3 - 0.5));
        let b1 = vec2<f32>(1.0 - e + j * (r3 - 0.5), e + j * (r4 - 0.5));
        let a2 = vec2<f32>(e + j * (r4 - 0.5), e + j * (r0 - 0.5));
        let b2 = vec2<f32>(1.0 - e + j * (r1 - 0.5), 1.0 - e + j * (r2 - 0.5));
        let q = vec2<f32>(u, v);
        let len = length(b1 - a1);
        let over = legs >= 2.0;
        // the strokes' shadow on the cloth
        let sh = vec2<f32>(0.04, 0.06);
        var dsh = stroke(q - sh, a1, b1, hw).d;
        if (over) {
            dsh = min(dsh, stroke(q - sh, a2, b2, hw).d);
        }
        c *= 1.0 - 0.3 * (1.0 - smoothstep(hw * 0.7, hw * 1.5, dsh));
        let s1 = stroke(q, a1, b1, hw);
        let k1 = 1.0 - smoothstep(hw - aa, hw + aa, s1.d);
        var t1 = thread(col, s1, hw, len);
        if (over) {
            let s2 = stroke(q, a2, b2, hw);
            t1 *= 0.86 * (1.0 - 0.3 * (1.0 - smoothstep(hw * 0.95, hw * 1.6, s2.d)));   // the under leg, darker
            c = mix(c, t1, k1);
            let k2 = 1.0 - smoothstep(hw - aa, hw + aa, s2.d);
            c = mix(c, thread(col, s2, hw, len), k2);
        } else {
            c = mix(c, t1, k1);
        }
    }
    // a slipped block: a patch of stitches dragged over the others, lit along its top and left edges, shadowed along
    // its bottom and right
    if (s.w >= 2.0 && s.x >= 0.0) {
        let bu = (f32(cx % P.block) + u) / f32(P.block);
        let bv = (f32(cy % P.block) + v) / f32(P.block);
        c *= 1.0 - 0.38 * smoothstep(0.86, 1.0, max(bu, bv)) + 0.16 * (1.0 - smoothstep(0.0, 0.1, min(bu, bv)));
    }
    // floats: two strands along the row, from this row and the one above (sagging at most a third of a cell);
    // the shadow first, then the threads
    for (var up = 0u; up < 2u; up++) {
        if (cy < up) {
            break;
        }
        let f = fl[(cy - up) * P.gw + cx];
        if (f.z < 0.0) {
            continue;
        }
        let xa = P.ox + f.x * P.cell + 0.5 * P.cell;
        let xb = P.ox + (f.y + 1.0) * P.cell - 0.5 * P.cell;
        let yc = P.oy + (f32(cy - up) + 0.5) * P.cell;
        let sp = max(xb - xa, 1.0);
        let t = clamp((px.x - xa) / sp, 0.0, 1.0);
        let hw = 0.2 * P.cell;                  // each strand about 0.4 of a cell: one in each half of the row
        let past = max(max(xa - px.x, px.x - xb), 0.0);
        let col = mix(floss(f.z % 100.0), ramp(max(sun, 0.35)), smoothstep(0.1, 0.6, wv) * 0.4);
        for (var strand = 0u; strand < 2u; strand++) {
            let uneven = 0.55 + 0.9 * rnd(P.seed, u32(f.x) * 7u + strand, cy - up, 0x5A6u);
            let y = yc + f.w * uneven * 4.0 * t * (1.0 - t) + (f32(strand) - 0.5) * 0.48 * P.cell;
            let ds = length(vec2<f32>(px.y - y - 2.0, past));   // a soft plum shadow a couple of pixels down
            c = mix(c, lit * 0.6, 0.3 * (1.0 - smoothstep(hw, hw + 3.0, ds)));
            let dd = length(vec2<f32>(px.y - y, past));
            let k = 1.0 - smoothstep(hw - 0.7, hw + 0.7, dd);
            if (k > 0.0) {
                var st: Stroke;
                st.d = dd;
                st.t = t;
                st.a = clamp((px.y - y) / hw, -1.0, 1.0);
                c = mix(c, thread(col, st, hw / P.cell, sp / P.cell), k);
            }
        }
    }
    // the kept objects: never stitched, laid over as one couched thread with its shadow on the cloth
    if ((P.flags & 2u) != 0u) {
        let off = vec2<i32>(i32(round(-0.12 * P.cell)), i32(round(-0.18 * P.cell)));
        let m = layer(0u, i32(id.x), i32(id.y));
        let ms = layer(0u, i32(id.x) + off.x, i32(id.y) + off.y);
        c *= 1.0 - 0.35 * ms * (1.0 - m);
        // a thin kept line's pixels are its colour blended with the picture behind it, and its mask can be thinner
        // than the line drawn: take the colour of its most covered neighbour with the picture behind (4 px off the
        // line) taken back out, laid over at its cover relative to that core and a pixel wider, so a far thread stays
        // its own colour and width over the stitches, never their mix
        var hi = m;
        var kc = orig.xyz;
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let mm = layer(0u, i32(id.x) + dx, i32(id.y) + dy);
                if (mm > hi) {
                    hi = mm;
                    kc = pix(i32(id.x) + dx, i32(id.y) + dy);
                }
            }
        }
        if (hi > 0.0) {
            if (hi < 0.98) {
                let ring = array<vec2<i32>, 4>(vec2(4, 0), vec2(-4, 0), vec2(0, 4), vec2(0, -4));
                var lo = 2.0;
                var bg = orig.xyz;
                for (var k = 0; k < 4; k++) {
                    let q = vec2<i32>(i32(id.x), i32(id.y)) + ring[k];
                    let mm = layer(0u, q.x, q.y);
                    if (mm < lo) {
                        lo = mm;
                        bg = pix(q.x, q.y);
                    }
                }
                if (lo < 0.05) {
                    kc = clamp((kc - (1.0 - hi) * bg) / max(hi, 0.3), vec3<f32>(0.0), vec3<f32>(1.0));
                }
            }
            let tw = 0.94 + 0.06 * sin(6.2831853 * (px.x + px.y) / max(0.45 * P.cell, 2.0));
            c = mix(c, kc * tw, max(min(1.5 * m / hi, 1.0), 0.6 * hi));
        }
    }
    dst[i] = vec4<f32>(mix(orig.xyz, c, P.mix), orig.w);
}
