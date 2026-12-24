// sky (fx/sky.rs): a clip layer as table.carried_rgb and trued draw it, from the clip's own planes (fx/clip.rs),
// the sky's melts (sky.melt_light, melt_all) and its smear (SkyFx._smeared). Each kernel follows the numpy /
// OpenCV expression it stands for in float32 and in the same order; a product that numpy rounds before a sum goes
// through `exact`, so the compiler never fuses the two.
//
//   yuv      a crop of the clip's frame (P.w x P.h from (x0, y0)) from its planes: footage.yuv_rgb (each code
//            through the luts, the chroma sample over the pixels it covers, rounded half to even and clipped to a byte,
//            as cv2.add(..., dtype=CV_8U) does), times float32(1 / 255) (table.carried_rgb's read)
//   cubic    cv2.warpAffine(src, M, size, INTER_CUBIC, border) as OpenCV 5 draws a float picture: each pixel reads
//            src at (rows[y] + cols[x]) (genericWarp's float32 row and column terms, from the CPU), the bicubic weights
//            and sums of bicubicVec (A = -0.75, fused multiply-adds), OpenCV's border rule outside
//   grade    carried_rgb's clip to 0..1, then trued: gain, x ** (1 / gamma), the saturation about the BT.709 luma, the
//            clip, the toe onto the floor
//   ramp     a grade by ramps (table.painted on what carried reads): each pixel's luma (P.v0: the weights times
//            255) of the carried colours, unclipped as carried reads it, its step rint(luma * P.c) of the lookup
//            tables `tab` (P.n RGB steps each: a gradient map's, or the cool ramp's then the warm one's) clipped to
//            them; by warmth (P.flags 1) the two mixed by clip(warmth * P.a + P.b, 0, 1), the warmth red less blue
//            times 255 (table.warmed)
//   melt_light, melt_sums, melt_all   the melts, a column a thread (fx/sky.rs Melt)
//   carry_made, carry_own, smear_step, bled   a smear's step: the held picture carried a whole pixel a block along a
//            made-up flow or the new picture's own (framefx.mosh_carry, sky.carry), the new picture's
//            broken blocks laid in (sky.broken), the colours bled (sky.bled)

struct Params {
    w: u32,             // the plane written
    h: u32,
    sw: u32,            // the plane read (yuv: the clip's frame)
    sh: u32,
    x0: u32,            // yuv: the crop's top left in the frame
    y0: u32,
    n: u32,             // yuv: codes a lut (1 << depth); melt: 1 up, 0 down
    flags: u32,         // grade: 1 gain, 2 gamma, 4 saturation, 8 toe; yuv: 1 two bytes a sample
    cw: u32,            // yuv: the chroma planes' width and the subsampling
    sx: u32,
    sy: u32,
    border: u32,        // cubic: common.wgsl BORDER_*
    u_at: u32,          // yuv: the U and V planes' first samples
    v_at: u32,
    zero: u32,          // 0, unknown to the compiler: keeps a product from fusing into a sum
    pad: u32,
    a: f32,             // yuv: float32(1 / 255); grade: the power 1 / gamma; cubic: max(sw, 16); melt: the level
    b: f32,             // grade: the saturation; cubic: max(sh, 16); melt: STRETCH
    c: f32,             // grade: 1 / the toe's knee
    d: f32,
    v0: vec4<f32>,      // grade: the gain; cubic: the colour outside (BORDER_CONSTANT)
    v1: vec4<f32>,      // grade: the floor
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> planes: array<u32>;
@group(0) @binding(4) var<storage, read> tab: array<f32>;
@group(0) @binding(5) var<storage, read> tab2: array<f32>;
@group(0) @binding(6) var<storage, read_write> sums: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> aux: array<vec4<f32>>;

const L709 = vec3<f32>(0.2126, 0.7152, 0.0722);   // table.LUMA709, sky.LUMA (float32)

// x rounded to float32 on its own: what is computed from it is not fused with what made it.
fn exact(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ P.zero);
}

fn exact3(x: vec3<f32>) -> vec3<f32> {
    return bitcast<vec3<f32>>(bitcast<vec3<u32>>(x) ^ vec3<u32>(P.zero));
}

// numpy's float32 `rgb @ [0.2126, 0.7152, 0.0722]`: the three products, each rounded, summed left to right.
fn luma709(c: vec3<f32>) -> f32 {
    let p = exact3(c * L709);
    return (p.x + p.y) + p.z;
}

// ---------------------------------------------------------------- yuv
fn sample(i: u32) -> u32 {
    if ((P.flags & 1u) != 0u) {
        return (planes[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu;
    }
    return (planes[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu;
}

@compute @workgroup_size(16, 16)
fn yuv(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let x = P.x0 + id.x;
    let y = P.y0 + id.y;
    let n = P.n;
    if ((P.flags & 2u) != 0u) {
        // swscale's quick way: products of 16 bits cut down one by one, the chroma of every other row
        let at = ((y & ~1u) / P.sy) * P.cw + x / 2u;
        let l = ((i32(sample(y * P.sw + x)) * 8 - i32(P.v0.x)) * i32(P.v0.y)) >> 16u;
        let cb = i32(sample(P.u_at + at)) * 8 - 1024;
        let cr = i32(sample(P.v_at + at)) * 8 - 1024;
        let c = vec3<i32>(l + ((cr * i32(P.v0.z)) >> 16u), l + ((cb * i32(P.v1.x)) >> 16u) + ((cr * i32(P.v1.y)) >> 16u), l + ((cb * i32(P.v0.w)) >> 16u));
        dst[id.y * P.w + id.x] = vec4<f32>(vec3<f32>(clamp(c, vec3<i32>(0), vec3<i32>(255))) * P.a, 0.0);
        return;
    }
    let luma = tab[sample(y * P.sw + x)];
    let c = (y / P.sy) * P.cw + x / P.sx;
    let u = sample(P.u_at + c);
    let v = sample(P.v_at + c);
    let rgb = vec3<f32>(luma + tab[n + v], luma + (tab[2u * n + u] + tab[3u * n + v]), luma + tab[4u * n + u]);
    let q = clamp(round(rgb), vec3<f32>(0.0), vec3<f32>(255.0));
    dst[id.y * P.w + id.x] = vec4<f32>(q * P.a, 0.0);
}

// ---------------------------------------------------------------- cubic
fn tap(x: i32, y: i32) -> vec4<f32> {
    let bx = border(x, i32(P.sw), P.border);
    let by = border(y, i32(P.sh), P.border);
    if (bx < 0 || by < 0) {
        return P.v0;
    }
    return src[u32(by) * P.sw + u32(bx)];
}

// bicubicWeights (the vector one, A = -0.75): w0 = A (a b²), w3 = A (a² b), w1 = a² ((A + 2) a - (A + 3)) + 1 fused,
// w2 = 1 - w0 - w1 - w3.
fn weights(a: f32) -> vec4<f32> {
    let a2 = a * a;
    let b = 1.0 - a;
    let b2 = b * b;
    let w0 = exact(-0.75 * (a * b2));
    let w3 = exact(-0.75 * (a2 * b));
    let w1 = fma(a2, fma(1.25, a, -2.25), 1.0);
    return vec4<f32>(w0, w1, ((1.0 - w0) - w1) - w3, w3);
}

// cv2.warpAffine(..., INTER_NEAREST, border) as OpenCV 5 works it out: the map's place (float32, its row and column
// terms as `cubic` takes them) rounded half to even, that pixel or the border's
@compute @workgroup_size(16, 16)
fn nearest(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let sx = tab[2u * id.y] + tab2[2u * id.x];
    let sy = tab[2u * id.y + 1u] + tab2[2u * id.x + 1u];
    let vx = clamp(sx, -P.a, 2.0 * P.a);
    let vy = clamp(sy, -P.b, 2.0 * P.b);
    dst[id.y * P.w + id.x] = tap(i32(round(vx)), i32(round(vy)));
}

// A clip laid on a quad of the scene: tab[0..9] the homography (row-major) from the frame pixel's centre to the plane
// P.sw x P.sh read, (u, v) in its pixels from its top-left corner, up to a scale positive in front of the camera. Off
// the quad the edge's pixel is held; behind the camera, black. P.flags 1: the nearest pixel (a game's kept hard), else
// bilinear between pixel centres.
@compute @workgroup_size(16, 16)
fn quad_map(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let p = vec3<f32>(f32(id.x) + 0.5, f32(id.y) + 0.5, 1.0);
    let q = vec3<f32>(dot(vec3<f32>(tab[0], tab[1], tab[2]), p), dot(vec3<f32>(tab[3], tab[4], tab[5]), p),
                      dot(vec3<f32>(tab[6], tab[7], tab[8]), p));
    let o = id.y * P.w + id.x;
    if (!(q.z > 0.0)) {
        dst[o] = vec4<f32>(0.0);
        return;
    }
    let n = vec2<f32>(f32(P.sw), f32(P.sh));
    let uv = clamp(q.xy / q.z, vec2<f32>(0.0), n);
    if ((P.flags & 1u) != 0u) {
        let i = min(vec2<u32>(floor(uv)), vec2<u32>(P.sw - 1u, P.sh - 1u));
        dst[o] = src[i.y * P.sw + i.x];
        return;
    }
    let c = clamp(uv - 0.5, vec2<f32>(0.0), n - 1.0);
    let i0 = vec2<u32>(floor(c));
    let i1 = min(i0 + 1u, vec2<u32>(P.sw - 1u, P.sh - 1u));
    let f = c - floor(c);
    let top = mix(src[i0.y * P.sw + i0.x], src[i0.y * P.sw + i1.x], f.x);
    let bot = mix(src[i1.y * P.sw + i0.x], src[i1.y * P.sw + i1.x], f.x);
    dst[o] = mix(top, bot, f.y);
}

@compute @workgroup_size(16, 16)
fn cubic(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let sx = tab[2u * id.y] + tab2[2u * id.x];
    let sy = tab[2u * id.y + 1u] + tab2[2u * id.x + 1u];
    let vx = clamp(sx, -P.a, 2.0 * P.a);
    let vy = clamp(sy, -P.b, 2.0 * P.b);
    let fx = floor(vx);
    let fy = floor(vy);
    let wx = weights(vx - fx);
    let wy = weights(vy - fy);
    let ix = i32(fx) - 1;
    let iy = i32(fy) - 1;
    var acc = vec4<f32>(0.0);
    for (var r = 0; r < 4; r = r + 1) {
        let v0 = tap(ix, iy + r);
        let v1 = tap(ix + 1, iy + r);
        let v2 = tap(ix + 2, iy + r);
        let v3 = tap(ix + 3, iy + r);
        var s = fma(v1, vec4<f32>(wx.y), v0 * wx.x);
        s = fma(v2, vec4<f32>(wx.z), s);
        s = fma(v3, vec4<f32>(wx.w), s);
        acc = fma(s, vec4<f32>(wy[r]), acc);
    }
    dst[id.y * P.w + id.x] = acc;
}

// ---------------------------------------------------------------- grade
@compute @workgroup_size(16, 16)
fn grade(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    var x = clamp(src[i].xyz, vec3<f32>(0.0), vec3<f32>(1.0));
    if ((P.flags & 1u) != 0u) {
        x = exact3(x * P.v0.xyz);
    }
    if ((P.flags & 2u) != 0u) {
        x = pow(max(x, vec3<f32>(0.0)), vec3<f32>(P.a));
    }
    if ((P.flags & 4u) != 0u) {
        let y = luma709(x);
        x = y + exact3((x - y) * P.b);
    }
    x = clamp(x, vec3<f32>(0.0), vec3<f32>(1.0));
    if ((P.flags & 8u) != 0u) {
        let u = min(max(x.x, max(x.y, x.z)) * P.c, 1.0);
        let w = 1.0 - exact(u * u * (3.0 - exact(2.0 * u)));
        x = min(x + exact3(w * P.v1.xyz), vec3<f32>(1.0));
    }
    dst[i] = vec4<f32>(x, 0.0);
}

// A picture's colour by its luma through the ramps (and between the cool and the warm one by its warmth).
fn ramped(c: vec3<f32>) -> vec3<f32> {
    let luma = exact(c.x * P.v0.x) + exact(c.y * P.v0.y) + exact(c.z * P.v0.z);
    let k = u32(clamp(round(exact(luma * P.c)), 0.0, f32(P.n - 1u)));
    let lo = vec3<f32>(tab[3u * k], tab[3u * k + 1u], tab[3u * k + 2u]);
    if ((P.flags & 1u) == 0u) {
        return lo;
    }
    let j = 3u * (P.n + k);
    let hi = vec3<f32>(tab[j], tab[j + 1u], tab[j + 2u]);
    let u = clamp(exact(exact((c.x - c.z) * 255.0) * P.a) + P.b, 0.0, 1.0);
    return lo + exact3((hi - lo) * u);
}

@compute @workgroup_size(16, 16)
fn ramp(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < P.w && id.y < P.h) {
        let i = id.y * P.w + id.x;
        dst[i] = vec4<f32>(ramped(src[i].xyz), 0.0);
    }
}

// ---------------------------------------------------------------- melts
// a / b correctly rounded (a >= 0, b > 0), as numpy divides: of the floats round the GPU's quotient, the one whose
// exact residual a - c b is smallest (the even one on a tie).
fn div_rn(a: f32, b: f32) -> f32 {
    let q = bitcast<u32>(a / b);
    var best = bitcast<f32>(q);
    var err = abs(fma(-best, b, a));
    for (var d = 0u; d < 5u; d = d + 1u) {
        let bits = q + d - 2u;
        if (d == 2u || (d < 2u && q < 2u - d)) {
            continue;
        }
        let c = bitcast<f32>(bits);
        let e = abs(fma(-c, b, a));
        if (e < err || (e == err && (bits & 1u) == 0u)) {
            best = c;
            err = e;
        }
    }
    return best;
}

// A melt's result `out` at pixel (x, y) over the picture `img` it melted, kept inside its area (P.flags 1: tab2 holds
// the area's row ramps then its column ramps, picturefx.rect_ramps): img + (out - img) * (row * column).
fn melt_area(img: vec3<f32>, out: vec3<f32>, x: u32, y: u32) -> vec3<f32> {
    if ((P.flags & 1u) == 0u) {
        return out;
    }
    let m = exact(tab2[y] * tab2[P.h + x]);
    return img + exact3((out - img) * m);
}

// melt_light, a column a thread: sky.melt_light. P.n 1 up (the nearest dark row at or below), 0 down (at or
// above); P.a the level (a pixel whose luma is at most it is dark), P.b 1 / STRETCH (a power of two: d / STRETCH
// exactly), P.c the length (float32), tab the columns' shares. A light pixel within the reach of its edge takes its
// column at edge + d / STRETCH (rounded half to even, held to the frame), as much as (1 - d / reach)².
@compute @workgroup_size(64)
fn melt_light(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    if (x >= P.w) {
        return;
    }
    let h = i32(P.h);
    let up = P.n == 1u;
    let reach = max(exact(P.c * tab[x]), 0.001);
    var edge = select(-1, h, up);
    for (var k = 0; k < h; k = k + 1) {
        let y = select(k, h - 1 - k, up);
        let img = src[u32(y) * P.w + x].xyz;
        let dark = luma709(img) <= P.a;
        if (dark) {
            edge = y;
        }
        let lit = !dark && select(edge >= 0, edge < h, up);
        let d = f32(select(y - edge, edge - y, up));
        var a = 0.0;
        if (lit) {
            a = clamp(1.0 - div_rn(d, reach), 0.0, 1.0);
        }
        a = a * a;
        let s = select(f32(edge) - d * P.b, f32(edge) + d * P.b, up);
        let r = u32(clamp(round(s), 0.0, f32(h - 1)));
        let pulled = src[r * P.w + x].xyz;
        let out = img + exact3((pulled - img) * a);
        dst[u32(y) * P.w + x] = vec4<f32>(melt_area(img, out, x, u32(y)), 0.0);
    }
}

// melt_sums, a column a thread: the running sums of each column, row by row in float32 as np.cumsum adds them, into
// `sums` ((h + 1) rows, the first 0).
@compute @workgroup_size(64)
fn melt_sums(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    if (x >= P.w) {
        return;
    }
    var s = vec4<f32>(0.0);
    sums[x] = s;
    for (var y = 0u; y < P.h; y = y + 1u) {
        s = vec4<f32>(s.xyz + src[y * P.w + x].xyz, 0.0);
        sums[(y + 1u) * P.w + x] = s;
    }
}

// melt_all: sky.melt_all, each pixel the mean of its column over the rows round it its half-length reaches
// (round(0.5 * length * share), held to the frame), from the running sums. P.c the length, tab the shares.
@compute @workgroup_size(16, 16)
fn melt_all(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let half = i32(max(round(exact((0.5 * P.c) * tab[id.x])), 0.0));
    let y = i32(id.y);
    let lo = u32(clamp(y - half, 0, i32(P.h) - 1));
    let hi = u32(clamp(y + half, 0, i32(P.h) - 1)) + 1u;
    let s = sums[hi * P.w + id.x].xyz - sums[lo * P.w + id.x].xyz;
    let n = f32(hi - lo);
    let out = vec3<f32>(div_rn(s.x, n), div_rn(s.y, n), div_rn(s.z, n));
    let img = src[id.y * P.w + id.x].xyz;
    dst[id.y * P.w + id.x] = vec4<f32>(melt_area(img, out, id.x, id.y), 0.0);
}

// What a melt of every pixel left in `dst` coloured by the ramps again, P.v1.x of the way, inside its area (flags & 2;
// tab2: its rows then its columns) over the picture as it was (`src`).
@compute @workgroup_size(16, 16)
fn melt_again(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let ran = dst[i].xyz;
    var out = ran + exact3((ramped(ran) - ran) * P.v1.x);
    if ((P.flags & 2u) != 0u) {
        let img = src[i].xyz;
        out = img + exact3((out - img) * exact(tab2[id.y] * tab2[P.h + id.x]));
    }
    dst[i] = vec4<f32>(out, 0.0);
}

// ---------------------------------------------------------------- the smear (sky.SkyFx._smeared)
// The block of a w x h picture's pixel (x, y) in a grid of P.cw x P.n blocks, as sky.carry and broken index it:
// (x * gw) // w, (y * gh) // h, held to the grid.
fn block_of(x: u32, y: u32) -> u32 {
    let bx = min((x * P.cw) / P.w, P.cw - 1u);
    let by = min((y * P.n) / P.h, P.n - 1u);
    return by * P.cw + bx;
}

// What stood (mx, my) whole pixels behind (x, y), the frame's edge repeated past it (cv2.remap INTER_NEAREST,
// BORDER_REPLICATE at whole-pixel coordinates).
fn behind(x: u32, y: u32, mx: f32, my: f32) -> vec4<f32> {
    let sx = clamp(i32(x) - i32(mx), 0, i32(P.w) - 1);
    let sy = clamp(i32(y) - i32(my), 0, i32(P.h) - 1);
    return src[u32(sy) * P.w + u32(sx)];
}

// carry_made: one step of framefx.mosh_carry along a made-up flow's block moves (tab: gh x gw x 2, whole px),
// each pixel's block from tab2 (the w columns' blocks, then the h rows'), P.cw blocks a row.
@compute @workgroup_size(16, 16)
fn carry_made(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let b = u32(tab2[P.w + id.y]) * P.cw + u32(tab2[id.x]);
    dst[id.y * P.w + id.x] = behind(id.x, id.y, tab[2u * b], tab[2u * b + 1u]);
}

// carry_own: sky.carry along the new picture's own motion: the flow averaged over its blocks (`sums`: gw x gh,
// .xy small px) times the gain (P.a) and the full px a small px (P.b), rounded to whole pixels.
@compute @workgroup_size(16, 16)
fn carry_own(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let f = sums[block_of(id.x, id.y)].xy;
    let m = round(exact2(exact2(f * P.a) * P.b));
    dst[id.y * P.w + id.x] = behind(id.x, id.y, m.x, m.y);
}

fn exact2(x: vec2<f32>) -> vec2<f32> {
    return bitcast<vec2<f32>>(bitcast<vec2<u32>>(x) ^ vec2<u32>(P.zero));
}

// Whether pixel (x, y)'s block has broken through at the share P.a (tab: the break order, P.n x P.cw).
fn broke(x: u32, y: u32) -> bool {
    return tab[block_of(x, y)] < P.a;
}

// smear_step: held = the new picture (src) where its block has broken through, the held picture carried (sums)
// elsewhere.
@compute @workgroup_size(16, 16)
fn smear_step(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    dst[i] = select(sums[i], src[i], broke(id.x, id.y));
}

fn chroma(c: vec3<f32>) -> vec3<f32> {
    return c - luma709(c);
}

// bled: sky.bled, the smear's picture: the held picture (aux) where no block has broken, its chroma drifting
// toward the new one's (src) by P.b; the new picture where it has, keeping the chroma the carried picture (sums) had
// by P.c.
@compute @workgroup_size(16, 16)
fn bled(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let fresh = src[i].xyz;
    let cn = chroma(fresh);
    var out: vec3<f32>;
    if (broke(id.x, id.y)) {
        out = fresh + exact3((chroma(sums[i].xyz) - cn) * P.c);
    } else {
        let held = aux[i].xyz;
        out = held + exact3((cn - chroma(held)) * P.b);
    }
    dst[i] = vec4<f32>(out, 0.0);
}
