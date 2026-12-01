// OpenCV 5's antialiased lines on 8-bit masks (fx/lines.rs; imgproc/src/drawing.cpp, LINE_AA): every pixel of a mask
// run through the primitives OpenCV draws, in its order. A workgroup takes a 16 x 16 tile: its threads find the
// segments (groups) whose box meets the tile, in order, then each runs its pixel through their primitives:
//   a LINE (LineAA): the walk's step k along the major axis lands on the pixel's column (row), its minor coordinate
//     puts the pixel among the three it blends, the filter, slope and end tables give the weight a, and the byte goes
//     v += ((c - v) * a + 127) >> 8, twice;
//   a FILL (FillConvexPoly's scanlines): the pixel's scanline is in one of the fill's bands, over which the two edges
//     OpenCV walks stay: their x there (16 fractional bits) gives the span, every byte of it set to c.
// Primitives (12 words): w0 = kind | major << 1 | colour << 8; LINE: start, minor, step, count, the 9 end weights
// (9 bits each, 3 a word); FILL: first band, bands; then the box (x0, y0, x1, y1, inclusive) the pixels lie in.
// Bands (10 words): first and last scanline, each edge's x there and step (low 32 bits of OpenCV's int64), the same
// as floats (an x far off the frame is held at 2^30: only its side counts). Groups (8 words): the box, the first
// primitive and their count. The mask's bytes go to out[P.at + y * P.w + x], one u32 each.

struct Params {
    w: u32,
    h: u32,
    first: u32,         // the mask's first group
    groups: u32,        // and their count
    at: u32,            // the mask's first word in `out`
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> groups: array<u32>;
@group(0) @binding(2) var<storage, read> prims: array<u32>;
@group(0) @binding(3) var<storage, read> bands: array<u32>;
@group(0) @binding(4) var<storage, read> taps: array<i32>;      // drawing.cpp's FilterTable
@group(0) @binding(5) var<storage, read_write> out: array<u32>;

const PRIM: u32 = 12u;
const BAND: u32 = 10u;
const GROUP: u32 = 8u;
const FAR: i32 = 1073741824;            // 2^30: an edge's x this far off (16 fractional bits) only counts by its side

var<workgroup> hits: array<u32, 256>;
var<workgroup> list: array<u32, 256>;
var<workgroup> listed: u32;

fn word(i: u32) -> i32 {
    return bitcast<i32>(prims[i]);
}

// One blend of LineAA's ICV_PUT_POINT: the byte v toward c by a / 256, rounded, twice.
fn put(v: i32, c: i32, a: i32) -> i32 {
    let o = v + (((c - v) * a + 127) >> 8u);
    return o + (((c - o) * a + 127) >> 8u);
}

// LINE at p: the byte v of pixel (x, y) after it.
fn line_at(p: u32, x: i32, y: i32, v: i32) -> i32 {
    let w0 = prims[p];
    var along = x;
    var across = y;
    if (((w0 >> 1u) & 1u) == 1u) {
        along = y;
        across = x;
    }
    let k = along - word(p + 1u);
    let count = word(p + 4u);
    if (k < 0 || k > count) {
        return v;
    }
    let minor = word(p + 2u) + k * word(p + 3u);
    let d = across - ((minor >> 16u) - 1);
    if (d < 0 || d > 2) {
        return v;
    }
    let dist = (minor >> 11u) & 31;
    let e = u32(min(k, 2) * 3 + min(count - k, 2));
    let ep = i32((prims[p + 5u + e / 3u] >> (9u * (e % 3u))) & 0x1ffu);
    var f = taps[dist + 32];
    if (d == 1) {
        f = taps[dist];
    } else if (d == 2) {
        f = taps[63 - dist];
    }
    let a = ((ep * f) >> 8u) & 0xff;
    return put(v, i32((w0 >> 8u) & 0xffu), a);
}

// An edge's x on the k-th scanline of its band: OpenCV's int64 x + k dx, exact where it lies within 2^30 of the
// frame's left (its low 32 bits, wrapping), held at +-2^30 past that.
fn edge_x(lo: u32, dlo: u32, xf: u32, dxf: u32, k: i32) -> i32 {
    let approx = bitcast<f32>(xf) + f32(k) * bitcast<f32>(dxf);
    if (approx >= f32(FAR)) {
        return FAR;
    }
    if (approx <= -f32(FAR)) {
        return -FAR;
    }
    return bitcast<i32>(lo) + k * bitcast<i32>(dlo);
}

// FILL at p: the byte v of pixel (x, y) after it.
fn fill_at(p: u32, x: i32, y: i32, v: i32) -> i32 {
    let b0 = prims[p + 1u];
    let n = prims[p + 2u];
    for (var i = 0u; i < n; i = i + 1u) {
        let q = (b0 + i) * BAND;
        if (y < bitcast<i32>(bands[q]) || y > bitcast<i32>(bands[q + 1u])) {
            continue;
        }
        let k = y - bitcast<i32>(bands[q]);
        let x0 = edge_x(bands[q + 2u], bands[q + 3u], bands[q + 6u], bands[q + 7u], k);
        let x1 = edge_x(bands[q + 4u], bands[q + 5u], bands[q + 8u], bands[q + 9u], k);
        var left = x0;
        var right = x1;
        if (x0 > x1) {
            left = x1;
            right = x0;
        }
        let xx1 = (left + 65535) >> 16u;
        let xx2 = right >> 16u;
        if (xx2 >= 0 && xx1 < i32(P.w) && x >= xx1 && x <= xx2) {
            return i32((prims[p] >> 8u) & 0xffu);
        }
        return v;
    }
    return v;
}

@compute @workgroup_size(16, 16)
fn raster(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
          @builtin(local_invocation_index) t: u32) {
    let tx0 = i32(wg.x * 16u);
    let ty0 = i32(wg.y * 16u);
    let x = tx0 + i32(lid.x);
    let y = ty0 + i32(lid.y);
    let inside = x < i32(P.w) && y < i32(P.h);
    var v = 0;
    for (var base = 0u; base < P.groups; base = base + 256u) {
        // the groups of this run of 256 whose box meets the tile, listed in order
        let g = base + t;
        var hit = 0u;
        if (g < P.groups) {
            let q = (P.first + g) * GROUP;
            let gx0 = bitcast<i32>(groups[q]);
            let gy0 = bitcast<i32>(groups[q + 1u]);
            let gx1 = bitcast<i32>(groups[q + 2u]);
            let gy1 = bitcast<i32>(groups[q + 3u]);
            if (gx0 <= tx0 + 15 && gx1 >= tx0 && gy0 <= ty0 + 15 && gy1 >= ty0) {
                hit = 1u;
            }
        }
        hits[t] = hit;
        for (var s = 1u; s < 256u; s = s * 2u) {
            workgroupBarrier();
            var add = 0u;
            if (t >= s) {
                add = hits[t - s];
            }
            workgroupBarrier();
            hits[t] = hits[t] + add;
        }
        workgroupBarrier();
        if (hit == 1u) {
            list[hits[t] - 1u] = g;
        }
        if (t == 255u) {
            listed = hits[255];
        }
        let n = workgroupUniformLoad(&listed);
        // each pixel through the listed groups' primitives, in order
        for (var j = 0u; j < n; j = j + 1u) {
            let q = (P.first + list[j]) * GROUP;
            let p0 = groups[q + 4u];
            let pn = groups[q + 5u];
            for (var i = 0u; i < pn && inside; i = i + 1u) {
                let p = (p0 + i) * PRIM;
                if (x < word(p + 8u) || y < word(p + 9u) || x > word(p + 10u) || y > word(p + 11u)) {
                    continue;
                }
                if ((prims[p] & 1u) == 0u) {
                    v = line_at(p, x, y, v);
                } else {
                    v = fill_at(p, x, y, v);
                }
            }
        }
        workgroupBarrier();
    }
    if (inside) {
        out[P.at + u32(y) * P.w + u32(x)] = u32(v);
    }
}
