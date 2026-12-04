// screens (fx/screens.rs; mkmmd.gpufx.screens): a toy television drawn on the canvas's grid of `cell` px, one pass a
// set over its tile (P.tx0 .. P.tx1, P.ty0 .. P.ty1 in cells): a rounded box in its colour with a canvas pixel of
// outline, two knobs, an aerial, a checker drop shadow, and on its screen a clip's frame read from its own planes
// (fx/clip.rs; fx_sky.wgsl `yuv`'s sums) through the palette's ramps in ordered dither. A set that has just landed is
// squashed about its foot. Every pixel takes its cell's colour; under a `ground` mask the figure stays as it was.

struct Params {
    w: u32,
    h: u32,
    cell: u32,
    flags: u32,         // 1 the figure kept (its coverage in `cov`), 2 the clip mirrored, 4 two bytes a sample
    tx0: u32,           // the set's tile (cells)
    ty0: u32,
    tx1: u32,
    ty1: u32,
    ramp: u32,          // 0 cool, 1 warm, 2 each cell's warmth picks
    ncool: u32,
    nwarm: u32,
    n: u32,             // codes a lut (1 << depth)
    fw: u32,            // the clip's frame and its chroma planes
    fh: u32,
    cw: u32,
    subx: u32,
    suby: u32,
    u_at: u32,
    v_at: u32,
    pad: u32,
    dx: i32,            // the drop shadow (cells)
    dy: i32,
    pad2: u32,
    pad3: u32,
    sx: f32,            // the squash about the set's foot
    sy: f32,
    lo: f32,
    hi: f32,
    warmth: f32,
    lean: f32,
    a: f32,             // float32(1 / 255)
    pad4: f32,
    body: vec4<f32>,
    line: vec4<f32>,
    shade: vec4<f32>,
    knob: vec4<f32>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> cov: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> planes: array<u32>;
@group(0) @binding(5) var<storage, read> tab: array<f32>;
@group(0) @binding(6) var<storage, read> ramps: array<vec4<f32>>;

var<private> BAYER: array<f32, 16> = array<f32, 16>(0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0,
                                                    13.0, 5.0);

fn bayer(gx: u32, gy: u32) -> f32 {
    return (BAYER[(gy & 3u) * 4u + (gx & 3u)] + 0.5) / 16.0;
}

fn ramp_at(first: u32, n: u32, l: f32, t: f32) -> vec3<f32> {
    var k = first;
    for (var j = first; j + 1u < first + n; j++) {
        if (l >= ramps[j].w) {
            k = j;
        }
    }
    if (k + 1u >= first + n || l <= ramps[k].w) {
        return ramps[k].xyz;
    }
    let a = ramps[k];
    let b = ramps[k + 1u];
    let u = (l - a.w) / max(b.w - a.w, 1e-6);
    return select(a.xyz, b.xyz, u > t);
}

fn dither(c: vec3<f32>, gx: u32, gy: u32) -> vec3<f32> {
    let l = clamp((luma(c) - P.lo) / max(P.hi - P.lo, 1e-6), 0.0, 1.0);
    var warm = P.ramp == 1u;
    if (P.ramp == 2u) {
        warm = clamp((c.x - c.z) * P.warmth + 0.5 + P.lean, 0.0, 1.0) > bayer(gx + 2u, gy + 1u);
    }
    if (warm) {
        return ramp_at(P.ncool, P.nwarm, l, bayer(gx, gy));
    }
    return ramp_at(0u, P.ncool, l, bayer(gx, gy));
}

fn code(i: u32) -> u32 {
    if ((P.flags & 4u) != 0u) {
        return (planes[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu;
    }
    return (planes[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu;
}

// The clip's pixel (x, y) in RGB (0..1), as fx_sky.wgsl's `yuv` sums it.
fn clip_rgb(x: u32, y: u32) -> vec3<f32> {
    let n = P.n;
    let luma_ = tab[code(y * P.fw + x)];
    let c = (y / P.suby) * P.cw + x / P.subx;
    let u = code(P.u_at + c);
    let v = code(P.v_at + c);
    let rgb = vec3<f32>(luma_ + tab[n + v], luma_ + (tab[2u * n + u] + tab[3u * n + v]), luma_ + tab[4u * n + u]);
    return clamp(round(rgb), vec3<f32>(0.0), vec3<f32>(255.0)) * P.a;
}

// The set's shape in its tile's cells (tw x th), squashed: 0 nothing, 1 body, 2 screen, 3 knob, 4 line (outline,
// aerial, the screen's rim, a knob's rim), 5 aerial tip.
struct Shape {
    bx0: f32,
    by0: f32,
    bx1: f32,
    by1: f32,
    r: f32,
    sx0: f32,
    sy0: f32,
    sx1: f32,
    sy1: f32,
    kx: f32,
    kr: f32,
    top: f32,
}

fn shape_of(tw: f32, th: f32) -> Shape {
    var s: Shape;
    let m = 1.0;
    s.top = m;
    let ah = max(2.0, round(0.2 * th));
    s.bx0 = m + 1.0;
    s.by0 = m + ah;
    s.bx1 = tw - m - 1.0 - f32(max(P.dx, 0));
    s.by1 = th - m - 1.0 - f32(max(P.dy, 0));
    let bw = s.bx1 - s.bx0;
    let bh = s.by1 - s.by0;
    s.r = max(1.0, round(0.16 * min(bw, bh)));
    let pad = max(1.0, round(0.07 * min(bw, bh)));
    let kw = max(3.0, round(0.24 * bw));
    s.sx0 = s.bx0 + pad;
    s.sy0 = s.by0 + pad;
    s.sx1 = s.bx1 - kw;
    s.sy1 = s.by1 - pad;
    s.kx = s.bx1 - 0.5 * kw;
    s.kr = max(1.0, round(0.28 * kw));
    return s;
}

// Whether (x, y) (a cell's middle) is inside the rounded box (x0, y0) .. (x1, y1) of corner radius r.
fn in_round(x: f32, y: f32, x0: f32, y0: f32, x1: f32, y1: f32, r: f32) -> bool {
    if (x < x0 || y < y0 || x > x1 || y > y1) {
        return false;
    }
    let cx = clamp(x, x0 + r, x1 - r);
    let cy = clamp(y, y0 + r, y1 - r);
    let d = vec2<f32>(x - cx, y - cy);
    return dot(d, d) <= r * r;
}

fn on_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> bool {
    let ab = b - a;
    let t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-6), 0.0, 1.0);
    let d = p - (a + t * ab);
    return dot(d, d) <= 0.36;
}

// What the set is at (x, y) (cell middles in its tile's frame), before its outline.
fn part(s: Shape, x: f32, y: f32) -> u32 {
    if (in_round(x, y, s.bx0, s.by0, s.bx1, s.by1, s.r)) {
        if (in_round(x, y, s.sx0 + 1.0, s.sy0 + 1.0, s.sx1 - 1.0, s.sy1 - 1.0, max(s.r - 1.0, 1.0))) {
            return 2u;
        }
        if (in_round(x, y, s.sx0, s.sy0, s.sx1, s.sy1, s.r)) {
            return 4u;
        }
        for (var k = 0; k < 2; k++) {
            let ky = s.by0 + (s.by1 - s.by0) * (0.33 + 0.34 * f32(k));
            let d = vec2<f32>(x - s.kx, y - ky);
            let e = dot(d, d);
            if (e <= s.kr * s.kr) {
                return select(4u, 3u, e <= (s.kr - 1.0) * (s.kr - 1.0));
            }
        }
        return 1u;
    }
    let mid = 0.5 * (s.bx0 + s.bx1);
    let reach = min(s.by0 - s.top, 0.5 * (s.bx1 - s.bx0));
    let p = vec2<f32>(x, y);
    for (var k = -1; k <= 1; k += 2) {
        let tip = vec2<f32>(mid + f32(k) * 0.7 * reach, s.top + 0.5);
        let t = tip - p;
        if (dot(t, t) <= 0.5) {
            return 5u;
        }
        if (on_segment(p, vec2<f32>(mid, s.by0), tip)) {
            return 4u;
        }
    }
    return 0u;
}

fn rimmed(s: Shape, x: f32, y: f32) -> bool {
    for (var b = -1; b <= 1; b++) {
        for (var a = -1; a <= 1; a++) {
            if (in_round(x + f32(a), y + f32(b), s.bx0, s.by0, s.bx1, s.by1, s.r)) {
                return true;
            }
        }
    }
    return false;
}

@compute @workgroup_size(16, 16)
fn tv(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = P.tx0 * P.cell + id.x;
    let y = P.ty0 * P.cell + id.y;
    if (x >= min(P.tx1 * P.cell, P.w) || y >= min(P.ty1 * P.cell, P.h)) {
        return;
    }
    let i = y * P.w + x;
    if ((P.flags & 1u) != 0u && cov[i].x >= 0.5) {
        return;
    }
    let gx = x / P.cell;
    let gy = y / P.cell;
    let tw = f32(P.tx1 - P.tx0);
    let th = f32(P.ty1 - P.ty0);
    let s = shape_of(tw, th);
    // the cell's middle in the tile, carried back through the squash about the set's foot
    let foot = vec2<f32>(0.5 * (s.bx0 + s.bx1), s.by1);
    let cxy = vec2<f32>(f32(gx - P.tx0) + 0.5, f32(gy - P.ty0) + 0.5);
    let q = foot + (cxy - foot) / vec2<f32>(P.sx, P.sy);
    var what = part(s, q.x, q.y);
    if (what == 0u && rimmed(s, q.x, q.y)) {
        what = 4u;
    }
    var c = vec3<f32>(0.0);
    if (what == 0u) {
        let o = q - vec2<f32>(f32(P.dx), f32(P.dy));
        if (((gx + gy) & 1u) == 0u && (part(s, o.x, o.y) != 0u || rimmed(s, o.x, o.y))) {
            c = P.shade.xyz;
        } else {
            return;
        }
    } else if (what == 1u) {
        c = P.body.xyz;
    } else if (what == 3u || what == 5u) {
        c = P.knob.xyz;
    } else if (what == 4u) {
        c = P.line.xyz;
    } else {
        // the screen: the clip's frame fitted to cover it, the cell's footprint averaged, then dithered
        let sw = s.sx1 - s.sx0 - 2.0;
        let sh = s.sy1 - s.sy0 - 2.0;
        var u = (q.x - s.sx0 - 1.0) / max(sw, 1.0);
        let v = (q.y - s.sy0 - 1.0) / max(sh, 1.0);
        if ((P.flags & 2u) != 0u) {
            u = 1.0 - u;
        }
        let fa = f32(P.fw) / f32(P.fh);
        let sa = sw / max(sh, 1.0);
        var cw = f32(P.fw);
        var ch = f32(P.fh);
        if (fa > sa) {
            cw = ch * sa;
        } else {
            ch = cw / sa;
        }
        let ox = 0.5 * (f32(P.fw) - cw);
        let oy = 0.5 * (f32(P.fh) - ch);
        let du = cw / max(sw, 1.0) / P.sx;
        let dv = ch / max(sh, 1.0) / P.sy;
        var sum = vec3<f32>(0.0);
        for (var b = 0; b < 3; b++) {
            for (var a = 0; a < 3; a++) {
                let fx = clamp(ox + u * cw + (f32(a) - 1.0) * du / 3.0, 0.0, f32(P.fw - 1u));
                let fy = clamp(oy + v * ch + (f32(b) - 1.0) * dv / 3.0, 0.0, f32(P.fh - 1u));
                sum += clip_rgb(u32(fx), u32(fy));
            }
        }
        c = dither(sum / 9.0, gx, gy);
    }
    dst[i] = vec4<f32>(c, src[i].w);
}
