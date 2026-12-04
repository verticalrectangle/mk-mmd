// pixels (fx/pixels.rs; mkmmd.gpufx.pixels): the picture redrawn on a grid of canvas pixels, `cell` px a side from the
// frame's top-left corner, every cell one flat colour. A cell's colour is the most common colour among its samples
// (taps x taps of them over its square), never their mean: flat colours stay flat and an edge is a clean stair.
//
//   sample   a cell's figure colour and ground colour (P.gw x P.gh, a thread a cell): the figure read through the
//            squash about its pivot (a stamp pressed flat and wide), the ground at the cell itself where no figure was
//   fill     a ground cell the figure covered (none to read) takes the nearest ground cell of its row, else column
//   look     each cell's final colour and what it is: the figure (its shade dithered with its lit tone, a line
//            between its parts), a canvas pixel of outline round it, its drop shadow as a checker, the ground (kept,
//            or through the palette's ramps in ordered dither), the sparkles
//   expand   each pixel its cell's colour, as the mask keeps the figure or the ground as it was

struct Params {
    w: u32,
    h: u32,
    cell: u32,
    gw: u32,
    gh: u32,
    flags: u32,         // 1 a figure, 2 the ground dithered, 4 the shade dithered, 8 inner lines, 16 an outline,
                        // 32 a drop shadow
    part: u32,          // 0 everything, 1 the figure (the ground as it was), 2 the ground (the figure as it was)
    ramp: u32,          // the dither's ramp: 0 cool, 1 warm, 2 each cell's warmth picks
    ncool: u32,
    nwarm: u32,
    nspark: u32,
    taps: u32,          // samples a side of a cell
    dx: i32,            // the drop shadow's offset (cells)
    dy: i32,
    reach: u32,         // cells a shade looks for its lit tone
    pad: u32,
    sx: f32,            // the squash (x wider, y flatter) about the pivot (px)
    sy: f32,
    px: f32,
    py: f32,
    lo: f32,            // the dither's luma levels
    hi: f32,
    warmth: f32,
    lean: f32,
    line: vec4<f32>,    // the outline's (and the lines') colour
    shade: vec4<f32>,   // the drop shadow's colour
    back: vec4<f32>,    // the ground where none is to be found
    ink: vec4<f32>,     // the picture's own drawn lines' colour (flag 64: kept whole)
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> cov: array<vec4<f32>>;        // the figure's coverage (.x), the frame's
@group(0) @binding(4) var<storage, read_write> fig: array<vec4<f32>>;  // cells: the figure's colour, 1 where it is
@group(0) @binding(5) var<storage, read_write> gnd: array<vec4<f32>>;  // cells: the ground's colour, 1 where read
@group(0) @binding(6) var<storage, read_write> gnd2: array<vec4<f32>>; // cells: the ground filled, 0 where filled
@group(0) @binding(7) var<storage, read_write> outc: array<vec4<f32>>; // cells: the final colour and its class
@group(0) @binding(8) var<storage, read> ramps: array<vec4<f32>>;      // the cool ramp's stops, then the warm's (rgb, at)
@group(0) @binding(9) var<storage, read> sparks: array<vec4<f32>>;     // a sparkle: (x px, y px, shape, 0), colour

const MOST: u32 = 64u;                  // samples a cell at most (8 x 8)
const SAME: f32 = 0.0036;               // two samples are one colour within 0.06 (squared distance)
const PURE: f32 = 0.999;                // a sample wholly of the figure (its layer's byte 255) or of the ground (0)
const INK: f32 = 0.005;                 // a sample of the picture's own drawn line: within 0.07 of the line's colour
// a ground sample within a cell of the figure's layer is not read (the picture's own drawn outline round the figure
// and its antialiased edge lie there, not the ground): those cells take the ground beside them
// classes of a cell (outc.w)
const GROUND: f32 = 0.0;
const FILLED: f32 = 1.0;
const FIGURE: f32 = 2.0;
const OUTLINE: f32 = 3.0;
const SHADOW: f32 = 4.0;
const SPARK: f32 = 5.0;

var<private> BAYER: array<f32, 16> = array<f32, 16>(0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0,
                                                    13.0, 5.0);

fn has(f: u32) -> bool {
    return (P.flags & f) != 0u;
}

fn bayer(gx: u32, gy: u32) -> f32 {
    return (BAYER[(gy & 3u) * 4u + (gx & 3u)] + 0.5) / 16.0;
}

// The colour of `n` samples the most of the others are within SAME of (the first of equals).
fn mode(c: ptr<function, array<vec3<f32>, 64>>, n: u32) -> vec3<f32> {
    var best = 0u;
    var most = 0u;
    for (var i = 0u; i < n; i++) {
        var k = 0u;
        let a = (*c)[i];
        for (var j = 0u; j < n; j++) {
            let d = (*c)[j] - a;
            k += u32(dot(d, d) < SAME);
        }
        if (k > most) {
            most = k;
            best = i;
        }
    }
    return (*c)[best];
}

fn at(x: f32, y: f32) -> u32 {
    let xi = min(u32(max(x, 0.0)), P.w - 1u);
    let yi = min(u32(max(y, 0.0)), P.h - 1u);
    return yi * P.w + xi;
}

// Whether the figure's layer covers anything within a cell of (x, y) along a row or a column.
fn near(x: f32, y: f32) -> bool {
    for (var d = 1.0; d <= f32(P.cell); d += 1.0) {
        if (cov[at(x - d, y)].x > 0.0 || cov[at(x + d, y)].x > 0.0 || cov[at(x, y - d)].x > 0.0 ||
            cov[at(x, y + d)].x > 0.0) {
            return true;
        }
    }
    return false;
}

// The colour of the pixel nearest (x, y) wholly inside the figure (`inside`) or wholly outside it, within `r` px
// (.w 1), or nothing (.w 0): an edge cell's colour is a flat colour from beside it, never the edge's mix.
fn nearest(x: f32, y: f32, inside: bool, r: i32) -> vec4<f32> {
    let xi = i32(x);
    let yi = i32(y);
    for (var d = 1; d <= r; d++) {
        for (var t = -d; t <= d; t++) {
            for (var s = 0; s < 4; s++) {
                var px = xi + t;
                var py = yi - d;
                if (s == 1) { py = yi + d; } else if (s == 2) { px = xi - d; py = yi + t; } else if (s == 3) { px = xi + d; py = yi + t; }
                if (px >= 0 && py >= 0 && px < i32(P.w) && py < i32(P.h)) {
                    let k = u32(py) * P.w + u32(px);
                    let v = cov[k].x;
                    if ((inside && v >= PURE) || (!inside && v <= 1.0 - PURE)) {
                        return vec4<f32>(src[k].xyz, 1.0);
                    }
                }
            }
        }
    }
    return vec4<f32>(0.0);
}

@compute @workgroup_size(16, 16)
fn sample(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.gw || id.y >= P.gh) {
        return;
    }
    let i = id.y * P.gw + id.x;
    let c = f32(P.cell);
    let x0 = f32(id.x) * c;
    let y0 = f32(id.y) * c;
    let x1 = min(x0 + c, f32(P.w));
    let y1 = min(y0 + c, f32(P.h));
    let n = P.taps;
    let figured = has(1u);
    // samples wholly of the ground or the figure, and those on its edge (antialiased: a mix of the two)
    var g: array<vec3<f32>, 64>;
    var ge: array<vec3<f32>, 64>;
    var f: array<vec3<f32>, 64>;
    var fe: array<vec3<f32>, 64>;
    var ng = 0u;
    var nge = 0u;
    var nf = 0u;
    var nfe = 0u;
    var nink = 0u;
    for (var b = 0u; b < n; b++) {
        for (var a = 0u; a < n; a++) {
            let x = x0 + (f32(a) + 0.5) * (x1 - x0) / f32(n);
            let y = y0 + (f32(b) + 0.5) * (y1 - y0) / f32(n);
            let k = at(x, y);
            if (!figured) {
                g[ng] = src[k].xyz;
                ng++;
                continue;
            }
            let v = cov[k].x;
            let drawn = near(x, y);
            if (v <= 1.0 - PURE && !drawn) {
                g[ng] = src[k].xyz;
                ng++;
            } else if (v < 0.5 && !drawn) {
                ge[nge] = src[k].xyz;
                nge++;
            }
            // the figure as the squash carries it here
            let qx = P.px + (x - P.px) / P.sx;
            let qy = P.py + (y - P.py) / P.sy;
            if (qx >= 0.0 && qy >= 0.0 && qx < f32(P.w) && qy < f32(P.h)) {
                let q = at(qx, qy);
                let u = cov[q].x;
                if (u >= 0.5 && has(64u)) {
                    let e = src[q].xyz - P.ink.xyz;
                    nink += u32(dot(e, e) < INK);
                }
                if (u >= PURE) {
                    f[nf] = src[q].xyz;
                    nf++;
                } else if (u >= 0.5) {
                    fe[nfe] = src[q].xyz;
                    nfe++;
                }
            }
        }
    }
    let mid = vec2<f32>(0.5 * (x0 + x1), 0.5 * (y0 + y1));
    let r = i32(2u * P.cell + 2u);
    if (ng > 0u) {
        gnd[i] = vec4<f32>(mode(&g, ng), 1.0);
    } else if (nge > 0u) {
        let o = nearest(mid.x, mid.y, false, r);
        gnd[i] = vec4<f32>(select(mode(&ge, nge), o.xyz, o.w > 0.5), 1.0);
    } else {
        gnd[i] = vec4<f32>(P.back.xyz, 0.0);
    }
    if (2u * (nf + nfe) > n * n) {
        if (4u * nink >= n * n) {
            // the picture's own drawn line through the cell: kept whole, a canvas pixel wide
            fig[i] = vec4<f32>(P.ink.xyz, 1.0);
        } else if (nf > 0u) {
            fig[i] = vec4<f32>(mode(&f, nf), 1.0);
        } else {
            let q = vec2<f32>(P.px, P.py) + (mid - vec2<f32>(P.px, P.py)) / vec2<f32>(P.sx, P.sy);
            let o = nearest(q.x, q.y, true, r);
            fig[i] = vec4<f32>(select(mode(&fe, nfe), o.xyz, o.w > 0.5), 1.0);
        }
    } else {
        fig[i] = vec4<f32>(0.0);
    }
}

@compute @workgroup_size(16, 16)
fn fill(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.gw || id.y >= P.gh) {
        return;
    }
    let i = id.y * P.gw + id.x;
    let here = gnd[i];
    if (here.w > 0.5) {
        gnd2[i] = here;
        return;
    }
    let gx = i32(id.x);
    let gy = i32(id.y);
    for (var d = 1; d < i32(max(P.gw, P.gh)); d++) {
        for (var s = 0; s < 4; s++) {
            var x = gx;
            var y = gy;
            if (s == 0) { x = gx - d; } else if (s == 1) { x = gx + d; } else if (s == 2) { y = gy - d; } else { y = gy + d; }
            if (x >= 0 && y >= 0 && x < i32(P.gw) && y < i32(P.gh)) {
                let o = gnd[u32(y) * P.gw + u32(x)];
                if (o.w > 0.5) {
                    // two cells further on where it can: the cells at the hole's rim hold the picture's own drawn
                    // outline round the figure, not the ground
                    let fx_ = x + select(0, select(-2, 2, s == 1), s < 2);
                    let fy_ = y + select(select(-2, 2, s == 3), 0, s < 2);
                    if (fx_ >= 0 && fy_ >= 0 && fx_ < i32(P.gw) && fy_ < i32(P.gh)) {
                        let p = gnd[u32(fy_) * P.gw + u32(fx_)];
                        if (p.w > 0.5) {
                            gnd2[i] = vec4<f32>(p.xyz, 0.0);
                            return;
                        }
                    }
                    gnd2[i] = vec4<f32>(o.xyz, 0.0);
                    return;
                }
            }
        }
    }
    gnd2[i] = vec4<f32>(P.back.xyz, 0.0);
}

// A ramp's colour for luma `l` at threshold `t`: the stop below or the stop above, by how far between them it is.
fn ramp_at(first: u32, n: u32, l: f32, t: f32) -> vec3<f32> {
    if (n == 0u) {
        return P.back.xyz;
    }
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

// Cell (gx, gy)'s ground: kept, or through the palette's ramps in ordered dither.
fn ground(gx: u32, gy: u32, c: vec3<f32>) -> vec3<f32> {
    if (!has(2u)) {
        return c;
    }
    let l = clamp((luma(c) - P.lo) / max(P.hi - P.lo, 1e-6), 0.0, 1.0);
    let t = bayer(gx, gy);
    var warm = P.ramp == 1u;
    if (P.ramp == 2u) {
        warm = clamp((c.x - c.z) * P.warmth + 0.5 + P.lean, 0.0, 1.0) > bayer(gx + 2u, gy + 1u);
    }
    if (warm) {
        return ramp_at(P.ncool, P.nwarm, l, t);
    }
    return ramp_at(0u, P.ncool, l, t);
}

fn isfig(x: i32, y: i32) -> bool {
    if (x < 0 || y < 0 || x >= i32(P.gw) || y >= i32(P.gh)) {
        return false;
    }
    return fig[u32(y) * P.gw + u32(x)].w > 0.5;
}

// Whether a ground cell touches the figure (its outline).
fn rim(x: i32, y: i32) -> bool {
    if (isfig(x, y)) {
        return false;
    }
    for (var b = -1; b <= 1; b++) {
        for (var a = -1; a <= 1; a++) {
            if (isfig(x + a, y + b)) {
                return true;
            }
        }
    }
    return false;
}

fn chroma(c: vec3<f32>) -> vec3<f32> {
    return c / max(c.x + c.y + c.z, 1e-3);
}

// Whether `lit` is the lit tone of the shade `c`: the same hue, lighter by a step.
fn tone_of(c: vec3<f32>, lit: vec3<f32>) -> bool {
    let a = luma(c);
    let b = luma(lit);
    let d = chroma(lit) - chroma(c);
    return b > a * 1.06 + 0.015 && b < a * 2.2 + 0.1 && dot(d, d) < 0.0036;
}

// Whether two colours of the figure are two parts (a line between them), not one part's two tones.
fn parts(a: vec3<f32>, b: vec3<f32>) -> bool {
    let d = a - b;
    return dot(d, d) > 0.0144 && !tone_of(a, b) && !tone_of(b, a);
}

@compute @workgroup_size(16, 16)
fn look(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.gw || id.y >= P.gh) {
        return;
    }
    let i = id.y * P.gw + id.x;
    let gx = i32(id.x);
    let gy = i32(id.y);
    var out = vec4<f32>(0.0);
    let f = fig[i];
    if (f.w > 0.5) {
        var c = f.xyz;
        if (has(4u) && ((id.x + id.y) & 1u) == 1u) {
            // a shade's cells in a checker with its lit tone, where that tone is near
            let r = i32(P.reach);
            var best = 1e9;
            for (var b = -r; b <= r; b++) {
                for (var a = -r; a <= r; a++) {
                    if (isfig(gx + a, gy + b)) {
                        let o = fig[u32(gy + b) * P.gw + u32(gx + a)].xyz;
                        if (tone_of(f.xyz, o)) {
                            let e = f32(a * a + b * b);
                            if (e < best) {
                                best = e;
                                c = o;
                            }
                        }
                    }
                }
            }
        }
        if (has(8u)) {
            if ((isfig(gx + 1, gy) && parts(f.xyz, fig[i + 1u].xyz)) ||
                (isfig(gx, gy + 1) && parts(f.xyz, fig[i + P.gw].xyz))) {
                c = P.line.xyz;
            }
        }
        out = vec4<f32>(c, FIGURE);
    } else if (has(1u) && has(16u) && rim(gx, gy)) {
        out = vec4<f32>(P.line.xyz, OUTLINE);
    } else if (has(1u) && has(32u) && ((id.x + id.y) & 1u) == 0u &&
               (isfig(gx - P.dx, gy - P.dy) || (has(16u) && rim(gx - P.dx, gy - P.dy)))) {
        out = vec4<f32>(P.shade.xyz, SHADOW);
    } else {
        let g = gnd2[i];
        out = vec4<f32>(ground(id.x, id.y, g.xyz), select(FILLED, GROUND, g.w > 0.5));
    }
    // the sparkles: a dot or a plus sign, each in a canvas pixel of outline (first every ring, then every sparkle on
    // top, so one sparkle's ring never cuts another)
    let c = f32(P.cell);
    for (var pass_ = 0; pass_ < 2; pass_++) {
        for (var s = 0u; s < P.nspark; s++) {
            let p = sparks[2u * s];
            let ax = abs(gx - i32(floor(p.x / c)));
            let ay = abs(gy - i32(floor(p.y / c)));
            let arm = i32(p.z);
            let inside = (ax == 0 && ay <= arm) || (ay == 0 && ax <= arm);
            let ring = (ax <= 1 && ay <= arm) || (ay <= 1 && ax <= arm) || (ax == 0 && ay == arm + 1) ||
                       (ay == 0 && ax == arm + 1);
            if (pass_ == 1 && inside) {
                out = vec4<f32>(sparks[2u * s + 1u].xyz, SPARK);
            } else if (pass_ == 0 && ring && !inside && has(16u)) {
                out = vec4<f32>(P.line.xyz, SPARK);
            }
        }
    }
    outc[i] = out;
}

@compute @workgroup_size(16, 16)
fn expand(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let gx = id.x / P.cell;
    let gy = id.y / P.cell;
    let k = gy * P.gw + gx;
    let o = outc[k];
    var c = o.xyz;
    if (P.part == 1u && o.w == GROUND) {
        c = src[i].xyz;
    } else if (P.part == 2u) {
        if (has(1u) && cov[i].x >= 0.5) {
            c = src[i].xyz;
        } else if (o.w >= FIGURE) {
            c = ground(gx, gy, gnd2[k].xyz);
        }
    }
    dst[i] = vec4<f32>(c, src[i].w);
}
