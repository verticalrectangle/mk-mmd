// contours (fx/contours.rs; mkmmd.gpufx.contours): bands travelling out from a figure's outline as contours of her
// silhouette, behind her.
//   seed   each pixel the figure covers at least half (`fig`, its layer's coverage; or with P.ink the picture's own
//          pixels near the ink colour, `src`) its own seed, the rest none
//   flood  a jump flood pass at P.step: each pixel's nearest seed among its own and those of the pixels P.step away
//          round it (passes of halving steps leave about every pixel its nearest pixel of the figure)
//   lay    each pixel's distance from the outline (to its seed's centre, less half a pixel); each band (r, w, opacity
//          in `bands`, oldest first, then the stripes' colours) painted where that distance lies r .. r + w, in its
//          stripes from the outline out, their edges antialiased; kept off the figure by her coverage. With P.close
//          her outline closed first (seed_out: the pixels past her dilation, flooded as `far_seeds`; a pixel nearer
//          than P.close to none of them is hers), and with P.ground a band paints only where the picture is the
//          ground just beside the outline it left (a panel's own colour: it stays in its panel, behind a snow dot)
//   field  each pixel's distance from the outline alone, into `field_px` (a key's outline front: fx/key.rs)

struct Params {
    w: u32,
    h: u32,
    step: u32,
    nbands: u32,
    nstripes: u32,
    ink: u32,           // 1: the figure is the picture's pixels within `tol` of `color` (fading out by twice it)
    tol: f32,
    pad0: u32,
    color: vec4<f32>,
    close: f32,         // px: gaps in her outline narrower than twice it closed before the bands are laid (0: none)
    ground: u32,        // 1: a band paints only the ground beside the outline it left (a panel's own colour)
    gtol: f32,          // ... the colour distance that ground may differ by
    pad1: f32,
}

const NONE: u32 = 0xffffffffu;

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> fig: array<u32>;
@group(0) @binding(4) var<storage, read> lut: array<f32>;
@group(0) @binding(5) var<storage, read_write> seeds: array<u32>;     // y << 16 | x of the nearest seed, or NONE
@group(0) @binding(6) var<storage, read_write> out_seeds: array<u32>;
@group(0) @binding(7) var<storage, read> bands: array<vec4<f32>>;

@group(0) @binding(8) var<storage, read_write> field_px: array<f32>;  // field: px from the outline
@group(0) @binding(9) var<storage, read> far_seeds: array<u32>;       // lay with a close: nearest pixel past the dilation

fn cover(i: u32) -> f32 {
    if (P.ink == 1u) {
        let d = src[i].xyz - P.color.xyz;
        let r = sqrt((d.x * d.x + d.y * d.y + d.z * d.z) * 0.3333333333333333);
        return clamp((2.0 * P.tol - r) / P.tol, 0.0, 1.0);
    }
    return lut[fig[i] & 255u];
}

fn far(x: u32, y: u32, s: u32) -> f32 {
    let dx = f32(x) - f32(s & 0xffffu);
    let dy = f32(y) - f32(s >> 16u);
    return dx * dx + dy * dy;
}

@compute @workgroup_size(16, 16)
fn seed(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    seeds[i] = select(NONE, (id.y << 16u) | id.x, cover(i) >= 0.5);
}

@compute @workgroup_size(16, 16)
fn flood(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    var best = seeds[id.y * P.w + id.x];
    var bd = select(far(id.x, id.y, best), 3.0e38, best == NONE);
    let st = i32(P.step);
    for (var j = -1; j <= 1; j = j + 1) {
        for (var k = -1; k <= 1; k = k + 1) {
            let x = i32(id.x) + k * st;
            let y = i32(id.y) + j * st;
            if ((j == 0 && k == 0) || x < 0 || y < 0 || x >= i32(P.w) || y >= i32(P.h)) {
                continue;
            }
            let s = seeds[u32(y) * P.w + u32(x)];
            if (s == NONE) {
                continue;
            }
            let d = far(id.x, id.y, s);
            if (d < bd) {
                bd = d;
                best = s;
            }
        }
    }
    out_seeds[id.y * P.w + id.x] = best;
}

// seed_out: with a close, each pixel past the figure dilated by P.close (its nearest pixel of hers, `seeds`, farther
// than that) its own seed of the outside, the rest none (into out_seeds; flooded as `seeds` are)
@compute @workgroup_size(16, 16)
fn seed_out(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let s = seeds[i];
    let outside = s == NONE || sqrt(far(id.x, id.y, s)) - 0.5 > P.close;
    out_seeds[i] = select(NONE, (id.y << 16u) | id.x, outside);
}

fn rgb_far(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let d = a - b;
    return sqrt((d.x * d.x + d.y * d.y + d.z * d.z) * 0.3333333333333333);
}

@compute @workgroup_size(16, 16)
fn lay(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let img = src[i];
    let c = cover(i);
    let s = seeds[i];
    if (c >= 1.0 || s == NONE || P.nbands == 0u) {
        dst[i] = img;
        return;
    }
    var d = sqrt(far(id.x, id.y, s)) - 0.5;
    if (P.close > 0.0) {                             // the outline closed: a gap she nearly closes is hers
        let o = far_seeds[i];
        let d2 = select(sqrt(far(id.x, id.y, o)), 3.0e38, o == NONE);
        if (d2 > P.close) {
            dst[i] = img;
            return;
        }
        d = max(d, P.close - d2);
    }
    if (P.ground == 1u) {                            // only on the ground beside the outline the band left
        let sx = f32(s & 0xffffu);
        let sy = f32(s >> 16u);
        let v = vec2<f32>(f32(id.x) - sx, f32(id.y) - sy);
        let u = v / max(length(v), 1e-3);
        let q = vec2<f32>(sx, sy) + u * min(length(v), 2.5);   // the ground just past her outline
        let qx = u32(clamp(round(q.x), 0.0, f32(P.w - 1u)));
        let qy = u32(clamp(round(q.y), 0.0, f32(P.h - 1u)));
        if (rgb_far(img.xyz, src[qy * P.w + qx].xyz) > P.gtol) {
            dst[i] = img;
            return;
        }
    }
    var col = img.xyz;
    let n = f32(P.nstripes);
    for (var b = 0u; b < P.nbands; b = b + 1u) {
        let band = bands[b];
        if (d < band.x - 1.0 || d > band.x + band.y + 1.0) {
            continue;
        }
        for (var j = 0u; j < P.nstripes; j = j + 1u) {
            let lo = band.x + band.y * f32(j) / n;
            let hi = band.x + band.y * f32(j + 1u) / n;
            let a = clamp(d - lo + 0.5, 0.0, 1.0) * clamp(hi - d + 0.5, 0.0, 1.0) * band.z;
            col = mix(col, bands[P.nbands + j].xyz, a);
        }
    }
    dst[i] = vec4<f32>(mix(img.xyz, col, 1.0 - c), img.w);
}

// field: each pixel's distance from the outline (px, less half a pixel; 1e9 where there is no figure), for a key's
// outline front (fx/key.rs).
@compute @workgroup_size(16, 16)
fn field(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let s = seeds[i];
    field_px[i] = select(sqrt(far(id.x, id.y, s)) - 0.5, 1.0e9, s == NONE);
}
