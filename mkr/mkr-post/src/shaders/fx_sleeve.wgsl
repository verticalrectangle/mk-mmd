// sleeve (mkmmd.core.sleeve; fx/sleeve.rs): a record sleeve's hard copy.
//   prep      the picture's luma, the figure's coverage and the spot part's (its layer, or the colours near `match`)
//   mean_h/v  the luma's mean over a box of `radius` px: the mean the detail threshold follows
//   body_h/v  her hardened coverage over a box of `body` px: a relief of her silhouette, lit by the light
//   ink_pass  the threshold: `level` (all under it is ink), raised in her shadow toward the light's mass (the relief's
//             slope away from the light), raised again where the picture is darker than its mean round it (`adapt`):
//             px into the ink, antialiased along the luma's slope
//   copy      a copier's grain only within two px of a border of the two inks, an outline `outline` px wide inside her
//             edge (or all of her, `solid`), her coverage hardened, and her edge grown by a `rim` of paper whose edge
//             wanders as the scissors do
//   compose   the page (or the picture), the blocks and rules under her with their shadows (all of it stopping at the
//             water line), the reflection under it (mirrored, shifted, scaled toward the line, torn), the rim's shadow
//             and paper, her copy above the line (paper, spot, ink), the blocks and rules over her, mixed over the
//             picture by the strength

struct Params {
    paper: vec4<f32>,
    ink: vec4<f32>,
    shade: vec4<f32>,
    spot: vec4<f32>,
    refl: vec4<f32>,
    w: u32,
    h: u32,
    flags: u32,         // 1 solid, 2 the picture as the ground, 4 a spot, 8 the spot's own layer, 16 a reflection,
                        // 32 a light
    radius: u32,
    nblocks: u32,
    nrules: u32,
    nstrips: u32,
    nmatch: u32,
    cut: u32,           // the paper's cut: a seed
    spot_level: f32,    // the threshold inside the spot part
    rim: f32,           // px of paper round her
    body: u32,          // px the relief's box reaches
    level: f32,
    adapt: f32,
    grain: f32,
    outline: f32,       // px
    rough: f32,         // px the scissors wander
    shade_alpha: f32,
    px: f32,            // the frame's short side / 1080
    s: f32,
    spot_dx: f32,
    spot_dy: f32,
    tolerance: f32,
    line: f32,          // the water line (px)
    gap: f32,
    shift: f32,
    scale: f32,
    tear: f32,          // px a torn strip's edge wanders
    light: vec4<f32>,   // xyz toward the light (screen x right, y down, z to the viewer), w the threshold in full shadow
    bend: f32,          // the relief's steepness
    rim_dx: f32,        // the rim's shadow: offset and blur (px)
    rim_dy: f32,
    rim_blur: f32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> fig: array<u32>;          // the figure's layer: its byte in r
@group(0) @binding(4) var<storage, read> spot_fig: array<u32>;     // the spot part's layer
@group(0) @binding(5) var<storage, read_write> a: array<vec4<f32>>;   // (luma, figure, spot, 0)
@group(0) @binding(6) var<storage, read_write> m1: array<f32>;
@group(0) @binding(7) var<storage, read_write> m2: array<f32>;
@group(0) @binding(8) var<storage, read_write> k: array<vec4<f32>>;   // (ink, figure, spot, rim)
@group(0) @binding(9) var<storage, read> near: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read> strips: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read> blocks: array<vec4<f32>>;
@group(0) @binding(12) var<storage, read> rules: array<vec4<f32>>;
@group(0) @binding(13) var<storage, read_write> b2: array<f32>;      // the relief

const BIAS: f32 = 0.035;        // the detail threshold sits this far under the mean: a flat patch keeps its side

fn hash(x: u32, y: u32, s: u32) -> u32 {
    var h = x * 0x8da6b343u ^ y * 0xd8163841u ^ s * 0xcb1ab31fu;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    return h ^ (h >> 16u);
}

fn rnd(x: i32, y: i32, s: u32) -> f32 {     // -1 .. 1
    return f32(hash(bitcast<u32>(x), bitcast<u32>(y), s) >> 8u) / 8388608.0 - 1.0;
}

fn vnoise(p: vec2<f32>, s: u32) -> f32 {   // smooth value noise, -1 .. 1, cells of 1
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let x = i32(i.x);
    let y = i32(i.y);
    let a0 = mix(rnd(x, y, s), rnd(x + 1, y, s), u.x);
    let a1 = mix(rnd(x, y + 1, s), rnd(x + 1, y + 1, s), u.x);
    return mix(a0, a1, u.y);
}

fn scissors(p: vec2<f32>, s: u32) -> f32 {  // the cut-out look's wander (cells of 7 and 1.8 px at 1080), -1 .. 1
    return 0.7 * vnoise(p / (7.0 * P.px), s) + 0.3 * vnoise(p / (1.8 * P.px), s + 101u);
}

fn byte(v: u32) -> f32 {
    return f32(v & 255u) / 255.0;
}

fn hard(v: f32) -> f32 {                    // a hard copy of a coverage: its edge sharp, its half-covered strands gone
    return clamp((v - 0.5) * 2.5 + 0.5, 0.0, 1.0);
}

fn idx(x: i32, y: i32) -> u32 {
    let cx = clamp(x, 0, i32(P.w) - 1);
    let cy = clamp(y, 0, i32(P.h) - 1);
    return u32(cy) * P.w + u32(cx);
}

@compute @workgroup_size(16, 16)
fn prep(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let c = src[i].xyz;
    let f = byte(fig[i]);
    var sp = 0.0;
    if ((P.flags & 4u) != 0u) {
        if ((P.flags & 8u) != 0u) {
            sp = byte(spot_fig[i]);
        } else {
            var d = 10.0;
            for (var j = 0u; j < P.nmatch; j++) {
                d = min(d, distance(c, near[j].xyz));
            }
            sp = (1.0 - smoothstep(0.7 * P.tolerance, P.tolerance, d)) * f;
        }
    }
    a[i] = vec4<f32>(luma(c), f, sp, 0.0);
}

@compute @workgroup_size(16, 16)
fn mean_h(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let r = i32(P.radius);
    let x = i32(id.x);
    let y = i32(id.y);
    var sum = 0.0;
    for (var d = -r; d <= r; d++) {
        sum += a[idx(x + d, y)].x;
    }
    m1[id.y * P.w + id.x] = sum / f32(2 * r + 1);
}

@compute @workgroup_size(16, 16)
fn mean_v(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let r = i32(P.radius);
    let x = i32(id.x);
    let y = i32(id.y);
    var sum = 0.0;
    for (var d = -r; d <= r; d++) {
        sum += m1[idx(x, y + d)];
    }
    m2[id.y * P.w + id.x] = sum / f32(2 * r + 1);
}

@compute @workgroup_size(16, 16)
fn body_h(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let r = i32(P.body);
    let x = i32(id.x);
    let y = i32(id.y);
    var sum = 0.0;
    for (var d = -r; d <= r; d++) {
        sum += hard(a[idx(x + d, y)].y);
    }
    m1[id.y * P.w + id.x] = sum / f32(2 * r + 1);
}

@compute @workgroup_size(16, 16)
fn body_v(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let r = i32(P.body);
    let x = i32(id.x);
    let y = i32(id.y);
    var sum = 0.0;
    for (var d = -r; d <= r; d++) {
        sum += m1[idx(x, y + d)];
    }
    b2[id.y * P.w + id.x] = sum / f32(2 * r + 1);
}

@compute @workgroup_size(16, 16)
fn ink_pass(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let x = i32(id.x);
    let y = i32(id.y);
    let here = a[i];
    // all under `level` is ink; the picture's own detail (darker than its mean round it) adds ink, never takes it
    var t = max(P.level, P.level * (1.0 - P.adapt) + (m2[i] - BIAS) * P.adapt);
    if ((P.flags & 32u) != 0u) {
        // the relief's slope: facing the light it stays paper, turned away it sinks toward the mass
        let gx = 0.5 * (b2[idx(x + 1, y)] - b2[idx(x - 1, y)]);
        let gy = 0.5 * (b2[idx(x, y + 1)] - b2[idx(x, y - 1)]);
        let n = normalize(vec3<f32>(-gx * P.bend, -gy * P.bend, 1.0));
        let lit = dot(n, P.light.xyz);
        let dark = 1.0 - smoothstep(0.3, 0.62, lit);
        t = max(t, mix(P.level, P.light.w, dark));
    }
    // inside the spot part lower (its flat print keeps only its darkest folds and lines in ink)
    t = mix(t, min(t, P.spot_level), here.z);
    let gx = a[idx(x + 1, y)].x - a[idx(x - 1, y)].x;
    let gy = a[idx(x, y + 1)].x - a[idx(x, y - 1)].x;
    let slope = max(0.5 * length(vec2<f32>(gx, gy)), 0.001);
    m1[i] = clamp((t - here.x) / slope, -64.0, 64.0);      // px into the ink (out of it, negative)
}

@compute @workgroup_size(16, 16)
fn copy(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let x = i32(id.x);
    let y = i32(id.y);
    let p = vec2<f32>(f32(x), f32(y));
    let here = a[i];
    let f = hard(here.y);
    var ink = 1.0;
    if ((P.flags & 1u) == 0u) {
        var d = m1[i];
        // a copier's grain, only where the two inks meet: within two px of a border the edge is broken up
        let r = i32(ceil(2.0 * P.px));
        var lo = d;
        var hi = d;
        for (var dy = -r; dy <= r; dy++) {
            for (var dx = -r; dx <= r; dx++) {
                let e = m1[idx(x + dx, y + dy)];
                lo = min(lo, e);
                hi = max(hi, e);
            }
        }
        if (lo < 0.0 && hi > 0.0 && P.grain > 0.0) {
            let g = 0.5 * vnoise(p / (1.1 * P.px), P.cut + 7u) + 0.5 * rnd(x, y, P.cut + 13u);
            d += P.grain * P.px * g;
        }
        ink = clamp(d + 0.5, 0.0, 1.0);
        // the outline: inside her edge, as far in as `outline` reaches
        if (P.outline > 0.0 && f > 0.0) {
            let o = i32(ceil(P.outline));
            var least = here.y;
            for (var dy = -o; dy <= o; dy++) {
                for (var dx = -o; dx <= o; dx++) {
                    if (f32(dx * dx + dy * dy) <= P.outline * P.outline + 0.5) {
                        least = min(least, a[idx(x + dx, y + dy)].y);
                    }
                }
            }
            ink = max(ink, clamp((here.y - least) * 1.25, 0.0, 1.0));
        }
    }
    // a margin of paper round her: her edge grown by `rim`, the scissors wandering along it
    var grown = f;
    if (P.rim > 0.0) {
        let rr = max(P.rim + P.rough * scissors(p, P.cut * 31u + 7919u), 0.0);
        let o = i32(ceil(rr + 1.0));
        for (var dy = -o; dy <= o; dy++) {
            for (var dx = -o; dx <= o; dx++) {
                let r2 = f32(dx * dx + dy * dy);
                if (r2 <= (rr + 1.0) * (rr + 1.0)) {
                    let e = hard(a[idx(x + dx, y + dy)].y);
                    grown = max(grown, e * clamp(rr + 0.5 - sqrt(r2), 0.0, 1.0));
                }
            }
        }
    }
    k[i] = vec4<f32>(ink, f, here.z, grown);
}

fn fetch(x: i32, y: i32) -> vec4<f32> {
    if (x < 0 || y < 0 || x >= i32(P.w) || y >= i32(P.h)) {
        return vec4<f32>(0.0);
    }
    return k[u32(y) * P.w + u32(x)];
}

fn bilinear(p: vec2<f32>) -> vec4<f32> {
    let i = floor(p);
    let f = p - i;
    let x = i32(i.x);
    let y = i32(i.y);
    return mix(mix(fetch(x, y), fetch(x + 1, y), f.x), mix(fetch(x, y + 1), fetch(x + 1, y + 1), f.x), f.y);
}

fn box(p: vec2<f32>, at: vec2<f32>, half: vec2<f32>, turn: vec2<f32>) -> f32 {   // signed px outside a turned box
    let q = p - at;
    let u = vec2<f32>(q.x * turn.x + q.y * turn.y, -q.x * turn.y + q.y * turn.x);
    let d = abs(u) - half;
    return max(d.x, d.y);
}

fn lay_block(c: vec3<f32>, p: vec2<f32>, j: u32) -> vec3<f32> {
    let b0 = blocks[4u * j];
    let b1 = blocks[4u * j + 1u];
    let b2w = blocks[4u * j + 2u];
    let b3 = blocks[4u * j + 3u];
    let seed = P.cut * 31u + u32(b3.z) * 977u + 5u;
    let at = b0.xy;
    let half = b0.zw;
    let turn = b1.xy;
    // its shadow first: the same cut, offset by its lift, soft
    let ps = p - b1.zw;
    let ds = box(ps, at, half, turn) + P.rough * scissors(ps, seed);
    let blur = max(b3.x, 0.5);
    let sc = (1.0 - smoothstep(-blur, blur, ds)) * P.shade_alpha * b2w.w;
    let out = mix(c, P.shade.xyz, sc);
    let d = box(p, at, half, turn) + P.rough * scissors(p, seed);
    return mix(out, b2w.xyz, clamp(0.5 - d, 0.0, 1.0) * b2w.w);
}

fn lay_rule(c: vec3<f32>, p: vec2<f32>, j: u32) -> vec3<f32> {
    let r0 = rules[3u * j];
    let r1 = rules[3u * j + 1u];
    let r2 = rules[3u * j + 2u];
    let ab = r0.zw - r0.xy;
    let t = clamp(dot(p - r0.xy, ab) / max(dot(ab, ab), 1e-6), 0.0, 1.0);
    let d = length(p - (r0.xy + ab * t));
    return mix(c, r1.xyz, clamp(r2.x + 0.5 - d, 0.0, 1.0) * r1.w);
}

fn pieces(c: vec3<f32>, p: vec2<f32>, over: bool) -> vec3<f32> {
    var out = c;
    for (var j = 0u; j < P.nblocks; j++) {
        if ((blocks[4u * j + 3u].y > 0.5) == over) {
            out = lay_block(out, p, j);
        }
    }
    for (var j = 0u; j < P.nrules; j++) {
        if ((rules[3u * j + 2u].y > 0.5) == over) {
            out = lay_rule(out, p, j);
        }
    }
    return out;
}

// her copy laid over `c`: `v` the copy (ink, figure, spot), `sp` the spot printed off register, `ink` and `paper` its
// inks, `vis` how much of it shows here
fn lay_copy(c: vec3<f32>, v: vec4<f32>, sp: f32, ink: vec3<f32>, paper: vec3<f32>, spot: vec3<f32>, vis: f32)
        -> vec3<f32> {
    var out = c;
    if ((P.flags & 1u) == 0u) {
        out = mix(out, paper, v.y * vis);
    }
    if ((P.flags & 4u) != 0u) {
        out = mix(out, spot, sp * vis);
    }
    return mix(out, ink, v.x * v.y * vis);
}

@compute @workgroup_size(16, 16)
fn compose(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let p = vec2<f32>(f32(id.x), f32(id.y));
    let pic = src[i].xyz;
    var c = P.paper.xyz;
    if ((P.flags & 2u) != 0u) {
        c = pic;
    }
    var above = 1.0;
    if ((P.flags & 16u) != 0u) {
        above = clamp(P.line + 0.5 - p.y, 0.0, 1.0);
    }
    c = mix(c, pieces(c, p, false), above);          // what lies under her stops at the water line, as she does
    if ((P.flags & 16u) != 0u) {
        let below = p.y - (P.line + P.gap);
        if (below > -0.5) {
            // torn strips of paper laid across the reflection: under each its picture is gone, past it the picture
            // goes on shifted sideways (`s.z`), and the strip's lower edge, lifted, shades what lies under it
            var dx = 0.0;
            var gone = 0.0;
            var torn = 0.0;
            for (var j = 0u; j < P.nstrips; j++) {
                let s = strips[j];
                let fj = f32(j);
                let e0 = s.x + P.tear * (0.6 * vnoise(vec2<f32>(p.x / (18.0 * P.px), fj * 3.1), P.cut + 41u)
                                         + 0.4 * vnoise(vec2<f32>(p.x / (4.0 * P.px), fj * 5.7), P.cut + 43u));
                let e1 = s.x + s.y + P.tear * (0.6 * vnoise(vec2<f32>(p.x / (18.0 * P.px), fj * 7.3), P.cut + 47u)
                                               + 0.4 * vnoise(vec2<f32>(p.x / (4.0 * P.px), fj * 2.9), P.cut + 53u));
                let after = clamp(below - e1 + 0.5, 0.0, 1.0);
                gone = max(gone, clamp(below - e0 + 0.5, 0.0, 1.0) * (1.0 - after));
                dx += s.z * after;
                torn = max(torn, after * clamp(1.0 - (below - e1) / (3.0 * P.px), 0.0, 1.0));
            }
            let q = vec2<f32>(p.x - P.shift - dx, P.line - max(below, 0.0) / P.scale);
            let v = bilinear(q);
            let sp = bilinear(q - vec2<f32>(P.spot_dx, -P.spot_dy)).z;
            let fade = clamp(below + 0.5, 0.0, 1.0) * (1.0 - gone);
            let paler_spot = mix(P.spot.xyz, P.paper.xyz, 0.45);
            c = lay_copy(c, v, sp, P.refl.xyz, P.paper.xyz, paler_spot, fade);
            c = mix(c, P.shade.xyz, torn * v.y * fade * P.shade_alpha);
        }
    }
    let v = k[i];
    if (P.rim > 0.0) {
        // her margin of paper, lifted: its shadow down and right, softened over `rim_blur`, then the paper itself
        let o = p - vec2<f32>(P.rim_dx, P.rim_dy);
        let b = max(P.rim_blur, 0.5);
        let sh = 0.25 * (bilinear(o + vec2<f32>(b, 0.0)).w + bilinear(o - vec2<f32>(b, 0.0)).w
                         + bilinear(o + vec2<f32>(0.0, b)).w + bilinear(o - vec2<f32>(0.0, b)).w);
        c = mix(c, P.shade.xyz, sh * P.shade_alpha * above);
        c = mix(c, P.paper.xyz, v.w * above);
    }
    let sp = bilinear(p - vec2<f32>(P.spot_dx, P.spot_dy)).z;
    c = lay_copy(c, v, sp, P.ink.xyz, P.paper.xyz, P.spot.xyz, above);
    c = pieces(c, p, true);
    dst[i] = vec4<f32>(mix(pic, c, P.s), src[i].w);
}
