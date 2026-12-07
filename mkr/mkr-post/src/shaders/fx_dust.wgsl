// dust (mkmmd.core.dust; fx/dust.rs): a floor under a skin of dust that strokes are written in.
//   compose  each pixel taken back to the floor (floor metres about its middle); inside the floor's rectangle: the
//            boards' seams (crisp on bare board, dim and broken under the dust), the dust's speckle (cells of `cell` m,
//            a speck in a cell by a density that drifts), the strokes laid by now as cleared bands `band` wide with the
//            dust banked along both edges (`bank`), a rule as a ridge `ridge` wide with a band `ridge_band` cleared
//            above it, the specks thrown where strokes were laid; the breaths soften the banks (`soft`) and blow dust
//            back over the bands (`blown`); laid where the figure is not, mixed in by the strength.

struct Params {
    inv0: vec4<f32>,
    inv1: vec4<f32>,
    inv2: vec4<f32>,
    paper: vec4<f32>,
    ink: vec4<f32>,
    bbox: vec4<f32>,    // the strokes' box on the floor, grown by their reach: x0, y0, x1, y1
    w: u32,
    h: u32,
    nsegs: u32,
    nseams: u32,
    nspecks: u32,
    seed: u32,
    half_x: f32,
    half_y: f32,
    band: f32,
    bank: f32,
    ridge: f32,
    ridge_band: f32,
    seam: f32,
    dim: f32,
    density: f32,
    vary: f32,
    drift: f32,
    cell: f32,
    speck_lo: f32,
    speck_hi: f32,
    soft: f32,
    blown: f32,
    s: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
    pad3: f32,
    pad4: f32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> fig: array<u32>;          // the figure's layer: its byte in r
@group(0) @binding(4) var<storage, read> segs: array<vec4<f32>>;   // two words a stroke: (a, b), (age, rule, 0, 0)
@group(0) @binding(5) var<storage, read> seams: array<vec4<f32>>;  // (a, b)
@group(0) @binding(6) var<storage, read> specks: array<vec4<f32>>; // (x, y, lift, 0)

fn hash(x: u32, y: u32, s: u32) -> u32 {
    var h = x * 0x8da6b343u ^ y * 0xd8163841u ^ s * 0xcb1ab31fu;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    return h ^ (h >> 16u);
}

fn u01(h: u32) -> f32 {
    return f32(h >> 8u) / 16777216.0;
}

fn rnd(x: i32, y: i32, s: u32) -> f32 {     // -1 .. 1
    return u01(hash(bitcast<u32>(x), bitcast<u32>(y), s)) * 2.0 - 1.0;
}

fn vnoise(p: vec2<f32>, s: u32) -> f32 {   // smooth value noise, -1 .. 1, cells of 1
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let x = i32(i.x);
    let y = i32(i.y);
    let a = mix(rnd(x, y, s), rnd(x + 1, y, s), u.x);
    let b = mix(rnd(x, y + 1, s), rnd(x + 1, y + 1, s), u.x);
    return mix(a, b, u.y);
}

fn byte(v: u32) -> f32 {
    return f32(v & 255u) / 255.0;
}

fn floor_at(p: vec2<f32>) -> vec3<f32> {    // frame pixel -> (floor x, floor y, w)
    let q = vec3<f32>(p, 1.0);
    let x = dot(P.inv0.xyz, q);
    let y = dot(P.inv1.xyz, q);
    let w = dot(P.inv2.xyz, q);
    return vec3<f32>(x / w, y / w, w);
}

fn seg_dist(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let ab = b - a;
    let t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0);
    return length(p - a - ab * t);
}

fn cover(d: f32, half: f32, blur: f32) -> f32 {   // pixels: a line `half` px from its middle, antialiased over 1 + blur
    return clamp((half - d) / (1.0 + blur) + 0.5, 0.0, 1.0);
}

fn density_at(q: vec2<f32>) -> f32 {
    let n = 0.65 * vnoise(q / P.drift, P.seed + 11u) + 0.35 * vnoise(q / (0.18 * P.drift), P.seed + 23u);
    return clamp(P.density * (1.0 + P.vary * n), 0.0, 1.0);
}

fn speckle(q: vec2<f32>, mpp: f32) -> f32 {
    let c = floor(q / P.cell);
    var a = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let cx = i32(c.x) + dx;
            let cy = i32(c.y) + dy;
            let h0 = hash(bitcast<u32>(cx), bitcast<u32>(cy), P.seed);
            let centre = (vec2<f32>(f32(cx), f32(cy)) + 0.5) * P.cell;
            if (u01(h0) >= density_at(centre)) {
                continue;
            }
            let h1 = hash(h0, 7u, P.seed);
            let h2 = hash(h1, 13u, P.seed);
            let at = (vec2<f32>(f32(cx), f32(cy)) + vec2<f32>(u01(h1), u01(h2))) * P.cell;
            let r = mix(P.speck_lo, P.speck_hi, u01(hash(h2, 29u, P.seed)));
            a = max(a, cover(length(q - at) / mpp, r / mpp, 0.0));
        }
    }
    return a;
}

@compute @workgroup_size(16, 16)
fn compose(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let pic = src[i];
    let p = vec2<f32>(f32(id.x) + 0.5, f32(id.y) + 0.5);
    let f0 = floor_at(p);
    if (f0.z <= 0.0 || abs(f0.x) > P.half_x || abs(f0.y) > P.half_y) {
        dst[i] = pic;
        return;
    }
    let q = f0.xy;
    let fx = floor_at(p + vec2<f32>(1.0, 0.0)).xy - q;
    let fy = floor_at(p + vec2<f32>(0.0, 1.0)).xy - q;
    let mpp = max(sqrt(abs(fx.x * fy.y - fx.y * fy.x)), 1e-6);    // floor metres a pixel

    // the strokes laid by now
    var dl = 1e9;      // to a letter's stroke
    var dr = 1e9;      // to a rule
    var da = 1e9;      // to a rule's band above it
    if (q.x >= P.bbox.x && q.y >= P.bbox.y && q.x <= P.bbox.z && q.y <= P.bbox.w) {
        let up = vec2<f32>(0.0, 0.5 * P.ridge + 0.5 * P.ridge_band);
        for (var k = 0u; k < P.nsegs; k++) {
            let g = segs[2u * k];
            let m = segs[2u * k + 1u];
            if (m.y > 0.5) {
                dr = min(dr, seg_dist(q, g.xy, g.zw));
                da = min(da, seg_dist(q - up, g.xy, g.zw));
            } else {
                dl = min(dl, seg_dist(q, g.xy, g.zw));
            }
        }
    }
    let blur = 1.6 * P.soft;
    let cleared = max(cover(dl / mpp, 0.5 * P.band / mpp, 0.0), cover(da / mpp, 0.5 * P.ridge_band / mpp, 0.0));
    let wander = 1.0 + 0.35 * vnoise(q / 0.012, P.seed + 41u);
    let edge = abs(dl - 0.5 * P.band - 0.5 * P.bank * wander);
    let bank = cover(edge / mpp, 0.5 * P.bank * wander / mpp + 0.5 * blur, blur) * (1.0 - 0.5 * P.soft);
    let ridge = cover(dr / mpp, 0.5 * P.ridge / mpp, 0.3 * blur) * (1.0 - 0.25 * P.soft);

    // the boards: crisp on bare board, dim and broken under the dust
    var ds = 1e9;
    for (var k = 0u; k < P.nseams; k++) {
        let g = seams[k];
        ds = min(ds, seg_dist(q, g.xy, g.zw));
    }
    let seam_line = cover(ds / mpp, 0.5 * P.seam / mpp, 0.0);
    let broken = smoothstep(-0.15, 0.35, vnoise(q / 0.035, P.seed + 59u));
    let seam = seam_line * mix(P.dim * broken, 1.0, cleared);

    // the dust, and what the breaths blow back over the bands
    let dust = speckle(q, mpp) * mix(1.0, P.blown, cleared);

    // the specks thrown where the strokes were laid
    var thrown = 0.0;
    for (var k = 0u; k < P.nspecks; k++) {
        let sp = specks[k];
        let r = P.speck_hi * (1.1 + 0.6 * sp.z);
        var a = cover(length(q - sp.xy) / mpp, r / mpp, sp.z * 1.5) * (1.0 - 0.35 * sp.z);
        if (sp.z < 0.01) {
            a = a * (1.0 - cleared);
        }
        thrown = max(thrown, a);
    }

    let ink = max(max(max(dust, seam), max(bank, ridge)), thrown);
    let col = mix(P.paper.xyz, P.ink.xyz, ink);
    let f = byte(fig[i]);
    let out = mix(col, pic.xyz, f);
    dst[i] = vec4<f32>(mix(pic.xyz, out, P.s), pic.w);
}
