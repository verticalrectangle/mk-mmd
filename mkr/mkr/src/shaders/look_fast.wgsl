// The vector look's fast passes (looks_gpu.rs, `look_fast`), appended to look_film.wgsl (its view(), byte(), rgba(),
// rtz16v() and `res`). One unjittered sample at the passes' size (twice the frame's), the shade lit through a shadow map
// of the look's light instead of stencil volumes, each pass's sample through Workbench's film with the 16 samples'
// kernels summed (their jitters' average) instead of 16 jittered samples:
//
//   fast_fit         the light-space box of every surface the sample shows (the receivers), reduced per workgroup
//   fast_window      the map's window over that box: per axis a power-of-two extent, its origin on the texel grid, so
//                    the texels hold still in the world while the receivers move within it (no crawl); the depth
//                    from `reach` metres toward the light (every caster that can shade a receiver) to past the
//                    farthest receiver
//   fast_light       Workbench's studio light on white times its shadow factor, the shadow factor's lit share
//                    where the map (its comparison filtered over 2 x 2 texels) has no caster between the light and
//                    the surface, looked up a texel along the surface's normal and a texel toward the light
//   fast_shade_film  the shade's sample through the film: its byte
//   fast_tex_film    a texture pass's sample through the film and the Standard view: its bytes

// as look_draw.wgsl's (the same buffer)
struct LookLight {
    dirs: array<vec4<f32>, 4>,
    diffuse: array<vec4<f32>, 4>,
    ambient: vec4<f32>,
    shadow: vec4<f32>,              // xyz the look's light's direction of travel (glTF world), w shadow_shift
    params: vec4<f32>,              // x the shadow focus edge, y the lit share, z the shadowed share, w far plane
    plane: vec4<f32>,               // planar depth: dot(xyz, p) + w
}

struct Fast {
    vp_inv: mat4x4<f32>,            // the sample's clip -> world
    axes: array<vec4<f32>, 3>,      // the light's space: x, y across it, z its direction of travel (unit, world)
    size: vec4<u32>,                // the passes' width and height, the map's texels across
    tune: vec4<f32>,                // x margin round the receivers (m), y depth reach toward the light (m),
                                    // z normal offset, w depth bias (texels)
}

// The map's window (fast_window): light-space coordinate k of p is (dot(p, axis[k].xyz) - axis[k].w) * axis[k]
// scale (s), 0..1 over the window; s.w the texel (m, the larger of the two).
struct Window {
    x: vec4<f32>,
    y: vec4<f32>,
    z: vec4<f32>,
    s: vec4<f32>,
}

@group(0) @binding(3) var fast_normals: texture_2d<f32>;
@group(0) @binding(4) var fast_depth: texture_2d<f32>;           // the id pass's planar depth
@group(0) @binding(5) var<storage, read> fast_light_rec: LookLight;
@group(0) @binding(6) var<storage, read> fast: Fast;
@group(0) @binding(7) var<storage, read_write> fit: array<atomic<u32>, 8>;   // min, max of u, v, depth (ordered keys)
@group(0) @binding(8) var<storage, read_write> window: Window;
@group(0) @binding(9) var shadow_map: texture_depth_2d;
@group(0) @binding(10) var shadow_cmp: sampler_comparison;
@group(0) @binding(11) var<storage, read_write> fast_film: array<vec4<f32>>;  // the shade's sample, premultiplied
@group(0) @binding(12) var<storage, read> fast_w: array<vec4<f32>, 3>;       // the 16 samples' 3 x 3 weights summed

// a float as a key whose unsigned order is the float's (cutout_gpu.rs reads them back the same way)
fn okey(f: f32) -> u32 {
    let b = bitcast<u32>(f);
    return select(b ^ 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

fn unkey(k: u32) -> f32 {
    return bitcast<f32>(select(~k, k ^ 0x80000000u, (k & 0x80000000u) != 0u));
}

// The world point pixel p shows (its planar depth on the ray through its middle).
fn world_at(p: vec2<u32>) -> vec3<f32> {
    let z = textureLoad(fast_depth, vec2<i32>(p), 0).r;
    let ndc = vec2<f32>((f32(p.x) + 0.5) / f32(fast.size.x) * 2.0 - 1.0, 1.0 - (f32(p.y) + 0.5) / f32(fast.size.y) * 2.0);
    let a4 = fast.vp_inv * vec4<f32>(ndc, 1.0, 1.0);
    let b4 = fast.vp_inv * vec4<f32>(ndc, 0.5, 1.0);
    let a = a4.xyz / a4.w;
    let r = b4.xyz / b4.w - a;
    let pl = fast_light_rec.plane;
    return a + r * ((z - pl.w - dot(pl.xyz, a)) / dot(pl.xyz, r));
}

fn light_space(p: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(p, fast.axes[0].xyz), dot(p, fast.axes[1].xyz), dot(p, fast.axes[2].xyz));
}

const BIG: f32 = 3.0e38;
var<workgroup> wg_lo: array<vec3<f32>, 64>;
var<workgroup> wg_hi: array<vec3<f32>, 64>;

@compute @workgroup_size(8, 8)
fn fast_fit(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    var lo = vec3<f32>(BIG);
    var hi = vec3<f32>(-BIG);
    if (gid.x < fast.size.x && gid.y < fast.size.y && textureLoad(fast_normals, vec2<i32>(gid.xy), 0).a >= 0.5) {
        let q = light_space(world_at(gid.xy));
        lo = q;
        hi = q;
    }
    wg_lo[li] = lo;
    wg_hi[li] = hi;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (li < s) {
            wg_lo[li] = min(wg_lo[li], wg_lo[li + s]);
            wg_hi[li] = max(wg_hi[li], wg_hi[li + s]);
        }
        workgroupBarrier();
    }
    if (li == 0u && wg_lo[0].x <= wg_hi[0].x) {
        for (var k = 0u; k < 3u; k = k + 1u) {
            atomicMin(&fit[2u * k], okey(wg_lo[0][k]));
            atomicMax(&fit[2u * k + 1u], okey(wg_hi[0][k]));
        }
    }
}

@compute @workgroup_size(1)
fn fast_window() {
    if (atomicLoad(&fit[0]) > atomicLoad(&fit[1])) {
        // nothing shown: a window that holds nothing
        window = Window(fast.axes[0], fast.axes[1], fast.axes[2], vec4<f32>(1.0, 1.0, 1.0, 1.0));
        return;
    }
    let n = f32(fast.size.z);
    let m = fast.tune.x;
    var axis: array<vec4<f32>, 3>;
    var s = vec4<f32>(0.0);
    for (var k = 0u; k < 2u; k = k + 1u) {
        let lo = unkey(atomicLoad(&fit[2u * k])) - m;
        let hi = unkey(atomicLoad(&fit[2u * k + 1u])) + m;
        // a power of two of metres over the map, its origin a whole number of texels: the extent's texels the same
        // from frame to frame while the receivers stay within it, the grid fixed in the world
        let e = exp2(ceil(log2(max(hi - lo, 1e-3))));
        let texel = e / n;
        let o = floor(lo / texel) * texel;
        // the window's far side past `hi` by the texel the origin's rounding may have taken
        let ext = e + texel;
        axis[k] = vec4<f32>(fast.axes[k].xyz, o);
        s[k] = 1.0 / ext;
        s.w = max(s.w, ext / n);
    }
    let d0 = unkey(atomicLoad(&fit[4])) - fast.tune.y;
    let d1 = unkey(atomicLoad(&fit[5])) + m;
    axis[2] = vec4<f32>(fast.axes[2].xyz, d0);
    s.z = 1.0 / (d1 - d0);
    window = Window(axis[0], axis[1], axis[2], s);
}

fn fast_rcp(v: f32) -> f32 {
    return bitcast<f32>(0x7eef370b - bitcast<i32>(v));
}

fn wrapped(nl: f32, w: f32) -> f32 {
    let w1 = w + 1.0;
    return clamp((nl + w) * fast_rcp(w1 * w1), 0.0, 1.0);
}

// The share of the look's light that reaches world point p (normal n toward the viewer): 1 where no caster lies
// between it and the light, filtered over the 2 x 2 texels round it.
fn lit_share(p: vec3<f32>, n: vec3<f32>) -> f32 {
    let w = window;
    let q = p + n * (w.s.w * fast.tune.z);
    let u = (dot(q, w.x.xyz) - w.x.w) * w.s.x;
    let v = (dot(q, w.y.xyz) - w.y.w) * w.s.y;
    let z = (dot(q, w.z.xyz) - w.z.w - w.s.w * fast.tune.w) * w.s.z;
    return textureSampleCompareLevel(shadow_map, shadow_cmp, vec2<f32>(u, 1.0 - v), z);
}

@compute @workgroup_size(8, 8)
fn fast_light(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= fast.size.x || gid.y >= fast.size.y) {
        return;
    }
    let i = gid.y * fast.size.x + gid.x;
    let n4 = textureLoad(fast_normals, vec2<i32>(gid.xy), 0);
    if (n4.a < 0.5) {
        fast_film[i] = vec4<f32>(0.0);
        return;
    }
    let n = normalize(n4.xyz);
    let l = fast_light_rec;
    var d = l.ambient.x;
    for (var k = 0u; k < 4u; k = k + 1u) {
        d = d + wrapped(dot(l.dirs[k].xyz, n), l.dirs[k].w) * l.diffuse[k].x;
    }
    let mixv = smoothstep(l.shadow.w, l.params.x, -dot(n, l.shadow.xyz));
    var lit = 1.0;
    if (mixv > 0.0) {
        lit = lit_share(world_at(gid.xy), n);
    }
    fast_film[i] = vec4<f32>(d * (mixv * l.params.y * lit + l.params.z), 0.0, 0.0, 1.0);
}

// Workbench's film over the one unjittered sample: each of the 3 x 3 neighbours' log2 weighted by its weight summed over
// the 16 samples (the average of their jitters' kernels, `fast_w`, entry (dx + 1) * 3 + (dy + 1)), the sum in half
// floats rounded toward zero, resolved as the film resolves it (exp2(sum / weights) - 0.5)
fn filtered(s: array<vec4<f32>, 9>) -> vec4<f32> {
    let w = fast_w;
    var sum = vec4<f32>(0.0);
    for (var k = 0u; k < 9u; k = k + 1u) {
        sum = sum + log2(clamp(s[k], vec4<f32>(0.0), vec4<f32>(1e10)) + 0.5) * w[k / 4u][k % 4u];
    }
    return rtz16v(exp2(rtz16v(sum) / res.total) - 0.5);
}

fn neighbour(p: vec2<u32>, dx: i32, dy: i32) -> vec2<i32> {
    return clamp(vec2<i32>(p) + vec2<i32>(dx, dy), vec2<i32>(0), vec2<i32>(i32(res.width) - 1, i32(res.height) - 1));
}

// the shade's sample (fast_light's) filtered: the shade byte of the film's resolve
@compute @workgroup_size(8, 8)
fn fast_shade_film(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= res.width || gid.y >= res.height) {
        return;
    }
    var s: array<vec4<f32>, 9>;
    for (var dx = -1; dx <= 1; dx = dx + 1) {
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            let q = neighbour(gid.xy, dx, dy);
            s[(dx + 1) * 3 + (dy + 1)] = fast_film[u32(q.y) * res.width + u32(q.x)];
        }
    }
    let c = filtered(s);
    let a = clamp(c.a, 0.0, 1.0);
    var r = 0.0;
    if (a > 0.0) {
        r = c.r / a;
    }
    pixels[gid.y * res.width + gid.x] = byte(r);
}

// a texture pass's sample filtered: the bytes of the film's resolve through the Standard view
@compute @workgroup_size(8, 8)
fn fast_tex_film(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= res.width || gid.y >= res.height) {
        return;
    }
    var s: array<vec4<f32>, 9>;
    for (var dx = -1; dx <= 1; dx = dx + 1) {
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            s[(dx + 1) * 3 + (dy + 1)] = textureLoad(sample_tex, neighbour(gid.xy, dx, dy), 0);
        }
    }
    let c = filtered(s);
    let a = clamp(c.a, 0.0, 1.0);
    var o = vec3<f32>(0.0);
    if (a > 0.0) {
        o = view(c.rgb / a);
    }
    pixels[gid.y * res.width + gid.x] = rgba(byte(o.r), byte(o.g), byte(o.b), byte(a));
}
