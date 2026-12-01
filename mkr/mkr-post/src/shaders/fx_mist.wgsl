// needs exact.wgsl
// mist (mkmmd.haze.mist, bloom; HazeFx._mist). `bloom`: the light of the picture's highlights, img x (GLOW x over /
// max(top, 1e-4)), `over` what a pixel's brightest channel `top` has over the threshold (eased in from the knee under it
// to the knee over it). `mist`: the near and far blurs of that light (fx/mist.rs) mixed by their shares, times the
// strength and the tint, over the picture softened by its diffusion (the picture blurred at half the radius, mixed in),
// screened or added, clipped and kept to the mask. float32 in numpy's order (exact.wgsl).

struct Params {
    w: u32,
    h: u32,
    knee: u32,          // 1: a knee
    zero: u32,          // 0, unknown to the compiler: keeps a product from fusing into a sum
    tint: u32,          // 1: the glow tinted
    diffuse: u32,       // 1: the softened picture mixed in
    screen: u32,        // 1: the glow screened on, 0: added
    mask: u32,          // 0 none, 1 the figure, 2 the ground
    threshold: f32,
    knee_at: f32,       // the knee, and 4 x it
    knee4: f32,
    s: f32,             // the strength
    k: vec4<f32>,       // GLOW, the least brightest channel the light is divided by (1e-4), the near and far shares
    colour: vec4<f32>,  // the tint
    mix: f32,           // the diffusion's share
    pad0: f32,
    pad1: f32,
    pad2: f32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> lit: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> near: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> fig: array<u32>;
@group(0) @binding(6) var<storage, read> lut: array<f32>;
@group(0) @binding(7) var<storage, read> far: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> soft: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn bloom(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let c = src[i].xyz;
    let top = max(max(c.x, c.y), c.z);
    let x = top - P.threshold;
    var over = max(x, 0.0);
    if (P.knee != 0u && abs(x) < P.knee_at) {
        let a = x + P.knee_at;
        over = div_rn(a * a, P.knee4);
    }
    lit[i] = vec4<f32>(c * div_rn(P.k.x * over, max(top, P.k.y)), 0.0);
}

@compute @workgroup_size(16, 16)
fn mist(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let img = src[i];
    var glow = (exact3(P.k.z * near[i].xyz) + exact3(P.k.w * far[i].xyz)) * P.s;
    if (P.tint != 0u) {
        glow = glow * P.colour.xyz;
    }
    var base = img.xyz;
    if (P.diffuse != 0u) {
        base = img.xyz + exact3((soft[i].xyz - img.xyz) * P.mix);
    }
    var out: vec3<f32>;
    if (P.screen != 0u) {
        out = 1.0 - exact3((1.0 - base) * (1.0 - clamp(glow, vec3<f32>(0.0), vec3<f32>(1.0))));
    } else {
        out = base + exact3(glow);
    }
    out = clamp(out, vec3<f32>(0.0), vec3<f32>(1.0));
    if (P.mask != 0u) {
        let m = lut[fig[i] & 255u];
        out = img.xyz + exact3((out - img.xyz) * select(m, 1.0 - m, P.mask == 2u));
    }
    dst[i] = vec4<f32>(out, img.w);
}
