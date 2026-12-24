// streaks (post.Streaks): what is brighter than the threshold, smeared along the rows and screened back.
struct Params {
    w: u32,
    h: u32,
    core: u32,
    long: u32,
    threshold: f32,
    strength: f32,
    mix: f32,
    cap: f32,
    tint: vec4<f32>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> taps: array<f32>;
@group(0) @binding(4) var<storage, read> wide: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn lights(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let k = clamp((luma(src[i].xyz) - P.threshold) / (1.0 - P.threshold), 0.0, 1.0);
    dst[i] = vec4<f32>(src[i].xyz * (k * k), 0.0);
}

fn run(id: vec3<u32>, first: u32, n: u32) -> vec3<f32> {
    let r = i32(n / 2u);
    let row = id.y * P.w;
    var s = vec3<f32>(0.0);
    for (var j = max(0, r - i32(id.x)); j < min(i32(n), i32(P.w) - i32(id.x) + r); j = j + 1) {
        s = s + src[row + u32(i32(id.x) + j - r)].xyz * taps[first + u32(j)];
    }
    return s;
}

@compute @workgroup_size(16, 16)
fn smear(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let raw = 0.6 * run(id, 0u, P.core) + 0.4 * run(id, P.core, P.long);
    dst[id.y * P.w + id.x] = vec4<f32>(P.cap * (1.0 - exp(-max(raw, vec3<f32>(0.0)) / P.cap)), 0.0);
}

@compute @workgroup_size(16, 16)
fn lay(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let st = P.mix * luma(wide[i].xyz) * P.tint.xyz + (1.0 - P.mix) * wide[i].xyz;
    dst[i] = vec4<f32>(1.0 - (1.0 - src[i].xyz) * (1.0 - clamp(P.strength * st, vec3<f32>(0.0), vec3<f32>(1.0))), src[i].w);
}
