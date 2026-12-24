// inset (inset.lay): the picture, resized near its size in the recording, laid there with sub-pixel edges; and a
// part of the frame cut out and put back.
struct Params {
    w: u32,
    h: u32,
    sw: u32,
    sh: u32,
    m: vec4<f32>,
    at: vec4<u32>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> back: array<vec4<f32>>;

fn tap(x: i32, y: i32) -> vec4<f32> {
    if (x < 0 || y < 0 || x >= i32(P.sw) || y >= i32(P.sh)) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(src[u32(y) * P.sw + u32(x)].xyz, 1.0);
}

@compute @workgroup_size(16, 16)
fn inset(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let q = vec2<f32>(id.xy) * P.m.xy + P.m.zw;
    let f = floor(q);
    let t = q - f;
    let x = i32(f.x);
    let y = i32(f.y);
    let g = mix(mix(tap(x, y), tap(x + 1, y), t.x), mix(tap(x, y + 1), tap(x + 1, y + 1), t.x), t.y);
    let i = id.y * P.w + id.x;
    dst[i] = vec4<f32>(back[i].xyz * (1.0 - g.w) + g.xyz, 1.0);
}

@compute @workgroup_size(16, 16)
fn cut(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < P.at.z && id.y < P.at.w) {
        dst[id.y * P.w + id.x] = src[(id.y + P.at.y) * P.sw + id.x + P.at.x];
    }
}

@compute @workgroup_size(16, 16)
fn put(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < P.at.z && id.y < P.at.w) {
        dst[(id.y + P.at.y) * P.w + id.x + P.at.x] = src[id.y * P.sw + id.x];
    }
}
