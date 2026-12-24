// letters (videosticker.lay with a mask): the face laid in the words' coverage over the box (P.x0, P.y0).
struct Params {
    w: u32,
    h: u32,
    x0: u32,
    y0: u32,
    fw: u32,
    blend: u32,         // 0 over, 1 screen, 2 add
    face: u32,          // 1 the clip's, 0 the picture's negative
    rim: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> rgb: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> cov: array<f32>;
@group(0) @binding(5) var<storage, read_write> ring: array<f32>;

@compute @workgroup_size(16, 16)
fn rim(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < P.w && id.y < P.h) {
        let i = id.y * P.w + id.x;
        ring[i] = clamp(ring[i] - cov[i], 0.0, 1.0);
    }
}

@compute @workgroup_size(16, 16)
fn lay(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let f = (id.y + P.y0) * P.fw + id.x + P.x0;
    let d = dst[f];
    let a = cov[i];
    var face = clamp(1.0 - src[f].xyz, vec3<f32>(0.0), vec3<f32>(1.0));
    if (P.face == 1u) {
        face = rgb[i].xyz;
    }
    var c = d.xyz * (1.0 - a) + face * a;
    if (P.blend == 1u) {
        c = 1.0 - (1.0 - d.xyz) * (1.0 - face * a);
    } else if (P.blend == 2u) {
        c = min(d.xyz + face * a, vec3<f32>(1.0));
    }
    dst[f] = vec4<f32>(c, d.w);
}
