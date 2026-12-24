// digicam (eralook: barrel, fringe, ccd_noise, oversharpen, date_stamp).
struct Params {
    w: u32,
    h: u32,
    n: u32,
    flag: u32,
    a: vec4<f32>,
    b: vec4<f32>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> aux: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> grain: array<f32>;
@group(0) @binding(5) var<storage, read> mask: array<u32>;

fn at(id: vec3<u32>) -> i32 {
    if (id.x >= P.w || id.y >= P.h) {
        return -1;
    }
    return i32(id.y * P.w + id.x);
}

fn unit3(c: vec3<f32>) -> vec3<f32> {
    return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tap(x: i32, y: i32) -> vec3<f32> {
    return unit3(src[u32(border(y, i32(P.h), BORDER_REFLECT_101)) * P.w + u32(border(x, i32(P.w), BORDER_REFLECT_101))].xyz);
}

@compute @workgroup_size(16, 16)
fn barrel(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    if (P.a.x == 0.0) {
        dst[i] = vec4<f32>(unit3(src[i].xyz), 1.0);
        return;
    }
    let c = vec2<f32>(f32(P.w) - 1.0, f32(P.h) - 1.0) * 0.5;
    let d = (vec2<f32>(id.xy) - c) / P.a.y;
    let q = c + d * ((1.0 + P.a.x * dot(d, d)) / (1.0 + P.a.x)) * P.a.y;
    let f = floor(q);
    let t = q - f;
    let x = i32(f.x);
    let y = i32(f.y);
    dst[i] = vec4<f32>(mix(mix(tap(x, y), tap(x + 1, y), t.x), mix(tap(x, y + 1), tap(x + 1, y + 1), t.x), t.y), 1.0);
}

@compute @workgroup_size(16, 16)
fn shift(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        dst[i] = vec4<f32>(src[i].x, dst[i].y, aux[i].z, 1.0);
    }
}

@compute @workgroup_size(16, 16)
fn bright(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        dst[i] = vec4<f32>(clamp((clamp(luma(src[i].xyz), 0.0, 1.0) - 0.8) / 0.15, 0.0, 1.0), 0.0, 0.0, 0.0);
    }
}

@compute @workgroup_size(16, 16)
fn fringe(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    let near = src[i].x;
    let c = dst[i].xyz;
    let ring = clamp(1.8 * near - aux[i].x, 0.0, 1.0) * sqrt(clamp(1.0 - clamp(luma(c), 0.0, 1.0), 0.0, 1.0));
    let a = 0.85 * P.a.x * ring;
    dst[i] = vec4<f32>(c * (1.0 - a) + (0.3 + 0.7 * near) * vec3<f32>(0.55, 0.16, 0.86) * a, 1.0);
}

// expose: the sensor's noise (in OpenCV's YCrCb), the white balance and the contrast
@compute @workgroup_size(16, 16)
fn expose(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    var c = src[i].xyz;
    if (P.b.x > 0.0) {
        c = unit3(c);
        let y = 0.299 * c.x + 0.587 * c.y + 0.114 * c.z;
        let v = 1.0 - y;
        let luma_ = y + P.b.x * (0.45 + 1.4 * v * v) * grain[i];
        let k = 0.9 * P.b.x * (0.4 + v * v);
        let cr = (c.x - y) * 0.713 + k * aux[i].x;
        let cb = (c.z - y) * 0.564 + k * aux[i].y;
        c = vec3<f32>(luma_ + 1.403 * cr, luma_ - 0.714 * cr - 0.344 * cb, luma_ + 1.773 * cb);
    }
    dst[i] = vec4<f32>(unit3(0.5 + (c * P.a.xyz - 0.5) * P.a.w + 0.03), 1.0);
}

@compute @workgroup_size(16, 16)
fn luma_of(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        dst[i] = vec4<f32>(luma(src[i].xyz), 0.0, 0.0, 0.0);
    }
}

@compute @workgroup_size(16, 16)
fn sharpen(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        dst[i] = vec4<f32>(dst[i].xyz + (aux[i].x - src[i].x) * P.b.y, 1.0);
    }
}

@compute @workgroup_size(16, 16)
fn widen(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        dst[i] = vec4<f32>(f32(mask[i]) / 255.0, 0.0, 0.0, 0.0);
    }
}

@compute @workgroup_size(16, 16)
fn burn(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    let lit = 1.0 - (1.0 - dst[i].xyz) * (1.0 - unit3(0.55 * src[i].x * P.a.xyz));
    dst[i] = vec4<f32>(mix(lit, P.a.xyz, 0.94 * aux[i].x), 1.0);
}

@compute @workgroup_size(16, 16)
fn clip(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        dst[i] = vec4<f32>(unit3(dst[i].xyz), 1.0);
    }
}
