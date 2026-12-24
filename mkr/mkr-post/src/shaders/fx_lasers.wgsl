// needs fields.wgsl
// lasers (lasers: light, smoke, burn, LaserFx._lasers): the beams' masks summed in their colours (.w the
// brightest mask: the hot middle), the passes that add their glow and haze, and the light laid on the picture.
struct Params {
    w: u32,
    h: u32,
    mw: u32,            // a mask's row, and how far the picture lies inside it
    pad: u32,
    first: u32,         // beam: the mask's first word; lay: 1 screens, 0 adds
    fade: f32,
    length: f32,        // beam: a beam's reach; smoke: a lattice cell (px)
    a: f32,
    ox: f32,
    oy: f32,
    b: f32,
    mask: u32,
    colour: vec4<f32>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> cov: array<u32>;
@group(0) @binding(4) var<storage, read> lit: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> reg: array<vec4<f32>>;

fn at(id: vec3<u32>) -> i32 {
    if (id.x >= P.w || id.y >= P.h) {
        return -1;
    }
    return i32(id.y * P.w + id.x);
}

@compute @workgroup_size(16, 16)
fn clear(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        dst[i] = vec4<f32>(0.0);
    }
}

@compute @workgroup_size(16, 16)
fn beam(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    let v = cov[P.first + (id.y + P.pad) * P.mw + id.x + P.pad];
    if (v == 0u) {
        return;
    }
    var m = f32(v) * (1.0 / 255.0);
    if (P.fade > 0.0) {
        let dx = f32(id.x) - P.ox;
        let dy = f32(id.y) - P.oy;
        m = m * (1.0 - P.fade * clamp(sqrt(dx * dx + dy * dy) / P.length, 0.0, 1.0));
    }
    let d = dst[i];
    dst[i] = vec4<f32>(d.xyz + m * P.colour.xyz, max(d.w, m));
}

@compute @workgroup_size(16, 16)
fn core(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        dst[i] = vec4<f32>(src[i].xyz + P.a * src[i].w, 0.0);
    }
}

@compute @workgroup_size(16, 16)
fn add(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        dst[i] = dst[i] + src[i] * P.a;
    }
}

@compute @workgroup_size(16, 16)
fn smoke(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    let n = field_noise(f32(id.x) / P.length + P.ox, f32(id.y) / P.length - P.oy, 0u);
    let thick = 0.2 + 0.8 * clamp((n - 0.25) * 2.0, 0.0, 1.0);
    let c = dst[i].xyz * (P.a * thick);
    dst[i] = vec4<f32>(0.6 * (1.0 - exp(-c / 0.6)), 0.0);
}

@compute @workgroup_size(16, 16)
fn lay(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    var l = lit[i].xyz * P.a;
    let k = max(max(l.x, max(l.y, l.z)), 1.0);
    let c = l / k;
    l = c + (1.0 - c) * clamp((k - 1.0) * 0.6, 0.0, 1.0);
    if (P.mask == 1u) {
        l = l * reg[i].x;
    } else if (P.mask == 2u) {
        l = l * (1.0 - reg[i].x);
    }
    let img = src[i];
    var out = img.xyz + l;
    if (P.first == 1u) {
        out = 1.0 - (1.0 - img.xyz) * (1.0 - l);
    }
    dst[i] = vec4<f32>(clamp(out, vec3<f32>(0.0), vec3<f32>(1.0)), img.w);
}
