// fog laid over the picture (haze.HazeFx._fog): `wide` holds its colour and, in w, its thickness.
struct Params {
    w: u32,
    h: u32,
    mask: u32,          // 0 the whole picture, 1 the figure, 2 the ground; elsewhere the fog is `veil` as thick
    screen: u32,
    a: f32,
    veil: f32,
    pad0: f32,
    pad1: f32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> wide: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> reg: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn fog(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let img = src[i];
    var a = clamp(wide[i].w, 0.0, 1.0) * P.a;
    if (P.mask != 0u) {
        let m = select(1.0 - reg[i].x, reg[i].x, P.mask == 1u);
        a = a * (m + (1.0 - m) * P.veil);
    }
    var out = img.xyz + (wide[i].xyz - img.xyz) * a;
    if (P.screen == 1u) {
        out = 1.0 - (1.0 - img.xyz) * (1.0 - wide[i].xyz * a);
    }
    dst[i] = vec4<f32>(clamp(out, vec3<f32>(0.0), vec3<f32>(1.0)), img.w);
}
