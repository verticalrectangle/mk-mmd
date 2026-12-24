// gradmap (eralook.gradient_map): each pixel the table's colour at its luma, mixed in by the strength inside the
// mask: img + (table[rint(luma * 1023)] - img) * a.
struct Params {
    w: u32,
    h: u32,
    mask: u32,          // 0 the whole picture, 1 the figure, 2 the ground
    s: f32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> table: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> reg: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn gradmap(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let c = src[i];
    var a = P.s;
    if (P.mask == 1u) {
        a = a * reg[i].x;
    } else if (P.mask == 2u) {
        a = a * (1.0 - reg[i].x);
    }
    let q = u32(round(clamp(luma(c.xyz), 0.0, 1.0) * 1023.0));
    dst[i] = vec4<f32>(c.xyz + (table[q].xyz - c.xyz) * a, c.w);
}
