// thread (fx/thread.rs; mkmmd.thread.coverage, _lay) over its box (P.bw x P.bh at (P.x0, P.y0) of the P.w x P.h
// picture), from its polyline's mask at twice the size as fx_lines.wgsl drew it (a byte a u32):
//   shrink: cv2.resize(big / 255, INTER_AREA) by 2 as OpenCV 5 adds it up: ((r00 + r01) + (r10 + r11)) / 4 over the
//           columns its SIMD loop takes (four at a time), (((r00 + r01) + r10) + r11) / 4 past them; clipped to 0..1;
//   lay:    the picture under the colour by the coverage (blurred or not) times alpha.

struct Params {
    w: u32,
    h: u32,
    bw: u32,
    bh: u32,
    x0: u32,
    y0: u32,
    alpha: f32,
    pad: f32,
    color: vec4<f32>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> big: array<u32>;
@group(0) @binding(2) var<storage, read> lut: array<f32>;            // v / 255 as numpy makes it
@group(0) @binding(3) var<storage, read_write> cov: array<f32>;
@group(0) @binding(4) var<storage, read> laid: array<f32>;
@group(0) @binding(5) var<storage, read_write> dst: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn shrink(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.bw || id.y >= P.bh) {
        return;
    }
    let sw = P.bw * 2u;
    let s = id.y * 2u * sw + id.x * 2u;
    let r00 = lut[big[s]];
    let r01 = lut[big[s + 1u]];
    let r10 = lut[big[s + sw]];
    let r11 = lut[big[s + sw + 1u]];
    var sum: f32;
    if (id.x < (P.bw / 4u) * 4u) {
        sum = (r00 + r01) + (r10 + r11);
    } else {
        sum = ((r00 + r01) + r10) + r11;
    }
    cov[id.y * P.bw + id.x] = clamp(sum * 0.25, 0.0, 1.0);
}

@compute @workgroup_size(16, 16)
fn lay(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.bw || id.y >= P.bh) {
        return;
    }
    let i = (P.y0 + id.y) * P.w + P.x0 + id.x;
    let k = laid[id.y * P.bw + id.x] * P.alpha;
    let region = dst[i];
    dst[i] = vec4<f32>(region.xyz + (P.color.xyz - region.xyz) * k, region.w);
}
