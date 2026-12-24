// A finished picture as the words what takes it on the GPU reads: one RGBA8 word a pixel, rows w words apart, as a PNG
// of it would be read (output.rs: Layout).

struct Hand {
    w: u32,
    h: u32,
    stride: u32,        // grey: words a row of the source
    kind: u32,          // 0 RGB (its alpha 255), 1 RGBA as it is, 2 a grey byte a pixel (the byte in r, g and b, alpha 255)
}

var<immediate> hand: Hand;
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(16, 16)
fn take(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= hand.w || id.y >= hand.h) {
        return;
    }
    let i = id.y * hand.w + id.x;
    if (hand.kind == 2u) {
        let v = (src[id.y * hand.stride + id.x / 4u] >> (8u * (id.x % 4u))) & 255u;
        dst[i] = v * 0x010101u | 0xff000000u;
    } else if (hand.kind == 1u) {
        dst[i] = src[i];
    } else {
        dst[i] = src[i] | 0xff000000u;
    }
}
