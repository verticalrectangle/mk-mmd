// The encoder's bytes as NV12 (Setup::yuv): the frame's rgb24 levels (quantize's: the very bytes an rgb24 frame carries)
// through the BT.709 matrix into limited range, as the encoder's yuv420p is tagged. One invocation a block of 4 x 2
// pixels: two words of luma (one a row) and one word of chroma (Cb Cr of its left 2 x 2, Cb Cr of its right), each
// 2 x 2's chroma from the mean of its four pixels' levels, rounded once. The luma plane (w * h bytes) comes first, then
// the interleaved chroma (w * h / 2 bytes); w is a multiple of 4 and h of 2.

struct Dims {
    w: u32,
    h: u32,
    blocks: u32,    // w / 4 * h / 2
    pad: u32,
}

@group(0) @binding(0) var<uniform> D: Dims;
@group(0) @binding(1) var<storage, read> rgb: array<u32>;
@group(0) @binding(2) var<storage, read_write> yuv: array<u32>;

// BT.709 (Kr 0.2126, Kb 0.0722) for levels 0..255 into 16..235 (luma) and 16..240 (chroma)
const KY = vec3<f32>(0.2126 * 219.0 / 255.0, 0.7152 * 219.0 / 255.0, 0.0722 * 219.0 / 255.0);
const KB = vec3<f32>(-0.2126 / 1.8556 * 224.0 / 255.0, -0.7152 / 1.8556 * 224.0 / 255.0, 0.5 * 224.0 / 255.0);
const KR = vec3<f32>(0.5 * 224.0 / 255.0, -0.7152 / 1.5748 * 224.0 / 255.0, -0.0722 / 1.5748 * 224.0 / 255.0);

fn level(i: u32) -> f32 {
    return f32((rgb[i >> 2u] >> ((i & 3u) * 8u)) & 255u);
}

fn pixel(x: u32, y: u32) -> vec3<f32> {
    let i = 3u * (y * D.w + x);
    return vec3<f32>(level(i), level(i + 1u), level(i + 2u));
}

fn byte(v: f32) -> u32 {
    return u32(clamp(floor(v + 0.5), 0.0, 255.0));
}

@compute @workgroup_size(256)
fn nv12(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let b = id.x + id.y * groups.x * 256u;
    if (b >= D.blocks) {
        return;
    }
    let bw = D.w / 4u;
    let x = (b % bw) * 4u;
    let y = (b / bw) * 2u;
    var left = vec3<f32>(0.0);
    var right = vec3<f32>(0.0);
    for (var r = 0u; r < 2u; r = r + 1u) {
        var word = 0u;
        for (var j = 0u; j < 4u; j = j + 1u) {
            let c = pixel(x + j, y + r);
            word = word | (byte(16.0 + dot(KY, c)) << (8u * j));
            if (j < 2u) {
                left = left + c;
            } else {
                right = right + c;
            }
        }
        yuv[((y + r) * D.w + x) / 4u] = word;
    }
    left = left * 0.25;
    right = right * 0.25;
    yuv[(D.w * D.h + (y / 2u) * D.w + x) / 4u] = byte(128.0 + dot(KB, left)) | (byte(128.0 + dot(KR, left)) << 8u)
        | (byte(128.0 + dot(KB, right)) << 16u) | (byte(128.0 + dot(KR, right)) << 24u);
}
