// needs sample.wgsl
// mkmmd.framefx.mosh_step, mosh_carry and FrameFx._mosh: the held picture carried along block moves, and mixed over
// the frame.
//   step   the held picture one frame on along the cut's own motion: each pixel takes what stood its block's move
//          behind it (cv2.remap at (x - mx, y - my), INTER_LINEAR, BORDER_REPLICATE; with `edges` BORDER_CONSTANT
//          0: nothing comes in from past the frame), the move its block's ((cols[x], rows[y]) of the gw x gh blocks,
//          as mosh_field's nearest resizes read them) / MOSH_SCALE
//   carry  the held picture `carries` steps along a made-up flow's whole-pixel block moves (mosh_carry: cv2.remap
//          INTER_NEAREST, BORDER_REPLICATE, again and again): each step a pixel takes the one its block's move behind
//          it, so the steps chain into one read through where each lands; with `edges` a read that passes the
//          frame's edge on the way is empty
//   ready  the picture a mosh starts from, into `dst`: premultiplied by its alpha (a plate, at its own size, before it
//          is fitted to the frame) or made opaque
//   sweep  the held picture emptied under her figure (times 1 - its coverage), premultiplied as it is
//   mix    img * (1 - a) + held * a, a the strength (times the mask's region: the figure's coverage or 1 - it); a held
//          picture with an alpha (premultiplied) is laid by it: img * (1 - a * A) + held * a
// Each step in numpy's order and float32.

struct Params {
    w: u32,
    h: u32,
    gw: u32,
    masked: u32,        // 0 none, 1 the figure, 2 the ground
    s: f32,
    one_minus: f32,     // 1 - s as numpy rounds it
    carries: u32,
    pad: f32,
    edges: u32,         // 1: what is read past the frame is empty
    alpha: u32,         // 1: the held picture carries an alpha (premultiplied)
    plate: u32,         // 1: `ready` premultiplies (a picture file), else makes it opaque
    pad2: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> held: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> blocks: array<f32>;      // (gh, gw, 2): x, y moves at MOSH_SCALE
@group(0) @binding(4) var<storage, read> cols: array<u32>;
@group(0) @binding(5) var<storage, read> rows: array<u32>;
@group(0) @binding(6) var<storage, read> img: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> fig: array<u32>;
@group(0) @binding(8) var<storage, read> lut: array<f32>;

fn fetch(which: u32, i: u32) -> vec4<f32> {
    return held[i];
}

@compute @workgroup_size(16, 16)
fn step(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let k = 2u * (rows[id.y] * P.gw + cols[id.x]);
    let mx = blocks[k] / 0.25;
    let my = blocks[k + 1u] / 0.25;
    let mode = select(BORDER_REPLICATE, BORDER_CONSTANT, P.edges == 1u);
    dst[id.y * P.w + id.x] = sample_bilinear(0u, f32(id.x) - mx, f32(id.y) - my, P.w, P.h, mode, vec4<f32>(0.0));
}

@compute @workgroup_size(16, 16)
fn carry(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    var x = i32(id.x);
    var y = i32(id.y);
    var gone = false;
    for (var n = 0u; n < P.carries; n++) {
        let k = 2u * (rows[y] * P.gw + cols[x]);
        let nx = x - i32(blocks[k]);
        let ny = y - i32(blocks[k + 1u]);
        if (P.edges == 1u && (nx < 0 || ny < 0 || nx >= i32(P.w) || ny >= i32(P.h))) {
            gone = true;
            break;
        }
        x = clamp(nx, 0, i32(P.w) - 1);
        y = clamp(ny, 0, i32(P.h) - 1);
    }
    dst[id.y * P.w + id.x] = select(held[u32(y) * P.w + u32(x)], vec4<f32>(0.0), gone);
}

@compute @workgroup_size(16, 16)
fn ready(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let q = held[i];
    dst[i] = select(vec4<f32>(q.xyz, 1.0), vec4<f32>(q.xyz * q.w, q.w), P.plate == 1u);
}

@compute @workgroup_size(16, 16)
fn sweep(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    dst[i] = dst[i] * (1.0 - lut[fig[i] & 255u]);
}

@compute @workgroup_size(16, 16)
fn mix(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let p = img[i];
    let q = held[i];
    if (P.masked == 0u) {
        if (P.alpha == 1u) {
            dst[i] = vec4<f32>(p.xyz * (1.0 - P.s * q.w) + q.xyz * P.s, p.w);
            return;
        }
        dst[i] = vec4<f32>(p.xyz * P.one_minus + q.xyz * P.s, p.w);
        return;
    }
    let m = lut[fig[i] & 255u];
    let a = P.s * select(1.0 - m, m, P.masked == 1u);
    if (P.alpha == 1u) {
        dst[i] = vec4<f32>(p.xyz * (1.0 - a * q.w) + q.xyz * a, p.w);
        return;
    }
    dst[i] = vec4<f32>(p.xyz * (1.0 - a) + q.xyz * a, p.w);
}
