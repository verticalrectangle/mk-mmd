// A sticker sheet's live figure sticker (fx/sheet.rs; mkmmd.sheet.SheetFx._sheet, live_rim, ZapFx._lay_live): the
// figure's picture times its coverage before it is carried (pic * m[..., None]), the coverage clipped, the figure
// opened by a disc before its rim is grown (live_rim's `thin`) and the sticker laid, each the numpy expression it
// stands for in float32. Planes are single floats over a box of the frame as fx_plane.wgsl's: P.w x P.h the box,
// (P.x0, P.y0) its top left in the frame, P.fw x P.fh the frame; the box holds every pixel the figure covers at all,
// so a pixel of the frame outside it is ground (covered 0). Past the frame there is no ground: OpenCV's distance
// transform finds none there.

struct Params {
    w: u32,             // the box written (the frame, for the premultiplied picture)
    h: u32,
    x0: u32,            // its top left in the frame
    y0: u32,
    fw: u32,            // the frame
    fh: u32,
    n: u32,             // the opening's passes: the reach searched, px
    flag: u32,          // core_rows, open_rows: their bound (px squared); lay: 1 with a rim
    colour: vec4<f32>,  // lay: the rim's colour
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> fa: array<f32>;              // a plane read
@group(0) @binding(2) var<storage, read_write> fb: array<f32>;        // a plane written
@group(0) @binding(3) var<storage, read> fc: array<f32>;              // a second plane read
@group(0) @binding(6) var<storage, read> packed: array<u32>;          // a picture as read: r | g << 8 | b << 16 | a << 24
@group(0) @binding(7) var<storage, read> lut: array<f32>;             // v / 255 as numpy makes it
@group(0) @binding(8) var<storage, read> src: array<vec4<f32>>;       // a picture read (the frame's, or a box plane)
@group(0) @binding(9) var<storage, read_write> pic: array<vec4<f32>>; // a picture written, or the frame's drawn on

const FAR: f32 = 1.0e9;                 // no pixel sought within the reach

fn here(id: vec3<u32>) -> i32 {
    if (id.x >= P.w || id.y >= P.h) {
        return -1;
    }
    return i32(id.y * P.w + id.x);
}

// ---------------------------------------------------------------- the cut
// premul_plate: the plate's picture (its packed bytes widened by `lut`, as mkmmd.post.read reads it) times the
// figure's coverage `fa`, over the frame: pic * m[..., None] (rgb; 0 in .w).
@compute @workgroup_size(16, 16)
fn premul_plate(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = here(id);
    if (i < 0) {
        return;
    }
    let p = packed[i];
    let m = fa[i];
    pic[i] = vec4<f32>(lut[p & 255u] * m, lut[(p >> 8u) & 255u] * m, lut[(p >> 16u) & 255u] * m, 0.0);
}

// premul_picture: the same of the picture as it reaches the sheet (`src`).
@compute @workgroup_size(16, 16)
fn premul_picture(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = here(id);
    if (i < 0) {
        return;
    }
    pic[i] = vec4<f32>(src[i].xyz * fa[i], 0.0);
}

// unit: np.clip(cov, 0.0, 1.0), in place.
@compute @workgroup_size(16, 16)
fn unit(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = here(id);
    if (i < 0) {
        return;
    }
    fb[i] = clamp(fb[i], 0.0, 1.0);
}

// ---------------------------------------------------------------- live_rim's opening (`thin`)
// The figure is its pixels covered a half or more (`cov >= 0.5`), the ground every other pixel of the frame. Its core
// is the pixels of it no pixel of the ground lies under P.flag px squared from (cv2.distanceTransform(inside) > r:
// OpenCV's exact distance is the float32 square root of a whole number of px squared, so the bound is a whole number);
// the figure opened, its pixels within P.flag px squared of the core (distanceTransform(1 - core) <= r + 0.5). Each
// distance is found in two passes: the rows to the nearest pixel sought in a pixel's own column out to the reach P.n,
// then the least of dx * dx + that squared over the columns within the reach, as whole numbers.

// Whether the frame's pixel in column `x` of the box and row `fy` of the frame is of the ground (coverage `fa` over the
// box).
fn ground(x: u32, fy: i32) -> bool {
    if (fy < 0 || fy >= i32(P.fh)) {
        return false;
    }
    let y = fy - i32(P.y0);
    if (y < 0 || y >= i32(P.h)) {
        return true;
    }
    return fa[u32(y) * P.w + x] < 0.5;
}

// ground_cols: the rows to the nearest pixel of the ground in each pixel's column, FAR past the reach.
@compute @workgroup_size(16, 16)
fn ground_cols(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = here(id);
    if (i < 0) {
        return;
    }
    let y = i32(P.y0 + id.y);
    var v = FAR;
    for (var k = 0; k <= i32(P.n); k = k + 1) {
        if (ground(id.x, y - k) || ground(id.x, y + k)) {
            v = f32(k);
            break;
        }
    }
    fb[i] = v;
}

// core_rows: the core (1, else 0): a pixel of the figure (coverage `fc`) with no pixel of the ground under P.flag px
// squared from it (ground_cols's rows in `fa`; a column of the frame outside the box is ground all down).
@compute @workgroup_size(16, 16)
fn core_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = here(id);
    if (i < 0) {
        return;
    }
    var core = fc[i] >= 0.5;
    if (core) {
        let x = i32(P.x0 + id.x);
        let row = id.y * P.w;
        let reach = i32(P.n);
        let least = f32(P.flag);
        for (var k = -reach; k <= reach; k = k + 1) {
            let q = x + k;
            if (q < 0 || q >= i32(P.fw)) {
                continue;
            }
            let b = q - i32(P.x0);
            var c = 0.0;
            if (b >= 0 && b < i32(P.w)) {
                c = fa[row + u32(b)];
            }
            if (c < FAR && f32(k * k) + c * c < least) {
                core = false;
                break;
            }
        }
    }
    fb[i] = select(0.0, 1.0, core);
}

// core_cols: the rows to the nearest pixel of the core (`fa`, 1; it lies in the box) in each pixel's column, FAR past
// the reach.
@compute @workgroup_size(16, 16)
fn core_cols(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = here(id);
    if (i < 0) {
        return;
    }
    let y = i32(id.y);
    var v = FAR;
    for (var k = 0; k <= i32(P.n); k = k + 1) {
        let up = y - k;
        let down = y + k;
        if ((up >= 0 && fa[u32(up) * P.w + id.x] >= 0.5) || (down < i32(P.h) && fa[u32(down) * P.w + id.x] >= 0.5)) {
            v = f32(k);
            break;
        }
    }
    fb[i] = v;
}

// open_rows: the figure opened (1, else 0): a pixel of the figure (coverage `fc`) with a pixel of the core P.flag px
// squared from it at most (core_cols's rows in `fa`), live_rim's `near & inside`.
@compute @workgroup_size(16, 16)
fn open_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = here(id);
    if (i < 0) {
        return;
    }
    var near = false;
    if (fc[i] >= 0.5) {
        let x = i32(id.x);
        let row = id.y * P.w;
        let reach = i32(P.n);
        let most = f32(P.flag);
        for (var k = -reach; k <= reach; k = k + 1) {
            let q = x + k;
            if (q < 0 || q >= i32(P.w)) {
                continue;
            }
            let c = fa[row + u32(q)];
            if (c < FAR && f32(k * k) + c * c <= most) {
                near = true;
                break;
            }
        }
    }
    fb[i] = select(0.0, 1.0, near);
}

// rim: the rim grown round the opened figure (`fb`, in place) never under the coverage itself (`fc`):
// np.maximum(_grow(...), cov).
@compute @workgroup_size(16, 16)
fn rim(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = here(id);
    if (i < 0) {
        return;
    }
    fb[i] = max(fb[i], fc[i]);
}

// ---------------------------------------------------------------- the lay
// lay: the sticker over the box of the frame's picture `pic` (_lay_live): its face, the carried picture times the
// coverage (`src`, a box plane) and with a rim (P.flag 1) the rim's colour over the rim outside the coverage,
// rgb + colour * (ring - cov); then face + pic * (1 - ring), the rim `fc` and the coverage `fa`.
@compute @workgroup_size(16, 16)
fn lay(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = here(id);
    if (i < 0) {
        return;
    }
    let ring = fc[i];
    var face = src[i].xyz;
    if (P.flag == 1u) {
        face = face + P.colour.xyz * (ring - fa[i]);
    }
    let f = (P.y0 + id.y) * P.fw + P.x0 + id.x;
    let c = pic[f];
    pic[f] = vec4<f32>(face + c.xyz * (1.0 - ring), c.w);
}
