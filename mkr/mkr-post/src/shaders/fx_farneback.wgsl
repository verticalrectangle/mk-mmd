// farneback (fx/farneback.rs): OpenCV's dense optical flow, cv2.calcOpticalFlowFarneback's CPU algorithm
// (modules/video/src/optflowgf.cpp: FarnebackPolyExp, FarnebackUpdateMatrices, FarnebackUpdateFlow_Blur) in float32,
// a pixel a thread where the CPU runs along its rows. R (the polynomial expansion) and M (the matrices) are two vec4 a
// pixel: (r0, r1, r2, r3), (r4, 0, 0, 0).
//
//   grey         a picture's 8-bit luma as mkmmd.sky.flow_moves takes it (clip(rgb @ LUMA) * 255 + 0.5, truncated)
//   poly_v       the vertical part of FarnebackPolyExp: each pixel's (g, xg, xxg) sums down its column (rows held to
//                the picture)
//   poly_h       its horizontal part: R from those sums along the row (columns held to the picture)
//   matrices     FarnebackUpdateMatrices: M from R0, R1 (read at the flow's displacement) and the flow
//   box_v        the vertical part of the box blur of M over the window (rows held to the picture)
//   solve        its horizontal part, then the flow that solves the blurred matrices
//   scale        a plane times P.a (the flow carried up a level)

struct Params {
    w: u32,
    h: u32,
    n: u32,             // poly_*: the expansion's reach; box_v, solve: the window's half (winsize / 2)
    zero: u32,          // 0, unknown to the compiler: keeps a product from fusing into a sum
    a: f32,             // solve: 1 / winsize²; scale: the factor
    pad0: f32,
    pad1: f32,
    pad2: f32,
    k: vec4<f32>,       // poly_h: ig11, ig03, ig33, ig55
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> tab: array<f32>;
@group(0) @binding(4) var<storage, read> r0: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> r1: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> flw: array<vec4<f32>>;

fn exact(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ P.zero);
}

fn inside(id: vec3<u32>) -> bool {
    return id.x < P.w && id.y < P.h;
}

@compute @workgroup_size(16, 16)
fn grey(@builtin(global_invocation_id) id: vec3<u32>) {
    if (!inside(id)) {
        return;
    }
    let i = id.y * P.w + id.x;
    let c = src[i].xyz;
    let l = (exact(c.x * 0.2126) + exact(c.y * 0.7152)) + exact(c.z * 0.0722);
    dst[i] = vec4<f32>(f32(u32(exact(clamp(l, 0.0, 1.0) * 255.0) + 0.5)), 0.0, 0.0, 0.0);
}

// tab: g[0..n], xg[0..n], xxg[0..n]
fn g(k: u32) -> f32 {
    return tab[k];
}

fn xg(k: u32) -> f32 {
    return tab[P.n + 1u + k];
}

fn xxg(k: u32) -> f32 {
    return tab[2u * (P.n + 1u) + k];
}

@compute @workgroup_size(16, 16)
fn poly_v(@builtin(global_invocation_id) id: vec3<u32>) {
    if (!inside(id)) {
        return;
    }
    let y = i32(id.y);
    let x = id.x;
    var t = vec3<f32>(src[id.y * P.w + x].x * g(0u), 0.0, 0.0);
    for (var k = 1u; k <= P.n; k = k + 1u) {
        let a = src[u32(max(y - i32(k), 0)) * P.w + x].x;
        let b = src[u32(min(y + i32(k), i32(P.h) - 1)) * P.w + x].x;
        let p = a + b;
        t = t + vec3<f32>(g(k) * p, xg(k) * (b - a), xxg(k) * p);
    }
    dst[id.y * P.w + x] = vec4<f32>(t, 0.0);
}

@compute @workgroup_size(16, 16)
fn poly_h(@builtin(global_invocation_id) id: vec3<u32>) {
    if (!inside(id)) {
        return;
    }
    let row = id.y * P.w;
    let x = i32(id.x);
    let c = src[row + id.x].xyz;
    var b1 = c.x * g(0u);
    var b2 = 0.0;
    var b3 = c.y * g(0u);
    var b4 = 0.0;
    var b5 = c.z * g(0u);
    var b6 = 0.0;
    for (var k = 1u; k <= P.n; k = k + 1u) {
        let l = src[row + u32(max(x - i32(k), 0))].xyz;
        let r = src[row + u32(min(x + i32(k), i32(P.w) - 1))].xyz;
        let tg = r.x + l.x;
        b1 = b1 + tg * g(k);
        b4 = b4 + tg * xxg(k);
        b2 = b2 + (r.x - l.x) * xg(k);
        b3 = b3 + (r.y + l.y) * g(k);
        b6 = b6 + (r.y - l.y) * xg(k);
        b5 = b5 + (r.z + l.z) * g(k);
    }
    let i = 2u * (row + id.x);
    dst[i] = vec4<f32>(b3 * P.k.x, b2 * P.k.x, b1 * P.k.y + b5 * P.k.z, b1 * P.k.y + b4 * P.k.z);
    dst[i + 1u] = vec4<f32>(b6 * P.k.w, 0.0, 0.0, 0.0);
}

// FarnebackUpdateMatrices' `border` weights {0.14, 0.14, 0.4472, 0.4472, 0.4472} of the five pixels along each edge.
fn edge_weight(x: i32, w: i32) -> f32 {
    var s = 1.0;
    if (x < 5) {
        s = s * select(0.4472, 0.14, x < 2);
    }
    if (x >= w - 5) {
        s = s * select(0.4472, 0.14, w - x - 1 < 2);
    }
    return s;
}

@compute @workgroup_size(16, 16)
fn matrices(@builtin(global_invocation_id) id: vec3<u32>) {
    if (!inside(id)) {
        return;
    }
    let w = i32(P.w);
    let h = i32(P.h);
    let x = i32(id.x);
    let y = i32(id.y);
    let i = id.y * P.w + id.x;
    let d = flw[i].xy;
    let fx0 = f32(x) + d.x;
    let fy0 = f32(y) + d.y;
    let x1 = i32(floor(fx0));
    let y1 = i32(floor(fy0));
    let fx = fx0 - f32(x1);
    let fy = fy0 - f32(y1);
    let a0 = r0[2u * i];
    let a1 = r0[2u * i + 1u];
    var q: vec4<f32>;
    var q4: f32;
    var r4: f32;
    var r5: f32;
    var r6: f32;
    if (x1 >= 0 && x1 < w - 1 && y1 >= 0 && y1 < h - 1) {
        let j = u32(y1) * P.w + u32(x1);
        let a00 = (1.0 - fx) * (1.0 - fy);
        let a01 = fx * (1.0 - fy);
        let a10 = (1.0 - fx) * fy;
        let a11 = fx * fy;
        q = a00 * r1[2u * j] + a01 * r1[2u * (j + 1u)] + a10 * r1[2u * (j + P.w)] + a11 * r1[2u * (j + P.w + 1u)];
        q4 = a00 * r1[2u * j + 1u].x + a01 * r1[2u * (j + 1u) + 1u].x + a10 * r1[2u * (j + P.w) + 1u].x
            + a11 * r1[2u * (j + P.w + 1u) + 1u].x;
        r4 = (a0.z + q.z) * 0.5;
        r5 = (a0.w + q.w) * 0.5;
        r6 = (a1.x + q4) * 0.25;
    } else {
        q = vec4<f32>(0.0);
        r4 = a0.z;
        r5 = a0.w;
        r6 = a1.x * 0.5;
    }
    var r2 = (a0.x - q.x) * 0.5;
    var r3 = (a0.y - q.y) * 0.5;
    r2 = r2 + r4 * d.y + r6 * d.x;
    r3 = r3 + r6 * d.y + r5 * d.x;
    if (x < 5 || x >= w - 5 || y < 5 || y >= h - 5) {
        let s = edge_weight(x, w) * edge_weight(y, h);
        r2 = r2 * s;
        r3 = r3 * s;
        r4 = r4 * s;
        r5 = r5 * s;
        r6 = r6 * s;
    }
    dst[2u * i] = vec4<f32>(r4 * r4 + r6 * r6, (r4 + r5) * r6, r5 * r5 + r6 * r6, r4 * r2 + r6 * r3);
    dst[2u * i + 1u] = vec4<f32>(r6 * r2 + r5 * r3, 0.0, 0.0, 0.0);
}

// box_v: each pixel's M summed over the rows y - n .. y + n, the picture's first and last rows repeated past it.
@compute @workgroup_size(16, 16)
fn box_v(@builtin(global_invocation_id) id: vec3<u32>) {
    if (!inside(id)) {
        return;
    }
    let y = i32(id.y);
    var s0 = vec4<f32>(0.0);
    var s1 = 0.0;
    for (var k = -i32(P.n); k <= i32(P.n); k = k + 1) {
        let j = 2u * (u32(clamp(y + k, 0, i32(P.h) - 1)) * P.w + id.x);
        s0 = s0 + r0[j];
        s1 = s1 + r0[j + 1u].x;
    }
    let i = 2u * (id.y * P.w + id.x);
    dst[i] = s0;
    dst[i + 1u] = vec4<f32>(s1, 0.0, 0.0, 0.0);
}

// solve: the column sums (r0) summed over the columns x - n .. x + n, times 1 / winsize² (P.a): g11, g12, g22, h1, h2;
// the flow (g11 h2 - g12 h1, g22 h1 - g12 h2) / (g11 g22 - g12² + 1e-3).
@compute @workgroup_size(16, 16)
fn solve(@builtin(global_invocation_id) id: vec3<u32>) {
    if (!inside(id)) {
        return;
    }
    let x = i32(id.x);
    let row = id.y * P.w;
    var s0 = vec4<f32>(0.0);
    var s1 = 0.0;
    for (var k = -i32(P.n); k <= i32(P.n); k = k + 1) {
        let j = 2u * (row + u32(clamp(x + k, 0, i32(P.w) - 1)));
        s0 = s0 + r0[j];
        s1 = s1 + r0[j + 1u].x;
    }
    let g11 = s0.x * P.a;
    let g12 = s0.y * P.a;
    let g22 = s0.z * P.a;
    let h1 = s0.w * P.a;
    let h2 = s1 * P.a;
    let idet = 1.0 / (g11 * g22 - g12 * g12 + 1e-3);
    dst[row + id.x] = vec4<f32>((g11 * h2 - g12 * h1) * idet, (g22 * h1 - g12 * h2) * idet, 0.0, 0.0);
}

@compute @workgroup_size(16, 16)
fn scale(@builtin(global_invocation_id) id: vec3<u32>) {
    if (!inside(id)) {
        return;
    }
    let i = id.y * P.w + id.x;
    dst[i] = src[i] * P.a;
}
