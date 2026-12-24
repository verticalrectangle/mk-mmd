// A picture through a baseline JPEG and back, in libjpeg's whole-number arithmetic: its colour conversion, 4:2:0 chroma
// (halved with its alternating bias, doubled by its triangle filter), the accurate forward and inverse transforms
// (jfdctint, jidctint) and the rounding of each coefficient to its table's step. `planes`: luma (P.n x P.flag), then
// the two chromas at half the size.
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
@group(0) @binding(3) var<storage, read_write> planes: array<i32>;
@group(0) @binding(4) var<storage, read> steps: array<i32>;

@compute @workgroup_size(16, 16)
fn split(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.n || id.y >= P.flag) {
        return;
    }
    let c = vec3<i32>(floor(clamp(src[min(id.y, P.h - 1u) * P.w + min(id.x, P.w - 1u)].xyz, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0 + 0.5));
    let y = (19595 * c.x + 38470 * c.y + 7471 * c.z + 32768) >> 16u;
    let cb = (-11059 * c.x - 21709 * c.y + 32768 * c.z + 8421375) >> 16u;
    let cr = (32768 * c.x - 27439 * c.y - 5329 * c.z + 8421375) >> 16u;
    planes[id.y * P.n + id.x] = y | (cb << 8u) | (cr << 16u);
}

@compute @workgroup_size(16, 16)
fn halve(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.n / 2u || id.y >= P.flag / 2u) {
        return;
    }
    let i = 2u * id.y * P.n + 2u * id.x;
    var cb = 1 + i32(id.x & 1u);
    var cr = cb;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let v = planes[i + (k & 1u) + (k >> 1u) * P.n];
        cb = cb + ((v >> 8u) & 255);
        cr = cr + ((v >> 16u) & 255);
    }
    let first = P.n * P.flag;
    let j = id.y * (P.n / 2u) + id.x;
    planes[first + j] = cb >> 2u;
    planes[first + first / 4u + j] = cr >> 2u;
}

var<private> v: array<i32, 64>;

fn descale(x: i32, n: u32) -> i32 {
    return (x + (1 << (n - 1u))) >> n;
}

// one line of eight (from `o`, `s` apart) forward; the last pass takes the first one's two extra bits back out
fn forward(o: u32, s: u32, last: bool) {
    let d = array<i32, 8>(v[o], v[o + s], v[o + 2u * s], v[o + 3u * s], v[o + 4u * s], v[o + 5u * s], v[o + 6u * s], v[o + 7u * s]);
    var t0 = d[0] + d[7];
    var t7 = d[0] - d[7];
    var t1 = d[1] + d[6];
    var t6 = d[1] - d[6];
    var t2 = d[2] + d[5];
    var t5 = d[2] - d[5];
    var t3 = d[3] + d[4];
    var t4 = d[3] - d[4];
    let t10 = t0 + t3;
    let t13 = t0 - t3;
    let t11 = t1 + t2;
    let t12 = t1 - t2;
    let n = select(11u, 15u, last);
    if (last) {
        v[o] = descale(t10 + t11, 2u);
        v[o + 4u * s] = descale(t10 - t11, 2u);
    } else {
        v[o] = (t10 + t11) << 2u;
        v[o + 4u * s] = (t10 - t11) << 2u;
    }
    let e = (t12 + t13) * 4433;
    v[o + 2u * s] = descale(e + t13 * 6270, n);
    v[o + 6u * s] = descale(e - t12 * 15137, n);
    var z1 = t4 + t7;
    var z2 = t5 + t6;
    var z3 = t4 + t6;
    var z4 = t5 + t7;
    let z5 = (z3 + z4) * 9633;
    t4 = t4 * 2446;
    t5 = t5 * 16819;
    t6 = t6 * 25172;
    t7 = t7 * 12299;
    z1 = z1 * -7373;
    z2 = z2 * -20995;
    z3 = z3 * -16069 + z5;
    z4 = z4 * -3196 + z5;
    v[o + 7u * s] = descale(t4 + z1 + z3, n);
    v[o + 5u * s] = descale(t5 + z2 + z4, n);
    v[o + 3u * s] = descale(t6 + z2 + z3, n);
    v[o + s] = descale(t7 + z1 + z4, n);
}

fn inverse(o: u32, s: u32, n: u32) {
    let a = v[o + 2u * s];
    let b = v[o + 6u * s];
    let e = (a + b) * 4433;
    let t2 = e - b * 15137;
    let t3 = e + a * 6270;
    let t0 = (v[o] + v[o + 4u * s]) << 13u;
    let t1 = (v[o] - v[o + 4u * s]) << 13u;
    let t10 = t0 + t3;
    let t13 = t0 - t3;
    let t11 = t1 + t2;
    let t12 = t1 - t2;
    var q0 = v[o + 7u * s];
    var q1 = v[o + 5u * s];
    var q2 = v[o + 3u * s];
    var q3 = v[o + s];
    let z5 = (q0 + q2 + q1 + q3) * 9633;
    let z1 = (q0 + q3) * -7373;
    let z2 = (q1 + q2) * -20995;
    let z3 = (q0 + q2) * -16069 + z5;
    let z4 = (q1 + q3) * -3196 + z5;
    q0 = q0 * 2446 + z1 + z3;
    q1 = q1 * 16819 + z2 + z4;
    q2 = q2 * 25172 + z2 + z3;
    q3 = q3 * 12299 + z1 + z4;
    v[o] = descale(t10 + q3, n);
    v[o + 7u * s] = descale(t10 - q3, n);
    v[o + s] = descale(t11 + q2, n);
    v[o + 6u * s] = descale(t11 - q2, n);
    v[o + 2u * s] = descale(t12 + q1, n);
    v[o + 5u * s] = descale(t12 - q1, n);
    v[o + 3u * s] = descale(t13 + q0, n);
    v[o + 4u * s] = descale(t13 - q0, n);
}

// one 8 x 8 block of the plane at P.n (P.w px a row) coded and decoded with the table at P.flag
@compute @workgroup_size(1)
fn blocks(@builtin(global_invocation_id) id: vec3<u32>) {
    let first = P.n + id.y * 8u * P.w + id.x * 8u;
    for (var i = 0u; i < 64u; i = i + 1u) {
        v[i] = (planes[first + (i >> 3u) * P.w + (i & 7u)] & 255) - 128;
    }
    for (var i = 0u; i < 8u; i = i + 1u) {
        forward(i * 8u, 1u, false);
    }
    for (var i = 0u; i < 8u; i = i + 1u) {
        forward(i, 8u, true);
    }
    for (var i = 0u; i < 64u; i = i + 1u) {
        let q = steps[P.flag + i];
        let a = (abs(v[i]) + q * 4) / (q * 8);
        v[i] = sign(v[i]) * a * q;
    }
    for (var i = 0u; i < 8u; i = i + 1u) {
        inverse(i, 8u, 11u);
    }
    for (var i = 0u; i < 8u; i = i + 1u) {
        inverse(i * 8u, 1u, 18u);
    }
    for (var i = 0u; i < 64u; i = i + 1u) {
        planes[first + (i >> 3u) * P.w + (i & 7u)] = clamp(v[i] + 128, 0, 255);
    }
}

// a chroma's column at half px x: three parts of its own row, one of the nearer row beside it
fn column(first: u32, x: i32, y: u32) -> i32 {
    let last = i32((P.h + 1u) / 2u) - 1;
    let own = i32(y >> 1u);
    let by = clamp(own + select(-1, 1, (y & 1u) == 1u), 0, last);
    return 3 * planes[first + u32(own) * (P.n / 2u) + u32(x)] + planes[first + u32(by) * (P.n / 2u) + u32(x)];
}

fn chroma(first: u32, x: u32, y: u32) -> i32 {
    let last = i32((P.w + 1u) / 2u) - 1;
    let own = i32(x >> 1u);
    let c = column(first, own, y);
    let right = (x & 1u) == 1u;
    let by = own + select(-1, 1, right);
    if (by < 0 || by > last) {
        return (4 * c + select(8, 7, right)) >> 4u;
    }
    return (3 * c + column(first, by, y) + select(8, 7, right)) >> 4u;
}

@compute @workgroup_size(16, 16)
fn merge(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let first = P.n * P.flag;
    let y = planes[id.y * P.n + id.x];
    let cb = chroma(first, id.x, id.y) - 128;
    let cr = chroma(first + first / 4u, id.x, id.y) - 128;
    let c = vec3<i32>(y + ((91881 * cr + 32768) >> 16u), y + ((-22554 * cb - 46802 * cr + 32768) >> 16u),
                      y + ((116130 * cb + 32768) >> 16u));
    dst[id.y * P.w + id.x] = vec4<f32>(vec3<f32>(clamp(c, vec3<i32>(0), vec3<i32>(255))) / 255.0, 1.0);
}
