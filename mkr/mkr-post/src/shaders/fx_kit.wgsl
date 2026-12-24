// needs poly.wgsl
// The small passes effects share (fx/kit.rs): planes of vec4 weighed together, OpenCV's pyrDown, flat inks by a byte
// mask or as polygons, and the steps of a lifted sheet's shadow (peel.shadow).
struct Params {
    w: u32,
    h: u32,
    sw: u32,
    sh: u32,
    n: u32,
    first: u32,
    x0: i32,
    y0: i32,
    a: f32,
    b: f32,
    c: f32,
    d: f32,
    colour: vec4<f32>,
}

struct Head {
    bounds: vec4<f32>,
    first: u32,
    count: u32,
    alpha: f32,
    pad: f32,
    colour: vec4<f32>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bytes: array<u32>;
@group(0) @binding(4) var<storage, read> heads: array<Head>;
@group(0) @binding(5) var<storage, read> edges: array<vec4<f32>>;

fn at(id: vec3<u32>) -> i32 {
    if (id.x >= P.w || id.y >= P.h) {
        return -1;
    }
    return i32(id.y * P.w + id.x);
}

// dst * a + src * b
@compute @workgroup_size(16, 16)
fn weigh(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        dst[i] = dst[i] * P.a + src[i] * P.b;
    }
}

// OpenCV's pyrDown of a float picture: 1 4 6 4 1 along both ways, every second pixel, BORDER_REFLECT_101.
@compute @workgroup_size(16, 16)
fn pyr_down(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    var taps = array<f32, 5>(1.0, 4.0, 6.0, 4.0, 1.0);
    var s = vec4<f32>(0.0);
    for (var y = 0; y < 5; y = y + 1) {
        let row = u32(border(2 * i32(id.y) + y - 2, i32(P.sh), BORDER_REFLECT_101)) * P.sw;
        var r = vec4<f32>(0.0);
        for (var x = 0; x < 5; x = x + 1) {
            r = r + src[row + u32(border(2 * i32(id.x) + x - 2, i32(P.sw), BORDER_REFLECT_101))] * taps[x];
        }
        s = s + r * taps[y];
    }
    dst[i] = s * (1.0 / 256.0);
}

@compute @workgroup_size(16, 16)
fn ink(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    let v = bytes[P.first + u32(i)];
    if (v != 0u) {
        let d = dst[i];
        dst[i] = vec4<f32>(d.xyz + (P.colour.xyz - d.xyz) * (f32(v) * P.a), d.w);
    }
}

var<workgroup> near: array<u32, 256>;
var<workgroup> many: u32;

@compute @workgroup_size(16, 16)
fn polys(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>,
         @builtin(local_invocation_index) li: u32) {
    if (li == 0u) {
        let lo = vec2<f32>(wg.xy * 16u);
        var n = 0u;
        for (var k = 0u; k < min(P.n, 256u); k = k + 1u) {
            let b = heads[k].bounds;
            if (b.x <= lo.x + 15.0 && b.z >= lo.x && b.y <= lo.y + 15.0 && b.w >= lo.y) {
                near[n] = k;
                n = n + 1u;
            }
        }
        many = n;
    }
    workgroupBarrier();
    let i = at(id);
    if (i < 0 || many == 0u) {
        return;
    }
    let d = dst[i];
    var c = d.xyz;
    for (var k = 0u; k < many; k = k + 1u) {
        let p = heads[near[k]];
        c = c + (p.colour.xyz - c) * (p.alpha * poly_cover(vec2<f32>(id.xy), p.first, p.count));
    }
    dst[i] = vec4<f32>(c, d.w);
}

// raise: (coverage, height x coverage)
@compute @workgroup_size(16, 16)
fn raise(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        dst[i] = vec4<f32>(src[i].x, src[i].y * src[i].x, 0.0, 0.0);
    }
}

fn in_band(c: vec4<f32>, lo: f32, hi: f32) -> f32 {
    let z = c.y / max(c.x, 1.0e-6);
    return select(0.0, c.x, z >= lo && z < hi);
}

// band_rows: each band's (coverage, coverage x height, largest) along each row, bands one after another
@compute @workgroup_size(1)
fn band_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    let lo = edges[id.x].x;
    let hi = edges[id.x + 1u].x;
    var s = vec4<f32>(0.0);
    for (var x = 0u; x < P.w; x = x + 1u) {
        let c = src[id.y * P.w + x];
        let b = in_band(c, lo, hi);
        s = vec4<f32>(s.x + b, s.y + b * (c.y / max(c.x, 1.0e-6)), max(s.z, b), 0.0);
    }
    dst[id.x * P.h + id.y] = s;
}

@compute @workgroup_size(16, 16)
fn band(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        dst[i] = vec4<f32>(in_band(src[i], P.a, P.b), 0.0, 0.0, 0.0);
    }
}

// darken: dst * (1 - a * src)
@compute @workgroup_size(16, 16)
fn darken(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        dst[i] = vec4<f32>(dst[i].x * (1.0 - P.a * clamp(src[i].x, 0.0, 1.0)), 0.0, 0.0, 0.0);
    }
}

@compute @workgroup_size(16, 16)
fn invert(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        dst[i] = vec4<f32>(1.0 - dst[i].x, 0.0, 0.0, 0.0);
    }
}
