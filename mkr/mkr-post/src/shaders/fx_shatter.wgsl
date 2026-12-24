// needs poly.wgsl
// shatter (shatter): the pane still standing with each shard's shade, the shards' shadow, the shards in flight:
// each its slab's rim, then its face, the pane carried by its map.
struct Params {
    w: u32,
    h: u32,
    n: u32,
    flag: u32,
    shadow: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
    ink: vec4<f32>,
}

struct Piece {
    bounds: vec4<f32>,
    m0: vec4<f32>,
    m1: vec4<f32>,
    m2: vec4<f32>,
    rim: vec4<f32>,
    face: vec4<f32>,
    light: vec4<f32>,
    slab: vec2<u32>,
    poly: vec2<u32>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> plate: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> rows: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> pieces: array<Piece>;

fn at(id: vec3<u32>) -> i32 {
    if (id.x >= P.w || id.y >= P.h) {
        return -1;
    }
    return i32(id.y * P.w + id.x);
}

// rows: a shard's seed, its shade, 1 while it stands
@compute @workgroup_size(16, 16)
fn stand(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    let q = vec2<f32>(id.xy);
    var best = 1.0e30;
    var c = vec4<f32>(0.0);
    for (var k = 0u; k < P.n; k = k + 1u) {
        let r = rows[k];
        let v = q - r.xy;
        let d = dot(v, v);
        if (d < best) {
            best = d;
            c = r;
        }
    }
    let pane = clamp(src[i].xyz * c.z, vec3<f32>(0.0), vec3<f32>(1.0));
    dst[i] = vec4<f32>(select(plate[i].xyz, pane, c.w == 1.0), src[i].w);
}

@compute @workgroup_size(16, 16)
fn darken(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        let d = dst[i];
        dst[i] = vec4<f32>(d.xyz + (P.ink.xyz - d.xyz) * (P.shadow * clamp(plate[i].x, 0.0, 1.0)), d.w);
    }
}

// cast: the band's polygons (rows: bounds, then where its corners are), P.shadow where any covers
@compute @workgroup_size(16, 16)
fn cast_band(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    let q = vec2<f32>(id.xy);
    var c = 0.0;
    for (var k = 0u; k < P.n; k = k + 1u) {
        let b = rows[2u * k];
        if (q.x >= b.x && q.y >= b.y && q.x <= b.z && q.y <= b.w) {
            let r = bitcast<vec4<u32>>(rows[2u * k + 1u]);
            c = c + (1.0 - c) * poly_cover(q, r.x, r.y);
        }
    }
    dst[i] = vec4<f32>(c * P.shadow, 0.0, 0.0, 0.0);
}

@compute @workgroup_size(16, 16)
fn band_keep(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        dst[i] = vec4<f32>(dst[i].x * (1.0 - src[i].x), 0.0, 0.0, 0.0);
    }
}

@compute @workgroup_size(16, 16)
fn flip(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        dst[i] = vec4<f32>(1.0 - dst[i].x, 0.0, 0.0, 0.0);
    }
}

fn linear(q: vec2<f32>) -> vec3<f32> {
    let f = floor(q);
    let t = q - f;
    let hi = vec2<i32>(i32(P.w) - 1, i32(P.h) - 1);
    let a = clamp(vec2<i32>(f), vec2<i32>(0), hi);
    let b = clamp(vec2<i32>(f) + 1, vec2<i32>(0), hi);
    let r0 = u32(a.y) * P.w;
    let r1 = u32(b.y) * P.w;
    return mix(mix(src[r0 + u32(a.x)].xyz, src[r0 + u32(b.x)].xyz, t.x),
               mix(src[r1 + u32(a.x)].xyz, src[r1 + u32(b.x)].xyz, t.x), t.y);
}

var<workgroup> near: array<u32, 256>;
var<workgroup> many: u32;

@compute @workgroup_size(16, 16)
fn fly(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>,
       @builtin(local_invocation_index) li: u32) {
    if (li == 0u) {
        let lo = vec2<f32>(wg.xy * 16u);
        var n = 0u;
        for (var k = 0u; k < min(P.n, 256u); k = k + 1u) {
            let b = pieces[k].bounds;
            if (b.x <= lo.x + 15.0 && b.z >= lo.x && b.y <= lo.y + 15.0 && b.w >= lo.y) {
                near[n] = k;
                n = n + 1u;
            }
        }
        many = n;
    }
    workgroupBarrier();
    let i = at(id);
    if (i < 0) {
        return;
    }
    let q = vec2<f32>(id.xy);
    let v = vec3<f32>(q, 1.0);
    let d = dst[i];
    var c = d.xyz;
    for (var k = 0u; k < many; k = k + 1u) {
        let p = pieces[near[k]];
        c = c + (p.rim.xyz - c) * poly_cover(q, p.slab.x, p.slab.y);
        let a = poly_cover(q, p.poly.x, p.poly.y);
        if (a > 0.0) {
            let z = dot(p.m2.xyz, v);
            let pic = linear(vec2<f32>(dot(p.m0.xyz, v), dot(p.m1.xyz, v)) / z);
            var face = (p.face.xyz + pic * p.face.w) * p.light.x;
            face = face + (P.ink.xyz - face) * p.light.y;
            c = c + (face - c) * a;
        }
    }
    dst[i] = vec4<f32>(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), d.w);
}
