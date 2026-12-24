// fling (sheet: stamp, _accumulate, put): a sticker's tile carried into its box, its rim under it (or its back
// alone), its shadow under both, a share of the shutter; then the sum laid on the frame. A tile shown smaller than it is
// cut is averaged over the tile px each frame px covers.
struct Params {
    w: u32,
    h: u32,
    tw: u32,
    th: u32,
    x0: u32,
    y0: u32,
    ring: u32,
    over: u32,
    m: vec4<f32>,
    o: vec4<f32>,       // the map's shift, how lit it is, and its scale (sticker) or its share of the shutter (add)
    colour: vec4<f32>,
    shadow: vec4<f32>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> aux: array<vec4<f32>>;

struct Two {
    pic: vec4<f32>,
    rim: f32,
}

fn tap(x: i32, y: i32) -> Two {
    if (x < 0 || y < 0 || x >= i32(P.tw) || y >= i32(P.th)) {
        return Two(vec4<f32>(0.0), 0.0);
    }
    let i = u32(y) * P.tw + u32(x);
    return Two(src[i], select(0.0, aux[i].x, P.ring == 1u));
}

fn on_tile(q: vec2<f32>) -> Two {
    let f = floor(q);
    let t = q - f;
    let x = i32(f.x);
    let y = i32(f.y);
    let a = tap(x, y);
    let b = tap(x + 1, y);
    let c = tap(x, y + 1);
    let d = tap(x + 1, y + 1);
    return Two(mix(mix(a.pic, b.pic, t.x), mix(c.pic, d.pic, t.x), t.y), mix(mix(a.rim, b.rim, t.x), mix(c.rim, d.rim, t.x), t.y));
}

@compute @workgroup_size(16, 16)
fn sticker(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let n = i32(clamp(ceil(1.0 / max(P.o.w, 0.05) - 0.35), 1.0, 8.0));
    var pic = vec4<f32>(0.0);
    var rim = 0.0;
    for (var j = 0; j < n; j = j + 1) {
        for (var k = 0; k < n; k = k + 1) {
            let p = vec2<f32>(f32(id.x + P.x0), f32(id.y + P.y0)) + (vec2<f32>(f32(k), f32(j)) + 0.5) / f32(n) - 0.5;
            let g = on_tile(vec2<f32>(dot(P.m.xy, p), dot(P.m.zw, p)) + P.o.xy);
            pic = pic + g.pic;
            rim = rim + g.rim;
        }
    }
    let s = 1.0 / f32(n * n);
    pic = pic * s;
    rim = clamp(rim * s, 0.0, 1.0);
    let a = clamp(pic.w, 0.0, 1.0);
    var c = pic.xyz + P.colour.xyz * (rim * (1.0 - a));
    let both = a + rim - a * rim;
    if (P.over == 1u) {
        c = P.colour.xyz * max(rim, a);
        dst[id.y * P.w + id.x] = vec4<f32>(c * P.o.z, max(rim, a));
        return;
    }
    dst[id.y * P.w + id.x] = vec4<f32>(c * P.o.z, both);
}

@compute @workgroup_size(16, 16)
fn add(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    var c = src[i];
    if (P.shadow.w > 0.0) {
        let k = P.shadow.w * aux[i].w;
        let lit = select(P.o.z, 1.0, P.over == 1u);
        c = vec4<f32>(c.xyz + P.shadow.xyz * (k * (1.0 - c.w)) * lit, c.w + k - c.w * k);
    }
    dst[i] = dst[i] + c * P.o.w;
}

@compute @workgroup_size(16, 16)
fn lay(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let s = src[id.y * P.w + id.x];
    let i = (id.y + P.y0) * P.tw + id.x + P.x0;
    dst[i] = vec4<f32>(dst[i].xyz * (1.0 - s.w) + s.xyz, dst[i].w);
}
