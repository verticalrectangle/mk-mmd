// The collages' last steps (framefx: mirror, panels): a quarter of the folded picture, a panel added in its band.
struct Params {
    w: u32,
    h: u32,
    region: u32,
    back: u32,
    a: vec4<f32>,
    colour: vec4<f32>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;

fn tap(x: i32, y: i32) -> vec4<f32> {
    let mode = select(BORDER_REFLECT, BORDER_CONSTANT, P.back == 1u);
    let i = border(x, i32(P.w), mode);
    let j = border(y, i32(P.h), mode);
    if (i < 0 || j < 0) {
        return P.colour;
    }
    return src[u32(j) * P.w + u32(i)];
}

// fold: where the pixel is on the side P.region (1 left for right, 2 top for bottom), what the other side shows there;
// P.a.z, P.a.w: 1 the far side of the centre is folded, -1 the near one, 0 not along this axis
@compute @workgroup_size(16, 16)
fn fold(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let q = vec2<f32>(id.xy);
    let rx = (P.a.z > 0.0 && q.x >= P.a.x) || (P.a.z < 0.0 && q.x < P.a.x);
    let ry = (P.a.w > 0.0 && q.y >= P.a.y) || (P.a.w < 0.0 && q.y < P.a.y);
    if (select(0u, 1u, rx) + select(0u, 2u, ry) != P.region) {
        return;
    }
    let i = id.y * P.w + id.x;
    if (P.region == 0u) {
        dst[i] = src[i];
        return;
    }
    let m = vec2<f32>(select(q.x, 2.0 * P.a.x - q.x, rx), select(q.y, 2.0 * P.a.y - q.y, ry));
    let f = floor(m);
    let t = m - f;
    let x = i32(f.x);
    let y = i32(f.y);
    dst[i] = mix(mix(tap(x, y), tap(x + 1, y), t.x), mix(tap(x, y + 1), tap(x + 1, y + 1), t.x), t.y);
}

@compute @workgroup_size(16, 16)
fn panel(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let q = vec2<f32>(id.xy) + 0.5;
    let u = select(q.x + (q.y - f32(P.h) / 2.0) * P.a.z, q.y + (q.x - f32(P.w) / 2.0) * P.a.z, P.back == 1u);
    let c = clamp(u - P.a.x + 0.5, 0.0, 1.0) * clamp(P.a.y - u + 0.5, 0.0, 1.0);
    let i = id.y * P.w + id.x;
    var d = vec4<f32>(0.0);
    if (P.region == 0u) {
        d = dst[i];
    }
    dst[i] = d + src[i] * c;
}
