// needs poly.wgsl
// cards (eralook.cards): a card's shadow, then its faces that are seen, laid over one another, over the frame.
struct Params {
    w: u32,
    h: u32,
    fw: u32,
    n: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    dark: f32,
    opacity: f32,
    pad0: f32,
    pad1: f32,
}

struct Face {
    m0: vec4<f32>,
    m1: vec4<f32>,
    m2: vec4<f32>,
    colour: vec4<f32>,
    light: vec3<f32>,
    kind: u32,
    points: vec4<u32>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> mask: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> texture: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> faces: array<Face>;

@compute @workgroup_size(16, 16)
fn shade(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < P.w && id.y < P.h) {
        let q = vec2<f32>(f32(id.x + P.x0), f32(id.y + P.y0));
        dst[id.y * P.w + id.x] = vec4<f32>(poly_cover(q, 0u, P.n), 0.0, 0.0, 0.0);
    }
}

fn tap(face: u32, x: i32, y: i32) -> vec4<f32> {
    if (x < 0 || y < 0 || x >= i32(P.tw) || y >= i32(P.th)) {
        return vec4<f32>(0.0);
    }
    return texture[(face * P.th + u32(y)) * P.tw + u32(x)];
}

@compute @workgroup_size(16, 16)
fn card(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let q = vec2<f32>(f32(id.x + P.x0), f32(id.y + P.y0));
    let i = (id.y + P.y0) * P.fw + id.x + P.x0;
    var layer = vec3<f32>(0.0);
    var cover = 0.0;
    for (var k = 0u; k < P.n; k = k + 1u) {
        let f = faces[k];
        var a = 0.0;
        if (f.kind == 2u) {
            a = poly_cover(q, f.points.x, f.points.y);
            layer = layer * (1.0 - a) + f.colour.xyz * a;
        } else {
            let v = vec3<f32>(q, 1.0);
            let z = dot(f.m2.xyz, v);
            let p = vec2<f32>(dot(f.m0.xyz, v), dot(f.m1.xyz, v)) / z;
            if (abs(p.x) < 1.0e6 && abs(p.y) < 1.0e6) {
                let o = floor(p);
                let t = p - o;
                let x = i32(o.x);
                let y = i32(o.y);
                let g = mix(mix(tap(f.kind, x, y), tap(f.kind, x + 1, y), t.x), mix(tap(f.kind, x, y + 1), tap(f.kind, x + 1, y + 1), t.x), t.y);
                a = g.w;
                layer = layer * (1.0 - a) + clamp(g.xyz * f.light.x + f.light.y * a, vec3<f32>(0.0), vec3<f32>(1.0));
            }
        }
        cover = cover + a * (1.0 - cover);
    }
    let d = dst[i];
    let under = d.xyz * (1.0 - P.dark * mask[id.y * P.w + id.x].x);
    dst[i] = vec4<f32>(clamp(under * (1.0 - P.opacity * cover) + P.opacity * layer, vec3<f32>(0.0), vec3<f32>(1.0)), d.w);
}
