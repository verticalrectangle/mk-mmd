// iris (iris: draw, _lens, _fringe, _glint): the picture in the opening, its rim a lens.
struct Params {
    w: u32,
    h: u32,
    rim: u32,
    pad: u32,
    centre: vec2<f32>,
    r: f32,
    edge: f32,          // its width; under 0: none
    inner: f32,         // where the rim's glass begins
    scale: f32,
    fringe: f32,
    dark: f32,
    glint: f32,
    line: f32,          // the glints' radius, thickness and reach
    thick: f32,
    reach: f32,
    edge_colour: vec4<f32>,
    colour: vec4<f32>,
    light: vec4<f32>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> host: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> pic: array<vec4<f32>>;

fn linear(q: vec2<f32>) -> vec3<f32> {
    let f = floor(q);
    let t = q - f;
    let hi = vec2<i32>(i32(P.w) - 1, i32(P.h) - 1);
    let a = clamp(vec2<i32>(f), vec2<i32>(0), hi);
    let b = clamp(vec2<i32>(f) + 1, vec2<i32>(0), hi);
    let r0 = u32(a.y) * P.w;
    let r1 = u32(b.y) * P.w;
    return mix(mix(pic[r0 + u32(a.x)].xyz, pic[r0 + u32(b.x)].xyz, t.x),
               mix(pic[r1 + u32(a.x)].xyz, pic[r1 + u32(b.x)].xyz, t.x), t.y);
}

fn bump(x: f32) -> f32 {
    let b = clamp(1.0 - x * x, 0.0, 1.0);
    return b * b;
}

@compute @workgroup_size(16, 16)
fn iris(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let q = vec2<f32>(id.xy);
    let d = q - P.centre;
    let rho = length(d);
    let cov = clamp(P.r + 0.5 - rho, 0.0, 1.0);
    var out = host[i].xyz;
    if (P.edge >= 0.0) {
        out = out + (P.edge_colour.xyz - out) * clamp(P.r + P.edge + 0.5 - rho, 0.0, 1.0);
    }
    if (cov > 0.0) {
        var c = pic[i].xyz;
        if (P.rim == 1u && rho > P.inner) {
            let t = clamp((rho - P.inner) * P.scale, 0.0, 1.0);
            if (P.fringe > 0.0) {
                let s = d * (t * t * P.fringe / max(rho, 1.0e-3));
                c.x = linear(q - s).x;
                c.z = linear(q + s).z;
            }
            if (P.dark > 0.0) {
                c = c + (P.colour.xyz - c) * (t * t * (3.0 - 2.0 * t) * P.dark);
            }
        }
        if (P.rim == 1u && P.glint > 0.0 && P.reach > 0.0) {
            var mids = array<f32, 2>(135.0, -45.0);
            var spans = array<f32, 2>(72.0, 38.0);
            var shares = array<f32, 2>(1.0, 0.35);
            for (var k = 0; k < 2; k = k + 1) {
                let m = radians(mids[k]);
                let lo = cos(radians(spans[k] / 2.0));
                var taper = clamp((dot(d, vec2<f32>(cos(m), -sin(m))) / max(rho, 1.0e-3) - lo) / (1.0 - lo), 0.0, 1.0);
                taper = taper * taper;
                let off = rho - P.line;
                let half = min(max(P.thick / 2.0 * sqrt(taper), 0.6), P.reach);
                let g = min(P.glint * shares[k] * taper * (bump(off / half) + 0.25 * bump(off / P.reach)), 1.0);
                c = c + (P.light.xyz - c) * g;
            }
        }
        out = out * (1.0 - cov) + c * cov;
    }
    dst[i] = vec4<f32>(out, host[i].w);
}
