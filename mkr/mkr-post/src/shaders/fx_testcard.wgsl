// testcard (eralook: card_ground, testcard): the card's ruled ground and flat parts, then the picture in its circle.
struct Params {
    w: u32,
    h: u32,
    n: u32,
    pad: u32,
    period: f32,
    half: f32,
    rim: f32,
    r: f32,
    centre: vec4<f32>,
    ground: vec4<f32>,
    line: vec4<f32>,
    black: vec4<f32>,
}

struct Part {
    area: vec4<f32>,
    colour: vec4<f32>,
    other: vec4<f32>,
    stripe: vec4<f32>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> scene: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> card_: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> parts: array<Part>;

fn rule(x: f32, n: u32) -> f32 {
    let v = x + 0.5 - f32(n) / 2.0 + P.period / 2.0;
    let d = abs(v - P.period * floor(v / P.period) - P.period / 2.0);
    return clamp(P.half - d + 0.5, 0.0, 1.0);
}

@compute @workgroup_size(16, 16)
fn card(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let q = vec2<f32>(id.xy);
    var c = mix(P.ground.xyz, P.line.xyz, max(rule(q.x, P.w), rule(q.y, P.h)));
    for (var k = 0u; k < P.n; k = k + 1u) {
        let b = parts[k];
        let o = clamp(min(q + 1.0, b.area.zw) - max(q, b.area.xy), vec2<f32>(0.0), vec2<f32>(1.0));
        let a = o.x * o.y;
        if (a <= 0.0) {
            continue;
        }
        var ink = b.colour.xyz;
        if (b.stripe.w == 1.0) {
            ink = mix(ink, b.other.xyz, clamp(0.5 + 0.5 * sin(dot(q + 0.5, b.stripe.xy)) * b.stripe.z, 0.0, 1.0));
        }
        c = c * (1.0 - a) + ink * a;
    }
    dst[id.y * P.w + id.x] = vec4<f32>(c, 1.0);
}

@compute @workgroup_size(16, 16)
fn open(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let d = length(vec2<f32>(id.xy) + 0.5 - P.centre.xy);
    let inside = clamp(P.r - d + 0.5, 0.0, 1.0);
    var c = card_[i].xyz * (1.0 - inside) + scene[i].xyz * inside;
    let h = 0.5 * P.rim;
    c = mix(c, P.black.xyz, clamp(h + 1.0 - abs(d - (P.r + h + 0.6)) + 0.5, 0.0, 1.0));
    c = mix(c, P.line.xyz, clamp(h - abs(d - (P.r + h)) + 0.5, 0.0, 1.0));
    dst[i] = vec4<f32>(c, scene[i].w);
}
