// bokeh (haze.discs, HazeFx._bokeh): the lights' discs added up (each a soft disc with a brighter ring inside its
// edge), those behind the figure kept to the mask, times the strength, screened or added over the picture. A 16 x 16
// tile first finds the lights that reach it, in their order.
struct Params {
    w: u32,
    h: u32,
    mask: u32,          // 0 the whole picture, 1 the figure, 2 the ground: where the lights that are not in front show
    count: u32,
    screen: u32,
    s: f32,
    rim: f32,
    pad: f32,
}

struct Light {
    at: vec2<f32>,
    r_out: f32,         // where its edge ends
    edge: f32,
    ring: f32,          // the ring's radius and width
    ring_w: f32,
    level: f32,
    front: u32,
    colour: vec4<f32>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> lights: array<Light>;
@group(0) @binding(4) var<storage, read> reg: array<vec4<f32>>;

var<workgroup> near: array<u32, 400>;
var<workgroup> many: u32;

@compute @workgroup_size(16, 16)
fn bokeh(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>,
         @builtin(local_invocation_index) li: u32) {
    if (li == 0u) {
        let lo = vec2<f32>(wg.xy * 16u);
        var n = 0u;
        for (var k = 0u; k < min(P.count, 400u); k = k + 1u) {
            let c = lights[k].at;
            let d = c - clamp(c, lo, lo + 15.0);
            let r = lights[k].r_out + 1.0;
            if (dot(d, d) <= r * r) {
                near[n] = k;
                n = n + 1u;
            }
        }
        many = n;
    }
    workgroupBarrier();
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    var back = vec3<f32>(0.0);
    var front = vec3<f32>(0.0);
    for (var k = 0u; k < many; k = k + 1u) {
        let l = lights[near[k]];
        let v = vec2<f32>(id.xy) - l.at;
        let d = sqrt(v.x * v.x + v.y * v.y);
        let x = clamp((l.r_out - d) / l.edge, 0.0, 1.0);
        if (x <= 0.0) {
            continue;
        }
        let q = (d - l.ring) / l.ring_w;
        let a = l.level * (x * x * (3.0 - 2.0 * x)) * (1.0 + P.rim * exp(-q * q));
        if (l.front == 1u) {
            front = front + a * l.colour.xyz;
        } else {
            back = back + a * l.colour.xyz;
        }
    }
    if (P.mask == 1u) {
        back = back * reg[i].x;
    } else if (P.mask == 2u) {
        back = back * (1.0 - reg[i].x);
    }
    let lit = (back + front) * P.s;
    let img = src[i];
    var out = img.xyz + lit;
    if (P.screen == 1u) {
        out = 1.0 - (1.0 - img.xyz) * (1.0 - clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)));
    }
    dst[i] = vec4<f32>(clamp(out, vec3<f32>(0.0), vec3<f32>(1.0)), img.w);
}
