// ruled (fx/ruled.rs; mkmmd.gpufx.ruled): a drawing's paper as a ruled notebook page, under the picture: each pixel
// multiplied by the page over the look's paper colour (the paper becomes the page, a pencil line stays a pencil line),
// then by the faint rules every `spacing` px from `top` down and the margin line at `left`, each a little uneven in its
// ink along its length; fixed to the frame.

struct Params {
    w: u32,
    h: u32,
    seed: u32,
    pad0: u32,
    spacing: f32,
    top: f32,
    left: f32,
    width: f32,
    mixv: f32,
    pad1: f32,
    pad2: f32,
    pad3: f32,
    paper: vec4<f32>,
    color: vec4<f32>,
    rule: vec4<f32>,
    margin: vec4<f32>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;

fn hash1(x: u32, s: u32) -> f32 {
    var h = x * 374761393u + s * 2246822519u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return f32(h & 0xffffffu) / 16777216.0;
}

// a smooth noise along a line, over cells of `cell` px
fn along(t: f32, cell: f32, s: u32) -> f32 {
    let f = t / cell;
    let i = u32(max(floor(f), 0.0));
    let u = f - floor(f);
    return mix(hash1(i, s), hash1(i + 1u, s), u * u * (3.0 - 2.0 * u));
}

@compute @workgroup_size(16, 16)
fn lay(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let img = src[i];
    let x = f32(id.x) + 0.5;
    let y = f32(id.y) + 0.5;
    var c = clamp(img.xyz * P.color.xyz / max(P.paper.xyz, vec3<f32>(1.0e-3)), vec3<f32>(0.0), vec3<f32>(1.0));
    let half = 0.5 * P.width;
    if (y >= P.top - half) {
        let n = max(round((y - P.top) / P.spacing), 0.0);
        let d = abs(y - (P.top + n * P.spacing));
        let a = clamp(half - d + 0.5, 0.0, 1.0) * (0.7 + 0.3 * along(x, 37.0, P.seed + u32(n) * 131u));
        c = c * mix(vec3<f32>(1.0), P.rule.xyz / max(P.color.xyz, vec3<f32>(1.0e-3)), a);
    }
    let dm = abs(x - P.left);
    let am = clamp(half - dm + 0.5, 0.0, 1.0) * (0.8 + 0.2 * along(y, 53.0, P.seed + 977u));
    c = c * mix(vec3<f32>(1.0), P.margin.xyz / max(P.color.xyz, vec3<f32>(1.0e-3)), am);
    dst[i] = vec4<f32>(mix(img.xyz, clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), P.mixv), img.w);
}
