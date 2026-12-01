// fuse (fx/fuse.rs; mkmmd.fuse: FuseFx.fuse_light, _fuse), from its masks as fx_lines.wgsl drew them (bytes: the cool
// line, the hot line, the white heat, then the embers' sparks, w x h each), every step numpy's float32 expression:
//   light: a = cool / 255, b = hot / 255 (times float32(1 / 255)); cover = min(a + b, 1), paint = a color + b core:
//          plane .xyz paint, .w cover (blurred whole for the glow);
//   lay:   the lit line over its glow (gc = 1 - exp(-bc gain), gp = blurred paint gc / max(bc, 1e-6)), the embers,
//          their sparks and the flares over that (each `over`, its blobs as mkmmd.fuse.blob), the heat (the white mask
//          and the blobs' white middles); then cover and paint taken by k = strength (times the mask's region), painted
//          over the picture, the heat burnt (mkmmd.lasers.burn) and screened over it.

struct Params {
    w: u32,
    h: u32,
    lights: u32,        // embers then flares in `lights`
    glow: u32,          // 1: `blurred` holds the light plane blurred
    mask: u32,          // 0 none, 1 the figure, 2 the ground
    pad0: u32,
    white: f32,         // float32(float32(1 / 255) * WHITE)
    gain: f32,          // the glow's saturation
    strength: f32,
    pad1: f32,
    pad2: f32,
    pad3: f32,
    color: vec4<f32>,
    core: vec4<f32>,
    mid: vec4<f32>,     // float32 0.5 core + 0.5
}

struct Light {
    kind: u32,          // 0 an ember, 1 a flare
    sparks: u32,        // an ember's sparks mask (0xffffffff: none)
    at: vec2<f32>,
    r2: vec4<f32>,      // an ember's blobs: cover, white middle, soft glow; a flare's: cover, soft glow
    k: vec4<f32>,       // their weights
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> masks: array<u32>;
@group(0) @binding(4) var<storage, read_write> plane: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> light_plane: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> blurred: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> lights: array<Light>;
@group(0) @binding(8) var<storage, read> region: array<vec4<f32>>;

const INV255: f32 = 0.003921568859368563;    // float32(1 / 255)
const BURN: f32 = 0.6;                        // mkmmd.lasers.BURN

fn here(id: vec3<u32>) -> i32 {
    if (id.x >= P.w || id.y >= P.h) {
        return -1;
    }
    return i32(id.y * P.w + id.x);
}

fn byte(m: u32, i: u32) -> f32 {
    return f32(masks[m * P.w * P.h + i]) * INV255;
}

@compute @workgroup_size(16, 16)
fn light(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = here(id);
    if (i < 0) {
        return;
    }
    let a = byte(0u, u32(i));
    let b = byte(1u, u32(i));
    let cover = min(a + b, 1.0);
    plane[i] = vec4<f32>(a * P.color.xyz + b * P.core.xyz, cover);
}

// mkmmd.fuse.blob's squared distance of pixel (x, y) from `at` (float32 arange - at, squared and summed).
fn d2_at(x: u32, y: u32, at: vec2<f32>) -> f32 {
    let dx = f32(x) - at.x;
    let dy = f32(y) - at.y;
    return dy * dy + dx * dx;
}

fn gauss(d2: f32, r2: f32) -> f32 {
    return exp(-d2 / r2);
}

fn soft(d2: f32, r2: f32) -> f32 {
    return 1.0 / (1.0 + d2 / r2);
}

// mkmmd.lasers.burn of one pixel's light: its brightest channel held to 1, its hue kept, what lies past turned white.
fn burn(lit: vec3<f32>) -> vec3<f32> {
    let k = max(max(max(lit.x, lit.y), lit.z), 1.0);
    let col = lit / k;
    return col + (1.0 - col) * clamp((k - 1.0) * BURN, 0.0, 1.0);
}

@compute @workgroup_size(16, 16)
fn lay(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = here(id);
    if (i < 0) {
        return;
    }
    let iu = u32(i);
    let core = P.core.xyz;
    let l = light_plane[i];
    var paint = l.xyz;
    var cover = l.w;
    var heat = vec3<f32>(f32(masks[2u * P.w * P.h + iu]) * P.white);
    if (P.glow == 1u) {
        let b = blurred[i];
        let gc = 1.0 - exp(-b.w * P.gain);
        let gp = b.xyz * (gc / max(b.w, 1e-6));
        let keep = 1.0 - cover;
        paint = paint + gp * keep;
        cover = cover + gc * keep;
    }
    for (var j = 0u; j < P.lights; j = j + 1u) {
        let li = lights[j];
        let d2 = d2_at(id.x, id.y, li.at);
        let b1 = gauss(d2, li.r2.x) * li.k.x;
        var keep = 1.0 - b1;
        paint = b1 * core + paint * keep;
        cover = b1 + cover * keep;
        if (li.kind == 0u) {
            heat = heat + gauss(d2, li.r2.y) * li.k.y * P.mid.xyz;
            heat = heat + soft(d2, li.r2.z) * li.k.z * core;
            if (li.sparks != 0xffffffffu) {
                let sp = byte(li.sparks, iu);
                keep = 1.0 - sp;
                paint = sp * core + paint * keep;
                cover = sp + cover * keep;
                heat = heat + sp * 0.4;
            }
        } else {
            heat = heat + soft(d2, li.r2.y) * li.k.y * core;
        }
    }
    var k = P.strength;
    if (P.mask == 1u) {
        k = region[i].x * k;
    } else if (P.mask == 2u) {
        k = (1.0 - region[i].x) * k;
    }
    let img = src[i];
    cover = cover * k;
    let out = img.xyz * (1.0 - cover) + paint * k;
    let h = clamp(burn(heat * k), vec3<f32>(0.0), vec3<f32>(1.0));
    let res = clamp(1.0 - (1.0 - clamp(out, vec3<f32>(0.0), vec3<f32>(1.0))) * (1.0 - h), vec3<f32>(0.0), vec3<f32>(1.0));
    dst[i] = vec4<f32>(res, img.w);
}
