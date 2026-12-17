// tube (fx/tube.rs; mkmmd.gpufx.tube): a picture on a screen in the scene as a picture tube at close range, and its
// light. On the glass (`screen`, its layer's coverage) a faint dark line under each of P.rows picture rows counted from
// P.top to P.bottom (fading out where a row is under two px); round the glass a soft glow of its own colours (a golden
// spiral of taps over P.spread px, weighted by a Gaussian), laid in screen blend where the glass is not; with P.haslit
// what `lit` covers is tinted toward P.color, at most P.level of the way, falling off with the distance from the light's
// place (P.cx, P.cy) over P.reach px and with the pixel's own darkness (a dark is never lifted).

struct Params {
    w: u32,
    h: u32,
    rows: u32,
    haslit: u32,
    lines: f32,
    glow: f32,
    spread: f32,
    mixv: f32,
    top: f32,
    bottom: f32,
    cx: f32,
    cy: f32,
    level: f32,
    reach: f32,
    pad0: f32,
    pad1: f32,
    color: vec4<f32>,
}

const TAPS: u32 = 64u;
const GOLDEN: f32 = 2.39996323;

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> screen: array<u32>;
@group(0) @binding(4) var<storage, read> lut: array<f32>;
@group(0) @binding(5) var<storage, read> lit: array<u32>;

fn glass(i: u32) -> f32 {
    return lut[screen[i] & 255u];
}

@compute @workgroup_size(16, 16)
fn lay(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let img = src[i];
    var c = img.xyz;
    let sc = glass(i);
    let x = f32(id.x) + 0.5;
    let y = f32(id.y) + 0.5;
    if (sc > 0.0 && P.lines > 0.0) {                      // a faint line under each picture row
        let pitch = (P.bottom - P.top) / f32(P.rows);
        let f = fract((y - P.top) / pitch);
        let d = clamp((f - 0.65) / 0.35, 0.0, 1.0);
        let fade = clamp(pitch - 1.0, 0.0, 1.0);
        c = c * (1.0 - P.lines * d * fade * sc);
    }
    if (P.glow > 0.0 && P.spread >= 1.0 && sc < 1.0) {   // the glass's own colours spilling round it
        var acc = vec3<f32>(0.0);
        var wsum = 0.0;
        for (var k = 0u; k < TAPS; k = k + 1u) {
            let u = (f32(k) + 0.5) / f32(TAPS);
            let rad = P.spread * sqrt(u);
            let a = f32(k) * GOLDEN;
            let sx = i32(round(x - 0.5 + rad * cos(a)));
            let sy = i32(round(y - 0.5 + rad * sin(a)));
            let wt = exp(-2.0 * u);
            wsum = wsum + wt;
            if (sx < 0 || sy < 0 || sx >= i32(P.w) || sy >= i32(P.h)) {
                continue;
            }
            let j = u32(sy) * P.w + u32(sx);
            acc = acc + src[j].xyz * glass(j) * wt;
        }
        let g = clamp(P.glow * acc / wsum, vec3<f32>(0.0), vec3<f32>(1.0)) * (1.0 - sc);
        c = vec3<f32>(1.0) - (vec3<f32>(1.0) - c) * (vec3<f32>(1.0) - g);
    }
    if (P.haslit == 1u) {                                  // the screen's light on what it lights
        let lc = lut[lit[i] & 255u];
        if (lc > 0.0) {
            let dx = (x - P.cx) / P.reach;
            let dy = (y - P.cy) / P.reach;
            let a = clamp(P.level * exp(-(dx * dx + dy * dy)) * lc, 0.0, 1.0) * smoothstep(0.12, 0.55, luma(c));
            c = mix(c, P.color.xyz, a);
        }
    }
    dst[i] = vec4<f32>(mix(img.xyz, c, P.mixv), img.w);
}
