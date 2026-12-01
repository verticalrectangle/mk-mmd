// needs exact.wgsl
// star (mkmmd.star.star_light; StarFx._star): a star at (cx, cy) worked out over the box x0..x1, y0..y1 (its light 0
// outside it): its four rays in SR.RAYS order (ray_light: each colour plane a Gaussian across the ray as wide as the
// plane's width, tapering toward its tip and fading along it), summed, times the colour, plus the white-hot core and
// the glow faded to nothing at the box's reach, times the light and the mask; then burn(img + lit) (mkmmd.lasers.burn)
// and the clip over the whole picture, as numpy does them. float32 in numpy's order (exact.wgsl: a product numpy
// rounds before a sum is rounded so here, divisions are correctly rounded); exp and pow are the GPU's.

struct Params {
    w: u32,
    h: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    mask: u32,          // 0 none, 1 the figure, 2 the ground
    zero: u32,          // 0, unknown to the compiler: keeps a product from fusing into a sum
    core: u32,          // 1: a core (radius squared c2)
    glow: u32,          // 1: a glow (the box's reach, the glow's and its halo's radii squared: r2, g2, h2)
    pad0: u32,
    pad1: u32,
    cx: f32,            // the centre (px)
    cy: f32,
    light: f32,         // the light times the strength
    c2: f32,
    r2: f32,
    g2: f32,
    h2: f32,
    pad2: f32,
    k: vec4<f32>,       // CORE_HOT, HALO, TAPER (mkmmd.star) and BURN (mkmmd.lasers)
    wide: vec4<f32>,    // each colour plane's width at the core (px)
    color: vec4<f32>,
    hot: vec4<f32>,     // 0.5 + 0.5 x colour: the core's
    d: array<vec4<f32>, 4>,     // each ray's direction (x, y; y down)
    len: array<vec4<f32>, 4>,   // each ray's colour planes' lengths (px)
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> fig: array<u32>;
@group(0) @binding(6) var<storage, read> lut: array<f32>;

// Ray k's light at the offset (X, Y) from the centre (ray_light): nothing behind the centre or past a plane's length.
fn ray(k: u32, X: f32, Y: f32) -> vec3<f32> {
    let d = P.d[k];
    let along = exact(X * d.x) + exact(Y * d.y);
    let across = abs(exact(X * -d.y) + exact(Y * d.x));
    var out = vec3<f32>(0.0);
    if (!(along > 0.0)) {
        return out;
    }
    for (var c = 0u; c < 3u; c = c + 1u) {
        let L = P.len[k][c];
        if (along < L) {
            let u = min(div_rn(along, L), 1.0);
            let wide = P.wide[c] * (1.0 - exact(P.k.z * u));
            let fall = div_rn(pow(1.0 - u, 1.6), 1.0 + 2.0 * u);
            let q = div_rn(across, wide);
            out[c] = exact(fall * exp(-0.5 * (q * q)));
        }
    }
    return out;
}

// The star's light at pixel (x, y) of its box (star_light).
fn star_light(x: u32, y: u32) -> vec3<f32> {
    let X = f32(x) - P.cx;
    let Y = f32(y) - P.cy;
    var box = vec3<f32>(0.0);
    for (var k = 0u; k < 4u; k = k + 1u) {
        box = box + ray(k, X, Y);
    }
    let d2 = exact(X * X) + exact(Y * Y);
    box = exact3(box * P.color.xyz);
    if (P.core != 0u) {
        box = box + exact3((P.k.x * exp(-div_rn(d2, P.c2))) * P.hot.xyz);
    }
    if (P.glow != 0u) {
        let f = clamp(1.0 - div_rn(d2, P.r2), 0.0, 1.0);
        let g = (exp(-div_rn(d2, P.g2)) + div_rn(P.k.y, 1.0 + div_rn(d2, P.h2))) * (f * f);
        box = box + exact3((0.55 * g) * P.color.xyz);
    }
    return box * P.light;
}

// mkmmd.lasers.burn of one pixel: its brightest channel held to 1 with its hue kept, what it had past that turning it
// white (a pixel at 1 or under is as it was, as numpy's whole-picture test leaves it).
fn burn(v: vec3<f32>) -> vec3<f32> {
    let mx = max(max(v.x, v.y), v.z);
    if (!(mx > 1.0)) {
        return v;
    }
    let col = vec3<f32>(div_signed(v.x, mx), div_signed(v.y, mx), div_signed(v.z, mx));
    let t = clamp((mx - 1.0) * P.k.w, 0.0, 1.0);
    return col + exact3((1.0 - col) * t);
}

@compute @workgroup_size(16, 16)
fn star(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let img = src[i];
    var v = img.xyz;
    if (id.x >= P.x0 && id.x < P.x1 && id.y >= P.y0 && id.y < P.y1) {
        var lit = star_light(id.x, id.y);
        if (P.mask != 0u) {
            let m = lut[fig[i] & 255u];
            lit = lit * select(m, 1.0 - m, P.mask == 2u);
        }
        v = v + exact3(lit);
    }
    dst[i] = vec4<f32>(clamp(burn(v), vec3<f32>(0.0), vec3<f32>(1.0)), img.w);
}
