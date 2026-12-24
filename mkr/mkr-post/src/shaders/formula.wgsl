// What a recipe's formula may call besides its planes.
fn unit3(c: vec3<f32>) -> vec3<f32> {
    return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn luma_of(c: vec3<f32>) -> f32 {
    return clamp(dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
}

// Hue 0..360, saturation, value, and back, as OpenCV's float pictures have them.
fn to_hsv(c: vec3<f32>) -> vec3<f32> {
    let v = max(c.x, max(c.y, c.z));
    let d = v - min(c.x, min(c.y, c.z));
    let k = 60.0 / (d + 1.1920929e-7);
    var h = (c.x - c.y) * k + 240.0;
    if (v == c.x) { h = (c.y - c.z) * k; } else if (v == c.y) { h = (c.z - c.x) * k + 120.0; }
    return vec3<f32>(select(h, h + 360.0, h < 0.0), d / (abs(v) + 1.1920929e-7), v);
}

fn from_hsv(c: vec3<f32>) -> vec3<f32> {
    let h = c.x / 60.0;
    let f = fract(h);
    let a = c.z * (1.0 - c.y);
    let b = c.z * (1.0 - c.y * f);
    let e = c.z * (1.0 - c.y * (1.0 - f));
    switch (i32(floor(h)) % 6) {
        case 0: { return vec3<f32>(c.z, e, a); }
        case 1: { return vec3<f32>(b, c.z, a); }
        case 2: { return vec3<f32>(a, c.z, e); }
        case 3: { return vec3<f32>(a, b, c.z); }
        case 4: { return vec3<f32>(e, a, c.z); }
        default: { return vec3<f32>(c.z, a, b); }
    }
}

// A place past the edge of `n` pixels seen in a mirror there (the edge's own pixel once).
fn mirrored(q: vec2<i32>, n: vec2<i32>) -> vec2<i32> {
    let p = 2 * max(n - 1, vec2<i32>(1));
    let a = ((q % p) + p) % p;
    return min(min(a, p - a), n - 1);
}

// Rings round a point: `rho` px out, angles in radians or degrees, coverages antialiased over a pixel.
fn wrapped(a: f32) -> f32 {
    return a - 6.283185307 * floor((a + 3.141592654) / 6.283185307);
}

fn bell(x: f32) -> f32 {
    return exp(-x * x);
}

fn within(rho: f32, edge: f32) -> f32 {
    return clamp(edge + 0.5 - rho, 0.0, 1.0);
}

fn between(rho: f32, lo: f32, hi: f32) -> f32 {
    return clamp(min(rho - lo, hi - rho) + 0.5, 0.0, 1.0);
}

// Between `lo` and `hi` degrees round.
fn arc_of(deg: f32, lo: f32, hi: f32, rho: f32) -> f32 {
    let x = deg - lo - 360.0 * floor((deg - lo) / 360.0);
    let span = hi - lo;
    let d = select(-min(x - span, 360.0 - x), min(x, span - x), x <= span);
    return clamp(radians(d) * rho + 0.5, 0.0, 1.0);
}

// A rectangle `n` large with corners `r` round, `inset` px in from its edges, at the pixel `p` of it.
fn rounded(p: vec2<i32>, n: vec2<f32>, r: f32, inset: f32) -> f32 {
    let half = n * 0.5 - inset;
    let k = max(min(r - inset, min(half.x, half.y)), 0.0);
    let q = abs(vec2<f32>(p) + 0.5 - n * 0.5) - (half - k);
    return clamp(0.5 - (length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - k), 0.0, 1.0);
}

fn cubic_weights(x: f32) -> vec4<f32> {
    let a = -0.75;
    let c0 = ((a * (x + 1.0) - 5.0 * a) * (x + 1.0) + 8.0 * a) * (x + 1.0) - 4.0 * a;
    let c1 = ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    let y = 1.0 - x;
    let c2 = ((a + 2.0) * y - (a + 3.0)) * y * y + 1.0;
    return vec4<f32>(c0, c1, c2, 1.0 - c0 - c1 - c2);
}

// A colour toward white (k over 0) or black.
fn shaded(c: vec3<f32>, k: f32) -> vec3<f32> {
    return select(c * (1.0 + k), c + (1.0 - c) * k, k >= 0.0);
}

// A colour (not multiplied) laid on a premultiplied pixel.
fn over(d: vec4<f32>, c: vec3<f32>, a: f32) -> vec4<f32> {
    let k = clamp(a, 0.0, 1.0);
    return vec4<f32>(d.rgb * (1.0 - k) + c * k, d.w * (1.0 - k) + k);
}
