// The cut's own pictures (fx/cut.rs; cutfx.CutFx, glitch): `src` the picture that reaches the op,
// `plate` the other one. A pixel's place is its whole number (its middle), as the reference's grids have it.
struct Params {
    w: u32,
    h: u32,
    n: u32,
    flag: u32,
    sw: u32,
    sh: u32,
    m: i32,
    k: i32,
    a: vec4<f32>,
    b: vec4<f32>,
    colour: vec4<f32>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> plate: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> rows: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> bits: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read> jumps: array<i32>;

fn at(id: vec3<u32>) -> i32 {
    if (id.x >= P.w || id.y >= P.h) {
        return -1;
    }
    return i32(id.y * P.w + id.x);
}

fn paint(base: vec3<f32>, over: vec3<f32>, a: f32) -> vec3<f32> {
    return base + (over - base) * clamp(a, 0.0, 1.0);
}

// ---------------------------------------------------------------- split
// rows: a panel (start, end, its picture's first pixel, 1 the inner picture's), a divider (start, end, 0, 2)
@compute @workgroup_size(16, 16)
fn split(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    let along = select(id.y, id.x, P.flag == 1u);
    let e = f32(along);
    var c = vec3<f32>(0.0);
    for (var k = 0u; k < P.n; k = k + 1u) {
        let r = rows[k];
        let cov = clamp(min(e + 1.0, r.y) - max(e, r.x), 0.0, 1.0);
        if (cov <= 0.0) {
            continue;
        }
        if (r.w == 2.0) {
            c = paint(c, P.colour.xyz, cov);
            continue;
        }
        let inner = r.w == 1.0;
        let size = select(vec2<u32>(P.w, P.h), vec2<u32>(P.sw, P.sh), inner);
        var q = vec2<i32>(id.xy);
        if (P.flag == 1u) {
            q.x = clamp(q.x - i32(r.z), 0, i32(size.x) - 1);
        } else {
            q.y = clamp(q.y - i32(r.z), 0, i32(size.y) - 1);
        }
        let j = u32(q.y) * size.x + u32(q.x);
        c = c + select(src[select(0u, j, !inner)].xyz, plate[select(0u, j, inner)].xyz, inner) * cov;
    }
    dst[i] = vec4<f32>(c, src[i].w);
}

// ---------------------------------------------------------------- slash
// rows: from 1, a band (middle, half width) and its colour
@compute @workgroup_size(16, 16)
fn slash(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    let q = vec2<f32>(id.xy) - vec2<f32>(f32(P.w) - 1.0, f32(P.h) - 1.0) * 0.5;
    let s = dot(q, P.a.xy);
    var c = paint(src[i].xyz, plate[i].xyz, 0.5 - (s - P.a.z));
    for (var k = 0u; k < P.n; k = k + 1u) {
        let r = rows[1u + 2u * k];
        c = paint(c, rows[2u + 2u * k].xyz, 0.5 - (abs(s - r.x) - r.y));
    }
    dst[i] = vec4<f32>(c, src[i].w);
}

// ---------------------------------------------------------------- whip
// whip_sum: along each line of the two pictures end to end (P.n px each), the sum of all before each pixel
@compute @workgroup_size(64)
fn whip_sum(@builtin(global_invocation_id) id: vec3<u32>) {
    let lines = select(P.w, P.h, P.flag == 1u);
    if (id.x >= lines) {
        return;
    }
    let across = P.flag == 1u;
    let step = select(P.w, 1u, across);
    let first = select(id.x, id.x * P.w, across);
    let row = id.x * (2u * P.n + 1u);
    var s = vec4<f32>(0.0);
    for (var k = 0u; k < 2u * P.n; k = k + 1u) {
        dst[row + k] = s;
        if (k < P.n) {
            s = s + src[first + k * step];
        } else {
            s = s + plate[first + (k - P.n) * step];
        }
    }
    dst[row + 2u * P.n] = s;
}

// the sum of the strip's pixels before `j`, its end pixels repeated past it
fn strip_sum(row: u32, j: i32) -> vec3<f32> {
    let n = 2 * i32(P.n);
    if (j < 0) {
        return f32(j) * src[row + 1u].xyz;
    }
    if (j > n) {
        let last = src[row + u32(n)].xyz;
        return last + f32(j - n) * (last - src[row + u32(n) - 1u].xyz);
    }
    return src[row + u32(j)].xyz;
}

@compute @workgroup_size(16, 16)
fn whip(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    let across = P.flag == 1u;
    let row = select(id.x, id.y, across) * (2u * P.n + 1u);
    let j = i32(select(id.y, id.x, across)) + i32(P.a.x) - P.k / 2;
    let k = 1.0 / f32(P.k);
    let c0 = (strip_sum(row, j + P.k) - strip_sum(row, j)) * k;
    let c1 = (strip_sum(row, j + 1 + P.k) - strip_sum(row, j + 1)) * k;
    dst[i] = vec4<f32>(c0 + (c1 - c0) * P.a.y, 1.0);
}

// ---------------------------------------------------------------- slice
fn src_linear(q: vec2<f32>) -> vec3<f32> {
    let f = floor(q);
    let t = q - f;
    let hi = vec2<i32>(i32(P.w) - 1, i32(P.h) - 1);
    let a = clamp(vec2<i32>(f), vec2<i32>(0), hi);
    let b = clamp(vec2<i32>(f) + 1, vec2<i32>(0), hi);
    let r0 = u32(a.y) * P.w;
    let r1 = u32(b.y) * P.w;
    let top = mix(src[r0 + u32(a.x)].xyz, src[r0 + u32(b.x)].xyz, t.x);
    let low = mix(src[r1 + u32(a.x)].xyz, src[r1 + u32(b.x)].xyz, t.x);
    return mix(top, low, t.y);
}

@compute @workgroup_size(16, 16)
fn slice(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    let q = vec2<f32>(id.xy);
    let s = dot(q - P.a.xy, P.a.zw);
    var out = plate[i].xyz;
    for (var k = 0; k < 2; k = k + 1) {
        let sign = select(-1.0, 1.0, k == 0);
        let gone = select(P.b.y, P.b.x, k == 0);
        let from_ = q - sign * gone * P.a.zw;
        let inside = sign * s - gone;
        let room = min(min(from_.x + 0.5, f32(P.w) - 0.5 - from_.x), min(from_.y + 0.5, f32(P.h) - 0.5 - from_.y));
        var half = src_linear(from_);
        if (P.b.z > 0.0) {
            half = paint(half, P.colour.xyz, P.b.z + 0.5 - inside);
        }
        out = paint(out, half, clamp(inside + 0.5, 0.0, 1.0) * clamp(room + 0.5, 0.0, 1.0));
    }
    dst[i] = vec4<f32>(out, src[i].w);
}

// crop: the part of a wider plane (P.sw px a row) from (P.m, P.k)
@compute @workgroup_size(16, 16)
fn crop(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        dst[i] = src[(id.y + u32(P.k)) * P.sw + id.x + u32(P.m)];
    }
}

// ---------------------------------------------------------------- glitch
fn figure_cover(i: u32) -> f32 {
    let d = abs(src[i].xyz - plate[i].xyz);
    return clamp((max(d.x, max(d.y, d.z)) - 0.03) / 0.09, 0.0, 1.0);
}

// a bit a pixel over half covered (P.n words a row), and after them whether anything is covered at all
@compute @workgroup_size(8, 8)
fn glitch_bits(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.n || id.y >= P.h) {
        return;
    }
    var word = 0u;
    var any_ = false;
    for (var b = 0u; b < 32u; b = b + 1u) {
        let x = id.x * 32u + b;
        if (x >= P.w) {
            break;
        }
        let c = figure_cover(id.y * P.w + x);
        any_ = any_ || c > 0.0;
        word = word | (select(0u, 1u, c > 0.5) << b);
    }
    atomicStore(&bits[id.y * P.n + id.x], word);
    if (any_) {
        atomicOr(&bits[P.n * P.h], 1u);
    }
}

// the coverage at (x, y) once its row has jumped (and where it came from in .y)
fn jumped(x: i32, y: u32) -> vec2<f32> {
    let dx = jumps[y];
    let q = x - dx;
    if (dx == 2147483647 || x < 0 || x >= i32(P.w) || q < 0 || q >= i32(P.w)) {
        return vec2<f32>(0.0, -1.0);
    }
    return vec2<f32>(figure_cover(y * P.w + u32(q)), f32(q));
}

@compute @workgroup_size(16, 16)
fn glitch(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    let x = i32(id.x);
    let c = jumped(x, id.y);
    var fig = vec3<f32>(0.0);
    if (c.y >= 0.0) {
        fig = src[id.y * P.w + u32(c.y)].xyz * c.x;
    }
    let q = vec2<f32>(id.xy);
    for (var k = 0u; k < P.n; k = k + 1u) {
        let b = rows[2u * k];
        if (q.x >= b.x && q.y >= b.y && q.x < b.z && q.y < b.w) {
            fig = rows[2u * k + 1u].xyz * c.x;
        }
    }
    var out = plate[i].xyz;
    let g0 = jumped(x + P.m, id.y).x * 0.85;
    out = out * (1.0 - g0) + P.a.xyz * g0;
    let g1 = jumped(x - P.m, id.y).x * 0.85;
    out = out * (1.0 - g1) + P.b.xyz * g1;
    dst[i] = vec4<f32>(out * (1.0 - c.x) + fig, src[i].w);
}

// ---------------------------------------------------------------- thought
// rows: the dots (x, y, radius), the cloud's ellipse (half axes), its lumps (x, y, radius)
@compute @workgroup_size(16, 16)
fn thought(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    let q = vec2<f32>(id.xy);
    var c = src[i].xyz;
    for (var k = 0u; k < P.n; k = k + 1u) {
        c = paint(c, P.colour.xyz, 0.5 - (length(q - rows[k].xy) - rows[k].z));
    }
    if (P.flag == 1u) {
        let v = q - P.a.xy;
        let p = vec2<f32>(P.b.x * v.x + P.b.y * v.y, -P.b.y * v.x + P.b.x * v.y) / P.a.z;
        let e = rows[P.n].xy;
        let k0 = length(p / e);
        let k1 = length(p / (e * e));
        var d = select(-min(e.x, e.y), k0 * (k0 - 1.0) / max(k1, 1.0e-9), k1 > 1.0e-9);
        for (var k = 1u; k <= u32(P.m); k = k + 1u) {
            let l = rows[P.n + k];
            d = min(d, length(p - l.xy) - l.z);
        }
        d = d * P.a.z;
        c = paint(c, P.colour.xyz, P.a.w + 0.5 - d);
        c = paint(c, plate[i].xyz, 0.5 - d);
    }
    dst[i] = vec4<f32>(c, src[i].w);
}

// ---------------------------------------------------------------- grown
// field: distances to a shape's edge, in its layer's px (colour.w a frame px), of the part `n`, `m` on, `sw` x `sh`
@group(0) @binding(7) var<storage, read> field: array<f32>;

fn far(q: vec2<i32>) -> f32 {
    let c = clamp(q - vec2<i32>(i32(P.n), P.m), vec2<i32>(0), vec2<i32>(i32(P.sw), i32(P.sh)) - 1);
    return field[u32(c.y) * P.sw + u32(c.x)];
}

fn cubic(f: f32) -> vec4<f32> {
    let f2 = f * f;
    let f3 = f2 * f;
    return 0.5 * vec4<f32>(-f3 + 2.0 * f2 - f, 3.0 * f3 - 5.0 * f2 + 2.0, -3.0 * f3 + 4.0 * f2 + f, f3 - f2);
}

@compute @workgroup_size(16, 16)
fn grown(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    let v = vec2<f32>(id.xy) - P.a.xy;
    let k = P.colour.w;
    let q = (P.a.xy + vec2<f32>(P.b.x * v.x + P.b.y * v.y, -P.b.y * v.x + P.b.x * v.y) / P.a.z + 0.5) * k - 0.5;
    let o = vec2<i32>(floor(q));
    let t = q - floor(q);
    var d = mix(mix(far(o), far(o + vec2<i32>(1, 0)), t.x), mix(far(o + vec2<i32>(0, 1)), far(o + 1), t.x), t.y);
    if (abs(d) < 3.0) {
        let wx = cubic(t.x);
        let wy = cubic(t.y);
        d = 0.0;
        for (var y = 0; y < 4; y += 1) {
            for (var x = 0; x < 4; x += 1) {
                d += wy[y] * wx[x] * far(o + vec2<i32>(x - 1, y - 1));
            }
        }
    }
    d = d / k * P.a.z;
    var c = src[i].xyz;
    if (P.flag == 1u) {
        c = paint(c, P.colour.xyz, P.a.w + 0.5 - d);
    }
    dst[i] = vec4<f32>(paint(c, plate[i].xyz, 0.5 - d), 1.0);
}
