// tear (tear): the sheet as printed (`lay_out`: half a's picture, half b's, a's paper, b's paper), each half
// carried by its hinge and the bow of its torn edge (`carry`), and both laid over the new picture.
struct Params {
    w: u32,
    h: u32,
    n: u32,
    pad: u32,
    bounds: vec4<u32>,
    line: vec4<f32>,
    run: vec4<f32>,
    pivot: vec4<f32>,
    to: vec4<f32>,
    turn: vec4<f32>,
    half: vec4<f32>,
    lit: vec4<f32>,
    light: vec4<f32>,
    paper: vec4<f32>,
    ink: vec4<f32>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> sheet: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> rip: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> fibres: array<u32>;
@group(0) @binding(6) var<storage, read_write> aux: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> aux_a: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> half_b: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read> aux_b: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read> dark: array<vec4<f32>>;

fn at(id: vec3<u32>) -> i32 {
    if (id.x >= P.w || id.y >= P.h) {
        return -1;
    }
    return i32(id.y * P.w + id.x);
}

// the rip's (offset, fringe) at place l along it
fn rip_at(l: f32) -> vec2<f32> {
    let t = clamp((l - P.run.x) / P.run.y, 0.0, f32(P.n - 1u));
    let k = min(u32(t), P.n - 2u);
    return mix(rip[k].xy, rip[k + 1u].xy, t - f32(k));
}

// (along, across) the rip's line
fn to_line(q: vec2<f32>) -> vec2<f32> {
    let v = q - P.line.xy;
    return vec2<f32>(dot(v, P.line.zw), dot(v, vec2<f32>(-P.line.w, P.line.z)));
}

@compute @workgroup_size(16, 16)
fn lay_out(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    let lq = to_line(vec2<f32>(id.xy));
    let r = rip_at(lq.x);
    let pa = clamp(lq.y - r.x + 0.5, 0.0, 1.0);
    let pb = 1.0 - pa;
    let fa = clamp(lq.y - (r.x - max(r.y, 0.0)) + 0.5, 0.0, 1.0) * pb;
    let fb = clamp(r.x + max(-r.y, 0.0) - lq.y + 0.5, 0.0, 1.0) * pa;
    let n = P.w * P.h;
    dst[i] = vec4<f32>(pa, pb, max(fa, f32(fibres[u32(i)]) / 255.0 * pb), max(fb, f32(fibres[n + u32(i)]) / 255.0 * pa));
}

fn tap(x: i32, y: i32) -> array<vec4<f32>, 2> {
    if (x < 0 || y < 0 || x >= i32(P.w) || y >= i32(P.h)) {
        return array<vec4<f32>, 2>(vec4<f32>(0.0), vec4<f32>(0.0));
    }
    let i = u32(y) * P.w + u32(x);
    let s = sheet[i];
    let a = select(s.yw, s.xz, P.half.x > 0.0);
    return array<vec4<f32>, 2>(vec4<f32>(src[i].xyz * a.x, a.x), vec4<f32>(a.y));
}

@compute @workgroup_size(16, 16)
fn carry(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    dst[i] = vec4<f32>(0.0);
    aux[i] = vec4<f32>(0.0);
    if (id.x < P.bounds.x || id.y < P.bounds.y || id.x >= P.bounds.z || id.y >= P.bounds.w) {
        return;
    }
    let c = vec2<f32>(f32(P.w) - 1.0, f32(P.h) - 1.0) * 0.5;
    let q = vec2<f32>(id.xy) - c;
    let r_ = q - (P.to.xy - c);
    let u = P.pivot.zw;
    let v = vec2<f32>(-u.y, u.x);
    let c1 = P.turn.z * u + q * P.turn.w / P.lit.z;
    let det = c1.x * v.y - c1.y * v.x;
    let along = (r_.x * v.y - r_.y * v.x) / det;
    let across = (c1.x * r_.y - c1.y * r_.x) / det;
    let d = along * u + across * v;
    let p = P.pivot.xy + vec2<f32>(d.x * P.turn.x + d.y * P.turn.y, -d.x * P.turn.y + d.y * P.turn.x);
    // back through the opened rip and the bow of the edge
    let lq = to_line(p);
    let sign = P.half.x;
    let opened = P.half.w * pow(max(P.run.w - lq.x, 0.0) / P.run.z, 0.8);
    let j = rip_at(lq.x).x;
    let r2 = sign * (lq.y - j) - opened;
    let w = P.half.z;
    let b = P.half.y * clamp((P.run.w - lq.x) / (0.2 * P.run.z), 0.0, 1.0);
    var r = r2;
    if (r2 <= b) {
        r = r2 - b;
    } else if (r2 < w && b > 1.0e-3) {
        let a = max(b / (w * w), 1.0e-9);
        let bq = 1.0 - 2.0 * b / w;
        r = (-bq + sqrt(max(bq * bq - 4.0 * a * (b - r2), 0.0))) / (2.0 * a);
    }
    let e = vec2<f32>(-P.line.w, P.line.z);
    let m = p + (j + sign * r - lq.y) * e;
    let t = clamp(1.0 - max(r, 0.0) / w, 0.0, 1.0);
    let hb = 2.5 * b;
    let g = -(2.0 * hb / w * t) * sign * e;
    let lam = (P.light.z - dot(g, P.light.xy)) / sqrt(dot(g, g) + 1.0);
    let lit = (0.7 + 0.3 * clamp(lam / P.light.z, 0.0, 1.0)) * P.lit.x;
    let z = max(along * P.turn.w, 0.0) + hb * t * t;
    let f = floor(m);
    let s = m - f;
    let x = i32(f.x);
    let y = i32(f.y);
    let t00 = tap(x, y);
    let t10 = tap(x + 1, y);
    let t01 = tap(x, y + 1);
    let t11 = tap(x + 1, y + 1);
    let got = mix(mix(t00[0], t10[0], s.x), mix(t01[0], t11[0], s.x), s.y);
    let paper = mix(mix(t00[1].x, t10[1].x, s.x), mix(t01[1].x, t11[1].x, s.x), s.y);
    dst[i] = vec4<f32>(got.xyz * lit, got.w);
    aux[i] = vec4<f32>(paper, lit, z + P.lit.y, 0.0);
}

// what lies over the frame (.x) and its height (.y)
@compute @workgroup_size(16, 16)
fn cover(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    let a = sheet[i].w + aux_a[i].x;
    let b = half_b[i].w + aux_b[i].x;
    dst[i] = vec4<f32>(max(clamp(a, 0.0, 1.0), clamp(b, 0.0, 1.0)),
                       select(select(0.0, aux_a[i].z, a > 0.5), aux_b[i].z, b > 0.5), 0.0, 0.0);
}

@compute @workgroup_size(16, 16)
fn both(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        dst[i] = vec4<f32>(P.lit.w * (1.0 - (1.0 - clamp(sheet[i].x, 0.0, 1.0)) * (1.0 - P.lit.x * dst[i].x)), 0.0, 0.0, 0.0);
    }
}

@compute @workgroup_size(16, 16)
fn none(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        dst[i] = vec4<f32>(0.0);
    }
}

@compute @workgroup_size(16, 16)
fn lay(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    var c = src[i].xyz;
    c = c + (P.ink.xyz - c) * dark[i].x;
    c = c + (P.paper.xyz * aux_a[i].y - c) * clamp(aux_a[i].x, 0.0, 1.0);
    c = c + (P.paper.xyz * aux_b[i].y - c) * clamp(aux_b[i].x, 0.0, 1.0);
    c = c * (1.0 - clamp(sheet[i].w, 0.0, 1.0)) + sheet[i].xyz;
    c = c * (1.0 - clamp(half_b[i].w, 0.0, 1.0)) + half_b[i].xyz;
    dst[i] = vec4<f32>(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), src[i].w);
}
