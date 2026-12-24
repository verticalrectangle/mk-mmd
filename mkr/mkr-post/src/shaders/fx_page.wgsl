// page (pageturn): the sheet flat before the line, rolled round a cylinder of radius P.r past it. A pixel past the
// line sees the sheet twice: its lower side still going up the roll (the picture) and its upper side come over (the
// paper's back); the page under it shows beyond the roll.
struct Params {
    w: u32,
    h: u32,
    print: u32,         // `turned`: 1 a layer (straight colours and an alpha), 2 a coverage
    pad1: u32,
    n: vec2<f32>,
    c: f32,
    r: f32,
    light: vec4<f32>,
    half: vec4<f32>,
    back: vec4<f32>,
    through: f32,
    shadow: f32,
    pad2: f32,
    pad3: f32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> sheet: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> under: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> dark: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> grain: array<vec4<f32>>;

const PI = 3.14159265358979;

struct Fold {
    d: f32,
    s: f32,             // the sine and cosine of the roll there
    c: f32,
    lo: vec2<f32>,      // where on the sheet each of its sides is
    up: vec2<f32>,
    cov_lo: f32,
    cov_up: f32,
}

fn on_page(q: vec2<f32>, stretch: f32) -> f32 {
    let inside = min(min(q.x + 0.5, f32(P.w) - 0.5 - q.x), min(q.y + 0.5, f32(P.h) - 0.5 - q.y));
    return clamp(inside / stretch + 0.5, 0.0, 1.0);
}

fn fold(q: vec2<f32>) -> Fold {
    var f: Fold;
    let xp = q.x * P.n.x + q.y * P.n.y;
    let yp = q.y * P.n.x - q.x * P.n.y;
    f.d = xp - P.c;
    let lifted = f.d > 0.0;
    let th = asin(clamp(f.d / P.r, 0.0, 1.0));
    f.s = clamp(f.d / P.r, 0.0, 1.0);
    f.c = sqrt(max(1.0 - f.s * f.s, 0.0));
    let lo = select(xp, P.c + P.r * th, lifted);
    let up = select(2.0 * P.c + PI * P.r - xp, P.c + P.r * (PI - th), lifted);
    let stretch = select(1.0, 1.0 / max(f.c, 0.05), lifted);
    let far = clamp(P.r + 0.5 - f.d, 0.0, 1.0);
    f.lo = vec2<f32>(lo * P.n.x - yp * P.n.y, lo * P.n.y + yp * P.n.x);
    f.up = vec2<f32>(up * P.n.x - yp * P.n.y, up * P.n.y + yp * P.n.x);
    f.cov_lo = select(1.0, on_page(f.lo, stretch) * far, lifted);
    f.cov_up = on_page(f.up, stretch) * far;
    return f;
}

@compute @workgroup_size(16, 16)
fn caster(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let f = fold(vec2<f32>(id.xy));
    dst[id.y * P.w + id.x] = vec4<f32>(max(f.cov_up, select(0.0, f.cov_lo, f.d > 0.0)), 0.0, 0.0, 0.0);
}

struct Taps {
    i: vec4<u32>,
    t: vec2<f32>,
}

fn taps(q: vec2<f32>) -> Taps {
    let f = floor(q);
    let hi = vec2<i32>(i32(P.w) - 1, i32(P.h) - 1);
    let a = clamp(vec2<i32>(f), vec2<i32>(0), hi);
    let b = clamp(vec2<i32>(f) + 1, vec2<i32>(0), hi);
    let r0 = u32(a.y) * P.w;
    let r1 = u32(b.y) * P.w;
    return Taps(vec4<u32>(r0 + u32(a.x), r0 + u32(b.x), r1 + u32(a.x), r1 + u32(b.x)), q - f);
}

fn on_sheet(q: vec2<f32>) -> vec3<f32> {
    let k = taps(q);
    return mix(mix(sheet[k.i.x].xyz, sheet[k.i.y].xyz, k.t.x), mix(sheet[k.i.z].xyz, sheet[k.i.w].xyz, k.t.x), k.t.y);
}

@compute @workgroup_size(16, 16)
fn page(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let f = fold(vec2<f32>(id.xy));
    let keep = 1.0 - P.shadow * clamp(dark[i].x, 0.0, 1.0);
    var out = under[i].xyz * keep;
    if (f.cov_lo > 0.0) {
        let lit = max(f.c * P.light.z - f.s * dot(P.n, P.light.xy), 0.0) / P.light.z;
        let front = on_sheet(f.lo) * ((0.45 + 0.55 * lit) * (1.0 - 0.3 * f.s));
        out = out + (front * keep - out) * f.cov_lo;
    }
    if (f.cov_up > 0.0) {
        let k = taps(f.up);
        let g = mix(mix(grain[k.i.x].x, grain[k.i.y].x, k.t.x), mix(grain[k.i.z].x, grain[k.i.w].x, k.t.x), k.t.y);
        let lit = max(f.c * P.light.z + f.s * dot(P.n, P.light.xy), 0.0) / P.light.z;
        let nh = max(f.s * dot(P.n, P.half.xy) + f.c * P.half.z, 0.0);
        let sheen = 0.22 * max(pow(nh, 24.0) - pow(P.half.z, 24.0), 0.0);
        var back = P.back.xyz * (1.0 - P.through + P.through * on_sheet(f.up)) * (1.0 + g);
        back = clamp(back * (0.45 + 0.55 * lit) + sheen, vec3<f32>(0.0), vec3<f32>(1.0));
        out = out + (back - out) * f.cov_up;
    }
    dst[i] = vec4<f32>(out, sheet[i].w);
}

fn ink_of(c: vec4<f32>) -> vec4<f32> {
    return select(c, vec4<f32>(c.xyz * c.w, c.w), P.print == 1u);
}

// What is printed on the sheet's front (type, a coverage) turned with it: a layer's colours shaded as the picture is, its
// alpha and a coverage as they are; the page's under it past the roll; nothing on the back.
@compute @workgroup_size(16, 16)
fn turned(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let f = fold(vec2<f32>(id.xy));
    let on = select(vec4<f32>(0.0), vec4<f32>(1.0, 1.0, 1.0, 0.0), P.print == 1u);
    let keep = 1.0 - (P.shadow * clamp(dark[i].x, 0.0, 1.0)) * on;
    var out = ink_of(under[i]) * keep;
    if (f.cov_lo > 0.0) {
        let k = taps(f.lo);
        let c = mix(mix(ink_of(sheet[k.i.x]), ink_of(sheet[k.i.y]), k.t.x), mix(ink_of(sheet[k.i.z]), ink_of(sheet[k.i.w]), k.t.x), k.t.y);
        let lit = max(f.c * P.light.z - f.s * dot(P.n, P.light.xy), 0.0) / P.light.z;
        let front = c * (1.0 + ((0.45 + 0.55 * lit) * (1.0 - 0.3 * f.s) - 1.0) * on);
        out = out + (front * keep - out) * f.cov_lo;
    }
    out = out * (1.0 - f.cov_up);
    if (P.print == 1u) {
        out = vec4<f32>(select(vec3<f32>(0.0), out.xyz / max(out.w, 1e-6), out.w > 1e-6), out.w);
    }
    dst[i] = clamp(out, vec4<f32>(0.0), vec4<f32>(1.0));
}
