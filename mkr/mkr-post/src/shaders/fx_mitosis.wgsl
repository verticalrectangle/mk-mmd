// mitosis (mitosis: ground, divide): the picture under the figure filled in from round it, the cells' softened
// coverage and its light, and the cells laid over the body they float in.
struct Params {
    w: u32,
    h: u32,
    n: u32,
    pad: u32,
    part: vec4<f32>,
    cytoplasm: vec4<f32>,
    membrane: vec4<f32>,
}

struct Cell {
    m: vec4<f32>,       // from the frame to the figure's place: a turn and a stretch about its middle
    o: vec4<f32>,       // where its middle is, and where the figure's is
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> aux: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> cells: array<Cell>;
@group(0) @binding(5) var<storage, read> fill: array<vec4<f32>>;

fn at(id: vec3<u32>) -> i32 {
    if (id.x >= P.w || id.y >= P.h) {
        return -1;
    }
    return i32(id.y * P.w + id.x);
}

// join: the picture inside the figure's part of the frame, its coverage in .w
@compute @workgroup_size(16, 16)
fn join(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    let q = vec2<f32>(id.xy);
    let on = q.x >= P.part.x && q.y >= P.part.y && q.x < P.part.z && q.y < P.part.w;
    dst[i] = select(vec4<f32>(0.0), vec4<f32>(src[i].xyz, aux[i].x), on);
}

@compute @workgroup_size(16, 16)
fn outside(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        let a = 1.0 - aux[i].x;
        dst[i] = vec4<f32>(src[i].xyz * a, a);
    }
}

@compute @workgroup_size(16, 16)
fn even(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        dst[i] = vec4<f32>(dst[i].xyz / max(dst[i].w, 1.0e-4), 0.0);
    }
}

@compute @workgroup_size(16, 16)
fn fill_in(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        dst[i] = vec4<f32>(src[i].xyz + dst[i].xyz * (1.0 - src[i].w), 0.0);
    }
}

@compute @workgroup_size(16, 16)
fn put(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        dst[i] = vec4<f32>(src[i].xyz + (fill[i].xyz - src[i].xyz) * aux[i].x, src[i].w);
    }
}

fn tap(x: i32, y: i32) -> vec4<f32> {
    if (x < 0 || y < 0 || x >= i32(P.w) || y >= i32(P.h)) {
        return vec4<f32>(0.0);
    }
    return src[u32(y) * P.w + u32(x)];
}

fn linear(q: vec2<f32>) -> vec4<f32> {
    let f = floor(q);
    let t = q - f;
    let x = i32(f.x);
    let y = i32(f.y);
    return mix(mix(tap(x, y), tap(x + 1, y), t.x), mix(tap(x, y + 1), tap(x + 1, y + 1), t.x), t.y);
}

fn from_cell(k: u32, q: vec2<f32>) -> vec2<f32> {
    let c = cells[k];
    let v = q - c.o.xy;
    return c.o.zw + vec2<f32>(c.m.x * v.x + c.m.y * v.y, c.m.z * v.x + c.m.w * v.y);
}

// part_of: the figure's part of a frame P.pad px wide
@compute @workgroup_size(16, 16)
fn part_of(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i >= 0) {
        dst[i] = src[(id.y + u32(P.part.y)) * P.pad + id.x + u32(P.part.x)];
    }
}

fn small_tap(x: i32, y: i32) -> f32 {
    if (x < 0 || y < 0 || x >= i32(P.membrane.z) || y >= i32(P.membrane.w)) {
        return 0.0;
    }
    return src[u32(y) * u32(P.membrane.z) + u32(x)].x;
}

// spread: the cells' coverages added up on the small plane (P.membrane.xy its px a frame px)
@compute @workgroup_size(16, 16)
fn spread(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    let k = P.membrane.xy;
    var s = 0.0;
    for (var c = 0u; c < P.n; c = c + 1u) {
        let q = (from_cell(c, vec2<f32>(id.xy) / k) - P.part.xy) * k;
        let f = floor(q);
        let t = q - f;
        let x = i32(f.x);
        let y = i32(f.y);
        s = s + mix(mix(small_tap(x, y), small_tap(x + 1, y), t.x), mix(small_tap(x, y + 1), small_tap(x + 1, y + 1), t.x), t.y);
    }
    dst[i] = vec4<f32>(s, 0.0, 0.0, 0.0);
}

fn level(x: i32, y: i32) -> f32 {
    return src[u32(border(y, i32(P.h), BORDER_REFLECT_101)) * P.w + u32(border(x, i32(P.w), BORDER_REFLECT_101))].x;
}

@compute @workgroup_size(16, 16)
fn light(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    let x = i32(id.x);
    let y = i32(id.y);
    let a = level(x - 1, y - 1);
    let b = level(x + 1, y - 1);
    let c = level(x - 1, y + 1);
    let d = level(x + 1, y + 1);
    let g = vec2<f32>((b + 2.0 * level(x + 1, y) + d) - (a + 2.0 * level(x - 1, y) + c),
                      (c + 2.0 * level(x, y + 1) + d) - (a + 2.0 * level(x, y - 1) + b));
    dst[i] = vec4<f32>(src[i].x, max(dot(g, vec2<f32>(0.6, 0.8)) / max(length(g), 1.0e-6), 0.0), 0.0, 0.0);
}

@compute @workgroup_size(16, 16)
fn divide(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = at(id);
    if (i < 0) {
        return;
    }
    let f = aux[i].x;
    let lit = aux[i].y;
    var inside = clamp((f - 0.2) / 0.05, 0.0, 1.0);
    inside = inside * inside * (3.0 - 2.0 * inside);
    let e = (f - 0.2) / 0.03;
    let line = exp(-e * e);
    let d = dst[i];
    var c = d.xyz + (P.cytoplasm.xyz - d.xyz) * (P.cytoplasm.w * inside);
    var covered = 0.0;
    for (var k = 0u; k < P.n; k = k + 1u) {
        let s = linear(from_cell(k, vec2<f32>(id.xy)));
        c = c + (s.xyz - c) * s.w;
        covered = max(covered, s.w);
    }
    let bare = 1.0 - covered;
    c = c + (P.membrane.xyz - c) * (0.9 * line * bare);
    c = c + (1.0 - c) * (0.55 * line * lit * lit * bare);
    dst[i] = vec4<f32>(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), d.w);
}
