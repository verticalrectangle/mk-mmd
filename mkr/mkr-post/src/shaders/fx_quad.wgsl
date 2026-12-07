// mkmmd.core.quad: another shot's picture set into an opening of the host frame, a quad pinned to four scene points
// (docs/design.md: Transitions and inserts). Each pixel inside the quad (its four edges' signed distances, antialiased
// over a pixel) maps through the homography `hm` to the opening's (u, v) and from there to the plates (unpacked to
// pictures, the shot's own with its frame effects drawn on it): the shot's own frame lies at `place` (middle, half
// extents in u, v), the widened view (`wide`) is `s` times wider about the same middle. Where the wide one would be
// magnified past `narrow_full` the shot's own takes over inside its frame; with `edge` the shot's own is the only one, its
// edges carried on over the rest of the opening. A pixel whose plate footprint is more than a plate pixel takes n x n
// samples spread over it, each mapped exactly (a perspective box filter). The host's coverage of what stands in front of
// the opening (`front`, a figure layer) keeps the host there; a hairline of shadow lies inside the top and left edges.

struct Params {
    w: u32,
    h: u32,
    flags: u32,               // 1: a wide plate, 2: a narrow one, 4: edge (the narrow one alone)
    front: u32,
    hm: array<vec4<f32>, 3>,
    edges: array<vec4<f32>, 4>,
    place: vec4<f32>,         // the shot's own frame in the opening: middle (u, v), half extents (u, v)
    more: vec4<f32>,          // s, narrow_full
    shadow: vec4<f32>,        // width px, darkness at the edge
    color: vec4<f32>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> pic: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wide: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> narrow: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> front: array<u32>;

fn uv_of(p: vec2<f32>) -> vec2<f32> {
    let q = vec3<f32>(p, 1.0);
    let d = dot(P.hm[2].xyz, q);
    return vec2<f32>(dot(P.hm[0].xyz, q), dot(P.hm[1].xyz, q)) / d;
}

// continuous plate coordinates (a pixel i spans [i, i + 1]) of the opening's (u, v): the shot's own frame, the wide view
fn narrow_at(uv: vec2<f32>) -> vec2<f32> {
    return ((uv - P.place.xy) / (2.0 * P.place.zw) + 0.5) * vec2<f32>(f32(P.w), f32(P.h));
}

fn wide_at(uv: vec2<f32>) -> vec2<f32> {
    return ((uv - P.place.xy) / (2.0 * P.place.zw * P.more.x) + 0.5) * vec2<f32>(f32(P.w), f32(P.h));
}

fn wide_texel(x: i32, y: i32) -> vec3<f32> {
    let cx = u32(clamp(x, 0, i32(P.w) - 1));
    let cy = u32(clamp(y, 0, i32(P.h) - 1));
    return wide[cy * P.w + cx].xyz;
}

fn narrow_texel(x: i32, y: i32) -> vec3<f32> {
    let cx = u32(clamp(x, 0, i32(P.w) - 1));
    let cy = u32(clamp(y, 0, i32(P.h) - 1));
    return narrow[cy * P.w + cx].xyz;
}

fn wide_bilinear(c: vec2<f32>) -> vec3<f32> {
    let p = c - 0.5;
    let f = floor(p);
    let t = p - f;
    let x = i32(f.x);
    let y = i32(f.y);
    let a = mix(wide_texel(x, y), wide_texel(x + 1, y), t.x);
    let b = mix(wide_texel(x, y + 1), wide_texel(x + 1, y + 1), t.x);
    return mix(a, b, t.y);
}

fn narrow_bilinear(c: vec2<f32>) -> vec3<f32> {
    let p = c - 0.5;
    let f = floor(p);
    let t = p - f;
    let x = i32(f.x);
    let y = i32(f.y);
    let a = mix(narrow_texel(x, y), narrow_texel(x + 1, y), t.x);
    let b = mix(narrow_texel(x, y + 1), narrow_texel(x + 1, y + 1), t.x);
    return mix(a, b, t.y);
}

fn taps(footprint: f32) -> u32 {
    // a hair over a whole number takes no extra tap: the fill pose maps a pixel onto exactly one plate pixel
    return u32(clamp(ceil(footprint - 0.01), 1.0, 8.0));
}

@compute @workgroup_size(16, 16)
fn quad(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let p = vec2<f32>(f32(id.x) + 0.5, f32(id.y) + 0.5);
    var inside = 1e9;
    for (var k = 0u; k < 4u; k++) {
        inside = min(inside, dot(P.edges[k].xy, p) + P.edges[k].z);
    }
    var cover = clamp(inside + 0.5, 0.0, 1.0);
    let i = id.y * P.w + id.x;
    if (P.front != 0u) {
        cover = cover * (1.0 - f32(front[i] & 255u) / 255.0);
    }
    if (cover <= 0.0) {
        return;
    }
    let uv = uv_of(p);
    let cn = narrow_at(uv);
    let fn_ = max(length(narrow_at(uv_of(p + vec2<f32>(1.0, 0.0))) - cn),
                  length(narrow_at(uv_of(p + vec2<f32>(0.0, 1.0))) - cn));
    let fw = fn_ / P.more.x;                    // wide plate pixels per frame pixel
    let inner = cn.x >= 0.0 && cn.y >= 0.0 && cn.x <= f32(P.w) && cn.y <= f32(P.h);
    var wn = 0.0;
    if ((P.flags & 4u) != 0u) {
        wn = 1.0;
    } else if ((P.flags & 2u) != 0u && inner) {
        wn = clamp((1.0 - fw) / (1.0 - P.more.y), 0.0, 1.0);
    }
    var rgb = vec3<f32>(0.0);
    if (wn < 1.0) {
        let n = taps(fw);
        var sum = vec3<f32>(0.0);
        for (var a = 0u; a < n; a++) {
            for (var b = 0u; b < n; b++) {
                let o = (vec2<f32>(f32(b), f32(a)) + 0.5) / f32(n) - 0.5;
                sum += wide_bilinear(wide_at(uv_of(p + o)));
            }
        }
        rgb = sum / f32(n * n);
    }
    if (wn > 0.0) {
        let n = taps(fn_);
        var sum = vec3<f32>(0.0);
        for (var a = 0u; a < n; a++) {
            for (var b = 0u; b < n; b++) {
                let o = (vec2<f32>(f32(b), f32(a)) + 0.5) / f32(n) - 0.5;
                sum += narrow_bilinear(narrow_at(uv_of(p + o)));
            }
        }
        rgb = mix(rgb, sum / f32(n * n), wn);
    }
    if (P.shadow.y > 0.0) {
        let top = dot(P.edges[0].xy, p) + P.edges[0].z;
        let left = dot(P.edges[3].xy, p) + P.edges[3].z;
        let a = P.shadow.y * (1.0 - smoothstep(0.0, P.shadow.x, top));
        let b = P.shadow.y * (1.0 - smoothstep(0.0, P.shadow.x, left));
        rgb = mix(rgb, P.color.xyz, 1.0 - (1.0 - a) * (1.0 - b));
    }
    let o = pic[i];
    pic[i] = vec4<f32>(mix(o.xyz, rgb, cover), o.w);
}
