// paintapp (fx/paintapp.rs; mkmmd.gpufx.paintgrid plans it): a toy paint app drawn as pixel art on a grid of `cell`
// px from the frame's top left corner. Every shape is decided once per grid cell, at the cell's middle, so nothing
// falls between the grid's lines: a cell is a shape's fill (a flat colour, or one of two in a pattern on the grid), its
// outline (the cells within `width` cells outside it) or nothing; opacity is an ordered dither of whole cells.
//
//   base      the picture drawn back into a rect (a picture on the canvas, sampled at the cells' middles), the canvas
//             colour round it and its checker shadow
//   region    a fill's colour region on the grid: the cells within `tol` of the seed cell's colour (-1 the others)
//   rows/cols the fill's spread: city-block distances from the seed inside the region, relaxed along rows and columns
//   fill      the fill laid: the cells it has reached, in its pattern
//   cells     a layer of shapes, topmost first: each cell's colour, or a cell of the held picture as it was
//   lay       the layer's cells laid over the picture

struct Params {
    w: u32,
    h: u32,
    cell: u32,
    gw: u32,
    gh: u32,
    first: u32,         // cells: the layer's shapes first..last
    last: u32,
    rest: u32,          // cells: 1 when blocks of the held picture still rest where they were (rest flags, `block`)
    block: u32,         // cells a resting block is wide
    bcols: u32,         // resting blocks across
    seed: u32,          // fill: the seed cell (index), the pattern and its size in cells
    pattern: u32,
    k: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    a: vec4<f32>,       // base: the picture's rect (x0, y0, x1, y1 px); fill: tol, radius (cells), opacity
    b: vec4<f32>,       // base: the canvas's colour; fill: its first colour
    c: vec4<f32>,       // base: the shadow's colour (w: its offset in cells); fill: its second colour (w 0: none)
    d: vec4<f32>,       // base: the canvas's rect (x0, y0, x1, y1 px), where the canvas colour lies
}

// One shape: eight vec4 (fx/paintapp.rs: Shape).
//   v0 kind, pattern, pattern size, first vertex / the tile's first texel
//   v1 x, y, cos, sin (kinds 0, 1); the segment's start (2); sprite, piece: the map's m00, m01, m02, m10
//   v2 kind 0: half w, half h, corner; 1: rx, ry; 2: the segment's end, radius; 4: m11, m12, tile w, h; 5: m11, m12
//   v3 fill rgba (kinds 0-3: a 1 filled, 0 outline only; 4, 5: a the opacity)
//   v4 second colour (a 0: none: the pattern's other cells are clear)
//   v5 outline rgb, width in cells (0: none)
//   v6 box x0, y0, x1, y1 px (where it can cover)
//   v7 kinds 0-3: opacity, vertices; 5: the source square x0, y0, x1, y1 (held px)
struct Shape {
    v0: vec4<f32>,
    v1: vec4<f32>,
    v2: vec4<f32>,
    v3: vec4<f32>,
    v4: vec4<f32>,
    v5: vec4<f32>,
    v6: vec4<f32>,
    v7: vec4<f32>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dist: array<i32>;
@group(0) @binding(4) var<storage, read> shapes: array<Shape>;
@group(0) @binding(5) var<storage, read> verts: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read> tiles: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> held: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> cells: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read> rest: array<u32>;

const FAR: i32 = 1073741824;

// Ordered dither: whether a cell (cx, cy) is on at `alpha` (a 4 x 4 Bayer matrix on the grid).
fn dither(cx: i32, cy: i32, alpha: f32) -> bool {
    if (alpha >= 1.0) {
        return true;
    }
    let m = array<f32, 16>(0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0);
    let i = u32(cx & 3) + 4u * u32(cy & 3);
    return alpha > (m[i] + 0.5) / 16.0;
}

fn md(a: i32, n: i32) -> i32 {
    return ((a % n) + n) % n;
}

// A pattern on the grid: 0 the first colour at cell (cx, cy), 1 the second. Sizes in cells.
//   0 flat, 1 checks, 2 stripes (diagonal), 3 dots, 4 bricks, 5 stars, 6 a one-cell checker, 7 rows
fn pattern(kind: u32, k: i32, cx: i32, cy: i32) -> u32 {
    let s = max(k, 1);
    switch kind {
        case 1u: {
            return u32(((cx / s) + (cy / s)) & 1);
        }
        case 2u: {
            return u32(md(cx + cy, 2 * s) >= s);
        }
        case 3u: {
            let T = 3 * s;
            let row = cy / T;
            let lx = md(cx + select(0, T / 2, (row & 1) == 1), T) - T / 2;
            let ly = md(cy, T) - T / 2;
            let r = f32(s) * 0.75 + 0.25;
            return u32(f32(lx * lx + ly * ly) <= r * r);
        }
        case 4u: {
            let bh = 2 * s + 1;
            let bw = 4 * s + 2;
            let row = cy / bh;
            let lx = md(cx + select(0, bw / 2, (row & 1) == 1), bw);
            return u32(md(cy, bh) == 0 || lx == 0);
        }
        case 5u: {
            // a seven-cell star on a tile of 11 cells, rows offset by half a tile
            let T = 11;
            let row = cy / T;
            let lx = md(cx + select(0, 5, (row & 1) == 1), T) - 2;
            let ly = md(cy, T) - 2;
            if (lx < 0 || lx > 6 || ly < 0 || ly > 6) {
                return 0u;
            }
            let bits = array<u32, 7>(8u, 8u, 127u, 62u, 28u, 54u, 34u);
            return (bits[ly] >> u32(6 - lx)) & 1u;
        }
        case 6u: {
            return u32(((cx + cy) & 1) == 1);
        }
        case 7u: {
            return u32(md(cy, 2 * s) >= s);
        }
        default: {
            return 0u;
        }
    }
}

fn centre(cx: u32, cy: u32) -> vec2<f32> {
    let c = f32(P.cell);
    return vec2<f32>((f32(cx) + 0.5) * c, (f32(cy) + 0.5) * c);
}

fn pixel(p: vec2<f32>) -> i32 {
    let x = i32(floor(p.x));
    let y = i32(floor(p.y));
    if (x < 0 || y < 0 || x >= i32(P.w) || y >= i32(P.h)) {
        return -1;
    }
    return y * i32(P.w) + x;
}

// ------------------------------------------------------------------------------------------------ the base
@compute @workgroup_size(16, 16)
fn base(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let cx = id.x / P.cell;
    let cy = id.y / P.cell;
    let p = centre(cx, cy);
    let r = P.a;
    var out = src[i];
    if (p.x >= r.x && p.x < r.z && p.y >= r.y && p.y < r.w) {
        let q = (p - r.xy) / (r.zw - r.xy) * vec2<f32>(f32(P.w), f32(P.h));
        let j = pixel(q);
        if (j >= 0) {
            out = vec4<f32>(src[u32(j)].rgb, out.w);
        }
    } else if (p.x >= P.d.x && p.x < P.d.z && p.y >= P.d.y && p.y < P.d.w) {
        out = vec4<f32>(P.b.rgb, out.w);
        let o = P.c.w * f32(P.cell);
        if (p.x >= r.x + o && p.x < r.z + o && p.y >= r.y + o && p.y < r.w + o && ((cx + cy) & 1u) == 0u) {
            out = vec4<f32>(P.c.rgb, out.w);
        }
    }
    dst[i] = out;
}

// ------------------------------------------------------------------------------------------------ fills
@compute @workgroup_size(16, 16)
fn region(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.gw || id.y >= P.gh) {
        return;
    }
    let k = id.y * P.gw + id.x;
    let sx = P.seed % P.gw;
    let sy = P.seed / P.gw;
    let si = pixel(centre(sx, sy));
    let pi = pixel(centre(id.x, id.y));
    if (si < 0 || pi < 0) {
        dist[k] = -1;
        return;
    }
    let off = abs(dst[u32(pi)].rgb - dst[u32(si)].rgb);
    let inside = max(off.x, max(off.y, off.z)) <= P.a.x;
    dist[k] = select(-1, select(FAR, 0, k == P.seed), inside);
}

@compute @workgroup_size(64)
fn rows(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.gh) {
        return;
    }
    let o = id.x * P.gw;
    for (var x = 1u; x < P.gw; x = x + 1u) {
        let a = dist[o + x - 1u];
        let b = dist[o + x];
        if (a >= 0 && b > a + 1) {
            dist[o + x] = a + 1;
        }
    }
    for (var x = P.gw - 1u; x > 0u; x = x - 1u) {
        let a = dist[o + x];
        let b = dist[o + x - 1u];
        if (a >= 0 && b > a + 1) {
            dist[o + x - 1u] = a + 1;
        }
    }
}

@compute @workgroup_size(64)
fn cols(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.gw) {
        return;
    }
    let x = id.x;
    for (var y = 1u; y < P.gh; y = y + 1u) {
        let a = dist[(y - 1u) * P.gw + x];
        let b = dist[y * P.gw + x];
        if (a >= 0 && b > a + 1) {
            dist[y * P.gw + x] = a + 1;
        }
    }
    for (var y = P.gh - 1u; y > 0u; y = y - 1u) {
        let a = dist[y * P.gw + x];
        let b = dist[(y - 1u) * P.gw + x];
        if (a >= 0 && b > a + 1) {
            dist[(y - 1u) * P.gw + x] = a + 1;
        }
    }
}

@compute @workgroup_size(16, 16)
fn fill(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let cx = id.x / P.cell;
    let cy = id.y / P.cell;
    let d = dist[cy * P.gw + cx];
    if (d < 0 || f32(d) > P.a.y || !dither(i32(cx), i32(cy), P.a.z)) {
        return;
    }
    let i = id.y * P.w + id.x;
    if (pattern(P.pattern, i32(P.k), i32(cx), i32(cy)) == 0u) {
        dst[i] = vec4<f32>(P.b.rgb, dst[i].w);
    } else if (P.c.w > 0.0) {
        dst[i] = vec4<f32>(P.c.rgb, dst[i].w);
    }
}

// ------------------------------------------------------------------------------------------------ shapes
fn rot(p: vec2<f32>, s: Shape) -> vec2<f32> {
    let q = p - s.v1.xy;
    return vec2<f32>(q.x * s.v1.z + q.y * s.v1.w, -q.x * s.v1.w + q.y * s.v1.z);
}

fn sd_box(q: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
    let rr = min(r, min(b.x, b.y));
    let d = abs(q) - b + vec2<f32>(rr);
    return length(max(d, vec2<f32>(0.0))) + min(max(d.x, d.y), 0.0) - rr;
}

fn sd_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}

fn sd_poly(p: vec2<f32>, first: u32, n: u32) -> f32 {
    var d = dot(p - verts[first], p - verts[first]);
    var s = 1.0;
    var j = first + n - 1u;
    for (var i = first; i < first + n; i = i + 1u) {
        let vi = verts[i];
        let vj = verts[j];
        let e = vj - vi;
        let w = p - vi;
        let b = w - e * clamp(dot(w, e) / max(dot(e, e), 1e-6), 0.0, 1.0);
        d = min(d, dot(b, b));
        let c = vec3<bool>((p.y >= vi.y), (p.y < vj.y), (e.x * w.y > e.y * w.x));
        if (all(c) || all(!c)) {
            s = -s;
        }
        j = i;
    }
    return s * sqrt(d);
}

// A tile's coverage at tile px `t` (0 outside it).
fn tile_a(s: Shape, t: vec2<f32>) -> f32 {
    let tw = i32(s.v2.z);
    let th = i32(s.v2.w);
    let x = i32(floor(t.x));
    let y = i32(floor(t.y));
    if (x < 0 || y < 0 || x >= tw || y >= th) {
        return 0.0;
    }
    return tiles[u32(s.v0.w) + u32(y * tw + x)].w;
}

fn mapped(s: Shape, p: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(s.v1.x * p.x + s.v1.y * p.y + s.v1.z, s.v1.w * p.x + s.v2.x * p.y + s.v2.y);
}

// What shape `s` makes of the cell (cx, cy) whose middle is `p`: its colour (w 1), or w 0 (nothing).
fn shade(s: Shape, p: vec2<f32>, cx: i32, cy: i32) -> vec4<f32> {
    let none = vec4<f32>(0.0);
    let kind = u32(s.v0.x);
    let c = f32(P.cell);
    if (kind == 4u) {
        if (!dither(cx, cy, s.v3.w)) {
            return none;
        }
        let t = mapped(s, p);
        let tw = i32(s.v2.z);
        let a = tile_a(s, t);
        if (a >= 0.5) {
            let x = i32(floor(t.x));
            let y = i32(floor(t.y));
            let px = tiles[u32(s.v0.w) + u32(y * tw + x)];
            return vec4<f32>(px.rgb / max(px.w, 1e-6), 1.0);
        }
        if (s.v5.w > 0.0) {
            let r = s.v5.w * c;
            let near = max(max(tile_a(s, mapped(s, p + vec2<f32>(r, 0.0))), tile_a(s, mapped(s, p - vec2<f32>(r, 0.0)))),
                           max(tile_a(s, mapped(s, p + vec2<f32>(0.0, r))), tile_a(s, mapped(s, p - vec2<f32>(0.0, r)))));
            if (near >= 0.5) {
                return vec4<f32>(s.v5.rgb, 1.0);
            }
        }
        return none;
    }
    if (kind == 5u) {
        if (!dither(cx, cy, s.v3.w)) {
            return none;
        }
        let t = mapped(s, p);
        let r = s.v7;
        if (t.x >= r.x && t.x < r.z && t.y >= r.y && t.y < r.w) {
            let j = pixel(t);
            if (j >= 0) {
                return vec4<f32>(held[u32(j)].rgb, 1.0);
            }
        }
        if (s.v5.w > 0.0) {
            let m = 0.5 * (r.xy + r.zw);
            let d = sd_box(t - m, 0.5 * (r.zw - r.xy), 0.0) * s.v2.z;
            if (d < s.v5.w * c) {
                return vec4<f32>(s.v5.rgb, 1.0);
            }
        }
        return none;
    }
    if (!dither(cx, cy, s.v7.x)) {
        return none;
    }
    var d = 0.0;
    switch kind {
        case 0u: {
            d = sd_box(rot(p, s), s.v2.xy, s.v2.z);
        }
        case 1u: {
            let q = rot(p, s);
            let r = max(s.v2.xy, vec2<f32>(1e-3));
            d = (length(q / r) - 1.0) * min(r.x, r.y);
        }
        case 2u: {
            d = sd_segment(p, s.v1.xy, s.v2.xy) - s.v2.z;
        }
        default: {
            d = sd_poly(p, u32(s.v0.w), u32(s.v7.y));
        }
    }
    if (d < 0.0) {
        if (s.v3.w <= 0.0) {
            return select(none, vec4<f32>(s.v5.rgb, 1.0), s.v5.w > 0.0 && d > -s.v5.w * c);
        }
        if (pattern(u32(s.v0.y), i32(s.v0.z), cx, cy) == 0u) {
            return vec4<f32>(s.v3.rgb, 1.0);
        }
        return select(none, vec4<f32>(s.v4.rgb, 1.0), s.v4.w > 0.0);
    }
    if (s.v5.w > 0.0 && d < s.v5.w * c) {
        return vec4<f32>(s.v5.rgb, 1.0);
    }
    return none;
}

@compute @workgroup_size(16, 16)
fn cells_pass(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.gw || id.y >= P.gh) {
        return;
    }
    let k = id.y * P.gw + id.x;
    let p = centre(id.x, id.y);
    var out = vec4<f32>(0.0);
    var i = P.last;
    loop {
        if (i <= P.first) {
            break;
        }
        i = i - 1u;
        let s = shapes[i];
        if (p.x < s.v6.x || p.y < s.v6.y || p.x >= s.v6.z || p.y >= s.v6.w) {
            continue;
        }
        let got = shade(s, p, i32(id.x), i32(id.y));
        if (got.w > 0.0) {
            out = got;
            break;
        }
    }
    if (out.w == 0.0 && P.rest == 1u) {
        let b = (id.y / P.block) * P.bcols + id.x / P.block;
        if (rest[b] != 0u) {
            out = vec4<f32>(0.0, 0.0, 0.0, 2.0);
        }
    }
    cells[k] = out;
}

// The layer's cells over the picture: a colour, or the held picture's own pixel where its block still rests.
@compute @workgroup_size(16, 16)
fn lay_held(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let c = cells[(id.y / P.cell) * P.gw + id.x / P.cell];
    if (c.w == 1.0) {
        dst[i] = vec4<f32>(c.rgb, dst[i].w);
    } else if (c.w == 2.0) {
        dst[i] = vec4<f32>(held[i].rgb, dst[i].w);
    }
}

@compute @workgroup_size(16, 16)
fn lay(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let c = cells[(id.y / P.cell) * P.gw + id.x / P.cell];
    if (c.w == 1.0) {
        dst[i] = vec4<f32>(c.rgb, dst[i].w);
    }
}
