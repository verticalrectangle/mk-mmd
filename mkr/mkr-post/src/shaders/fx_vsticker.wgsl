// cutout and clip (fx/vsticker.rs; mkmmd.videosticker): a clip's part made the tile the CPU path lays (8-bit as
// OpenCV's resize leaves it, mirrored, graded), its matte's alpha with the floor's noise cut, an outline's coverage
// filled 4 x 4 times finer and averaged down (VSF.cover), the rim of a face of light, and a face screened or added.

struct Params {
    w: u32,
    h: u32,
    x0: u32,        // the box's top left in the frame (polygon, blend)
    y0: u32,
    fw: u32,        // the frame's width (blend)
    flags: u32,     // tile: 1 mirrored, 2 graded; blend: 1 screen, 2 add
    n: u32,         // polygon: its points
    kmin: u32,      // alpha: the least 8-bit code over the matte's floor
    gain: f32,
    sat: f32,
    lift: f32,
    p0: f32,        // the paper left as shot: luma from this up
    p1: f32,        // and chroma under this
    pad0: f32,
    pad1: f32,
    pad2: f32,
    warm: vec4<f32>,
    toward: vec4<f32>,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> plane: array<f32>;
@group(0) @binding(4) var<storage, read> pts: array<f32>;
@group(0) @binding(5) var<storage, read> cov: array<f32>;
@group(0) @binding(6) var<storage, read> ring: array<f32>;

// The 8-bit codes of the fitted part's pixel (x, y) (mirrored: x read from the other side), as OpenCV's resize rounds.
fn codes(x: u32, y: u32) -> vec3<f32> {
    let sx = select(x, P.w - 1u - x, (P.flags & 1u) != 0u);
    return floor(clamp(src[y * P.w + sx].xyz, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0 + 0.5);
}

// mkmmd.videosticker.grade, its float32 steps.
fn graded(rgb: vec3<f32>) -> vec3<f32> {
    var o = rgb * P.gain;
    let l = dot(o, Y);
    o = vec3<f32>(l) + (o - vec3<f32>(l)) * P.sat;
    o = o * P.warm.xyz;
    o = o + (P.toward.xyz - o) * P.lift;
    let chroma = max(max(rgb.x, rgb.y), rgb.z) - min(min(rgb.x, rgb.y), rgb.z);
    let keep = clamp((dot(rgb, Y) - P.p0) / 0.08, 0.0, 1.0) * clamp((P.p1 - chroma) / 0.05, 0.0, 1.0);
    o = o + (rgb - o) * keep;
    return clamp(o, vec3<f32>(0.0), vec3<f32>(1.0));
}

@compute @workgroup_size(16, 16)
fn tile(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    var rgb = codes(id.x, id.y) / 255.0;
    if ((P.flags & 2u) != 0u) {
        rgb = graded(rgb);
    }
    dst[id.y * P.w + id.x] = vec4<f32>(rgb, 0.0);
}

@compute @workgroup_size(16, 16)
fn alpha(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let c = codes(id.x, id.y).x;
    plane[id.y * P.w + id.x] = select(0.0, c / 255.0, u32(c) >= P.kmin);
}

// The outline (pts: x, y of the frame's 4 x finer grid, on OpenCV's 1/16 grid) over the box: each finer pixel whose
// centre it holds, its sides included as OpenCV's fill takes in what lies within half a pixel of the outline moved half a
// pixel in (VSF.cover), the sixteen of a pixel averaged as cv2.resize INTER_AREA averages 8-bit codes.
@compute @workgroup_size(16, 16)
fn polygon(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let px = f32(P.x0 + id.x) * 4.0;
    let py = f32(P.y0 + id.y) * 4.0;
    var lo = 0u;            // even-odd over [top, bottom) x [left, right)
    var hi = 0u;            // and over (top, bottom] x (left, right]: either holds a centre on a side
    var b = vec2<f32>(pts[2u * (P.n - 1u)], pts[2u * (P.n - 1u) + 1u]);
    for (var k = 0u; k < P.n; k++) {
        let a = vec2<f32>(pts[2u * k], pts[2u * k + 1u]);
        if (a.y != b.y) {
            for (var j = 0u; j < 4u; j++) {
                let y = py + f32(j);
                let xc = (b.x - a.x) * (y - a.y) / (b.y - a.y) + a.x;
                let down = (a.y > y) != (b.y > y);
                let up = (a.y >= y) != (b.y >= y);
                for (var i = 0u; i < 4u; i++) {
                    let x = px + f32(i);
                    let bit = 1u << (4u * j + i);
                    if (down && x < xc) {
                        lo = lo ^ bit;
                    }
                    if (up && x <= xc) {
                        hi = hi ^ bit;
                    }
                }
            }
        }
        b = a;
    }
    plane[id.y * P.w + id.x] = floor(f32(countOneBits(lo | hi)) * 255.0 / 16.0 + 0.5) / 255.0;
}

// The rim round a face of light: its ring less the face, the paper laid over.
@compute @workgroup_size(16, 16)
fn rim(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    plane[i] = clamp(ring[i] - cov[i], 0.0, 1.0);
}

// The face (src, over the box) screened (1) or added (2) onto the frame under its coverage (mkmmd.mandala.blend).
@compute @workgroup_size(16, 16)
fn blend(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let f = (P.y0 + id.y) * P.fw + P.x0 + id.x;
    let c = src[i].xyz * cov[i];
    let d = dst[f];
    var o: vec3<f32>;
    if (P.flags == 1u) {
        o = vec3<f32>(1.0) - (vec3<f32>(1.0) - d.xyz) * (vec3<f32>(1.0) - c);
    } else {
        o = min(d.xyz + c, vec3<f32>(1.0));
    }
    dst[f] = vec4<f32>(o, d.w);
}
