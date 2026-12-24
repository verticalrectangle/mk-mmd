// needs fields.wgsl
// fog's sheets at their small size (haze.fog): each sheet octaves of noise cut to a band of density, the sheets
// laid one over another, thicker towards the floor; the colour of each thickness in rgb, the thickness in w.
struct Params {
    w: u32,
    h: u32,
    octaves: u32,
    colors: u32,
    cell: f32,
    floor: f32,
    unfloor: f32,
    pad: f32,
    colour: array<vec4<f32>, 4>,
}

struct Octave {
    ox: f32,
    oy: f32,
    f: f32,
    dx: f32,
    dy: f32,
    amp: f32,
    total: f32,         // over 0: the sheet ends here
    sheet: f32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> octs: array<Octave>;

@compute @workgroup_size(16, 16)
fn sheets(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let x = f32(id.x) / P.cell;
    let y = f32(id.y) / P.cell;
    var clear = 1.0;
    var n = 0.0;
    for (var k = 0u; k < P.octaves; k = k + 1u) {
        let o = octs[k];
        n = n + o.amp * field_noise((x - o.ox) * o.f + o.dx, (y - o.oy) * o.f + o.dy, k);
        if (o.total > 0.0) {
            clear = clear * (1.0 - clamp((n / o.total - 0.3) * 1.9, 0.0, 1.0) * o.sheet);
            n = 0.0;
        }
    }
    var thick = 1.0 - clear;
    if (P.floor > 0.0) {
        let d = f32(id.y) / f32(P.h - 1u);
        thick = thick * (P.unfloor + P.floor * (d * d * (3.0 - 2.0 * d)));
    }
    let at = clamp(thick, 0.0, 1.0) * f32(P.colors - 1u);
    let lo = min(u32(at), max(P.colors, 2u) - 2u);
    let hi = min(lo + 1u, P.colors - 1u);
    let c = P.colour[lo].xyz + (P.colour[hi].xyz - P.colour[lo].xyz) * (at - f32(lo));
    dst[id.y * P.w + id.x] = vec4<f32>(c, thick);
}
