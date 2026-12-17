// columns (fx/columns.rs; mkmmd.cutfx.CutFx.melt_op): the melt, a game's screen wipe. A picture (`top`: this finished
// frame, or the kept still of the frame before a cut) slid down in columns P.width px wide, each by its own whole number
// of px (`offsets`); above each column's top the other (`back`) shows, as it is. The fourth component stays the frame's.

struct Params {
    w: u32,
    h: u32,
    width: u32,
    n: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> top: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> back: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> offsets: array<i32>;
@group(0) @binding(5) var<storage, read> src: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn lay(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let o = offsets[min(id.x / P.width, P.n - 1u)];
    let y = i32(id.y) - o;
    if (y < 0) {
        dst[i] = vec4<f32>(back[i].xyz, src[i].w);
    } else if (y >= i32(P.h)) {
        dst[i] = vec4<f32>(top[i].xyz, src[i].w);
    } else {
        dst[i] = vec4<f32>(top[u32(y) * P.w + id.x].xyz, src[i].w);
    }
}
