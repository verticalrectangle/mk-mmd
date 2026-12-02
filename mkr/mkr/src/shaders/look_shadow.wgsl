// The vector look's shadow map (looks_gpu.rs, `look_fast`), appended to the drawing core: every casting mesh of the
// look's subject seen from its light, in the window look_fast.wgsl's fast_window fitted (an orthographic view along
// the light's direction of travel, depth the distance along it).

// as look_fast.wgsl's Window (the same buffer)
struct LookWindow {
    x: vec4<f32>,
    y: vec4<f32>,
    z: vec4<f32>,
    s: vec4<f32>,
}

@group(1) @binding(0) var<storage, read> look_window: LookWindow;

@vertex
fn vs_look_shadow(@builtin(vertex_index) v: u32, @builtin(instance_index) di: u32) -> @builtin(position) vec4<f32> {
    let p = world_pos(meshes[draws[di].mesh], v);
    let w = look_window;
    let u = (dot(p, w.x.xyz) - w.x.w) * w.s.x;
    let t = (dot(p, w.y.xyz) - w.y.w) * w.s.y;
    let z = (dot(p, w.z.xyz) - w.z.w) * w.s.z;
    return vec4<f32>(u * 2.0 - 1.0, t * 2.0 - 1.0, z, 1.0);
}
