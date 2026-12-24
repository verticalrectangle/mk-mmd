//! Gradient noise that comes out the same on the processor and on the card: the lattice is hashed in whole numbers, so
//! only the last steps are floating point.

fn hash([x, y, z]: [i32; 3]) -> u32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841);
    h ^= (z as u32).wrapping_mul(0xcb1a_b31f);
    h = (h ^ (h >> 16)).wrapping_mul(0x7feb_352d);
    h = (h ^ (h >> 15)).wrapping_mul(0x846c_a68b);
    h ^ (h >> 16)
}

/// One of twelve edge directions of a cube, dotted with the way from the lattice point.
fn slope(h: u32, [x, y, z]: [f64; 3]) -> f64 {
    let h = h & 15;
    let u = if h < 8 { x } else { y };
    let v = if h < 4 { y } else if h == 12 || h == 14 { x } else { z };
    (if h & 1 == 0 { u } else { -u }) + if h & 2 == 0 { v } else { -v }
}

/// Smooth noise of features about 1 wide, 0 on whole coordinates, about -1..1.
pub fn noise(p: [f64; 3]) -> f64 {
    // past this a coordinate has no fraction left on the card
    let p = p.map(|v| if v.is_finite() { v.clamp(-1e6, 1e6) } else { 0.0 });
    let cell = p.map(|v| v.floor());
    let f: [f64; 3] = std::array::from_fn(|i| p[i] - cell[i]);
    let c = cell.map(|v| v as i32);
    let [u, v, w] = f.map(|t| t * t * t * (t * (t * 6.0 - 15.0) + 10.0));
    let corner = |i: i32, j: i32, k: i32| {
        slope(hash([c[0] + i, c[1] + j, c[2] + k]), [f[0] - f64::from(i), f[1] - f64::from(j), f[2] - f64::from(k)])
    };
    let mix = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let face = |k: i32| {
        let near = mix(corner(0, 0, k), corner(1, 0, k), u);
        mix(near, mix(corner(0, 1, k), corner(1, 1, k), u), v)
    };
    mix(face(0), face(1), w)
}

/// The same for the card: `NAME(p: vec3f) -> f32`.
pub const WGSL: &str = "\
fn NAME_hash(c: vec3i) -> u32 {
  let u = bitcast<vec3u>(c) * vec3u(0x8da6b343u, 0xd8163841u, 0xcb1ab31fu);
  var h = u.x ^ u.y ^ u.z;
  h = (h ^ (h >> 16u)) * 0x7feb352du;
  h = (h ^ (h >> 15u)) * 0x846ca68bu;
  return h ^ (h >> 16u);
}
fn NAME_slope(c: vec3i, f: vec3f, o: vec3i) -> f32 {
  let h = NAME_hash(c + o) & 15u;
  let d = f - vec3f(o);
  let u = select(d.y, d.x, h < 8u);
  let v = select(select(d.z, d.x, h == 12u || h == 14u), d.y, h < 4u);
  return select(-u, u, (h & 1u) == 0u) + select(-v, v, (h & 2u) == 0u);
}
fn NAME(q: vec3f) -> f32 {
  let p = clamp(q, vec3f(-1e6), vec3f(1e6));
  let b = floor(p);
  let c = vec3i(b);
  let f = p - b;
  let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let x0 = mix(NAME_slope(c, f, vec3i(0, 0, 0)), NAME_slope(c, f, vec3i(1, 0, 0)), w.x);
  let x1 = mix(NAME_slope(c, f, vec3i(0, 1, 0)), NAME_slope(c, f, vec3i(1, 1, 0)), w.x);
  let x2 = mix(NAME_slope(c, f, vec3i(0, 0, 1)), NAME_slope(c, f, vec3i(1, 0, 1)), w.x);
  let x3 = mix(NAME_slope(c, f, vec3i(0, 1, 1)), NAME_slope(c, f, vec3i(1, 1, 1)), w.x);
  return mix(mix(x0, x1, w.y), mix(x2, x3, w.y), w.z);
}
";
