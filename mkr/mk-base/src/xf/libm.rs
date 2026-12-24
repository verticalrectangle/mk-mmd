//! The C library's single-precision functions, which Blender's rotations call. They are not the correctly rounded
//! values (glibc's `sinf` and `cosf` miss them on about one input in a hundred), so the bits depend on the library:
//! [`is_blenders`] tells whether this machine's are the ones Blender 4.2 gave.

unsafe extern "C" {
    pub safe fn sinf(x: f32) -> f32;
    pub safe fn cosf(x: f32) -> f32;
    pub safe fn asinf(x: f32) -> f32;
    pub safe fn acosf(x: f32) -> f32;
    pub safe fn atan2f(y: f32, x: f32) -> f32;
    pub safe fn hypotf(x: f32, y: f32) -> f32;
}

/// Inputs on which glibc's sine is not the correctly rounded one, with Blender's results (bits).
const SIN: [(u32, u32); 6] = [
    (0xc01feaa9, 0xbf1979d2),
    (0x3fa63322, 0x3f76903f),
    (0x3e437d7d, 0x3e424e0d),
    (0x3e0f6ab6, 0x3e0ef2cd),
    (0xc03a67aa, 0xbe6877a1),
    (0xbe7178f6, 0xbe6f3da3),
];
const COS: [(u32, u32); 6] = [
    (0x3fe6d86c, 0xbe6c1fa0),
    (0xbf53de3a, 0x3f2d3822),
    (0x3fe45742, 0xbe58954a),
    (0x3fb00e2f, 0x3e46c836),
    (0xc010fd66, 0xbf23dfaf),
    (0xbf9db2f7, 0x3eaa2714),
];

/// Whether this machine's `sinf` and `cosf` give Blender's bits on recorded inputs. If not, rotations made from angles
/// are within one 32-bit step of Blender's, and what is cached under their bits is solved again.
pub fn is_blenders() -> bool {
    let same = |f: fn(f32) -> f32, cases: &[(u32, u32)]| {
        cases.iter().all(|&(x, y)| f(f32::from_bits(std::hint::black_box(x))).to_bits() == y)
    };
    same(|x| sinf(x), &SIN) && same(|x| cosf(x), &COS)
}
