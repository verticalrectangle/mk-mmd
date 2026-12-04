//! The bake's per-frame rows written natively (docs/native_build.md, layer 2; the format: `specs/bake.md` (b) and
//! the module docstrings of `mkmmd/blender/build/bake.py` and `bake_lit.py`): every row the bake stage's frame walk
//! writes into bake.bin (`joints/*`, `nodes/*`, `shown/*`, `morphs/*`, `cameras/*`, `camera_clip/*`, `tints/*`, the
//! lit section's `meshes/*/matrix`, `/shown`, `/morph_values`, `/object_attrs/*`, `lit.cameras/*`, `lit.lights/*`,
//! `lit.anim/*`, `lit.points/*`, `lit.objects/*`) and the records of bake.json that come from the walk
//! (`objects[].shows`, `blocks[].shows`, `lit.left_out[].shows`, the `per_frame` marks, every `frames: 1 | n`, which
//! meshes have a `shown` row), computed from a scene's values frame by frame ([`Frames`]) instead of Blender's frame
//! changes.
//!
//! - [`Frames`]: where the values come from: Blender's own evaluation ([`TruthFrames`], the truth dump) or the
//!   evaluator (`eval::Evaluator`) behind the same trait.
//! - [`Plan`]: which rows to write and where each one's values come from in the scene; [`Plan::from_bake`] reads it
//!   off an existing bake (Blender still writes the static part and the names: this is the first use and the proof).
//! - [`write`]: every row computed in 64-bit exactly as the bake's Python computes it (`gl`, `affine`, the joints
//!   `gl(W P B⁻¹ W⁻¹)`, a world-space mesh's motion since frame0, a by-frame mesh's lit matrix on a hidden frame the
//!   last shown frame's, the held-once calls), frames in parallel, into a new bake folder beside the static files,
//!   which are copied unchanged from the source bake (lit.bin's static part, scene.glb, the LUTs, images). The
//!   by-frame meshes ([`ByFrame`]: bevelled curves by `curvemesh`, meshes played from a point cache by `meshcache`)
//!   are made per frame and stored as the bake stores them (bake.bin's `by_frame/*`, lit.bin's by-frame parts and
//!   both `frames` lists); one neither piece makes is copied from the source bake and named in the report.
//! - [`clipwalk`]: the clip stage's depth search on the same inputs (`clip::walk` over the frames, the skinned,
//!   cached and curve meshes, the mesh dumps); its keys make the `camera_clip` rows ([`Camera::clip`]) instead of the
//!   scene's own clip_start, and its records are what the stage keeps (clip.json, the `Reach` record).
//!
//! Where ours differs from Blender's bake: the bake reads Blender's float32 values and computes in numpy float64,
//! which this does too; the inverses (numpy's LU against glam's cofactors) and the products' summation order differ
//! in the last bits of a float64, so a joint or a world-space mesh's row may differ by one float32 step (on the bench
//! 1.9 % of joint floats, the largest 3.8e-6 at 33 m); the other rows (`gl` and `affine` of Blender's own floats,
//! shape keys, cameras, visibility, slots) are bit-for-bit the bake's. `lit.points` and a focus object's distance are
//! computed by Blender in mathutils' float32; here in float64: within a float32 step (1.2e-7 on the bench). The
//! held-once calls on rows Blender held in float32 (object attributes, lights, sockets) are made on the
//! float32-rounded values with allclose's defaults, in float64 (numpy 2 sums `atol + rtol·|b|` in float32: a value
//! exactly at the boundary could be called otherwise).

mod byframe;
pub mod clipwalk;
mod freeze;
mod json;
mod plan;
pub mod shown;
mod source;
mod write;

pub use byframe::{ByFrame, Make, RibbonAttr, BAKE_BIN_CAP, CACHE_VALUES, LIT_CAP, RIBBON_INPUTS};
pub use json::J;
pub use plan::{
    Attr, Camera, Focus, Joints, Light, LightKind, LitCamera, LitMesh, LitMorphs, LitObject, Morphs, Node,
    Inputs, Plan, Point, PointAt, RibbonTree, Shows, ShowsList, Socket, Src, Tint, read_members_in,
};
pub use freeze::Frozen;
pub use source::{Frames, TruthFrames};
pub use write::{write, write_with, Family, Report};

use crate::math::DMat4;

/// This thread's CPU time (`CLOCK_THREAD_CPUTIME_ID`): what the walk's per-part times sum over the threads, so that
/// they measure work, not the waits a loaded machine adds.
#[derive(Clone, Copy)]
pub(crate) struct ThreadClock(u64);

#[repr(C)]
struct Timespec {
    sec: i64,
    nsec: i64,
}

unsafe extern "C" {
    fn clock_gettime(clock: i32, tp: *mut Timespec) -> i32;
}

impl ThreadClock {
    fn read() -> u64 {
        const CLOCK_THREAD_CPUTIME_ID: i32 = 3;
        let mut t = Timespec { sec: 0, nsec: 0 };
        // SAFETY: a valid out pointer; the clock exists on every Linux.
        unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &mut t) };
        t.sec as u64 * 1_000_000_000 + t.nsec as u64
    }

    pub(crate) fn now() -> ThreadClock {
        ThreadClock(Self::read())
    }

    /// CPU nanoseconds this thread spent since `now()`.
    pub(crate) fn ns(self) -> u64 {
        Self::read().saturating_sub(self.0)
    }
}

/// Blender's `(x, y, z)` in glTF's axes `(x, z, -y)`: `gl(M) = A M Aᵀ` (bake.py `gl`). Exact: a permutation and a sign.
pub fn gl(m: &DMat4) -> DMat4 {
    const P: [usize; 4] = [0, 2, 1, 3];
    const S: [f64; 4] = [1.0, 1.0, -1.0, 1.0];
    let c = m.to_cols_array_2d(); // c[col][row]
    let mut o = [[0.0; 4]; 4];
    for (j, col) in o.iter_mut().enumerate() {
        for (i, v) in col.iter_mut().enumerate() {
            // + 0.0: numpy's product sums a 0 · x term into each entry, which makes a -0 a +0 (bit for bit)
            *v = S[i] * S[j] * c[P[j]][P[i]] + 0.0;
        }
    }
    DMat4::from_cols_array_2d(&o)
}

/// The top three rows, column by column (bake.py `affine`): `[m00 m10 m20, m01 m11 m21, m02 m12 m22, m03 m13 m23]`.
pub fn affine(m: &DMat4, out: &mut [f64]) {
    for j in 0..4 {
        let c = m.col(j);
        out[3 * j] = c.x;
        out[3 * j + 1] = c.y;
        out[3 * j + 2] = c.z;
    }
}

/// A point in glTF's axes (`AXES3 @ p`).
pub fn gl3(p: [f64; 3]) -> [f64; 3] {
    [p[0], p[2], -p[1]]
}

/// numpy's `allclose(rows, rows[:1], rtol, atol)` over `n` rows of `row` values: every value within `atol + rtol·|first
/// row's|`. A NaN anywhere is not close (numpy's `equal_nan=False`).
pub fn held(rows: &[f64], row: usize, rtol: f64, atol: f64) -> bool {
    let (first, rest) = rows.split_at(row.min(rows.len()));
    rest.chunks_exact(row).all(|r| r.iter().zip(first).all(|(&a, &b)| (a - b).abs() <= atol + rtol * b.abs()))
        && first.iter().all(|v| !v.is_nan())
}

/// `[[k0, k1), ...]` where `flags` is true (bake.py `_ranges`).
pub fn ranges(flags: impl IntoIterator<Item = bool>) -> Vec<[usize; 2]> {
    let mut out = Vec::new();
    let mut start = None;
    let mut n = 0;
    for (k, v) in flags.into_iter().enumerate() {
        match (v, start) {
            (true, None) => start = Some(k),
            (false, Some(s)) => {
                out.push([s, k]);
                start = None;
            }
            _ => {}
        }
        n = k + 1;
    }
    if let Some(s) = start {
        out.push([s, n]);
    }
    out
}

/// glibc's allocator kept from giving memory back to the system and taking it again: the walk's buffers come and
/// go per frame and thread, and each fresh page is a page fault (~600k on a large bake, seconds of system time).
/// Large blocks (up to 32 MiB) come from the heap, the heap grows 256 MiB at a time and is never trimmed.
pub fn keep_memory() {
    unsafe extern "C" {
        fn mallopt(param: i32, value: i32) -> i32;
    }
    const M_TRIM_THRESHOLD: i32 = -1;
    const M_TOP_PAD: i32 = -2;
    const M_MMAP_THRESHOLD: i32 = -3;
    // SAFETY: glibc's mallopt with its documented parameters; called before the walk's threads allocate
    unsafe {
        mallopt(M_MMAP_THRESHOLD, 32 << 20);
        mallopt(M_TRIM_THRESHOLD, i32::MAX);
        mallopt(M_TOP_PAD, 256 << 20);
    }
}
