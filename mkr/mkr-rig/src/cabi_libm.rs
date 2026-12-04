//! The C library's `sinf` and `cosf` over arrays, for `mkmmd/scn/_xf32.py` (mathutils' float32 rotations call them
//! one value at a time; through ctypes that is one Python call a value). The functions are the C library's own,
//! declared here and linked from the same `libm` the ctypes path loads, so the bits are the same by construction.

use std::os::raw::c_float;

unsafe extern "C" {
    fn sinf(x: c_float) -> c_float;
    fn cosf(x: c_float) -> c_float;
}

/// `out[i] = sinf(x[i])` for `i < n` (`x` and `out` may be the same array).
///
/// # Safety
/// `x` and `out` point at `n` floats each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_sinf_many(x: *const f32, out: *mut f32, n: usize) {
    for i in 0..n {
        unsafe { *out.add(i) = sinf(*x.add(i)) };
    }
}

/// `out[i] = cosf(x[i])` for `i < n` (`x` and `out` may be the same array).
///
/// # Safety
/// `x` and `out` point at `n` floats each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_cosf_many(x: *const f32, out: *mut f32, n: usize) {
    for i in 0..n {
        unsafe { *out.add(i) = cosf(*x.add(i)) };
    }
}
