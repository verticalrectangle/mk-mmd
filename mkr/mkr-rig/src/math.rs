//! The evaluator's numbers: 64-bit floats, glam's types. A matrix is as Blender's: column vectors, the translation in
//! the last column (`DMat4::from_cols_array_2d` of the transposed rows of a Python `Matrix`). A Blender quaternion is
//! `(w, x, y, z)`; glam's `DQuat` is `(x, y, z, w)`: convert at the boundary with [`quat_wxyz`] and [`wxyz`].

pub use glam::{DMat3, DMat4, DQuat, DVec2, DVec3, DVec4};

/// A glam quaternion from Blender's `(w, x, y, z)`.
pub fn quat_wxyz(q: [f64; 4]) -> DQuat {
    DQuat::from_xyzw(q[1], q[2], q[3], q[0])
}

/// Blender's `(w, x, y, z)` of a glam quaternion.
pub fn wxyz(q: DQuat) -> [f64; 4] {
    [q.w, q.x, q.y, q.z]
}

/// A matrix from 16 numbers in row-major order (a Python `Matrix`'s rows one after another).
pub fn mat4_rows(m: &[f64; 16]) -> DMat4 {
    DMat4::from_cols_array(m).transpose()
}

/// A matrix as 16 numbers in row-major order.
pub fn rows_mat4(m: &DMat4) -> [f64; 16] {
    m.transpose().to_cols_array()
}
