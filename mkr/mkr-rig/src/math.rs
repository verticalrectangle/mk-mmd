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

/// An Euler rotation order as Blender names it: `XYZ` turns about X first, then Y, then Z (the matrix `Rz Ry Rx`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EulerOrder {
    Xyz,
    Xzy,
    Yxz,
    Yzx,
    Zxy,
    Zyx,
}

/// Below this, the cosine of the middle Euler angle counts as zero (gimbal lock: the third angle is folded into the
/// first).
const GIMBAL_COS: f64 = 16.0 * f32::EPSILON as f64;

impl EulerOrder {
    /// From Blender's name of the order (`XYZ` .. `ZYX`).
    pub fn from_blender(name: &str) -> anyhow::Result<Self> {
        Ok(match name {
            "XYZ" => Self::Xyz,
            "XZY" => Self::Xzy,
            "YXZ" => Self::Yxz,
            "YZX" => Self::Yzx,
            "ZXY" => Self::Zxy,
            "ZYX" => Self::Zyx,
            _ => anyhow::bail!("Euler order {name:?} is not implemented"),
        })
    }

    /// The order a rotation mode stands for where an order is needed (a constraint's `AUTO`, a driver's channel): its
    /// own if Euler, `XYZ` for `QUATERNION` and `AXIS_ANGLE`.
    pub fn of_rotation_mode(mode: &str) -> anyhow::Result<Self> {
        match mode {
            "QUATERNION" | "AXIS_ANGLE" => Ok(Self::Xyz),
            _ => Self::from_blender(mode).map_err(|_| anyhow::anyhow!("rotation mode {mode:?} is not implemented")),
        }
    }

    /// A constraint's order setting (`euler_order`, `to_euler_order`): `AUTO` (the owner's order) is `None`.
    pub fn setting(name: &str) -> anyhow::Result<Option<Self>> {
        if name == "AUTO" { Ok(None) } else { Self::from_blender(name).map(Some) }
    }

    /// The axes (0 = X) in the order they turn.
    pub fn axes(self) -> [usize; 3] {
        match self {
            Self::Xyz => [0, 1, 2],
            Self::Xzy => [0, 2, 1],
            Self::Yxz => [1, 0, 2],
            Self::Yzx => [1, 2, 0],
            Self::Zxy => [2, 0, 1],
            Self::Zyx => [2, 1, 0],
        }
    }

    /// Whether the axes in turning order are an odd permutation of X, Y, Z.
    fn odd(self) -> bool {
        matches!(self, Self::Xzy | Self::Yxz | Self::Zyx)
    }

    /// The rotation of angles `e` (radians about X, Y, Z) turning in this order: `R = R3 R2 R1`.
    pub fn mat3(self, e: [f64; 3]) -> DMat3 {
        let about = |axis: usize| match axis {
            0 => DMat3::from_rotation_x(e[0]),
            1 => DMat3::from_rotation_y(e[1]),
            _ => DMat3::from_rotation_z(e[2]),
        };
        let [a, b, c] = self.axes();
        about(c) * about(b) * about(a)
    }

    /// The two angle triples (about X, Y, Z) of a rotation matrix (unit columns) in this order: the second has the
    /// middle angle `pi - b`. At gimbal lock both are the one with the third angle 0.
    pub fn pair(self, m: &DMat3) -> ([f64; 3], [f64; 3]) {
        // With the axes renamed so that the order's are X, Y, Z, the matrix is Rz(g) Ry(b) Rx(a), with the same angles
        // (an even renaming) or with all three negated (an odd one, which mirrors the frame).
        let axes = self.axes();
        let r = |row: usize, col: usize| m.col(axes[col])[axes[row]];
        let cb = r(0, 0).hypot(r(1, 0));
        let (first, second) = if cb > GIMBAL_COS {
            (
                [r(2, 1).atan2(r(2, 2)), (-r(2, 0)).atan2(cb), r(1, 0).atan2(r(0, 0))],
                [(-r(2, 1)).atan2(-r(2, 2)), (-r(2, 0)).atan2(-cb), (-r(1, 0)).atan2(-r(0, 0))],
            )
        } else {
            let t = [(-r(1, 2)).atan2(r(1, 1)), (-r(2, 0)).atan2(cb), 0.0];
            (t, t)
        };
        let sign = if self.odd() { -1.0 } else { 1.0 };
        let place = |t: [f64; 3]| {
            let mut out = [0.0; 3];
            for (k, &axis) in axes.iter().enumerate() {
                out[axis] = sign * t[k];
            }
            out
        };
        (place(first), place(second))
    }

    /// The angles of a rotation matrix (unit columns) in this order, as Blender chooses them: of the two triples, the
    /// one of the smaller sum of magnitudes (the first on a tie).
    pub fn angles(self, m: &DMat3) -> [f64; 3] {
        let (one, two) = self.pair(m);
        let size = |t: &[f64; 3]| t.iter().map(|x| x.abs()).sum::<f64>();
        if size(&one) > size(&two) { two } else { one }
    }
}

/// A rotation mode (an object's or a pose bone's `rotation_mode`): which rotation channel its matrix reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotationMode {
    Quaternion,
    Euler(EulerOrder),
    AxisAngle,
}

impl RotationMode {
    /// From Blender's name (`QUATERNION`, `XYZ` .. `ZYX`, `AXIS_ANGLE`).
    pub fn from_blender(name: &str) -> anyhow::Result<Self> {
        Ok(match name {
            "QUATERNION" => Self::Quaternion,
            "AXIS_ANGLE" => Self::AxisAngle,
            _ => Self::Euler(EulerOrder::from_blender(name).map_err(|_| anyhow::anyhow!("rotation mode {name:?} is not implemented"))?),
        })
    }
}
