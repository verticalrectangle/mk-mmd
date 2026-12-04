//! What the evaluator gives for one frame: the values Blender's dependency graph holds there, and the ones `truth`
//! compares (docs/native_build.md). `eval` fills the matrices, `values` the rest.

use crate::math::DMat4;

/// A scene on one frame. The order of every list is fixed when the evaluator is made ([`Layout`]); a `Frame` is
/// reused from frame to frame (its lists keep their lengths).
#[derive(Debug, Clone, Default)]
pub struct Frame {
    pub frame: f64,
    /// Every object's `matrix_world`, in `Scene::objects` order.
    pub matrix_world: Vec<DMat4>,
    /// Every object's `hide_render`, in `Scene::objects` order.
    pub hide_render: Vec<bool>,
    /// Per armature object ([`Layout::armatures`]): each pose bone's `matrix` (armature space, after constraints
    /// and IK), in the armature's bone order.
    pub bones: Vec<Vec<DMat4>>,
    /// Per shape-key datablock (`Scene::shape_keys` order): its blocks' values, in block order.
    pub shape_keys: Vec<Vec<f64>>,
    /// Per camera object ([`Layout::cameras`]): `truth::CAMERA_FIELDS`.
    pub cameras: Vec<[f64; 6]>,
    /// Per curve object ([`Layout::curves`]): its control points after keys and hooks, in the object's space,
    /// `(x, y, z, w)`, spline after spline (a Bezier point as its three: left handle, point, right handle, `w` 1).
    pub curves: Vec<Vec<[f64; 4]>>,
    /// Per animated constraint influence ([`Layout::influences`]).
    pub influences: Vec<f64>,
    /// Every slot's value on the frame (`Animation::slots` order): any animated or driven property a consumer needs
    /// that has no list of its own here (a custom property, a node socket, a camera's depth of field) is read from
    /// it by `Animation::slot`.
    pub slots: Vec<f64>,
}

/// A constraint whose influence an F-curve or a driver animates.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Influence {
    /// Index into `Scene::objects`.
    pub object: usize,
    /// The pose bone's index in its armature, for a bone's constraint.
    pub bone: Option<usize>,
    /// The constraint's index in its stack.
    pub constraint: usize,
}

/// What the per-kind lists of a [`Frame`] are about.
#[derive(Debug, Clone, Default)]
pub struct Layout {
    /// Indices into `Scene::objects`: the armature objects, in `Scene::objects` order.
    pub armatures: Vec<usize>,
    /// The camera objects, likewise.
    pub cameras: Vec<usize>,
    /// The curve objects, likewise.
    pub curves: Vec<usize>,
    pub influences: Vec<Influence>,
}

/// Something of the scene the evaluator does not compute and leaves as saved (a rigid body's object, a
/// geometry-nodes input): named, never silent. `Evaluator::new` with `strict` makes the first an `Err` instead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unsupported {
    /// What it is (`object 'x'`, `driver of object 'x' on 'location[0]'`).
    pub what: String,
    pub why: String,
}
