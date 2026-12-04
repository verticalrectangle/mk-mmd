//! mk-mmd's scene evaluator (docs/native_build.md): what Blender's dependency graph gives `mk build` on every frame
//! (bone matrices, object matrices, shape key values, cameras, curve points), computed here from a scene file, in
//! 64-bit floats, without Blender. Each module is one piece of that evaluation with its own tests against
//! cases recorded from Blender 4.2 (`tests/blender/<module>_cases.py` writes `tests/data/<module>/`).

pub mod math;

#[cfg(feature = "fcurve")]
pub mod fcurve;
#[cfg(feature = "bone")]
pub mod bone;
#[cfg(feature = "object")]
pub mod object;
#[cfg(feature = "conspace")]
pub mod conspace;
#[cfg(feature = "con_copy")]
pub mod con_copy;
#[cfg(feature = "con_track")]
pub mod con_track;
#[cfg(feature = "ik")]
pub mod ik;
#[cfg(feature = "shapes")]
pub mod shapes;
#[cfg(feature = "curve")]
pub mod curve;
#[cfg(feature = "scene")]
pub mod scene;
#[cfg(feature = "truth")]
pub mod truth;
#[cfg(feature = "eval")]
pub mod eval;
