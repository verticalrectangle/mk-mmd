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
#[cfg(feature = "con_more")]
pub mod con_more;
#[cfg(feature = "follow_path")]
pub mod follow_path;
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
#[cfg(feature = "frame")]
pub mod frame;
#[cfg(feature = "nla")]
pub mod nla;
#[cfg(feature = "anim")]
pub mod anim;
#[cfg(feature = "values")]
pub mod values;
#[cfg(feature = "eval")]
pub mod eval;
#[cfg(feature = "curvemesh")]
pub mod curvemesh;
#[cfg(feature = "meshcache")]
pub mod meshcache;
#[cfg(feature = "ribbonmesh")]
pub mod ribbonmesh;
#[cfg(feature = "bakerows")]
pub mod bakerows;
#[cfg(feature = "scenediff")]
pub mod scenediff;
#[cfg(feature = "skin")]
pub mod skin;
/// mathutils' BVHTree and KDTree at Blender's answers (`mkmmd/scn/_xf_bvh.py`; C functions under `cabi`).
pub mod xfbvh;
#[cfg(feature = "bend")]
pub mod bend;
#[cfg(feature = "cabi")]
pub mod cabi;
#[cfg(feature = "clip")]
pub mod clip;
#[cfg(feature = "held")]
pub mod held;
#[cfg(feature = "handles")]
pub mod handles;
/// The C library's single-precision sine and cosine over arrays (`mkmmd/scn/_xf32.py`'s `sinf`/`cosf`).
#[cfg(feature = "cabi")]
pub mod cabi_libm;
/// Compact JSON text indented as Python's `json.dumps(obj, indent=n)` writes it (`mkmmd/native/model_json.py`).
#[cfg(feature = "cabi")]
pub mod cabi_json;
