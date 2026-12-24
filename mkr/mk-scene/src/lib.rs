//! The scene of a build as plain data, and the verbs its stages use, evaluated by mkr-rig.
//!
//! [`Scene`] owns one `mkr_rig::scene::Scene`: its datablocks are that crate's records (re-exported here), so the
//! evaluator reads the scene's own data. A datablock is named by an [`Id`], which a rename or another's removal never
//! moves. Three ways to a record:
//! - `sc[id]`: as it stands. For what no frame change writes: names, parents, data, constraints, settings, custom
//!   properties nothing animates.
//! - [`Scene::object`] and [`Scene::world`]: the stored values where the scene stands (an animated channel, a matrix):
//!   the frame changes owed to that datablock are paid first, evaluating only what it depends on.
//! - [`Scene::edit`]: the record to write to.
//!
//! What computes is a verb: [`Scene::sample`] for a walk over frames, [`Scene::key`], [`Scene::place`], ... Frames
//! are the scene's frame numbers, lengths metres, angles radians, quaternions `(w, x, y, z)`; matrices are
//! `xf::Matrix4`, row by column, the translation in the last column; evaluated values are 32-bit, key frames and
//! values 64-bit holding what the scene stores.

mod amend;
mod anim;
mod bake;
mod clnor;
mod custom;
mod curves;
mod defaults;
mod file;
mod graph;
mod ids;
mod kept;
mod mesh;
pub mod part;
mod path;
mod sample;
mod scene;
mod settings;
mod some;
mod stand;

pub use custom::Custom;
pub use anim::{Interp, KeyOptions, KeyWrite, Keys, StripId};
pub use bake::Standing;
pub use curves::Curve;
pub use ids::{
    ActionId, ArmatureId, CameraId, CollectionId, CurveId, Data, FCurveId, Id, KeysId, LightId, MaterialId, MeshId,
    ObjectId, Stack, WorldId,
};
pub use mesh::{Attribute, AttributeData, Domain, EvaluatedMesh, MeshData};
pub use mkr_rig::scene::{
    Action, AnimData, Armature, Bag, BezierPoint, Bone, Camera, Collection, Constraint, CurveData, Driver, DriverTarget,
    DriverVar, FCurve, FModifier, Fragment, Generic, IdRef, Key, KeyBlock, Light, Marker, Material, MaterialSlot, Mesh,
    Modifier, NlaStrip, NlaTrack, Object, OwnKeys, Owner, PartCollection, Pose, PoseBone, Props, SceneInfo, ShapeKeys,
    Spline, SplinePoint, Val, World,
};
pub use sample::{Bones, Request, Sample, Shapes, Then};
pub use scene::Scene;
pub use settings::Records;
