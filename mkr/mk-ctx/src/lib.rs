//! What every stage of the build shares: the context ([`Ctx`]), members, props and sets as later stages see them, targets,
//! keys, the reading of a member's armature, kept solves. An error a user reads is an `anyhow` error with the Python's
//! `BuildError` text.

pub mod camera;
pub mod colliders;
pub mod ctx;
pub mod form_warn;
pub mod hand;
pub mod keys;
pub mod member;
pub mod mesh;
mod named;
pub mod place;
pub mod prop;
pub mod rig;
pub mod solve;
pub mod state;
pub mod targets;
pub mod wear;

pub use ctx::{CameraFacts, CameraReads, Ctx, LookCheck, Options, Reach, Report, RingPoints, Stage};
pub use member::{
    ArmIk, BasePose, Clearance, HandRig, HeldProp, Member, MovePlan, MoveProp, NeckGrip, Pluck, Seat, Side, Sides, Station,
};
pub use named::Named;
pub use prop::{Flown, Prop, Set, StrapBand, Vehicle, Worn};
pub use solve::{Job, Keeper, Kept, Solved};
pub use targets::Target;

/// A table of the project, a card or a report: JSON data in the order it was written.
pub type Table = serde_json::Map<String, serde_json::Value>;
