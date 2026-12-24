//! What a prop's maker is given: objects, materials, keys, lights and colliders of one part of a scene, and the
//! families' shared forms.
//!
//! [`kit`] is the part being made, [`cafe_kit`], [`nightkit`], [`showkit`] and the
//! `paper_theatre` modules what several families build with, [`compare`] the proof against a part Blender made.
mod bezier;
mod finish;
mod later;
mod shell;

pub mod cafe_kit;
pub mod convertible_palette;
pub mod kit;
pub mod nightkit;
pub mod pack;
pub mod paper_theatre;
pub mod paper_theatre_parts;
pub mod photoworld;
pub mod picture_card;
pub mod request;
pub mod scissor;
pub mod showkit;
pub mod slab;

pub use kit::*;
pub use mk_scene::part::Part;
pub use request::Request;
