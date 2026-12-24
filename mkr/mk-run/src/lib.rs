//! `mk build`: the stages in order over one [`mk_ctx::Ctx`], in one process ([`build`]), and those that only place what is
//! made elsewhere (sets, props, vehicles, cast) or write the end of it (save).

pub mod build;
pub mod cast;
mod gltf;
pub mod parts;
mod pmx;
mod propcard;
pub mod props;
pub mod save;
pub mod sets;
mod short;
mod stamp;
pub mod vehicles;

pub use build::{Asked, build};
pub use parts::packed;
